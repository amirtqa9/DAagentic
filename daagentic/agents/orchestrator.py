from __future__ import annotations

import json
import textwrap
from datetime import datetime
from typing import Any, Callable

import pandas as pd
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from .. import config, llm, validation
from ..forecast import InsufficientDataError
from ..ui import console, section_header
from ..validation import Check, PipelineValidationError
from .etl import ETLAgent
from .inferential import InferentialAgent
from .predictive import PredictiveAgent


class OrchestratorAgent:
    """Runs ETL -> Inferential -> Predictive and refuses to continue past a failed step.

    Phase 1 (no LLM, no cost): all data work, each step checked by deterministic validators
    in `validation.py`. A failed check raises PipelineValidationError before any Claude call.
    Phase 2: Claude writes one narrative per step (retried up to MAX_RETRIES if the output is
    structurally unusable), then an executive summary. An optional second-opinion review by
    Claude (`llm_review=True`) is stored with the results but never decides pass/fail.
    """

    VALIDATION_SYSTEM = textwrap.dedent("""
            You are the Orchestrator Agent validating output from a specialist agent.
            You receive the agent's report. Decide if it is:
                PASS  — complete, specific, and actionable
                FAIL  — vague, incomplete, or missing required sections

            Respond with exactly one line: PASS or FAIL – <one sentence reason>.
            """)

    SYNTHESIS_SYSTEM = textwrap.dedent("""
                You are the Orchestrator Agent synthesising results from three specialist agents:
                ETLAgent, InferentialAgent, and PredictiveAgent.

                Produce a unified executive summary that:
                1. Confirms data readiness (ETL findings)
                2. States the key statistical insights (inferential findings)
                3. Presents the predictive outlook and forecasts
                4. Highlights cross-cutting themes or tensions between agents' findings
                5. Ends with 3 concrete, prioritised recommendations for a data analyst

                Tone: senior data analyst briefing a non-technical stakeholder.
                Length: 300-400 words. No markdown tables. Bullet points are fine.
            """)

    def __init__(self, llm_review: bool = False, outlier_policy: str = "clip",
                 max_retries: int | None = None):
        self.llm_review = llm_review
        self.outlier_policy = outlier_policy
        self.max_retries = config.MAX_RETRIES if max_retries is None else max_retries

    # ── helpers ───────────────────────────────────────────────────────────────

    def _report_checks(self, step: str, checks: list[Check]) -> None:
        passed = sum(c.passed for c in checks)
        for c in checks:
            mark = "[green]✓[/green]" if c.passed else "[red]✗[/red]"
            console.print(f"    {mark} {c.name}: [dim]{c.detail}[/dim]")
        console.print(f"  [bold]{step}: {passed}/{len(checks)} data checks passed[/bold]")

    def _checked(self, step: str, fn: Callable[[], dict], check: Callable[[dict], list[Check]]):
        """Run a deterministic step and validate it; stop the pipeline on failure."""
        try:
            result = fn()
        except InsufficientDataError as e:
            raise PipelineValidationError(step, [Check("enough_data", False, str(e))]) from e
        checks = check(result)
        self._report_checks(step, checks)
        validation.require(step, checks)   # raises PipelineValidationError
        return result, checks

    def _advisory_review(self, agent_name: str, report: str) -> str:
        return llm.call_claude(self.VALIDATION_SYSTEM,
                               f"Agent: {agent_name}\n\nReport:\n{report}", max_tokens=100)

    def _narrate_with_retry(self, step: str, tag: str, narrate: Callable[[], str]) -> str:
        """Ask Claude for the narrative; retry if the output is structurally unusable."""
        for attempt in range(self.max_retries + 1):
            report = narrate()
            checks = validation.validate_report_format(step, tag, report)
            if all(c.passed for c in checks):
                return report
            console.print(f"  [red]✗ {checks[0].detail}"
                          f"{' - retrying…' if attempt < self.max_retries else ''}[/red]")
        raise PipelineValidationError(step, validation.failures(checks))

    # ── pipeline ──────────────────────────────────────────────────────────────

    def run(self, source: str | pd.DataFrame) -> dict[str, Any]:
        section_header("ORCHESTRATOR — PIPELINE START", "yellow")
        console.print(f"  [dim]Started at {datetime.now().strftime('%H:%M:%S')}[/dim]\n")

        etl_agent, inf_agent, pred_agent = ETLAgent(), InferentialAgent(), PredictiveAgent()

        # Phase 1: deterministic work + validation. Nothing here costs money.
        section_header("DATA PHASE (deterministic, no LLM calls)", "green")
        etl_result, etl_checks = self._checked(
            "ETL", lambda: etl_agent.analyze(source, outlier_policy=self.outlier_policy),
            validation.validate_etl)
        inf_result, inf_checks = self._checked(
            "Inferential", lambda: inf_agent.analyze(etl_result),
            lambda r: validation.validate_inferential(r, etl_result))
        pred_result, pred_checks = self._checked(
            "Predictive", lambda: pred_agent.analyze(etl_result, inf_result),
            lambda r: validation.validate_predictive(r, etl_result))

        # Phase 2: narratives and summary
        llm.preflight()
        section_header("NARRATIVE PHASE (Claude)", "cyan")
        results: dict[str, Any] = {"etl": etl_result, "inferential": inf_result, "predictive": pred_result}
        etl_result["report"] = self._narrate_with_retry("ETL", "ETL", lambda: etl_agent.narrate(etl_result))
        inf_result["report"] = self._narrate_with_retry(
            "Inferential", "INFERENTIAL", lambda: inf_agent.narrate(inf_result, len(etl_result["clean_df"])))
        pred_result["report"] = self._narrate_with_retry(
            "Predictive", "PREDICTIVE", lambda: pred_agent.narrate(pred_result))

        if self.llm_review:
            for name, res in (("ETLAgent", etl_result), ("InferentialAgent", inf_result),
                              ("PredictiveAgent", pred_result)):
                res["llm_review"] = self._advisory_review(name, res["report"])
                console.print(f"  [dim]LLM second opinion on {name} (advisory): {res['llm_review']}[/dim]")

        results["validation"] = {
            "etl": [c.as_dict() for c in etl_checks],
            "inferential": [c.as_dict() for c in inf_checks],
            "predictive": [c.as_dict() for c in pred_checks],
        }

        section_header("ORCHESTRATOR — SYNTHESIS", "yellow")
        top = [c for c in inf_result["comparisons"] if c["significant"]]
        synthesis_prompt = textwrap.dedent(f"""
            ETL REPORT
            ──────────
            {etl_result['report']}

            Dupes removed: {etl_result['dupes_removed']}
            Nulls filled:  {etl_result['nulls_filled']}
            Outlier flags: {json.dumps(etl_result['outlier_flags'])}

            INFERENTIAL REPORT
            ──────────────────
            {inf_result['report']}

            Significant comparisons after adjustment: {len(top)} of {len(inf_result['comparisons'])}

            PREDICTIVE REPORT
            ─────────────────
            {pred_result['report']}

            Target column: {pred_result['target_col']}
            Time axis: {pred_result['time_index_source']}
            Linear R²:     {pred_result['linear_r2']:.4f}
            Polynomial R²: {pred_result['poly_r2']:.4f}
            Forecast periods: {pred_result['forecast_index']}
            Linear forecast:  {pred_result['linear_forecast']}
            Polynomial forecast: {pred_result['poly_forecast']}
            Significant monotonic trend: {"Yes" if pred_result['kendall_p'] < 0.05 else "No"}
        """)

        with Progress(SpinnerColumn(), TextColumn("[yellow]{task.description}"),
                      console=console) as prog:
            t = prog.add_task("Generating executive summary…")
            summary = llm.call_claude(self.SYNTHESIS_SYSTEM, synthesis_prompt, max_tokens=1500)
            prog.update(t, description="Executive summary ready ✓")
        results["summary"] = summary

        console.print(Panel(
            summary,
            title="[bold yellow]EXECUTIVE SUMMARY — Combined Agent Report[/bold yellow]",
            border_style="yellow",
            padding=(1, 2),
        ))

        table = Table(title="Pipeline Metrics", border_style="dim", show_lines=True)
        table.add_column("Agent", style="bold")
        table.add_column("Data checks")
        table.add_column("Key Metric")
        for name, checks, metric in (
            ("ETLAgent", etl_checks,
             f"Nulls filled: {etl_result['nulls_filled']} | Dupes removed: {etl_result['dupes_removed']}"
             f" | Outliers: {sum(etl_result['outlier_flags'].values())}"),
            ("InferentialAgent", inf_checks,
             f"Comparisons: {len(inf_result['comparisons'])} ({len(top)} significant)"),
            ("PredictiveAgent", pred_checks,
             f"Target: {pred_result['target_col']} | Linear R²: {pred_result['linear_r2']:.3f}"
             f" | Poly R²: {pred_result['poly_r2']:.3f}"),
        ):
            table.add_row(name, f"[green]{sum(c.passed for c in checks)}/{len(checks)} passed[/green]", metric)
        console.print(table)
        console.print(f"\n  [dim]Finished at {datetime.now().strftime('%H:%M:%S')}[/dim]\n")
        return results
