from __future__ import annotations

import json
import textwrap
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from .. import config, llm
from ..ui import console, section_header

from .etl import ETLAgent
from .inferential import InferentialAgent
from .predictive import PredictiveAgent


class OrchestratorAgent:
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

    def _validate(self, agent_name: str, report: str) -> tuple[bool, str]:
        result = llm.call_claude(
            self.VALIDATION_SYSTEM,
            f"Agent: {agent_name}\n\nReport:\n{report}",
            max_tokens=100,
        )
        passed = result.strip().upper().startswith("PASS")
        return passed, result

    def run(self, source: str | pd.DataFrame) -> dict[str, Any]:
        section_header("ORCHESTRATOR — PIPELINE START", "yellow")
        console.print(f"  [dim]Started at {datetime.now().strftime('%H:%M:%S')}[/dim]\n")

        results: dict[str, Any] = {}
        MAX_RETRIES = config.MAX_RETRIES

        # ETL section
        etl_agent = ETLAgent()
        etl_result = etl_agent.run(source)

        for attempt in range(MAX_RETRIES + 1):
            passed, reason = self._validate("ETLAgent", etl_result["report"])
            if passed:
                console.print(f"  [green]✓ ETL validation passed[/green]")
                break
            console.print(f"  [red]✗ ETL validation failed ({reason}) — retrying…[/red]")
            if attempt < MAX_RETRIES:

                etl_result = etl_agent.run(source)
        results["etl"] = etl_result

        # Inferential section
        inf_agent = InferentialAgent()
        inf_result = inf_agent.run(etl_result)

        for attempt in range(MAX_RETRIES + 1):
            passed, reason = self._validate("InferentialAgent", inf_result["report"])
            if passed:
                console.print(f"  [green]✓ Inferential validation passed[/green]")
                break
            console.print(f"  [red]✗ Inferential validation failed ({reason}) — retrying…[/red]")
            if attempt < MAX_RETRIES:
                inf_result = inf_agent.run(etl_result)
        results["inferential"] = inf_result

        # Predictive section
        pred_agent = PredictiveAgent()
        pred_result = pred_agent.run(etl_result, inf_result)

        for attempt in range(MAX_RETRIES + 1):
            passed, reason = self._validate("PredictiveAgent", pred_result["report"])
            if passed:
                console.print(f"  [green]✓ Predictive validation passed[/green]")
                break
            console.print(f"  [red]✗ Predictive validation failed ({reason}) — retrying…[/red]")
            if attempt < MAX_RETRIES:
                pred_result = pred_agent.run(etl_result, inf_result)
        results["predictive"] = pred_result

        section_header("ORCHESTRATOR — SYNTHESIS", "yellow")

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

            PREDICTIVE REPORT
            ─────────────────
            {pred_result['report']}

            Target column: {pred_result['target_col']}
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

        # Final results
        console.print(Panel(
            summary,
            title="[bold yellow]EXECUTIVE SUMMARY — Combined Agent Report[/bold yellow]",
            border_style="yellow",
            padding=(1, 2),
        ))

        # Metrics table
        table = Table(title="Pipeline Metrics", border_style="dim", show_lines=True)
        table.add_column("Agent", style="bold")
        table.add_column("Status")
        table.add_column("Key Metric")

        etl_status  = "ETL STATUS: OK" in etl_result["report"]
        inf_status  = "INFERENTIAL STATUS: OK" in inf_result["report"]
        pred_status = "PREDICTIVE STATUS: OK" in pred_result["report"]

        table.add_row(
            "ETLAgent",
            "[green]OK[/green]" if etl_status else "[yellow]WARNING[/yellow]",
            f"Nulls filled: {etl_result['nulls_filled']} | Dupes removed: {etl_result['dupes_removed']}"
        )
        table.add_row(
            "InferentialAgent",
            "[green]OK[/green]" if inf_status else "[yellow]NOTE[/yellow]",
            f"Comparisons run: {len(inf_result['comparisons'])}"
        )
        table.add_row(
            "PredictiveAgent",
            "[green]OK[/green]" if pred_status else "[yellow]LOW-CONFIDENCE[/yellow]",
            f"Target: {pred_result['target_col']} | Linear R²: {pred_result['linear_r2']:.3f} | Poly R²: {pred_result['poly_r2']:.3f}"
        )
        console.print(table)
        console.print(f"\n  [dim]Finished at {datetime.now().strftime('%H:%M:%S')}[/dim]\n")

        return results
