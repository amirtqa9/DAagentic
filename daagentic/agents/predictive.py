from __future__ import annotations

import json
import textwrap
from typing import Any

from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from .. import forecast as fc
from .. import llm, stats
from ..ui import console, section_header


class PredictiveAgent:
    """Fits trend models on the real time axis (the Month column) and forecasts 5 periods.

    The numbers come from `forecast.py`; Claude only writes the narrative.
    """

    SYSTEM = textwrap.dedent("""
        You are the Predictive Analysis Agent in a multi-agent data pipeline.
        You receive regression model metrics, R² scores, forecasts, hold-out errors and
        trend information computed from the cleaned dataset. Your job is to:

        1. Assess model quality (R² interpretation: <0.3 weak, 0.3-0.7 moderate, >0.7 strong).
        2. Compare linear vs polynomial fit - use the hold-out error, not only in-sample R²,
           and explain which is more appropriate and why.
        3. Interpret the 5-period forecast values in context, using the period labels given.
        4. Highlight any trend, seasonality, or drift detected.
        5. State confidence limits and caveats honestly (in-sample R² on a trend is optimistic).

        Be predictive and forward-looking. No markdown tables. Bullet points are fine.
        End with "PREDICTIVE STATUS: OK" or "PREDICTIVE STATUS: LOW-CONFIDENCE – <reason>".
    """)

    def analyze(self, etl_result: dict, inferential_result: dict, target: str | None = None) -> dict[str, Any]:
        df = etl_result["clean_df"]
        num_cols = stats.numeric_columns(df, etl_result.get("column_types"))
        result = fc.forecast(df, num_cols, etl_result.get("time_col"), target=target)
        result["agent"] = "PredictiveAgent"
        result["correlates"] = {k: v for k, v in inferential_result.get("correlations", {})
                                .get(result["target_col"], {}).items() if k != result["target_col"]}
        result["report"] = ""
        return result

    def narrate(self, r: dict[str, Any]) -> str:
        hold = r["holdout"]
        hold_txt = ("not computed (series too short)" if hold is None else
                    f"last {hold['periods']} periods held out - MAE linear {hold['linear_mae']:.4f}, "
                    f"MAE polynomial {hold['poly_mae']:.4f}")
        user_prompt = textwrap.dedent(f"""
            Target column: {r['target_col']}
            Time axis: {r['time_index_source']} ({r['first_period']} to {r['last_period']}, frequency {r['freq']})
            Observations: {r['n_obs']}  (missing periods interpolated: {r['gaps_filled']})
            Value range: [{r['y_min']:.4f}, {r['y_max']:.4f}]
            Mean: {r['y_mean']:.4f}

            Linear regression on the time index:
              R²:  {r['linear_r2']:.4f}
              MSE: {r['linear_mse']:.4f}
              Coefficient per period: {r['linear_coef']:.4f}
              Intercept: {r['linear_intercept']:.4f}
              Forecast for {r['forecast_index']}: {r['linear_forecast']}

            Polynomial regression (degree 2):
              R²:  {r['poly_r2']:.4f}
              MSE: {r['poly_mse']:.4f}
              Forecast for {r['forecast_index']}: {r['poly_forecast']}

            Hold-out check: {hold_txt}

            Rolling window ({r['rolling_window']}) mean (last 10): {r['rolling_mean'][-10:]}
            Rolling window ({r['rolling_window']}) std  (last 10): {r['rolling_std'][-10:]}

            Kendall tau trend test:
              tau:   {r['kendall_tau']:.4f}
              p-val: {r['kendall_p']:.6f}
              Monotonic trend: {"Yes" if r['kendall_p'] < 0.05 else "No"}

            Correlates of the target from the inferential agent:
            {json.dumps(r['correlates'], indent=2)}
        """)

        with Progress(SpinnerColumn(), TextColumn("[magenta]{task.description}"),
                      console=console) as prog:
            t = prog.add_task("Generating predictive report via Claude…")
            report = llm.call_claude(self.SYSTEM, user_prompt, max_tokens=1200)
            prog.update(t, description="Predictive report ready ✓")

        console.print(Panel(report, title="[bold magenta]Predictive Report[/bold magenta]",
                            border_style="magenta"))
        return report

    def run(self, etl_result: dict, inferential_result: dict) -> dict[str, Any]:
        section_header("PREDICTIVE AGENT", "magenta")
        with Progress(SpinnerColumn(), TextColumn("[magenta]{task.description}"),
                      console=console) as prog:
            t = prog.add_task("Fitting predictive models…")
            result = self.analyze(etl_result, inferential_result)
            prog.update(t, description="Models fitted ✓")
        console.print(f"  Target column: [yellow]{result['target_col']}[/yellow]  ·  "
                      f"time axis: [yellow]{result['time_index_source']}[/yellow]")
        result["report"] = self.narrate(result)
        return result
