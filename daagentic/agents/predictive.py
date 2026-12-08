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


class PredictiveAgent:

    SYSTEM = textwrap.dedent("""
        You are the Predictive Analysis Agent in a multi-agent data pipeline.
        You receive regression model metrics, R² scores, forecasts, and
        trend information computed from the cleaned dataset. Your job is to:

        1. Assess model quality (R² interpretation: <0.3 weak, 0.3-0.7 moderate, >0.7 strong).
        2. Compare linear vs polynomial fit — explain which is more appropriate and why.
        3. Interpret the 5-step forecast values in context.
        4. Highlight any trend, seasonality, or drift detected.
        5. State confidence limits and caveats honestly.

        Be predictive and forward-looking. No markdown tables. Bullet points are fine.
        End with "PREDICTIVE STATUS: OK" or "PREDICTIVE STATUS: LOW-CONFIDENCE – <reason>".
    """)

    def run(self, etl_result: dict, inferential_result: dict) -> dict[str, Any]:
        section_header("PREDICTIVE AGENT", "magenta")

        df: pd.DataFrame = etl_result["clean_df"]
        num_df = df.select_dtypes(include="number")

        with Progress(SpinnerColumn(), TextColumn("[magenta]{task.description}"),
                      console=console) as prog:
            t = prog.add_task("Fitting predictive models…")

            # Auto-select target: highest variance column
            target_col = num_df.var().idxmax()
            console.print(f"  Auto-selected target column: [yellow]{target_col}[/yellow]")
            y = num_df[target_col].values
            X = np.arange(len(y)).reshape(-1, 1)  # index as time proxy

            # linear regression
            lin_model = LinearRegression()
            lin_model.fit(X, y)
            lin_r2 = float(lin_model.score(X, y))
            lin_pred = lin_model.predict(X)
            lin_mse = float(np.mean((y - lin_pred) ** 2))

            # polynomial regression
            poly_model = make_pipeline(PolynomialFeatures(2), LinearRegression())
            poly_model.fit(X, y)
            poly_r2 = float(poly_model.score(X, y))
            poly_pred = poly_model.predict(X)
            poly_mse = float(np.mean((y - poly_pred) ** 2))

            # 5-step ahead forecast
            future_idx = np.arange(len(y), len(y) + 5).reshape(-1, 1)
            lin_forecast  = lin_model.predict(future_idx).round(4).tolist()
            poly_forecast = poly_model.predict(future_idx).round(4).tolist()

            # Trend decomposition (rolling mean & std)
            window = max(3, len(y) // 10)
            rolling_mean = pd.Series(y).rolling(window).mean().dropna().round(4).tolist()
            rolling_std  = pd.Series(y).rolling(window).std().dropna().round(4).tolist()

            # Detect monotonic trend
            kendall_tau, kendall_p = stats.kendalltau(X.flatten(), y)

            prog.update(t, description="Models fitted ✓")


        user_prompt = textwrap.dedent(f"""
            Target column: {target_col}
            Observations: {len(y)}
            Value range: [{float(y.min()):.4f}, {float(y.max()):.4f}]
            Mean: {float(y.mean()):.4f}

            Linear regression:
              R²:  {lin_r2:.4f}
              MSE: {lin_mse:.4f}
              Coefficient: {float(lin_model.coef_[0]):.4f}
              Intercept: {float(lin_model.intercept_):.4f}
              5-step forecast: {lin_forecast}

            Polynomial regression (degree 2):
              R²:  {poly_r2:.4f}
              MSE: {poly_mse:.4f}
              5-step forecast: {poly_forecast}

            Rolling window ({window}) mean (last 10): {rolling_mean[-10:]}
            Rolling window ({window}) std  (last 10): {rolling_std[-10:]}

            Kendall tau trend test:
              tau:   {kendall_tau:.4f}
              p-val: {kendall_p:.6f}
              Monotonic trend: {"Yes" if kendall_p < 0.05 else "No"}

            Top correlates from inferential agent:
            {json.dumps({k: v for k, v in inferential_result["correlations"].get(target_col, {}).items()
                          if k != target_col}, indent=2)}
        """)

        with Progress(SpinnerColumn(), TextColumn("[magenta]{task.description}"),
                      console=console) as prog:
            t = prog.add_task("Generating predictive report via Claude…")
            report = llm.call_claude(self.SYSTEM, user_prompt, max_tokens=1200)
            prog.update(t, description="Predictive report ready ✓")

        console.print(Panel(report, title="[bold magenta]Predictive Report[/bold magenta]",
                            border_style="magenta"))

        return {
            "agent": "PredictiveAgent",
            "target_col": target_col,
            "linear_r2": lin_r2,
            "poly_r2": poly_r2,
            "linear_forecast": lin_forecast,
            "poly_forecast": poly_forecast,
            "kendall_tau": kendall_tau,
            "kendall_p": kendall_p,
            "report": report,
        }

