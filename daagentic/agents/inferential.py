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


class InferentialAgent:
    """
    Responsibilities
    ─────────────────
    • Compute descriptive statistics for every numeric column
    • Run Pearson / Spearman correlations between all numeric pairs
    • Perform Shapiro-Wilk normality tests
    • Run one-sample t-tests (H0: column mean == 0)
    • Return findings + Claude-written inferential narrative
    """

    SYSTEM = textwrap.dedent("""
        You are the Inferential Analysis Agent in a multi-agent data pipeline.
        You receive pre-computed statistical results (descriptive stats,
        correlations, normality tests, t-tests). Your job is to:

        1. Highlight the most important statistical patterns and relationships.
        2. Interpret correlation strength (weak < 0.3, moderate 0.3-0.7, strong > 0.7).
        3. Note which columns are normally distributed and which are not.
        4. Identify statistically significant t-test results (p < 0.05).
        5. Surface any surprising or noteworthy findings.

        Be analytical and precise. No markdown tables. Bullet points are fine.
        End with "INFERENTIAL STATUS: OK" or "INFERENTIAL STATUS: NOTE – <caveat>".
    """)

    def run(self, etl_result: dict) -> dict[str, Any]:
        section_header("INFERENTIAL AGENT", "blue")

        df: pd.DataFrame = etl_result["clean_df"]
        num_df = df.select_dtypes(include="number")

        with Progress(SpinnerColumn(), TextColumn("[blue]{task.description}"), console=console) as prog:
            t = prog.add_task("Computing statistics…")

            # descriptive
            desc = num_df.describe().to_dict()

            # correlation matrix
            corr_pearson = num_df.corr(method="pearson").round(decimals=3).to_dict()

            # Normality (Shapiro-Wilk, max 5000 rows); needs 3+ distinct observations
            normality: dict[str, dict] = {}
            for col in num_df.columns:
                values = num_df[col].dropna()
                if len(values) < 3 or values.nunique() < 2:
                    normality[col] = {"statistic": None, "p_value": None, "normal": None,
                                      "note": "skipped: fewer than 3 observations or constant column"}
                    continue
                sample = values.sample(min(len(values), 5000), random_state=42)
                stat, p = stats.shapiro(sample)
                normality[col] = {"statistic": round(float(stat), 4),
                                  "p_value": round(float(p), 4),
                                  "normal": bool(p > 0.05)}

            # One-sample t-test (H0: mean == 0)
            t_tests: dict[str, dict] = {}
            for col in num_df.columns:
                if num_df[col].dropna().nunique() < 2:
                    continue
                t_stat, p_val = stats.ttest_1samp(num_df[col].dropna(), 0)
                t_tests[col] = {"t_statistic": round(float(t_stat), 4),
                                "p_value": round(float(p_val), 6),
                                "significant": bool(p_val < 0.05)}

            prog.update(t, description="Statistics computed ✓")

        user_prompt = textwrap.dedent(f"""
                       Numeric columns: {list(num_df.columns)}
                       Rows: {len(df)}

                       Descriptive statistics:
                       {json.dumps(desc, indent=2)}

                       Pearson correlation matrix:
                       {json.dumps(corr_pearson, indent=2)}

                       Shapiro-Wilk normality tests:
                       {json.dumps(normality, indent=2)}

                       One-sample t-tests (H0: mean == 0):
                       {json.dumps(t_tests, indent=2)}
                   """)

        with Progress(SpinnerColumn(), TextColumn("[blue]{task.description}"),
                      console=console) as prog:
            t = prog.add_task("Generating inferential report via Claude…")
            report = llm.call_claude(self.SYSTEM, user_prompt, max_tokens=1200)
            prog.update(t, description="Inferential report ready ✓")

        console.print(Panel(report, title="[bold blue]Inferential Report[/bold blue]",
                            border_style="blue"))

        return {
            "agent": "InferentialAgent",
            "descriptive": desc,
            "correlations": corr_pearson,
            "normality": normality,
            "t_tests": t_tests,
            "report": report,
        }
