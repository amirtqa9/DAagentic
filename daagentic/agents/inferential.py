from __future__ import annotations

import json
import textwrap
from typing import Any

import pandas as pd
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from .. import llm, stats
from ..ui import console, section_header


class InferentialAgent:
    """
    Responsibilities
    ─────────────────
    • Descriptive statistics and Pearson correlations for numeric columns
    • Shapiro-Wilk normality tests (skipped for columns that are too short or constant)
    • Group comparisons with effect sizes: across the levels of each categorical column
      (e.g. Region) and first half vs second half of the time range, using Welch t-test /
      Mann-Whitney U (2 groups) or ANOVA / Kruskal-Wallis (3+ groups), p-values adjusted
      with Benjamini-Hochberg
    • Claude writes the narrative; every number comes from `stats.py`
    """

    SYSTEM = textwrap.dedent("""
        You are the Inferential Analysis Agent in a multi-agent data pipeline.
        You receive pre-computed statistical results (descriptive stats,
        correlations, normality tests, group comparisons with effect sizes).
        Your job is to:

        1. Highlight the most important statistical patterns and relationships.
        2. Interpret correlation strength (weak < 0.3, moderate 0.3-0.7, strong > 0.7).
        3. Note which columns are normally distributed and which are not.
        4. Report group differences that are significant after p-value adjustment
           (p_adjusted < 0.05) together with their effect size, and say when a
           difference is statistically significant but small in size.
        5. Surface any surprising or noteworthy findings.

        Be analytical and precise. No markdown tables. Bullet points are fine.
        End with "INFERENTIAL STATUS: OK" or "INFERENTIAL STATUS: NOTE – <caveat>".
    """)

    def analyze(self, etl_result: dict) -> dict[str, Any]:
        df: pd.DataFrame = etl_result["clean_df"]
        types = etl_result.get("column_types")
        num_cols = stats.numeric_columns(df, types)
        num_df = df[num_cols]
        comparisons = stats.group_comparisons(df, types or {}, etl_result.get("time_col")) if types else []
        return {
            "agent": "InferentialAgent",
            "numeric_columns": num_cols,
            "descriptive": stats.descriptive(num_df),
            "correlations": stats.correlations(num_df),
            "normality": stats.normality(num_df),
            "comparisons": comparisons,
            "report": "",
        }

    def narrate(self, result: dict[str, Any], n_rows: int) -> str:
        user_prompt = textwrap.dedent(f"""
                       Numeric columns: {result['numeric_columns']}
                       Rows: {n_rows}

                       Descriptive statistics:
                       {json.dumps(result['descriptive'], indent=2)}

                       Pearson correlation matrix:
                       {json.dumps(result['correlations'], indent=2)}

                       Shapiro-Wilk normality tests:
                       {json.dumps(result['normality'], indent=2)}

                       Group comparisons (Welch t / Mann-Whitney for 2 groups, ANOVA / Kruskal-Wallis
                       for 3+, p_adjusted = Benjamini-Hochberg within each test type):
                       {json.dumps(result['comparisons'], indent=2)}
                   """)

        with Progress(SpinnerColumn(), TextColumn("[blue]{task.description}"),
                      console=console) as prog:
            t = prog.add_task("Generating inferential report via Claude…")
            report = llm.call_claude(self.SYSTEM, user_prompt, max_tokens=1200)
            prog.update(t, description="Inferential report ready ✓")

        console.print(Panel(report, title="[bold blue]Inferential Report[/bold blue]",
                            border_style="blue"))
        return report

    def run(self, etl_result: dict) -> dict[str, Any]:
        section_header("INFERENTIAL AGENT", "blue")
        with Progress(SpinnerColumn(), TextColumn("[blue]{task.description}"), console=console) as prog:
            t = prog.add_task("Computing statistics…")
            result = self.analyze(etl_result)
            prog.update(t, description="Statistics computed ✓")
        result["report"] = self.narrate(result, len(etl_result["clean_df"]))
        return result
