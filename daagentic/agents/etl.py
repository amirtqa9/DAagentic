from __future__ import annotations

import json
import textwrap
from typing import Any

import pandas as pd
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from .. import llm
from ..cleaning import CleaningResult, clean
from ..ui import console, section_header


def load_source(source: str | pd.DataFrame) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()
    if source.endswith(".csv"):
        return pd.read_csv(source)
    if source.endswith(".json"):
        return pd.read_json(source)
    if source.endswith(".xlsx"):
        return pd.read_excel(source)
    if source.endswith(".xml"):
        return pd.read_xml(source)
    raise ValueError(f"Unsupported file type: {source}")


class ETLAgent:
    """Cleans the data deterministically (see cleaning.py); Claude only writes the narrative.

    `analyze()` does all the data work and makes no LLM call, `narrate()` asks Claude to
    describe the result, `run()` does both.
    """

    SYSTEM = textwrap.dedent("""
          You are the ETL Agent in a multi-agent data pipeline.
          You receive a JSON snapshot of a raw dataset along with
          descriptive statistics. Your job is to:

          1. Identify data-quality issues (nulls, duplicates, type
             inconsistencies, outliers flagged by IQR).
          2. Describe the transformations that were applied.
          3. Summarise the clean dataset (shape, columns, dtypes, value ranges).
          4. Flag anything that downstream agents should be aware of.

          Be concise but specific. Use plain English, no markdown tables.
          End with a one-sentence "ETL STATUS: OK" or "ETL STATUS: WARNING – <reason>".
      """)

    def analyze(self, source: str | pd.DataFrame, outlier_policy: str = "clip") -> dict[str, Any]:
        raw = load_source(source)
        res: CleaningResult = clean(raw, outlier_policy=outlier_policy)
        return {
            "agent": "ETLAgent",
            "clean_df": res.clean_df,
            "raw_shape": res.raw_shape,
            "dupes_removed": res.dupes_removed,
            "nulls_before": res.nulls_before,
            "nulls_filled": res.nulls_filled,
            "outlier_flags": res.outlier_flags,
            "outlier_bounds": res.outlier_bounds,
            "outlier_policy": res.outlier_policy,
            "imputed_values": res.imputed_values,
            "column_types": res.column_types,
            "time_col": res.time_col,
            "dropped_columns": res.dropped_columns,
            "raw_null_rates": res.raw_null_rates,
            "report": "",
        }

    def narrate(self, result: dict[str, Any]) -> str:
        df: pd.DataFrame = result["clean_df"]
        snapshot = df.head(5).to_json(orient="records", indent=2, date_format="iso")
        describe = df.describe(include="all").to_json(indent=2, date_format="iso")

        user_prompt = textwrap.dedent(f"""
                   Raw shape  : {result['raw_shape']}
                   Clean shape: {df.shape}
                   Duplicates removed: {result['dupes_removed']}
                   Missing numeric values filled (median of non-outlier values): {result['nulls_filled']}
                   Fill values: {json.dumps(result['imputed_values'])}
                   Outlier counts (IQR, detected before imputation) per column: {json.dumps(result['outlier_flags'])}
                   Outlier policy: {result['outlier_policy']}
                   Column types: {json.dumps(result['column_types'])}
                   Dropped (all-empty) columns: {result['dropped_columns']}

                   First 5 rows (clean):
                   {snapshot}

                   Descriptive stats:
                   {describe}
               """)

        with Progress(SpinnerColumn(), TextColumn("[green]{task.description}"),
                      console=console) as prog:
            t = prog.add_task("Generating ETL report via Claude…")
            report = llm.call_claude(self.SYSTEM, user_prompt, max_tokens=1000)
            prog.update(t, description="ETL report ready ✓")

        console.print(Panel(report, title="[bold green]ETL Report[/bold green]",
                            border_style="green"))
        return report

    def run(self, source: str | pd.DataFrame) -> dict[str, Any]:
        section_header("ETL AGENT", "green")
        result = self.analyze(source)
        console.print(f"Raw shape [yellow]  {result['raw_shape']} [/yellow]  →  "
                      f"clean [yellow]{result['clean_df'].shape}[/yellow]")
        result["report"] = self.narrate(result)
        return result
