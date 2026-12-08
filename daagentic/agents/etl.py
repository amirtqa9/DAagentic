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


class ETLAgent:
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

    def run(self, source: str | pd.DataFrame) -> dict[str, Any]:
        section_header("ETL AGENT", "green")
        with Progress(SpinnerColumn(), TextColumn("[green]{task.description}"), console=console) as prog:
            t = prog.add_task("Loading data...")
            if isinstance(source, pd.DataFrame):
                raw = source.copy()
            elif source.endswith(".csv"):
                raw = pd.read_csv(source)
            elif source.endswith(".json"):
                raw = pd.read_json(source)

            elif source.endswith(".xlsx"):
                raw = pd.read_excel(source)

            elif source.endswith(".xml"):
                raw = pd.read_xml(source)
            else:
                raise ValueError(f"Unsupported file type: {source}")
            prog.update(t, description="Data loaded ✓")

        console.print(f"Raw shape [yellow]  {raw.shape} [/yellow]")

        with Progress(SpinnerColumn(), TextColumn("[yellow]{task.description}"), console=console) as prog:
            t = prog.add_task("Transforming data...")
            df = raw.copy()

            # normalize column names
            df.columns = df.columns.str.strip().str.lower().str.replace(r"[\s\-]+", "_", regex=True)

            # drop duplicates
            num_of_duplicates = df.duplicated().sum()
            df = df.drop_duplicates()

            # convert to numeric
            for col in df.columns:
                try:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                except (ValueError, TypeError):
                    pass

            # replace nulls with mean
            num_of_nulls = df.isnull().sum().sum()
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
            nulls_after = df.isnull().sum().sum()

            # flag IQR outliers
            outliers_dict: dict[str, int] = {}
            for col in numeric_cols:
                q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
                iqr = q3 - q1
                mask = (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
                if mask.sum() > 0:
                    outliers_dict[col] = int(mask.sum())

            prog.update(t, description="Cleaning done ✓")

        snapshot = df.head(5).to_json(orient="records", indent=2)
        describe = df.describe(include="all").to_json(indent=2)

        user_prompt = textwrap.dedent(f"""
                   Raw shape  : {raw.shape}
                   Clean shape: {df.shape}
                   Duplicates removed: {num_of_duplicates}
                   Null values before / after fill: {num_of_nulls} / {nulls_after}
                   Outlier counts (IQR) per column: {json.dumps(outliers_dict)}
                   Columns & dtypes: {df.dtypes.to_dict()}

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

        return {
            "agent": "ETLAgent",
            "clean_df": df,
            "dupes_removed": num_of_duplicates,
            "nulls_filled": num_of_nulls - nulls_after,
            "outlier_flags": outliers_dict,
            "report": report,
        }
