import os
import json
import argparse
import textwrap
from datetime import datetime
from typing import Any

import pandas as pd
import numpy as np
from pygments.styles.dracula import yellow
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

import anthropic
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich import print as rprint

console = Console()
client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY from env
MODEL  = "claude-sonnet-4-20250514"

def _call_claude(system:str, content:str, max_tokens: int = 1500) -> str:
    response = client.messages.create(
        model = MODEL,
        max_tokens= max_tokens,
        system= system,
        messages=[{'role': 'user', 'content': 'content'}]

    )
    return response[0].text.strip()
def _section_header(title:str, color:str = 'cyan') -> None:
    console.print(f"\n[bold{color}]{('_'*60)}[/bold{color}]")
    console.print(f"[bold{color}]  {title} [/bold{color}]")
    console.print(f"\n[bold{color}]{('_'*60)}[/bold{color}]")

class ETLagent:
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
    def run(self, source: str or pd.DataFrame, target: str) -> dict[str,Any]:
        _section_header("ETL agent","green")
        with Progress(SpinnerColumn(), TextColumn("[Green]{task.description}"), console=console ) as prog:
            t = prog.add_task("loading data...")
            if isinstance(source, pd.DataFrame):
                raw=source.copy()
            elif source.endswith(".csv"):
                raw=pd.read_csv(source)
            elif source.endswith(".json"):
                raw=pd.read_json(source)
            elif source.endswith(".docx"):
                raw = pd.read_excel(source)
            elif source.endswith(".xlm"):
                raw = pd.read_xml(source)
            else:
                raise ValueError(f"Unsupported file type: {source}")
            prog.update(t, description="data loaded")
        console.print(f"Raw shape [yellow]  {raw.shape} [/yellow]")

        with Progress(SpinnerColumn(), TextColumn("[Yellow]{task.description}"), console=console ) as prog:
            t = prog.add_task("Transforming data...")
            #replace null with median
            num_of_nulls = raw.isnull().sum().sum()








