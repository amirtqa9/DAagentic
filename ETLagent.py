import os
import json
import argparse
import textwrap
from datetime import datetime
from typing import Any, Union

import pandas as pd
import numpy as np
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
    def run(self, source: Union[str, pd.DataFrame], target: str) -> dict[str,Any]:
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
            df = raw.copy()

            # normalize column names
            df.columns = df.columns.str.strip().str.lower().str.replace(r"[\s\-]+", "_", regex=True)

            # drop duplicates
            num_of_duplicates = df.duplicated().sum()
            df.drop_duplicates()
            # convert to numric

            for col in df.columns:
                try:
                    df[col] = df.to_numeric(df[col])
                except(ValueError, TypeError):
                    pass

            ######### replace null with median

            num_of_nulls = raw.isnull().sum().sum()
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
            nulls_after = df.isnull().sum().sum()

            # flag iqr
            outliers_dict= dict[str,int]
            for col in numeric_cols:
                q1,q3= df[col].quantile(0.25), df[col].quantile(0.75)
                iqr = q3 - q1
                mask = (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
                if mask.sum() > 0:
                    outliers_dict[col] = int(mask.sum())

            prog.update(t, description="cleaning done")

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
            report = _call_claude(self.SYSTEM, user_prompt, max_tokens=1000)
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
        _section_header("INFERENTIAL AGENT", "blue")

        df: pd.DataFrame = etl_result["clean_df"]
        num_df = df.select_dtypes(include="number")

        with Progress(SpinnerColumn(), TextColumn("[blue]{task.description}"),console=console) as prog:
            t = prog.add_task("Computing statistics…")
            # descriptive
            desc =df.describe().to_dict()

            # coleration matrix
            corr_pearson = num_df.corr(method="pearson").round(decimals=3).to_dict()

            # Normality (Shapiro-Wilk, max 5000 rows)
            normality: dict[str, dict] = {}
            for col in num_df.columns:
                sample = num_df[col].dropna().sample(min(len(num_df), 5000),
                                                     random_state=42)
                stat, p = stats.shapiro(sample)
                normality[col] = {"statistic": round(float(stat), 4),
                                  "p_value": round(float(p), 4),
                                  "normal": bool(p > 0.05)}

            # One-sample t-test (H0: mean == 0)
            t_tests: dict[str, dict] = {}
            for col in num_df.columns:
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
            report = _call_claude(self.SYSTEM, user_prompt, max_tokens=1200)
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


class PredicativeAgent:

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
        _section_header("PREDICTIVE AGENT", "magenta")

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

            #linear regression
            lin_model = LinearRegression()
            lin_model.fit(X,y)
            lin_r2 = float(lin_model.score(X, y))
            lin_pred = lin_model.predict(X)
            lin_mse =float(np.mean((y - lin_pred)**2))

            #poly-linear regression
            poly_model = make_pipeline(PolynomialFeatures(2), LinearRegression())
            poly_model.fit(X,y)
            poly_r2 = float(poly_model.score(X, y))
            poly_pred = poly_model.predict(X)
            poly_mse = float(np.mean((y - poly_pred)**2))

            ## 5-step ahead forecast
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
            report = _call_claude(self.SYSTEM, user_prompt, max_tokens=1200)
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
            result = _call_claude(
                self.VALIDATION_SYSTEM,
                f"Agent: {agent_name}\n\nReport:\n{report}",
                max_tokens=100,
            )
            passed = result.strip().upper().startswith("PASS")
            return passed, result

        def run(self, source: Union[str, pd.DataFrame]) -> dict[str, Any]:
            _section_header("ORCHESTRATOR — PIPELINE START", "yellow")
            console.print(f"  [dim]Started at {datetime.now().strftime('%H:%M:%S')}[/dim]\n")

            results: dict[str, Any] = {}
            MAX_RETRIES = 1

            #__ ETL section

            for attempt in range(MAX_RETRIES + 1):
                passed, reason = self._validate("ETLAgent", etl_result["report"])
                if passed:
                    console.print(f"  [green]✓ ETL validation passed[/green]")
                    break
                console.print(f"  [red]✗ ETL validation failed ({reason}) — retrying…[/red]")
                if attempt < MAX_RETRIES:
                    etl_result =ETLagent.run(source)
            results["etl"] = etl_result

            #__ inferial section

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

            #__ predictive

            pred_agent = PredicativeAgent()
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

            _section_header("ORCHESTRATOR — SYNTHESIS", "yellow")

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
                5-step linear forecast:  {pred_result['linear_forecast']}
                5-step polynomial forecast: {pred_result['poly_forecast']}
                Significant monotonic trend: {"Yes" if pred_result['kendall_p'] < 0.05 else "No"}
            """)

            with Progress(SpinnerColumn(), TextColumn("[yellow]{task.description}"),
                          console=console) as prog:
                t = prog.add_task("Generating executive summary…")
                summary = _call_claude(self.SYNTHESIS_SYSTEM, synthesis_prompt, max_tokens=1500)
                prog.update(t, description="Executive summary ready ✓")

            results["summary"] = summary


            #___Final results

            console.print(Panel(
                summary,
                title="[bold yellow]EXECUTIVE SUMMARY — Combined Agent Report[/bold yellow]",
                border_style="yellow",
                padding=(1, 2),
            ))

            #__ metrics table

            table = Table(title="Pipeline Metrics", border_style="dim", show_lines=True)
            table.add_column("Agent", style="bold")
            table.add_column("Status")
            table.add_column("Key metric")

            etl_status = "ETL STATUS: OK" in etl_result["report"]
            inf_status = "INFERENTIAL STATUS: OK" in inf_result["report"]
            pred_status = "PREDICTIVE STATUS: OK" in pred_result["report"]

            table.add_row(
                "ETLAgent",
                "[green]OK[/green]" if etl_status else "[yellow]WARNING[/yellow]",
                f"Nulls filled: {etl_result['nulls_filled']} | Dupes removed: {etl_result['dupes_removed']}"
            )
            table.add_row(
                "InferentialAgent",
                "[green]OK[/green]" if inf_status else "[yellow]NOTE[/yellow]",
                f"Columns tested: {len(inf_result['t_tests'])}"
            )
            table.add_row(
                "PredictiveAgent",
                "[green]OK[/green]" if pred_status else "[yellow]LOW-CONFIDENCE[/yellow]",
                f"Target: {pred_result['target_col']} | Linear R²: {pred_result['linear_r2']:.3f} | Poly R²: {pred_result['poly_r2']:.3f}"
            )
            console.print(table)
            console.print(f"\n  [dim]Finished at {datetime.now().strftime('%H:%M:%S')}[/dim]\n")

            return results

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
            result = _call_claude(
                self.VALIDATION_SYSTEM,
                f"Agent: {agent_name}\n\nReport:\n{report}",
                max_tokens=100,
            )
            passed = result.strip().upper().startswith("PASS")
            return passed, result

    def run(self, source: Union[str, pd.DataFrame]) -> dict[str, Any]:
            _section_header("ORCHESTRATOR — PIPELINE START", "yellow")
            console.print(f"  [dim]Started at {datetime.now().strftime('%H:%M:%S')}[/dim]\n")

            results: dict[str, Any] = {}
            MAX_RETRIES = 1

            #__ ETL section

            for attempt in range(MAX_RETRIES + 1):
                passed, reason = self._validate("ETLAgent", etl_result["report"])
                if passed:
                    console.print(f"  [green]✓ ETL validation passed[/green]")
                    break
                console.print(f"  [red]✗ ETL validation failed ({reason}) — retrying…[/red]")
                if attempt < MAX_RETRIES:
                    etl_result =ETLagent.run(source)
            results["etl"] = etl_result

            #__ inferial section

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

            #__ predictive

            pred_agent = PredicativeAgent()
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

            _section_header("ORCHESTRATOR — SYNTHESIS", "yellow")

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
                5-step linear forecast:  {pred_result['linear_forecast']}
                5-step polynomial forecast: {pred_result['poly_forecast']}
                Significant monotonic trend: {"Yes" if pred_result['kendall_p'] < 0.05 else "No"}
            """)

            with Progress(SpinnerColumn(), TextColumn("[yellow]{task.description}"),
                          console=console) as prog:
                t = prog.add_task("Generating executive summary…")
                summary = _call_claude(self.SYNTHESIS_SYSTEM, synthesis_prompt, max_tokens=1500)
                prog.update(t, description="Executive summary ready ✓")

            results["summary"] = summary


            #___Final results

            console.print(Panel(
                summary,
                title="[bold yellow]EXECUTIVE SUMMARY — Combined Agent Report[/bold yellow]",
                border_style="yellow",
                padding=(1, 2),
            ))

            #__ metrics table

            table = Table(title="Pipeline Metrics", border_style="dim", show_lines=True)
            table.add_column("Agent", style="bold")
            table.add_column("Status")
            table.add_column("Key metric")

            etl_status = "ETL STATUS: OK" in etl_result["report"]
            inf_status = "INFERENTIAL STATUS: OK" in inf_result["report"]
            pred_status = "PREDICTIVE STATUS: OK" in pred_result["report"]

            table.add_row(
                "ETLAgent",
                "[green]OK[/green]" if etl_status else "[yellow]WARNING[/yellow]",
                f"Nulls filled: {etl_result['nulls_filled']} | Dupes removed: {etl_result['dupes_removed']}"
            )
            table.add_row(
                "InferentialAgent",
                "[green]OK[/green]" if inf_status else "[yellow]NOTE[/yellow]",
                f"Columns tested: {len(inf_result['t_tests'])}"
            )
            table.add_row(
                "PredictiveAgent",
                "[green]OK[/green]" if pred_status else "[yellow]LOW-CONFIDENCE[/yellow]",
                f"Target: {pred_result['target_col']} | Linear R²: {pred_result['linear_r2']:.3f} | Poly R²: {pred_result['poly_r2']:.3f}"
            )
            console.print(table)
            console.print(f"\n  [dim]Finished at {datetime.now().strftime('%H:%M:%S')}[/dim]\n")

            return results



def main():
    parser = argparse.ArgumentParser(description="Multi-agent ETL + analytics pipeline")
    parser.add_argument("--csv",  type=str, default=None, help="Path to CSV file")
    parser.add_argument("--json", type=str, default=None, help="Path to JSON file")
    args = parser.parse_args()

    if args.csv:
        source = args.csv
    elif args.json:
        source = args.json
    else:
        console.print("[dim]No data file specified — using built-in demo dataset.[/dim]\n")


    orchestrator = OrchestratorAgent()
    orchestrator.run(source)


if __name__ == "__main__":
    main()




















