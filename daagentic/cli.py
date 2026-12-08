"""Command-line interface."""
import argparse

from .agents import OrchestratorAgent
from . import llm
from .demo import make_demo_data
from .ui import console
from .validation import PipelineValidationError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-agent ETL + analytics pipeline")
    parser.add_argument("--csv",  type=str, default=None, help="Path to CSV file")
    parser.add_argument("--json", type=str, default=None, help="Path to JSON file")
    parser.add_argument("--llm-review", action="store_true",
                        help="Also ask Claude for an advisory second opinion on each report (extra API calls)")
    parser.add_argument("--outlier-policy", choices=["clip", "keep"], default="clip",
                        help="clip: winsorise to the IQR fences (default); keep: leave outliers in place")
    args = parser.parse_args(argv)

    if args.csv:
        source = args.csv
    elif args.json:
        source = args.json
    else:
        console.print("[dim]No data file specified — using built-in demo dataset.[/dim]\n")
        source = make_demo_data()

    orchestrator = OrchestratorAgent(llm_review=args.llm_review, outlier_policy=args.outlier_policy)
    try:
        orchestrator.run(source)
    except PipelineValidationError as e:
        console.print(f"\n[bold red]PIPELINE STOPPED[/bold red] at step [bold]{e.step}[/bold]:")
        for c in e.failures:
            console.print(f"  [red]✗ {c.name}[/red]: {c.detail}")
        return 1
    except llm.LLMNotConfigured as e:
        console.print(f"\n[bold red]CANNOT CONTINUE[/bold red]: {e}")
        return 2
    return 0
