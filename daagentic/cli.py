"""Command-line interface."""
import argparse

from .agents import OrchestratorAgent
from .demo import make_demo_data
from .ui import console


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
        source = make_demo_data()

    orchestrator = OrchestratorAgent()
    orchestrator.run(source)
