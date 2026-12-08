"""Backward-compatible entrypoint: `python ETLagent.py` still runs the pipeline.

The implementation lives in the `daagentic` package.
"""
import sys

from daagentic.agents import ETLAgent, InferentialAgent, OrchestratorAgent, PredictiveAgent  # noqa: F401
from daagentic.cli import main
from daagentic.demo import make_demo_data as _make_demo_data  # noqa: F401

ETLagent = ETLAgent  # old class name

if __name__ == "__main__":
    sys.exit(main())
