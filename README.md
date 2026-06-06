# Agentic Data Analytics Pipeline

A multi-agent analytics pipeline powered by Claude. Feed it a dataset and it automatically cleans the data, runs statistical analysis, builds predictive models, and synthesises everything into an executive summary — all driven by a chain of specialised AI agents.

---

## Overview

The pipeline chains four agents, each with a focused responsibility:

```
Input Data
    │
    ▼
┌─────────────┐
│  ETL Agent  │  Clean, normalise, fill nulls, flag outliers
└──────┬──────┘
       │
       ▼
┌──────────────────────┐
│  Inferential Agent   │  Correlations, normality tests, t-tests
└──────────┬───────────┘
           │
           ▼
┌─────────────────────┐
│  Predictive Agent   │  Linear & polynomial regression, forecasting
└──────────┬──────────┘
           │
           ▼
┌───────────────────────┐
│  Orchestrator Agent   │  Validates each agent, synthesises summary
└───────────────────────┘
```

Each specialist agent generates a Claude-written narrative report. The Orchestrator validates every report (PASS / FAIL) with automatic retry, then produces a unified executive summary and a terminal metrics table.

---

## Agents

### ETL Agent
- Normalises column names (lowercase, underscores)
- Drops duplicate rows
- Coerces columns to numeric where possible
- Fills nulls with column means
- Flags outliers per column using the IQR method
- Outputs a Claude-written ETL report with status

### Inferential Agent
- Computes descriptive statistics for all numeric columns
- Builds a Pearson correlation matrix
- Runs Shapiro-Wilk normality tests (up to 5,000 rows sampled)
- Runs one-sample t-tests (H₀: column mean = 0)
- Outputs a Claude-written inferential report with status

### Predictive Agent
- Auto-selects the highest-variance numeric column as the target
- Fits linear and polynomial (degree-2) regression against a time index
- Generates 5-step ahead forecasts for both models
- Computes rolling mean and standard deviation
- Runs Kendall tau test for monotonic trend
- Outputs a Claude-written predictive report with status

### Orchestrator Agent
- Runs the full pipeline in order: ETL → Inferential → Predictive
- Validates each agent report via Claude (PASS / FAIL + reason)
- Retries failed agents automatically (1 retry by default)
- Synthesises all three reports into a 300–400 word executive summary
- Prints a final metrics table to the terminal

---

## Quickstart

### 1. Install dependencies

```bash
pip install anthropic pandas numpy scipy scikit-learn rich
```

### 2. Set your API key

```bash
export ANTHROPIC_API_KEY=your_key_here
```

### 3. Run the pipeline

```bash
# Use the built-in demo dataset (60-row synthetic sales data)
python agentic_pipeline.py

# Pass a CSV
python agentic_pipeline.py --csv path/to/data.csv

# Pass a JSON file
python agentic_pipeline.py --json path/to/data.json
```

---

## Supported Input Formats

| Format | Flag | Notes |
|--------|------|-------|
| CSV | `--csv` | Standard comma-separated |
| JSON | `--json` | Flat or records-oriented |
| Excel | *(programmatic only)* | `.xlsx` via `pd.read_excel` |
| XML | *(programmatic only)* | `.xml` via `pd.read_xml` |
| DataFrame | *(programmatic only)* | Pass a `pd.DataFrame` directly |

---

## Programmatic Usage

```python
from agentic_pipeline import OrchestratorAgent, _make_demo_data
import pandas as pd

# From a file path
orchestrator = OrchestratorAgent()
results = orchestrator.run("my_data.csv")

# From a DataFrame
df = pd.read_csv("my_data.csv")
results = orchestrator.run(df)

# From the built-in demo dataset
results = orchestrator.run(_make_demo_data())

# Access individual agent results
etl_report   = results["etl"]["report"]
inf_report   = results["inferential"]["report"]
pred_report  = results["predictive"]["report"]
summary      = results["summary"]
```

---

## Output Structure

`orchestrator.run()` returns a dict with the following keys:

```python
{
    "etl": {
        "agent": "ETLAgent",
        "clean_df": pd.DataFrame,
        "dupes_removed": int,
        "nulls_filled": int,
        "outlier_flags": dict[str, int],
        "report": str,
    },
    "inferential": {
        "agent": "InferentialAgent",
        "descriptive": dict,
        "correlations": dict,
        "normality": dict,
        "t_tests": dict,
        "report": str,
    },
    "predictive": {
        "agent": "PredictiveAgent",
        "target_col": str,
        "linear_r2": float,
        "poly_r2": float,
        "linear_forecast": list[float],
        "poly_forecast": list[float],
        "kendall_tau": float,
        "kendall_p": float,
        "report": str,
    },
    "summary": str,
}
```

---

## Demo Dataset

When run with no arguments, the pipeline uses a built-in 60-row synthetic monthly sales dataset (`_make_demo_data()`) with intentional imperfections injected for demonstration:

- **Columns:** Month, Revenue, Units Sold, CAC, Churn Rate, Region
- **Imperfections:** 5 missing Revenue values, 3 missing Units Sold values, 1 revenue outlier (250k spike), 2 duplicate rows

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `anthropic` | Claude API client |
| `pandas` | Data loading and transformation |
| `numpy` | Numerical operations |
| `scipy` | Shapiro-Wilk, t-tests, Kendall tau |
| `scikit-learn` | Linear and polynomial regression |
| `rich` | Terminal output — panels, tables, spinners |

---

## Configuration

The model and retry behaviour can be changed at the top of `agentic_pipeline.py`:

```python
MODEL       = "claude-sonnet-4-20250514"  # swap to any Claude model
MAX_RETRIES = 1                           # set inside OrchestratorAgent.run()
```

---

## Notes

- The Predictive Agent uses the row index as a time proxy. For real time-series data, consider replacing this with an actual datetime feature.
- The Inferential Agent samples up to 5,000 rows for Shapiro-Wilk (which has an upper limit); larger datasets are sampled randomly with `random_state=42` for reproducibility.
- Non-numeric columns are preserved through the pipeline but are excluded from statistical analysis.
- The `Region` column in the demo dataset will be dropped from numeric analysis since `pd.to_numeric` coercion on string values produces NaN and the column is excluded by `select_dtypes`.
