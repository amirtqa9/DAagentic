# Agentic Data Analytics Pipeline

A multi-agent analytics pipeline. Feed it a dataset and it cleans the data, runs statistical tests, fits trend models and forecasts. All numbers are computed **deterministically** in plain pandas / SciPy / scikit-learn and every step is **checked against the data**; Claude is used to write the narrative reports and the executive summary.

---

## Overview

```
Input Data
    │
    ▼
┌─────────────┐
│  ETL Agent  │  Types, duplicates, outliers (before imputation), median imputation
└──────┬──────┘
       │   ✔ data checks
       ▼
┌──────────────────────┐
│  Inferential Agent   │  Correlations, normality, group comparisons + effect sizes
└──────────┬───────────┘
           │   ✔ data checks
           ▼
┌─────────────────────┐
│  Predictive Agent   │  Linear & polynomial trend on the Month axis, 5-period forecast
└──────────┬──────────┘
           │   ✔ data checks
           ▼
┌───────────────────────┐
│  Orchestrator Agent   │  Stops on a failed check, then Claude narrates + summarises
└───────────────────────┘
```

The run has two phases:

1. **Data phase (no LLM, no cost).** ETL → Inferential → Predictive are computed and validated. If any check fails, the pipeline stops with a clear message and a non-zero exit code **before any Claude call is made**.
2. **Narrative phase (Claude).** Claude writes one report per step and an executive summary from the already-verified numbers.

## What "validation" means here

Each step has deterministic checks (`daagentic/validation.py`). A step passes only if all of its checks pass:

| Step | Checks |
|------|--------|
| ETL | schema (numeric columns exist, dtypes as inferred, time column is datetime), row counts (`raw − duplicates = clean`), null rates (no raw column > 50 % empty, no numeric nulls after imputation), value ranges (finite, inside the IQR fences when clipping), outliers handled (fill values not driven by outliers), time column sorted |
| Inferential | numeric columns covered, p-values in [0, 1] and adjusted ≥ raw, every comparison has an effect size, Shapiro p-values valid |
| Predictive | forecast horizon is 5 periods, forecast values finite and plausible (within 5× the observed range), target is numeric, the forecast uses the data's time column, R² / Kendall values valid |

A failed check raises `PipelineValidationError` (the CLI prints the failed checks and exits with status 1). Deterministic steps are not retried, because they would give the same answer again.

Claude's output only gets a **structural** check (non-empty, ends with the `… STATUS:` line). If that fails the narrative is retried (`MAX_RETRIES`, default 1) and the pipeline stops if it still fails.

An optional **second opinion** from Claude (`--llm-review`) grades each report PASS/FAIL. It is stored in the results as `llm_review` and shown in the terminal, but it is advisory and never decides whether the pipeline continues. It costs three extra API calls and is off by default.

---

## Agents

### ETL Agent
- Normalises column names (lowercase, underscores) and drops duplicate rows
- Infers a type per column: numeric, datetime (e.g. `Month`) or categorical (e.g. `Region`). Only columns where ≥ 80 % of the values parse are converted, so text columns are never wiped out
- Detects outliers with the IQR rule (1.5 × IQR) **before** imputation
- Fills missing numeric values with the **median of the non-missing, non-outlier values**
- Outlier policy: `clip` (default, winsorise to the IQR fences) or `keep` (leave them, only report)
- Columns that are entirely empty are dropped and reported

### Inferential Agent
- Descriptive statistics and a Pearson correlation matrix for the numeric columns
- Shapiro-Wilk normality tests (up to 5,000 rows sampled; skipped for columns that are too short or constant)
- Group comparisons, each with an effect size:
  - across the levels of every categorical column (e.g. `Region`): Welch t-test + Mann-Whitney U for 2 groups; one-way ANOVA + Kruskal-Wallis (and pairwise Welch tests) for 3+ groups
  - first half vs second half of the time range
  - effect sizes: Cohen's d, rank-biserial correlation, η², ε²
  - p-values are adjusted with Benjamini-Hochberg within each test type; `significant` uses the adjusted p

### Predictive Agent
- Target column: the numeric column with the largest variance by default (`PredictiveAgent().analyze(..., target="churn_rate")` to choose another)
- Uses the real time column as the index: rows sorted, duplicate periods averaged, put on a regular grid (monthly for the demo; daily/weekly/quarterly/yearly are detected too), missing periods linearly interpolated and counted. Without a datetime column it falls back to row order and says so
- Linear and degree-2 polynomial trend, 5-period forecast labelled with the real periods (e.g. `2025-01`)
- Hold-out check: refit without the last periods and report each model's MAE
- Rolling mean/std and a Kendall tau trend test
- Series with fewer than 8 observations, constant or non-finite values stop the pipeline with a clear error

### Orchestrator Agent
- Runs the data phase, validates every step, then the narrative phase and the executive summary
- Prints the data checks and a final metrics table

---

## Project layout

```
ETLagent.py              thin entrypoint (python ETLagent.py still works)
daagentic/
  cleaning.py            type inference, outliers, imputation
  stats.py               descriptive stats, normality, group comparisons, effect sizes
  forecast.py            time axis, trend models, forecast, hold-out
  validation.py          deterministic checks per step
  llm.py                 lazy Anthropic client (no API key needed to import)
  config.py              MODEL, MAX_RETRIES
  demo.py                built-in demo dataset
  cli.py                 argument parsing and exit codes
  agents/                ETL, Inferential, Predictive, Orchestrator
tests/                   pytest suite (the LLM is always mocked)
```

---

## Quickstart

### 1. Install dependencies

```bash
python3 -m pip install -r requirements.txt
```

### 2. Set your API key

```bash
export ANTHROPIC_API_KEY=your_key_here
```

The key is only needed for the narrative phase; the data phase and its checks run without it.

### 3. Run the pipeline

```bash
# Use the built-in demo dataset (60-month synthetic sales data)
python ETLagent.py

# Pass a CSV or JSON file
python ETLagent.py --csv path/to/data.csv
python ETLagent.py --json path/to/data.json

# Options
python ETLagent.py --outlier-policy keep   # report outliers but do not clip them
python ETLagent.py --llm-review            # advisory Claude second opinion per report
```

Exit status: `0` success, `1` a data check failed (pipeline stopped), `2` API key missing.

### 4. Run the tests

```bash
python3 -m pip install -r requirements-dev.txt
python3 -m pytest
```

No test calls the Anthropic API; the LLM is replaced by a recording fake.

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
from daagentic import OrchestratorAgent, make_demo_data
from daagentic.validation import PipelineValidationError
import pandas as pd

orchestrator = OrchestratorAgent()          # OrchestratorAgent(llm_review=True, outlier_policy="keep")

try:
    results = orchestrator.run("my_data.csv")          # or a DataFrame, or make_demo_data()
except PipelineValidationError as e:
    print(e.step, [c.name for c in e.failures])

etl_report  = results["etl"]["report"]
inf_report  = results["inferential"]["report"]
pred_report = results["predictive"]["report"]
summary     = results["summary"]
checks      = results["validation"]                    # every deterministic check and its detail
```

Each agent can also be used without Claude: `ETLAgent().analyze(df)`, `InferentialAgent().analyze(etl)` and `PredictiveAgent().analyze(etl, inf)` do the data work and make no LLM call. The old `from ETLagent import OrchestratorAgent, _make_demo_data` import still works.

---

## Output Structure

`orchestrator.run()` returns a dict with the following keys:

```python
{
    "etl": {
        "agent": "ETLAgent",
        "clean_df": pd.DataFrame,
        "raw_shape": tuple[int, int],
        "dupes_removed": int,
        "nulls_before": int,
        "nulls_filled": int,
        "imputed_values": dict[str, float],       # median of non-outlier values per column
        "outlier_flags": dict[str, int],          # detected before imputation
        "outlier_bounds": dict[str, tuple],       # IQR fences
        "outlier_policy": "clip" | "keep",
        "column_types": dict[str, str],           # numeric / datetime / categorical
        "time_col": str | None,
        "dropped_columns": list[str],
        "report": str,
    },
    "inferential": {
        "agent": "InferentialAgent",
        "numeric_columns": list[str],
        "descriptive": dict,
        "correlations": dict,
        "normality": dict,
        "comparisons": list[dict],   # family, column, groups, test, statistic, p_value,
                                     # p_adjusted, effect_name, effect_size, significant, n
        "report": str,
    },
    "predictive": {
        "agent": "PredictiveAgent",
        "target_col": str,
        "time_index_source": str,
        "freq": "M" | "D" | ... | None,
        "n_obs": int,
        "forecast_index": list[str],      # e.g. ["2025-01", ...]
        "linear_r2": float, "poly_r2": float,
        "linear_forecast": list[float], "poly_forecast": list[float],
        "holdout": {"linear_mae": float, "poly_mae": float, "periods": int} | None,
        "kendall_tau": float, "kendall_p": float,
        "report": str,
    },
    "validation": {"etl": [...], "inferential": [...], "predictive": [...]},
    "summary": str,
}
```

---

## Demo Dataset

When run with no arguments, the pipeline uses a built-in 60-row synthetic monthly sales dataset (`make_demo_data()`) with intentional imperfections injected for demonstration:

- **Columns:** Month, Revenue, Units Sold, CAC, Churn Rate, Region
- **Imperfections:** 5 missing Revenue values, 3 missing Units Sold values, 1 revenue outlier (250k spike), 2 duplicate rows

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `anthropic` | Claude API client |
| `pandas` | Data loading and transformation |
| `numpy` | Numerical operations |
| `scipy` | Shapiro-Wilk, Welch / Mann-Whitney / ANOVA / Kruskal, Kendall tau |
| `scikit-learn` | Linear and polynomial regression |
| `rich` | Terminal output — panels, tables, spinners |
| `pytest` | Tests (dev only) |

---

## Configuration

Model and retry behaviour live in `daagentic/config.py`:

```python
MODEL       = "claude-sonnet-4-20250514"  # swap to any Claude model
MAX_RETRIES = 1                           # retries for an unusable Claude narrative
```

---

## Notes and limitations

- Missing values are imputed with the column median; for strongly trending series this is crude (a time-aware interpolation would be better).
- Clipping outliers to the IQR fences is a modelling choice. Use `--outlier-policy keep` to leave them in place; they are reported either way.
- The in-sample R² of a trend model is optimistic; use the hold-out MAE to compare the linear and polynomial models. Polynomial forecasts can extrapolate badly.
- The "first half vs second half" comparison on a trending series will almost always be significant; it measures the trend, not an intervention.
- Non-numeric columns are kept through the pipeline. Categorical columns with 2 to 10 levels are used as grouping variables; others are ignored.
- The Inferential Agent samples up to 5,000 rows for Shapiro-Wilk (`random_state=42`).
