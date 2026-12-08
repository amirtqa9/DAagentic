"""Deterministic validation of every pipeline step. No LLM calls in here.

Each validator inspects the actual data / numbers a step produced and returns a list of
named checks. A step passes only if every check passes; the orchestrator stops the
pipeline when a step fails.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype

MAX_RAW_NULL_RATE = 0.5   # a column more than half empty in the raw data fails the null-rate check
TOL = 1e-9


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


class PipelineValidationError(RuntimeError):
    """A pipeline step failed validation; the pipeline stops instead of carrying on."""

    def __init__(self, step: str, failures: list[Check]):
        self.step = step
        self.failures = failures
        lines = "; ".join(f"{c.name}: {c.detail}" for c in failures)
        super().__init__(f"{step} failed validation - {lines}")


def failures(checks: list[Check]) -> list[Check]:
    return [c for c in checks if not c.passed]


def require(step: str, checks: list[Check]) -> list[Check]:
    bad = failures(checks)
    if bad:
        raise PipelineValidationError(step, bad)
    return checks


# ── ETL ───────────────────────────────────────────────────────────────────────

def validate_etl(r: dict, max_raw_null_rate: float = MAX_RAW_NULL_RATE) -> list[Check]:
    df: pd.DataFrame = r["clean_df"]
    types: dict[str, str] = r["column_types"]
    num_cols = [c for c, k in types.items() if k == "numeric"]
    checks: list[Check] = []

    # schema
    problems = []
    if not num_cols:
        problems.append("no numeric columns left to analyse")
    for c in types:
        if c not in df.columns:
            problems.append(f"column '{c}' missing from clean data")
    for c in num_cols:
        if c in df.columns and not is_numeric_dtype(df[c]):
            problems.append(f"'{c}' is not numeric")
    if r["time_col"] and not is_datetime64_any_dtype(df[r["time_col"]]):
        problems.append(f"time column '{r['time_col']}' is not datetime")
    checks.append(Check("schema", not problems, "; ".join(problems) or f"{len(df.columns)} columns, types as inferred"))

    # row counts
    raw_rows = r["raw_shape"][0]
    expected = raw_rows - r["dupes_removed"]
    ok = len(df) > 0 and len(df) == expected
    checks.append(Check("row_counts", ok,
                        f"raw {raw_rows} - {r['dupes_removed']} duplicates = {expected}, clean has {len(df)}"))

    # null rates
    bad_raw = {c: round(v, 3) for c, v in r["raw_null_rates"].items() if v > max_raw_null_rate}
    left = {c: int(df[c].isna().sum()) for c in num_cols if c in df.columns and df[c].isna().any()}
    ok = not bad_raw and not left
    detail = []
    if bad_raw:
        detail.append(f"raw null rate above {max_raw_null_rate:.0%}: {bad_raw}")
    if left:
        detail.append(f"nulls remain after imputation: {left}")
    checks.append(Check("null_rates", ok, "; ".join(detail) or f"no raw column above {max_raw_null_rate:.0%}, no numeric nulls left"))

    # value ranges
    bad = [c for c in num_cols if c in df.columns and not np.isfinite(df[c].to_numpy(float)).all()]
    if r["outlier_policy"] == "clip":
        for c, (lo, hi) in r["outlier_bounds"].items():
            if c in df.columns and ((df[c] < lo - TOL).any() or (df[c] > hi + TOL).any()):
                bad.append(c)
    checks.append(Check("value_ranges", not bad,
                        f"non-finite or out-of-range values in {sorted(set(bad))}" if bad else
                        "all numeric values finite" + (" and inside the IQR fences" if r["outlier_policy"] == "clip" else "")))

    # outliers handled: flagged before imputation, fill values not driven by them
    problems = []
    for c, v in r["imputed_values"].items():
        lo, hi = r["outlier_bounds"].get(c, (-np.inf, np.inf))
        if not lo - TOL <= v <= hi + TOL:
            problems.append(f"fill value for '{c}' ({v:.4g}) lies outside the IQR fences")
    unknown = [c for c in r["outlier_flags"] if c not in num_cols]
    if unknown:
        problems.append(f"outliers flagged on non-numeric columns {unknown}")
    checks.append(Check("outliers_handled", not problems,
                        "; ".join(problems) or f"flags {r['outlier_flags']}, policy '{r['outlier_policy']}', fills inside fences"))

    # time ordering
    if r["time_col"]:
        t = df[r["time_col"]]
        checks.append(Check("time_sorted", bool(t.is_monotonic_increasing),
                            "time column sorted ascending" if t.is_monotonic_increasing else "time column not sorted"))
    return checks


# ── Inferential ───────────────────────────────────────────────────────────────

def validate_inferential(r: dict, etl_result: dict) -> list[Check]:
    checks: list[Check] = []
    etl_nums = [c for c, k in etl_result["column_types"].items() if k == "numeric"]

    ok = list(r["numeric_columns"]) == etl_nums and set(r["normality"]) == set(etl_nums)
    checks.append(Check("columns_covered", ok, f"numeric columns {etl_nums}, normality for {sorted(r['normality'])}"))

    bad_p = [c for c in r["comparisons"]
             if c["p_value"] is None or not (0 <= c["p_value"] <= 1)
             or c["p_adjusted"] is None or c["p_adjusted"] < c["p_value"] - 1e-9 or c["p_adjusted"] > 1 + 1e-9]
    checks.append(Check("p_values_valid", not bad_p,
                        f"{len(bad_p)} comparisons with invalid p-values" if bad_p else f"{len(r['comparisons'])} comparisons, p in [0,1], adjusted >= raw"))

    bad_eff = [c for c in r["comparisons"] if c["effect_size"] is None]
    checks.append(Check("effect_sizes_present", not bad_eff,
                        f"{len(bad_eff)} comparisons without an effect size" if bad_eff else "every comparison has an effect size"))

    bad_norm = [c for c, v in r["normality"].items()
                if v["p_value"] is not None and not 0 <= v["p_value"] <= 1]
    checks.append(Check("normality_valid", not bad_norm, f"invalid Shapiro p-values for {bad_norm}" if bad_norm else "Shapiro p-values in [0,1]"))
    return checks


# ── Predictive ────────────────────────────────────────────────────────────────

def validate_predictive(r: dict, etl_result: dict) -> list[Check]:
    checks: list[Check] = []
    h = r["horizon"]
    fc_all = np.array(r["linear_forecast"] + r["poly_forecast"], dtype=float)

    ok = len(r["linear_forecast"]) == h and len(r["poly_forecast"]) == h and len(r["forecast_index"]) == h
    checks.append(Check("forecast_horizon", ok, f"expected {h} periods, got "
                        f"{len(r['linear_forecast'])}/{len(r['poly_forecast'])}/{len(r['forecast_index'])}"))

    checks.append(Check("forecast_finite", bool(np.isfinite(fc_all).all()), "all forecast values finite"
                        if np.isfinite(fc_all).all() else "forecast contains NaN or inf"))

    span = r["y_max"] - r["y_min"]
    lo, hi = r["y_min"] - 5 * span, r["y_max"] + 5 * span
    plausible = bool(np.isfinite(fc_all).all() and ((fc_all >= lo) & (fc_all <= hi)).all())
    checks.append(Check("forecast_plausible", plausible,
                        f"forecast within 5x the observed range [{lo:.4g}, {hi:.4g}]" if plausible
                        else f"forecast leaves 5x the observed range [{lo:.4g}, {hi:.4g}]"))

    etl_nums = [c for c, k in etl_result["column_types"].items() if k == "numeric"]
    checks.append(Check("target_is_numeric", r["target_col"] in etl_nums, f"target '{r['target_col']}'"))

    if etl_result.get("time_col"):
        ok = r["time_index_source"] == etl_result["time_col"]
        checks.append(Check("time_axis", ok, f"forecast time axis: {r['time_index_source']}, "
                            f"data has time column '{etl_result['time_col']}'"))

    stats_ok = (np.isfinite([r["linear_r2"], r["poly_r2"], r["kendall_tau"]]).all()
                and r["linear_r2"] <= 1 + 1e-9 and r["poly_r2"] <= 1 + 1e-9 and 0 <= r["kendall_p"] <= 1)
    checks.append(Check("model_stats_valid", bool(stats_ok), "R² <= 1, Kendall p in [0,1], all finite"))
    return checks


# ── Narrative format (the only check that guards LLM output, and it is purely structural) ──

def validate_report_format(step: str, tag: str, report: str) -> list[Check]:
    ok = bool(report and report.strip()) and f"{tag} STATUS:" in report
    return [Check("report_format", ok, f"{step} report is non-empty and ends with a '{tag} STATUS:' line"
                  if ok else f"{step} report is empty or missing its '{tag} STATUS:' line")]
