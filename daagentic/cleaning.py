"""Deterministic cleaning: no LLM calls in here.

Order of operations matters:
  1. normalise column names, drop exact duplicate rows
  2. infer a type per column (numeric / datetime / categorical), only coercing
     columns that really are of that type
  3. detect outliers with the IQR rule on the *un-imputed* data
  4. impute missing numeric values with the median of the non-outlier values
  5. apply the outlier policy (clip to the IQR fences by default)
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype

NUMERIC = "numeric"
DATETIME = "datetime"
CATEGORICAL = "categorical"

IQR_K = 1.5
PARSE_THRESHOLD = 0.8   # share of non-null values that must parse to accept a type


@dataclass
class CleaningResult:
    clean_df: pd.DataFrame
    raw_shape: tuple[int, int]
    dupes_removed: int
    column_types: dict[str, str]
    time_col: str | None
    nulls_before: int            # missing numeric/datetime values before imputation
    nulls_filled: int
    imputed_values: dict[str, float]          # column -> fill value (median, outliers excluded)
    outlier_flags: dict[str, int]             # column -> number of IQR outliers
    outlier_bounds: dict[str, tuple[float, float]]
    outlier_policy: str
    dropped_columns: list[str] = field(default_factory=list)
    raw_null_rates: dict[str, float] = field(default_factory=dict)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip().str.lower().str.replace(r"[\s\-]+", "_", regex=True)
    return df


def _parse_datetime(s: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pandas warns when it has to guess the format
        return pd.to_datetime(s, errors="coerce")


def infer_column_type(s: pd.Series, threshold: float = PARSE_THRESHOLD) -> tuple[str, pd.Series]:
    """Return (kind, converted series). Only converts when most values parse."""
    if is_bool_dtype(s):
        return CATEGORICAL, s
    if is_datetime64_any_dtype(s):
        return DATETIME, s
    if is_numeric_dtype(s):
        return NUMERIC, s.astype(float)

    non_null = s.notna().sum()
    if non_null == 0:
        return CATEGORICAL, s

    as_num = pd.to_numeric(s, errors="coerce")
    if as_num.notna().sum() / non_null >= threshold:
        return NUMERIC, as_num

    as_dt = _parse_datetime(s)
    if as_dt.notna().sum() / non_null >= threshold:
        return DATETIME, as_dt

    return CATEGORICAL, s


def iqr_bounds(s: pd.Series, k: float = IQR_K) -> tuple[float, float]:
    x = s.dropna()
    if len(x) < 4:
        return -np.inf, np.inf  # too few points to call anything an outlier
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return -np.inf, np.inf  # degenerate spread (mostly ties): the rule would flag everything else
    return float(q1 - k * iqr), float(q3 + k * iqr)


def clean(raw: pd.DataFrame, outlier_policy: str = "clip") -> CleaningResult:
    """Clean a raw frame. outlier_policy: 'clip' (winsorise to the IQR fences) or 'keep'."""
    if outlier_policy not in ("clip", "keep"):
        raise ValueError("outlier_policy must be 'clip' or 'keep'")

    df = normalize_columns(raw)
    raw_null_rates = {c: float(df[c].isna().mean()) for c in df.columns}

    dupes = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # 1) type inference: only convert columns that actually are numeric / dates
    types: dict[str, str] = {}
    for col in list(df.columns):
        kind, converted = infer_column_type(df[col])
        df[col] = converted
        types[col] = kind

    # all-empty numeric columns carry no information; drop them rather than crash later
    dropped = [c for c in df.columns if types[c] == NUMERIC and df[c].notna().sum() == 0]
    df = df.drop(columns=dropped)
    for c in dropped:
        types.pop(c)

    num_cols = [c for c, k in types.items() if k == NUMERIC]
    dt_cols = [c for c, k in types.items() if k == DATETIME]
    time_col = dt_cols[0] if dt_cols else None

    nulls_before = int(df[num_cols].isna().sum().sum())

    # 2) outliers are detected BEFORE imputation, so they cannot distort the fill values
    bounds: dict[str, tuple[float, float]] = {}
    flags: dict[str, int] = {}
    outlier_masks: dict[str, pd.Series] = {}
    for col in num_cols:
        lo, hi = iqr_bounds(df[col])
        bounds[col] = (lo, hi)
        mask = (df[col] < lo) | (df[col] > hi)
        outlier_masks[col] = mask
        if mask.sum() > 0:
            flags[col] = int(mask.sum())

    # 3) impute with the median of the non-null, non-outlier values
    imputed: dict[str, float] = {}
    filled = 0
    for col in num_cols:
        missing = df[col].isna()
        if not missing.any():
            continue
        fill = float(df.loc[~missing & ~outlier_masks[col], col].median())
        if np.isnan(fill):  # every observed value was flagged; fall back to the plain median
            fill = float(df[col].median())
        df.loc[missing, col] = fill
        imputed[col] = fill
        filled += int(missing.sum())

    # 4) outlier policy
    if outlier_policy == "clip":
        for col, (lo, hi) in bounds.items():
            df[col] = df[col].clip(lower=lo, upper=hi)

    if time_col is not None:
        df = df.sort_values(time_col, kind="stable").reset_index(drop=True)

    return CleaningResult(
        clean_df=df, raw_shape=tuple(raw.shape), dupes_removed=dupes, column_types=types,
        time_col=time_col, nulls_before=nulls_before, nulls_filled=filled,
        imputed_values=imputed, outlier_flags=flags, outlier_bounds=bounds,
        outlier_policy=outlier_policy, dropped_columns=dropped, raw_null_rates=raw_null_rates,
    )
