import numpy as np
import pandas as pd
import pytest
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype

from daagentic.agents import ETLAgent
from daagentic.cleaning import CATEGORICAL, DATETIME, NUMERIC, clean, infer_column_type
from daagentic.demo import make_demo_data


@pytest.fixture
def demo_clean():
    return clean(make_demo_data())


def test_demo_keeps_month_and_region(demo_clean):
    df = demo_clean.clean_df
    assert demo_clean.column_types["month"] == DATETIME
    assert demo_clean.column_types["region"] == CATEGORICAL
    assert is_datetime64_any_dtype(df["month"])
    assert df["month"].notna().all()                       # the old bug turned this into all-NaN
    assert df["region"].notna().all()
    assert set(df["region"]) <= {"EMEA", "APAC", "AMER"}
    assert demo_clean.time_col == "month"
    assert df["month"].is_monotonic_increasing


def test_demo_numeric_columns_are_exactly_the_numeric_ones(demo_clean):
    nums = [c for c, k in demo_clean.column_types.items() if k == NUMERIC]
    assert nums == ["revenue", "units_sold", "cac", "churn_rate"]
    assert all(is_numeric_dtype(demo_clean.clean_df[c]) for c in nums)
    assert demo_clean.clean_df[nums].isna().sum().sum() == 0


def test_duplicates_and_row_counts(demo_clean):
    assert demo_clean.dupes_removed == 2
    assert len(demo_clean.clean_df) == 60


def test_text_column_with_few_numbers_stays_categorical():
    kind, _ = infer_column_type(pd.Series(["a", "b", "3", "c", "d"]))
    assert kind == CATEGORICAL


def test_numeric_strings_are_coerced():
    kind, s = infer_column_type(pd.Series(["1", "2.5", "x", "4", "5", "6", "7", "8", "9", "10"]))
    assert kind == NUMERIC and s.isna().sum() == 1


def test_all_empty_numeric_column_is_dropped_not_crashing():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [np.nan] * 4})
    res = clean(df)
    assert "b" not in res.clean_df.columns and res.dropped_columns == ["b"]


def test_outliers_detected_before_imputation_and_excluded_from_fill():
    """The 250k spike must be flagged on the raw data and must not inflate the fill value."""
    raw = make_demo_data()
    res = clean(raw)
    assert res.outlier_flags["revenue"] >= 1
    rev = pd.to_numeric(raw["Revenue"]).drop_duplicates()
    non_outlier = rev[(rev.notna()) & (rev < 200_000)]
    expected_median = float(non_outlier.median())
    mean_with_spike = float(rev.mean())
    fill = res.imputed_values["revenue"]
    assert fill == pytest.approx(expected_median)
    assert abs(fill - mean_with_spike) > 2_000          # the old mean-fill would have been far off


def test_outlier_policy_clip_vs_keep():
    raw = make_demo_data()
    clipped = clean(raw, outlier_policy="clip")
    kept = clean(raw, outlier_policy="keep")
    hi = clipped.outlier_bounds["revenue"][1]
    assert clipped.clean_df["revenue"].max() <= hi + 1e-9
    assert kept.clean_df["revenue"].max() == 250_000
    with pytest.raises(ValueError):
        clean(raw, outlier_policy="drop")


def test_constant_column_is_not_flagged_as_outliers():
    df = pd.DataFrame({"x": [5.0] * 9 + [6.0], "y": np.arange(10.0)})
    assert "x" not in clean(df).outlier_flags


def test_etl_agent_analyze_makes_no_llm_call(fake_llm):
    out = ETLAgent().analyze(make_demo_data())
    assert fake_llm.calls == []
    assert out["clean_df"].shape == (60, 6)


def test_etl_agent_rejects_unknown_file_type():
    with pytest.raises(ValueError):
        ETLAgent().analyze("data.parquet")
