import numpy as np
import pandas as pd
import pytest

from daagentic import forecast as fc
from daagentic.agents import ETLAgent, InferentialAgent, PredictiveAgent
from daagentic.demo import make_demo_data


def monthly(n=36, slope=100.0, start="2021-01"):
    t = pd.date_range(start, periods=n, freq="MS")
    return pd.DataFrame({"month": t, "y": 1000 + slope * np.arange(n)})


def test_forecast_uses_month_as_time_index_not_row_order():
    df = monthly()
    shuffled = df.sample(frac=1, random_state=1).reset_index(drop=True)
    a = fc.forecast(df, ["y"], "month")
    b = fc.forecast(shuffled, ["y"], "month")
    assert b["linear_forecast"] == pytest.approx(a["linear_forecast"])
    # a row-number model on the shuffled frame would give something very different
    row_based = fc.forecast(shuffled, ["y"], None)
    assert row_based["time_index_source"] == "row_order"
    assert row_based["linear_forecast"] != pytest.approx(a["linear_forecast"], rel=0.05)


def test_forecast_labels_are_the_next_months():
    r = fc.forecast(monthly(36, start="2021-01"), ["y"], "month")
    assert r["freq"] == "M"
    assert r["first_period"] == "2021-01" and r["last_period"] == "2023-12"
    assert r["forecast_index"] == ["2024-01", "2024-02", "2024-03", "2024-04", "2024-05"]
    # perfectly linear series -> exact continuation
    assert r["linear_forecast"][0] == pytest.approx(1000 + 100 * 36)
    assert r["linear_r2"] == pytest.approx(1.0)


def test_missing_months_are_put_on_a_regular_grid():
    df = monthly(36).drop(index=[10, 11, 20])
    r = fc.forecast(df, ["y"], "month")
    assert r["n_obs"] == 36 and r["gaps_filled"] == 3
    assert r["linear_forecast"][0] == pytest.approx(1000 + 100 * 36, rel=1e-6)


def test_duplicate_months_are_averaged():
    df = monthly(24)
    df = pd.concat([df, df.assign(y=df.y + 10)], ignore_index=True)
    r = fc.forecast(df, ["y"], "month")
    assert r["n_obs"] == 24


def test_too_short_constant_or_missing_series_raise_clear_errors():
    with pytest.raises(fc.InsufficientDataError, match="at least"):
        fc.fit_and_forecast(np.arange(5.0))
    with pytest.raises(fc.InsufficientDataError, match="constant"):
        fc.fit_and_forecast(np.ones(20))
    with pytest.raises(fc.InsufficientDataError, match="non-finite"):
        fc.fit_and_forecast(np.r_[np.arange(10.0), np.nan])
    with pytest.raises(fc.InsufficientDataError, match="not found"):
        fc.build_series(monthly(), "nope", "month")


def test_holdout_is_reported_for_long_series_only():
    assert fc.fit_and_forecast(np.arange(40.0) + np.random.default_rng(0).normal(0, 1, 40))["holdout"]["periods"] == 6
    assert fc.fit_and_forecast(np.arange(9.0) ** 1.5)["holdout"] is None


def test_demo_forecast_is_on_month_axis_with_finite_values():
    etl = ETLAgent().analyze(make_demo_data())
    pred = PredictiveAgent().analyze(etl, InferentialAgent().analyze(etl))
    assert pred["time_index_source"] == "month" and pred["freq"] == "M"
    assert pred["forecast_index"][0] == "2025-01"
    assert pred["target_col"] == "revenue"
    assert len(pred["linear_forecast"]) == len(pred["poly_forecast"]) == 5
    assert np.isfinite(pred["linear_forecast"] + pred["poly_forecast"]).all()
    assert pred["linear_coef"] > 0                       # demo revenue grows ~800/month


def test_detect_freq():
    assert fc.detect_period_freq(pd.Series(pd.date_range("2020-01-01", periods=10, freq="D"))) == "D"
    assert fc.detect_period_freq(pd.Series(pd.date_range("2020-01-01", periods=10, freq="W"))) == "W"
    assert fc.detect_period_freq(pd.Series(pd.date_range("2020-01-31", periods=10, freq="ME"))) == "M"
    assert fc.detect_period_freq(pd.Series(pd.to_datetime(["2020-01-01", "2020-01-13", "2020-01-28"]))) is None
