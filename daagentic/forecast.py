"""Deterministic trend modelling and forecasting. No LLM calls in here."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

HORIZON = 5
MIN_OBS = 8


class InsufficientDataError(ValueError):
    """Raised when a series is too short or degenerate to model."""


# median gap between observations (days) -> pandas Period frequency
_FREQS = [("D", 1, 1.5), ("W", 5, 9), ("M", 27, 32), ("Q", 85, 95), ("Y", 360, 370)]


def detect_period_freq(times: pd.Series) -> str | None:
    gaps = times.drop_duplicates().sort_values().diff().dropna().dt.days
    if gaps.empty:
        return None
    median = float(gaps.median())
    for freq, lo, hi in _FREQS:
        if lo <= median <= hi:
            return freq
    return None


def build_series(df: pd.DataFrame, target: str, time_col: str | None) -> dict[str, Any]:
    """Return {'y': np.ndarray, 'labels': [str], 'freq': str|None, 'future_labels': ..., ...}.

    With a datetime column the series is sorted, de-duplicated (mean per period) and put on a
    regular grid (missing periods are linearly interpolated and counted). Without one it falls
    back to row order and says so.
    """
    if target not in df.columns:
        raise InsufficientDataError(f"target column '{target}' not found")

    if time_col is None or time_col not in df.columns:
        y = df[target].to_numpy(float)
        return {"y": y, "labels": [str(i) for i in range(len(y))], "freq": None,
                "time_index_source": "row_order", "gaps_filled": 0,
                "future_labels": [str(i) for i in range(len(y), len(y) + HORIZON)]}

    d = df[[time_col, target]].dropna(subset=[time_col])
    freq = detect_period_freq(d[time_col])
    if freq is None:
        d = d.sort_values(time_col)
        y = d[target].to_numpy(float)
        return {"y": y, "labels": d[time_col].dt.strftime("%Y-%m-%d").tolist(), "freq": None,
                "time_index_source": f"{time_col} (irregular spacing, treated as equally spaced)",
                "gaps_filled": 0, "future_labels": [f"t+{i}" for i in range(1, HORIZON + 1)]}

    s = d.assign(_p=d[time_col].dt.to_period(freq)).groupby("_p")[target].mean().sort_index()
    grid = pd.period_range(s.index.min(), s.index.max(), freq=freq)
    full = s.reindex(grid)
    gaps = int(full.isna().sum())
    full = full.interpolate(limit_direction="both")
    future = pd.period_range(grid[-1] + 1, periods=HORIZON, freq=freq)
    return {"y": full.to_numpy(float), "labels": [str(p) for p in grid], "freq": freq,
            "time_index_source": time_col, "gaps_filled": gaps,
            "future_labels": [str(p) for p in future]}


def pick_target(df: pd.DataFrame, num_cols: list[str]) -> str:
    """Default target: the numeric column with the largest variance (override with `target=`)."""
    cols = [c for c in num_cols if df[c].nunique() > 1]
    if not cols:
        raise InsufficientDataError("no numeric column with variation to forecast")
    return str(df[cols].var().idxmax())


def fit_and_forecast(y: np.ndarray, horizon: int = HORIZON) -> dict[str, Any]:
    n = len(y)
    if n < MIN_OBS:
        raise InsufficientDataError(f"need at least {MIN_OBS} observations to forecast, got {n}")
    if not np.isfinite(y).all():
        raise InsufficientDataError("series contains non-finite values")
    if np.ptp(y) == 0:
        raise InsufficientDataError("series is constant; nothing to forecast")

    X = np.arange(n).reshape(-1, 1)
    Xf = np.arange(n, n + horizon).reshape(-1, 1)

    def make_models():
        return {"linear": LinearRegression(),
                "poly": make_pipeline(PolynomialFeatures(2), LinearRegression())}

    out: dict[str, Any] = {}
    models = make_models()
    for name, m in models.items():
        m.fit(X, y)
        pred = m.predict(X)
        out[f"{name}_r2"] = float(m.score(X, y))
        out[f"{name}_mse"] = float(np.mean((y - pred) ** 2))
        out[f"{name}_forecast"] = m.predict(Xf).round(4).tolist()
    out["linear_coef"] = float(models["linear"].coef_[0])
    out["linear_intercept"] = float(models["linear"].intercept_)

    # out-of-sample check: refit on all but the last k periods, score on those k
    k = min(6, n // 5)
    if k >= 2 and n - k >= MIN_OBS:
        hold: dict[str, float] = {}
        for name, m in make_models().items():
            m.fit(X[:-k], y[:-k])
            err = y[-k:] - m.predict(X[-k:])
            hold[f"{name}_mae"] = float(np.mean(np.abs(err)))
        hold["periods"] = k
        out["holdout"] = hold
    else:
        out["holdout"] = None

    window = max(3, n // 10)
    out["rolling_window"] = window
    out["rolling_mean"] = pd.Series(y).rolling(window).mean().dropna().round(4).tolist()
    out["rolling_std"] = pd.Series(y).rolling(window).std().dropna().round(4).tolist()
    tau, p = stats.kendalltau(X.ravel(), y)
    out["kendall_tau"], out["kendall_p"] = float(tau), float(p)
    return out


def forecast(df: pd.DataFrame, num_cols: list[str], time_col: str | None,
             target: str | None = None) -> dict[str, Any]:
    target = target or pick_target(df, num_cols)
    series = build_series(df, target, time_col)
    fit = fit_and_forecast(series["y"])
    return {"target_col": target, "time_col": time_col, "freq": series["freq"],
            "time_index_source": series["time_index_source"], "gaps_filled": series["gaps_filled"],
            "n_obs": len(series["y"]), "first_period": series["labels"][0],
            "last_period": series["labels"][-1], "forecast_index": series["future_labels"],
            "horizon": HORIZON, "y_min": float(series["y"].min()), "y_max": float(series["y"].max()),
            "y_mean": float(series["y"].mean()), **fit}
