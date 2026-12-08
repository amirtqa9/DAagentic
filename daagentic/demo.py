"""Built-in synthetic dataset used when no input file is given."""
import numpy as np
import pandas as pd


def make_demo_data() -> pd.DataFrame:

    rng = np.random.default_rng(42)
    n = 60  # 5 years of monthly data

    time_idx   = np.arange(n)
    revenue    = 50_000 + 800 * time_idx + rng.normal(0, 3_000, n)
    units      = (revenue / rng.uniform(18, 22, n)).astype(int)
    cac        = 120 + rng.normal(0, 15, n)
    churn_rate = np.clip(0.05 - 0.0003 * time_idx + rng.normal(0, 0.01, n), 0.01, 0.15)

    df = pd.DataFrame({
        "Month":      pd.date_range("2020-01", periods=n, freq="ME").strftime("%Y-%m"),
        "Revenue":    revenue.round(2),
        "Units Sold": units,
        "CAC":        cac.round(2),
        "Churn Rate": churn_rate.round(4),
        "Region":     rng.choice(["EMEA", "APAC", "AMER"], n),
    })

    # Inject imperfections
    df.loc[rng.choice(n, 5, replace=False), "Revenue"]    = np.nan  # missing
    df.loc[rng.choice(n, 3, replace=False), "Units Sold"] = np.nan
    df.loc[10, "Revenue"] = 250_000   # outlier
    df = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)  # duplicates

    return df
