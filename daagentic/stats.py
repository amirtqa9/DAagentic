"""Deterministic statistics used by the Inferential agent. No LLM calls in here."""
from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

MIN_GROUP_SIZE = 3
MAX_GROUPS = 10          # a categorical column with more levels is treated as an identifier, not a group
ALPHA = 0.05


def numeric_columns(df: pd.DataFrame, column_types: dict[str, str] | None = None) -> list[str]:
    if column_types is not None:
        return [c for c in df.columns if column_types.get(c) == "numeric"]
    return list(df.select_dtypes(include="number").columns)


def categorical_columns(df: pd.DataFrame, column_types: dict[str, str]) -> list[str]:
    return [c for c in df.columns if column_types.get(c) == "categorical"]


def descriptive(num_df: pd.DataFrame) -> dict:
    return num_df.describe().to_dict() if num_df.shape[1] else {}


def correlations(num_df: pd.DataFrame) -> dict:
    if num_df.shape[1] < 2:
        return {}
    return num_df.corr(method="pearson").round(3).to_dict()


def normality(num_df: pd.DataFrame, max_n: int = 5000) -> dict[str, dict]:
    """Shapiro-Wilk per column. Columns that are too short or constant are skipped, not fatal."""
    out: dict[str, dict] = {}
    for col in num_df.columns:
        values = num_df[col].dropna()
        if len(values) < 3 or values.nunique() < 2:
            out[col] = {"statistic": None, "p_value": None, "normal": None,
                        "note": "skipped: fewer than 3 observations or constant column"}
            continue
        sample = values.sample(min(len(values), max_n), random_state=42)
        stat, p = stats.shapiro(sample)
        out[col] = {"statistic": round(float(stat), 4), "p_value": round(float(p), 4),
                    "normal": bool(p > ALPHA)}
    return out


# ── effect sizes ──────────────────────────────────────────────────────────────

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Standardised mean difference with the pooled standard deviation."""
    na, nb = len(a), len(b)
    pooled = ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)
    return float((a.mean() - b.mean()) / np.sqrt(pooled)) if pooled > 0 else float("nan")


def rank_biserial(u: float, na: int, nb: int) -> float:
    """Effect size for Mann-Whitney U, in [-1, 1] (positive: first group tends to be larger)."""
    return float(2 * u / (na * nb) - 1)


def eta_squared(groups: list[np.ndarray]) -> float:
    allv = np.concatenate(groups)
    grand = allv.mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_total = ((allv - grand) ** 2).sum()
    return float(ss_between / ss_total) if ss_total > 0 else float("nan")


def epsilon_squared(h: float, n: int) -> float:
    """Effect size for Kruskal-Wallis."""
    return float(h / ((n ** 2 - 1) / (n + 1))) if n > 1 else float("nan")


# ── tests ─────────────────────────────────────────────────────────────────────

def _rec(family: str, column: str, groups: str, test: str, stat: float, p: float,
         effect_name: str, effect: float, n: dict) -> dict[str, Any]:
    return {"family": family, "column": column, "groups": groups, "test": test,
            "statistic": float(stat), "p_value": float(p), "effect_name": effect_name,
            "effect_size": effect, "n": n}


def _two_group_tests(family: str, column: str, label: str, a: np.ndarray, b: np.ndarray, na: str, nb: str):
    n = {na: len(a), nb: len(b)}
    t, p = stats.ttest_ind(a, b, equal_var=False)  # Welch: no equal-variance assumption
    yield _rec(family, column, label, "welch_t", t, p, "cohens_d", cohens_d(a, b), n)
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    yield _rec(family, column, label, "mann_whitney_u", u, p, "rank_biserial",
               rank_biserial(u, len(a), len(b)), n)


def _usable(a: np.ndarray) -> bool:
    return len(a) >= MIN_GROUP_SIZE and np.nanstd(a) > 0


def compare_across_groups(df: pd.DataFrame, num_cols: list[str], group_col: str) -> list[dict]:
    """Compare each numeric column across the levels of a categorical column.

    2 levels -> Welch t-test + Mann-Whitney U; 3+ levels -> one-way ANOVA + Kruskal-Wallis.
    """
    levels = [lv for lv, g in df.groupby(group_col) if len(g) >= MIN_GROUP_SIZE]
    if not 2 <= len(levels) <= MAX_GROUPS:
        return []
    family = f"by_{group_col}"
    out: list[dict] = []
    for col in num_cols:
        samples = {lv: df.loc[df[group_col] == lv, col].dropna().to_numpy(float) for lv in levels}
        samples = {lv: a for lv, a in samples.items() if len(a) >= MIN_GROUP_SIZE}
        if len(samples) < 2 or all(np.nanstd(a) == 0 for a in samples.values()):
            continue
        if len(samples) == 2:
            (la, a), (lb, b) = samples.items()
            if _usable(a) or _usable(b):
                out.extend(_two_group_tests(family, col, f"{la} vs {lb}", a, b, str(la), str(lb)))
            continue
        arrays = list(samples.values())
        n = {str(k): len(v) for k, v in samples.items()}
        f, p = stats.f_oneway(*arrays)
        out.append(_rec(family, col, " / ".join(map(str, samples)), "anova_f", f, p,
                        "eta_squared", eta_squared(arrays), n))
        h, p = stats.kruskal(*arrays)
        out.append(_rec(family, col, " / ".join(map(str, samples)), "kruskal_wallis_h", h, p,
                        "epsilon_squared", epsilon_squared(h, sum(n.values())), n))
        # pairwise Welch, adjusted later together with the other p-values of the same test
        for (la, a), (lb, b) in itertools.combinations(samples.items(), 2):
            if np.nanstd(a) == 0 and np.nanstd(b) == 0:
                continue
            t, p = stats.ttest_ind(a, b, equal_var=False)
            out.append(_rec(family, col, f"{la} vs {lb}", "pairwise_welch_t", t, p,
                            "cohens_d", cohens_d(a, b), {str(la): len(a), str(lb): len(b)}))
    return out


def compare_periods(df: pd.DataFrame, num_cols: list[str], time_col: str) -> list[dict]:
    """First half vs second half of the time range (rows sorted by `time_col`)."""
    d = df.sort_values(time_col)
    half = len(d) // 2
    if half < MIN_GROUP_SIZE:
        return []
    first, second = d.iloc[:half], d.iloc[half:]
    out: list[dict] = []
    for col in num_cols:
        a = first[col].dropna().to_numpy(float)
        b = second[col].dropna().to_numpy(float)
        if len(a) >= MIN_GROUP_SIZE and len(b) >= MIN_GROUP_SIZE and (np.std(a) > 0 or np.std(b) > 0):
            out.extend(_two_group_tests("periods", col, "first half vs second half", a, b,
                                        "first_half", "second_half"))
    return out


def adjust_p_values(records: list[dict], alpha: float = ALPHA) -> list[dict]:
    """Benjamini-Hochberg adjustment within each test type; sets p_adjusted and significant."""
    by_test: dict[str, list[dict]] = {}
    for r in records:
        by_test.setdefault(r["test"], []).append(r)
    for rs in by_test.values():
        p = np.array([r["p_value"] for r in rs])
        adj = stats.false_discovery_control(p, method="bh") if len(p) else p
        for r, a in zip(rs, adj):
            r["p_adjusted"] = float(a)
            r["significant"] = bool(a < alpha)
    for r in records:
        for k in ("statistic", "p_value", "p_adjusted", "effect_size"):
            r[k] = None if r[k] is None or np.isnan(r[k]) else round(float(r[k]), 6)
    return records


def group_comparisons(df: pd.DataFrame, column_types: dict[str, str], time_col: str | None) -> list[dict]:
    num_cols = numeric_columns(df, column_types)
    records: list[dict] = []
    for g in categorical_columns(df, column_types):
        records.extend(compare_across_groups(df, num_cols, g))
    if time_col is not None:
        records.extend(compare_periods(df, num_cols, time_col))
    return adjust_p_values(records)
