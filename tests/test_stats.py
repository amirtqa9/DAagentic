import numpy as np
import pandas as pd
import pytest

from daagentic import stats
from daagentic.agents import ETLAgent, InferentialAgent
from daagentic.demo import make_demo_data


@pytest.fixture(scope="module")
def demo_inferential():
    etl = ETLAgent().analyze(make_demo_data())
    return etl, InferentialAgent().analyze(etl)


def test_normality_skips_empty_short_and_constant_columns():
    df = pd.DataFrame({"empty": [np.nan] * 10, "short": [1.0, 2.0] + [np.nan] * 8,
                       "const": [3.0] * 10, "ok": np.arange(10.0)})
    out = stats.normality(df)
    for col in ("empty", "short", "const"):
        assert out[col]["normal"] is None and "skipped" in out[col]["note"]
    assert out["ok"]["p_value"] is not None


def test_demo_inferential_runs_on_numeric_columns_only(demo_inferential):
    _, inf = demo_inferential
    assert inf["numeric_columns"] == ["revenue", "units_sold", "cac", "churn_rate"]
    assert set(inf["normality"]) == set(inf["numeric_columns"])
    assert all(v["p_value"] is not None for v in inf["normality"].values())


def test_no_tests_against_zero_mean(demo_inferential):
    _, inf = demo_inferential
    assert "t_tests" not in inf
    assert not any("1samp" in c["test"] or c["test"] == "one_sample_t" for c in inf["comparisons"])


def test_demo_comparisons_cover_region_and_periods_with_effect_sizes(demo_inferential):
    _, inf = demo_inferential
    comps = inf["comparisons"]
    families = {c["family"] for c in comps}
    assert families == {"by_region", "periods"}
    tests = {c["test"] for c in comps}
    assert {"anova_f", "kruskal_wallis_h", "welch_t", "mann_whitney_u"} <= tests
    assert all(c["effect_size"] is not None and c["effect_name"] for c in comps)
    assert all("p_adjusted" in c and "significant" in c for c in comps)


def test_demo_region_is_noise_and_time_trend_is_real(demo_inferential):
    """Regions are assigned at random in the demo; revenue grows over time by construction."""
    _, inf = demo_inferential
    region_anova = [c for c in inf["comparisons"] if c["family"] == "by_region" and c["test"] == "anova_f"]
    assert region_anova and not any(c["significant"] for c in region_anova)
    rev = next(c for c in inf["comparisons"]
               if c["family"] == "periods" and c["column"] == "revenue" and c["test"] == "welch_t")
    assert rev["significant"] and rev["effect_size"] < -1      # first half much lower than second


def test_welch_matches_scipy_and_cohens_d_is_correct():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"g": ["a"] * 30 + ["b"] * 40,
                       "x": np.r_[rng.normal(0, 1, 30), rng.normal(1, 2, 40)]})
    recs = stats.compare_across_groups(df, ["x"], "g")
    welch = next(r for r in recs if r["test"] == "welch_t")
    a, b = df.x[:30].to_numpy(), df.x[30:].to_numpy()
    from scipy import stats as sps
    assert welch["statistic"] == pytest.approx(sps.ttest_ind(a, b, equal_var=False).statistic, abs=1e-6)
    pooled = np.sqrt(((29 * a.var(ddof=1)) + (39 * b.var(ddof=1))) / 68)
    assert stats.cohens_d(a, b) == pytest.approx((a.mean() - b.mean()) / pooled)


def test_small_groups_and_id_like_columns_are_ignored():
    df = pd.DataFrame({"g": ["a", "a", "b", "c", "c", "c"], "x": [1.0, 2, 3, 4, 5, 6]})
    assert stats.compare_across_groups(df, ["x"], "g") == []   # no level has 3+ rows besides c
    ids = pd.DataFrame({"id": [f"id{i}" for i in range(40)], "x": np.arange(40.0)})
    assert stats.compare_across_groups(ids, ["x"], "id") == []


def test_bh_adjustment_never_lowers_p():
    recs = [{"test": "t", "p_value": p, "statistic": 1.0, "effect_size": 0.1}
            for p in (0.001, 0.02, 0.04, 0.5)]
    out = stats.adjust_p_values(recs)
    assert all(r["p_adjusted"] >= r["p_value"] for r in out)
