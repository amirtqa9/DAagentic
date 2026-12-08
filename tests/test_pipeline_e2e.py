import numpy as np

from daagentic.agents import OrchestratorAgent
from daagentic.cli import main
from daagentic.demo import make_demo_data


def test_demo_end_to_end_with_mocked_llm(fake_llm):
    res = OrchestratorAgent().run(make_demo_data())

    assert set(res) >= {"etl", "inferential", "predictive", "summary", "validation"}
    # 3 narratives + 1 executive summary; no paid call is spent on self-grading
    assert len(fake_llm.calls) == 4
    assert res["summary"] == "Mock executive summary."

    etl, pred = res["etl"], res["predictive"]
    assert list(etl["clean_df"].columns) == ["month", "revenue", "units_sold", "cac", "churn_rate", "region"]
    assert etl["clean_df"]["region"].notna().all() and etl["clean_df"]["month"].notna().all()
    assert etl["outlier_flags"]["revenue"] == 1
    assert pred["time_index_source"] == "month" and np.isfinite(pred["linear_forecast"]).all()
    assert all(c["passed"] for checks in res["validation"].values() for c in checks)


def test_deterministic_numbers_reach_the_prompts(fake_llm):
    OrchestratorAgent().run(make_demo_data())
    prompts = " ".join(c["content"] for c in fake_llm.calls)
    assert "2025-01" in prompts                       # forecast labelled with real months
    assert "by_region" in prompts and "cohens_d" in prompts
    assert "t_tests" not in prompts and "H0: mean == 0" not in prompts


def test_cli_main_demo_returns_zero(fake_llm):
    assert main([]) == 0


def test_pipeline_is_deterministic_run_to_run(fake_llm):
    a = OrchestratorAgent().run(make_demo_data())
    b = OrchestratorAgent().run(make_demo_data())
    assert a["predictive"]["linear_forecast"] == b["predictive"]["linear_forecast"]
    assert a["inferential"]["comparisons"] == b["inferential"]["comparisons"]
