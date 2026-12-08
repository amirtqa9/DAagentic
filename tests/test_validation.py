import copy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from daagentic import llm, validation
from daagentic.agents import ETLAgent, InferentialAgent, OrchestratorAgent, PredictiveAgent
from daagentic.cli import main
from daagentic.demo import make_demo_data
from daagentic.validation import PipelineValidationError

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def stages():
    etl = ETLAgent().analyze(make_demo_data())
    inf = InferentialAgent().analyze(etl)
    pred = PredictiveAgent().analyze(etl, inf)
    return etl, inf, pred


def names(checks, passed):
    return {c.name for c in checks if c.passed == passed}


# ── validators accept good data and catch real problems ──────────────────────

def test_demo_passes_every_deterministic_check(stages):
    etl, inf, pred = stages
    for checks in (validation.validate_etl(etl), validation.validate_inferential(inf, etl),
                   validation.validate_predictive(pred, etl)):
        assert checks and all(c.passed for c in checks), [c for c in checks if not c.passed]


def test_etl_catches_remaining_nulls_and_row_mismatch(stages):
    etl = copy.deepcopy(stages[0])
    etl["clean_df"].loc[3, "cac"] = np.nan
    etl["clean_df"] = etl["clean_df"].iloc[:-1]
    bad = names(validation.validate_etl(etl), False)
    assert {"null_rates", "row_counts"} <= bad


def test_etl_catches_outlier_left_in_when_policy_is_clip(stages):
    etl = copy.deepcopy(stages[0])
    etl["clean_df"].loc[10, "revenue"] = 250_000
    assert "value_ranges" in names(validation.validate_etl(etl), False)


def test_etl_catches_fill_value_driven_by_outlier(stages):
    etl = copy.deepcopy(stages[0])
    etl["imputed_values"]["revenue"] = 250_000.0     # e.g. a fill computed with the spike included
    assert "outliers_handled" in names(validation.validate_etl(etl), False)


def test_etl_catches_wrong_schema_and_high_raw_null_rate(stages):
    etl = copy.deepcopy(stages[0])
    etl["clean_df"]["month"] = etl["clean_df"]["month"].astype(str)
    etl["raw_null_rates"]["cac"] = 0.9
    bad = names(validation.validate_etl(etl), False)
    assert {"schema", "null_rates"} <= bad


def test_predictive_catches_bad_horizon_nan_and_wrong_time_axis(stages):
    etl, _, pred = stages
    p = copy.deepcopy(pred)
    p["linear_forecast"] = p["linear_forecast"][:3]
    assert "forecast_horizon" in names(validation.validate_predictive(p, etl), False)
    p = copy.deepcopy(pred)
    p["poly_forecast"][2] = float("nan")
    assert {"forecast_finite", "forecast_plausible"} <= names(validation.validate_predictive(p, etl), False)
    p = copy.deepcopy(pred)
    p["time_index_source"] = "row_order"
    assert "time_axis" in names(validation.validate_predictive(p, etl), False)
    p = copy.deepcopy(pred)
    p["poly_forecast"][0] = 1e12
    assert "forecast_plausible" in names(validation.validate_predictive(p, etl), False)


def test_inferential_catches_invalid_p_values(stages):
    etl, inf, _ = stages
    i = copy.deepcopy(inf)
    i["comparisons"][0]["p_value"] = 1.7
    assert "p_values_valid" in names(validation.validate_inferential(i, etl), False)


# ── orchestrator stops instead of carrying on ────────────────────────────────

def test_pipeline_halts_before_any_llm_call_on_bad_data(fake_llm):
    df = make_demo_data().head(5)                      # too short to forecast
    with pytest.raises(PipelineValidationError) as ei:
        OrchestratorAgent().run(df)
    assert ei.value.step == "Predictive"
    assert fake_llm.calls == []                        # nothing was spent


def test_pipeline_halts_when_data_has_no_numeric_columns(fake_llm):
    df = pd.DataFrame({"region": list("abcdefghij"), "note": list("klmnopqrst")})
    with pytest.raises(PipelineValidationError) as ei:
        OrchestratorAgent().run(df)
    assert ei.value.step == "ETL" and "schema" in str(ei.value)
    assert fake_llm.calls == []


def test_bad_narrative_is_retried_then_pipeline_stops(monkeypatch):
    monkeypatch.setattr(llm, "preflight", lambda: None)
    calls = []
    monkeypatch.setattr(llm, "call_claude", lambda s, c, max_tokens=0: calls.append(s) or "no status line here")
    with pytest.raises(PipelineValidationError) as ei:
        OrchestratorAgent().run(make_demo_data())
    assert ei.value.step == "ETL"
    assert len(calls) == 2                             # first attempt + 1 retry, then stop
    assert not any("Inferential Analysis Agent" in s for s in calls)   # later steps never ran


def test_bad_narrative_recovers_on_retry(monkeypatch, fake_llm):
    state = {"n": 0}
    real = fake_llm

    def flaky(system, content, max_tokens=1500):
        if "ETL Agent" in system:
            state["n"] += 1
            if state["n"] == 1:
                return "garbled"
        return real(system, content, max_tokens)

    monkeypatch.setattr(llm, "call_claude", flaky)
    res = OrchestratorAgent().run(make_demo_data())
    assert state["n"] == 2 and "ETL STATUS: OK" in res["etl"]["report"]


def test_llm_review_is_off_by_default_and_never_gates(monkeypatch, fake_llm):
    OrchestratorAgent().run(make_demo_data())
    assert not any("validating output" in c["system"] for c in fake_llm.calls)

    def harsh(system, content, max_tokens=1500):
        if "validating output" in system:
            return "FAIL – vague"
        return fake_llm(system, content, max_tokens)

    monkeypatch.setattr(llm, "call_claude", harsh)
    res = OrchestratorAgent(llm_review=True).run(make_demo_data())     # does not raise
    assert res["etl"]["llm_review"].startswith("FAIL")
    assert res["summary"]


# ── CLI exit codes ───────────────────────────────────────────────────────────

def test_cli_returns_nonzero_with_message_on_failed_validation(tmp_path, fake_llm, capsys):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"month": pd.date_range("2024-01", periods=4, freq="MS"), "x": [1, 2, 3, 4]}).to_csv(p, index=False)
    assert main(["--csv", str(p)]) == 1
    out = capsys.readouterr().out
    assert "PIPELINE STOPPED" in out and "Predictive" in out
    assert fake_llm.calls == []


def test_python_ETLagent_exits_nonzero_on_bad_input_without_api_key(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"month": pd.date_range("2024-01", periods=4, freq="MS"), "x": [1, 2, 3, 4]}).to_csv(p, index=False)
    run = subprocess.run([sys.executable, "ETLagent.py", "--csv", str(p)], cwd=ROOT, capture_output=True,
                         text=True, env={"PATH": "", "PYTHONPATH": str(ROOT)})
    assert run.returncode == 1
    assert "PIPELINE STOPPED" in run.stdout


def test_missing_api_key_fails_cleanly_after_the_free_data_phase(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert main([]) == 2
    out = capsys.readouterr().out
    assert "ANTHROPIC_API_KEY" in out and "ETL: 6/6 data checks passed" in out
