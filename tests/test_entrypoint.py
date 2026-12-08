import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_import_needs_no_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    code = "import daagentic, ETLagent; print('ok')"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         env={"PATH": "", "PYTHONPATH": str(ROOT)})
    assert out.returncode == 0, out.stderr


def test_legacy_imports_still_work():
    from ETLagent import OrchestratorAgent, _make_demo_data, main  # noqa: F401
    assert callable(_make_demo_data)


def test_predictive_agent_name_is_fixed():
    import daagentic
    assert hasattr(daagentic, "PredictiveAgent")
    assert not hasattr(daagentic, "PredicativeAgent")
