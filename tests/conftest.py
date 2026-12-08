"""Shared fixtures. No test may reach the real Anthropic API."""
import pytest

from daagentic import llm


class FakeLLM:
    """Records every call and returns canned, well-formed answers."""

    def __init__(self):
        self.calls: list[dict] = []

    def __call__(self, system: str, content: str, max_tokens: int = 1500) -> str:
        self.calls.append({"system": system, "content": content, "max_tokens": max_tokens})
        if "validating output" in system:
            return "PASS – looks fine"
        for tag in ("ETL", "INFERENTIAL", "PREDICTIVE"):
            if f'"{tag} STATUS: OK"' in system or f"{tag} STATUS:" in system:
                return f"Mock {tag.lower()} narrative.\n{tag} STATUS: OK"
        return "Mock executive summary."


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _blocked():
        raise AssertionError("test tried to create a real Anthropic client")
    monkeypatch.setattr(llm, "_get_client", _blocked)


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(llm, "call_claude", fake)
    monkeypatch.setattr(llm, "preflight", lambda: None)
    return fake
