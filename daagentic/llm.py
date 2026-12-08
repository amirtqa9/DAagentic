"""Thin wrapper around the Anthropic client.

The client is created lazily so importing the package never needs an API key,
and tests can replace `call_claude` without touching the network.
"""
from __future__ import annotations

import os

from . import config

_client = None


class LLMNotConfigured(RuntimeError):
    """No API key available for the narrative phase."""


def preflight() -> None:
    """Fail with a clear message before the first paid call if the key is missing."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise LLMNotConfigured("ANTHROPIC_API_KEY is not set; the data phase passed, "
                               "but Claude is needed to write the reports. "
                               "Set the key and run again.")


def _get_client():
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    return _client


def call_claude(system: str, content: str, max_tokens: int = 1500) -> str:
    response = _get_client().messages.create(
        model=config.MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{'role': 'user', 'content': content}]
    )
    return response.content[0].text.strip()
