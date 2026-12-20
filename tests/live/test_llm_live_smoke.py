"""Opt-in live smoke tests for Gemini and Ollama (<= 2 requests per provider)."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel

from proveit.llm import (
    BudgetLimits,
    ChatMessage,
    LLMClient,
    MessageRole,
    PromptRegistry,
    complete_structured,
)


class _SmokeEcho(BaseModel):
    status: str
    echo: str


@pytest.mark.live
def test_live_gemini_smoke() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        pytest.skip("GEMINI_API_KEY not set")
    registry = PromptRegistry(Path("prompts"))
    prompt = registry.render("smoke_echo", word="proveit")
    client = LLMClient.from_preset(
        "gemini",
        budget_limits=BudgetLimits(max_requests=2, max_usd=0.0),
    )
    res = complete_structured(
        client,
        [ChatMessage(role=MessageRole.USER, content=prompt.text)],
        _SmokeEcho,
        model=client.fast_model,
        prompt_version=prompt.prompt_version,
    )
    assert res.parsed is not None
    assert res.parsed.status == "ok"


@pytest.mark.live
def test_live_ollama_smoke() -> None:
    try:
        ping = httpx.get("http://localhost:11434/api/tags", timeout=2.0)
        if ping.status_code != 200:
            pytest.skip("Ollama server not healthy")
        models = [m.get("name", "") for m in ping.json().get("models", [])]
        if not models:
            pytest.skip("No local Ollama models pulled")
    except httpx.HTTPError:
        pytest.skip("Ollama not running on localhost:11434")

    registry = PromptRegistry(Path("prompts"))
    prompt = registry.render("smoke_echo", word="proveit")
    client = LLMClient.from_preset(
        "ollama",
        fast_model=models[0],
        strong_model=models[0],
        local_only=True,
        budget_limits=BudgetLimits(max_requests=2),
    )
    res = complete_structured(
        client,
        [ChatMessage(role=MessageRole.USER, content=prompt.text)],
        _SmokeEcho,
        model=client.fast_model,
        prompt_version=prompt.prompt_version,
    )
    assert res.parsed is not None
    assert res.parsed.status == "ok"
