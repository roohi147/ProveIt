"""Unit tests for LLM presets, budgets, exact cache, local_only guard, and prompt registry."""

from __future__ import annotations

from pathlib import Path

import pytest
from jinja2 import UndefinedError
from pydantic import BaseModel

from proveit.llm import (
    BudgetExceededError,
    BudgetLimits,
    BudgetTracker,
    ChatMessage,
    ExactLLMCache,
    FakeLLM,
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    LocalOnlyViolationError,
    MessageRole,
    ModelPricing,
    PromptRegistry,
    TokenUsage,
    complete_structured,
    load_llm_defaults,
)


def _req(text: str = "hello", model: str = "gpt-4o-mini", prompt_version: str = "v1") -> LLMRequest:
    return LLMRequest(
        model=model,
        messages=(ChatMessage(role=MessageRole.USER, content=text),),
        max_output_tokens=100,
        prompt_version=prompt_version,
    )


def test_defaults_yaml_loaded_without_hardcoded_models() -> None:
    defaults = load_llm_defaults()
    assert defaults.default_provider == "gemini"
    assert (
        defaults.providers["gemini"].base_url
        == "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    assert defaults.providers["ollama"].is_local is True
    assert defaults.providers["ollama"].supports_native_tools is False
    assert defaults.pricing["gemini-3.8-flash"].input_per_1m_usd == 0.0
    assert defaults.pricing["gpt-6-luna"].output_per_1m_usd == pytest.approx(0.50)
    assert defaults.pricing["gpt-6.2-sol"].output_per_1m_usd == pytest.approx(10.00)
    assert defaults.pricing["claude-haiku-5-5"].input_per_1m_usd == pytest.approx(0.10)
    assert defaults.pricing["claude-sonnet-5-5"].output_per_1m_usd == pytest.approx(10.00)
    assert defaults.providers["ollama"].default_fast_model == "qwen2.5-coder:3b"
    assert defaults.providers["ollama"].default_strong_model == "qwen3.5:4b"


def test_budget_guard_stops_before_overspend() -> None:
    pricing = {"paid-model": ModelPricing(input_per_1m_usd=1000.0, output_per_1m_usd=1000.0)}
    fake = FakeLLM(
        [
            LLMResponse(
                provider="fake",
                model="paid-model",
                content="ok",
                usage=TokenUsage(input_tokens=10, output_tokens=10, total_tokens=20),
                cost_usd=0.02,
            )
        ],
        pricing_table=pricing,
    )
    tracker = BudgetTracker(
        limits=BudgetLimits(max_usd=0.05, max_requests=2),
        pricing_table=pricing,
    )
    client = LLMClient(
        provider=fake, fast_model="paid-model", strong_model="paid-model", budget=tracker
    )

    # First call est cost with max_output_tokens=100 at $1000/1M > $0.05 -> blocked first.
    with pytest.raises(BudgetExceededError, match="USD budget"):
        client.complete(_req("hi", model="paid-model"))
    assert len(fake.requests) == 0

    # With small max_output_tokens, 1st call succeeds, 2nd call hits max_requests=1.
    req_small = LLMRequest(
        model="paid-model",
        messages=(ChatMessage(role=MessageRole.USER, content="hi"),),
        max_output_tokens=10,
    )
    tracker2 = BudgetTracker(
        limits=BudgetLimits(max_requests=1, max_tokens=500), pricing_table=pricing
    )
    client2 = LLMClient(
        provider=fake, fast_model="paid-model", strong_model="paid-model", budget=tracker2
    )
    resp = client2.complete(req_small)
    assert resp.content == "ok"
    assert tracker2.requests_made == 1

    with pytest.raises(BudgetExceededError, match="Request budget"):
        client2.complete(req_small)
    assert len(fake.requests) == 1

    # Token budget guard stops before calling provider.
    tracker3 = BudgetTracker(limits=BudgetLimits(max_tokens=50), pricing_table=pricing)
    client3 = LLMClient(
        provider=fake, fast_model="paid-model", strong_model="paid-model", budget=tracker3
    )
    with pytest.raises(BudgetExceededError, match="Token budget"):
        client3.complete(_req("x" * 200, model="paid-model"))
    assert len(fake.requests) == 1


def test_exact_cache_hits_and_bypasses_budget_and_provider(tmp_path: Path) -> None:
    cache = ExactLLMCache(tmp_path / "llm_cache.sqlite")
    fake = FakeLLM(
        [
            LLMResponse(provider="fake", model="m", content="cached-answer"),
            LLMResponse(provider="fake", model="m", content="v2-answer"),
        ]
    )
    tracker = BudgetTracker(limits=BudgetLimits(max_requests=2))
    client = LLMClient(
        provider=fake,
        fast_model="m",
        strong_model="m",
        budget=tracker,
        cache=cache,
    )

    r1 = client.complete(_req("where is auth?", model="m", prompt_version="ask.v1"))
    assert r1.cache_hit is False
    assert r1.content == "cached-answer"
    assert tracker.requests_made == 1

    # Exact same request hits cache (0 extra requests).
    r1_cached = client.complete(_req("where is auth?", model="m", prompt_version="ask.v1"))
    assert r1_cached.cache_hit is True
    assert r1_cached.content == "cached-answer"
    assert tracker.requests_made == 1
    assert tracker.cache_hits == 1
    assert len(fake.requests) == 1

    # Different prompt_version misses cache.
    r2 = client.complete(_req("where is auth?", model="m", prompt_version="ask.v2"))
    assert r2.cache_hit is False
    assert r2.content == "v2-answer"
    assert len(fake.requests) == 2


def test_local_only_and_preset_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        LLMClient.from_preset("gemini")

    with pytest.raises(LocalOnlyViolationError):
        LLMClient.from_preset("gemini", api_key="dummy", local_only=True)

    with pytest.raises(LocalOnlyViolationError):
        LLMClient.from_preset("ollama", base_url="https://remote.example.com/v1", local_only=True)

    local_client = LLMClient.from_preset("ollama", local_only=True)
    assert local_client.provider.name == "ollama"
    assert local_client.provider.supports_native_tools is False

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    gem_client = LLMClient.from_preset("gemini")
    assert gem_client.fast_model == "gemini-3.5-flash-lite"
    assert gem_client.strong_model == "gemini-3.8-flash"


def test_prompt_registry_versioning_and_strict_vars(tmp_path: Path) -> None:
    pdir = tmp_path / "prompts"
    pdir.mkdir()
    (pdir / "answer.v1.j2").write_text("V1: {{ q }}", encoding="utf-8")
    (pdir / "answer.v2.j2").write_text("V2: {{ q }} ({{ sha }})", encoding="utf-8")

    reg = PromptRegistry(pdir)
    assert reg.available_versions("answer") == [1, 2]
    latest = reg.render("answer", q="How?", sha="abc")
    assert latest.prompt_version == "answer.v2"
    assert latest.text == "V2: How? (abc)"

    v1 = reg.render("answer", version=1, q="How?")
    assert v1.prompt_version == "answer.v1"

    with pytest.raises(UndefinedError):
        reg.render("answer", version=2, q="Missing sha")
    with pytest.raises(FileNotFoundError):
        reg.render("nonexistent")


class _EchoOut(BaseModel):
    status: str
    echo: str


def test_structured_output_repair_and_drop() -> None:
    # 1. Valid JSON wrapped in markdown fence
    c1 = LLMClient(
        provider=FakeLLM(
            [
                LLMResponse(
                    provider="fake", model="m", content='```json\n{"status":"ok","echo":"hi"}\n```'
                )
            ]
        ),
        fast_model="m",
        strong_model="m",
    )
    res1 = complete_structured(c1, [ChatMessage(role=MessageRole.USER, content="hi")], _EchoOut)
    assert res1.parsed == _EchoOut(status="ok", echo="hi")
    assert res1.attempts == 1
    assert res1.repaired is False

    # 2. Invalid first attempt -> repaired on retry
    c2 = LLMClient(
        provider=FakeLLM(
            [
                LLMResponse(provider="fake", model="m", content='{"status": "ok"}'),
                LLMResponse(
                    provider="fake", model="m", content='{"status": "ok", "echo": "fixed"}'
                ),
            ]
        ),
        fast_model="m",
        strong_model="m",
    )
    res2 = complete_structured(c2, [ChatMessage(role=MessageRole.USER, content="hi")], _EchoOut)
    assert res2.parsed == _EchoOut(status="ok", echo="fixed")
    assert res2.attempts == 2
    assert res2.repaired is True

    # 3. Invalid twice -> dropped cleanly with error recorded
    c3 = LLMClient(
        provider=FakeLLM(
            [
                LLMResponse(provider="fake", model="m", content="not json"),
                LLMResponse(provider="fake", model="m", content="still bad"),
            ]
        ),
        fast_model="m",
        strong_model="m",
    )
    res3 = complete_structured(c3, [ChatMessage(role=MessageRole.USER, content="hi")], _EchoOut)
    assert res3.parsed is None
    assert res3.attempts == 2
    assert res3.error is not None


def test_from_preset_reads_api_key_from_dotenv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text('GEMINI_API_KEY="gem-from-dotenv"\n', encoding="utf-8")

    client = LLMClient.from_preset("gemini")
    assert client.strong_model == "gemini-3.8-flash"
