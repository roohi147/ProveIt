"""Unit tests for OpenAI-compatible, Anthropic, tool fallback, rate limiter, and 429 retries."""

from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx
import httpx2
import openai
import pytest

from proveit.llm import (
    AnthropicProvider,
    ChatMessage,
    ClientRateLimiter,
    LLMClient,
    LLMRequest,
    MessageRole,
    ModelPricing,
    OpenAICompatibleProvider,
    ProviderRateLimitError,
    ToolCall,
    ToolSpec,
    call_with_retries,
    parse_retry_after,
)


def _sample_tool() -> ToolSpec:
    return ToolSpec(
        name="read_file",
        description="Read lines from a repository file.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    )


def test_openai_compatible_native_tools_and_usage_fallback() -> None:
    seen_payloads: list[dict[str, Any]] = []
    call_count = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal call_count
        call_count += 1
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        if call_count == 1:
            return httpx2.Response(
                200,
                json={
                    "id": "c1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gemini-2.5-flash",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "tc-1",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": '{"path": "app.py"}',
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
                },
            )
        # Second response omits usage (like some Ollama endpoints) -> triggers estimate fallback.
        return httpx2.Response(
            200,
            json={
                "id": "c2",
                "object": "chat.completion",
                "created": 1,
                "model": "gemini-2.5-flash",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Found it in app.py."},
                    }
                ],
            },
        )

    transport = httpx2.MockTransport(handler)
    oai_client = openai.OpenAI(
        api_key="test",
        base_url="https://example.invalid/v1/",
        http_client=httpx2.Client(transport=transport),
        max_retries=0,
    )
    provider = OpenAICompatibleProvider(
        name="gemini",
        api_key="test",
        supports_native_tools=True,
        client=oai_client,
    )

    r1 = provider.complete(
        LLMRequest(
            model="gemini-2.5-flash",
            messages=(ChatMessage(role=MessageRole.USER, content="Read app.py"),),
            tools=(_sample_tool(),),
        )
    )
    assert len(r1.tool_calls) == 1
    assert r1.tool_calls[0] == ToolCall(id="tc-1", name="read_file", arguments={"path": "app.py"})
    assert r1.usage.estimated is False
    assert r1.usage.total_tokens == 28

    r2 = provider.complete(
        LLMRequest(
            model="gemini-2.5-flash",
            messages=(
                ChatMessage(role=MessageRole.USER, content="Read app.py"),
                ChatMessage(role=MessageRole.ASSISTANT, content="", tool_calls=r1.tool_calls),
                ChatMessage(role=MessageRole.TOOL, tool_call_id="tc-1", content="def main(): pass"),
            ),
            tools=(_sample_tool(),),
        )
    )
    assert r2.content == "Found it in app.py."
    assert r2.usage.estimated is True
    assert r2.usage.total_tokens > 0
    assert "tools" in seen_payloads[0]


def test_openai_compatible_json_fallback_tool_calling() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx2.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "created": 1,
                "model": "qwen3.5:4b",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "tool_calls": [
                                        {"name": "read_file", "arguments": {"path": "main.py"}}
                                    ],
                                    "content": "",
                                }
                            ),
                        },
                    }
                ],
            },
        )

    oai_client = openai.OpenAI(
        api_key="ollama",
        base_url="http://localhost:11434/v1",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    provider = OpenAICompatibleProvider(
        name="ollama",
        api_key="ollama",
        supports_native_tools=False,
        client=oai_client,
    )

    resp = provider.complete(
        LLMRequest(
            model="qwen3.5:4b",
            messages=(ChatMessage(role=MessageRole.USER, content="Inspect main.py"),),
            tools=(_sample_tool(),),
        )
    )
    assert "tools" not in seen_payloads[0]
    assert seen_payloads[0]["response_format"] == {"type": "json_object"}
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "read_file"
    assert resp.tool_calls[0].arguments == {"path": "main.py"}


def test_anthropic_provider_mocked_with_httpx2_transport() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/messages"
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx2.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-4-5",
                "stop_reason": "tool_use",
                "content": [
                    {"type": "text", "text": "Checking file."},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "read_file",
                        "input": {"path": "core.py"},
                    },
                ],
                "usage": {"input_tokens": 100, "output_tokens": 50},
            },
        )

    anth_client = anthropic.Anthropic(
        api_key="test-ant",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    provider = AnthropicProvider(
        api_key="test-ant",
        pricing_table={
            "claude-haiku-4-5": ModelPricing(
                input_per_1m_usd=1.0,
                output_per_1m_usd=2.0,
            )
        },
        client=anth_client,
    )
    resp = provider.complete(
        LLMRequest(
            model="claude-haiku-4-5",
            messages=(
                ChatMessage(role=MessageRole.SYSTEM, content="Be concise."),
                ChatMessage(role=MessageRole.USER, content="Check core.py"),
                ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content="Calling",
                    tool_calls=(ToolCall(id="t0", name="read_file", arguments={"path": "a.py"}),),
                ),
                ChatMessage(role=MessageRole.TOOL, tool_call_id="t0", content="ok"),
            ),
            tools=(_sample_tool(),),
        )
    )
    assert len(seen_payloads) == 1
    assert seen_payloads[0]["system"] == "Be concise."
    assert len(seen_payloads[0]["tools"]) == 1
    assert resp.content == "Checking file."
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "toolu_1"
    assert resp.tool_calls[0].name == "read_file"
    assert resp.tool_calls[0].arguments == {"path": "core.py"}
    assert resp.usage.total_tokens == 150
    assert resp.cost_usd == pytest.approx(0.0002)


def test_429_retry_after_and_rate_limiter() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx2.Response(
                429,
                headers={"Retry-After": "3"},
                json={"error": {"message": "Rate limit exceeded"}},
            )
        return httpx2.Response(
            200,
            json={
                "id": "ok",
                "object": "chat.completion",
                "created": 1,
                "model": "gemini-2.5-flash-lite",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "recovered"},
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
        )

    oai_client = openai.OpenAI(
        api_key="test",
        base_url="https://example.invalid/v1/",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    provider = OpenAICompatibleProvider(name="gemini", api_key="test", client=oai_client)
    client = LLMClient(
        provider=provider,
        fast_model="gemini-2.5-flash-lite",
        strong_model="gemini-2.5-flash",
        max_retries=2,
        base_retry_delay=0.5,
        sleep_fn=sleeps.append,
    )
    resp = client.complete(
        LLMRequest(
            model="gemini-2.5-flash-lite",
            messages=(ChatMessage(role=MessageRole.USER, content="hi"),),
        )
    )
    assert resp.content == "recovered"
    assert attempts == 2
    assert len(sleeps) == 1 and sleeps[0] >= 3.0

    # Exhausting retries on persistent 429 raises ProviderRateLimitError.
    def always_429() -> str:
        req = httpx.Request("GET", "https://example.invalid")
        res = httpx.Response(429, headers={"Retry-After": "5"}, request=req)
        raise httpx.HTTPStatusError("429", request=req, response=res)

    exhaust_sleeps: list[float] = []
    with pytest.raises(ProviderRateLimitError) as exc_info:
        call_with_retries(
            always_429,
            max_retries=1,
            base_delay=0.1,
            sleep_fn=exhaust_sleeps.append,
            rng=lambda: 0.0,
        )
    assert exc_info.value.retry_after_seconds == 5.0
    assert exhaust_sleeps == [5.0]
    assert parse_retry_after("2.5") == 2.5

    # Client-side RPM rate limiter sleeps until oldest timestamp exits 60s window.
    now = [100.0]
    limiter_sleeps: list[float] = []

    def fake_sleep(sec: float) -> None:
        limiter_sleeps.append(sec)
        now[0] += sec

    limiter = ClientRateLimiter(rpm=2, clock=lambda: now[0], sleep_fn=fake_sleep)
    assert limiter.acquire() == 0.0
    now[0] = 110.0
    assert limiter.acquire() == 0.0
    now[0] = 120.0
    slept = limiter.acquire()
    assert slept == pytest.approx(40.0)
    assert limiter_sleeps == [pytest.approx(40.0)]
