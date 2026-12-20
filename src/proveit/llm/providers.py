"""LLMProvider protocol, OpenAICompatibleProvider, AnthropicProvider, and FakeLLM."""

from __future__ import annotations

import inspect
import json
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

import anthropic
import openai
from anthropic.types import (
    MessageParam as AnthropicMessageParam,
)
from anthropic.types import (
    TextBlock,
    TextBlockParam,
    ToolUseBlock,
    ToolUseBlockParam,
)
from openai.types.chat import (
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionMessageParam,
    ChatCompletionToolParam,
)
from openai.types.shared_params import FunctionDefinition

from proveit.llm.models import (
    ChatMessage,
    LLMRequest,
    LLMResponse,
    MessageRole,
    ModelPricing,
    TokenUsage,
    ToolCall,
    ToolSpec,
)
from proveit.llm.pricing import (
    compute_cost_usd,
    estimate_messages_tokens,
    estimate_text_tokens,
)
from proveit.llm.structured import extract_json_payload


class LLMProvider(Protocol):
    """Protocol implemented by all LLM transport providers."""

    name: str
    supports_native_tools: bool

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Execute a single completion request against the underlying provider."""
        ...


def build_tool_fallback_instruction(tools: Sequence[ToolSpec]) -> str:
    """Build a JSON-mode tool-calling instruction for models lacking native tool support."""
    tool_defs = [
        {
            "name": t.name,
            "description": t.description,
            "parameters": t.parameters,
        }
        for t in tools
    ]
    return (
        "You have access to tools. When you need to call a tool, respond ONLY with a JSON object "
        'in the shape {"tool_calls": [{"name": "<tool_name>", "arguments": {...}}], '
        '"content": ""}. '
        "When you are ready to answer directly with no tool calls, respond with "
        '{"tool_calls": [], "content": "<your answer>"}.\n'
        f"Available tools:\n{json.dumps(tool_defs)}"
    )


def parse_tool_fallback_response(raw_text: str) -> tuple[str, tuple[ToolCall, ...]]:
    """Parse JSON-mode fallback tool calls; returns `(content, tool_calls)`."""
    payload = extract_json_payload(raw_text)
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return raw_text, ()

    if not isinstance(data, dict):
        return raw_text, ()

    raw_calls = data.get("tool_calls")
    content = str(data.get("content", "")) if "content" in data else ""
    if not isinstance(raw_calls, list):
        return (content or raw_text), ()

    parsed_calls: list[ToolCall] = []
    for idx, item in enumerate(raw_calls):
        if not isinstance(item, dict) or "name" not in item:
            continue
        args = item.get("arguments")
        arg_dict: dict[str, Any] = dict(args) if isinstance(args, dict) else {}
        parsed_calls.append(
            ToolCall(
                id=str(item.get("id", f"fallback-call-{idx + 1}")),
                name=str(item["name"]),
                arguments=arg_dict,
            )
        )
    return content, tuple(parsed_calls)


def _to_openai_messages(
    messages: Sequence[ChatMessage],
    *,
    extra_system: str | None = None,
) -> list[ChatCompletionMessageParam]:
    out: list[ChatCompletionMessageParam] = []
    if extra_system:
        out.append({"role": "system", "content": extra_system})
    for msg in messages:
        if msg.role == MessageRole.SYSTEM:
            out.append({"role": "system", "content": msg.content})
        elif msg.role == MessageRole.USER:
            out.append({"role": "user", "content": msg.content})
        elif msg.role == MessageRole.TOOL:
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id or "call-1",
                    "content": msg.content,
                }
            )
        elif msg.role == MessageRole.ASSISTANT:
            if msg.tool_calls:
                tc_payload: list[ChatCompletionMessageFunctionToolCallParam] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in msg.tool_calls
                ]
                out.append(
                    {
                        "role": "assistant",
                        "content": msg.content or None,
                        "tool_calls": tc_payload,
                    }
                )
            else:
                out.append({"role": "assistant", "content": msg.content})
    return out


class OpenAICompatibleProvider:
    """Provider using `openai.OpenAI` for Gemini, Ollama, vLLM, or OpenAI endpoints."""

    def __init__(
        self,
        *,
        name: str,
        api_key: str,
        base_url: str | None = None,
        supports_native_tools: bool = True,
        pricing_table: Mapping[str, ModelPricing] | None = None,
        timeout_seconds: float = 60.0,
        client: openai.OpenAI | None = None,
    ) -> None:
        self.name = name
        self.supports_native_tools = supports_native_tools
        self.pricing_table = dict(pricing_table or {})
        self._client = client or openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=0,
        )

    def complete(self, request: LLMRequest) -> LLMResponse:
        start = time.perf_counter()
        extra_system_parts: list[str] = []
        use_fallback_tools = bool(request.tools) and not self.supports_native_tools
        if use_fallback_tools:
            extra_system_parts.append(build_tool_fallback_instruction(request.tools))
        if request.json_schema is not None:
            extra_system_parts.append(
                f"Respond ONLY with valid JSON matching schema `{request.json_schema_name}`:\n"
                f"{json.dumps(request.json_schema)}"
            )

        extra_system = "\n\n".join(extra_system_parts) if extra_system_parts else None
        oai_messages = _to_openai_messages(request.messages, extra_system=extra_system)

        kwargs: dict[str, Any] = {
            "model": request.model,
            "messages": oai_messages,
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
        }
        if request.tools and self.supports_native_tools:
            oai_tools: list[ChatCompletionToolParam] = [
                {
                    "type": "function",
                    "function": FunctionDefinition(
                        name=t.name,
                        description=t.description,
                        parameters=t.parameters,
                    ),
                }
                for t in request.tools
            ]
            kwargs["tools"] = oai_tools
        elif request.json_schema is not None or use_fallback_tools:
            kwargs["response_format"] = {"type": "json_object"}

        completion = self._client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0

        choice = completion.choices[0]
        raw_content = choice.message.content or ""
        tool_calls: list[ToolCall] = []

        if use_fallback_tools:
            content, parsed_fallback = parse_tool_fallback_response(raw_content)
            tool_calls.extend(parsed_fallback)
        else:
            content = raw_content
            for tc in choice.message.tool_calls or ():
                fn = getattr(tc, "function", None)
                if fn is None:
                    continue
                raw_args = getattr(fn, "arguments", "{}") or "{}"
                try:
                    parsed_args = json.loads(raw_args)
                    arg_dict = parsed_args if isinstance(parsed_args, dict) else {}
                except json.JSONDecodeError:
                    arg_dict = {}
                tool_calls.append(
                    ToolCall(
                        id=str(getattr(tc, "id", "call-1")),
                        name=str(getattr(fn, "name", "")),
                        arguments=arg_dict,
                    )
                )

        if completion.usage is not None:
            in_tok = int(completion.usage.prompt_tokens or 0)
            out_tok = int(completion.usage.completion_tokens or 0)
            tot_tok = int(completion.usage.total_tokens or (in_tok + out_tok))
            usage = TokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=tot_tok,
                estimated=False,
            )
        else:
            in_tok = estimate_messages_tokens(request.messages)
            out_tok = estimate_text_tokens(raw_content)
            usage = TokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
                estimated=True,
            )

        cost = compute_cost_usd(request.model, usage, self.pricing_table)
        return LLMResponse(
            provider=self.name,
            model=request.model,
            content=content,
            tool_calls=tuple(tool_calls),
            usage=usage,
            cost_usd=cost,
            latency_ms=round(latency_ms, 2),
            cache_hit=False,
            prompt_version=request.prompt_version,
            raw_finish_reason=choice.finish_reason,
        )


class AnthropicProvider:
    """Provider wrapping the official `anthropic` SDK."""

    def __init__(
        self,
        *,
        name: str = "anthropic",
        api_key: str,
        pricing_table: Mapping[str, ModelPricing] | None = None,
        timeout_seconds: float = 60.0,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self.name = name
        self.supports_native_tools = True
        self.pricing_table = dict(pricing_table or {})
        self._client = client or anthropic.Anthropic(
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=0,
        )

    def complete(self, request: LLMRequest) -> LLMResponse:
        start = time.perf_counter()
        system_parts: list[str] = []
        anth_messages: list[AnthropicMessageParam] = []

        for msg in request.messages:
            if msg.role == MessageRole.SYSTEM:
                system_parts.append(msg.content)
            elif msg.role == MessageRole.USER:
                anth_messages.append({"role": "user", "content": msg.content})
            elif msg.role == MessageRole.TOOL:
                anth_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": msg.tool_call_id or "call-1",
                                "content": msg.content,
                            }
                        ],
                    }
                )
            elif msg.role == MessageRole.ASSISTANT:
                if msg.tool_calls:
                    blocks: list[TextBlockParam | ToolUseBlockParam] = []
                    if msg.content:
                        blocks.append(TextBlockParam(type="text", text=msg.content))
                    for tc in msg.tool_calls:
                        blocks.append(
                            ToolUseBlockParam(
                                type="tool_use",
                                id=tc.id,
                                name=tc.name,
                                input=tc.arguments,
                            )
                        )
                    anth_messages.append({"role": "assistant", "content": blocks})
                else:
                    anth_messages.append({"role": "assistant", "content": msg.content})

        if request.json_schema is not None:
            system_parts.append(
                f"Respond ONLY with valid JSON matching schema `{request.json_schema_name}`:\n"
                f"{json.dumps(request.json_schema)}"
            )

        kwargs: dict[str, Any] = {
            "model": request.model,
            "messages": anth_messages,
            "max_tokens": request.max_output_tokens,
        }
        # anthropic >=2.x removed `temperature` from Messages.create; pass only when supported.
        if "temperature" in inspect.signature(self._client.messages.create).parameters:
            kwargs["temperature"] = request.temperature
        if system_parts:
            kwargs["system"] = "\n\n".join(system_parts)
        if request.tools:
            kwargs["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in request.tools
            ]

        resp = self._client.messages.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in resp.content:
            if isinstance(block, TextBlock):
                text_parts.append(block.text)
            elif isinstance(block, ToolUseBlock):
                tool_input = block.input if isinstance(block.input, dict) else {}
                tool_calls.append(
                    ToolCall(
                        id=block.id,
                        name=block.name,
                        arguments=dict(tool_input),
                    )
                )

        usage = TokenUsage(
            input_tokens=int(resp.usage.input_tokens),
            output_tokens=int(resp.usage.output_tokens),
            total_tokens=int(resp.usage.input_tokens + resp.usage.output_tokens),
            estimated=False,
        )
        cost = compute_cost_usd(request.model, usage, self.pricing_table)
        return LLMResponse(
            provider=self.name,
            model=request.model,
            content="\n".join(text_parts),
            tool_calls=tuple(tool_calls),
            usage=usage,
            cost_usd=cost,
            latency_ms=round(latency_ms, 2),
            cache_hit=False,
            prompt_version=request.prompt_version,
            raw_finish_reason=resp.stop_reason,
        )


ScriptedStep = LLMResponse | BaseException | Callable[[LLMRequest], LLMResponse]


class FakeLLM:
    """Deterministic scripted LLM provider for unit, integration, and CI tests."""

    def __init__(
        self,
        steps: Sequence[ScriptedStep] = (),
        *,
        name: str = "fake",
        supports_native_tools: bool = True,
        pricing_table: Mapping[str, ModelPricing] | None = None,
    ) -> None:
        self.name = name
        self.supports_native_tools = supports_native_tools
        self.pricing_table = dict(pricing_table or {})
        self._steps: deque[ScriptedStep] = deque(steps)
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self._steps:
            raise AssertionError("FakeLLM exhausted scripted responses.")
        step = self._steps.popleft()
        if isinstance(step, BaseException):
            raise step
        resp = step(request) if callable(step) else step
        if resp.usage.total_tokens == 0 and (request.messages or resp.content):
            in_tok = estimate_messages_tokens(request.messages)
            out_tok = estimate_text_tokens(resp.content)
            usage = TokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
                estimated=True,
            )
            cost = compute_cost_usd(request.model, usage, self.pricing_table)
            return resp.model_copy(
                update={
                    "usage": usage,
                    "cost_usd": cost,
                    "prompt_version": request.prompt_version,
                }
            )
        return resp.model_copy(update={"prompt_version": request.prompt_version})
