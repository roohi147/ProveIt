"""Core Pydantic models and error types for the ProveIt LLM layer."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class LLMError(RuntimeError):
    """Base error for LLM provider, budget, or parsing failures."""


class BudgetExceededError(LLMError):
    """Raised before an LLM call that would exceed configured request/token/USD budgets."""


class LocalOnlyViolationError(LLMError):
    """Raised when `local_only=True` blocks a non-local provider or endpoint."""


class ProviderRateLimitError(LLMError):
    """Raised when retries are exhausted on HTTP 429 rate-limit responses."""

    def __init__(self, message: str, retry_after_seconds: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class MessageRole(StrEnum):
    """Chat message role."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ToolCall(BaseModel):
    """Normalized tool/function call emitted by a model."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolSpec(BaseModel):
    """JSON-schema tool specification passed to an LLM."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    parameters: dict[str, Any]


class ChatMessage(BaseModel):
    """Single message in an LLM conversation."""

    model_config = ConfigDict(frozen=True)

    role: MessageRole
    content: str = ""
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()


class TokenUsage(BaseModel):
    """Token counts and whether counts were provider-reported or estimated."""

    model_config = ConfigDict(frozen=True)

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False


class ModelPricing(BaseModel):
    """Per-1M-token USD pricing entry."""

    model_config = ConfigDict(frozen=True)

    input_per_1m_usd: float = 0.0
    output_per_1m_usd: float = 0.0


class ProviderPreset(BaseModel):
    """Configuration preset for an LLM provider."""

    model_config = ConfigDict(frozen=True)

    name: str
    kind: str
    base_url: str | None = None
    api_key_env: str | None = None
    default_fast_model: str
    default_strong_model: str
    supports_native_tools: bool = True
    default_rpm: int | None = None
    is_local: bool = False


class LLMDefaults(BaseModel):
    """Loaded defaults from `defaults.yml` (user-overridable)."""

    model_config = ConfigDict(frozen=True)

    default_provider: str
    providers: dict[str, ProviderPreset]
    pricing: dict[str, ModelPricing]


class LLMRequest(BaseModel):
    """Normalized request passed through budgets, caching, and providers."""

    model_config = ConfigDict(frozen=True)

    model: str
    messages: tuple[ChatMessage, ...]
    tools: tuple[ToolSpec, ...] = ()
    json_schema: dict[str, Any] | None = None
    json_schema_name: str = "response"
    temperature: float = 0.0
    max_output_tokens: int = 1024
    prompt_version: str = "unversioned"


class LLMResponse(BaseModel):
    """Normalized response returned by any `LLMProvider` or cache."""

    model_config = ConfigDict(frozen=True)

    provider: str
    model: str
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    cache_hit: bool = False
    prompt_version: str = "unversioned"
    raw_finish_reason: str | None = None
