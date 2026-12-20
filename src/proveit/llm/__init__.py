"""LLM provider abstraction, presets, structured output, budgets, rate limiting, and caching."""

from __future__ import annotations

from proveit.llm.cache import ExactLLMCache, compute_request_hash
from proveit.llm.client import LLMClient
from proveit.llm.models import (
    BudgetExceededError,
    ChatMessage,
    LLMDefaults,
    LLMError,
    LLMRequest,
    LLMResponse,
    LocalOnlyViolationError,
    MessageRole,
    ModelPricing,
    ProviderPreset,
    ProviderRateLimitError,
    TokenUsage,
    ToolCall,
    ToolSpec,
)
from proveit.llm.pricing import (
    BudgetLimits,
    BudgetTracker,
    compute_cost_usd,
    estimate_messages_tokens,
    estimate_text_tokens,
    load_llm_defaults,
)
from proveit.llm.prompts import PromptRegistry, RenderedPrompt
from proveit.llm.providers import (
    AnthropicProvider,
    FakeLLM,
    LLMProvider,
    OpenAICompatibleProvider,
    build_tool_fallback_instruction,
    parse_tool_fallback_response,
)
from proveit.llm.ratelimit import (
    ClientRateLimiter,
    call_with_retries,
    parse_retry_after,
)
from proveit.llm.structured import (
    StructuredOutputResult,
    complete_structured,
    extract_json_payload,
)

__all__ = [
    "AnthropicProvider",
    "BudgetExceededError",
    "BudgetLimits",
    "BudgetTracker",
    "ChatMessage",
    "ClientRateLimiter",
    "ExactLLMCache",
    "FakeLLM",
    "LLMClient",
    "LLMDefaults",
    "LLMError",
    "LLMProvider",
    "LLMRequest",
    "LLMResponse",
    "LocalOnlyViolationError",
    "MessageRole",
    "ModelPricing",
    "OpenAICompatibleProvider",
    "PromptRegistry",
    "ProviderPreset",
    "ProviderRateLimitError",
    "RenderedPrompt",
    "StructuredOutputResult",
    "TokenUsage",
    "ToolCall",
    "ToolSpec",
    "build_tool_fallback_instruction",
    "call_with_retries",
    "complete_structured",
    "compute_cost_usd",
    "compute_request_hash",
    "estimate_messages_tokens",
    "estimate_text_tokens",
    "extract_json_payload",
    "load_llm_defaults",
    "parse_retry_after",
    "parse_tool_fallback_response",
]
