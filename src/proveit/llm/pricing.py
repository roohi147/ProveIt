"""Config-driven pricing table, token estimation fallback, and hard budget guards."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from proveit.llm.models import (
    BudgetExceededError,
    ChatMessage,
    LLMDefaults,
    LLMRequest,
    ModelPricing,
    ProviderPreset,
    TokenUsage,
)

_DEFAULTS_PATH = Path(__file__).with_name("defaults.yml")


def load_llm_defaults(path: Path | None = None) -> LLMDefaults:
    """Load provider presets and pricing table from YAML config."""
    target = path or _DEFAULTS_PATH
    raw: dict[str, Any] = yaml.safe_load(target.read_text(encoding="utf-8")) or {}

    providers: dict[str, ProviderPreset] = {}
    for name, entry in (raw.get("providers") or {}).items():
        providers[name] = ProviderPreset(name=name, **entry)

    pricing: dict[str, ModelPricing] = {}
    for model_name, entry in (raw.get("pricing") or {}).items():
        pricing[model_name] = ModelPricing(**entry)

    return LLMDefaults(
        default_provider=str(raw.get("default_provider", "gemini")),
        providers=providers,
        pricing=pricing,
    )


def estimate_text_tokens(text: str) -> int:
    """Conservative ~4 chars/token heuristic when provider usage fields are missing."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def estimate_messages_tokens(messages: Sequence[ChatMessage]) -> int:
    """Estimate input tokens across chat messages + framing overhead."""
    total = 0
    for msg in messages:
        total += 4 + estimate_text_tokens(msg.content)
        for tc in msg.tool_calls:
            total += estimate_text_tokens(tc.name) + estimate_text_tokens(str(tc.arguments))
    return total


def compute_cost_usd(
    model: str,
    usage: TokenUsage,
    pricing_table: Mapping[str, ModelPricing],
) -> float:
    """Compute USD cost for `usage` using the configured pricing table."""
    entry = pricing_table.get(model)
    if entry is None:
        return 0.0
    in_cost = (usage.input_tokens / 1_000_000.0) * entry.input_per_1m_usd
    out_cost = (usage.output_tokens / 1_000_000.0) * entry.output_per_1m_usd
    return round(in_cost + out_cost, 8)


@dataclass
class BudgetLimits:
    """Hard caps enforced prior to each uncached LLM request."""

    max_usd: float | None = None
    max_requests: int | None = None
    max_tokens: int | None = None


@dataclass
class BudgetTracker:
    """Tracks requests, tokens, and USD spent and stops before exceeding limits."""

    limits: BudgetLimits = field(default_factory=BudgetLimits)
    pricing_table: Mapping[str, ModelPricing] = field(default_factory=dict)
    requests_made: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        """Total tokens consumed across all recorded calls."""
        return self.input_tokens + self.output_tokens

    def check_before_call(self, request: LLMRequest) -> None:
        """Raise `BudgetExceededError` before calling the provider if limits would be exceeded."""
        if (
            self.limits.max_requests is not None
            and self.requests_made + 1 > self.limits.max_requests
        ):
            raise BudgetExceededError(
                "Request budget exceeded: "
                f"{self.requests_made}/{self.limits.max_requests} requests used."
            )

        est_input = estimate_messages_tokens(request.messages)
        projected_total = self.total_tokens + est_input + request.max_output_tokens
        if self.limits.max_tokens is not None and projected_total > self.limits.max_tokens:
            raise BudgetExceededError(
                f"Token budget would be exceeded: projected {projected_total} > "
                f"limit {self.limits.max_tokens}."
            )

        if self.limits.max_usd is not None:
            est_usage = TokenUsage(
                input_tokens=est_input,
                output_tokens=request.max_output_tokens,
                total_tokens=est_input + request.max_output_tokens,
                estimated=True,
            )
            est_call_cost = compute_cost_usd(request.model, est_usage, self.pricing_table)
            if self.cost_usd + est_call_cost > self.limits.max_usd + 1e-12:
                raise BudgetExceededError(
                    f"USD budget would be exceeded: spent ${self.cost_usd:.6f} + "
                    f"est ${est_call_cost:.6f} > limit ${self.limits.max_usd:.6f}."
                )

    def record_response(self, usage: TokenUsage, cost_usd: float, *, cache_hit: bool) -> None:
        """Record completed call (or cache hit) usage and cost."""
        if cache_hit:
            self.cache_hits += 1
            return
        self.requests_made += 1
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.cost_usd = round(self.cost_usd + cost_usd, 8)
