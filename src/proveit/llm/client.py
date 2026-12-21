"""High-level LLM client combining presets, local-only guards, budgets, rate limits, and cache."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from urllib.parse import urlparse

from proveit.llm.cache import ExactLLMCache
from proveit.llm.models import (
    LLMError,
    LLMRequest,
    LLMResponse,
    LocalOnlyViolationError,
    ModelPricing,
)
from proveit.llm.pricing import BudgetLimits, BudgetTracker, load_llm_defaults
from proveit.llm.providers import (
    AnthropicProvider,
    LLMProvider,
    OpenAICompatibleProvider,
)
from proveit.llm.ratelimit import ClientRateLimiter, call_with_retries
from proveit.security.redaction import redact_llm_request


def _is_localhost_url(url: str | None) -> bool:
    if url is None:
        return False
    parsed = urlparse(url)
    return parsed.hostname in {"localhost", "127.0.0.1", "::1"}


def _read_dotenv_var(var_name: str, dotenv_path: Path | None = None) -> str | None:
    """Read `var_name` from a local `.env` file when not set in process environment."""
    path = dotenv_path or (Path.cwd() / ".env")
    if not path.is_file():
        return None
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        if key.strip() != var_name:
            continue
        cleaned = value.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
            cleaned = cleaned[1:-1]
        return cleaned.strip() or None
    return None


class LLMClient:
    """Unified gateway for all ProveIt LLM requests."""

    def __init__(
        self,
        *,
        provider: LLMProvider,
        fast_model: str,
        strong_model: str,
        budget: BudgetTracker | None = None,
        rate_limiter: ClientRateLimiter | None = None,
        cache: ExactLLMCache | None = None,
        max_retries: int = 3,
        base_retry_delay: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.provider = provider
        self.fast_model = fast_model
        self.strong_model = strong_model
        self.budget = budget or BudgetTracker()
        self.rate_limiter = rate_limiter or ClientRateLimiter(None, sleep_fn=sleep_fn)
        self.cache = cache
        self.max_retries = max_retries
        self.base_retry_delay = base_retry_delay
        self._sleep_fn = sleep_fn

    @classmethod
    def from_preset(
        cls,
        preset_name: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        fast_model: str | None = None,
        strong_model: str | None = None,
        supports_native_tools: bool | None = None,
        rpm: int | None = None,
        local_only: bool = False,
        budget_limits: BudgetLimits | None = None,
        pricing_override: Mapping[str, ModelPricing] | None = None,
        cache_db_path: Path | None = None,
        defaults_path: Path | None = None,
        max_retries: int = 3,
        timeout_seconds: float = 60.0,
    ) -> LLMClient:
        """Construct an `LLMClient` from a named preset in `defaults.yml`."""
        defaults = load_llm_defaults(defaults_path)
        resolved_name = preset_name or defaults.default_provider
        preset = defaults.providers.get(resolved_name)
        if preset is None:
            raise LLMError(
                f"Unknown LLM provider preset {resolved_name!r}. "
                f"Available: {', '.join(sorted(defaults.providers))}"
            )

        effective_base_url = base_url if base_url is not None else preset.base_url
        if local_only and (not preset.is_local or not _is_localhost_url(effective_base_url)):
            raise LocalOnlyViolationError(
                f"local_only=True refuses provider {preset.name!r} "
                f"(base_url={effective_base_url!r}). Use 'ollama' on localhost."
            )

        resolved_key = api_key
        if resolved_key is None and preset.api_key_env:
            resolved_key = os.environ.get(preset.api_key_env, "").strip() or _read_dotenv_var(
                preset.api_key_env
            )
        if preset.api_key_env and not resolved_key:
            raise LLMError(
                f"Missing API key for provider {preset.name!r}: "
                f"set environment variable {preset.api_key_env}."
            )

        merged_pricing = dict(defaults.pricing)
        if pricing_override:
            merged_pricing.update(pricing_override)

        native_tools = (
            supports_native_tools
            if supports_native_tools is not None
            else preset.supports_native_tools
        )

        provider: LLMProvider
        if preset.kind == "openai_compatible":
            provider = OpenAICompatibleProvider(
                name=preset.name,
                api_key=resolved_key or "local-no-key",
                base_url=effective_base_url,
                supports_native_tools=native_tools,
                pricing_table=merged_pricing,
                timeout_seconds=timeout_seconds,
            )
        elif preset.kind == "anthropic":
            provider = AnthropicProvider(
                name=preset.name,
                api_key=resolved_key or "",
                pricing_table=merged_pricing,
                timeout_seconds=timeout_seconds,
            )
        else:
            raise LLMError(f"Unsupported provider kind: {preset.kind!r}")

        effective_rpm = rpm if rpm is not None else preset.default_rpm
        cache = ExactLLMCache(cache_db_path) if cache_db_path is not None else None
        tracker = BudgetTracker(
            limits=budget_limits or BudgetLimits(),
            pricing_table=merged_pricing,
        )
        return cls(
            provider=provider,
            fast_model=fast_model or preset.default_fast_model,
            strong_model=strong_model or preset.default_strong_model,
            budget=tracker,
            rate_limiter=ClientRateLimiter(effective_rpm, sleep_fn=time.sleep),
            cache=cache,
            max_retries=max_retries,
        )

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Execute `request` through secret redaction -> cache -> budget -> rate limit -> retry."""
        safe_request = redact_llm_request(request)
        if self.cache is not None:
            cached = self.cache.get(self.provider.name, safe_request)
            if cached is not None:
                self.budget.record_response(cached.usage, 0.0, cache_hit=True)
                return cached

        self.budget.check_before_call(safe_request)
        self.rate_limiter.acquire()

        response = call_with_retries(
            lambda: self.provider.complete(safe_request),
            max_retries=self.max_retries,
            base_delay=self.base_retry_delay,
            sleep_fn=self._sleep_fn,
        )
        self.budget.record_response(response.usage, response.cost_usd, cache_hit=False)
        if self.cache is not None:
            self.cache.put(self.provider.name, safe_request, response)
        return response
