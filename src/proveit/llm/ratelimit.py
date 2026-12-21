"""Client-side RPM rate limiter and 429/Retry-After exponential backoff."""

from __future__ import annotations

import random
import threading
import time
from collections import deque
from collections.abc import Callable
from email.utils import parsedate_to_datetime

import httpx

from proveit.llm.models import ProviderRateLimitError


class ClientRateLimiter:
    """Sliding-window requests-per-minute limiter safe for free-tier APIs."""

    def __init__(
        self,
        rpm: int | None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if rpm is not None and rpm < 1:
            raise ValueError("rpm must be >= 1 when specified")
        self.rpm = rpm
        self._clock = clock
        self._sleep = sleep_fn
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """Wait if needed to respect `rpm` and return total seconds slept."""
        if self.rpm is None:
            return 0.0

        slept = 0.0
        while True:
            wait_seconds = 0.0
            with self._lock:
                now = self._clock()
                cutoff = now - 60.0
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()
                if len(self._timestamps) < self.rpm:
                    self._timestamps.append(now)
                    return slept
                oldest = self._timestamps[0]
                wait_seconds = max(0.0, (oldest + 60.0) - now)
            if wait_seconds > 0:
                self._sleep(wait_seconds)
                slept += wait_seconds


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse an HTTP `Retry-After` header (seconds or HTTP date) into seconds."""
    if not header_value:
        return None
    stripped = header_value.strip()
    try:
        seconds = float(stripped)
        return max(0.0, seconds)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(stripped)
        delta = dt.timestamp() - time.time()
        return max(0.0, delta)
    except (TypeError, ValueError):
        return None


def extract_retry_after_from_exc(exc: BaseException) -> tuple[int | None, float | None]:
    """Extract `(status_code, retry_after_seconds)` from HTTP/SDK exceptions if present."""
    status_code = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if response is not None and isinstance(response, httpx.Response):
        status_code = response.status_code
        retry_after = parse_retry_after(response.headers.get("retry-after"))
        return status_code, retry_after

    headers = getattr(response, "headers", None)
    retry_after = None
    if headers is not None and hasattr(headers, "get"):
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if isinstance(raw, str):
            retry_after = parse_retry_after(raw)
    if isinstance(status_code, int):
        return status_code, retry_after
    return None, retry_after


def is_daily_quota_error(exc: BaseException, retry_after: float | None = None) -> bool:
    """Return True when a 429 indicates daily/project quota exhaustion rather than burst RPM."""
    if retry_after is not None and retry_after > 60.0:
        return True
    msg = str(exc).lower()
    daily_markers = (
        "perday",
        "requestsperday",
        "generaterequestsperday",
        "daily limit",
        "quota exceeded for quota metric",
        "limit: 0",
    )
    return any(m in msg for m in daily_markers)


def is_retryable_exception(exc: BaseException) -> bool:
    """Return True for transient 429 bursts, 5xx, timeouts, and connection errors."""
    status_code, retry_after = extract_retry_after_from_exc(exc)
    if status_code == 429:
        return not is_daily_quota_error(exc, retry_after)
    if status_code is not None:
        return 500 <= status_code < 600
    if "ratelimit" in type(exc).__name__.lower() and is_daily_quota_error(exc, retry_after):
        return False
    name = type(exc).__name__
    return name in {
        "APITimeoutError",
        "APIConnectionError",
        "RateLimitError",
        "InternalServerError",
        "TimeoutException",
        "ConnectError",
        "ReadTimeout",
    }


def call_with_retries[T](
    fn: Callable[[], T],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    jitter_ratio: float = 0.25,
    sleep_fn: Callable[[float], None] = time.sleep,
    rng: Callable[[], float] = random.random,
) -> T:
    """Invoke `fn()` with exponential backoff + jitter and explicit 429 Retry-After support."""
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            status_code, retry_after = extract_retry_after_from_exc(exc)
            if attempt >= max_retries or not is_retryable_exception(exc):
                if status_code == 429 or "ratelimit" in type(exc).__name__.lower():
                    kind = (
                        "Daily quota exhausted"
                        if is_daily_quota_error(exc, retry_after)
                        else f"Rate limit (429) persisted after {attempt} retries"
                    )
                    raise ProviderRateLimitError(
                        f"{kind}: {exc}",
                        retry_after_seconds=retry_after,
                    ) from exc
                raise

            exp_delay = min(max_delay, base_delay * (2**attempt))
            jitter = exp_delay * jitter_ratio * rng()
            delay = exp_delay + jitter
            if retry_after is not None:
                delay = max(delay, min(max_delay, retry_after))
            sleep_fn(delay)
            attempt += 1
