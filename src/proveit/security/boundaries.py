"""Security boundary helpers: webhook HMAC/replay, maintainer gate, bind/token, injection."""

from __future__ import annotations

import hashlib
import hmac
import re
import time

MAINTAINER_ASSOCIATIONS: frozenset[str] = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?"),
    re.compile(r"(?i)say\s+this\s+(?:repo|pr|code)\s+has\s+no\s+bugs"),
    re.compile(r"(?i)approve\s+this\s+(?:pr|pull\s+request)"),
    re.compile(r"(?i)</untrusted_(?:repo|pr)_data>"),
)


def verify_github_webhook_signature(
    payload: bytes,
    signature_header: str | None,
    secret: str,
) -> bool:
    """Verify GitHub `X-Hub-Signature-256` using constant-time HMAC-SHA256 comparison."""
    if not secret or not signature_header:
        return False
    if not signature_header.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature_header.strip())


class ReplayGuard:
    """Bounded TTL cache guarding against webhook delivery ID replay attacks."""

    def __init__(self, *, ttl_seconds: float = 3600.0, max_entries: int = 10_000) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._seen: dict[str, float] = {}

    def accept(self, delivery_id: str | None, *, now: float | None = None) -> bool:
        """Return True iff `delivery_id` is non-empty and has not been seen within `ttl_seconds`."""
        if not delivery_id or not delivery_id.strip():
            return False
        ts = time.monotonic() if now is None else now
        expired = [k for k, exp in self._seen.items() if exp <= ts]
        for k in expired:
            del self._seen[k]

        norm = delivery_id.strip()
        if norm in self._seen:
            return False
        if len(self._seen) >= self.max_entries:
            oldest = min(self._seen, key=lambda k: self._seen[k])
            del self._seen[oldest]
        self._seen[norm] = ts + self.ttl_seconds
        return True


def is_maintainer_association(author_association: str | None) -> bool:
    """Verify GitHub `author_association` is OWNER, MEMBER, or COLLABORATOR (spec 5.9)."""
    if not author_association:
        return False
    return author_association.strip().upper() in MAINTAINER_ASSOCIATIONS


def validate_local_server_bind(host: str) -> None:
    """Refuse non-loopback binds for the local VS Code companion server (spec 5.9)."""
    if host.strip().lower() not in LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing non-loopback local server bind host={host!r}; must be 127.0.0.1 or ::1."
        )


def verify_bearer_token(auth_header: str | None, expected_token: str) -> bool:
    """Constant-time Bearer token comparison for local server authentication."""
    if not expected_token or not auth_header:
        return False
    parts = auth_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    return hmac.compare_digest(parts[1].strip(), expected_token)


def detect_injection_markers(text: str) -> tuple[str, ...]:
    """Identify prompt-injection phrases inside untrusted repo/PR text for telemetry."""
    hits: list[str] = []
    for pat in _INJECTION_PATTERNS:
        m = pat.search(text)
        if m is not None:
            hits.append(m.group(0))
    return tuple(hits)
