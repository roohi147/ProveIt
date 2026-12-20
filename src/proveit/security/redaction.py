"""Deterministic secret redaction before text reaches LLMs, logs, or rendered outputs."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import MutableMapping
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from proveit.llm.models import ChatMessage, LLMRequest

# Known credential formats (matched deterministically before entropy fallback).
_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_PATTERN_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key", _PRIVATE_KEY_RE),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35,}\b")),
    ("anthropic_api_key", re.compile(r"\bsk-ant-[A-Za-z0-9\-_]{20,}\b")),
    ("openai_api_key", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9]{20,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b")),
    (
        "jwt_token",
        re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b"),
    ),
)

_AUTH_HEADER_RE = re.compile(
    r"(?i)(Authorization\s*[:=]\s*(?:Bearer|Basic|Token)\s+)([A-Za-z0-9._\-+/=]{8,})"
)
_URL_CRED_RE = re.compile(r"(://[^:\s/]+:)([^@\s/]{4,})(@)")
_ENV_ASSIGN_RE = re.compile(
    r"(?im)^([ \t]*(?:export[ \t]+)?[A-Z0-9_]*"
    r"(?:SECRET|TOKEN|PASSWORD|PASSWD|API_KEY|PRIVATE_KEY|ACCESS_KEY|AUTH_KEY|CLIENT_SECRET)"
    r"[A-Z0-9_]*[ \t]*[=:][ \t]*)([\"']?)([^\s\"'#\r\n]{6,})\2"
)

# Standalone high-entropy token candidate (length >= 24, optional base64 '=' padding only).
_ENTROPY_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9_./\-:])[A-Za-z0-9+/_\-]{24,}={0,2}(?![A-Za-z0-9_./\-:])"
)
_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")


class RedactionResult(BaseModel):
    """Redacted text along with matched rule counts (never storing raw secret values)."""

    model_config = ConfigDict(frozen=True)

    text: str
    redacted_count: int
    matched_rules: tuple[str, ...] = ()


def _shannon_entropy(token: str) -> float:
    if not token:
        return 0.0
    counts = Counter(token)
    length = float(len(token))
    return -sum((cnt / length) * math.log2(cnt / length) for cnt in counts.values())


def _is_high_entropy_secret(token: str) -> bool:
    if len(token) < 24:
        return False
    # Exempt standard lowercase/uppercase hex commit SHAs (git SHA-1/SHA-256) and placeholders.
    if _HEX_RE.match(token) and len(token) in (32, 40, 64):
        return False
    if token.startswith("REDACTED"):
        return False
    has_lower = any("a" <= c <= "z" for c in token)
    has_upper = any("A" <= c <= "Z" for c in token)
    has_digit = any("0" <= c <= "9" for c in token)
    classes = int(has_lower) + int(has_upper) + int(has_digit)
    if classes < 2:
        return False
    # Reject snake_case / CamelCase descriptive code identifiers without digits or high entropy.
    if "_" in token and not has_digit:
        return False
    return _shannon_entropy(token) >= 3.85


def redact_secrets(text: str) -> RedactionResult:
    """Redact private keys, tokens, `.env` secrets, auth headers, and high-entropy strings."""
    if not text:
        return RedactionResult(text=text, redacted_count=0)

    out = text
    total_redactions = 0
    rules: list[str] = []

    for rule_name, pattern in _PATTERN_RULES:
        out, n = pattern.subn(f"[REDACTED:{rule_name}]", out)
        if n > 0:
            total_redactions += n
            rules.append(rule_name)

    out, n_auth = _AUTH_HEADER_RE.subn(r"\1[REDACTED:auth_header]", out)
    if n_auth > 0:
        total_redactions += n_auth
        rules.append("auth_header")

    out, n_url = _URL_CRED_RE.subn(r"\1[REDACTED:url_password]\3", out)
    if n_url > 0:
        total_redactions += n_url
        rules.append("url_password")

    def _replace_env(match: re.Match[str]) -> str:
        prefix, quote, val = match.group(1), match.group(2), match.group(3)
        if val.startswith("[REDACTED:"):
            return match.group(0)
        return f"{prefix}{quote}[REDACTED:env_secret]{quote}"

    prev_out = out
    out = _ENV_ASSIGN_RE.sub(_replace_env, out)
    if out != prev_out:
        n_env = len(_ENV_ASSIGN_RE.findall(prev_out))
        total_redactions += max(1, n_env)
        rules.append("env_secret")

    entropy_hits = 0

    def _replace_entropy(match: re.Match[str]) -> str:
        nonlocal entropy_hits
        tok = match.group(0)
        if _is_high_entropy_secret(tok):
            entropy_hits += 1
            return "[REDACTED:high_entropy]"
        return tok

    out = _ENTROPY_CANDIDATE_RE.sub(_replace_entropy, out)
    if entropy_hits > 0:
        total_redactions += entropy_hits
        rules.append("high_entropy")

    return RedactionResult(
        text=out,
        redacted_count=total_redactions,
        matched_rules=tuple(dict.fromkeys(rules)),
    )


def redact_text(text: str) -> str:
    """Return `text` with all detected secrets replaced by deterministic placeholders."""
    return redact_secrets(text).text


def redact_llm_request(request: LLMRequest) -> LLMRequest:
    """Return a copy of `LLMRequest` with all message contents stripped of secrets."""
    changed = False
    new_msgs: list[ChatMessage] = []
    for msg in request.messages:
        clean = redact_text(msg.content)
        if clean != msg.content:
            changed = True
            new_msgs.append(msg.model_copy(update={"content": clean}))
        else:
            new_msgs.append(msg)
    if not changed:
        return request
    return request.model_copy(update={"messages": tuple(new_msgs)})


def redact_structlog_event(
    _logger: Any,
    _method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """Structlog processor redacting secrets from logged event fields."""
    cleaned: dict[str, Any] = {}
    for key, val in event_dict.items():
        if isinstance(val, str):
            cleaned[key] = redact_text(val)
        else:
            cleaned[key] = val
    return cleaned
