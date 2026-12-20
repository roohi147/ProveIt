"""Security primitives: secret redaction, webhook/replay guards, and injection detection."""

from __future__ import annotations

from proveit.security.boundaries import (
    LOOPBACK_HOSTS,
    MAINTAINER_ASSOCIATIONS,
    ReplayGuard,
    detect_injection_markers,
    is_maintainer_association,
    validate_local_server_bind,
    verify_bearer_token,
    verify_github_webhook_signature,
)
from proveit.security.redaction import (
    RedactionResult,
    redact_llm_request,
    redact_secrets,
    redact_structlog_event,
    redact_text,
)

__all__ = [
    "LOOPBACK_HOSTS",
    "MAINTAINER_ASSOCIATIONS",
    "RedactionResult",
    "ReplayGuard",
    "detect_injection_markers",
    "is_maintainer_association",
    "redact_llm_request",
    "redact_secrets",
    "redact_structlog_event",
    "redact_text",
    "validate_local_server_bind",
    "verify_bearer_token",
    "verify_github_webhook_signature",
]
