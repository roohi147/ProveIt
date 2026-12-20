"""Versioned JSON renderer (`schema_version = 1.0`) for `ReviewArtifact`."""

from __future__ import annotations

import json

from proveit.render.models import ReviewArtifact
from proveit.security.redaction import redact_text


def render_review_json(artifact: ReviewArtifact, *, indent: int = 2) -> str:
    """Serialize `ReviewArtifact` deterministically to secret-redacted versioned JSON."""
    payload = artifact.model_dump(mode="json")
    return redact_text(json.dumps(payload, indent=indent, sort_keys=True))
