"""Stable finding fingerprints invariant to unrelated line shifts across PR re-pushes."""

from __future__ import annotations

import hashlib
import re

from proveit.review.models import ReviewCategory

_SPACE_RE = re.compile(r"\s+")


def normalize_snippet(snippet: str) -> str:
    """Normalize line endings and indentation for stable snippet hashing."""
    lines = [line.strip() for line in snippet.replace("\r\n", "\n").split("\n")]
    non_empty = [line for line in lines if line]
    return "\n".join(non_empty)


def compute_finding_fingerprint(
    *,
    file: str,
    category: ReviewCategory,
    symbol: str | None,
    quoted_snippet: str,
    title: str = "",
) -> str:
    """Compute a deterministic fingerprint so re-pushes don't re-post identical findings.

    Excludes absolute line numbers intentionally so insertions/deletions elsewhere in the file
    do not alter an already-reported finding's identity.
    """
    norm_file = file.replace("\\", "/").strip()
    norm_symbol = (symbol or "").strip()
    norm_code = normalize_snippet(quoted_snippet)
    anchor = norm_code if norm_code else _SPACE_RE.sub(" ", title.strip().lower())
    raw = f"{norm_file}::{category.value}::{norm_symbol}::{anchor}"
    digest = hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()
    return f"fp_{digest[:24]}"
