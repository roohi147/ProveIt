"""Ask engine: verified citations, execution checks, entailment, and calibrated abstention."""

from __future__ import annotations

from proveit.ask.cache import (
    DEFAULT_SEMANTIC_CACHE_THRESHOLD,
    SemanticAskCache,
    SemanticCacheMatch,
    normalize_question,
)
from proveit.ask.models import (
    AnswerClaim,
    AskResult,
    Citation,
    DraftAskResponse,
    DraftCitation,
    DraftClaim,
    ExecutedCheck,
    StageLatencies,
)
from proveit.ask.pipeline import AskEngine, format_citation_link, render_ask_markdown
from proveit.ask.verifier import (
    check_claims_entailment,
    verify_ask_claims,
    verify_citation_deterministic,
)

__all__ = [
    "DEFAULT_SEMANTIC_CACHE_THRESHOLD",
    "AnswerClaim",
    "AskEngine",
    "AskResult",
    "Citation",
    "DraftAskResponse",
    "DraftCitation",
    "DraftClaim",
    "ExecutedCheck",
    "SemanticAskCache",
    "SemanticCacheMatch",
    "StageLatencies",
    "check_claims_entailment",
    "format_citation_link",
    "normalize_question",
    "render_ask_markdown",
    "verify_ask_claims",
    "verify_citation_deterministic",
]
