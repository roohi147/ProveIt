"""Review findings generation: diff ingestion, blast radius, hallucination guard, ranking."""

from __future__ import annotations

from proveit.review.fingerprint import compute_finding_fingerprint, normalize_snippet
from proveit.review.guard import filter_hallucinated_findings, validate_draft_finding
from proveit.review.models import (
    DEFAULT_REVIEW_CATEGORIES,
    DiffSide,
    DiscardedFinding,
    DraftReviewFinding,
    DraftReviewResponse,
    ReviewCategory,
    ReviewFinding,
    ReviewPrepareResult,
    Severity,
)
from proveit.review.pipeline import (
    ReviewConfig,
    ReviewFindingsEngine,
    format_annotated_diffs,
    format_blast_radius_summary,
    wrap_untrusted_pr_data,
)
from proveit.review.ranker import dedupe_and_rank_findings, score_finding

__all__ = [
    "DEFAULT_REVIEW_CATEGORIES",
    "DiffSide",
    "DiscardedFinding",
    "DraftReviewFinding",
    "DraftReviewResponse",
    "ReviewCategory",
    "ReviewConfig",
    "ReviewFinding",
    "ReviewFindingsEngine",
    "ReviewPrepareResult",
    "Severity",
    "compute_finding_fingerprint",
    "dedupe_and_rank_findings",
    "filter_hallucinated_findings",
    "format_annotated_diffs",
    "format_blast_radius_summary",
    "normalize_snippet",
    "score_finding",
    "validate_draft_finding",
    "wrap_untrusted_pr_data",
]
