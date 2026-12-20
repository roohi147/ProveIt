"""Pydantic models for PR review findings, hallucination guard results, and preparation output."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from proveit.codegraph.models import BlastRadiusReport
from proveit.core.models import EvidenceLevel
from proveit.git.models import FileDiff, FilteredFile
from proveit.retrieval.models import RetrievalResult


class ReviewCategory(StrEnum):
    """Allowed review defect categories (spec 5.7; no style nits by default)."""

    BUG = "bug"
    SECURITY = "security"
    CONCURRENCY = "concurrency"
    RESOURCE_LEAK = "resource_leak"
    ERROR_HANDLING = "error_handling"
    API_MISUSE = "api_misuse"
    PERFORMANCE = "performance"
    TEST_GAP = "test_gap"


DEFAULT_REVIEW_CATEGORIES: tuple[ReviewCategory, ...] = tuple(ReviewCategory)


class Severity(StrEnum):
    """Review finding severity levels."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class DiffSide(StrEnum):
    """Which tree snapshot (`head` or `base`) a finding's file/lines reference."""

    HEAD = "head"
    BASE = "base"


class DraftReviewFinding(BaseModel):
    """Raw structured finding returned by the LLM before hallucination-guard checks."""

    model_config = ConfigDict(frozen=True)

    title: str
    category: str
    severity: Severity = Severity.MEDIUM
    file: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    side: DiffSide = DiffSide.HEAD
    symbol: str | None = None
    quoted_snippet: str
    summary: str
    suggested_fix: str = ""
    expected_failure_mode: str = ""
    needs_proof: bool = True
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)


class DraftReviewResponse(BaseModel):
    """Structured LLM output containing candidate findings and a short PR summary."""

    model_config = ConfigDict(frozen=True)

    pr_summary: str = ""
    findings: tuple[DraftReviewFinding, ...] = ()


class ReviewFinding(BaseModel):
    """Guard-validated, fingerprinted, and ranked review finding."""

    model_config = ConfigDict(frozen=True)

    fingerprint: str
    title: str
    category: ReviewCategory
    severity: Severity
    file: str
    start_line: int
    end_line: int
    side: DiffSide = DiffSide.HEAD
    symbol: str | None = None
    quoted_snippet: str
    summary: str
    suggested_fix: str = ""
    expected_failure_mode: str = ""
    needs_proof: bool = True
    confidence: float = 0.7
    evidence_level: EvidenceLevel = EvidenceLevel.UNVERIFIED
    in_diff_hunk: bool = False
    blast_radius_callers: int = 0
    blast_radius_tests: int = 0
    rank_score: float = 0.0
    prompt_version: str = ""
    confirmation_reasons: tuple[str, ...] = ()
    static_rule_id: str | None = None


class DiscardedFinding(BaseModel):
    """Candidate finding rejected by the deterministic hallucination guard."""

    model_config = ConfigDict(frozen=True)

    draft: DraftReviewFinding
    reason: str


class ReviewPrepareResult(BaseModel):
    """Output of Phase 9 review pipeline ready for proof verification & rendering."""

    model_config = ConfigDict(frozen=True)

    base_sha: str
    head_sha: str
    merge_base_sha: str
    pr_summary: str = ""
    diffs: tuple[FileDiff, ...] = ()
    skipped_files: tuple[FilteredFile, ...] = ()
    size_capped: bool = False
    size_cap_message: str = ""
    blast_radius: BlastRadiusReport = Field(
        default_factory=lambda: BlastRadiusReport(
            impacted_symbols=(), caller_edges=(), related_tests=()
        )
    )
    retrieved_context: RetrievalResult | None = None
    findings: tuple[ReviewFinding, ...] = ()
    discarded: tuple[DiscardedFinding, ...] = ()
    raw_candidates_count: int = 0
    deduped_count: int = 0
    prompt_version: str = ""
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
