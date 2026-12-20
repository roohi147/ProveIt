"""Evidence policy engine filtering inline vs summary/collapsed/dropped findings (N5)."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from proveit.core.config import UnverifiedPolicy
from proveit.core.models import EvidenceLevel
from proveit.review.models import ReviewFinding, Severity

_EVIDENCE_ORDER: dict[EvidenceLevel, int] = {
    EvidenceLevel.PROVEN: 3,
    EvidenceLevel.CONFIRMED: 2,
    EvidenceLevel.UNVERIFIED: 1,
}


class ReviewVerdict(StrEnum):
    """Non-approving review outcome verdicts (spec 4.3 forbids approving PRs)."""

    ACTION_REQUIRED = "ACTION_REQUIRED"
    COMMENTS = "COMMENTS"
    CLEAN = "CLEAN"


class PolicyDecision(BaseModel):
    """Result of applying evidence threshold, inline comment cap, and unverified handling."""

    model_config = ConfigDict(frozen=True)

    verdict: ReviewVerdict
    inline_findings: tuple[ReviewFinding, ...] = ()
    summary_only_findings: tuple[ReviewFinding, ...] = ()
    collapsed_unverified: tuple[ReviewFinding, ...] = ()
    dropped_unverified_count: int = 0
    counts_by_level: dict[str, int]


def _sort_key(finding: ReviewFinding) -> tuple[int, float, str, int]:
    return (
        -_EVIDENCE_ORDER[finding.evidence_level],
        -finding.rank_score,
        finding.file,
        finding.start_line,
    )


def apply_review_policy(
    findings: Sequence[ReviewFinding],
    *,
    min_evidence_level: EvidenceLevel = EvidenceLevel.CONFIRMED,
    max_inline_comments: int = 7,
    unverified_policy: UnverifiedPolicy = UnverifiedPolicy.COLLAPSE,
    suppressed_categories: Sequence[str] = (),
    collapsed_categories: Sequence[str] = (),
    suppressed_rules: Sequence[str] = (),
) -> PolicyDecision:
    """Partition findings by evidence level (`PROVEN` > `CONFIRMED` > `UNVERIFIED`)."""
    suppressed_cat_set = {c.strip().lower() for c in suppressed_categories if c.strip()}
    collapsed_cat_set = {c.strip().lower() for c in collapsed_categories if c.strip()}
    suppressed_rule_set = {r.strip() for r in suppressed_rules if r.strip()}

    active_findings: list[ReviewFinding] = []
    for f in findings:
        is_proven = f.evidence_level == EvidenceLevel.PROVEN
        cat_suppressed = f.category.value.lower() in suppressed_cat_set
        rule_suppressed = bool(f.static_rule_id and f.static_rule_id in suppressed_rule_set)
        # Never silence PROVEN defects via learned suppression rules.
        if not is_proven and (cat_suppressed or rule_suppressed):
            continue
        active_findings.append(f)

    ordered = sorted(active_findings, key=_sort_key)
    counts = {
        EvidenceLevel.PROVEN.value: sum(
            1 for f in ordered if f.evidence_level == EvidenceLevel.PROVEN
        ),
        EvidenceLevel.CONFIRMED.value: sum(
            1 for f in ordered if f.evidence_level == EvidenceLevel.CONFIRMED
        ),
        EvidenceLevel.UNVERIFIED.value: sum(
            1 for f in ordered if f.evidence_level == EvidenceLevel.UNVERIFIED
        ),
    }

    min_rank = _EVIDENCE_ORDER[min_evidence_level]
    eligible: list[ReviewFinding] = []
    below_threshold: list[ReviewFinding] = []
    for f in ordered:
        cat_collapsed = (
            f.evidence_level != EvidenceLevel.PROVEN
            and f.category.value.lower() in collapsed_cat_set
        )
        if _EVIDENCE_ORDER[f.evidence_level] >= min_rank and not cat_collapsed:
            eligible.append(f)
        else:
            below_threshold.append(f)

    inline = tuple(eligible[:max_inline_comments])
    summary_only = tuple(eligible[max_inline_comments:])

    if unverified_policy == UnverifiedPolicy.DROP:
        collapsed: tuple[ReviewFinding, ...] = ()
        dropped_count = len(below_threshold)
    else:
        collapsed = tuple(below_threshold)
        dropped_count = 0

    has_proven = counts[EvidenceLevel.PROVEN.value] > 0
    has_high_confirmed = any(
        f.evidence_level == EvidenceLevel.CONFIRMED
        and f.severity in (Severity.CRITICAL, Severity.HIGH)
        for f in eligible
    )
    if has_proven or has_high_confirmed:
        verdict = ReviewVerdict.ACTION_REQUIRED
    elif eligible:
        verdict = ReviewVerdict.COMMENTS
    else:
        verdict = ReviewVerdict.CLEAN

    return PolicyDecision(
        verdict=verdict,
        inline_findings=inline,
        summary_only_findings=summary_only,
        collapsed_unverified=collapsed,
        dropped_unverified_count=dropped_count,
        counts_by_level=counts,
    )
