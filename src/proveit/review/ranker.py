"""Finding scoring, deduplication, and deterministic ranking (spec 5.7)."""

from __future__ import annotations

from collections.abc import Sequence

from proveit.review.models import ReviewFinding, Severity

_SEVERITY_WEIGHT: dict[Severity, float] = {
    Severity.CRITICAL: 40.0,
    Severity.HIGH: 30.0,
    Severity.MEDIUM: 20.0,
    Severity.LOW: 10.0,
}


def score_finding(finding: ReviewFinding) -> float:
    """Compute deterministic priority score combining severity, diff locality, and blast radius."""
    base = _SEVERITY_WEIGHT[finding.severity]
    hunk_bonus = 10.0 if finding.in_diff_hunk else 0.0
    blast_bonus = min(finding.blast_radius_callers * 2.0, 10.0) + min(
        finding.blast_radius_tests * 1.0, 4.0
    )
    proof_bonus = 2.0 if finding.needs_proof else 0.0
    conf_bonus = round(finding.confidence * 5.0, 3)
    return round(base + hunk_bonus + blast_bonus + proof_bonus + conf_bonus, 4)


def _spans_overlap(a: ReviewFinding, b: ReviewFinding) -> bool:
    if a.file != b.file or a.side != b.side or a.category != b.category:
        return False
    return a.start_line <= b.end_line and b.start_line <= a.end_line


def dedupe_and_rank_findings(
    findings: Sequence[ReviewFinding],
) -> list[ReviewFinding]:
    """Deduplicate identical fingerprints / overlapping spans and sort by priority score."""
    scored = [f.model_copy(update={"rank_score": score_finding(f)}) for f in findings]
    # Process higher-scoring findings first so the strongest duplicate wins deterministically.
    scored.sort(
        key=lambda f: (
            -f.rank_score,
            f.file,
            f.start_line,
            f.end_line,
            f.fingerprint,
        )
    )

    kept: list[ReviewFinding] = []
    seen_fingerprints: set[str] = set()
    for candidate in scored:
        if candidate.fingerprint in seen_fingerprints:
            continue
        if any(_spans_overlap(candidate, existing) for existing in kept):
            continue
        seen_fingerprints.add(candidate.fingerprint)
        kept.append(candidate)

    return kept
