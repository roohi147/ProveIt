"""ProveBench metrics, contamination splits, bootstrap CIs, and Markdown reports."""

from __future__ import annotations

from collections.abc import Sequence

from proveit.bench.models import (
    BenchAblationStep,
    BenchCaseSource,
    BenchRunSummary,
    CaseOutcome,
    CutoffSplit,
    GroundTruthSpan,
    SplitMetrics,
)
from proveit.evals.metrics import bootstrap_ci

DEFAULT_HONEST_LIMITATIONS: tuple[str, ...] = (
    "SZZ blame attribution carries label noise: bug-fix commits can blame refactoring lines or "
    "miss pure-addition bug fixes without deleted anchors; shallow clones require unshallowing.",
    "AST mutations test localized injected faults and are easier than cross-file semantic bugs.",
    "Small/free-tier sample sizes yield wide bootstrap CIs; ignore small noisy deltas.",
    "ProveBench v1 targets Python only; JS/TS differential proof benchmarking is out of scope.",
    "Offline scripted mode (`FakeLLM`) validates the deterministic guard/proof/policy pipeline, "
    "not live LLM recall.",
)


def finding_overlaps_ground_truth(
    file_path: str,
    start_line: int,
    end_line: int,
    ground_truth: Sequence[GroundTruthSpan],
    *,
    tolerance_lines: int = 3,
) -> bool:
    """Return True if finding overlaps any ground-truth span within `±tolerance_lines`."""
    norm_file = file_path.replace("\\", "/")
    f_start = min(start_line, end_line)
    f_end = max(start_line, end_line)
    for gt in ground_truth:
        if gt.file.replace("\\", "/") != norm_file:
            continue
        if f_start <= gt.end_line + tolerance_lines and gt.start_line - tolerance_lines <= f_end:
            return True
    return False


def compute_split_metrics(outcomes: Sequence[CaseOutcome]) -> SplitMetrics:
    """Compute recall, FP/clean PR, % PROVEN, and bootstrap 95% CIs for a slice."""
    if not outcomes:
        return SplitMetrics()

    bug_outcomes = [o for o in outcomes if o.source != BenchCaseSource.CLEAN]
    clean_outcomes = [o for o in outcomes if o.source == BenchCaseSource.CLEAN]

    bug_hits = [1.0 if o.hit else 0.0 for o in bug_outcomes]
    recall_ci = bootstrap_ci(bug_hits)

    clean_fps = [float(o.false_positives) for o in clean_outcomes]
    fp_ci = bootstrap_ci(clean_fps)

    # % PROVEN measured across bug cases that produced at least one finding (or hit).
    proven_count = sum(1 for o in bug_outcomes if o.proven_hits > 0)
    proven_rate = (proven_count / len(bug_outcomes)) if bug_outcomes else 0.0

    raw_total = sum(o.raw_candidates_count for o in outcomes)
    discarded_total = sum(o.discarded_hallucinations for o in outcomes)
    disc_rate = (discarded_total / raw_total) if raw_total > 0 else 0.0

    labeled_proofs = [o.proof_valid for o in outcomes if o.proof_valid is not None]
    proof_validity_rate = (
        sum(1 for x in labeled_proofs if x) / len(labeled_proofs) if labeled_proofs else None
    )

    mean_cost = sum(o.cost_usd for o in outcomes) / len(outcomes)
    mean_lat = sum(o.latency_ms for o in outcomes) / len(outcomes)

    return SplitMetrics(
        cases=len(outcomes),
        bug_cases=len(bug_outcomes),
        clean_cases=len(clean_outcomes),
        recall=round(recall_ci.mean, 4),
        recall_ci=recall_ci,
        fp_per_clean_pr=round(fp_ci.mean, 4),
        fp_ci=fp_ci,
        proven_rate=round(proven_rate, 4),
        hallucination_discard_rate=round(disc_rate, 4),
        proof_validity_rate=round(proof_validity_rate, 4)
        if proof_validity_rate is not None
        else None,
        proof_labeled_count=len(labeled_proofs),
        mean_cost_usd=round(mean_cost, 6),
        mean_latency_ms=round(mean_lat, 2),
    )


def build_bench_summary(
    *,
    run_id: str,
    manifest_name: str,
    ablation_name: str,
    provider_label: str,
    outcomes: Sequence[CaseOutcome],
    tolerance_lines: int = 3,
    cutoff_date: str = "2025-03-01",
    total_requests: int = 0,
    ablations: Sequence[BenchAblationStep] = (),
    extra_limitations: Sequence[str] = (),
) -> BenchRunSummary:
    """Assemble `BenchRunSummary` with contamination & provenance splits."""
    after = [o for o in outcomes if o.cutoff_split == CutoffSplit.AFTER_CUTOFF]
    before = [o for o in outcomes if o.cutoff_split == CutoffSplit.BEFORE_CUTOFF]
    synth = [o for o in outcomes if o.cutoff_split == CutoffSplit.SYNTHETIC_MUTATION]
    szz_only = [o for o in outcomes if o.source == BenchCaseSource.SZZ]

    limitations = tuple([*DEFAULT_HONEST_LIMITATIONS, *extra_limitations])

    return BenchRunSummary(
        run_id=run_id,
        manifest_name=manifest_name,
        ablation_name=ablation_name,
        provider_label=provider_label,
        tolerance_lines=tolerance_lines,
        cutoff_date=cutoff_date,
        overall=compute_split_metrics(outcomes),
        after_cutoff=compute_split_metrics(after),
        before_cutoff=compute_split_metrics(before),
        synthetic_mutation=compute_split_metrics(synth),
        szz_split=compute_split_metrics(szz_only),
        total_requests=total_requests,
        total_tokens=sum(o.tokens for o in outcomes),
        total_cost_usd=round(sum(o.cost_usd for o in outcomes), 6),
        ablations=tuple(ablations),
        limitations=limitations,
        outcomes=tuple(outcomes),
    )


def render_bench_markdown(summary: BenchRunSummary) -> str:
    """Render a complete ProveBench Markdown report with CIs, splits, ablations & limitations."""
    ov = summary.overall
    usage_line = (
        f"- **Cutoff Date:** `{summary.cutoff_date}` | "
        f"**Requests / Tokens / Cost:** "
        f"`{summary.total_requests}` / `{summary.total_tokens}` / `${summary.total_cost_usd:.4f}`"
    )
    pv_text = f"{ov.proof_validity_rate:.4f}" if ov.proof_validity_rate is not None else "unlabeled"
    lines = [
        f"# ProveBench Report: `{summary.run_id}`",
        "",
        f"- **Manifest:** `{summary.manifest_name}` | **Ablation:** `{summary.ablation_name}`",
        (
            f"- **Provider Mode:** `{summary.provider_label}` | "
            f"**Overlap Tolerance:** `±{summary.tolerance_lines}` lines"
        ),
        usage_line,
        "",
        "## Headline Metrics",
        "",
        "| Metric | Value | 95% Bootstrap CI | Sample |",
        "|---|---:|---:|---:|",
        (
            f"| Bug Recall (`±{summary.tolerance_lines}L`) | `{ov.recall:.4f}` | "
            f"`[{ov.recall_ci.low_95:.4f}, {ov.recall_ci.high_95:.4f}]` | `n={ov.bug_cases}` |"
        ),
        (
            f"| False Positives / Clean PR | `{ov.fp_per_clean_pr:.4f}` | "
            f"`[{ov.fp_ci.low_95:.4f}, {ov.fp_ci.high_95:.4f}]` | `n={ov.clean_cases}` |"
        ),
        f"| % PROVEN (bug cases) | `{ov.proven_rate:.4f}` | — | `n={ov.bug_cases}` |",
        (
            f"| Hallucination Discard Rate | `{ov.hallucination_discard_rate:.4f}` | "
            f"— | `n={ov.cases}` |"
        ),
        (f"| Proof Validity (human-labeled) | `{pv_text}` | — | `n={ov.proof_labeled_count}` |"),
        f"| Mean Cost / PR | `${ov.mean_cost_usd:.4f}` | — | `n={ov.cases}` |",
        f"| Mean Latency / PR | `{ov.mean_latency_ms:.1f} ms` | — | `n={ov.cases}` |",
        "",
        "## Contamination & Source Splits",
        "",
        "| Split | Cases (Bugs / Clean) | Recall | FP / Clean PR | % PROVEN |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, sm in (
        ("after_cutoff", summary.after_cutoff),
        ("before_cutoff", summary.before_cutoff),
        ("synthetic_mutation", summary.synthetic_mutation),
        ("szz_all", summary.szz_split),
    ):
        lines.append(
            f"| `{label}` | `{sm.cases}` (`{sm.bug_cases}/{sm.clean_cases}`) | "
            f"`{sm.recall:.4f}` | `{sm.fp_per_clean_pr:.4f}` | `{sm.proven_rate:.4f}` |"
        )

    if summary.ablations:
        lines.extend(
            [
                "",
                "## Review Ablation Ladder",
                "",
                "| Step | Description | Recall | FP / Clean PR | % PROVEN | Discard | Latency |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for ab in summary.ablations:
            lines.append(
                f"| `{ab.name}` | {ab.description} | `{ab.recall:.4f}` | "
                f"`{ab.fp_per_clean_pr:.4f}` | `{ab.proven_rate:.4f}` | "
                f"`{ab.hallucination_discard_rate:.4f}` | `{ab.mean_latency_ms:.1f} ms` |"
            )

    lines.extend(["", "## Honest Limitations", ""])
    for lim in summary.limitations:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def compare_bench_runs(run_a: BenchRunSummary, run_b: BenchRunSummary) -> str:
    """Render a side-by-side comparison table between two ProveBench runs."""
    a = run_a.overall
    b = run_b.overall
    rows = [
        f"# ProveBench Compare: `{run_a.run_id}` -> `{run_b.run_id}`",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "|---|---:|---:|---:|",
        (
            f"| Recall (`±{run_b.tolerance_lines}L`) | `{a.recall:.4f}` | "
            f"`{b.recall:.4f}` | `{b.recall - a.recall:+.4f}` |"
        ),
        (
            f"| FP / Clean PR | `{a.fp_per_clean_pr:.4f}` | "
            f"`{b.fp_per_clean_pr:.4f}` | `{b.fp_per_clean_pr - a.fp_per_clean_pr:+.4f}` |"
        ),
        (
            f"| % PROVEN | `{a.proven_rate:.4f}` | "
            f"`{b.proven_rate:.4f}` | `{b.proven_rate - a.proven_rate:+.4f}` |"
        ),
        (
            f"| Discard Rate | `{a.hallucination_discard_rate:.4f}` | "
            f"`{b.hallucination_discard_rate:.4f}` | "
            f"`{b.hallucination_discard_rate - a.hallucination_discard_rate:+.4f}` |"
        ),
        (
            f"| Mean Cost / PR | `${a.mean_cost_usd:.4f}` | "
            f"`${b.mean_cost_usd:.4f}` | `${b.mean_cost_usd - a.mean_cost_usd:+.4f}` |"
        ),
        (
            f"| Mean Latency (ms) | `{a.mean_latency_ms:.1f}` | "
            f"`{b.mean_latency_ms:.1f}` | `{b.mean_latency_ms - a.mean_latency_ms:+.1f}` |"
        ),
    ]
    return "\n".join(rows) + "\n"
