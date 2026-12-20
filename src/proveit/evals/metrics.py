"""Retrieval, answer, abstention, citation, latency, and bootstrap 95% CI metrics."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from proveit.evals.models import (
    ConfidenceInterval,
    EvalCategory,
    EvalItem,
    EvalMetrics,
    EvidenceSpan,
    ItemEvalOutcome,
)


def spans_overlap(a: EvidenceSpan, b: EvidenceSpan) -> bool:
    """Return True if two spans are in the same file and share at least one line."""
    if a.file.replace("\\", "/") != b.file.replace("\\", "/"):
        return False
    return a.start_line <= b.end_line and b.start_line <= a.end_line


def compute_item_retrieval_metrics(
    required: Sequence[EvidenceSpan],
    retrieved: Sequence[EvidenceSpan],
) -> tuple[float, float]:
    """Compute `(recall_at_k, reciprocal_rank)` for one item against `required` spans."""
    if not required:
        return 1.0, 1.0

    matched_required = 0
    for req in required:
        if any(spans_overlap(req, ret) for ret in retrieved):
            matched_required += 1
    recall = matched_required / len(required)

    rr = 0.0
    for rank, ret in enumerate(retrieved, start=1):
        if any(spans_overlap(req, ret) for req in required):
            rr = 1.0 / rank
            break
    return recall, rr


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile in `[0, 100]`."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> ConfidenceInterval:
    """Compute deterministic 95% bootstrap confidence interval for the sample mean."""
    n = len(values)
    if n == 0:
        return ConfidenceInterval(mean=0.0, low_95=0.0, high_95=0.0, n=0)
    mean = sum(values) / n
    if n == 1:
        return ConfidenceInterval(
            mean=round(mean, 4),
            low_95=round(mean, 4),
            high_95=round(mean, 4),
            n=1,
        )

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        sample_sum = sum(values[rng.randrange(n)] for _ in range(n))
        means.append(sample_sum / n)
    means.sort()
    low_idx = int(0.025 * (n_boot - 1))
    high_idx = int(0.975 * (n_boot - 1))
    return ConfidenceInterval(
        mean=round(mean, 4),
        low_95=round(means[low_idx], 4),
        high_95=round(means[high_idx], 4),
        n=n,
    )


def compute_abstention_metrics(
    items: Sequence[EvalItem],
    outcomes: Sequence[ItemEvalOutcome],
) -> tuple[float | None, float | None]:
    """Compute `(abstention_precision, abstention_recall)` across items with abstention flags."""
    item_map = {item.id: item for item in items}
    tp = fp = fn = 0
    saw_abstained_flag = False
    for out in outcomes:
        if out.abstained is None:
            continue
        saw_abstained_flag = True
        is_unanswerable = item_map[out.item_id].category == EvalCategory.UNANSWERABLE
        if out.abstained and is_unanswerable:
            tp += 1
        elif out.abstained and not is_unanswerable:
            fp += 1
        elif not out.abstained and is_unanswerable:
            fn += 1

    if not saw_abstained_flag:
        return None, None
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    return round(precision, 4), round(recall, 4)


def aggregate_metrics(
    items: Sequence[EvalItem],
    outcomes: Sequence[ItemEvalOutcome],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> EvalMetrics:
    """Aggregate per-item eval outcomes into headline metrics with 95% bootstrap CIs."""
    item_map = {item.id: item for item in items}
    answerable_outcomes = [
        out for out in outcomes if item_map[out.item_id].category != EvalCategory.UNANSWERABLE
    ]
    unanswerable_count = len(outcomes) - len(answerable_outcomes)

    recalls = [out.recall_at_k for out in answerable_outcomes]
    mrrs = [out.reciprocal_rank for out in answerable_outcomes]

    corr_vals = [out.correctness for out in outcomes if out.correctness is not None]
    cit_vals = [out.citation_precision for out in outcomes if out.citation_precision is not None]
    exec_vals = [
        1.0 if out.exec_check_ok else 0.0 for out in outcomes if out.exec_check_ok is not None
    ]

    abs_prec, abs_rec = compute_abstention_metrics(items, outcomes)

    cache_hits = sum(1 for out in outcomes if out.cache_hit)
    cache_false = sum(1 for out in outcomes if out.cache_false_hit)
    latencies = [out.latency_ms for out in outcomes]
    costs = [out.cost_usd for out in outcomes]

    return EvalMetrics(
        n_items=len(outcomes),
        n_answerable=len(answerable_outcomes),
        n_unanswerable=unanswerable_count,
        recall_at_k=bootstrap_ci(recalls, n_boot=n_boot, seed=seed),
        mrr=bootstrap_ci(mrrs, n_boot=n_boot, seed=seed),
        answer_correctness=(
            bootstrap_ci(corr_vals, n_boot=n_boot, seed=seed) if corr_vals else None
        ),
        citation_precision=(bootstrap_ci(cit_vals, n_boot=n_boot, seed=seed) if cit_vals else None),
        abstention_precision=abs_prec,
        abstention_recall=abs_rec,
        exec_check_success_rate=(round(sum(exec_vals) / len(exec_vals), 4) if exec_vals else None),
        cache_hit_rate=round(cache_hits / len(outcomes), 4) if outcomes else 0.0,
        cache_false_hit_rate=round(cache_false / cache_hits, 4) if cache_hits > 0 else 0.0,
        cost_per_query_usd=round(sum(costs) / len(costs), 6) if costs else 0.0,
        latency_p50_ms=round(percentile(latencies, 50.0), 2),
        latency_p95_ms=round(percentile(latencies, 95.0), 2),
    )
