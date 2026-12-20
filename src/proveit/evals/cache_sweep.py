"""Data-driven threshold selection for `SemanticAskCache` on paraphrase & negative pairs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict

from proveit.ask.cache import normalize_question
from proveit.evals.metrics import spans_overlap
from proveit.evals.models import EvalCategory, EvalItem, EvidenceSpan
from proveit.index.embeddings import Embedder
from proveit.retrieval.pipeline import HybridRetriever


class ThresholdSweepPoint(BaseModel):
    """Cache hit & false-hit rates measured at one cosine similarity threshold."""

    model_config = ConfigDict(frozen=True)

    threshold: float
    positive_pairs: int
    negative_pairs: int
    raw_hit_rate: float
    guarded_hit_rate: float
    raw_false_hit_rate: float
    guarded_false_hit_rate: float


class SemanticSweepReport(BaseModel):
    """Full threshold sweep output and recommended threshold chosen from eval data."""

    model_config = ConfigDict(frozen=True)

    points: tuple[ThresholdSweepPoint, ...]
    recommended_threshold: float
    paraphrase_mean_similarity: float
    negative_mean_similarity: float


def _evidence_disjoint(a: Sequence[EvidenceSpan], b: Sequence[EvidenceSpan]) -> bool:
    if not a or not b:
        return False
    return not any(spans_overlap(sa, sb) for sa in a for sb in b)


def _select_pairs(
    items: Sequence[EvalItem],
) -> tuple[list[tuple[EvalItem, EvalItem]], list[tuple[EvalItem, EvalItem]]]:
    by_id = {item.id: item for item in items}
    positives: list[tuple[EvalItem, EvalItem]] = []
    for item in items:
        if item.category == EvalCategory.PARAPHRASE and item.paraphrase_of:
            anchor = by_id.get(item.paraphrase_of)
            if anchor is not None:
                positives.append((anchor, item))

    by_repo: dict[str, list[EvalItem]] = {}
    for item in items:
        if item.category != EvalCategory.PARAPHRASE:
            by_repo.setdefault(item.repo, []).append(item)

    negatives: list[tuple[EvalItem, EvalItem]] = []
    for anchor, _ in positives:
        candidates = by_repo.get(anchor.repo, [])
        for cand in candidates:
            if cand.id != anchor.id and _evidence_disjoint(
                anchor.required_evidence, cand.required_evidence
            ):
                negatives.append((anchor, cand))
                break

    return positives, negatives


def evaluate_semantic_cache_thresholds(
    items: Sequence[EvalItem],
    embedder: Embedder,
    *,
    retrievers_by_repo: Mapping[str, HybridRetriever] | None = None,
    thresholds: Sequence[float] = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95),
) -> SemanticSweepReport:
    """Measure semantic cache hit rate vs false-hit rate across candidate cosine thresholds."""
    positives, negatives = _select_pairs(items)
    if not positives:
        return SemanticSweepReport(
            points=(),
            recommended_threshold=0.85,
            paraphrase_mean_similarity=0.0,
            negative_mean_similarity=0.0,
        )

    vec_cache: dict[str, np.ndarray] = {}
    ctx_cache: dict[str, str] = {}

    def _qvec(question: str) -> np.ndarray:
        norm = normalize_question(question)
        if norm not in vec_cache:
            vec_cache[norm] = embedder.embed_query(norm)
        return vec_cache[norm]

    def _ctx_hash(item: EvalItem) -> str:
        if retrievers_by_repo is None or item.repo not in retrievers_by_repo:
            return ""
        key = f"{item.repo}::{item.commit_sha}::{item.question}"
        if key not in ctx_cache:
            ret = retrievers_by_repo[item.repo].retrieve(item.question, item.commit_sha)
            ctx_cache[key] = ret.packed.context_hash
        return ctx_cache[key]

    pos_records: list[tuple[float, bool]] = []
    for anchor, para in positives:
        sim = float(np.dot(_qvec(anchor.question), _qvec(para.question)))
        ctx_match = True if retrievers_by_repo is None else (_ctx_hash(anchor) == _ctx_hash(para))
        pos_records.append((sim, ctx_match))

    neg_records: list[tuple[float, bool]] = []
    for anchor, other in negatives:
        sim = float(np.dot(_qvec(anchor.question), _qvec(other.question)))
        ctx_match = True if retrievers_by_repo is None else (_ctx_hash(anchor) == _ctx_hash(other))
        neg_records.append((sim, ctx_match))

    points: list[ThresholdSweepPoint] = []
    for thr in thresholds:
        raw_hits = sum(1 for sim, _ in pos_records if sim >= thr)
        guarded_hits = sum(1 for sim, ctx_ok in pos_records if sim >= thr and ctx_ok)
        raw_false = sum(1 for sim, _ in neg_records if sim >= thr)
        guarded_false = sum(1 for sim, ctx_ok in neg_records if sim >= thr and ctx_ok)

        n_pos = len(pos_records)
        n_neg = max(len(neg_records), 1)
        points.append(
            ThresholdSweepPoint(
                threshold=round(float(thr), 4),
                positive_pairs=n_pos,
                negative_pairs=len(neg_records),
                raw_hit_rate=round(raw_hits / n_pos, 4),
                guarded_hit_rate=round(guarded_hits / n_pos, 4),
                raw_false_hit_rate=round(raw_false / n_neg, 4) if neg_records else 0.0,
                guarded_false_hit_rate=round(guarded_false / n_neg, 4) if neg_records else 0.0,
            )
        )

    best = min(
        points,
        key=lambda pt: (pt.guarded_false_hit_rate, -pt.guarded_hit_rate, pt.threshold),
    )
    pos_mean = sum(sim for sim, _ in pos_records) / len(pos_records)
    neg_mean = (sum(sim for sim, _ in neg_records) / len(neg_records)) if neg_records else 0.0
    return SemanticSweepReport(
        points=tuple(points),
        recommended_threshold=best.threshold,
        paraphrase_mean_similarity=round(pos_mean, 4),
        negative_mean_similarity=round(neg_mean, 4),
    )
