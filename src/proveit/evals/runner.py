"""Evaluation harness runner, experiment persistence, run comparison, and CI smoke gate."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from proveit.evals.metrics import aggregate_metrics, compute_item_retrieval_metrics
from proveit.evals.models import (
    EvalCategory,
    EvalItem,
    EvalMetrics,
    EvalRunRecord,
    EvidenceSpan,
    ItemEvalOutcome,
    SmokeGateThresholds,
)
from proveit.retrieval.models import RetrievalConfig
from proveit.retrieval.pipeline import HybridRetriever


class RetrievalEvalMode(StrEnum):
    """Standard retrieval ablation ladder modes."""

    BM25_ONLY = "bm25_only"
    VECTOR_ONLY = "vector_only"
    HYBRID_RRF = "hybrid_rrf"
    HYBRID_RERANK = "hybrid_rerank"
    HYBRID_RERANK_GRAPH = "hybrid_rerank_graph"


def retrieval_config_for_mode(mode: RetrievalEvalMode, *, k: int = 8) -> RetrievalConfig:
    """Translate an ablation `RetrievalEvalMode` into a `RetrievalConfig`."""
    if mode == RetrievalEvalMode.BM25_ONLY:
        return RetrievalConfig(
            k_bm25=max(k, 30),
            k_vector=0,
            rerank_top_n=max(k, 30),
            final_top_k=k,
            graph_expansion=False,
        )
    if mode == RetrievalEvalMode.VECTOR_ONLY:
        return RetrievalConfig(
            k_bm25=0,
            k_vector=max(k, 30),
            rerank_top_n=max(k, 30),
            final_top_k=k,
            graph_expansion=False,
        )
    if mode == RetrievalEvalMode.HYBRID_RRF:
        return RetrievalConfig(
            k_bm25=30,
            k_vector=30,
            rerank_top_n=30,
            final_top_k=k,
            graph_expansion=False,
        )
    if mode == RetrievalEvalMode.HYBRID_RERANK:
        return RetrievalConfig(
            k_bm25=30,
            k_vector=30,
            rerank_top_n=30,
            final_top_k=k,
            graph_expansion=False,
        )
    return RetrievalConfig(
        k_bm25=30,
        k_vector=30,
        rerank_top_n=30,
        final_top_k=k,
        graph_expansion=True,
        graph_budget=4,
    )


def run_retrieval_eval(
    items: Sequence[EvalItem],
    retrievers_by_repo: Mapping[str, HybridRetriever],
    *,
    name: str,
    dataset_version: str,
    split: str,
    mode: RetrievalEvalMode = RetrievalEvalMode.HYBRID_RRF,
    k: int = 8,
    config_override: RetrievalConfig | None = None,
    git_sha: str = "unknown",
    model_ids: Mapping[str, str] | None = None,
    prompt_versions: Mapping[str, str] | None = None,
) -> EvalRunRecord:
    """Evaluate retrieval `recall@k` and `MRR` across `items` (0 LLM requests)."""
    cfg = config_override or retrieval_config_for_mode(mode, k=k)
    use_rerank = mode in (
        RetrievalEvalMode.HYBRID_RERANK,
        RetrievalEvalMode.HYBRID_RERANK_GRAPH,
    )
    outcomes: list[ItemEvalOutcome] = []

    for item in items:
        retriever = retrievers_by_repo.get(item.repo)
        if retriever is None:
            raise KeyError(f"No retriever configured for repo {item.repo!r} (item {item.id})")

        orig_reranker = retriever.reranker
        if not use_rerank:
            retriever.reranker = None
        try:
            t0 = time.perf_counter()
            res = retriever.retrieve(item.question, item.commit_sha, config_override=cfg)
            latency_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            retriever.reranker = orig_reranker

        retrieved_spans = tuple(
            EvidenceSpan(
                file=rc.chunk.file,
                start_line=rc.chunk.start_line,
                end_line=rc.chunk.end_line,
            )
            for rc in res.ranked[:k]
        )
        if item.category == EvalCategory.UNANSWERABLE:
            recall, rr = 0.0, 0.0
        else:
            recall, rr = compute_item_retrieval_metrics(item.required_evidence, retrieved_spans)

        outcomes.append(
            ItemEvalOutcome(
                item_id=item.id,
                category=item.category,
                recall_at_k=round(recall, 4),
                reciprocal_rank=round(rr, 4),
                retrieved_spans=retrieved_spans,
                latency_ms=round(latency_ms, 2),
                cost_usd=0.0,
            )
        )

    metrics = aggregate_metrics(items, outcomes)
    now = datetime.now(tz=UTC)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    safe_name = name.replace(" ", "_")
    run_id = f"{stamp}-{safe_name}"
    cfg_payload = json.dumps(
        {"mode": mode.value, "cfg": cfg.model_dump(mode="json"), "k": k},
        sort_keys=True,
    )
    config_hash = hashlib.sha256(cfg_payload.encode("utf-8")).hexdigest()[:12]

    return EvalRunRecord(
        run_id=run_id,
        name=name,
        timestamp=now.isoformat(),
        config_hash=config_hash,
        git_sha=git_sha,
        model_ids=dict(model_ids or {}),
        prompt_versions=dict(prompt_versions or {}),
        dataset_version=dataset_version,
        split=split,
        mode=mode.value,
        metrics=metrics,
        items=tuple(outcomes),
    )


def format_run_report(record: EvalRunRecord) -> str:
    """Render a concise Markdown summary report for an `EvalRunRecord`."""
    m = record.metrics
    lines = [
        f"# Eval Run: {record.name}",
        "",
        f"- **Run ID:** `{record.run_id}`",
        f"- **Timestamp:** `{record.timestamp}`",
        f"- **Dataset / Split:** `{record.dataset_version}` (`{record.split}`)",
        f"- **Mode:** `{record.mode}` | **Config Hash:** `{record.config_hash}` "
        f"| **Git SHA:** `{record.git_sha}`",
        f"- **Sample Size:** {m.n_items} total "
        f"({m.n_answerable} answerable, {m.n_unanswerable} unanswerable)",
        "",
        "| Metric | Mean | 95% Bootstrap CI |",
        "|---|---:|---|",
        f"| Recall@k | {m.recall_at_k.mean:.4f} | "
        f"[{m.recall_at_k.low_95:.4f}, {m.recall_at_k.high_95:.4f}] |",
        f"| MRR | {m.mrr.mean:.4f} | [{m.mrr.low_95:.4f}, {m.mrr.high_95:.4f}] |",
    ]
    if m.answer_correctness is not None:
        lines.append(
            f"| Answer Correctness | {m.answer_correctness.mean:.4f} | "
            f"[{m.answer_correctness.low_95:.4f}, {m.answer_correctness.high_95:.4f}] |"
        )
    if m.citation_precision is not None:
        lines.append(
            f"| Citation Precision | {m.citation_precision.mean:.4f} | "
            f"[{m.citation_precision.low_95:.4f}, {m.citation_precision.high_95:.4f}] |"
        )
    if m.abstention_recall is not None:
        lines.append(f"| Abstention Recall | {m.abstention_recall:.4f} | - |")
    if m.abstention_precision is not None:
        lines.append(f"| Abstention Precision | {m.abstention_precision:.4f} | - |")
    lines.extend(
        [
            f"| Cost / query (USD) | ${m.cost_per_query_usd:.6f} | - |",
            f"| Latency p50 / p95 (ms) | {m.latency_p50_ms:.2f} / {m.latency_p95_ms:.2f} | - |",
            "",
        ]
    )
    return "\n".join(lines)


def save_eval_run(record: EvalRunRecord, runs_dir: Path) -> Path:
    """Write `metrics.json` and `report.md` under `runs_dir/<run_id>/`."""
    out_dir = runs_dir / record.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(record.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(format_run_report(record), encoding="utf-8")
    return out_dir


def load_eval_run(path: Path) -> EvalRunRecord:
    """Load an `EvalRunRecord` from a run directory or `metrics.json` file."""
    target = path / "metrics.json" if path.is_dir() else path
    return EvalRunRecord.model_validate_json(target.read_text(encoding="utf-8"))


def compare_runs(run_a: EvalRunRecord, run_b: EvalRunRecord) -> str:
    """Format a Markdown comparison table with deltas (`run_b - run_a`)."""
    ma = run_a.metrics
    mb = run_b.metrics

    rows: list[tuple[str, float, float]] = [
        ("Recall@k", ma.recall_at_k.mean, mb.recall_at_k.mean),
        ("MRR", ma.mrr.mean, mb.mrr.mean),
        ("Latency p50 (ms)", ma.latency_p50_ms, mb.latency_p50_ms),
        ("Latency p95 (ms)", ma.latency_p95_ms, mb.latency_p95_ms),
        ("Cost/query (USD)", ma.cost_per_query_usd, mb.cost_per_query_usd),
    ]
    if ma.answer_correctness and mb.answer_correctness:
        rows.append(("Answer Correctness", ma.answer_correctness.mean, mb.answer_correctness.mean))
    if ma.citation_precision and mb.citation_precision:
        rows.append(("Citation Precision", ma.citation_precision.mean, mb.citation_precision.mean))
    if ma.abstention_recall is not None and mb.abstention_recall is not None:
        rows.append(("Abstention Recall", ma.abstention_recall, mb.abstention_recall))

    lines = [
        f"Comparison: `{run_a.name}` -> `{run_b.name}`",
        "",
        "| Metric | Run A | Run B | Delta |",
        "|---|---:|---:|---:|",
    ]
    for label, va, vb in rows:
        delta = vb - va
        sign = "+" if delta >= 0 else ""
        lines.append(f"| {label} | {va:.4f} | {vb:.4f} | {sign}{delta:.4f} |")
    return "\n".join(lines)


def evaluate_smoke_gate(
    metrics: EvalMetrics,
    thresholds: SmokeGateThresholds | None = None,
) -> tuple[bool, list[str]]:
    """Verify smoke metrics meet `SmokeGateThresholds`; returns `(passed, failure_reasons)`."""
    th = thresholds or SmokeGateThresholds()
    failures: list[str] = []

    if metrics.recall_at_k.mean < th.min_recall_at_k:
        failures.append(f"recall@k {metrics.recall_at_k.mean:.4f} < min {th.min_recall_at_k:.4f}")
    if metrics.mrr.mean < th.min_mrr:
        failures.append(f"mrr {metrics.mrr.mean:.4f} < min {th.min_mrr:.4f}")
    if (
        metrics.citation_precision is not None
        and metrics.citation_precision.mean < th.min_citation_precision
    ):
        failures.append(
            f"citation_precision {metrics.citation_precision.mean:.4f} "
            f"< min {th.min_citation_precision:.4f}"
        )
    if (
        metrics.abstention_recall is not None
        and metrics.abstention_recall < th.min_abstention_recall
    ):
        failures.append(
            f"abstention_recall {metrics.abstention_recall:.4f} "
            f"< min {th.min_abstention_recall:.4f}"
        )

    return len(failures) == 0, failures


def estimate_eval_requests(n_items: int, *, calls_per_item: int = 4) -> tuple[int, float]:
    """Estimate total LLM requests and worst-case free-tier USD cost before `--full` evals."""
    return n_items * calls_per_item, 0.0
