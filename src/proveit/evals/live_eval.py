"""Resumable, quota-safe live Ask evaluation runner and judge calibration sampler."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from proveit.ask.pipeline import AskEngine
from proveit.evals.judge import LLMJudge
from proveit.evals.metrics import aggregate_metrics, compute_item_retrieval_metrics
from proveit.evals.models import (
    EvalCategory,
    EvalItem,
    EvalRunRecord,
    EvidenceSpan,
    ItemEvalOutcome,
)
from proveit.evals.runner import save_eval_run
from proveit.llm.models import BudgetExceededError, ProviderRateLimitError


class LiveEvalCheckpointEntry(BaseModel):
    """Per-item persisted record written incrementally during live evaluation."""

    model_config = ConfigDict(frozen=True)

    outcome: ItemEvalOutcome
    question: str
    repo: str
    reference_answer: str
    generated_answer: str
    judge_raw_score: int
    judge_reason: str
    claims_verified_count: int
    claims_total_count: int
    executed_checks_count: int
    requests_made: int
    tokens_used: int


class CalibrationSampleEntry(BaseModel):
    """Sampled answer presented to a human labeler for judge calibration."""

    model_config = ConfigDict(frozen=True)

    item_id: str
    repo: str
    category: EvalCategory
    question: str
    reference_answer: str
    generated_answer: str
    judge_raw_score: int
    judge_score: float
    judge_reason: str
    human_score: float | None = None


class LiveEvalRunStatus(BaseModel):
    """Execution status after a full or split/interrupted resumable eval run."""

    model_config = ConfigDict(frozen=True)

    completed_items: int
    total_items: int
    newly_evaluated: int
    requests_made: int
    cache_hits: int
    tokens_used: int
    stopped_reason: str
    error_message: str | None = None
    run_record: EvalRunRecord | None = None
    checkpoint_path: str


def load_checkpoint_entries(checkpoint_path: Path) -> list[LiveEvalCheckpointEntry]:
    """Load deduplicated completed entries from a `checkpoint.jsonl` file."""
    if not checkpoint_path.exists():
        return []
    by_id: dict[str, LiveEvalCheckpointEntry] = {}
    for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        entry = LiveEvalCheckpointEntry.model_validate_json(raw)
        by_id[entry.outcome.item_id] = entry
    return list(by_id.values())


def run_resumable_ask_eval(
    items: Sequence[EvalItem],
    engines_by_repo: Mapping[str, AskEngine],
    judge: LLMJudge,
    *,
    checkpoint_path: Path,
    name: str,
    dataset_version: str,
    split: str,
    runs_dir: Path | None = None,
    max_items_this_batch: int | None = None,
    max_requests_this_batch: int | None = None,
    git_sha: str = "unknown",
    model_ids: Mapping[str, str] | None = None,
    prompt_versions: Mapping[str, str] | None = None,
    ablation_name: str = "ask_full",
) -> LiveEvalRunStatus:
    """Evaluate `items` with `AskEngine` + `LLMJudge`, checkpointing after every item.

    Stops cleanly on `ProviderRateLimitError` or batch limits without losing completed items.
    """
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    prior_entries = load_checkpoint_entries(checkpoint_path)
    completed_by_id = {entry.outcome.item_id: entry for entry in prior_entries}

    newly_evaluated = 0
    batch_requests = 0
    batch_cache_hits = 0
    batch_tokens = 0
    stopped_reason = "completed"
    error_message: str | None = None

    with checkpoint_path.open("a", encoding="utf-8") as fh:
        for item in items:
            if item.id in completed_by_id:
                continue
            if max_items_this_batch is not None and newly_evaluated >= max_items_this_batch:
                stopped_reason = "batch_limit_reached"
                break
            if max_requests_this_batch is not None and batch_requests >= max_requests_this_batch:
                stopped_reason = "batch_limit_reached"
                break

            engine = engines_by_repo.get(item.repo)
            if engine is None:
                raise KeyError(f"No AskEngine configured for repo {item.repo!r} (item {item.id})")

            ask_budget = engine.llm_client.budget
            judge_budget = judge.client.budget
            req_before = ask_budget.requests_made + (
                0 if judge_budget is ask_budget else judge_budget.requests_made
            )
            hit_before = ask_budget.cache_hits + (
                0 if judge_budget is ask_budget else judge_budget.cache_hits
            )
            tok_before = (
                ask_budget.input_tokens
                + ask_budget.output_tokens
                + (
                    0
                    if judge_budget is ask_budget
                    else (judge_budget.input_tokens + judge_budget.output_tokens)
                )
            )

            try:
                ask_res = engine.ask(item.question, commit_sha=item.commit_sha)
                judge_verdict = judge.score_answer(item, ask_res.answer_markdown)
            except (ProviderRateLimitError, BudgetExceededError) as exc:
                req_after = ask_budget.requests_made + (
                    0 if judge_budget is ask_budget else judge_budget.requests_made
                )
                batch_requests += max(0, req_after - req_before)
                stopped_reason = (
                    "quota_exhausted"
                    if isinstance(exc, ProviderRateLimitError)
                    else "budget_exhausted"
                )
                error_message = str(exc)
                break

            req_after = ask_budget.requests_made + (
                0 if judge_budget is ask_budget else judge_budget.requests_made
            )
            hit_after = ask_budget.cache_hits + (
                0 if judge_budget is ask_budget else judge_budget.cache_hits
            )
            tok_after = (
                ask_budget.input_tokens
                + ask_budget.output_tokens
                + (
                    0
                    if judge_budget is ask_budget
                    else (judge_budget.input_tokens + judge_budget.output_tokens)
                )
            )

            item_reqs = max(0, req_after - req_before)
            item_hits = max(0, hit_after - hit_before)
            item_toks = max(0, tok_after - tok_before)
            batch_requests += item_reqs
            batch_cache_hits += item_hits
            batch_tokens += item_toks

            # Measure retrieval alignment independently using the cached retriever (0 LLM calls).
            ret_res = engine.retriever.retrieve(item.question, item.commit_sha)
            k = len(ret_res.packed.items) or engine.retriever.config.final_top_k
            retrieved_spans = tuple(
                EvidenceSpan(
                    file=rc.chunk.file,
                    start_line=rc.chunk.start_line,
                    end_line=rc.chunk.end_line,
                )
                for rc in ret_res.ranked[:k]
            )
            if item.category == EvalCategory.UNANSWERABLE:
                recall_k, rr = 0.0, 0.0
            else:
                recall_k, rr = compute_item_retrieval_metrics(
                    item.required_evidence, retrieved_spans
                )

            cit_prec: float | None = None
            if ask_res.claims_total_count > 0:
                cit_prec = round(ask_res.claims_verified_count / ask_res.claims_total_count, 4)

            exec_ok: bool | None = None
            if item.expected_execution is not None:
                exec_ok = any(chk.verified_by_execution for chk in ask_res.executed_checks)

            outcome = ItemEvalOutcome(
                item_id=item.id,
                category=item.category,
                recall_at_k=round(recall_k, 4),
                reciprocal_rank=round(rr, 4),
                retrieved_spans=retrieved_spans,
                correctness=judge_verdict.score,
                citation_precision=cit_prec,
                abstained=ask_res.abstained,
                exec_check_ok=exec_ok,
                cache_hit=ask_res.cache_hit,
                latency_ms=round(ask_res.latency_ms, 2),
                cost_usd=round(ask_res.cost_usd, 6),
            )
            entry = LiveEvalCheckpointEntry(
                outcome=outcome,
                question=item.question,
                repo=item.repo,
                reference_answer=item.reference_answer,
                generated_answer=ask_res.answer_markdown,
                judge_raw_score=judge_verdict.raw_score,
                judge_reason=judge_verdict.reason,
                claims_verified_count=ask_res.claims_verified_count,
                claims_total_count=ask_res.claims_total_count,
                executed_checks_count=len(ask_res.executed_checks),
                requests_made=item_reqs,
                tokens_used=item_toks,
            )
            fh.write(entry.model_dump_json() + "\n")
            fh.flush()
            completed_by_id[item.id] = entry
            newly_evaluated += 1

    ordered_entries = [completed_by_id[it.id] for it in items if it.id in completed_by_id]
    record: EvalRunRecord | None = None
    if len(ordered_entries) == len(items) and items:
        outcomes = [e.outcome for e in ordered_entries]
        metrics = aggregate_metrics(items, outcomes)
        now = datetime.now(tz=UTC)
        stamp = now.strftime("%Y%m%dT%H%M%SZ")
        safe_name = name.replace(" ", "_")
        cfg_hash = hashlib.sha256(
            json.dumps(
                {"ablation": ablation_name, "dataset": dataset_version}, sort_keys=True
            ).encode("utf-8")
        ).hexdigest()[:12]
        record = EvalRunRecord(
            run_id=f"{stamp}-{safe_name}",
            name=name,
            timestamp=now.isoformat(),
            config_hash=cfg_hash,
            git_sha=git_sha,
            model_ids=dict(model_ids or {}),
            prompt_versions=dict(prompt_versions or {}),
            dataset_version=dataset_version,
            split=split,
            mode=ablation_name,
            metrics=metrics,
            items=tuple(outcomes),
        )
        if runs_dir is not None:
            save_eval_run(record, runs_dir)

    return LiveEvalRunStatus(
        completed_items=len(ordered_entries),
        total_items=len(items),
        newly_evaluated=newly_evaluated,
        requests_made=batch_requests,
        cache_hits=batch_cache_hits,
        tokens_used=batch_tokens,
        stopped_reason=stopped_reason,
        error_message=error_message,
        run_record=record,
        checkpoint_path=str(checkpoint_path),
    )


def export_calibration_sample(
    checkpoint_path: Path,
    out_jsonl: Path,
    *,
    sample_size: int = 30,
    seed: int = 42,
) -> list[CalibrationSampleEntry]:
    """Deterministically sample completed answers stratified across categories."""
    entries = load_checkpoint_entries(checkpoint_path)
    if not entries:
        raise ValueError(f"No completed entries in checkpoint {checkpoint_path}")

    rng = random.Random(seed)
    by_cat: dict[EvalCategory, list[LiveEvalCheckpointEntry]] = {}
    for entry in entries:
        by_cat.setdefault(entry.outcome.category, []).append(entry)
    for bucket in by_cat.values():
        rng.shuffle(bucket)

    selected: list[LiveEvalCheckpointEntry] = []
    cats = sorted(by_cat, key=lambda c: c.value)
    while len(selected) < min(sample_size, len(entries)):
        progressed = False
        for cat in cats:
            bucket = by_cat[cat]
            if bucket and len(selected) < sample_size:
                selected.append(bucket.pop())
                progressed = True
        if not progressed:
            break

    samples = [
        CalibrationSampleEntry(
            item_id=e.outcome.item_id,
            repo=e.repo,
            category=e.outcome.category,
            question=e.question,
            reference_answer=e.reference_answer,
            generated_answer=e.generated_answer,
            judge_raw_score=e.judge_raw_score,
            judge_score=e.outcome.correctness if e.outcome.correctness is not None else 0.0,
            judge_reason=e.judge_reason,
            human_score=None,
        )
        for e in selected
    ]
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text(
        "\n".join(s.model_dump_json() for s in samples) + "\n",
        encoding="utf-8",
    )
    return samples
