"""Evaluation harness, metrics, LLM judge + calibration, labeling CLI, and CI gate."""

from __future__ import annotations

from proveit.evals.cache_sweep import (
    SemanticSweepReport,
    ThresholdSweepPoint,
    evaluate_semantic_cache_thresholds,
)
from proveit.evals.dataset import (
    draft_candidates_from_codegraph,
    label_candidates_interactive,
    load_dataset,
    save_dataset,
)
from proveit.evals.judge import (
    JudgeCalibrationReport,
    JudgeVerdict,
    LLMJudge,
    compute_judge_calibration,
)
from proveit.evals.live_eval import (
    CalibrationSampleEntry,
    LiveEvalCheckpointEntry,
    LiveEvalRunStatus,
    export_calibration_sample,
    load_checkpoint_entries,
    run_resumable_ask_eval,
)
from proveit.evals.metrics import (
    aggregate_metrics,
    bootstrap_ci,
    compute_abstention_metrics,
    compute_item_retrieval_metrics,
    percentile,
    spans_overlap,
)
from proveit.evals.models import (
    ConfidenceInterval,
    Difficulty,
    EvalCategory,
    EvalItem,
    EvalMetrics,
    EvalRunRecord,
    EvalSplit,
    EvidenceSpan,
    ItemEvalOutcome,
    SmokeGateThresholds,
)
from proveit.evals.runner import (
    RetrievalEvalMode,
    compare_runs,
    estimate_eval_requests,
    evaluate_smoke_gate,
    format_run_report,
    load_eval_run,
    retrieval_config_for_mode,
    run_retrieval_eval,
    save_eval_run,
)

__all__ = [
    "CalibrationSampleEntry",
    "ConfidenceInterval",
    "Difficulty",
    "EvalCategory",
    "EvalItem",
    "EvalMetrics",
    "EvalRunRecord",
    "EvalSplit",
    "EvidenceSpan",
    "ItemEvalOutcome",
    "JudgeCalibrationReport",
    "JudgeVerdict",
    "LLMJudge",
    "LiveEvalCheckpointEntry",
    "LiveEvalRunStatus",
    "RetrievalEvalMode",
    "SemanticSweepReport",
    "SmokeGateThresholds",
    "ThresholdSweepPoint",
    "aggregate_metrics",
    "bootstrap_ci",
    "compare_runs",
    "compute_abstention_metrics",
    "compute_item_retrieval_metrics",
    "compute_judge_calibration",
    "draft_candidates_from_codegraph",
    "estimate_eval_requests",
    "evaluate_semantic_cache_thresholds",
    "evaluate_smoke_gate",
    "export_calibration_sample",
    "format_run_report",
    "label_candidates_interactive",
    "load_checkpoint_entries",
    "load_dataset",
    "load_eval_run",
    "percentile",
    "retrieval_config_for_mode",
    "run_resumable_ask_eval",
    "run_retrieval_eval",
    "save_dataset",
    "save_eval_run",
    "spans_overlap",
]
