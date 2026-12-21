"""Pydantic models for evaluation datasets, metrics, confidence intervals, and run tracking."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class EvalCategory(StrEnum):
    """Question categories in `ask_qa_v1`."""

    LOCATE = "locate"
    EXPLAIN = "explain"
    HOW_TO = "how_to"
    BEHAVIOR = "behavior"
    CROSS_FILE = "cross_file"
    UNANSWERABLE = "unanswerable"
    PARAPHRASE = "paraphrase"


class EvalSplit(StrEnum):
    """Dataset split discipline (`dev` for tuning, `test` held out, `smoke` for CI)."""

    DEV = "dev"
    TEST = "test"
    SMOKE = "smoke"


class Difficulty(StrEnum):
    """Item difficulty level."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class EvidenceSpan(BaseModel):
    """Ground-truth `file:start-end` span supporting an evaluation question."""

    model_config = ConfigDict(frozen=True)

    file: str
    start_line: int
    end_line: int


class EvalItem(BaseModel):
    """Single Q&A item in an evaluation dataset."""

    model_config = ConfigDict(frozen=True)

    id: str
    repo: str
    license: str
    commit_sha: str
    question: str
    reference_answer: str
    required_evidence: tuple[EvidenceSpan, ...] = ()
    category: EvalCategory
    difficulty: Difficulty = Difficulty.MEDIUM
    split: EvalSplit = EvalSplit.DEV
    approved: bool = False
    review: str | None = None
    is_smoke: bool = False
    paraphrase_of: str | None = None
    expected_execution: str | None = None


class ConfidenceInterval(BaseModel):
    """Bootstrap 95% confidence interval for a headline metric."""

    model_config = ConfigDict(frozen=True)

    mean: float
    low_95: float
    high_95: float
    n: int


class ItemEvalOutcome(BaseModel):
    """Per-item evaluation measurements for retrieval and/or Ask."""

    model_config = ConfigDict(frozen=True)

    item_id: str
    category: EvalCategory
    recall_at_k: float = 0.0
    reciprocal_rank: float = 0.0
    retrieved_spans: tuple[EvidenceSpan, ...] = ()
    correctness: float | None = None
    citation_precision: float | None = None
    abstained: bool | None = None
    exec_check_ok: bool | None = None
    cache_hit: bool = False
    cache_false_hit: bool = False
    latency_ms: float = 0.0
    cost_usd: float = 0.0


class EvalMetrics(BaseModel):
    """Aggregated evaluation metrics with sample sizes and bootstrap 95% CIs."""

    model_config = ConfigDict(frozen=True)

    n_items: int
    n_answerable: int
    n_unanswerable: int
    recall_at_k: ConfidenceInterval
    mrr: ConfidenceInterval
    answer_correctness: ConfidenceInterval | None = None
    citation_precision: ConfidenceInterval | None = None
    abstention_precision: float | None = None
    abstention_recall: float | None = None
    exec_check_success_rate: float | None = None
    cache_hit_rate: float | None = None
    cache_false_hit_rate: float | None = None
    cost_per_query_usd: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0


class EvalRunRecord(BaseModel):
    """Committed run artifact stored in `evals/runs/<timestamp>-<name>/`."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    name: str
    timestamp: str
    config_hash: str
    git_sha: str
    model_ids: dict[str, str] = Field(default_factory=dict)
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    dataset_version: str
    split: str
    mode: str
    metrics: EvalMetrics
    items: tuple[ItemEvalOutcome, ...] = ()


class SmokeGateThresholds(BaseModel):
    """Minimum passing thresholds for the 30-item CI regression gate."""

    model_config = ConfigDict(frozen=True)

    min_recall_at_k: float = 0.65
    min_mrr: float = 0.45
    min_citation_precision: float = 0.80
    min_abstention_recall: float = 0.60
