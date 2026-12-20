"""Pydantic models for ProveBench review benchmark manifests, cases, and runs."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from proveit.evals.models import ConfidenceInterval


class BenchCaseSource(StrEnum):
    """Provenance of a ProveBench review case."""

    SZZ = "szz"
    MUTATION = "mutation"
    CLEAN = "clean"


class CutoffSplit(StrEnum):
    """Contamination split relative to model knowledge cutoff."""

    AFTER_CUTOFF = "after_cutoff"
    BEFORE_CUTOFF = "before_cutoff"
    SYNTHETIC_MUTATION = "synthetic_mutation"
    UNKNOWN = "unknown"


class MutationOperator(StrEnum):
    """Supported Python AST mutation operators (>= 6)."""

    ARITHMETIC_SWAP = "arithmetic_swap"
    COMPARISON_NEGATE = "comparison_negate"
    BOOLEAN_FLIP = "boolean_flip"
    BOUNDARY_SHIFT = "boundary_shift"
    CONDITION_INVERT = "condition_invert"
    RETURN_NONE = "return_none"
    EXCEPTION_SWALLOW = "exception_swallow"


class RepoManifestEntry(BaseModel):
    """Open-source repository entry tracked by a ProveBench manifest."""

    model_config = ConfigDict(frozen=True)

    repo: str
    license: str
    commit_sha: str
    commit_date: str = ""
    local_subdir: str = ""
    default_test_command: str = "pytest"
    notes: str = ""


class BenchManifest(BaseModel):
    """Versioned manifest of permissively licensed Python repos for ProveBench."""

    model_config = ConfigDict(frozen=True)

    name: str
    cutoff_date: str = "2025-03-01"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    repos: tuple[RepoManifestEntry, ...] = ()


class GroundTruthSpan(BaseModel):
    """Buggy/bug-introducing line range in the reviewed head commit."""

    model_config = ConfigDict(frozen=True)

    file: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    symbol: str | None = None


class BenchCase(BaseModel):
    """One self-contained benchmark PR/commit case for ProveBench."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    repo: str
    license: str
    source: BenchCaseSource
    cutoff_split: CutoffSplit = CutoffSplit.UNKNOWN
    base_sha: str = ""
    head_sha: str = ""
    fix_sha: str | None = None
    commit_date: str = ""
    pr_title: str = ""
    diff_raw: str
    ground_truth: tuple[GroundTruthSpan, ...] = ()
    mutation_operator: MutationOperator | None = None
    mapped_test_files: tuple[str, ...] = ()
    base_texts: dict[str, str] = Field(default_factory=dict)
    head_texts: dict[str, str] = Field(default_factory=dict)
    test_texts: dict[str, str] = Field(default_factory=dict)
    proof_valid: bool | None = None
    proof_notes: str = ""


class CaseOutcome(BaseModel):
    """Measured outcome of running ProveIt review on one `BenchCase`."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    repo: str
    source: BenchCaseSource
    cutoff_split: CutoffSplit
    hit: bool = False
    false_positives: int = 0
    proven_hits: int = 0
    confirmed_hits: int = 0
    total_visible_findings: int = 0
    raw_candidates_count: int = 0
    discarded_hallucinations: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    proof_valid: bool | None = None
    sample_proof_snippet: str = ""
    sample_finding_titles: tuple[str, ...] = ()


class SplitMetrics(BaseModel):
    """Aggregated ProveBench metrics for one slice or split."""

    model_config = ConfigDict(frozen=True)

    cases: int = 0
    bug_cases: int = 0
    clean_cases: int = 0
    recall: float = 0.0
    recall_ci: ConfidenceInterval = Field(
        default_factory=lambda: ConfidenceInterval(mean=0.0, low_95=0.0, high_95=0.0, n=0)
    )
    fp_per_clean_pr: float = 0.0
    fp_ci: ConfidenceInterval = Field(
        default_factory=lambda: ConfidenceInterval(mean=0.0, low_95=0.0, high_95=0.0, n=0)
    )
    proven_rate: float = 0.0
    hallucination_discard_rate: float = 0.0
    proof_validity_rate: float | None = None
    proof_labeled_count: int = 0
    mean_cost_usd: float = 0.0
    mean_latency_ms: float = 0.0


class BenchAblationStep(BaseModel):
    """Metrics snapshot for one stage of the ProveBench review ablation ladder."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    recall: float
    fp_per_clean_pr: float
    proven_rate: float
    hallucination_discard_rate: float
    mean_cost_usd: float
    mean_latency_ms: float


class BenchRunSummary(BaseModel):
    """Complete committed ProveBench run metrics JSON payload."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    run_id: str
    manifest_name: str
    ablation_name: str = "guard_confirmed"
    provider_label: str = "offline-deterministic"
    tolerance_lines: int = 3
    cutoff_date: str = "2025-03-01"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    overall: SplitMetrics
    after_cutoff: SplitMetrics = Field(default_factory=SplitMetrics)
    before_cutoff: SplitMetrics = Field(default_factory=SplitMetrics)
    synthetic_mutation: SplitMetrics = Field(default_factory=SplitMetrics)
    szz_split: SplitMetrics = Field(default_factory=SplitMetrics)
    total_requests: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    ablations: tuple[BenchAblationStep, ...] = ()
    limitations: tuple[str, ...] = ()
    outcomes: tuple[CaseOutcome, ...] = ()
