"""Pydantic models for Ask answers, SHA-pinned citations, execution checks, and abstention."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from proveit.agent.models import AgentRunTrace
from proveit.core.models import EvidenceLevel


class DraftCitation(BaseModel):
    """Citation returned by the LLM before deterministic verification."""

    model_config = ConfigDict(frozen=True)

    file: str
    start_line: int
    end_line: int
    symbol: str | None = None
    quoted_code: str = ""


class DraftClaim(BaseModel):
    """Factual claim returned by the LLM before verification."""

    model_config = ConfigDict(frozen=True)

    text: str
    citations: tuple[DraftCitation, ...] = ()
    supports_execution: bool = False


class DraftAskResponse(BaseModel):
    """Structured JSON response requested from the Ask agent."""

    model_config = ConfigDict(frozen=True)

    answer_markdown: str
    claims: tuple[DraftClaim, ...] = ()
    abstained: bool = False
    execution_impossible_reason: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class Citation(BaseModel):
    """Verified or flagged SHA-pinned `file:start-end` citation."""

    model_config = ConfigDict(frozen=True)

    file: str
    start_line: int
    end_line: int
    commit_sha: str
    symbol: str | None = None
    quoted_code: str = ""
    verified_deterministic: bool = False
    entailment_supported: bool | None = None
    verification_note: str = ""


class AnswerClaim(BaseModel):
    """Post-verification claim carrying an explicit `EvidenceLevel`."""

    model_config = ConfigDict(frozen=True)

    text: str
    citations: tuple[Citation, ...] = ()
    evidence_level: EvidenceLevel
    verified: bool = False
    removal_reason: str = ""


class ExecutedCheck(BaseModel):
    """Observed result from a sandboxed Python snippet execution (N2)."""

    model_config = ConfigDict(frozen=True)

    snippet: str
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    verified_by_execution: bool = False
    impossible_reason: str = ""


class StageLatencies(BaseModel):
    """Per-stage wall-clock latency breakdown for Ask (milliseconds)."""

    model_config = ConfigDict(frozen=True)

    cache_lookup_ms: float = 0.0
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    agent_ms: float = 0.0
    verification_ms: float = 0.0
    total_ms: float = 0.0


class AskResult(BaseModel):
    """Complete verified Ask output pinned to a commit SHA."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    question: str
    repo: str
    commit_sha: str
    answer_markdown: str
    claims: tuple[AnswerClaim, ...] = ()
    removed_claims: tuple[AnswerClaim, ...] = ()
    executed_checks: tuple[ExecutedCheck, ...] = ()
    abstained: bool = False
    searched_for: tuple[str, ...] = ()
    confidence: float = 0.0
    claims_verified_count: int = 0
    claims_total_count: int = 0
    partial: bool = False
    prompt_version: str = ""
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    stage_latencies: StageLatencies = Field(default_factory=StageLatencies)
    cache_hit: bool = False
    cache_similarity: float | None = None
    models_used: dict[str, str] = Field(default_factory=dict)
    trace: AgentRunTrace | None = None

    @property
    def citation_verified_rate(self) -> float:
        """Fraction of factual claims verified (`1.0` when abstained with 0 claims)."""
        if self.claims_total_count == 0:
            return 1.0 if self.abstained else 0.0
        return round(self.claims_verified_count / self.claims_total_count, 4)
