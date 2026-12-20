"""Unified ReviewArtifact model backing Markdown, JSON, and SARIF 2.1.0 renderers."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from proveit.codegraph.models import BlastRadiusReport
from proveit.core.policy import PolicyDecision
from proveit.git.models import FileDiff, FilteredFile
from proveit.proof.models import ProofBatchResult, ProofResult
from proveit.review.models import DiscardedFinding, ReviewFinding, ReviewPrepareResult
from proveit.static.models import StaticRunResult


class InlineRenderItem(BaseModel):
    """Inline comment payload pairing a finding with its optional `ProofResult`."""

    model_config = ConfigDict(frozen=True)

    finding: ReviewFinding
    proof: ProofResult | None = None
    body_markdown: str = ""


class ReviewArtifact(BaseModel):
    """Complete rendered and structured output of a ProveIt PR review."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    proveit_version: str = "0.1.0"
    base_sha: str
    head_sha: str
    merge_base_sha: str
    pr_summary: str = ""
    diffs: tuple[FileDiff, ...] = ()
    skipped_files: tuple[FilteredFile, ...] = ()
    size_capped: bool = False
    size_cap_message: str = ""
    blast_radius: BlastRadiusReport = Field(
        default_factory=lambda: BlastRadiusReport(
            impacted_symbols=(), caller_edges=(), related_tests=()
        )
    )
    findings: tuple[ReviewFinding, ...] = ()
    discarded: tuple[DiscardedFinding, ...] = ()
    proof_batch: ProofBatchResult = Field(default_factory=ProofBatchResult)
    static_result: StaticRunResult = Field(default_factory=StaticRunResult)
    policy: PolicyDecision
    prompt_version: str = ""
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0

    @classmethod
    def from_pipeline(
        cls,
        *,
        prepare: ReviewPrepareResult,
        proof_batch: ProofBatchResult,
        static_result: StaticRunResult,
        findings: tuple[ReviewFinding, ...],
        policy: PolicyDecision,
        total_latency_ms: float,
        proveit_version: str = "0.1.0",
    ) -> ReviewArtifact:
        """Assemble `ReviewArtifact` from candidate preparation, proofs, static checks, policy."""
        return cls(
            proveit_version=proveit_version,
            base_sha=prepare.base_sha,
            head_sha=prepare.head_sha,
            merge_base_sha=prepare.merge_base_sha,
            pr_summary=prepare.pr_summary,
            diffs=prepare.diffs,
            skipped_files=prepare.skipped_files,
            size_capped=prepare.size_capped,
            size_cap_message=prepare.size_cap_message,
            blast_radius=prepare.blast_radius,
            findings=findings,
            discarded=prepare.discarded,
            proof_batch=proof_batch,
            static_result=static_result,
            policy=policy,
            prompt_version=prepare.prompt_version,
            total_tokens=prepare.total_tokens + proof_batch.total_tokens,
            total_cost_usd=round(prepare.cost_usd + proof_batch.cost_usd, 8),
            total_latency_ms=round(total_latency_ms, 3),
        )
