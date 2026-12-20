"""End-to-end PR review orchestrator uniting Phases 9, 10, and 11."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Protocol

from proveit import __version__
from proveit.codegraph.graph import CodeGraph, build_code_graph_from_repo
from proveit.core.config import ProveItConfig
from proveit.core.policy import apply_review_policy
from proveit.git.filters import FilterConfig
from proveit.git.models import ChangeKind
from proveit.git.repo import GitRepo
from proveit.learn.aggregator import load_learned_config
from proveit.llm.client import LLMClient
from proveit.proof.engine import ProofConfig, ProofEngine
from proveit.proof.models import ProofBatchResult
from proveit.render.models import ReviewArtifact
from proveit.retrieval.pipeline import HybridRetriever
from proveit.review.models import ReviewFinding
from proveit.review.pipeline import ReviewConfig, ReviewFindingsEngine
from proveit.review.ranker import dedupe_and_rank_findings
from proveit.sandbox.models import SandboxResult
from proveit.static.models import StaticRunResult
from proveit.static.runners import apply_confirmations, run_static_checks


class ReviewSandbox(Protocol):
    """Combined sandbox protocol supporting both `run_pytest` and `run_command`."""

    def run_pytest(
        self,
        repo_dir: Path,
        *,
        test_files: Mapping[str, str] | None = None,
        pytest_args: Sequence[str] = (),
        image: str | None = None,
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        """Execute pytest in an isolated sandbox container."""
        ...

    def run_command(
        self,
        repo_dir: Path,
        command: Sequence[str],
        *,
        image: str | None = None,
        extra_files: Mapping[str, str] | None = None,
        emit_junit_path: str | None = None,
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        """Execute a command in an isolated sandbox container."""
        ...


class ReviewOrchestrator:
    """Executes the full Review pipeline: prepare -> static -> proofs -> policy -> artifact."""

    def __init__(
        self,
        *,
        repo: GitRepo,
        llm_client: LLMClient,
        sandbox: ReviewSandbox,
        config: ProveItConfig | None = None,
        retriever: HybridRetriever | None = None,
        head_graph: CodeGraph | None = None,
        prompts_dir: Path | None = None,
        use_worktrees: bool = True,
    ) -> None:
        self.repo = repo
        self.llm_client = llm_client
        self.sandbox = sandbox
        self.config = config or ProveItConfig()
        self.retriever = retriever
        self.head_graph = head_graph
        self.prompts_dir = prompts_dir or Path("prompts")
        self.use_worktrees = use_worktrees

    def run(
        self,
        *,
        base_ref: str,
        head_ref: str = "HEAD",
        pr_title: str = "",
        pr_body: str = "",
        run_proofs: bool = True,
        run_static: bool = True,
    ) -> ReviewArtifact:
        """Execute complete PR review and return `ReviewArtifact`."""
        t0 = time.perf_counter()
        head_sha = self.repo.resolve_ref(head_ref)
        head_graph = self.head_graph
        if head_graph is None or head_graph.commit_sha != head_sha:
            head_graph = build_code_graph_from_repo(self.repo, head_sha)

        rev_cfg = ReviewConfig(
            allowed_categories=self.config.categories,
            filter_config=FilterConfig(ignore=self.config.ignore),
        )
        findings_engine = ReviewFindingsEngine(
            repo=self.repo,
            llm_client=self.llm_client,
            retriever=self.retriever,
            head_graph=head_graph,
            prompts_dir=self.prompts_dir,
            config=rev_cfg,
        )
        prepare = findings_engine.prepare(
            base_ref=base_ref,
            head_ref=head_ref,
            pr_title=pr_title,
            pr_body=pr_body,
        )

        # Static verification inside sandboxed container.
        static_res = StaticRunResult()
        if (
            run_static
            and prepare.diffs
            and (self.config.static.run_ruff or self.config.static.run_mypy)
        ):
            wt_ctx = (
                self.repo.worktree(prepare.head_sha)
                if self.use_worktrees
                else nullcontext(self.repo.root)
            )
            with wt_ctx as head_dir:
                static_res = run_static_checks(
                    repo_dir=head_dir,
                    diffs=prepare.diffs,
                    sandbox=self.sandbox,
                    run_ruff=self.config.static.run_ruff,
                    run_mypy=self.config.static.run_mypy,
                    image=self.config.sandbox.base_image,
                    timeout_seconds=self.config.sandbox.timeout_seconds,
                )

        head_paths = [
            fd.new_path.replace("\\", "/")
            for fd in prepare.diffs
            if fd.new_path is not None and fd.change_kind != ChangeKind.DELETED
        ]
        head_texts = self.repo.read_files_at_sha(prepare.head_sha, list(dict.fromkeys(head_paths)))

        confirmed_findings: list[ReviewFinding] = apply_confirmations(
            findings=prepare.findings,
            mapped_diagnostics=static_res.mapped_diagnostics,
            head_texts=head_texts,
            confirm_on_diff=self.config.static.confirm_on_diff,
            confirm_on_call_graph=self.config.static.confirm_on_call_graph,
        )

        # Differential proofs for eligible candidates.
        proof_batch = ProofBatchResult()
        final_findings = confirmed_findings
        if run_proofs and any(f.needs_proof for f in confirmed_findings):
            proof_cfg = ProofConfig(
                per_proof_timeout_seconds=self.config.budget.per_proof_timeout_seconds,
                max_proofs_per_pr=self.config.budget.max_proofs_per_pr,
                max_usd_per_pr=self.config.budget.max_usd_per_pr,
                image=self.config.sandbox.base_image,
                use_worktrees=self.use_worktrees,
            )
            proof_engine = ProofEngine(
                repo=self.repo,
                llm_client=self.llm_client,
                sandbox=self.sandbox,
                head_graph=head_graph,
                prompts_dir=self.prompts_dir,
                config=proof_cfg,
            )
            proof_batch = proof_engine.prove_findings(
                confirmed_findings,
                base_sha=prepare.merge_base_sha,
                head_sha=prepare.head_sha,
            )
            final_findings = list(proof_batch.updated_findings)

        ranked_final = tuple(dedupe_and_rank_findings(final_findings))
        learned = load_learned_config(self.repo.root / ".proveit" / "learned.yml")
        policy = apply_review_policy(
            ranked_final,
            min_evidence_level=self.config.min_evidence_level,
            max_inline_comments=self.config.max_inline_comments,
            unverified_policy=self.config.unverified,
            suppressed_categories=learned.suppressed_categories,
            collapsed_categories=learned.collapsed_categories,
            suppressed_rules=learned.suppressed_rules,
        )

        return ReviewArtifact.from_pipeline(
            prepare=prepare,
            proof_batch=proof_batch,
            static_result=static_res,
            findings=ranked_final,
            policy=policy,
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            proveit_version=__version__,
        )
