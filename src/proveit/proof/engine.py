"""Differential Proof Engine: synthesis, AST safety, repair loop, base/head runs, flake check."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path, PurePosixPath
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from proveit.codegraph.graph import CodeGraph, build_code_graph_from_repo
from proveit.codegraph.models import Language
from proveit.codegraph.parser import detect_language
from proveit.core.models import EvidenceLevel
from proveit.git.repo import GitError, GitRepo
from proveit.llm.client import LLMClient
from proveit.llm.models import ChatMessage, MessageRole
from proveit.llm.prompts import PromptRegistry
from proveit.llm.structured import complete_structured
from proveit.proof.classifier import classify_differential_proof, summarize_sandbox_run
from proveit.proof.models import (
    ASTPrecheckResult,
    DraftProofTest,
    ProofBatchResult,
    ProofClassification,
    ProofResult,
    RunOutcomeDetail,
)
from proveit.proof.precheck import run_ast_precheck, run_js_ast_precheck
from proveit.review.models import ReviewFinding
from proveit.review.pipeline import wrap_untrusted_pr_data
from proveit.sandbox.models import SandboxResult
from proveit.sandbox.runner import detect_js_test_runner


class PytestSandbox(Protocol):
    """Minimal protocol implemented by `DockerSandboxRunner` for running pytest in a sandbox."""

    def run_pytest(
        self,
        repo_dir: Path,
        *,
        test_files: Mapping[str, str] | None = None,
        pytest_args: Sequence[str] = (),
        image: str | None = None,
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        """Execute pytest inside an isolated container and collect JUnit XML."""
        ...


@runtime_checkable
class JSSandbox(Protocol):
    """Optional JS/TS sandbox protocol supporting Vitest/Jest execution."""

    def run_js_test(
        self,
        repo_dir: Path,
        *,
        test_files: Mapping[str, str] | None = None,
        runner: str = "auto",
        runner_args: Sequence[str] = (),
        image: str | None = None,
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        """Execute vitest or jest inside an isolated container and collect JUnit XML."""
        ...


class ProofConfig(BaseModel):
    """Budgets and safety thresholds for differential proof verification (spec 5.8)."""

    model_config = ConfigDict(frozen=True)

    per_proof_timeout_seconds: float = 60.0
    max_proofs_per_pr: int = 5
    max_usd_per_pr: float = 1.0
    max_repair_attempts: int = 2
    flake_runs: int = 3
    image: str | None = None
    declared_test_deps: tuple[str, ...] = ()
    use_worktrees: bool = True


def discover_repo_packages(files: Sequence[str]) -> tuple[str, ...]:
    """Infer importable Python top-level package names from repository paths."""
    pkgs: set[str] = set()
    for path_str in files:
        norm = path_str.replace("\\", "/")
        if not norm.endswith(".py"):
            continue
        parts = PurePosixPath(norm).parts
        if len(parts) == 1:
            pkgs.add(PurePosixPath(norm).stem)
        elif parts[0] in ("src", "lib") and len(parts) >= 2:
            stem = PurePosixPath(parts[1]).stem if len(parts) == 2 else parts[1]
            pkgs.add(stem)
        else:
            pkgs.add(parts[0])
    return tuple(sorted(p for p in pkgs if p and not p.startswith(".")))


def _is_finding_new_code(
    finding: ReviewFinding,
    *,
    base_sha: str,
    repo: GitRepo,
    base_graph: CodeGraph | None,
) -> bool:
    try:
        repo.read_text_at_sha(base_sha, finding.file)
    except GitError:
        return True
    if base_graph is not None and finding.symbol:
        base_syms = base_graph.symbols_by_file.get(finding.file.replace("\\", "/"), ())
        if not any(
            s.name == finding.symbol or s.qualified_name == finding.symbol for s in base_syms
        ):
            return True
    return False


class ProofEngine:
    """Orchestrates test synthesis, AST safety, repair, sandbox runs, and flake checks."""

    def __init__(
        self,
        *,
        repo: GitRepo,
        llm_client: LLMClient,
        sandbox: PytestSandbox,
        head_graph: CodeGraph | None = None,
        base_graph: CodeGraph | None = None,
        prompts_dir: Path | None = None,
        config: ProofConfig | None = None,
    ) -> None:
        self.repo = repo
        self.llm_client = llm_client
        self.sandbox = sandbox
        self.head_graph = head_graph
        self.base_graph = base_graph
        self.prompts_dir = prompts_dir or Path("prompts")
        self.config = config or ProofConfig()
        self._registry = PromptRegistry(self.prompts_dir)

    def _gather_style_examples(
        self,
        finding: ReviewFinding,
        *,
        head_sha: str,
        head_graph: CodeGraph,
    ) -> str:
        rel_tests = head_graph.tests_for(finding.file, finding.symbol)[:2]
        if not rel_tests:
            return "(no nearby test files mapped)"
        snippets: list[str] = []
        texts = self.repo.read_files_at_sha(head_sha, rel_tests)
        for path in rel_tests:
            content = texts.get(path, "")
            if content:
                lines = content.splitlines()[:80]
                snippets.append(f"# Style example: {path}\n" + "\n".join(lines))
        return "\n\n".join(snippets) if snippets else "(no nearby test files mapped)"

    def _target_file_snippet(self, finding: ReviewFinding, head_sha: str) -> str:
        try:
            text = self.repo.read_text_at_sha(head_sha, finding.file)
        except GitError:
            return finding.quoted_snippet
        lines = text.splitlines()
        lo = max(0, finding.start_line - 20)
        hi = min(len(lines), finding.end_line + 25)
        numbered = [f"[L{idx}] {lines[idx - 1]}" for idx in range(lo + 1, hi + 1)]
        return "\n".join(numbered)

    def _synthesize_or_repair(
        self,
        *,
        finding: ReviewFinding,
        is_new_code: bool,
        file_snippet: str,
        style_examples: str,
        repo_packages: Sequence[str],
        is_js_ts: bool = False,
        runner_name: str = "pytest",
        prior_draft: DraftProofTest | None = None,
        repair_errors: str = "",
    ) -> tuple[DraftProofTest | None, str, int, float]:
        if prior_draft is None:
            template = "proof_synthesize_js" if is_js_ts else "proof_synthesize"
            sys_ren = self._registry.render(
                template,
                is_new_code=is_new_code,
                runner_name=runner_name,
            )
            payload = (
                f"Finding: {finding.title}\n"
                f"Category: {finding.category.value}\n"
                f"File: {finding.file}:{finding.start_line}-{finding.end_line}\n"
                f"Symbol: {finding.symbol or '(unknown)'}\n"
                f"Summary: {finding.summary}\n"
                f"Expected failure mode: {finding.expected_failure_mode}\n"
                f"Allowed repo top packages: {', '.join(repo_packages)}\n"
                f"Declared test deps: {', '.join(self.config.declared_test_deps)}\n\n"
                f"Target file excerpt:\n{file_snippet}\n\n"
                f"Nearby existing tests:\n{style_examples}"
            )
            user_prompt = wrap_untrusted_pr_data("proof_target", payload)
        else:
            sys_ren = self._registry.render(
                "proof_repair",
                exercised_symbol=prior_draft.exercised_symbol or finding.symbol or finding.file,
            )
            fence = "ts" if is_js_ts else "python"
            user_prompt = (
                f"Previous test code:\n```{fence}\n{prior_draft.test_code}\n```\n\n"
                f"Deterministic error report:\n{repair_errors}"
            )

        res = complete_structured(
            self.llm_client,
            [
                ChatMessage(role=MessageRole.SYSTEM, content=sys_ren.text),
                ChatMessage(role=MessageRole.USER, content=user_prompt),
            ],
            DraftProofTest,
            model=self.llm_client.strong_model,
            prompt_version=sys_ren.prompt_version,
            max_output_tokens=1200,
        )
        tokens = sum(r.usage.total_tokens for r in res.responses)
        cost = round(sum(r.cost_usd for r in res.responses), 8)
        return res.parsed, sys_ren.prompt_version, tokens, cost

    def prove_findings(
        self,
        findings: Sequence[ReviewFinding],
        *,
        base_sha: str,
        head_sha: str,
    ) -> ProofBatchResult:
        """Synthesize and differentially execute minimal pytest proofs for candidate findings."""
        t0 = time.perf_counter()
        head_graph = self.head_graph
        if head_graph is None or head_graph.commit_sha != head_sha:
            head_graph = build_code_graph_from_repo(self.repo, head_sha)

        base_graph = self.base_graph
        if base_graph is None or base_graph.commit_sha != base_sha:
            base_graph = build_code_graph_from_repo(self.repo, base_sha)

        repo_files = self.repo.list_files_at_sha(head_sha)
        repo_packages = discover_repo_packages(repo_files)

        results: list[ProofResult] = []
        updated_map: dict[str, ReviewFinding] = {}
        proofs_attempted = 0
        proven_count = 0
        total_tokens = 0
        total_cost = 0.0
        total_flake_checks = 0
        stopped_reason = ""

        candidates = [f for f in findings if f.needs_proof]

        head_ctx = (
            self.repo.worktree(head_sha)
            if self.config.use_worktrees
            else nullcontext(self.repo.root)
        )
        base_ctx = (
            self.repo.worktree(base_sha)
            if self.config.use_worktrees
            else nullcontext(self.repo.root)
        )

        with head_ctx as head_dir, base_ctx as base_dir:
            for finding in candidates:
                if proofs_attempted >= self.config.max_proofs_per_pr:
                    stopped_reason = f"max_proofs_per_pr={self.config.max_proofs_per_pr} reached"
                    results.append(
                        ProofResult(
                            finding_fingerprint=finding.fingerprint,
                            classification=ProofClassification.NOT_PROOF_BUDGET_EXCEEDED,
                            evidence_level=finding.evidence_level,
                            honest_note=f"Stopped cleanly: {stopped_reason}.",
                        )
                    )
                    break
                if total_cost >= self.config.max_usd_per_pr:
                    stopped_reason = f"max_usd_per_pr=${self.config.max_usd_per_pr:.4f} reached"
                    results.append(
                        ProofResult(
                            finding_fingerprint=finding.fingerprint,
                            classification=ProofClassification.NOT_PROOF_BUDGET_EXCEEDED,
                            evidence_level=finding.evidence_level,
                            honest_note=f"Stopped cleanly: {stopped_reason}.",
                        )
                    )
                    break

                proofs_attempted += 1
                is_new = _is_finding_new_code(
                    finding, base_sha=base_sha, repo=self.repo, base_graph=base_graph
                )
                file_snippet = self._target_file_snippet(finding, head_sha)
                style_examples = self._gather_style_examples(
                    finding, head_sha=head_sha, head_graph=head_graph
                )

                pr_res, used_tokens, used_cost, extra_flakes = self._prove_single_finding(
                    finding=finding,
                    is_new=is_new,
                    file_snippet=file_snippet,
                    style_examples=style_examples,
                    repo_packages=repo_packages,
                    head_dir=head_dir,
                    base_dir=base_dir,
                )
                total_tokens += used_tokens
                total_cost = round(total_cost + used_cost, 8)
                total_flake_checks += extra_flakes
                results.append(pr_res)

                if pr_res.classification.is_proven:
                    proven_count += 1
                    updated_map[finding.fingerprint] = finding.model_copy(
                        update={"evidence_level": EvidenceLevel.PROVEN}
                    )

        updated_findings = tuple(updated_map.get(f.fingerprint, f) for f in findings)
        return ProofBatchResult(
            results=tuple(results),
            updated_findings=updated_findings,
            stopped_reason=stopped_reason,
            proofs_attempted=proofs_attempted,
            proven_count=proven_count,
            total_tokens=total_tokens,
            cost_usd=total_cost,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            total_flake_checks=total_flake_checks,
        )

    def _run_test_in_sandbox(
        self,
        target_dir: Path,
        *,
        test_filename: str,
        test_code: str,
        is_js_ts: bool,
        js_runner: str,
    ) -> SandboxResult:
        if is_js_ts and isinstance(self.sandbox, JSSandbox):
            return self.sandbox.run_js_test(
                target_dir,
                test_files={test_filename: test_code},
                runner=js_runner,
                image=self.config.image,
                timeout_seconds=self.config.per_proof_timeout_seconds,
            )
        return self.sandbox.run_pytest(
            target_dir,
            test_files={test_filename: test_code},
            image=self.config.image,
            timeout_seconds=self.config.per_proof_timeout_seconds,
        )

    def _prove_single_finding(
        self,
        *,
        finding: ReviewFinding,
        is_new: bool,
        file_snippet: str,
        style_examples: str,
        repo_packages: Sequence[str],
        head_dir: Path,
        base_dir: Path,
    ) -> tuple[ProofResult, int, float, int]:
        lang = detect_language(finding.file)
        is_js_ts = lang in (Language.JAVASCRIPT, Language.TYPESCRIPT, Language.TSX)
        js_runner = detect_js_test_runner(head_dir) if is_js_ts else "pytest"
        if is_js_ts:
            ext = "ts" if lang in (Language.TYPESCRIPT, Language.TSX) else "js"
            test_filename = f"test_proveit_{finding.fingerprint}.test.{ext}"
        else:
            test_filename = f"test_proveit_{finding.fingerprint}.py"

        tokens_sum = 0
        cost_sum = 0.0
        repair_attempts = 0
        draft: DraftProofTest | None = None
        prompt_ver = ""
        ast_res = ASTPrecheckResult(ok=False)
        head_sandbox_res: SandboxResult | None = None
        last_broken_error = ""

        # Synthesize + up to `max_repair_attempts` retries when AST pre-check or head test breaks.
        for attempt in range(self.config.max_repair_attempts + 1):
            if attempt > 0:
                repair_attempts += 1
            draft, prompt_ver, tk, cs = self._synthesize_or_repair(
                finding=finding,
                is_new_code=is_new,
                file_snippet=file_snippet,
                style_examples=style_examples,
                repo_packages=repo_packages,
                is_js_ts=is_js_ts,
                runner_name=js_runner,
                prior_draft=draft if attempt > 0 else None,
                repair_errors=last_broken_error,
            )
            tokens_sum += tk
            cost_sum = round(cost_sum + cs, 8)
            if draft is None:
                last_broken_error = "LLM failed to return valid DraftProofTest JSON."
                continue

            ast_res = (
                run_js_ast_precheck(
                    draft.test_code,
                    language=lang,
                    declared_test_deps=self.config.declared_test_deps,
                )
                if is_js_ts
                else run_ast_precheck(
                    draft.test_code,
                    repo_packages=repo_packages,
                    declared_test_deps=self.config.declared_test_deps,
                )
            )
            if not ast_res.ok:
                last_broken_error = "AST precheck errors: " + "; ".join(ast_res.errors)
                continue

            head_sandbox_res = self._run_test_in_sandbox(
                head_dir,
                test_filename=test_filename,
                test_code=draft.test_code,
                is_js_ts=is_js_ts,
                js_runner=js_runner,
            )
            head_det = summarize_sandbox_run(head_sandbox_res)
            if head_det.is_broken_test:
                last_broken_error = f"{head_det.broken_reason}: " + "; ".join(
                    head_det.failure_messages[:3]
                )
                continue
            break

        if draft is None or not ast_res.ok or head_sandbox_res is None:
            return (
                ProofResult(
                    finding_fingerprint=finding.fingerprint,
                    classification=ProofClassification.NOT_PROOF_BROKEN_TEST,
                    evidence_level=finding.evidence_level,
                    is_new_code=is_new,
                    test_filename=test_filename,
                    test_code=draft.test_code if draft else "",
                    exercised_symbol=draft.exercised_symbol if draft else (finding.symbol or ""),
                    expected_failure=(
                        draft.expected_failure if draft else finding.expected_failure_mode
                    ),
                    head_outcome=(
                        RunOutcomeDetail(
                            exit_code=-1, is_broken_test=True, broken_reason=last_broken_error
                        )
                        if head_sandbox_res is None
                        else summarize_sandbox_run(head_sandbox_res)
                    ),
                    repair_attempts=repair_attempts,
                    honest_note=last_broken_error,
                    prompt_version=prompt_ver,
                    tokens_used=tokens_sum,
                    cost_usd=cost_sum,
                ),
                tokens_sum,
                cost_sum,
                0,
            )

        expected_claim = draft.expected_failure or finding.expected_failure_mode
        base_sandbox_res: SandboxResult | None = None
        if not is_new:
            base_sandbox_res = self._run_test_in_sandbox(
                base_dir,
                test_filename=test_filename,
                test_code=draft.test_code,
                is_js_ts=is_js_ts,
                js_runner=js_runner,
            )

        # Preliminary classification decides whether 3x flake re-runs are warranted.
        pre_cls, _, _, _, _ = classify_differential_proof(
            head_result=head_sandbox_res,
            base_result=base_sandbox_res,
            expected_failure=expected_claim,
            is_new_code=is_new,
            flake_results=(),
            expected_flake_runs=1,
        )

        flake_results: list[SandboxResult] = []
        if pre_cls.is_proven and self.config.flake_runs > 1:
            for _ in range(self.config.flake_runs - 1):
                flake_res = self._run_test_in_sandbox(
                    head_dir,
                    test_filename=test_filename,
                    test_code=draft.test_code,
                    is_js_ts=is_js_ts,
                    js_runner=js_runner,
                )
                flake_results.append(flake_res)

        final_cls, head_det, base_det, flake_ok, flake_tot = classify_differential_proof(
            head_result=head_sandbox_res,
            base_result=base_sandbox_res,
            expected_failure=expected_claim,
            is_new_code=is_new,
            flake_results=flake_results,
            expected_flake_runs=self.config.flake_runs,
        )

        honest_note = ""
        if final_cls == ProofClassification.PROVEN_REGRESSION:
            honest_note = (
                f"Observed behavior changed between base and head: `{test_filename}` passed on "
                f"base and failed consistently on head ({flake_ok}/{flake_tot} runs). "
                "Please confirm whether this behavior change was intended."
            )
        elif final_cls == ProofClassification.PROVEN_DEFECT:
            honest_note = (
                f"Observed defect in newly introduced code: `{test_filename}` failed consistently "
                f"on head ({flake_ok}/{flake_tot} runs) with `{expected_claim}`."
            )

        ev = EvidenceLevel.PROVEN if final_cls.is_proven else finding.evidence_level
        if final_cls.is_proven:
            if is_js_ts:
                repro = (
                    f"npx vitest run {test_filename}"
                    if js_runner == "vitest"
                    else f"npx jest {test_filename}"
                )
            else:
                repro = f"pytest -q {test_filename}"
        else:
            repro = ""
        return (
            ProofResult(
                finding_fingerprint=finding.fingerprint,
                classification=final_cls,
                evidence_level=ev,
                is_new_code=is_new,
                test_filename=test_filename,
                test_code=draft.test_code,
                exercised_symbol=draft.exercised_symbol,
                expected_failure=expected_claim,
                head_outcome=head_det,
                base_outcome=base_det,
                flake_runs_passed=flake_ok,
                flake_runs_total=flake_tot,
                repair_attempts=repair_attempts,
                repro_command=repro,
                honest_note=honest_note,
                prompt_version=prompt_ver,
                tokens_used=tokens_sum,
                cost_usd=cost_sum,
            ),
            tokens_sum,
            cost_sum,
            len(flake_results),
        )
