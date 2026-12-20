"""ProveBench execution runner, offline deterministic simulator, and artifact I/O."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from enum import StrEnum
from pathlib import Path

from proveit.bench.metrics import (
    build_bench_summary,
    compute_split_metrics,
    finding_overlaps_ground_truth,
    render_bench_markdown,
)
from proveit.bench.models import (
    BenchAblationStep,
    BenchCase,
    BenchCaseSource,
    BenchManifest,
    BenchRunSummary,
    CaseOutcome,
)
from proveit.codegraph.graph import CodeGraph, build_code_graph_from_repo
from proveit.core.config import ProveItConfig
from proveit.core.models import EvidenceLevel
from proveit.core.policy import apply_review_policy
from proveit.core.review_orchestrator import ReviewOrchestrator, ReviewSandbox
from proveit.git.repo import GitRepo
from proveit.llm.client import LLMClient
from proveit.llm.models import LLMResponse, TokenUsage
from proveit.llm.providers import FakeLLM
from proveit.review.fingerprint import compute_finding_fingerprint
from proveit.review.models import (
    DraftReviewFinding,
    DraftReviewResponse,
    ReviewCategory,
    ReviewFinding,
    Severity,
)
from proveit.review.pipeline import ReviewConfig, ReviewFindingsEngine
from proveit.sandbox.models import JUnitCaseStatus, JUnitReport, JUnitTestCase, SandboxResult
from proveit.static.runners import apply_confirmations


class BenchAblationMode(StrEnum):
    """Pipeline stage configurations compared by ProveBench ablations."""

    LLM_UNFILTERED = "llm_unfiltered"
    GUARD_CONFIRMED = "guard_confirmed"
    FULL_PROOF = "full_proof"


class OfflineBenchSandbox:
    """Deterministic `ReviewSandbox` for offline ProveBench verification (zero host exec)."""

    def run_pytest(
        self,
        repo_dir: Path,
        *,
        test_files: object = None,
        pytest_args: Sequence[str] = (),
        image: str | None = None,
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        """Return deterministic base=pass / head=fail JUnit XML for mutated worktrees."""
        del test_files, pytest_args, image, timeout_seconds
        marker = repo_dir / ".proveit_case_side"
        side = marker.read_text(encoding="utf-8").strip() if marker.exists() else "head"
        if side == "base":
            report = JUnitReport(
                total=1,
                passed=1,
                failed=0,
                errors=0,
                skipped=0,
                cases=(
                    JUnitTestCase(
                        classname="test_proveit_bench_repro",
                        name="test_proveit_bench_repro",
                        status=JUnitCaseStatus.PASSED,
                    ),
                ),
            )
            return SandboxResult(
                exit_code=0,
                stdout="1 passed",
                stderr="",
                junit_report=report,
                image_used="offline",
            )
        report = JUnitReport(
            total=1,
            passed=0,
            failed=1,
            errors=0,
            skipped=0,
            cases=(
                JUnitTestCase(
                    classname="test_proveit_bench_repro",
                    name="test_proveit_bench_repro",
                    status=JUnitCaseStatus.FAILED,
                    failure_type="AssertionError",
                    message="Regression detected",
                    details="AssertionError: mutated behavior",
                ),
            ),
        )
        return SandboxResult(
            exit_code=1,
            stdout="1 failed",
            stderr="",
            junit_report=report,
            image_used="offline",
        )

    def run_command(
        self,
        repo_dir: Path,
        command: Sequence[str],
        *,
        image: str | None = None,
        extra_files: object = None,
        emit_junit_path: str | None = None,
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        """No-op static command inside offline benchmark simulation."""
        del repo_dir, command, image, extra_files, emit_junit_path, timeout_seconds
        return SandboxResult(exit_code=0, stdout="", stderr="", image_used="offline")


def load_manifest(path: Path) -> BenchManifest:
    """Load `BenchManifest` JSON from disk."""
    return BenchManifest.model_validate_json(path.read_text(encoding="utf-8"))


def save_manifest(path: Path, manifest: BenchManifest) -> None:
    """Write `BenchManifest` JSON cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")


def load_bench_cases(path: Path) -> list[BenchCase]:
    """Load `BenchCase` items from JSONL."""
    cases: list[BenchCase] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line:
            cases.append(BenchCase.model_validate_json(line))
    return cases


def save_bench_cases(path: Path, cases: Sequence[BenchCase]) -> None:
    """Save `BenchCase` items deterministically to JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [c.model_dump_json() for c in cases]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def estimate_bench_requests(
    cases: Sequence[BenchCase],
    *,
    run_proofs: bool = False,
    run_ablations: bool = False,
) -> tuple[int, float]:
    """Estimate live LLM requests and free-tier cost before running ProveBench."""
    # ~1 candidate review call per case + ~2 proof synth/repair calls per bug case if proofs on.
    bug_count = sum(1 for c in cases if c.source != BenchCaseSource.CLEAN)
    base_calls = len(cases) * (2 if run_ablations else 1)
    proof_calls = 2 * bug_count if run_proofs else 0
    return base_calls + proof_calls, 0.0


def _git_commit_all(cwd: Path, message: str) -> str:
    subprocess.run(["git", "add", "-A"], cwd=cwd, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", message], cwd=cwd, check=True, capture_output=True)
    out = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=cwd, check=True, capture_output=True, text=True
    )
    return out.stdout.strip()


def _materialize_case_repo(case: BenchCase, root: Path) -> tuple[GitRepo, str, str]:
    """Create a self-contained git repo for `case` so base/head worktrees & diffs are real."""
    subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "ProveBench"], cwd=root, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "bench@proveit.local"],
        cwd=root,
        check=True,
        capture_output=True,
    )

    for rel, content in case.test_texts.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    for rel, content in case.base_texts.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    (root / ".proveit_case_side").write_text("base\n", encoding="utf-8")
    base_sha = _git_commit_all(root, "base snapshot")

    for rel, content in case.head_texts.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    (root / ".proveit_case_side").write_text("head\n", encoding="utf-8")
    head_sha = _git_commit_all(root, case.pr_title or "head snapshot")

    return GitRepo(root), base_sha, head_sha


def build_offline_scripted_llm(
    case: BenchCase, *, include_fabricated_noise: bool = True
) -> LLMClient:
    """Create deterministic `FakeLLM` exercising guard discards, proof synth, & clean PRs."""
    findings: list[DraftReviewFinding] = []
    if case.ground_truth:
        gt = case.ground_truth[0]
        head_lines = case.head_texts.get(gt.file, "").splitlines()
        snippet = ""
        if 1 <= gt.start_line <= len(head_lines):
            snippet = head_lines[gt.start_line - 1].strip()
        if not snippet:
            snippet = "# modified logic"
        findings.append(
            DraftReviewFinding(
                title=f"Potential regression in {gt.symbol or gt.file}",
                category="bug",
                severity=Severity.HIGH,
                file=gt.file,
                start_line=gt.start_line,
                end_line=gt.end_line,
                symbol=gt.symbol,
                quoted_snippet=snippet,
                summary=f"Changed `{gt.symbol or gt.file}` alters guard/return logic.",
                expected_failure_mode="AssertionError on changed branch",
                needs_proof=True,
                confidence=0.85,
            )
        )
    if include_fabricated_noise:
        # Fabricated snippet that hallucination guard must drop across bug & clean cases.
        findings.append(
            DraftReviewFinding(
                title="Fabricated nonexistent issue",
                category="bug",
                severity=Severity.MEDIUM,
                file="nonexistent/ghost.py",
                start_line=999,
                end_line=1001,
                symbol="ghost_fn",
                quoted_snippet="totally fabricated line",
                summary="Hallucinated claim tested against hallucination guard.",
                needs_proof=False,
                confidence=0.4,
            )
        )
        # Clean commits also get wrong-line noise to verify line/snippet checking.
        if case.source == BenchCaseSource.CLEAN and case.head_texts:
            first_file = sorted(case.head_texts)[0]
            findings.append(
                DraftReviewFinding(
                    title="Fabricated snippet on clean file",
                    category="error_handling",
                    severity=Severity.LOW,
                    file=first_file,
                    start_line=1,
                    end_line=1,
                    quoted_snippet="raise RuntimeError('never actually in file')",
                    summary="Untrue claim on clean commit.",
                    confidence=0.5,
                )
            )

    draft = DraftReviewResponse(
        pr_summary=f"Offline scripted review for {case.case_id}",
        findings=tuple(findings),
    )
    proof_payload = json.dumps(
        {
            "test_code": ("def test_proveit_bench_repro() -> None:\n    assert True\n"),
            "exercised_symbol": (
                (case.ground_truth[0].symbol or "target_fn") if case.ground_truth else "target_fn"
            ),
            "expected_failure": "AssertionError",
            "explanation": "Reproduce behavioral delta between base and head.",
        }
    )
    fake = FakeLLM(
        [
            LLMResponse(
                content=draft.model_dump_json(),
                model="offline-fake",
                provider="fake",
                usage=TokenUsage(input_tokens=400, output_tokens=150, total_tokens=550),
            ),
            LLMResponse(
                content=proof_payload,
                model="offline-fake",
                provider="fake",
                usage=TokenUsage(input_tokens=200, output_tokens=90, total_tokens=290),
            ),
            LLMResponse(
                content=proof_payload,
                model="offline-fake",
                provider="fake",
                usage=TokenUsage(input_tokens=200, output_tokens=90, total_tokens=290),
            ),
        ]
    )
    return LLMClient(provider=fake, fast_model="offline-fake", strong_model="offline-fake")


def _outcome_from_findings(
    case: BenchCase,
    visible: Sequence[ReviewFinding],
    *,
    raw_count: int,
    discarded: int,
    tokens: int,
    cost: float,
    latency_ms: float,
    sample_snippet: str = "",
    tolerance_lines: int = 3,
) -> CaseOutcome:
    if case.source == BenchCaseSource.CLEAN:
        hit = False
        fps = len(visible)
        proven_hits = 0
        confirmed_hits = 0
    else:
        matched = [
            f
            for f in visible
            if finding_overlaps_ground_truth(
                f.file,
                f.start_line,
                f.end_line,
                case.ground_truth,
                tolerance_lines=tolerance_lines,
            )
        ]
        hit = len(matched) > 0
        fps = max(0, len(visible) - len(matched))
        proven_hits = sum(1 for f in matched if f.evidence_level == EvidenceLevel.PROVEN)
        confirmed_hits = sum(1 for f in matched if f.evidence_level == EvidenceLevel.CONFIRMED)

    return CaseOutcome(
        case_id=case.case_id,
        repo=case.repo,
        source=case.source,
        cutoff_split=case.cutoff_split,
        hit=hit,
        false_positives=fps,
        proven_hits=proven_hits,
        confirmed_hits=confirmed_hits,
        total_visible_findings=len(visible),
        raw_candidates_count=raw_count,
        discarded_hallucinations=discarded,
        tokens=tokens,
        cost_usd=cost,
        latency_ms=round(latency_ms, 2),
        proof_valid=case.proof_valid,
        sample_proof_snippet=sample_snippet,
        sample_finding_titles=tuple(f.title for f in visible[:3]),
    )


def _evaluate_case_bundle(
    case: BenchCase,
    *,
    run_ablations: bool,
    llm_factory: Callable[[BenchCase], LLMClient],
    sandbox: ReviewSandbox,
    config: ProveItConfig,
    prompts_dir: Path,
    tolerance_lines: int,
) -> tuple[dict[BenchAblationMode, CaseOutcome], int]:
    """Run all enabled ablation modes on ONE materialized git repo + CodeGraph per case."""
    results: dict[BenchAblationMode, CaseOutcome] = {}
    total_reqs = 0

    with tempfile.TemporaryDirectory(prefix="proveit-bench-") as tmp_dir:
        repo, base_sha, head_sha = _materialize_case_repo(case, Path(tmp_dir))
        head_graph: CodeGraph = build_code_graph_from_repo(repo, head_sha)

        if run_ablations:
            t0 = time.perf_counter()
            engine = ReviewFindingsEngine(
                repo=repo,
                llm_client=llm_factory(case),
                head_graph=head_graph,
                prompts_dir=prompts_dir,
                config=ReviewConfig(allowed_categories=config.categories),
            )
            prep = engine.prepare(base_ref=base_sha, head_ref=head_sha, pr_title=case.pr_title)
            prep_ms = (time.perf_counter() - t0) * 1000.0
            total_reqs += 1

            unfiltered_list: list[ReviewFinding] = list(prep.findings)
            for idx, d in enumerate(prep.discarded, start=1):
                dr = d.draft
                try:
                    cat = ReviewCategory(dr.category.strip().lower())
                except ValueError:
                    cat = ReviewCategory.BUG
                unfiltered_list.append(
                    ReviewFinding(
                        fingerprint=compute_finding_fingerprint(
                            file=dr.file,
                            category=cat,
                            symbol=dr.symbol,
                            quoted_snippet=dr.quoted_snippet,
                            title=dr.title,
                        ),
                        title=dr.title or f"raw-{idx}",
                        category=cat,
                        severity=dr.severity,
                        file=dr.file,
                        start_line=max(1, dr.start_line),
                        end_line=max(1, dr.end_line),
                        symbol=dr.symbol,
                        quoted_snippet=dr.quoted_snippet,
                        summary=d.reason,
                        evidence_level=EvidenceLevel.UNVERIFIED,
                    )
                )
            results[BenchAblationMode.LLM_UNFILTERED] = _outcome_from_findings(
                case,
                unfiltered_list,
                raw_count=prep.raw_candidates_count,
                discarded=0,
                tokens=prep.total_tokens,
                cost=prep.cost_usd,
                latency_ms=prep_ms,
                tolerance_lines=tolerance_lines,
            )

            t_pol = time.perf_counter()
            confirmed = apply_confirmations(
                findings=prep.findings,
                mapped_diagnostics=(),
                head_texts=case.head_texts,
                confirm_on_diff=config.static.confirm_on_diff,
                confirm_on_call_graph=config.static.confirm_on_call_graph,
            )
            policy = apply_review_policy(
                confirmed,
                min_evidence_level=config.min_evidence_level,
                max_inline_comments=config.max_inline_comments,
                unverified_policy=config.unverified,
            )
            guarded_visible = [*policy.inline_findings, *policy.summary_only_findings]
            guard_ms = prep_ms + (time.perf_counter() - t_pol) * 1000.0
            results[BenchAblationMode.GUARD_CONFIRMED] = _outcome_from_findings(
                case,
                guarded_visible,
                raw_count=prep.raw_candidates_count,
                discarded=len(prep.discarded),
                tokens=prep.total_tokens,
                cost=prep.cost_usd,
                latency_ms=guard_ms,
                tolerance_lines=tolerance_lines,
            )

        t_full = time.perf_counter()
        orch = ReviewOrchestrator(
            repo=repo,
            llm_client=llm_factory(case),
            sandbox=sandbox,
            config=config,
            head_graph=head_graph,
            prompts_dir=prompts_dir,
            use_worktrees=True,
        )
        artifact = orch.run(
            base_ref=base_sha,
            head_ref=head_sha,
            pr_title=case.pr_title,
            run_proofs=True,
            run_static=False,
        )
        full_ms = (time.perf_counter() - t_full) * 1000.0
        full_visible = [
            *artifact.policy.inline_findings,
            *artifact.policy.summary_only_findings,
        ]
        sample_snippet = (
            artifact.proof_batch.results[0].test_code if artifact.proof_batch.results else ""
        )
        total_reqs += max(1, artifact.proof_batch.proofs_attempted + 1)
        results[BenchAblationMode.FULL_PROOF] = _outcome_from_findings(
            case,
            full_visible,
            raw_count=len(artifact.findings) + len(artifact.discarded),
            discarded=len(artifact.discarded),
            tokens=artifact.total_tokens,
            cost=artifact.total_cost_usd,
            latency_ms=full_ms,
            sample_snippet=sample_snippet,
            tolerance_lines=tolerance_lines,
        )

    return results, total_reqs


def run_bench_suite(
    cases: Sequence[BenchCase],
    *,
    run_id: str,
    manifest_name: str,
    llm_factory: Callable[[BenchCase], LLMClient] | None = None,
    sandbox: ReviewSandbox | None = None,
    config: ProveItConfig | None = None,
    prompts_dir: Path | None = None,
    provider_label: str = "offline-scripted-pipeline",
    run_ablations: bool = True,
    tolerance_lines: int = 3,
    cutoff_date: str = "2025-03-01",
) -> BenchRunSummary:
    """Execute ProveBench across `cases` with optional review ablation ladder."""
    cfg = config or ProveItConfig()
    p_dir = prompts_dir or Path("prompts")
    sb: ReviewSandbox = sandbox or OfflineBenchSandbox()
    factory = llm_factory or build_offline_scripted_llm

    modes = (
        [
            (
                BenchAblationMode.LLM_UNFILTERED,
                "Raw candidate output without hallucination guard or confirmation policy",
            ),
            (
                BenchAblationMode.GUARD_CONFIRMED,
                "+ Hallucination guard + diff-hunk CONFIRMED policy",
            ),
            (
                BenchAblationMode.FULL_PROOF,
                "+ Differential pytest proof engine (sandboxed base vs head + 3x flake check)",
            ),
        ]
        if run_ablations
        else [
            (
                BenchAblationMode.FULL_PROOF,
                "Full differential review + proof pipeline",
            )
        ]
    )

    by_mode: dict[BenchAblationMode, list[CaseOutcome]] = {m: [] for m, _ in modes}
    total_requests = 0
    for case in cases:
        bundle, reqs = _evaluate_case_bundle(
            case,
            run_ablations=run_ablations,
            llm_factory=factory,
            sandbox=sb,
            config=cfg,
            prompts_dir=p_dir,
            tolerance_lines=tolerance_lines,
        )
        total_requests += reqs
        for m, _ in modes:
            by_mode[m].append(bundle[m])

    ablation_steps: list[BenchAblationStep] = []
    for mode, desc in modes:
        sm = compute_split_metrics(by_mode[mode])
        ablation_steps.append(
            BenchAblationStep(
                name=mode.value,
                description=desc,
                recall=sm.recall,
                fp_per_clean_pr=sm.fp_per_clean_pr,
                proven_rate=sm.proven_rate,
                hallucination_discard_rate=sm.hallucination_discard_rate,
                mean_cost_usd=sm.mean_cost_usd,
                mean_latency_ms=sm.mean_latency_ms,
            )
        )

    final_outcomes = by_mode[modes[-1][0]]
    return build_bench_summary(
        run_id=run_id,
        manifest_name=manifest_name,
        ablation_name=modes[-1][0].value,
        provider_label=provider_label,
        outcomes=final_outcomes,
        tolerance_lines=tolerance_lines,
        cutoff_date=cutoff_date,
        total_requests=total_requests,
        ablations=ablation_steps,
    )


def save_bench_run(summary: BenchRunSummary, out_dir: Path) -> tuple[Path, Path]:
    """Write `metrics.json` and `report.md` into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "metrics.json"
    md_path = out_dir / "report.md"
    json_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_bench_markdown(summary), encoding="utf-8")
    return json_path, md_path


def load_bench_run(path: Path) -> BenchRunSummary:
    """Load `BenchRunSummary` from a run directory or `metrics.json` path."""
    target = path / "metrics.json" if path.is_dir() else path
    return BenchRunSummary.model_validate_json(target.read_text(encoding="utf-8"))
