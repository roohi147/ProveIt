"""Unit and E2E tests for Phase 10 Proof Engine."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from proveit.core import EvidenceLevel
from proveit.git import GitRepo
from proveit.llm import FakeLLM, LLMClient, LLMResponse, TokenUsage
from proveit.proof import (
    DraftProofTest,
    ProofClassification,
    ProofConfig,
    ProofEngine,
    classify_differential_proof,
    discover_repo_packages,
    run_ast_precheck,
)
from proveit.review import ReviewCategory, ReviewFinding, Severity
from proveit.sandbox import SandboxResult, parse_junit_xml


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _junit_result(
    *,
    exit_code: int,
    xml: str | None = None,
    timed_out: bool = False,
    oom_killed: bool = False,
) -> SandboxResult:
    report = parse_junit_xml(xml) if xml is not None else None
    return SandboxResult(
        exit_code=exit_code,
        stdout="",
        stderr="",
        timed_out=timed_out,
        oom_killed=oom_killed,
        junit_report=report,
    )


def _xml_pass(name: str = "test_case") -> str:
    return (
        f'<testsuite tests="1" failures="0" errors="0" skipped="0" time="0.01">'
        f'<testcase classname="t" name="{name}" time="0.01"/></testsuite>'
    )


def _xml_fail(exc_type: str, msg: str = "boom", name: str = "test_case") -> str:
    return (
        f'<testsuite tests="1" failures="1" errors="0" skipped="0" time="0.01">'
        f'<testcase classname="t" name="{name}" time="0.01">'
        f'<failure type="{exc_type}" message="{msg}">{exc_type}: {msg}</failure>'
        f"</testcase></testsuite>"
    )


def _xml_error(exc_type: str = "ImportError", msg: str = "cannot import") -> str:
    return (
        f'<testsuite tests="1" failures="0" errors="1" skipped="0" time="0.01">'
        f'<testcase classname="t" name="collection" time="0.01">'
        f'<error type="{exc_type}" message="{msg}">{exc_type}: {msg}</error>'
        f"</testcase></testsuite>"
    )


def test_ast_precheck_blocks_unsafe_imports_calls_and_paths() -> None:
    ok = run_ast_precheck(
        "import math\nimport pytest\nfrom billing.calc import split_total\n\n"
        "def test_ok():\n    assert math.isfinite(split_total(10.0, 2))\n",
        repo_packages=("billing",),
    )
    assert ok.ok is True
    assert "test_ok" in ok.test_functions
    assert discover_repo_packages(["src/billing/calc.py", "helper.py"]) == ("billing", "helper")

    # Empty & syntax error
    assert run_ast_precheck("   ").ok is False
    syn = run_ast_precheck("def test_bad(:\n    pass\n")
    assert syn.ok is False and any(e.startswith("syntax_error:") for e in syn.errors)

    # Disallowed network/subprocess stdlib + 3p + relative import + eval + paths outside /tmp
    bad = run_ast_precheck(
        "import socket\n"
        "import subprocess\n"
        "import requests\n"
        "from . import helper\n"
        "def helper():\n"
        "    eval('1+1')\n"
        "    open('/etc/passwd')\n"
        "    open('../secret.txt')\n",
        repo_packages=("billing",),
    )
    assert bad.ok is False
    errs = set(bad.errors)
    assert "disallowed_import:socket" in errs
    assert "disallowed_import:subprocess" in errs
    assert "disallowed_import:requests" in errs
    assert "disallowed_relative_import" in errs
    assert "disallowed_builtin_call:eval" in errs
    assert "disallowed_path_outside_tmp:/etc/passwd" in errs
    assert "disallowed_path_outside_tmp:../secret.txt" in errs
    assert "missing_test_function:no def test_* found" in errs

    # Tmp paths & declared test deps are allowed.
    tmp_ok = run_ast_precheck(
        "import httpx\nimport pytest\nfrom pathlib import Path\n\n"
        "def test_tmp():\n    p = Path('/tmp/out.txt')\n    assert p.name == 'out.txt'\n",
        declared_test_deps=("httpx",),
    )
    assert tmp_ok.ok is True


def test_deterministic_classifier_covers_all_n4_outcomes() -> None:
    pass_res = _junit_result(exit_code=0, xml=_xml_pass())
    fail_zdiv = _junit_result(exit_code=1, xml=_xml_fail("ZeroDivisionError", "division by zero"))
    fail_assert = _junit_result(exit_code=1, xml=_xml_fail("AssertionError", "expected 5.0"))
    fail_import = _junit_result(exit_code=1, xml=_xml_fail("ImportError", "no module named foo"))
    err_fixture = _junit_result(exit_code=2, xml=_xml_error("FixtureLookupError", "missing fx"))
    zero_coll = _junit_result(
        exit_code=2, xml='<testsuite tests="0" failures="0" errors="0" skipped="0"/>'
    )
    timeout_res = _junit_result(exit_code=137, timed_out=True)
    oom_res = _junit_result(exit_code=137, oom_killed=True)

    # 1. PROVEN_REGRESSION (passes on base, fails on head 3x with ZeroDivisionError)
    cls, _, _, f_ok, f_tot = classify_differential_proof(
        head_result=fail_zdiv,
        base_result=pass_res,
        expected_failure="ZeroDivisionError",
        is_new_code=False,
        flake_results=(fail_zdiv, fail_zdiv),
        expected_flake_runs=3,
    )
    assert cls == ProofClassification.PROVEN_REGRESSION
    assert (f_ok, f_tot) == (3, 3)

    # 2. PROVEN_DEFECT (new code, no base run, fails 3x with AssertionError)
    cls, _, _, f_ok, f_tot = classify_differential_proof(
        head_result=fail_assert,
        base_result=None,
        expected_failure="contract assertion violated",
        is_new_code=True,
        flake_results=(fail_assert, fail_assert),
        expected_flake_runs=3,
    )
    assert cls == ProofClassification.PROVEN_DEFECT
    assert (f_ok, f_tot) == (3, 3)

    # 3. NOT_PROOF_NO_FAILURE
    assert (
        classify_differential_proof(
            head_result=pass_res,
            base_result=pass_res,
            expected_failure="ZeroDivisionError",
            is_new_code=False,
        )[0]
        == ProofClassification.NOT_PROOF_NO_FAILURE
    )

    # 4. NOT_PROOF_WRONG_FAILURE (expected ValueError, got ZeroDivisionError)
    assert (
        classify_differential_proof(
            head_result=fail_zdiv,
            base_result=pass_res,
            expected_failure="ValueError",
            is_new_code=False,
        )[0]
        == ProofClassification.NOT_PROOF_WRONG_FAILURE
    )

    # 5. NOT_PROOF_BROKEN_TEST (ImportError / FixtureLookupError / missing JUnit / zero collected)
    for broken in (fail_import, err_fixture, zero_coll, _junit_result(exit_code=2, xml=None)):
        assert (
            classify_differential_proof(
                head_result=broken,
                base_result=pass_res,
                expected_failure="ZeroDivisionError",
                is_new_code=False,
            )[0]
            == ProofClassification.NOT_PROOF_BROKEN_TEST
        )

    # 6. NOT_PROOF_ALREADY_FAILING_ON_BASE
    assert (
        classify_differential_proof(
            head_result=fail_zdiv,
            base_result=fail_zdiv,
            expected_failure="ZeroDivisionError",
            is_new_code=False,
        )[0]
        == ProofClassification.NOT_PROOF_ALREADY_FAILING_ON_BASE
    )

    # 7. NOT_PROOF_FLAKY (2/3 fail, 1 passes)
    cls, _, _, f_ok, f_tot = classify_differential_proof(
        head_result=fail_zdiv,
        base_result=pass_res,
        expected_failure="ZeroDivisionError",
        is_new_code=False,
        flake_results=(pass_res, fail_zdiv),
        expected_flake_runs=3,
    )
    assert cls == ProofClassification.NOT_PROOF_FLAKY
    assert (f_ok, f_tot) == (2, 3)

    # 8. NOT_PROOF_SANDBOX_ERROR (timeout / OOM on head or base)
    for bad_sb in (timeout_res, oom_res):
        assert (
            classify_differential_proof(
                head_result=bad_sb,
                base_result=pass_res,
                expected_failure="ZeroDivisionError",
                is_new_code=False,
            )[0]
            == ProofClassification.NOT_PROOF_SANDBOX_ERROR
        )
    assert (
        classify_differential_proof(
            head_result=fail_zdiv,
            base_result=timeout_res,
            expected_failure="ZeroDivisionError",
            is_new_code=False,
        )[0]
        == ProofClassification.NOT_PROOF_SANDBOX_ERROR
    )


class _ScriptedWorktreeSandbox:
    """`PytestSandbox` test double inspecting mounted worktrees without host execution."""

    def __init__(
        self, behaviors: Sequence[SandboxResult] = (), *, check_worktree: bool = True
    ) -> None:
        self.behaviors = list(behaviors)
        self.calls: list[tuple[Path, Mapping[str, str]]] = []
        self.check_worktree = check_worktree

    def run_pytest(
        self,
        repo_dir: Path,
        *,
        test_files: Mapping[str, str] | None = None,
        pytest_args: Sequence[str] = (),
        image: str | None = None,
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        self.calls.append((repo_dir, dict(test_files or {})))
        if self.behaviors:
            return self.behaviors.pop(0)
        # Differential inspection of mounted worktree files (never executing repo code on host).
        calc_text = (repo_dir / "calc.py").read_text(encoding="utf-8")
        if "if count <= 0:" in calc_text:
            return _junit_result(exit_code=0, xml=_xml_pass())
        return _junit_result(exit_code=1, xml=_xml_fail("ZeroDivisionError", "division by zero"))


def _make_git_pr(tmp_path: Path) -> tuple[GitRepo, str, str]:
    rdir = tmp_path / "repo"
    rdir.mkdir()
    _git(rdir, "init", "-b", "main")
    _git(rdir, "config", "user.name", "T")
    _git(rdir, "config", "user.email", "t@e.com")
    (rdir / "calc.py").write_text(
        "def split_total(total: float, count: int) -> float:\n"
        "    if count <= 0:\n"
        "        raise ValueError('bad')\n"
        "    return total / count\n",
        encoding="utf-8",
    )
    (rdir / "test_calc.py").write_text(
        "from calc import split_total\n\n"
        "def test_ok() -> None:\n"
        "    assert split_total(4, 2) == 2\n",
        encoding="utf-8",
    )
    _git(rdir, "add", ".")
    _git(rdir, "commit", "-m", "base")
    repo = GitRepo(rdir)
    base_sha = repo.head_sha()

    (rdir / "calc.py").write_text(
        "def split_total(total: float, count: int) -> float:\n"
        "    return total / count\n\n"
        "def new_buggy(items: list[int]) -> int:\n"
        "    return items[0]\n",
        encoding="utf-8",
    )
    _git(rdir, "add", "calc.py")
    _git(rdir, "commit", "-m", "head")
    head_sha = repo.head_sha()
    return repo, base_sha, head_sha


def test_proof_engine_e2e_planted_regression_new_defect_and_clean(tmp_path: Path) -> None:
    repo, base_sha, head_sha = _make_git_pr(tmp_path)

    regression_finding = ReviewFinding(
        fingerprint="fp_reg_split_total",
        title="ZeroDivisionError in split_total",
        category=ReviewCategory.BUG,
        severity=Severity.HIGH,
        file="calc.py",
        start_line=1,
        end_line=2,
        symbol="split_total",
        quoted_snippet="return total / count",
        summary="Removed positive count check.",
        expected_failure_mode="ZeroDivisionError",
        needs_proof=True,
    )
    new_defect_finding = ReviewFinding(
        fingerprint="fp_new_buggy",
        title="IndexError on empty list in new_buggy",
        category=ReviewCategory.BUG,
        severity=Severity.HIGH,
        file="calc.py",
        start_line=4,
        end_line=5,
        symbol="new_buggy",
        quoted_snippet="return items[0]",
        summary="Crashes on empty input.",
        expected_failure_mode="IndexError",
        needs_proof=True,
    )

    draft_reg = DraftProofTest(
        test_code=(
            "import pytest\nfrom calc import split_total\n\n"
            "def test_proveit_reg() -> None:\n"
            "    with pytest.raises(ValueError):\n"
            "        split_total(10.0, 0)\n"
        ),
        exercised_symbol="split_total",
        expected_failure="ZeroDivisionError",
    )
    draft_new = DraftProofTest(
        test_code=(
            "from calc import new_buggy\n\n"
            "def test_proveit_new() -> None:\n"
            "    assert new_buggy([]) == 0\n"
        ),
        exercised_symbol="new_buggy",
        expected_failure="IndexError",
    )

    sandbox = _ScriptedWorktreeSandbox(
        [
            # Regression: head (fails ZeroDivisionError), base (passes), + 2 flake head runs
            _junit_result(exit_code=1, xml=_xml_fail("ZeroDivisionError", "div by 0")),
            _junit_result(exit_code=0, xml=_xml_pass()),
            _junit_result(exit_code=1, xml=_xml_fail("ZeroDivisionError", "div by 0")),
            _junit_result(exit_code=1, xml=_xml_fail("ZeroDivisionError", "div by 0")),
            # New defect: head (fails IndexError), + 2 flake head runs (no base run!)
            _junit_result(exit_code=1, xml=_xml_fail("IndexError", "list index")),
            _junit_result(exit_code=1, xml=_xml_fail("IndexError", "list index")),
            _junit_result(exit_code=1, xml=_xml_fail("IndexError", "list index")),
        ]
    )
    fake_llm = FakeLLM(
        [
            LLMResponse(
                content=draft_reg.model_dump_json(), model="gemini-2.5-flash", provider="fake"
            ),
            LLMResponse(
                content=draft_new.model_dump_json(), model="gemini-2.5-flash", provider="fake"
            ),
        ]
    )
    client = LLMClient(
        provider=fake_llm,
        fast_model="gemini-2.5-flash-lite",
        strong_model="gemini-2.5-flash",
    )
    engine = ProofEngine(repo=repo, llm_client=client, sandbox=sandbox)
    batch = engine.prove_findings(
        [regression_finding, new_defect_finding],
        base_sha=base_sha,
        head_sha=head_sha,
    )

    assert batch.proofs_attempted == 2
    assert batch.proven_count == 2
    assert batch.total_flake_checks == 4
    assert batch.results[0].classification == ProofClassification.PROVEN_REGRESSION
    assert batch.results[0].evidence_level == EvidenceLevel.PROVEN
    assert "whether this behavior change was intended" in batch.results[0].honest_note
    assert batch.results[0].repro_command == "pytest -q test_proveit_fp_reg_split_total.py"

    assert batch.results[1].classification == ProofClassification.PROVEN_DEFECT
    assert batch.results[1].is_new_code is True
    assert batch.results[1].base_outcome is None
    assert all(f.evidence_level == EvidenceLevel.PROVEN for f in batch.updated_findings)

    # Clean PR scenario (test passes cleanly on head -> 0 proven)
    clean_sandbox = _ScriptedWorktreeSandbox([_junit_result(exit_code=0, xml=_xml_pass())])
    clean_engine = ProofEngine(
        repo=repo,
        llm_client=LLMClient(
            provider=FakeLLM(
                [
                    LLMResponse(
                        content=draft_reg.model_dump_json(),
                        model="gemini-2.5-flash",
                        provider="fake",
                    )
                ]
            ),
            fast_model="gemini-2.5-flash-lite",
            strong_model="gemini-2.5-flash",
        ),
        sandbox=clean_sandbox,
    )
    clean_batch = clean_engine.prove_findings(
        [regression_finding], base_sha=base_sha, head_sha=head_sha
    )
    assert clean_batch.proven_count == 0
    assert clean_batch.results[0].classification == ProofClassification.NOT_PROOF_NO_FAILURE
    assert clean_batch.updated_findings[0].evidence_level == EvidenceLevel.UNVERIFIED


def test_proof_engine_repair_loop_and_budget_stops(tmp_path: Path) -> None:
    repo, base_sha, head_sha = _make_git_pr(tmp_path)
    finding = ReviewFinding(
        fingerprint="fp_repair",
        title="Regression in split_total",
        category=ReviewCategory.BUG,
        severity=Severity.HIGH,
        file="calc.py",
        start_line=1,
        end_line=2,
        symbol="split_total",
        quoted_snippet="return total / count",
        summary="bug",
        expected_failure_mode="ZeroDivisionError",
        needs_proof=True,
    )

    bad_ast = DraftProofTest(
        test_code="import socket\ndef test_a():\n    pass\n",
        exercised_symbol="split_total",
        expected_failure="ZeroDivisionError",
    )
    broken_sandbox = DraftProofTest(
        test_code="from calc import wrong_name\ndef test_a():\n    wrong_name()\n",
        exercised_symbol="split_total",
        expected_failure="ZeroDivisionError",
    )
    fixed_test = DraftProofTest(
        test_code="from calc import split_total\ndef test_a():\n    split_total(1.0, 0)\n",
        exercised_symbol="split_total",
        expected_failure="ZeroDivisionError",
    )

    sandbox = _ScriptedWorktreeSandbox(
        [
            # Attempt 2 (after AST failure skipped sandbox): broken ImportError on head
            _junit_result(exit_code=2, xml=_xml_error("ImportError", "cannot import wrong_name")),
            # Attempt 3 (repaired!): head fails ZeroDivisionError, base passes, 2 flake runs fail
            _junit_result(exit_code=1, xml=_xml_fail("ZeroDivisionError", "div0")),
            _junit_result(exit_code=0, xml=_xml_pass()),
            _junit_result(exit_code=1, xml=_xml_fail("ZeroDivisionError", "div0")),
            _junit_result(exit_code=1, xml=_xml_fail("ZeroDivisionError", "div0")),
        ]
    )
    fake_llm = FakeLLM(
        [
            LLMResponse(
                content=bad_ast.model_dump_json(), model="gemini-2.5-flash", provider="fake"
            ),
            LLMResponse(
                content=broken_sandbox.model_dump_json(), model="gemini-2.5-flash", provider="fake"
            ),
            LLMResponse(
                content=fixed_test.model_dump_json(), model="gemini-2.5-flash", provider="fake"
            ),
        ]
    )
    engine = ProofEngine(
        repo=repo,
        llm_client=LLMClient(
            provider=fake_llm,
            fast_model="gemini-2.5-flash-lite",
            strong_model="gemini-2.5-flash",
        ),
        sandbox=sandbox,
    )
    batch = engine.prove_findings([finding], base_sha=base_sha, head_sha=head_sha)
    assert batch.proven_count == 1
    assert batch.results[0].repair_attempts == 2
    assert batch.results[0].classification == ProofClassification.PROVEN_REGRESSION

    # Budget stops cleanly on max_proofs_per_pr and max_usd_per_pr.
    f1 = finding
    f2 = finding.model_copy(update={"fingerprint": "fp_second"})
    budget_engine = ProofEngine(
        repo=repo,
        llm_client=LLMClient(
            provider=FakeLLM(
                [
                    LLMResponse(
                        content=fixed_test.model_dump_json(),
                        model="gemini-2.5-flash",
                        provider="fake",
                    )
                ]
            ),
            fast_model="gemini-2.5-flash-lite",
            strong_model="gemini-2.5-flash",
        ),
        sandbox=_ScriptedWorktreeSandbox([_junit_result(exit_code=0, xml=_xml_pass())]),
        config=ProofConfig(max_proofs_per_pr=1, use_worktrees=False),
    )
    limited = budget_engine.prove_findings([f1, f2], base_sha=base_sha, head_sha=head_sha)
    assert limited.proofs_attempted == 1
    assert limited.stopped_reason == "max_proofs_per_pr=1 reached"
    assert limited.results[-1].classification == ProofClassification.NOT_PROOF_BUDGET_EXCEEDED

    usd_engine = ProofEngine(
        repo=repo,
        llm_client=LLMClient(
            provider=FakeLLM(
                [
                    LLMResponse(
                        content=fixed_test.model_dump_json(),
                        model="gemini-2.5-flash",
                        provider="fake",
                        usage=TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150),
                        cost_usd=0.05,
                    )
                ]
            ),
            fast_model="gemini-2.5-flash-lite",
            strong_model="gemini-2.5-flash",
        ),
        sandbox=_ScriptedWorktreeSandbox([_junit_result(exit_code=0, xml=_xml_pass())]),
        config=ProofConfig(max_proofs_per_pr=5, max_usd_per_pr=0.01, use_worktrees=False),
    )
    usd_limited = usd_engine.prove_findings([f1, f2], base_sha=base_sha, head_sha=head_sha)
    assert usd_limited.stopped_reason == "max_usd_per_pr=$0.0100 reached"
    assert usd_limited.results[-1].classification == ProofClassification.NOT_PROOF_BUDGET_EXCEEDED
