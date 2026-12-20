"""Tests for Phase 11: config validation, static runners, policy, renderers/goldens, SARIF, CLI."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pytest import MonkeyPatch
from typer.testing import CliRunner

from proveit.cli.app import app
from proveit.codegraph.models import BlastRadiusReport
from proveit.core import (
    EvidenceLevel,
    ProveItConfig,
    ReviewOrchestrator,
    ReviewVerdict,
    UnverifiedPolicy,
    apply_review_policy,
    config_json_schema,
    validate_config_yaml,
)
from proveit.git import DiffHunk, DiffLine, DiffLineKind, FileDiff, GitRepo
from proveit.git.models import ChangeKind
from proveit.llm import FakeLLM, LLMClient, LLMResponse
from proveit.proof import DraftProofTest, ProofBatchResult, ProofClassification, ProofResult
from proveit.render import (
    SARIF_SCHEMA_URI,
    SARIF_VERSION,
    ReviewArtifact,
    render_inline_comments,
    render_review_json,
    render_review_markdown,
    render_review_sarif,
)
from proveit.review import (
    DraftReviewFinding,
    DraftReviewResponse,
    ReviewCategory,
    ReviewFinding,
    Severity,
)
from proveit.sandbox import SandboxResult, parse_junit_xml
from proveit.static import (
    StaticRunResult,
    StaticTool,
    apply_confirmations,
    parse_mypy_json,
    parse_ruff_json,
    run_static_checks,
)

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "golden"


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_config_schema_defaults_and_line_numbered_validation(tmp_path: Path) -> None:
    default_res = validate_config_yaml("")
    assert default_res.valid is True
    assert default_res.config == ProveItConfig()
    assert default_res.config.provider == "gemini"
    assert default_res.config.min_evidence_level == EvidenceLevel.CONFIRMED
    assert default_res.config.max_inline_comments == 7
    assert default_res.config.budget.max_proofs_per_pr == 5

    schema = config_json_schema()
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert "min_evidence_level" in schema["properties"]
    assert "max_inline_comments" in schema["properties"]

    bad_yaml = (
        "provider: ollama\n"
        "local_only: true\n"
        "budget:\n"
        "  max_proofs_per_pr: 3\n"
        "  max_usd_per_pr: -5.0\n"
        "max_inline_comments: 999\n"
        "unknown_typo_key: 123\n"
    )
    err_res = validate_config_yaml(bad_yaml)
    assert err_res.valid is False
    lines_by_path = {issue.path: issue.line for issue in err_res.issues}
    assert lines_by_path["budget.max_usd_per_pr"] == 5
    assert lines_by_path["max_inline_comments"] == 6
    assert lines_by_path["unknown_typo_key"] == 7

    syntax_err = validate_config_yaml("provider: gemini\nbad: : invalid\n")
    assert syntax_err.valid is False
    assert syntax_err.issues[0].line == 2

    cfg_path = tmp_path / ".proveit.yml"
    cfg_path.write_text("provider: ollama\nlocal_only: true\n", encoding="utf-8")
    runner = CliRunner()
    ok_cli = runner.invoke(app, ["config", "validate", str(cfg_path)])
    assert ok_cli.exit_code == 0
    assert "Valid configuration" in ok_cli.stdout

    cfg_path.write_text(bad_yaml, encoding="utf-8")
    bad_cli = runner.invoke(app, ["config", "validate", str(cfg_path)])
    assert bad_cli.exit_code == 1
    assert "Line 5: budget.max_usd_per_pr" in bad_cli.stderr

    schema_cli = runner.invoke(app, ["config", "validate", "--schema"])
    assert schema_cli.exit_code == 0
    parsed_schema = json.loads(schema_cli.stdout)
    assert parsed_schema["title"] == "ProveIt Configuration (.proveit.yml)"


class _StaticFakeSandbox:
    """Test double implementing `ReviewSandbox` for ruff/mypy/pytest."""

    def __init__(
        self, *, ruff_json: str, mypy_ndjson: str, pytest_results: list[SandboxResult] | None = None
    ) -> None:
        self.ruff_json = ruff_json
        self.mypy_ndjson = mypy_ndjson
        self.pytest_results = list(pytest_results or [])
        self.commands: list[list[str]] = []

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
        cmd_list = list(command)
        self.commands.append(cmd_list)
        if cmd_list[0] == "ruff":
            return SandboxResult(exit_code=1, stdout=self.ruff_json, stderr="")
        if cmd_list[0] == "mypy":
            return SandboxResult(exit_code=1, stdout=self.mypy_ndjson, stderr="")
        return SandboxResult(exit_code=0, stdout="", stderr="")

    def run_pytest(
        self,
        repo_dir: Path,
        *,
        test_files: Mapping[str, str] | None = None,
        pytest_args: Sequence[str] = (),
        image: str | None = None,
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        return self.pytest_results.pop(0)


def test_static_parsing_diff_mapping_and_n5_confirmation() -> None:
    ruff_out = json.dumps(
        [
            {
                "code": "B006",
                "message": "Do not use mutable data structures for argument defaults",
                "filename": "/repo/app.py",
                "location": {"row": 12, "column": 15},
                "end_location": {"row": 12, "column": 17},
            },
            {
                "code": "F401",
                "message": "`os` imported but unused",
                "filename": "/repo/app.py",
                "location": {"row": 1, "column": 8},
                "end_location": {"row": 1, "column": 10},
            },
        ]
    )
    mypy_out = (
        '{"file": "app.py", "line": 16, "column": 5, "severity": "error", '
        '"message": "Incompatible return value type", "code": "return-value"}\n'
    )
    assert len(parse_ruff_json(ruff_out)) == 2
    assert len(parse_mypy_json(mypy_out)) == 1

    diff = FileDiff(
        old_path="app.py",
        new_path="app.py",
        change_kind=ChangeKind.MODIFIED,
        hunks=(
            DiffHunk(
                old_start=10,
                old_length=3,
                new_start=10,
                new_length=8,
                lines=(
                    DiffLine(
                        kind=DiffLineKind.ADDED, old_line=None, new_line=12, text="def f(x=[]):"
                    ),
                    DiffLine(
                        kind=DiffLineKind.ADDED, old_line=None, new_line=16, text="    return x"
                    ),
                ),
            ),
        ),
    )

    sandbox = _StaticFakeSandbox(ruff_json=ruff_out, mypy_ndjson=mypy_out)
    res = run_static_checks(repo_dir=Path("."), diffs=[diff], sandbox=sandbox)
    assert res.ruff_executed and res.mypy_executed
    # Row 1 (`F401`) outside hunk 10..17 must be excluded cleanly by diff mapping.
    assert [(d.tool, d.code, d.start_line) for d in res.mapped_diagnostics] == [
        (StaticTool.RUFF, "B006", 12),
        (StaticTool.MYPY, "return-value", 16),
    ]

    llm_finding = ReviewFinding(
        fingerprint="fp_b006",
        title="Mutable default argument",
        category=ReviewCategory.BUG,
        severity=Severity.MEDIUM,
        file="app.py",
        start_line=12,
        end_line=12,
        quoted_snippet="def f(x=[]):",
        summary="Shared mutable list default across calls.",
        in_diff_hunk=True,
    )
    confirmed = apply_confirmations(
        findings=[llm_finding],
        mapped_diagnostics=res.mapped_diagnostics,
        head_texts={"app.py": "\n" * 11 + "def f(x=[]):\n    return []\n\n\n    return x\n"},
    )
    assert confirmed[0].evidence_level == EvidenceLevel.CONFIRMED
    assert "ruff:B006" in confirmed[0].confirmation_reasons
    # Unmatched mypy error on line 16 emitted as standalone CONFIRMED static finding.
    assert len(confirmed) == 2
    assert confirmed[1].evidence_level == EvidenceLevel.CONFIRMED
    assert confirmed[1].static_rule_id == "mypy:return-value"

    # Malformed parser inputs and timeout handling in run_static_checks
    assert parse_ruff_json("not json") == []
    assert parse_mypy_json("not json\n{}\n") == []

    class _TimeoutSandbox(_StaticFakeSandbox):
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
            return SandboxResult(exit_code=137, stdout="", stderr="timed out", timed_out=True)

    timed = run_static_checks(
        repo_dir=Path("."),
        diffs=[diff],
        sandbox=_TimeoutSandbox(ruff_json="", mypy_ndjson=""),
    )
    assert len(timed.errors) == 2


def test_policy_engine_limits_and_verdict() -> None:
    findings = [
        ReviewFinding(
            fingerprint="fp_unv",
            title="Speculative issue",
            category=ReviewCategory.PERFORMANCE,
            severity=Severity.LOW,
            file="a.py",
            start_line=3,
            end_line=3,
            quoted_snippet="x",
            summary="low",
            evidence_level=EvidenceLevel.UNVERIFIED,
            rank_score=12.0,
        ),
        ReviewFinding(
            fingerprint="fp_conf",
            title="Type error",
            category=ReviewCategory.BUG,
            severity=Severity.HIGH,
            file="a.py",
            start_line=2,
            end_line=2,
            quoted_snippet="y",
            summary="high",
            evidence_level=EvidenceLevel.CONFIRMED,
            rank_score=40.0,
        ),
        ReviewFinding(
            fingerprint="fp_prov",
            title="Zero division regression",
            category=ReviewCategory.BUG,
            severity=Severity.HIGH,
            file="a.py",
            start_line=1,
            end_line=1,
            quoted_snippet="z",
            summary="proven",
            evidence_level=EvidenceLevel.PROVEN,
            rank_score=35.0,
        ),
    ]
    dec = apply_review_policy(
        findings,
        min_evidence_level=EvidenceLevel.CONFIRMED,
        max_inline_comments=1,
        unverified_policy=UnverifiedPolicy.COLLAPSE,
    )
    assert dec.verdict == ReviewVerdict.ACTION_REQUIRED
    assert [f.fingerprint for f in dec.inline_findings] == ["fp_prov"]
    assert [f.fingerprint for f in dec.summary_only_findings] == ["fp_conf"]
    assert [f.fingerprint for f in dec.collapsed_unverified] == ["fp_unv"]

    dropped = apply_review_policy(
        [findings[0]],
        min_evidence_level=EvidenceLevel.CONFIRMED,
        unverified_policy=UnverifiedPolicy.DROP,
    )
    assert dropped.verdict == ReviewVerdict.CLEAN
    assert dropped.collapsed_unverified == ()
    assert dropped.dropped_unverified_count == 1


def _sample_review_artifact() -> ReviewArtifact:
    proven_f = ReviewFinding(
        fingerprint="fp_001_proven",
        title="ZeroDivisionError when count == 0",
        category=ReviewCategory.BUG,
        severity=Severity.HIGH,
        file="calc.py",
        start_line=2,
        end_line=3,
        symbol="split_total",
        quoted_snippet="return total / count",
        summary="Removed positive count check causes ZeroDivisionError when count == 0.",
        suggested_fix=(
            "    if count <= 0:\n"
            "        raise ValueError('count must be positive')\n"
            "    return total / count"
        ),
        expected_failure_mode="ZeroDivisionError",
        needs_proof=True,
        confidence=0.95,
        evidence_level=EvidenceLevel.PROVEN,
        in_diff_hunk=True,
        blast_radius_callers=1,
        blast_radius_tests=1,
        rank_score=48.75,
        prompt_version="review_candidates.v1",
        confirmation_reasons=("call_graph:1 caller(s), 1 test(s)",),
    )
    confirmed_f = ReviewFinding(
        fingerprint="fp_002_static",
        title="mypy return-value: Incompatible return type",
        category=ReviewCategory.BUG,
        severity=Severity.MEDIUM,
        file="calc.py",
        start_line=10,
        end_line=10,
        quoted_snippet="return 'bad'",
        summary="Incompatible return value type (got str, expected float).",
        needs_proof=False,
        confidence=1.0,
        evidence_level=EvidenceLevel.CONFIRMED,
        in_diff_hunk=True,
        rank_score=35.0,
        confirmation_reasons=("mypy:return-value",),
        static_rule_id="mypy:return-value",
    )
    unv_f = ReviewFinding(
        fingerprint="fp_003_unv",
        title="Consider validating NaN inputs",
        category=ReviewCategory.ERROR_HANDLING,
        severity=Severity.LOW,
        file="calc.py",
        start_line=5,
        end_line=6,
        quoted_snippet="return total / count",
        summary="NaN propagates silently without explicit math.isfinite check.",
        needs_proof=False,
        confidence=0.5,
        evidence_level=EvidenceLevel.UNVERIFIED,
        rank_score=12.5,
        prompt_version="review_candidates.v1",
    )

    proof_res = ProofResult(
        finding_fingerprint="fp_001_proven",
        classification=ProofClassification.PROVEN_REGRESSION,
        evidence_level=EvidenceLevel.PROVEN,
        is_new_code=False,
        test_filename="test_proveit_fp_001_proven.py",
        test_code=(
            "import pytest\nfrom calc import split_total\n\n\n"
            "def test_reg():\n    split_total(10.0, 0)\n"
        ),
        exercised_symbol="split_total",
        expected_failure="ZeroDivisionError",
        flake_runs_passed=3,
        flake_runs_total=3,
        repro_command="pytest -q test_proveit_fp_001_proven.py",
        honest_note="Observed behavior changed between base and head: confirm whether intended.",
        prompt_version="proof_synthesize.v1",
    )

    findings = (proven_f, confirmed_f, unv_f)
    policy = apply_review_policy(findings)
    return ReviewArtifact(
        proveit_version="0.1.0",
        base_sha="base1234567890abcdef",
        head_sha="head9876543210fedcba",
        merge_base_sha="base1234567890abcdef",
        pr_summary="Removed count validation in split_total.",
        diffs=(FileDiff(old_path="calc.py", new_path="calc.py", change_kind=ChangeKind.MODIFIED),),
        blast_radius=BlastRadiusReport(
            impacted_symbols=(), caller_edges=(), related_tests=("test_calc.py",)
        ),
        findings=findings,
        proof_batch=ProofBatchResult(
            results=(proof_res,), updated_findings=findings, proofs_attempted=1, proven_count=1
        ),
        static_result=StaticRunResult(ruff_executed=True, mypy_executed=True),
        policy=policy,
        prompt_version="review_candidates.v1",
        total_tokens=420,
        total_cost_usd=0.0,
        total_latency_ms=125.5,
    )


def test_renderers_match_golden_files_and_valid_sarif() -> None:
    artifact = _sample_review_artifact()
    md = render_review_markdown(artifact, include_inline_section=True)
    inlines = render_inline_comments(artifact)
    js = render_review_json(artifact)
    sarif_str = render_review_sarif(artifact)

    assert md == (GOLDEN_DIR / "review_summary.md").read_text(encoding="utf-8").strip()
    assert (
        inlines[0].body_markdown
        == (GOLDEN_DIR / "review_inline.md").read_text(encoding="utf-8").strip()
    )
    assert js == (GOLDEN_DIR / "review.json").read_text(encoding="utf-8").strip()
    assert sarif_str == (GOLDEN_DIR / "review.sarif.json").read_text(encoding="utf-8").strip()

    # Validate SARIF 2.1.0 structural invariants.
    sarif: dict[str, Any] = json.loads(sarif_str)
    assert sarif["$schema"] == SARIF_SCHEMA_URI
    assert sarif["version"] == SARIF_VERSION
    run = sarif["runs"][0]
    assert run["tool"]["driver"]["name"] == "ProveIt"
    assert len(run["results"]) == 2
    for res in run["results"]:
        assert res["level"] in {"error", "warning", "note"}
        loc = res["locations"][0]["physicalLocation"]
        assert loc["artifactLocation"]["uri"] == "calc.py"
        assert loc["region"]["startLine"] >= 1
        assert "proveit/v1" in res["partialFingerprints"]


def test_review_orchestrator_and_cli_on_real_git_repo(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    rdir = tmp_path / "app"
    rdir.mkdir()
    _git(rdir, "init", "-b", "main")
    _git(rdir, "config", "user.name", "T")
    _git(rdir, "config", "user.email", "t@e.com")
    (rdir / "calc.py").write_text(
        "def split_total(total: float, count: int) -> float:\n"
        "    if count <= 0:\n"
        "        raise ValueError('positive')\n"
        "    return total / count\n",
        encoding="utf-8",
    )
    _git(rdir, "add", ".")
    _git(rdir, "commit", "-m", "base")
    repo = GitRepo(rdir)
    base_sha = repo.head_sha()

    (rdir / "calc.py").write_text(
        "def split_total(total: float, count: int) -> float:\n    return total / count\n",
        encoding="utf-8",
    )
    _git(rdir, "add", "calc.py")
    _git(rdir, "commit", "-m", "head")

    pass_xml = (
        '<testsuite tests="1" failures="0" errors="0" skipped="0">'
        '<testcase classname="t" name="t"/></testsuite>'
    )
    fail_xml = (
        '<testsuite tests="1" failures="1" errors="0" skipped="0">'
        '<testcase classname="t" name="t">'
        '<failure type="ZeroDivisionError">div0</failure></testcase>'
        "</testsuite>"
    )
    sandbox = _StaticFakeSandbox(
        ruff_json="[]",
        mypy_ndjson="",
        pytest_results=[
            SandboxResult(
                exit_code=1, stdout="", stderr="", junit_report=parse_junit_xml(fail_xml)
            ),
            SandboxResult(
                exit_code=0, stdout="", stderr="", junit_report=parse_junit_xml(pass_xml)
            ),
            SandboxResult(
                exit_code=1, stdout="", stderr="", junit_report=parse_junit_xml(fail_xml)
            ),
            SandboxResult(
                exit_code=1, stdout="", stderr="", junit_report=parse_junit_xml(fail_xml)
            ),
        ],
    )

    cand = DraftReviewResponse(
        pr_summary="Removed count check.",
        findings=(
            DraftReviewFinding(
                title="ZeroDivisionError in split_total",
                category="bug",
                severity=Severity.HIGH,
                file="calc.py",
                start_line=1,
                end_line=2,
                symbol="split_total",
                quoted_snippet="return total / count",
                summary="count == 0 raises ZeroDivisionError.",
                expected_failure_mode="ZeroDivisionError",
                needs_proof=True,
            ),
        ),
    )
    proof = DraftProofTest(
        test_code="from calc import split_total\ndef test_p():\n    split_total(1.0, 0)\n",
        exercised_symbol="split_total",
        expected_failure="ZeroDivisionError",
    )
    fake_llm = FakeLLM(
        [
            LLMResponse(content=cand.model_dump_json(), model="gemini-2.5-flash", provider="fake"),
            LLMResponse(content=proof.model_dump_json(), model="gemini-2.5-flash", provider="fake"),
        ]
    )
    client = LLMClient(
        provider=fake_llm, fast_model="gemini-2.5-flash-lite", strong_model="gemini-2.5-flash"
    )

    orch = ReviewOrchestrator(repo=repo, llm_client=client, sandbox=sandbox)
    artifact = orch.run(base_ref=base_sha, head_ref="HEAD")
    assert artifact.policy.verdict == ReviewVerdict.ACTION_REQUIRED
    assert artifact.policy.counts_by_level["PROVEN"] == 1
    assert "PROVEN" in render_review_markdown(artifact)

    # Exercise `proveit review` CLI end-to-end writing SARIF output cleanly.
    cli_llm = FakeLLM(
        [LLMResponse(content=cand.model_dump_json(), model="gemini-2.5-flash", provider="fake")]
    )
    monkeypatch.setattr(
        LLMClient,
        "from_preset",
        lambda *a, **kw: LLMClient(
            provider=cli_llm, fast_model="gemini-2.5-flash-lite", strong_model="gemini-2.5-flash"
        ),
    )
    out_file = tmp_path / "out.sarif"
    cli_res = CliRunner().invoke(
        app,
        [
            "review",
            "--base",
            base_sha,
            "--repo",
            str(rdir),
            "--hash-embed",
            "--no-proof",
            "--no-static",
            "--format",
            "sarif",
            "--out",
            str(out_file),
        ],
    )
    assert cli_res.exit_code == 0, cli_res.stdout
    assert out_file.exists()
    sarif_loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert sarif_loaded["version"] == "2.1.0"
