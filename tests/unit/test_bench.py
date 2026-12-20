"""Unit & E2E tests for Phase 15 ProveBench (SZZ, mutations, metrics, runner, labeling)."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

from typer.testing import CliRunner

from proveit.bench import (
    BenchCase,
    BenchCaseSource,
    CutoffSplit,
    GroundTruthSpan,
    MutationOperator,
    build_clean_comment_cases,
    build_mutation_cases,
    compare_bench_runs,
    estimate_bench_requests,
    finding_overlaps_ground_truth,
    generate_mutations_for_source,
    is_bugfix_commit,
    label_bench_run_interactive,
    load_bench_run,
    mine_clean_commits,
    mine_szz_cases,
    render_bench_markdown,
    run_bench_suite,
    save_bench_cases,
    save_bench_run,
)
from proveit.cli.app import app
from proveit.codegraph import build_code_graph_from_repo
from proveit.git import CommitInfo, GitRepo


def _git(cwd: Path, *args: str, env_date: str | None = None) -> str:
    import os

    env = dict(os.environ)
    if env_date:
        env["GIT_AUTHOR_DATE"] = env_date
        env["GIT_COMMITTER_DATE"] = env_date
    completed = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _init_repo_with_history(tmp_path: Path) -> Path:
    ws = tmp_path / "repo"
    ws.mkdir()
    _git(ws, "init")
    _git(ws, "config", "user.name", "Tester")
    _git(ws, "config", "user.email", "tester@example.com")

    # C0: initial package
    (ws / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (ws / "tests").mkdir()
    (ws / "tests" / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add() -> None:\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )
    _git(ws, "add", "-A")
    _git(ws, "commit", "-m", "chore: initial scaffold", env_date="2024-06-01T10:00:00Z")

    # C1 (after cutoff, bug-introducing): adds split_total without zero guard on line 6
    (ws / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n\n"
        "def split_total(total: float, count: int) -> float:\n"
        "    # compute average\n"
        "    return total / count\n",
        encoding="utf-8",
    )
    _git(ws, "add", "calc.py")
    _git(ws, "commit", "-m", "feat: add split_total helper", env_date="2026-02-10T10:00:00Z")

    # C2 (clean commit): docs update
    (ws / "README.md").write_text("# Calc\nSimple helper utilities.\n", encoding="utf-8")
    _git(ws, "add", "README.md")
    _git(ws, "commit", "-m", "docs: add README", env_date="2026-02-12T10:00:00Z")

    # C3 (bug-fix commit): fixes line 6 in split_total + modifies comment
    (ws / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n\n"
        "def split_total(total: float, count: int) -> float:\n"
        "    # guard non-positive count\n"
        "    if count <= 0:\n"
        "        raise ValueError('count must be positive')\n"
        "    return total / count\n",
        encoding="utf-8",
    )
    _git(ws, "add", "calc.py")
    _git(
        ws,
        "commit",
        "-m",
        "fix: prevent ZeroDivisionError in split_total (Fixes #42)",
        env_date="2026-03-01T10:00:00Z",
    )
    return ws


def test_is_bugfix_commit_filtering() -> None:
    def _commit(subject: str, body: str = "") -> CommitInfo:
        return CommitInfo(
            sha="a" * 40,
            author_name="T",
            author_email="t@e.com",
            authored_at="2026-01-01T00:00:00Z",
            subject=subject,
            body=body,
        )

    assert is_bugfix_commit(_commit("fix: null guard (#10)"))
    assert is_bugfix_commit(_commit("Handle crash when empty", body="Fixes #9"))
    assert not is_bugfix_commit(_commit('Revert "fix: broken"'))
    assert not is_bugfix_commit(_commit("docs: fix typo in readme"))


def test_szz_mines_bug_inducing_and_clean_commits(tmp_path: Path) -> None:
    ws = _init_repo_with_history(tmp_path)
    repo = GitRepo(ws)

    szz_cases, warnings = mine_szz_cases(
        repo,
        repo_name="acme/calc",
        license_name="MIT",
        cutoff_date="2025-03-01",
    )
    assert warnings == []
    assert len(szz_cases) >= 1
    case = szz_cases[0]
    assert case.source == BenchCaseSource.SZZ
    assert case.cutoff_split == CutoffSplit.AFTER_CUTOFF
    assert case.fix_sha is not None
    assert any(g.file == "calc.py" and g.start_line <= 6 <= g.end_line for g in case.ground_truth)

    clean = mine_clean_commits(
        repo,
        repo_name="acme/calc",
        license_name="MIT",
        cutoff_date="2025-03-01",
    )
    assert len(clean) >= 1
    assert any(c.source == BenchCaseSource.CLEAN and "README" in c.pr_title for c in clean)


def test_shallow_repo_reports_szz_warning(tmp_path: Path) -> None:
    ws = tmp_path / "shallow"
    ws.mkdir()
    _git(ws, "init")
    _git(ws, "config", "user.name", "Tester")
    _git(ws, "config", "user.email", "tester@example.com")
    (ws / "m.py").write_text("def f() -> int:\n    return 1\n", encoding="utf-8")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-m", "initial")

    cases, warnings = mine_szz_cases(GitRepo(ws), repo_name="acme/shallow", license_name="MIT")
    assert cases == []
    assert warnings and "shallow" in warnings[0].lower()


def test_ast_mutation_covers_at_least_six_operators_and_test_mapping(tmp_path: Path) -> None:
    sample = (
        "def evaluate(a: int, b: int, flag: bool) -> int:\n"
        "    if a == 0:\n"
        "        raise ValueError('bad')\n"
        "    total = a + b\n"
        "    if flag:\n"
        "        return total\n"
        "    return 1\n"
    )
    muts = generate_mutations_for_source(sample, file_path="pkg/mod.py", max_per_file=20)
    ops = {m.operator for m in muts}
    assert len(ops) >= 6
    assert MutationOperator.ARITHMETIC_SWAP in ops
    assert MutationOperator.COMPARISON_NEGATE in ops
    assert MutationOperator.BOUNDARY_SHIFT in ops
    assert MutationOperator.CONDITION_INVERT in ops
    assert MutationOperator.RETURN_NONE in ops
    assert MutationOperator.EXCEPTION_SWALLOW in ops
    for m in muts:
        ast.parse(m.mutated_source)
        assert "@@" in m.diff_raw

    # Also test end-to-end CodeGraph test-mapping mutation builder + clean comment diffs
    ws = _init_repo_with_history(tmp_path)
    repo = GitRepo(ws)
    sha = repo.head_sha()
    graph = build_code_graph_from_repo(repo, sha)
    repo_muts = build_mutation_cases(
        repo, graph, repo_name="acme/calc", license_name="MIT", max_cases=6
    )
    assert len(repo_muts) >= 2
    assert all(c.source == BenchCaseSource.MUTATION for c in repo_muts)
    assert all(c.cutoff_split == CutoffSplit.SYNTHETIC_MUTATION for c in repo_muts)

    cleans = build_clean_comment_cases(
        repo, graph, repo_name="acme/calc", license_name="MIT", max_cases=2
    )
    assert len(cleans) >= 1
    assert all(c.source == BenchCaseSource.CLEAN for c in cleans)


def test_overlap_tolerance_three_lines() -> None:
    gt = [GroundTruthSpan(file="src/a.py", start_line=10, end_line=12, symbol="fn")]
    assert finding_overlaps_ground_truth("src/a.py", 7, 7, gt, tolerance_lines=3) is True
    assert finding_overlaps_ground_truth("src/a.py", 15, 16, gt, tolerance_lines=3) is True
    assert finding_overlaps_ground_truth("src/a.py", 6, 6, gt, tolerance_lines=3) is False
    assert finding_overlaps_ground_truth("src/a.py", 16, 18, gt, tolerance_lines=3) is False
    assert finding_overlaps_ground_truth("src/other.py", 10, 12, gt, tolerance_lines=3) is False


def test_bench_runner_ablations_labeling_compare_and_cli(tmp_path: Path) -> None:
    ws = _init_repo_with_history(tmp_path)
    repo = GitRepo(ws)
    sha = repo.head_sha()
    graph = build_code_graph_from_repo(repo, sha)
    szz_cases, _ = mine_szz_cases(repo, repo_name="acme/calc", license_name="MIT")
    mut_cases = build_mutation_cases(
        repo, graph, repo_name="acme/calc", license_name="MIT", max_cases=3
    )
    clean_cases = mine_clean_commits(repo, repo_name="acme/calc", license_name="MIT")
    all_cases: list[BenchCase] = [*szz_cases, *mut_cases, *clean_cases]

    summary = run_bench_suite(
        all_cases,
        run_id="test-bench-run",
        manifest_name="acme-manifest",
        run_ablations=True,
    )
    assert summary.overall.bug_cases == len(szz_cases) + len(mut_cases)
    assert summary.overall.clean_cases == len(clean_cases)
    assert summary.overall.recall > 0.0
    assert summary.overall.fp_per_clean_pr == 0.0
    assert summary.overall.proven_rate > 0.0
    assert len(summary.ablations) == 3

    unfiltered, guarded, full = summary.ablations
    assert unfiltered.fp_per_clean_pr > 0.0
    assert 0.0 < guarded.recall <= full.recall
    assert guarded.fp_per_clean_pr == 0.0
    assert guarded.hallucination_discard_rate > 0.0
    assert guarded.proven_rate == 0.0
    assert full.proven_rate > 0.0

    md = render_bench_markdown(summary)
    assert "## Honest Limitations" in md
    assert "after_cutoff" in md

    run_dir = tmp_path / "runs" / "r1"
    save_bench_run(summary, run_dir)
    loaded = load_bench_run(run_dir)
    assert loaded.run_id == "test-bench-run"
    assert "Baseline" in compare_bench_runs(loaded, loaded)

    # Interactive proof labeling
    answers = iter(["y", "n", "q"])
    valid, invalid, skipped = label_bench_run_interactive(
        run_dir,
        input_fn=lambda _prompt: next(answers, "q"),
        output_fn=lambda _msg: None,
    )
    assert (valid, invalid, skipped) == (1, 1, 0)
    reloaded = load_bench_run(run_dir)
    assert reloaded.overall.proof_labeled_count == 2
    assert reloaded.overall.proof_validity_rate == 0.5

    # Free-tier >20 request confirmation gate
    many_cases = all_cases * 5  # >= 25 cases
    est_reqs, _ = estimate_bench_requests(many_cases, run_proofs=True)
    assert est_reqs > 20
    cases_file = tmp_path / "cases.jsonl"
    save_bench_cases(cases_file, many_cases)

    cli = CliRunner()
    res_abort = cli.invoke(
        app,
        ["bench", "--cases", str(cases_file), "--provider", "gemini"],
    )
    assert res_abort.exit_code == 2

    cli_cases_file = tmp_path / "cli_cases.jsonl"
    save_bench_cases(cli_cases_file, all_cases[:2])
    res_ok = cli.invoke(
        app,
        [
            "bench",
            "--cases",
            str(cli_cases_file),
            "--provider",
            "offline",
            "--no-ablations",
            "--out",
            str(tmp_path / "cli_out"),
        ],
    )
    assert res_ok.exit_code == 0
    assert (tmp_path / "cli_out" / "metrics.json").exists()
