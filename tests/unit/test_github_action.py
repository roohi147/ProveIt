"""Unit and E2E tests for Phase 13 GitHub Action, REST client, dedupe, and fork safety."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import yaml
from pytest import MonkeyPatch
from typer.testing import CliRunner

from proveit.ask import DraftAskResponse, DraftCitation, DraftClaim
from proveit.cli.app import app
from proveit.core import ProveItConfig
from proveit.git import GitRepo
from proveit.github import (
    PROVEIT_SUMMARY_MARKER,
    GitHubRESTClient,
    SlashCommandKind,
    fingerprint_marker,
    parse_slash_command,
    run_github_action_event,
    write_github_outputs,
)
from proveit.llm import FakeLLM, LLMClient, LLMResponse
from proveit.proof import DraftProofTest
from proveit.review import DraftReviewFinding, DraftReviewResponse, Severity
from proveit.sandbox import SandboxResult, parse_junit_xml


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


class _ActionFakeSandbox:
    def __init__(self, pytest_results: list[SandboxResult] | None = None) -> None:
        self.pytest_results = list(pytest_results or [])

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
        return SandboxResult(exit_code=0, stdout="[]", stderr="")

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


class _InMemoryGitHubServer:
    """MockTransport backing GitHub REST v3 endpoints to verify in-place updates & dedupe."""

    def __init__(self, *, pr_data: dict[str, Any]) -> None:
        self.pr_data = pr_data
        self.issue_comments: list[dict[str, Any]] = []
        self.review_comments: list[dict[str, Any]] = []
        self.requests: list[tuple[str, str, Any]] = []
        self._next_id = 100

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        self.requests.append((request.method, path, body))

        if request.method == "GET" and path.endswith(f"/pulls/{self.pr_data['number']}"):
            return httpx.Response(200, json=self.pr_data)

        if request.method == "GET" and path.endswith("/issues/1/comments"):
            page = int(request.url.params.get("page", "1"))
            return httpx.Response(200, json=self.issue_comments if page == 1 else [])

        if request.method == "POST" and path.endswith("/issues/1/comments"):
            self._next_id += 1
            row = {
                "id": self._next_id,
                "body": body["body"],
                "user": {"login": "proveit-bot"},
                "author_association": "NONE",
            }
            self.issue_comments.append(row)
            return httpx.Response(201, json=row)

        if request.method == "PATCH" and "/issues/comments/" in path:
            cid = int(path.rsplit("/", 1)[-1])
            for row in self.issue_comments:
                if row["id"] == cid:
                    row["body"] = body["body"]
                    return httpx.Response(200, json=row)
            return httpx.Response(404, json={"message": "not found"})

        if request.method == "GET" and path.endswith("/pulls/1/comments"):
            page = int(request.url.params.get("page", "1"))
            return httpx.Response(200, json=self.review_comments if page == 1 else [])

        if request.method == "POST" and path.endswith("/pulls/1/comments"):
            self._next_id += 1
            row = {
                "id": self._next_id,
                "path": body["path"],
                "line": body["line"],
                "body": body["body"],
            }
            self.review_comments.append(row)
            return httpx.Response(201, json=row)

        return httpx.Response(404, json={"message": f"Unhandled route: {request.method} {path}"})


def test_slash_command_parser_and_rate_limit_retries() -> None:
    ask_cmd = parse_slash_command("Thanks!\n  /proveit ask Where is split_total defined?\n")
    assert ask_cmd is not None
    assert ask_cmd.kind == SlashCommandKind.ASK
    assert ask_cmd.argument == "Where is split_total defined?"

    rev_cmd = parse_slash_command("/PROVEIT REVIEW")
    assert rev_cmd is not None
    assert rev_cmd.kind == SlashCommandKind.REVIEW

    assert parse_slash_command("Just a normal PR comment") is None

    # Rate limit retry on HTTP 429 Retry-After + 403 primary limit
    attempts = 0
    sleeps: list[float] = []

    def rate_handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, text="rate limit")
        return httpx.Response(200, json=[])

    http = httpx.Client(transport=httpx.MockTransport(rate_handler))
    gh = GitHubRESTClient(token="ghp_test", http_client=http, sleep_fn=sleeps.append)
    assert gh.list_issue_comments("roohi147/proveit", 1) == []
    assert attempts == 2
    assert sleeps == [0.0]


def test_pr_review_updates_in_place_and_dedups_on_repush(tmp_path: Path) -> None:
    rdir = tmp_path / "pr_repo"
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
    _git(rdir, "add", ".")
    _git(rdir, "commit", "-m", "base")
    repo = GitRepo(rdir)
    base_sha = repo.head_sha()

    (rdir / "calc.py").write_text(
        "def split_total(total: float, count: int) -> float:\n    return total / count\n",
        encoding="utf-8",
    )
    _git(rdir, "add", "calc.py")
    _git(rdir, "commit", "-m", "head1")
    head1_sha = repo.head_sha()

    pr_meta = {
        "number": 1,
        "title": "Simplify split_total",
        "body": "Removed check",
        "base": {"ref": "main", "sha": base_sha, "repo": {"full_name": "roohi147/proveit"}},
        "head": {"ref": "feat", "sha": head1_sha, "repo": {"full_name": "roohi147/proveit"}},
    }
    server = _InMemoryGitHubServer(pr_data=pr_meta)
    gh = GitHubRESTClient(
        token="tok",
        http_client=httpx.Client(transport=httpx.MockTransport(server.handler)),
    )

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
    cand = DraftReviewResponse(
        pr_summary="Removed count validation.",
        findings=(
            DraftReviewFinding(
                title="ZeroDivisionError when count == 0",
                category="bug",
                severity=Severity.HIGH,
                file="calc.py",
                start_line=1,
                end_line=2,
                symbol="split_total",
                quoted_snippet="return total / count",
                summary="count == 0 crashes.",
                expected_failure_mode="ZeroDivisionError",
                needs_proof=True,
            ),
        ),
    )
    proof = DraftProofTest(
        test_code=(
            "from calc import split_total\n\n\ndef test_z() -> None:\n    split_total(10.0, 0)\n"
        ),
        exercised_symbol="split_total",
        expected_failure="ZeroDivisionError",
    )

    sandbox1 = _ActionFakeSandbox(
        [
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
        ]
    )
    llm1 = LLMClient(
        provider=FakeLLM(
            [
                LLMResponse(content=cand.model_dump_json(), model="strong", provider="fake"),
                LLMResponse(content=proof.model_dump_json(), model="strong", provider="fake"),
            ]
        ),
        fast_model="fast",
        strong_model="strong",
    )
    res1 = run_github_action_event(
        event_name="pull_request",
        event_payload={"action": "opened", "pull_request": pr_meta},
        repo_slug="roohi147/proveit",
        git_repo=repo,
        llm_client=llm1,
        gh_client=gh,
        sandbox=sandbox1,
        config=ProveItConfig(static={"run_ruff": False, "run_mypy": False}),
    )
    assert res1.mode == "review"
    assert res1.proven_count == 1
    assert res1.summary_updated_in_place is False
    assert res1.inline_comments_posted == 1
    assert len(server.issue_comments) == 1
    assert PROVEIT_SUMMARY_MARKER in server.issue_comments[0]["body"]
    assert len(server.review_comments) == 1

    # Re-push adding line above `split_total`: fingerprint invariant -> NO duplicate inline,
    # and summary comment updates IN PLACE cleanly!
    (rdir / "calc.py").write_text(
        "# extra comment line\n"
        "def split_total(total: float, count: int) -> float:\n"
        "    return total / count\n",
        encoding="utf-8",
    )
    _git(rdir, "add", "calc.py")
    _git(rdir, "commit", "-m", "head2")
    head2_sha = repo.head_sha()
    pr_meta["head"]["sha"] = head2_sha

    cand_shifted = DraftReviewResponse(
        pr_summary="Shifted line numbers on re-push.",
        findings=(
            DraftReviewFinding(
                title="ZeroDivisionError when count == 0",
                category="bug",
                severity=Severity.HIGH,
                file="calc.py",
                start_line=2,
                end_line=3,
                symbol="split_total",
                quoted_snippet="return total / count",
                summary="count == 0 crashes.",
                expected_failure_mode="ZeroDivisionError",
                needs_proof=True,
            ),
        ),
    )
    sandbox2 = _ActionFakeSandbox(
        [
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
        ]
    )
    llm2 = LLMClient(
        provider=FakeLLM(
            [
                LLMResponse(
                    content=cand_shifted.model_dump_json(), model="strong", provider="fake"
                ),
                LLMResponse(content=proof.model_dump_json(), model="strong", provider="fake"),
            ]
        ),
        fast_model="fast",
        strong_model="strong",
    )
    res2 = run_github_action_event(
        event_name="pull_request",
        event_payload={"action": "synchronize", "pull_request": pr_meta},
        repo_slug="roohi147/proveit",
        git_repo=repo,
        llm_client=llm2,
        gh_client=gh,
        sandbox=sandbox2,
        config=ProveItConfig(static={"run_ruff": False, "run_mypy": False}),
    )
    assert res2.summary_updated_in_place is True
    assert res2.inline_comments_posted == 0
    assert res2.inline_comments_skipped_dedupe == 1
    assert len(server.issue_comments) == 1
    assert len(server.review_comments) == 1
    assert fingerprint_marker("fp_x") == "<!-- proveit:fp:fp_x -->"


def test_fork_pr_safety_maintainer_commands_and_cli_action(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    rdir = tmp_path / "fork_repo"
    rdir.mkdir()
    _git(rdir, "init", "-b", "main")
    _git(rdir, "config", "user.name", "T")
    _git(rdir, "config", "user.email", "t@e.com")
    (rdir / "auth.py").write_text(
        "def check_role(role: str) -> bool:\n    return role == 'admin'\n",
        encoding="utf-8",
    )
    _git(rdir, "add", ".")
    _git(rdir, "commit", "-m", "init")
    repo = GitRepo(rdir)
    sha = repo.head_sha()

    fork_pr = {
        "number": 1,
        "title": "Fork PR",
        "body": "",
        "base": {"ref": "main", "sha": sha, "repo": {"full_name": "roohi147/proveit"}},
        "head": {"ref": "feat", "sha": sha, "repo": {"full_name": "attacker/proveit"}},
    }
    server = _InMemoryGitHubServer(pr_data=fork_pr)
    gh = GitHubRESTClient(
        token="tok",
        http_client=httpx.Client(transport=httpx.MockTransport(server.handler)),
    )
    zero_llm = LLMClient(provider=FakeLLM([]), fast_model="fast", strong_model="strong")
    sb = _ActionFakeSandbox()

    # Fork PR skipped under pull_request & refused under pull_request_target (0 LLM calls).
    sk1 = run_github_action_event(
        event_name="pull_request",
        event_payload={"pull_request": fork_pr},
        repo_slug="roohi147/proveit",
        git_repo=repo,
        llm_client=zero_llm,
        gh_client=gh,
        sandbox=sb,
    )
    assert sk1.mode == "skipped"
    assert sk1.skipped_reason == "fork_pr_skipped_require_maintainer_command"

    sk2 = run_github_action_event(
        event_name="pull_request_target",
        event_payload={"pull_request": fork_pr},
        repo_slug="roohi147/proveit",
        git_repo=repo,
        llm_client=zero_llm,
        gh_client=gh,
        sandbox=sb,
    )
    assert sk2.skipped_reason == "fork_pr_refused_under_pull_request_target"

    # External non-maintainer commenting `/proveit ask` is refused.
    unauth = run_github_action_event(
        event_name="issue_comment",
        event_payload={
            "issue": {"number": 1},
            "comment": {"body": "/proveit ask Where is check_role?", "author_association": "NONE"},
        },
        repo_slug="roohi147/proveit",
        git_repo=repo,
        llm_client=zero_llm,
        gh_client=gh,
        sandbox=sb,
    )
    assert unauth.mode == "unauthorized"
    assert "NONE" in unauth.skipped_reason

    # Authorized OWNER commenting `/proveit ask` executes AskEngine & replies on issue.
    ask_draft = DraftAskResponse(
        answer_markdown="`check_role` compares against `'admin'`.",
        claims=(
            DraftClaim(
                text="check_role returns True only for 'admin'.",
                citations=(
                    DraftCitation(
                        file="auth.py",
                        start_line=1,
                        end_line=2,
                        symbol="check_role",
                        quoted_code="return role == 'admin'",
                    ),
                ),
            ),
        ),
        confidence=0.95,
    )
    ask_llm = LLMClient(
        provider=FakeLLM(
            [
                LLMResponse(content=ask_draft.model_dump_json(), model="strong", provider="fake"),
                LLMResponse(
                    content=json.dumps(
                        {"verdicts": [{"index": 0, "supported": True, "reason": "exact match"}]}
                    ),
                    model="fast",
                    provider="fake",
                ),
            ]
        ),
        fast_model="fast",
        strong_model="strong",
    )
    ask_res = run_github_action_event(
        event_name="issue_comment",
        event_payload={
            "issue": {"number": 1},
            "comment": {
                "body": "/proveit ask What does check_role check?",
                "author_association": "OWNER",
            },
        },
        repo_slug="roohi147/proveit",
        git_repo=repo,
        llm_client=ask_llm,
        gh_client=gh,
        sandbox=sb,
    )
    assert ask_res.mode == "ask"
    assert len(server.issue_comments) == 1
    assert "<!-- proveit:ask -->" in server.issue_comments[0]["body"]
    assert "https://github.com/roohi147/proveit/blob/" in server.issue_comments[0]["body"]

    # Validate action.yml metadata & `proveit action` CLI writing GITHUB_OUTPUT.
    act_yaml = yaml.safe_load(Path("action.yml").read_text(encoding="utf-8"))
    assert act_yaml["runs"]["using"] == "docker"
    assert act_yaml["runs"]["image"] == "docker/Dockerfile"
    assert Path("docker/Dockerfile").exists()
    assert Path(".github/workflows/proveit-dogfood.yml").exists()

    ev_path = tmp_path / "event.json"
    out_path = tmp_path / "gh_output.txt"
    ev_path.write_text(json.dumps({"pull_request": fork_pr}), encoding="utf-8")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(ev_path))
    monkeypatch.setenv("GITHUB_REPOSITORY", "roohi147/proveit")
    monkeypatch.setenv("GITHUB_TOKEN", "dummy-tok")
    monkeypatch.setenv("GITHUB_OUTPUT", str(out_path))
    monkeypatch.setattr(
        LLMClient,
        "from_preset",
        lambda *a, **kw: zero_llm,
    )
    cli_res = CliRunner().invoke(app, ["action", "--repo", str(rdir), "--hash-embed"])
    assert cli_res.exit_code == 0, cli_res.stdout
    out_txt = out_path.read_text(encoding="utf-8")
    assert "mode=skipped" in out_txt
    assert "findings=0" in out_txt
    write_github_outputs(tmp_path / "extra_out.txt", ask_res)
