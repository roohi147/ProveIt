"""Tests for Phase 16 Per-Repo Trust Score (N7) and Feedback Learning -> learned.yml PRs (N8)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import httpx
from typer.testing import CliRunner

from proveit.bench import (
    render_trust_report_markdown,
    run_repo_trust_bench,
    save_trust_report,
)
from proveit.cli.app import app
from proveit.core.models import EvidenceLevel
from proveit.core.policy import apply_review_policy
from proveit.github import GitHubRESTClient
from proveit.learn import (
    FeedbackAction,
    FeedbackEvent,
    FeedbackSignal,
    aggregate_feedback,
    build_learned_proposal,
    collect_github_feedback,
    load_learned_config,
    parse_comment_feedback_metadata,
    save_feedback_events,
    save_learned_config,
    submit_learned_pr,
)
from proveit.review.models import ReviewCategory, ReviewFinding, Severity


def _git(cwd: Path, *args: str, date: str | None = None) -> None:
    env = dict(os.environ)
    if date:
        env["GIT_AUTHOR_DATE"] = date
        env["GIT_COMMITTER_DATE"] = date
    subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True)


def _make_trust_repo(tmp_path: Path) -> Path:
    ws = tmp_path / "widget"
    ws.mkdir()
    _git(ws, "init", "-b", "main")
    _git(ws, "config", "user.name", "Maintainer")
    _git(ws, "config", "user.email", "maintainer@example.com")

    (ws / "pkg").mkdir()
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "billing.py").write_text(
        '"""Billing helpers."""\n\n'
        "def apply_discount(price: float, percent: float) -> float:\n"
        '    """Compute discounted price for a non-negative percent."""\n'
        "    if percent < 0:\n"
        "        raise ValueError('negative percent')\n"
        "    return price * (1.0 - percent / 100.0)\n",
        encoding="utf-8",
        date=None,
    ) if False else (ws / "pkg" / "billing.py").write_text(
        '"""Billing helpers."""\n\n'
        "def apply_discount(price: float, percent: float) -> float:\n"
        '    """Compute discounted price for a non-negative percent."""\n'
        "    if percent < 0:\n"
        "        raise ValueError('negative percent')\n"
        "    return price * (1.0 - percent / 100.0)\n",
        encoding="utf-8",
    )
    (ws / "tests").mkdir()
    (ws / "tests" / "test_billing.py").write_text(
        "from pkg.billing import apply_discount\n\n"
        "def test_apply_discount() -> None:\n"
        "    assert apply_discount(100.0, 20.0) == 80.0\n",
        encoding="utf-8",
    )
    _git(ws, "add", "-A")
    _git(ws, "commit", "-m", "feat: add apply_discount", date="2026-01-10T10:00:00Z")

    (ws / "README.md").write_text("# Widget\nDiscount utilities.\n", encoding="utf-8")
    _git(ws, "add", "README.md")
    _git(ws, "commit", "-m", "docs: add README", date="2026-01-12T10:00:00Z")

    # Bug-introducing commit then bug-fix commit for SZZ replay
    (ws / "pkg" / "billing.py").write_text(
        '"""Billing helpers."""\n\n'
        "def apply_discount(price: float, percent: float) -> float:\n"
        '    """Compute discounted price for a non-negative percent."""\n'
        "    if percent < 0:\n"
        "        raise ValueError('negative percent')\n"
        "    return price * (1.0 - percent / 100.0)\n\n"
        "def split_amount(total: float, parts: int) -> float:\n"
        '    """Split total evenly across parts."""\n'
        "    return total / parts\n",
        encoding="utf-8",
    )
    _git(ws, "add", "pkg/billing.py")
    _git(ws, "commit", "-m", "feat: add split_amount", date="2026-02-01T10:00:00Z")

    (ws / "pkg" / "billing.py").write_text(
        '"""Billing helpers."""\n\n'
        "def apply_discount(price: float, percent: float) -> float:\n"
        '    """Compute discounted price for a non-negative percent."""\n'
        "    if percent < 0:\n"
        "        raise ValueError('negative percent')\n"
        "    return price * (1.0 - percent / 100.0)\n\n"
        "def split_amount(total: float, parts: int) -> float:\n"
        '    """Split total evenly across parts."""\n'
        "    if parts <= 0:\n"
        "        raise ValueError('parts must be positive')\n"
        "    return total / parts\n",
        encoding="utf-8",
    )
    _git(ws, "add", "pkg/billing.py")
    _git(
        ws,
        "commit",
        "-m",
        "fix: prevent divide by zero in split_amount (#7)",
        date="2026-02-15T10:00:00Z",
    )
    return ws


def test_trust_score_report_and_svg_badge(tmp_path: Path) -> None:
    ws = _make_trust_repo(tmp_path)
    report = run_repo_trust_bench(
        ws,
        repo_name="acme/widget",
        license_name="MIT",
        max_szz=2,
        max_mutations=2,
        max_clean=2,
        max_ask_questions=4,
        hash_embed=True,
    )
    assert 0 <= report.trust_score <= 100
    assert report.review_summary.overall.bug_cases >= 2
    assert report.ask_summary.questions_total >= 1
    assert report.ask_summary.citation_verified_rate == 1.0
    assert "<svg" in report.badge_svg
    assert f"{report.trust_score}/100" in report.badge_svg

    md = render_trust_report_markdown(report)
    assert "## Review Self-Check" in md
    assert "## Ask Self-Check" in md
    assert "## README Badge Snippet" in md

    out_dir = tmp_path / "trust_out"
    jp, mp, sp = save_trust_report(report, out_dir)
    assert jp.exists() and mp.exists() and sp.exists()


def test_feedback_aggregation_thresholds_dedupe_and_yaml_roundtrip(tmp_path: Path) -> None:
    events: list[FeedbackEvent] = []
    # test_gap: 1 up, 3 down, 2 resolved -> 5/6 = 83.3% -> SUPPRESS_CATEGORY
    for i, sig in enumerate(
        [
            FeedbackSignal.THUMBS_UP,
            FeedbackSignal.THUMBS_DOWN,
            FeedbackSignal.THUMBS_DOWN,
            FeedbackSignal.THUMBS_DOWN,
            FeedbackSignal.RESOLVED_NO_CHANGE,
            FeedbackSignal.RESOLVED_NO_CHANGE,
        ]
    ):
        events.append(
            FeedbackEvent(
                event_id=f"tg-{i}",
                repo="acme/widget",
                category="test_gap",
                signal=sig,
            )
        )
    # Duplicate id ignored
    events.append(events[0])

    # error_handling: 2 up, 2 down, 1 resolved -> 3/5 = 60% -> COLLAPSE
    for i, sig in enumerate(
        [
            FeedbackSignal.THUMBS_UP,
            FeedbackSignal.THUMBS_UP,
            FeedbackSignal.THUMBS_DOWN,
            FeedbackSignal.THUMBS_DOWN,
            FeedbackSignal.RESOLVED_NO_CHANGE,
        ]
    ):
        events.append(
            FeedbackEvent(
                event_id=f"eh-{i}",
                repo="acme/widget",
                category="error_handling",
                signal=sig,
            )
        )

    # rule ruff:E501: 1 up, 4 down -> 80% -> SUPPRESS_RULE
    for i, sig in enumerate(
        [
            FeedbackSignal.THUMBS_UP,
            FeedbackSignal.THUMBS_DOWN,
            FeedbackSignal.THUMBS_DOWN,
            FeedbackSignal.THUMBS_DOWN,
            FeedbackSignal.THUMBS_DOWN,
        ]
    ):
        events.append(
            FeedbackEvent(
                event_id=f"r-{i}",
                repo="acme/widget",
                category="bug",
                rule_id="ruff:E501",
                signal=sig,
            )
        )

    # security: 3 down (< min_samples=5) -> KEEP (no suppression from small sample)
    for i in range(3):
        events.append(
            FeedbackEvent(
                event_id=f"sec-{i}",
                repo="acme/widget",
                category="security",
                signal=FeedbackSignal.THUMBS_DOWN,
            )
        )

    cfg = aggregate_feedback(events, min_samples=5)
    assert cfg.source_events_count == 19
    assert cfg.suppressed_categories == ("test_gap",)
    assert cfg.collapsed_categories == ("error_handling",)
    assert cfg.suppressed_rules == ("ruff:E501",)
    assert any(r.action == FeedbackAction.SUPPRESS_RULE for r in cfg.rules)

    learned_path = tmp_path / ".proveit" / "learned.yml"
    save_learned_config(learned_path, cfg)
    reloaded = load_learned_config(learned_path)
    assert reloaded.suppressed_categories == ("test_gap",)
    assert reloaded.collapsed_categories == ("error_handling",)
    assert reloaded.suppressed_rules == ("ruff:E501",)


def test_learned_policy_suppression_collapse_and_proven_safety() -> None:
    def _finding(
        fp: str,
        cat: ReviewCategory,
        level: EvidenceLevel,
        rule_id: str | None = None,
    ) -> ReviewFinding:
        return ReviewFinding(
            fingerprint=fp,
            title=f"Title {fp}",
            category=cat,
            severity=Severity.HIGH,
            file="a.py",
            start_line=1,
            end_line=2,
            quoted_snippet="x = 1",
            summary="Summary",
            evidence_level=level,
            static_rule_id=rule_id,
        )

    findings = [
        _finding("fp1", ReviewCategory.TEST_GAP, EvidenceLevel.CONFIRMED),
        _finding("fp2", ReviewCategory.TEST_GAP, EvidenceLevel.PROVEN),
        _finding("fp3", ReviewCategory.ERROR_HANDLING, EvidenceLevel.CONFIRMED),
        _finding("fp4", ReviewCategory.BUG, EvidenceLevel.CONFIRMED, rule_id="ruff:E501"),
        _finding("fp5", ReviewCategory.BUG, EvidenceLevel.CONFIRMED),
    ]
    decision = apply_review_policy(
        findings,
        suppressed_categories=("test_gap",),
        collapsed_categories=("error_handling",),
        suppressed_rules=("ruff:E501",),
    )
    inline_fps = {f.fingerprint for f in decision.inline_findings}
    collapsed_fps = {f.fingerprint for f in decision.collapsed_unverified}
    assert inline_fps == {"fp2", "fp5"}
    assert collapsed_fps == {"fp3"}


def test_collect_github_feedback_and_open_learned_pr(tmp_path: Path) -> None:
    calls: list[tuple[str, str, dict[str, Any] | None]] = []
    rc_body = (
        "Add missing tests.\n\n<!-- proveit:fp:fp123 -->\n"
        "<!-- proveit:meta:kind=review;category=test_gap;rule=none -->"
    )
    assert parse_comment_feedback_metadata(rc_body) == ("review", "test_gap", None)

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((request.method, path, body))
        if request.method == "GET" and path.endswith("/pulls/12/comments"):
            return httpx.Response(
                200,
                json=[{"id": 101, "path": "a.py", "line": 4, "body": rc_body}],
            )
        if request.method == "GET" and path.endswith("/pulls/comments/101/reactions"):
            return httpx.Response(
                200,
                json=[
                    {"id": 1, "content": "-1", "user": {"login": "alice"}},
                    {"id": 2, "content": "-1", "user": {"login": "bob"}},
                    {"id": 3, "content": "-1", "user": {"login": "carol"}},
                    {"id": 4, "content": "-1", "user": {"login": "dan"}},
                ],
            )
        if request.method == "GET" and path.endswith("/issues/12/comments"):
            return httpx.Response(200, json=[])
        if request.method == "GET" and path.endswith("/git/ref/heads/main"):
            return httpx.Response(200, json={"object": {"sha": "abc123def"}})
        if request.method == "POST" and path.endswith("/git/refs"):
            return httpx.Response(201, json={"ref": body["ref"]})
        if request.method == "GET" and "/contents/.proveit/learned.yml" in path:
            return httpx.Response(404, json={"message": "Not Found"})
        if request.method == "PUT" and "/contents/.proveit/learned.yml" in path:
            return httpx.Response(201, json={"content": {"path": ".proveit/learned.yml"}})
        if request.method == "POST" and path.endswith("/pulls"):
            return httpx.Response(201, json={"html_url": "https://github.com/acme/widget/pull/99"})
        return httpx.Response(404, json={})

    gh = GitHubRESTClient(
        token="ghp_test123",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )
    events = collect_github_feedback(
        gh,
        "acme/widget",
        [12],
        resolved_no_change_comment_ids={101},
    )
    assert len(events) == 5  # 4 negative reactions + 1 resolved_no_change

    cfg, proposal = build_learned_proposal(events, repo_slug="acme/widget", min_samples=5)
    assert cfg.suppressed_categories == ("test_gap",)
    assert proposal.has_changes is True
    assert proposal.head_branch.startswith("proveit/learned-update-")
    pr_url = submit_learned_pr(gh, proposal)
    assert pr_url == "https://github.com/acme/widget/pull/99"
    assert any(m == "POST" and p.endswith("/pulls") for m, p, _ in calls)

    # CLI check: bench --repo + learn aggregate + learn propose --dry-run
    ws = _make_trust_repo(tmp_path)
    cli = CliRunner()
    res_repo = cli.invoke(
        app,
        [
            "bench",
            "--repo",
            str(ws),
            "--hash-embed",
            "--max-mutations",
            "2",
            "--max-ask",
            "3",
            "--out",
            str(tmp_path / "cli_trust"),
        ],
    )
    assert res_repo.exit_code == 0
    assert (tmp_path / "cli_trust" / "trust_badge.svg").exists()

    ev_file = tmp_path / "events.jsonl"
    save_feedback_events(ev_file, events)
    out_yml = tmp_path / "learned.yml"
    res_agg = cli.invoke(app, ["learn", "aggregate", str(ev_file), "--out", str(out_yml)])
    assert res_agg.exit_code == 0 and out_yml.exists()
    res_prop = cli.invoke(
        app,
        ["learn", "propose", str(ev_file), "--repo-slug", "acme/widget", "--learned", str(out_yml)],
    )
    assert res_prop.exit_code == 0
    assert "ProveIt Feedback Learning Proposal" in res_prop.stdout
