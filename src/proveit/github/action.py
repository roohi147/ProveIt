"""GitHub Action event runner: in-place review updates, deduped inlines, `/proveit` commands."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from proveit.ask import AskEngine
from proveit.codegraph import build_code_graph_from_repo
from proveit.core import EvidenceLevel, ProveItConfig, ReviewOrchestrator
from proveit.core.review_orchestrator import ReviewSandbox
from proveit.git import GitRepo
from proveit.github.client import GitHubRESTClient
from proveit.github.models import (
    ActionResult,
    GitHubPullRequest,
    ParsedSlashCommand,
    SlashCommandKind,
)
from proveit.index import Embedder, HashEmbedder, IndexStore
from proveit.llm import LLMClient
from proveit.render import ReviewArtifact, render_inline_comments, render_review_markdown
from proveit.retrieval import HybridRetriever
from proveit.review.models import DiffSide
from proveit.security import is_maintainer_association, redact_text

PROVEIT_SUMMARY_MARKER = "<!-- proveit:summary -->"
_FP_MARKER_RE = re.compile(r"<!--\s*proveit:fp:(fp_[a-zA-Z0-9_]+)\s*-->")
_CMD_LINE_RE = re.compile(r"^\s*/proveit\s+(ask|review)\b(.*)$", re.IGNORECASE | re.MULTILINE)


def fingerprint_marker(fingerprint: str) -> str:
    """Return invisible HTML marker tagging an inline comment with its finding fingerprint."""
    return f"<!-- proveit:fp:{fingerprint} -->"


def parse_slash_command(body: str) -> ParsedSlashCommand | None:
    """Parse `/proveit ask <question>` or `/proveit review` from a GitHub comment body."""
    match = _CMD_LINE_RE.search(body)
    if match is None:
        return None
    verb = match.group(1).lower()
    arg = match.group(2).strip()
    kind = SlashCommandKind.ASK if verb == "ask" else SlashCommandKind.REVIEW
    return ParsedSlashCommand(kind=kind, argument=arg, raw_line=match.group(0).strip())


def extract_posted_fingerprints(comments_bodies: list[str]) -> set[str]:
    """Extract all finding fingerprints previously posted on a PR."""
    found: set[str] = set()
    for body in comments_bodies:
        found.update(_FP_MARKER_RE.findall(body))
    return found


def publish_review_to_pr(
    *,
    gh: GitHubRESTClient,
    repo_slug: str,
    pr_number: int,
    head_sha: str,
    artifact: ReviewArtifact,
    prompts_dir: Path | None = None,
) -> tuple[int, bool, int, int]:
    """Publish PR summary comment in place and post deduplicated inline review comments.

    Returns `(summary_comment_id, updated_in_place, inline_posted, inline_skipped_dedupe)`.
    """
    summary_md = (
        f"{PROVEIT_SUMMARY_MARKER}\n\n{render_review_markdown(artifact, prompts_dir=prompts_dir)}"
    )
    existing_issue_comments = gh.list_issue_comments(repo_slug, pr_number)
    existing_summary = next(
        (c for c in existing_issue_comments if PROVEIT_SUMMARY_MARKER in c.body),
        None,
    )
    if existing_summary is not None:
        updated = gh.update_issue_comment(repo_slug, existing_summary.id, summary_md)
        summary_id = updated.id
        updated_in_place = True
    else:
        created = gh.create_issue_comment(repo_slug, pr_number, summary_md)
        summary_id = created.id
        updated_in_place = False

    existing_inlines = gh.list_pr_review_comments(repo_slug, pr_number)
    posted_fps = extract_posted_fingerprints([c.body for c in existing_inlines])

    inline_items = render_inline_comments(artifact, prompts_dir=prompts_dir)
    posted_count = 0
    skipped_dedupe = 0
    for item in inline_items:
        fp = item.finding.fingerprint
        if fp in posted_fps:
            skipped_dedupe += 1
            continue
        if item.finding.side != DiffSide.HEAD:
            # Inline PR comments target head RIGHT side; base-only findings stay in summary.
            continue
        rule_val = item.finding.static_rule_id or "none"
        meta_marker = (
            f"<!-- proveit:meta:kind=review;category={item.finding.category.value};"
            f"rule={rule_val} -->"
        )
        inline_body = f"{item.body_markdown}\n\n{fingerprint_marker(fp)}\n{meta_marker}"
        gh.create_pr_review_comment(
            repo_slug,
            pr_number,
            body=inline_body,
            commit_id=head_sha,
            path=item.finding.file.replace("\\", "/"),
            line=item.finding.end_line,
        )
        posted_fps.add(fp)
        posted_count += 1

    return summary_id, updated_in_place, posted_count, skipped_dedupe


def _pr_from_event(event: Mapping[str, Any], repo_slug: str) -> GitHubPullRequest | None:
    pr = event.get("pull_request")
    if not isinstance(pr, dict):
        return None
    base = pr.get("base") or {}
    head = pr.get("head") or {}
    return GitHubPullRequest(
        number=int(pr["number"]),
        title=str(pr.get("title") or ""),
        body=str(pr.get("body") or ""),
        base_ref=str(base.get("ref") or "main"),
        base_sha=str(base.get("sha") or ""),
        head_ref=str(head.get("ref") or "HEAD"),
        head_sha=str(head.get("sha") or ""),
        base_repo_full_name=str((base.get("repo") or {}).get("full_name") or repo_slug),
        head_repo_full_name=str((head.get("repo") or {}).get("full_name") or ""),
    )


def write_github_outputs(output_path: Path, result: ActionResult) -> None:
    """Append Action outputs (`findings`, `proven_count`, `cost`) to GITHUB_OUTPUT."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"findings={result.findings_count}",
        f"proven_count={result.proven_count}",
        f"confirmed_count={result.confirmed_count}",
        f"cost={result.cost_usd:.6f}",
        f"mode={result.mode}",
    ]
    with output_path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def run_github_action_event(
    *,
    event_name: str,
    event_payload: Mapping[str, Any],
    repo_slug: str,
    git_repo: GitRepo,
    llm_client: LLMClient,
    gh_client: GitHubRESTClient,
    sandbox: ReviewSandbox,
    config: ProveItConfig | None = None,
    embedder: Embedder | None = None,
    prompts_dir: Path | None = None,
    run_proofs: bool = True,
    run_static: bool = True,
    use_worktrees: bool = True,
) -> ActionResult:
    """Handle `pull_request` or `issue_comment` events cleanly with fork-safety checks."""
    cfg = config or ProveItConfig()
    emb: Embedder = embedder or HashEmbedder()

    if event_name in ("pull_request", "pull_request_target"):
        pr = _pr_from_event(event_payload, repo_slug)
        if pr is None:
            return ActionResult(mode="noop", skipped_reason="missing_pull_request_payload")
        if event_name == "pull_request_target" and not pr.is_same_repo:
            return ActionResult(
                mode="skipped",
                pr_number=pr.number,
                skipped_reason="fork_pr_refused_under_pull_request_target",
            )
        if not pr.is_same_repo:
            return ActionResult(
                mode="skipped",
                pr_number=pr.number,
                skipped_reason="fork_pr_skipped_require_maintainer_command",
            )
        return _execute_review_for_pr(
            pr=pr,
            repo_slug=repo_slug,
            git_repo=git_repo,
            llm_client=llm_client,
            gh_client=gh_client,
            sandbox=sandbox,
            config=cfg,
            embedder=emb,
            prompts_dir=prompts_dir,
            run_proofs=run_proofs,
            run_static=run_static,
            use_worktrees=use_worktrees,
        )

    if event_name == "issue_comment":
        comment = event_payload.get("comment") or {}
        issue = event_payload.get("issue") or {}
        body = str(comment.get("body") or "")
        parsed = parse_slash_command(body)
        if parsed is None:
            return ActionResult(mode="noop", skipped_reason="no_proveit_slash_command")

        assoc = str(comment.get("author_association") or "NONE")
        if not is_maintainer_association(assoc):
            issue_num = int(issue.get("number") or 0) or None
            return ActionResult(
                mode="unauthorized",
                pr_number=issue_num,
                skipped_reason=f"unauthorized_author_association:{assoc}",
            )

        issue_num = int(issue["number"])
        is_pr = isinstance(issue.get("pull_request"), dict)

        if parsed.kind == SlashCommandKind.REVIEW:
            if not is_pr:
                gh_client.create_issue_comment(
                    repo_slug,
                    issue_num,
                    "ProveIt `/proveit review` is supported on pull requests only. "
                    "Use `/proveit ask <question>` on issues.",
                )
                return ActionResult(mode="review", skipped_reason="not_a_pull_request")
            pr = gh_client.get_pull_request(repo_slug, issue_num)
            return _execute_review_for_pr(
                pr=pr,
                repo_slug=repo_slug,
                git_repo=git_repo,
                llm_client=llm_client,
                gh_client=gh_client,
                sandbox=sandbox,
                config=cfg,
                embedder=emb,
                prompts_dir=prompts_dir,
                run_proofs=run_proofs,
                run_static=run_static,
                use_worktrees=use_worktrees,
            )

        # `/proveit ask <question>`
        if not parsed.argument:
            gh_client.create_issue_comment(
                repo_slug,
                issue_num,
                "Please provide a question after `/proveit ask` "
                "(for example: `/proveit ask Where is auth handled?`).",
            )
            return ActionResult(
                mode="ask", pr_number=issue_num if is_pr else None, skipped_reason="empty_question"
            )

        target_sha = git_repo.head_sha()
        if is_pr:
            pr = gh_client.get_pull_request(repo_slug, issue_num)
            if pr.head_sha:
                try:
                    target_sha = git_repo.resolve_ref(pr.head_sha)
                except Exception:
                    target_sha = git_repo.head_sha()

        graph = build_code_graph_from_repo(git_repo, target_sha)
        store = IndexStore(git_repo.root / ".proveit" / "index" / "action.sqlite", emb)
        store.index_code_graph(graph)
        retriever = HybridRetriever(store, code_graph=graph)
        engine = AskEngine(
            repo=git_repo,
            code_graph=graph,
            retriever=retriever,
            llm_client=llm_client,
            sandbox=None,
            prompts_dir=prompts_dir,
            repo_name=repo_slug,
            github_repo=repo_slug,
        )
        ask_res = engine.ask(parsed.argument, commit_sha=target_sha)
        reply = (
            "<!-- proveit:ask -->\n"
            f"**Question:** {redact_text(parsed.argument)}\n\n"
            f"{ask_res.answer_markdown}\n\n"
            f"*Run `{ask_res.run_id}` · "
            f"verified {ask_res.claims_verified_count}/{ask_res.claims_total_count} claims "
            f"· cost `${ask_res.cost_usd:.6f}`*"
        )
        posted = gh_client.create_issue_comment(repo_slug, issue_num, reply)
        return ActionResult(
            mode="ask",
            pr_number=issue_num if is_pr else None,
            cost_usd=ask_res.cost_usd,
            summary_comment_id=posted.id,
        )

    return ActionResult(mode="noop", skipped_reason=f"unsupported_event:{event_name}")


def _execute_review_for_pr(
    *,
    pr: GitHubPullRequest,
    repo_slug: str,
    git_repo: GitRepo,
    llm_client: LLMClient,
    gh_client: GitHubRESTClient,
    sandbox: ReviewSandbox,
    config: ProveItConfig,
    embedder: Embedder,
    prompts_dir: Path | None,
    run_proofs: bool,
    run_static: bool,
    use_worktrees: bool,
) -> ActionResult:
    base_ref = pr.base_sha or pr.base_ref
    head_ref = pr.head_sha or "HEAD"
    try:
        resolved_head = git_repo.resolve_ref(head_ref)
    except Exception:
        resolved_head = git_repo.head_sha()
    try:
        resolved_base = git_repo.resolve_ref(base_ref)
    except Exception:
        resolved_base = git_repo.resolve_ref(pr.base_ref)

    graph = build_code_graph_from_repo(git_repo, resolved_head)
    store = IndexStore(git_repo.root / ".proveit" / "index" / "action.sqlite", embedder)
    store.index_code_graph(graph)
    retriever = HybridRetriever(store, code_graph=graph)

    orch = ReviewOrchestrator(
        repo=git_repo,
        llm_client=llm_client,
        sandbox=sandbox,
        config=config,
        retriever=retriever,
        head_graph=graph,
        prompts_dir=prompts_dir,
        use_worktrees=use_worktrees,
    )
    artifact = orch.run(
        base_ref=resolved_base,
        head_ref=resolved_head,
        pr_title=pr.title,
        pr_body=pr.body,
        run_proofs=run_proofs,
        run_static=run_static,
    )

    summary_id, updated_in_place, posted, deduped = publish_review_to_pr(
        gh=gh_client,
        repo_slug=repo_slug,
        pr_number=pr.number,
        head_sha=resolved_head,
        artifact=artifact,
        prompts_dir=prompts_dir,
    )

    return ActionResult(
        mode="review",
        pr_number=pr.number,
        findings_count=len(artifact.findings),
        proven_count=artifact.policy.counts_by_level.get(EvidenceLevel.PROVEN.value, 0),
        confirmed_count=artifact.policy.counts_by_level.get(EvidenceLevel.CONFIRMED.value, 0),
        cost_usd=artifact.total_cost_usd,
        summary_comment_id=summary_id,
        summary_updated_in_place=updated_in_place,
        inline_comments_posted=posted,
        inline_comments_skipped_dedupe=deduped,
    )
