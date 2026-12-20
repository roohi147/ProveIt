"""Build & submit GitHub Pull Request proposals for `.proveit/learned.yml` (N8)."""

from __future__ import annotations

import difflib
import hashlib
from collections.abc import Sequence
from typing import TYPE_CHECKING

from proveit.learn.aggregator import (
    aggregate_feedback,
    dump_learned_yaml,
    parse_comment_feedback_metadata,
)
from proveit.learn.models import (
    FeedbackEvent,
    FeedbackSignal,
    LearnedConfig,
    LearnedProposal,
)

if TYPE_CHECKING:
    from proveit.github.client import GitHubRESTClient


def collect_github_feedback(
    gh_client: GitHubRESTClient,
    repo_slug: str,
    pr_numbers: Sequence[int],
    *,
    resolved_no_change_comment_ids: set[int] | None = None,
) -> list[FeedbackEvent]:
    """Collect `+1`/`-1` reactions and `resolved_no_change` flags on ProveIt GitHub comments."""
    resolved_ids = resolved_no_change_comment_ids or set()
    events: list[FeedbackEvent] = []

    for pr_num in pr_numbers:
        review_comments = gh_client.list_pr_review_comments(repo_slug, pr_num)
        for rc in review_comments:
            if "proveit" not in rc.body.lower():
                continue
            kind, cat, rule = parse_comment_feedback_metadata(rc.body)
            reactions = gh_client.list_comment_reactions(repo_slug, rc.id, is_review_comment=True)
            for rx in reactions:
                content = str(rx.get("content") or "")
                rx_id = rx.get("id") or f"{rc.id}-{content}"
                author = str((rx.get("user") or {}).get("login") or "")
                if content == "+1":
                    sig = FeedbackSignal.THUMBS_UP
                elif content == "-1":
                    sig = FeedbackSignal.THUMBS_DOWN
                else:
                    continue
                events.append(
                    FeedbackEvent(
                        event_id=f"gh-rc-rx-{rx_id}",
                        repo=repo_slug,
                        target_kind=kind,
                        category=cat,
                        rule_id=rule,
                        signal=sig,
                        comment_id=rc.id,
                        pr_number=pr_num,
                        author=author,
                    )
                )
            if rc.id in resolved_ids:
                events.append(
                    FeedbackEvent(
                        event_id=f"gh-rc-res-{rc.id}",
                        repo=repo_slug,
                        target_kind=kind,
                        category=cat,
                        rule_id=rule,
                        signal=FeedbackSignal.RESOLVED_NO_CHANGE,
                        comment_id=rc.id,
                        pr_number=pr_num,
                    )
                )

        issue_comments = gh_client.list_issue_comments(repo_slug, pr_num)
        for ic in issue_comments:
            if "proveit" not in ic.body.lower():
                continue
            kind, cat, rule = parse_comment_feedback_metadata(ic.body)
            reactions = gh_client.list_comment_reactions(repo_slug, ic.id, is_review_comment=False)
            for rx in reactions:
                content = str(rx.get("content") or "")
                rx_id = rx.get("id") or f"{ic.id}-{content}"
                author = str((rx.get("user") or {}).get("login") or "")
                if content == "+1":
                    sig = FeedbackSignal.THUMBS_UP
                elif content == "-1":
                    sig = FeedbackSignal.THUMBS_DOWN
                else:
                    continue
                events.append(
                    FeedbackEvent(
                        event_id=f"gh-ic-rx-{rx_id}",
                        repo=repo_slug,
                        target_kind=kind,
                        category=cat,
                        rule_id=rule,
                        signal=sig,
                        comment_id=ic.id,
                        pr_number=pr_num,
                        author=author,
                    )
                )

    return events


def _semantic_learned_equal(a: LearnedConfig | None, b: LearnedConfig) -> bool:
    if a is None:
        return False
    return (
        a.suppressed_categories == b.suppressed_categories
        and a.collapsed_categories == b.collapsed_categories
        and a.suppressed_rules == b.suppressed_rules
        and a.rules == b.rules
    )


def build_learned_proposal(
    events: Sequence[FeedbackEvent],
    *,
    repo_slug: str,
    base_branch: str = "main",
    existing_config: LearnedConfig | None = None,
    previous_yaml: str = "",
    min_samples: int = 5,
    suppress_threshold: float = 0.70,
    collapse_threshold: float = 0.45,
) -> tuple[LearnedConfig, LearnedProposal]:
    """Generate a human-auditable PR proposal modifying `.proveit/learned.yml`."""
    new_cfg = aggregate_feedback(
        events,
        min_samples=min_samples,
        suppress_threshold=suppress_threshold,
        collapse_threshold=collapse_threshold,
    )
    new_yaml = dump_learned_yaml(new_cfg)
    has_changes = not _semantic_learned_equal(existing_config, new_cfg)
    digest = hashlib.sha256(new_yaml.encode("utf-8")).hexdigest()[:8]
    head_branch = f"proveit/learned-update-{digest}"

    diff_text = "".join(
        difflib.unified_diff(
            previous_yaml.splitlines(keepends=True),
            new_yaml.splitlines(keepends=True),
            fromfile="a/.proveit/learned.yml",
            tofile="b/.proveit/learned.yml",
        )
    )

    lines = [
        "## ProveIt Feedback Learning Proposal",
        "",
        (
            f"Aggregated **{new_cfg.source_events_count}** feedback events "
            f"(minimum `{new_cfg.min_samples_threshold}` samples per category/rule)."
        ),
        "",
        "### Proposed Changes",
    ]
    if new_cfg.rules:
        for rule in new_cfg.rules:
            target = f"`{rule.rule_id}`" if rule.rule_id else f"category `{rule.category}`"
            lines.append(
                f"- **{rule.action.value}** {target} (`{rule.negative_rate:.0%}` negative over "
                f"`n={rule.samples}`): {rule.reason}"
            )
    else:
        lines.append("- No categories or rules exceeded suppression/collapse thresholds.")

    if diff_text:
        lines.extend(
            ["", "### `.proveit/learned.yml` Diff", "", "```diff", diff_text.strip(), "```"]
        )
    lines.extend(
        [
            "",
            "> Maintainer review required: ProveIt never auto-merges learned rule updates.",
        ]
    )

    title = (
        f"chore(proveit): update .proveit/learned.yml ({len(new_cfg.rules)} rule change(s))"
        if new_cfg.rules
        else "chore(proveit): refresh .proveit/learned.yml feedback stats"
    )
    proposal = LearnedProposal(
        repo_slug=repo_slug,
        base_branch=base_branch,
        head_branch=head_branch,
        title=title,
        body_markdown="\n".join(lines),
        learned_yaml=new_yaml,
        previous_yaml=previous_yaml,
        has_changes=has_changes,
    )
    return new_cfg, proposal


def submit_learned_pr(gh_client: GitHubRESTClient, proposal: LearnedProposal) -> str:
    """Create a branch, commit `.proveit/learned.yml`, and open a PR for maintainer approval."""
    base_sha = gh_client.get_branch_sha(proposal.repo_slug, proposal.base_branch)
    gh_client.create_branch(proposal.repo_slug, proposal.head_branch, base_sha)
    existing_sha = gh_client.get_file_sha(
        proposal.repo_slug, proposal.file_path, ref=proposal.head_branch
    )
    gh_client.create_or_update_file(
        proposal.repo_slug,
        proposal.file_path,
        content_text=proposal.learned_yaml,
        message=proposal.title,
        branch=proposal.head_branch,
        sha=existing_sha,
    )
    return gh_client.create_pull_request(
        proposal.repo_slug,
        title=proposal.title,
        body=proposal.body_markdown,
        head=proposal.head_branch,
        base=proposal.base_branch,
    )
