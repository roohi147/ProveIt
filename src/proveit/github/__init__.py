"""GitHub REST integration and Docker Action runner."""

from __future__ import annotations

from proveit.github.action import (
    PROVEIT_SUMMARY_MARKER,
    extract_posted_fingerprints,
    fingerprint_marker,
    parse_slash_command,
    publish_review_to_pr,
    run_github_action_event,
    write_github_outputs,
)
from proveit.github.client import GitHubAPIError, GitHubRESTClient
from proveit.github.models import (
    ActionResult,
    GitHubComment,
    GitHubPullRequest,
    GitHubReviewComment,
    ParsedSlashCommand,
    SlashCommandKind,
)

__all__ = [
    "PROVEIT_SUMMARY_MARKER",
    "ActionResult",
    "GitHubAPIError",
    "GitHubComment",
    "GitHubPullRequest",
    "GitHubRESTClient",
    "GitHubReviewComment",
    "ParsedSlashCommand",
    "SlashCommandKind",
    "extract_posted_fingerprints",
    "fingerprint_marker",
    "parse_slash_command",
    "publish_review_to_pr",
    "run_github_action_event",
    "write_github_outputs",
]
