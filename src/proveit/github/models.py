"""Pydantic models for GitHub REST responses, slash commands, and Action outputs."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class SlashCommandKind(StrEnum):
    """Supported `/proveit` comment commands in GitHub issues and PRs."""

    ASK = "ask"
    REVIEW = "review"


class ParsedSlashCommand(BaseModel):
    """Parsed `/proveit ask ...` or `/proveit review` comment directive."""

    model_config = ConfigDict(frozen=True)

    kind: SlashCommandKind
    argument: str = ""
    raw_line: str = ""


class GitHubComment(BaseModel):
    """GitHub issue/PR top-level comment."""

    model_config = ConfigDict(frozen=True)

    id: int
    body: str
    user_login: str = ""
    author_association: str = "NONE"
    html_url: str = ""


class GitHubReviewComment(BaseModel):
    """GitHub inline PR review comment attached to a file path and line."""

    model_config = ConfigDict(frozen=True)

    id: int
    path: str
    line: int | None = None
    body: str = ""


class GitHubPullRequest(BaseModel):
    """Minimal pull request metadata needed for same-repo check & commenting."""

    model_config = ConfigDict(frozen=True)

    number: int
    title: str = ""
    body: str = ""
    base_ref: str
    base_sha: str
    head_ref: str
    head_sha: str
    base_repo_full_name: str
    head_repo_full_name: str

    @property
    def is_same_repo(self) -> bool:
        """Return True iff head branch lives in the base repository (not an external fork)."""
        return (
            bool(self.base_repo_full_name)
            and self.base_repo_full_name.strip().lower() == self.head_repo_full_name.strip().lower()
        )


class ActionResult(BaseModel):
    """Structured outcome emitted by `run_github_action_event` and written to GITHUB_OUTPUT."""

    model_config = ConfigDict(frozen=True)

    mode: str
    pr_number: int | None = None
    findings_count: int = 0
    proven_count: int = 0
    confirmed_count: int = 0
    cost_usd: float = 0.0
    summary_comment_id: int | None = None
    summary_updated_in_place: bool = False
    inline_comments_posted: int = 0
    inline_comments_skipped_dedupe: int = 0
    skipped_reason: str = ""
