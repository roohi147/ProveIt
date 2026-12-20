"""Pydantic models for transparent feedback learning and `.proveit/learned.yml` (N8)."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class FeedbackSignal(StrEnum):
    """Supported maintainer feedback signals on ProveIt answers and review comments."""

    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    RESOLVED_NO_CHANGE = "resolved_no_change"


class FeedbackAction(StrEnum):
    """Policy action derived transparently from aggregated maintainer reactions."""

    KEEP = "keep"
    COLLAPSE = "collapse"
    SUPPRESS_CATEGORY = "suppress_category"
    SUPPRESS_RULE = "suppress_rule"


class FeedbackEvent(BaseModel):
    """Single observed maintainer reaction or thread-resolution signal."""

    model_config = ConfigDict(frozen=True)

    event_id: str
    repo: str
    target_kind: str = "review"  # "review" | "ask"
    category: str
    rule_id: str | None = None
    signal: FeedbackSignal
    comment_id: int | None = None
    pr_number: int | None = None
    author: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class CategoryRuleStat(BaseModel):
    """Aggregated counts and recommended action for one `(target_kind, category, rule_id)`."""

    model_config = ConfigDict(frozen=True)

    target_kind: str
    category: str
    rule_id: str | None = None
    thumbs_up: int = 0
    thumbs_down: int = 0
    resolved_no_change: int = 0
    total: int = 0
    negative_rate: float = 0.0
    action: FeedbackAction = FeedbackAction.KEEP
    reason: str = ""


class LearnedRuleEntry(BaseModel):
    """Human-readable rule entry committed to `.proveit/learned.yml`."""

    model_config = ConfigDict(frozen=True)

    target_kind: str
    category: str
    rule_id: str | None = None
    action: FeedbackAction
    negative_rate: float
    samples: int
    reason: str


class LearnedConfig(BaseModel):
    """Schema for `.proveit/learned.yml` (human-editable, PR-proposed, no hidden state)."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    min_samples_threshold: int = Field(default=5, ge=1)
    suppress_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    collapse_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    source_events_count: int = 0
    suppressed_categories: tuple[str, ...] = ()
    collapsed_categories: tuple[str, ...] = ()
    suppressed_rules: tuple[str, ...] = ()
    stats: tuple[CategoryRuleStat, ...] = ()
    rules: tuple[LearnedRuleEntry, ...] = ()


class LearnedProposal(BaseModel):
    """Pull-request proposal updating `.proveit/learned.yml` for maintainer approval."""

    model_config = ConfigDict(frozen=True)

    repo_slug: str
    base_branch: str
    head_branch: str
    file_path: str = ".proveit/learned.yml"
    title: str
    body_markdown: str
    learned_yaml: str
    previous_yaml: str = ""
    has_changes: bool = False
