"""Git diff parsing, line mapping, worktrees, filters, blame, and history helpers."""

from __future__ import annotations

from proveit.git.diff import apply_file_diff, parse_unified_diff
from proveit.git.filters import FilterConfig, filter_file_diffs
from proveit.git.models import (
    BlameLine,
    ChangeKind,
    CommitInfo,
    DiffHunk,
    DiffLine,
    DiffLineKind,
    DiffSummary,
    FileDiff,
    FileFilterReason,
    FilteredFile,
)
from proveit.git.repo import (
    GitError,
    GitRepo,
    ensure_proveit_gitignore,
    sanitize_rel_path,
    validate_git_ref,
)

__all__ = [
    "BlameLine",
    "ChangeKind",
    "CommitInfo",
    "DiffHunk",
    "DiffLine",
    "DiffLineKind",
    "DiffSummary",
    "FileDiff",
    "FileFilterReason",
    "FilterConfig",
    "FilteredFile",
    "GitError",
    "GitRepo",
    "apply_file_diff",
    "ensure_proveit_gitignore",
    "filter_file_diffs",
    "parse_unified_diff",
    "sanitize_rel_path",
    "validate_git_ref",
]
