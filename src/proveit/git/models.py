"""Pydantic models for git diffs, line mappings, blame, commits, and diff filters."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class ChangeKind(StrEnum):
    """Type of change represented by a FileDiff."""

    ADDED = "ADDED"
    MODIFIED = "MODIFIED"
    DELETED = "DELETED"
    RENAMED = "RENAMED"
    BINARY = "BINARY"


class DiffLineKind(StrEnum):
    """Line classification within a unified diff hunk."""

    CONTEXT = "context"
    ADDED = "added"
    REMOVED = "removed"


class DiffLine(BaseModel):
    """Single line inside a unified diff hunk."""

    model_config = ConfigDict(frozen=True)

    kind: DiffLineKind
    old_line: int | None
    new_line: int | None
    text: str


class DiffHunk(BaseModel):
    """Contiguous hunk inside a unified diff."""

    model_config = ConfigDict(frozen=True)

    old_start: int
    old_length: int
    new_start: int
    new_length: int
    header: str = ""
    lines: tuple[DiffLine, ...] = ()

    def added_new_lines(self) -> set[int]:
        """Return 1-indexed new-file line numbers added in this hunk."""
        return {
            line.new_line
            for line in self.lines
            if line.kind == DiffLineKind.ADDED and line.new_line is not None
        }

    def removed_old_lines(self) -> set[int]:
        """Return 1-indexed old-file line numbers removed in this hunk."""
        return {
            line.old_line
            for line in self.lines
            if line.kind == DiffLineKind.REMOVED and line.old_line is not None
        }

    def map_old_to_new(self, old_line: int) -> int | None:
        """Map an old-file line inside this hunk to its new-file line, or None if removed."""
        for line in self.lines:
            if line.old_line == old_line:
                return line.new_line if line.kind == DiffLineKind.CONTEXT else None
        return None

    def map_new_to_old(self, new_line: int) -> int | None:
        """Map a new-file line inside this hunk to its old-file line, or None if added."""
        for line in self.lines:
            if line.new_line == new_line:
                return line.old_line if line.kind == DiffLineKind.CONTEXT else None
        return None


class FileDiff(BaseModel):
    """Parsed diff and line-mapping helpers for a single changed file."""

    model_config = ConfigDict(frozen=True)

    old_path: str | None
    new_path: str | None
    change_kind: ChangeKind
    is_binary: bool = False
    hunks: tuple[DiffHunk, ...] = ()

    @property
    def path(self) -> str:
        """Primary path for display/indexing (prefers new_path over old_path)."""
        if self.new_path is not None:
            return self.new_path
        if self.old_path is not None:
            return self.old_path
        return ""

    @property
    def added_count(self) -> int:
        """Number of added lines across all hunks."""
        return sum(
            1 for hunk in self.hunks for line in hunk.lines if line.kind == DiffLineKind.ADDED
        )

    @property
    def removed_count(self) -> int:
        """Number of removed lines across all hunks."""
        return sum(
            1 for hunk in self.hunks for line in hunk.lines if line.kind == DiffLineKind.REMOVED
        )

    def added_new_lines(self) -> set[int]:
        """Return all 1-indexed new-file line numbers added across hunks."""
        result: set[int] = set()
        for hunk in self.hunks:
            result.update(hunk.added_new_lines())
        return result

    def removed_old_lines(self) -> set[int]:
        """Return all 1-indexed old-file line numbers removed across hunks."""
        result: set[int] = set()
        for hunk in self.hunks:
            result.update(hunk.removed_old_lines())
        return result

    def changed_new_line_ranges(self) -> list[tuple[int, int]]:
        """Return sorted inclusive `(start, end)` ranges of added lines in the new file."""
        sorted_lines = sorted(self.added_new_lines())
        if not sorted_lines:
            return []
        ranges: list[tuple[int, int]] = []
        start = prev = sorted_lines[0]
        for line_no in sorted_lines[1:]:
            if line_no == prev + 1:
                prev = line_no
            else:
                ranges.append((start, prev))
                start = prev = line_no
        ranges.append((start, prev))
        return ranges

    def is_new_line_changed(self, new_line: int) -> bool:
        """Return True if `new_line` was added in this diff."""
        return new_line in self.added_new_lines()

    def map_old_to_new(self, old_line: int) -> int | None:
        """Map an old-file 1-indexed line number to the new file, or None if deleted/removed."""
        if old_line < 1 or self.change_kind == ChangeKind.DELETED or self.is_binary:
            return None
        if self.change_kind == ChangeKind.ADDED:
            return None

        cumulative_delta = 0
        for hunk in self.hunks:
            if hunk.old_length == 0:
                # Pure insertion after `hunk.old_start` (or at top when old_start == 0).
                if old_line <= hunk.old_start:
                    return old_line + cumulative_delta
                cumulative_delta += hunk.new_length
                continue

            hunk_old_end = hunk.old_start + hunk.old_length - 1
            if old_line < hunk.old_start:
                return old_line + cumulative_delta
            if hunk.old_start <= old_line <= hunk_old_end:
                return hunk.map_old_to_new(old_line)
            cumulative_delta += hunk.new_length - hunk.old_length

        return old_line + cumulative_delta

    def map_new_to_old(self, new_line: int) -> int | None:
        """Map a new-file 1-indexed line number to the old file, or None if added."""
        if new_line < 1 or self.change_kind == ChangeKind.ADDED or self.is_binary:
            return None
        if self.change_kind == ChangeKind.DELETED:
            return None

        cumulative_delta = 0
        for hunk in self.hunks:
            if hunk.new_length == 0:
                # Pure deletion after `hunk.new_start` (or at top when new_start == 0).
                if new_line <= hunk.new_start:
                    return new_line - cumulative_delta
                cumulative_delta -= hunk.old_length
                continue

            hunk_new_end = hunk.new_start + hunk.new_length - 1
            if new_line < hunk.new_start:
                return new_line - cumulative_delta
            if hunk.new_start <= new_line <= hunk_new_end:
                return hunk.map_new_to_old(new_line)
            cumulative_delta += hunk.new_length - hunk.old_length

        return new_line - cumulative_delta


class FileFilterReason(StrEnum):
    """Why a file diff was excluded from review context."""

    BINARY = "binary"
    LOCKFILE = "lockfile"
    VENDORED = "vendored"
    GENERATED = "generated"
    IGNORE_GLOB = "ignore_glob"
    FILE_TOO_LARGE = "file_too_large"
    DIFF_LIMIT_REACHED = "diff_limit_reached"


class FilteredFile(BaseModel):
    """Record of a file skipped by diff filtering."""

    model_config = ConfigDict(frozen=True)

    path: str
    reason: FileFilterReason
    detail: str


class DiffSummary(BaseModel):
    """Complete diff package between two git commits."""

    model_config = ConfigDict(frozen=True)

    base_sha: str
    head_sha: str
    files: tuple[FileDiff, ...]
    skipped: tuple[FilteredFile, ...] = ()

    @property
    def total_added(self) -> int:
        """Total added lines across kept files."""
        return sum(f.added_count for f in self.files)

    @property
    def total_removed(self) -> int:
        """Total removed lines across kept files."""
        return sum(f.removed_count for f in self.files)


class BlameLine(BaseModel):
    """Per-line attribution from `git blame --porcelain`."""

    model_config = ConfigDict(frozen=True)

    commit_sha: str
    author: str
    author_email: str
    timestamp: int
    orig_line: int
    final_line: int
    text: str


class CommitInfo(BaseModel):
    """Metadata for a single git commit from `git log`."""

    model_config = ConfigDict(frozen=True)

    sha: str
    author_name: str
    author_email: str
    authored_at: str
    subject: str
    body: str = ""
    files: tuple[str, ...] = ()
