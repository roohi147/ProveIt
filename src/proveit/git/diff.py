"""Unified diff parsing and reconstruction helpers backed by unidiff."""

from __future__ import annotations

from collections.abc import Sequence

from unidiff.patch import Hunk, Line, PatchedFile, PatchSet

from proveit.git.models import ChangeKind, DiffHunk, DiffLine, DiffLineKind, FileDiff


def _normalize_diff_path(raw_path: str, prefix: str) -> str | None:
    """Normalize a diff path from `unidiff`, turning `/dev/null` into None."""
    cleaned = raw_path.strip()
    if cleaned == "/dev/null":
        return None
    if cleaned.startswith(prefix):
        cleaned = cleaned[len(prefix) :]
    return cleaned.replace("\\", "/")


def _classify_file(patched: PatchedFile, old_path: str | None, new_path: str | None) -> ChangeKind:
    if patched.is_binary_file:
        return ChangeKind.BINARY
    if patched.is_rename or (
        old_path is not None and new_path is not None and old_path != new_path
    ):
        return ChangeKind.RENAMED
    if patched.is_added_file or old_path is None:
        return ChangeKind.ADDED
    if patched.is_removed_file or new_path is None:
        return ChangeKind.DELETED
    return ChangeKind.MODIFIED


def _convert_line(line: Line) -> DiffLine:
    if line.is_added:
        kind = DiffLineKind.ADDED
    elif line.is_removed:
        kind = DiffLineKind.REMOVED
    else:
        kind = DiffLineKind.CONTEXT

    # Strip trailing newline only; preserve indentation and internal whitespace.
    text = line.value.rstrip("\r\n")
    return DiffLine(
        kind=kind,
        old_line=line.source_line_no,
        new_line=line.target_line_no,
        text=text,
    )


def _convert_hunk(hunk: Hunk) -> DiffHunk:
    lines = tuple(_convert_line(line) for line in hunk)
    return DiffHunk(
        old_start=hunk.source_start,
        old_length=hunk.source_length,
        new_start=hunk.target_start,
        new_length=hunk.target_length,
        header=hunk.section_header or "",
        lines=lines,
    )


def parse_unified_diff(diff_text: str) -> list[FileDiff]:
    """Parse a unified git diff string into structured `FileDiff` objects."""
    if not diff_text.strip():
        return []

    patch_set = PatchSet(diff_text)
    results: list[FileDiff] = []
    for patched in patch_set:
        old_path = _normalize_diff_path(patched.source_file, "a/")
        new_path = _normalize_diff_path(patched.target_file, "b/")
        kind = _classify_file(patched, old_path, new_path)
        hunks = tuple(_convert_hunk(hunk) for hunk in patched)
        results.append(
            FileDiff(
                old_path=old_path,
                new_path=new_path,
                change_kind=kind,
                is_binary=bool(patched.is_binary_file),
                hunks=hunks,
            )
        )
    return results


def apply_file_diff(old_lines: Sequence[str], file_diff: FileDiff) -> list[str]:
    """Reconstruct new-file lines by applying `file_diff` to `old_lines` (text diffs)."""
    if file_diff.is_binary:
        raise ValueError(f"Cannot apply text diff to binary file: {file_diff.path}")
    if file_diff.change_kind == ChangeKind.DELETED:
        return []

    out: list[str] = []
    old_cursor = 1  # 1-indexed position in `old_lines`
    for hunk in file_diff.hunks:
        if hunk.old_length > 0:
            while old_cursor < hunk.old_start:
                out.append(old_lines[old_cursor - 1])
                old_cursor += 1
        else:
            # Pure insertion: copy up through `hunk.old_start` before inserting.
            while old_cursor <= hunk.old_start:
                out.append(old_lines[old_cursor - 1])
                old_cursor += 1

        for line in hunk.lines:
            if line.kind == DiffLineKind.CONTEXT:
                out.append(old_lines[old_cursor - 1])
                old_cursor += 1
            elif line.kind == DiffLineKind.REMOVED:
                old_cursor += 1
            elif line.kind == DiffLineKind.ADDED:
                out.append(line.text)

    while old_cursor <= len(old_lines):
        out.append(old_lines[old_cursor - 1])
        old_cursor += 1

    return out
