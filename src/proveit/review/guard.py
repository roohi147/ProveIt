"""Deterministic hallucination guard for review findings (spec 5.7)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from proveit.codegraph.graph import CodeGraph
from proveit.git.models import ChangeKind, FileDiff
from proveit.git.repo import GitError, sanitize_rel_path
from proveit.review.models import (
    DEFAULT_REVIEW_CATEGORIES,
    DiffSide,
    DiscardedFinding,
    DraftReviewFinding,
    ReviewCategory,
)


def _lines_match_snippet(
    lines: Sequence[str], start_line: int, end_line: int, snippet: str
) -> bool:
    """Verify `snippet` exists verbatim (trimmed per-line) inside `lines[start_line-1:end_line]`."""
    selected = list(lines[start_line - 1 : end_line])
    if not selected:
        return False

    # 1. Exact substring match against raw line block.
    raw_block = "\n".join(selected)
    raw_snip = snippet.replace("\r\n", "\n").strip("\n")
    if raw_snip and raw_snip in raw_block:
        return True

    # 2. Exact line-by-line trimmed match against contiguous non-empty lines inside the span
    #    (resilient to indentation/tab formatting only; rejects any altered token/number/name).
    snip_lines = [line.strip() for line in raw_snip.split("\n") if line.strip()]
    if not snip_lines:
        return False
    block_trimmed = [line.strip() for line in selected if line.strip()]
    window = len(snip_lines)
    if window <= len(block_trimmed):
        for offset in range(len(block_trimmed) - window + 1):
            if block_trimmed[offset : offset + window] == snip_lines:
                return True

    # 3. Single-line trimmed substring match (when snippet quotes one statement/expression).
    if len(snip_lines) == 1:
        needle = snip_lines[0]
        if any(needle in blk_line for blk_line in block_trimmed):
            return True

    return False


def validate_draft_finding(
    draft: DraftReviewFinding,
    *,
    diffs_by_path: Mapping[str, FileDiff],
    head_files: Mapping[str, Sequence[str]],
    base_files: Mapping[str, Sequence[str]],
    code_graph: CodeGraph | None = None,
    allowed_categories: Sequence[ReviewCategory] = DEFAULT_REVIEW_CATEGORIES,
    allow_non_diff_files: bool = False,
) -> tuple[ReviewCategory | None, str]:
    """Deterministically verify a candidate finding against repository files and diff scope.

    Returns `(parsed_category, "")` when valid, or `(None, rejection_reason)` when invalid.
    """
    try:
        parsed_cat = ReviewCategory(draft.category.strip().lower())
    except ValueError:
        return None, f"unsupported_category:{draft.category}"

    if parsed_cat not in allowed_categories:
        return None, f"disallowed_category:{parsed_cat.value}"

    if draft.end_line < draft.start_line or draft.start_line < 1:
        return None, f"invalid_line_range:{draft.start_line}-{draft.end_line}"

    if not draft.quoted_snippet.strip():
        return None, "empty_quoted_snippet"

    try:
        rel_path = sanitize_rel_path(draft.file)
    except GitError as exc:
        return None, f"invalid_file_path:{exc}"

    file_diff = diffs_by_path.get(rel_path)
    if not allow_non_diff_files and file_diff is None:
        return None, f"file_not_in_reviewed_diff:{rel_path}"

    if draft.side == DiffSide.HEAD:
        if file_diff is not None and file_diff.change_kind == ChangeKind.DELETED:
            return None, f"head_cited_for_deleted_file:{rel_path}"
        lines = head_files.get(rel_path)
    else:
        if file_diff is not None and file_diff.change_kind == ChangeKind.ADDED:
            return None, f"base_cited_for_added_file:{rel_path}"
        lines = base_files.get(rel_path)

    if lines is None:
        return None, f"file_missing_at_{draft.side.value}:{rel_path}"

    if draft.end_line > len(lines):
        return (
            None,
            f"line_range_out_of_bounds:{draft.start_line}-{draft.end_line}>len({len(lines)})",
        )

    if not _lines_match_snippet(lines, draft.start_line, draft.end_line, draft.quoted_snippet):
        return None, "quoted_snippet_mismatch"

    if draft.symbol and draft.side == DiffSide.HEAD and code_graph is not None:
        file_syms = code_graph.symbols_by_file.get(rel_path, ())
        if file_syms:
            matching_syms = [
                sym
                for sym in file_syms
                if (
                    sym.name == draft.symbol
                    or sym.qualified_name == draft.symbol
                    or sym.qualified_name.endswith(f".{draft.symbol}")
                )
                and sym.start_line <= draft.end_line
                and draft.start_line <= sym.end_line
            ]
            # Allow references inside module/class span only if the symbol token actually appears.
            block_text = "\n".join(lines[draft.start_line - 1 : draft.end_line])
            if not matching_syms and draft.symbol not in block_text:
                return None, f"symbol_not_at_cited_lines:{draft.symbol}"

    return parsed_cat, ""


def filter_hallucinated_findings(
    drafts: Sequence[DraftReviewFinding],
    *,
    diffs: Sequence[FileDiff],
    head_texts: Mapping[str, str],
    base_texts: Mapping[str, str],
    code_graph: CodeGraph | None = None,
    allowed_categories: Sequence[ReviewCategory] = DEFAULT_REVIEW_CATEGORIES,
    allow_non_diff_files: bool = False,
) -> tuple[list[tuple[DraftReviewFinding, ReviewCategory]], list[DiscardedFinding]]:
    """Run deterministic hallucination guard over `drafts`, returning `(kept, discarded)`."""
    diffs_by_path: dict[str, FileDiff] = {}
    for fd in diffs:
        key = fd.new_path if fd.new_path is not None else fd.old_path
        if key:
            diffs_by_path[key.replace("\\", "/")] = fd
        if fd.old_path and fd.old_path != key:
            diffs_by_path[fd.old_path.replace("\\", "/")] = fd

    head_lines = {
        k.replace("\\", "/"): text.replace("\r\n", "\n").splitlines()
        for k, text in head_texts.items()
    }
    base_lines = {
        k.replace("\\", "/"): text.replace("\r\n", "\n").splitlines()
        for k, text in base_texts.items()
    }

    kept: list[tuple[DraftReviewFinding, ReviewCategory]] = []
    discarded: list[DiscardedFinding] = []
    for draft in drafts:
        parsed_cat, reason = validate_draft_finding(
            draft,
            diffs_by_path=diffs_by_path,
            head_files=head_lines,
            base_files=base_lines,
            code_graph=code_graph,
            allowed_categories=allowed_categories,
            allow_non_diff_files=allow_non_diff_files,
        )
        if parsed_cat is None:
            discarded.append(DiscardedFinding(draft=draft, reason=reason))
        else:
            kept.append((draft, parsed_cat))

    return kept, discarded
