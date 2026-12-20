"""Property-based and unit tests for unified diff parsing and line mapping."""

from __future__ import annotations

import difflib

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from proveit.git.diff import apply_file_diff, parse_unified_diff
from proveit.git.models import ChangeKind, FileDiff

_LINE_STRATEGY = st.text(
    alphabet=st.characters(min_codepoint=32, max_codepoint=126),
    min_size=0,
    max_size=40,
)


def _make_git_diff(old_lines: list[str], new_lines: list[str], path: str = "sample.py") -> str:
    old_seq = [f"{line}\n" for line in old_lines]
    new_seq = [f"{line}\n" for line in new_lines]
    diff_lines = list(
        difflib.unified_diff(
            old_seq,
            new_seq,
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=2,
        )
    )
    if not diff_lines:
        return ""
    return f"diff --git a/{path} b/{path}\n" + "".join(diff_lines)


@given(
    old_lines=st.lists(_LINE_STRATEGY, min_size=1, max_size=30),
    new_lines=st.lists(_LINE_STRATEGY, min_size=1, max_size=30),
)
@settings(max_examples=120, deadline=None)
def test_diff_roundtrip_and_line_mapping_invariants(
    old_lines: list[str],
    new_lines: list[str],
) -> None:
    diff_text = _make_git_diff(old_lines, new_lines)
    parsed = parse_unified_diff(diff_text)

    if old_lines == new_lines:
        assert parsed == []
        return

    assert len(parsed) == 1
    file_diff = parsed[0]
    assert file_diff.change_kind == ChangeKind.MODIFIED
    assert apply_file_diff(old_lines, file_diff) == new_lines

    matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines, autojunk=False)
    surviving_pairs: list[tuple[int, int]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                old_no = i1 + offset + 1
                new_no = j1 + offset + 1
                surviving_pairs.append((old_no, new_no))
                assert file_diff.map_old_to_new(old_no) == new_no
                assert file_diff.map_new_to_old(new_no) == old_no
        elif tag in ("delete", "replace"):
            for old_no in range(i1 + 1, i2 + 1):
                assert file_diff.map_old_to_new(old_no) is None
        if tag in ("insert", "replace"):
            for new_no in range(j1 + 1, j2 + 1):
                assert file_diff.map_new_to_old(new_no) is None
                assert file_diff.is_new_line_changed(new_no)

    # Surviving lines remain strictly monotonic.
    mapped_new = [file_diff.map_old_to_new(old_no) for old_no, _ in surviving_pairs]
    assert all(val is not None for val in mapped_new)
    concrete = [val for val in mapped_new if val is not None]
    assert concrete == sorted(concrete)
    assert len(set(concrete)) == len(concrete)


def test_parse_empty_diff() -> None:
    assert parse_unified_diff("") == []
    assert parse_unified_diff("   \n\t\n") == []


def test_multiple_hunks_and_outside_hunk_mapping() -> None:
    old_lines = [f"line {i}" for i in range(1, 21)]
    new_lines = list(old_lines)
    # Insert 2 lines after line 2, and delete line 18.
    new_lines.insert(2, "added a")
    new_lines.insert(3, "added b")
    del new_lines[19]  # originally line 18 (index 17 + 2 inserted = 19)

    diff_text = _make_git_diff(old_lines, new_lines)
    parsed = parse_unified_diff(diff_text)
    assert len(parsed) == 1
    fd = parsed[0]

    # Line 1 is before hunk 1 -> unchanged.
    assert fd.map_old_to_new(1) == 1
    assert fd.map_new_to_old(1) == 1

    # Line 10 is between hunk 1 and hunk 2 -> shifted by +2.
    assert fd.map_old_to_new(10) == 12
    assert fd.map_new_to_old(12) == 10

    # Line 20 is after hunk 2 (+2 - 1 = +1).
    assert fd.map_old_to_new(20) == 21
    assert fd.map_new_to_old(21) == 20

    # Deleted line 18 maps to None; added lines 3..4 map to None in reverse.
    assert fd.map_old_to_new(18) is None
    assert fd.map_new_to_old(3) is None
    assert fd.map_new_to_old(4) is None
    assert fd.changed_new_line_ranges() == [(3, 4)]


def test_added_deleted_and_binary_file_mapping() -> None:
    diff_text = (
        "diff --git a/new.py b/new.py\n"
        "new file mode 100644\n"
        "index 0000000..1111111\n"
        "--- /dev/null\n"
        "+++ b/new.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+def f():\n"
        "+    return 1\n"
        "diff --git a/old.py b/old.py\n"
        "deleted file mode 100644\n"
        "index 1111111..0000000\n"
        "--- a/old.py\n"
        "+++ /dev/null\n"
        "@@ -1,2 +0,0 @@\n"
        "-def g():\n"
        "-    return 2\n"
        "diff --git a/img.png b/img.png\n"
        "Binary files a/img.png and b/img.png differ\n"
    )
    files = parse_unified_diff(diff_text)
    assert [f.change_kind for f in files] == [
        ChangeKind.ADDED,
        ChangeKind.DELETED,
        ChangeKind.BINARY,
    ]
    added, deleted, binary = files
    assert added.old_path is None and added.new_path == "new.py"
    assert added.added_count == 2
    assert added.map_new_to_old(1) is None
    assert added.map_old_to_new(1) is None

    assert deleted.old_path == "old.py" and deleted.new_path is None
    assert deleted.removed_count == 2
    assert deleted.map_old_to_new(1) is None
    assert apply_file_diff(["def g():", "    return 2"], deleted) == []

    assert binary.is_binary
    assert binary.map_old_to_new(1) is None
    assert FileDiff(old_path=None, new_path=None, change_kind=ChangeKind.MODIFIED).path == ""
    assert deleted.removed_old_lines() == {1, 2}
    with pytest.raises(ValueError, match="binary"):
        apply_file_diff([], binary)


def test_zero_context_pure_insertion_and_pure_deletion_mapping() -> None:
    # Pure insertion at top (@@ -0,0 +1,2 @@) and pure deletion after line 3 (@@ -4,2 +5,0 @@)
    diff_text = (
        "diff --git a/sample.py b/sample.py\n"
        "--- a/sample.py\n"
        "+++ b/sample.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+top1\n"
        "+top2\n"
        "@@ -4,2 +5,0 @@\n"
        "-drop1\n"
        "-drop2\n"
    )
    parsed = parse_unified_diff(diff_text)
    assert len(parsed) == 1
    fd = parsed[0]
    old_lines = ["a", "b", "c", "drop1", "drop2", "tail"]
    assert apply_file_diff(old_lines, fd) == ["top1", "top2", "a", "b", "c", "tail"]

    assert fd.map_old_to_new(1) == 3
    assert fd.map_old_to_new(4) is None
    assert fd.map_old_to_new(6) == 6
    assert fd.map_new_to_old(1) is None
    assert fd.map_new_to_old(3) == 1
    assert fd.map_new_to_old(6) == 6
    assert fd.map_old_to_new(0) is None
    assert fd.map_new_to_old(0) is None
