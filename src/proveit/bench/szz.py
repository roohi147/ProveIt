"""SZZ bug-fix commit mining and clean commit extraction for ProveBench."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence

from proveit.bench.models import (
    BenchCase,
    BenchCaseSource,
    CutoffSplit,
    GroundTruthSpan,
)
from proveit.codegraph.graph import is_test_file
from proveit.git.diff import parse_unified_diff
from proveit.git.models import ChangeKind, CommitInfo
from proveit.git.repo import GitError, GitRepo

_BUGFIX_RE = re.compile(
    r"(?:\b(?:fix(?:es|ed|ing)?|bug(?:fix)?|defect|regression|crash(?:es|ed)?|"
    r"panic|leak(?:s|ed)?|race|overflow|null|none|off[- ]by[- ]one|broken|"
    r"prevent|resolve[sd]?|closes?)\b|"
    r"(?:^|\s)fix\([^)]+\):|(?:^|\s)fix:)",
    re.IGNORECASE,
)
_IGNORE_SUBJECT_RE = re.compile(
    r"^(?:revert\b|merge\b|chore\(release\)|bump\b|docs?:|style:|ci:)",
    re.IGNORECASE,
)
_CLEAN_HINT_RE = re.compile(
    r"^(?:docs?|refactor|typing|types?|chore|test|tests|ci|build)\b(?:\([^)]+\))?:",
    re.IGNORECASE,
)


def is_bugfix_commit(commit: CommitInfo) -> bool:
    """Return True if commit subject/body looks like a bug-fix commit (not revert/docs)."""
    subj = commit.subject.strip()
    if not subj or _IGNORE_SUBJECT_RE.match(subj):
        return False
    combined = f"{subj}\n{commit.body}"
    return bool(_BUGFIX_RE.search(combined))


def _is_trivial_python_line(line: str) -> bool:
    """Ignore blank lines and comment-only lines during SZZ blame attribution."""
    stripped = line.strip()
    return not stripped or stripped.startswith("#")


def _cutoff_split_for_date(iso_date: str, cutoff_date: str) -> CutoffSplit:
    if not iso_date or len(iso_date) < 10:
        return CutoffSplit.UNKNOWN
    day = iso_date[:10]
    return CutoffSplit.AFTER_CUTOFF if day >= cutoff_date[:10] else CutoffSplit.BEFORE_CUTOFF


def _coalesce_spans(file_lines: dict[str, set[int]]) -> tuple[GroundTruthSpan, ...]:
    spans: list[GroundTruthSpan] = []
    for path in sorted(file_lines):
        ordered = sorted(ln for ln in file_lines[path] if ln >= 1)
        if not ordered:
            continue
        start = ordered[0]
        prev = ordered[0]
        for ln in ordered[1:]:
            if ln <= prev + 1:
                prev = ln
            else:
                spans.append(GroundTruthSpan(file=path, start_line=start, end_line=prev))
                start = ln
                prev = ln
        spans.append(GroundTruthSpan(file=path, start_line=start, end_line=prev))
    return tuple(spans)


def _read_texts_safe(repo: GitRepo, sha: str, paths: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(set(paths)):
        try:
            out[p] = repo.read_text_at_sha(sha, p)
        except GitError:
            continue
    return out


def mine_szz_cases(
    repo: GitRepo,
    *,
    repo_name: str,
    license_name: str,
    rev: str = "HEAD",
    cutoff_date: str = "2025-03-01",
    max_commits: int = 200,
    max_cases: int = 20,
) -> tuple[list[BenchCase], list[str]]:
    """Mine bug-fix commits and blame bug-introducing commits via SZZ.

    Steps per bug-fix commit:
    1. Filter commit history for bug-fix keywords/trailers (`fix`, `Fixes #...`).
    2. Inspect diff between fix parent and fix commit on non-test `.py` files.
    3. Discard whitespace-only and comment-only lines.
    4. Run `git blame -w --porcelain` at the fix parent to find bug-introducing commit(s)
       and record `orig_line` as the ground-truth range in the inducing commit.
    """
    warnings: list[str] = []
    commits = repo.git_log(rev=rev, limit=max_commits)
    if len(commits) <= 1:
        warnings.append(
            f"{repo_name}: repository has shallow/single-commit history ({len(commits)} commit); "
            "SZZ requires multi-commit history."
        )
        return [], warnings

    commit_dates = {c.sha: c.authored_at for c in commits}
    commit_subjects = {c.sha: c.subject for c in commits}
    cases: list[BenchCase] = []
    seen_inducing: set[str] = set()

    for fix_commit in commits:
        if len(cases) >= max_cases:
            break
        if not is_bugfix_commit(fix_commit):
            continue
        try:
            fix_parent = repo.resolve_ref(f"{fix_commit.sha}^")
        except GitError:
            continue

        raw_fix_diff = repo.diff_raw(fix_parent, fix_commit.sha)
        file_diffs = parse_unified_diff(raw_fix_diff)

        blamed_by_inducing: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
        for fd in file_diffs:
            if fd.is_binary or fd.change_kind == ChangeKind.ADDED:
                continue
            old_path = (fd.old_path or fd.new_path or "").replace("\\", "/")
            if not old_path.endswith(".py") or is_test_file(old_path):
                continue

            removed_lines = sorted(fd.removed_old_lines())
            try:
                blame_rows = repo.git_blame(
                    old_path,
                    rev=fix_parent,
                    ignore_whitespace=True,
                )
            except GitError:
                continue

            row_by_line = {b.final_line: b for b in blame_rows}
            matched_nontrivial = 0
            for old_ln in removed_lines:
                bl = row_by_line.get(old_ln)
                if bl is None or _is_trivial_python_line(bl.text):
                    continue
                if bl.commit_sha == fix_commit.sha or bl.commit_sha in seen_inducing:
                    continue
                blamed_by_inducing[bl.commit_sha][old_path].add(bl.orig_line)
                matched_nontrivial += 1

            # Pure-addition bug fixes (e.g. adding missing guard) have no non-trivial deleted lines;
            # anchor to non-trivial context lines inside the modified hunk.
            if matched_nontrivial == 0 and fd.added_new_lines():
                context_lines = sorted(
                    {
                        ln.old_line
                        for h in fd.hunks
                        for ln in h.lines
                        if ln.old_line is not None and ln.old_line >= 1
                    }
                )
                for ctx_ln in context_lines:
                    bl = row_by_line.get(ctx_ln)
                    if bl is None or _is_trivial_python_line(bl.text):
                        continue
                    if bl.commit_sha == fix_commit.sha or bl.commit_sha in seen_inducing:
                        continue
                    blamed_by_inducing[bl.commit_sha][old_path].add(bl.orig_line)

        for inducing_sha, file_lines in blamed_by_inducing.items():
            if len(cases) >= max_cases:
                break
            if inducing_sha in seen_inducing:
                continue
            try:
                ind_base = repo.resolve_ref(f"{inducing_sha}^")
            except GitError:
                # Root commit without parent cannot yield a differential base..head PR diff.
                continue

            ind_diff = repo.diff_raw(ind_base, inducing_sha)
            if not ind_diff.strip():
                continue

            gt = _coalesce_spans(file_lines)
            if not gt:
                continue

            seen_inducing.add(inducing_sha)
            ind_date = commit_dates.get(inducing_sha, "")
            paths = sorted(file_lines)
            cases.append(
                BenchCase(
                    case_id=f"{repo_name.replace('/', '_')}-szz-{inducing_sha[:8]}",
                    repo=repo_name,
                    license=license_name,
                    source=BenchCaseSource.SZZ,
                    cutoff_split=_cutoff_split_for_date(ind_date, cutoff_date),
                    base_sha=ind_base,
                    head_sha=inducing_sha,
                    fix_sha=fix_commit.sha,
                    commit_date=ind_date,
                    pr_title=commit_subjects.get(inducing_sha, "") or f"Commit {inducing_sha[:8]}",
                    diff_raw=ind_diff,
                    ground_truth=gt,
                    base_texts=_read_texts_safe(repo, ind_base, paths),
                    head_texts=_read_texts_safe(repo, inducing_sha, paths),
                )
            )

    return cases, warnings


def mine_clean_commits(
    repo: GitRepo,
    *,
    repo_name: str,
    license_name: str,
    rev: str = "HEAD",
    cutoff_date: str = "2025-03-01",
    max_commits: int = 120,
    max_cases: int = 10,
    exclude_shas: set[str] | None = None,
) -> list[BenchCase]:
    """Mine non-bug commits (docs, typing, clean refactors) as negative FP checks."""
    commits = repo.git_log(rev=rev, limit=max_commits)
    excluded = exclude_shas or set()
    clean_cases: list[BenchCase] = []

    for commit in commits:
        if len(clean_cases) >= max_cases:
            break
        if commit.sha in excluded or is_bugfix_commit(commit):
            continue
        if not (_CLEAN_HINT_RE.match(commit.subject.strip()) or not commit.files):
            # Prefer explicit clean/docs/refactor/test commits to minimize unfixed-bug label noise.
            continue
        try:
            parent_sha = repo.resolve_ref(f"{commit.sha}^")
        except GitError:
            continue
        diff_raw = repo.diff_raw(parent_sha, commit.sha)
        if not diff_raw.strip():
            continue
        py_or_doc = [f for f in commit.files if f.endswith(".py") or f.endswith(".md")]
        clean_cases.append(
            BenchCase(
                case_id=f"{repo_name.replace('/', '_')}-clean-{commit.sha[:8]}",
                repo=repo_name,
                license=license_name,
                source=BenchCaseSource.CLEAN,
                cutoff_split=_cutoff_split_for_date(commit.authored_at, cutoff_date),
                base_sha=parent_sha,
                head_sha=commit.sha,
                commit_date=commit.authored_at,
                pr_title=commit.subject or f"Clean commit {commit.sha[:8]}",
                diff_raw=diff_raw,
                ground_truth=(),
                base_texts=_read_texts_safe(repo, parent_sha, py_or_doc),
                head_texts=_read_texts_safe(repo, commit.sha, py_or_doc),
            )
        )

    return clean_cases
