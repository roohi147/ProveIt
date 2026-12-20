"""Safe git repository operations: refs, diffs, worktrees, blame, and log mining."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path

from proveit.git.diff import parse_unified_diff
from proveit.git.filters import FilterConfig, filter_file_diffs
from proveit.git.models import BlameLine, ChangeKind, CommitInfo, DiffSummary

_SHA_LINE_RE = re.compile(r"^([0-9a-f]{40})\s+(\d+)\s+(\d+)(?:\s+(\d+))?$")

_PROVEIT_GITIGNORE_CONTENT = """# ProveIt runtime state (auto-generated)
index/
cache/
traces/
eval_repos/
*.sqlite
*.sqlite3
*.db

# Keep committed configuration and learned rules tracked
!.gitignore
!learned.yml
!config.yml
!.proveit.yml
"""


def ensure_proveit_gitignore(path: Path) -> Path | None:
    """Create `<repo>/.proveit/.gitignore` if missing whenever runtime state uses `.proveit/`."""
    proveit_dir: Path | None = None
    if path.name == ".proveit":
        proveit_dir = path
    else:
        for parent in path.parents:
            if parent.name == ".proveit":
                proveit_dir = parent
                break
    if proveit_dir is None:
        return None
    proveit_dir.mkdir(parents=True, exist_ok=True)
    gitignore_path = proveit_dir / ".gitignore"
    if not gitignore_path.exists():
        gitignore_path.write_text(_PROVEIT_GITIGNORE_CONTENT, encoding="utf-8")
    return gitignore_path


class GitError(RuntimeError):
    """Raised when a git command fails or receives unsafe inputs."""


def validate_git_ref(ref: str) -> str:
    """Validate a git ref or SHA, rejecting option-injection prefixes and control characters."""
    cleaned = ref.strip()
    if not cleaned:
        raise GitError("Git ref must not be empty.")
    if cleaned.startswith("-"):
        raise GitError(f"Unsafe git ref starting with '-': {ref!r}")
    if any(ch in cleaned for ch in ("\x00", "\n", "\r", " ", "\t")):
        raise GitError(f"Invalid whitespace or control character in git ref: {ref!r}")
    return cleaned


def sanitize_rel_path(rel_path: str) -> str:
    """Normalize and validate a repository-relative POSIX path."""
    if "\x00" in rel_path:
        raise GitError("Null byte in repository path.")
    normalized = rel_path.replace("\\", "/").strip()
    if not normalized:
        raise GitError("Repository path must not be empty.")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        raise GitError(f"Path must be repository-relative, got: {rel_path!r}")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts or ".." in parts:
        raise GitError(f"Unsafe path traversal in repository path: {rel_path!r}")
    return "/".join(parts)


def _run_git(args: Sequence[str], cwd: Path, timeout: float = 30.0) -> bytes:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["LC_ALL"] = "C"
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=cwd,
            env=env,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise GitError(f"git {' '.join(args)} timed out after {timeout}s") from exc
    except OSError as exc:
        raise GitError(f"Failed to execute git: {exc}") from exc

    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", errors="replace").strip()
        raise GitError(f"git {' '.join(args)} failed ({completed.returncode}): {stderr}")
    return completed.stdout


class GitRepo:
    """Read-only and isolated-worktree interface over a local git repository."""

    def __init__(self, path: Path) -> None:
        resolved = path.resolve()
        if not resolved.exists():
            raise GitError(f"Repository path does not exist: {resolved}")
        top = _run_git(["rev-parse", "--show-toplevel"], cwd=resolved)
        self.root = Path(top.decode("utf-8", errors="replace").strip()).resolve()

    def resolve_ref(self, ref: str) -> str:
        """Resolve a branch, tag, or ref expression to a full 40-char commit SHA."""
        safe_ref = validate_git_ref(ref)
        out = _run_git(["rev-parse", "--verify", f"{safe_ref}^{{commit}}"], cwd=self.root)
        return out.decode("utf-8").strip()

    def head_sha(self) -> str:
        """Return the resolved commit SHA for HEAD."""
        return self.resolve_ref("HEAD")

    def merge_base(self, ref_a: str, ref_b: str) -> str:
        """Return the best common ancestor commit SHA for `ref_a` and `ref_b`."""
        sha_a = self.resolve_ref(ref_a)
        sha_b = self.resolve_ref(ref_b)
        out = _run_git(["merge-base", sha_a, sha_b], cwd=self.root)
        return out.decode("utf-8").strip()

    def diff_raw(self, base: str, head: str, context_lines: int = 3) -> str:
        """Return unified diff text between `base` and `head` with rename detection."""
        if context_lines < 0:
            raise GitError("context_lines must be >= 0")
        base_sha = self.resolve_ref(base)
        head_sha = self.resolve_ref(head)
        out = _run_git(
            [
                "diff",
                "-M",
                "--no-ext-diff",
                "--no-color",
                f"-U{context_lines}",
                base_sha,
                head_sha,
            ],
            cwd=self.root,
        )
        return out.decode("utf-8", errors="replace")

    def read_bytes_at_sha(self, sha: str, rel_path: str) -> bytes:
        """Read raw file bytes at `sha:rel_path` without checking out files."""
        commit_sha = self.resolve_ref(sha)
        safe_path = sanitize_rel_path(rel_path)
        return _run_git(["show", f"{commit_sha}:{safe_path}"], cwd=self.root)

    def read_text_at_sha(self, sha: str, rel_path: str) -> str:
        """Read UTF-8 decoded file text at `sha:rel_path`."""
        return self.read_bytes_at_sha(sha, rel_path).decode("utf-8", errors="replace")

    def read_files_at_sha(self, sha: str, rel_paths: Sequence[str]) -> dict[str, str]:
        """Batch-read multiple UTF-8 text files at `sha` via a single `git cat-file --batch`."""
        if not rel_paths:
            return {}
        commit_sha = self.resolve_ref(sha)
        safe_paths = [sanitize_rel_path(p) for p in rel_paths]
        stdin_payload = "".join(f"{commit_sha}:{p}\n" for p in safe_paths).encode("utf-8")

        env = dict(os.environ)
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["LC_ALL"] = "C"
        try:
            completed = subprocess.run(
                ["git", "cat-file", "--batch"],
                input=stdin_payload,
                cwd=self.root,
                env=env,
                capture_output=True,
                timeout=60.0,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise GitError("git cat-file --batch timed out") from exc
        if completed.returncode != 0:
            err = completed.stderr.decode("utf-8", errors="replace").strip()
            raise GitError(f"git cat-file --batch failed: {err}")

        out = completed.stdout
        cursor = 0
        results: dict[str, str] = {}
        for rel_path in safe_paths:
            nl_idx = out.find(b"\n", cursor)
            if nl_idx == -1:
                break
            header = out[cursor:nl_idx].decode("utf-8", errors="replace").strip()
            cursor = nl_idx + 1
            parts = header.split()
            if len(parts) >= 3 and parts[1] == "blob":
                size = int(parts[2])
                blob = out[cursor : cursor + size]
                cursor += size + 1  # skip trailing newline after blob
                results[rel_path] = blob.decode("utf-8", errors="replace")
            elif header.endswith("missing"):
                continue
        return results

    def _blob_size_at_sha(self, sha: str, rel_path: str) -> int:
        safe_path = sanitize_rel_path(rel_path)
        out = _run_git(["cat-file", "-s", f"{sha}:{safe_path}"], cwd=self.root)
        return int(out.decode("utf-8").strip())

    def list_files_at_sha(self, sha: str) -> list[str]:
        """List all tracked repository-relative paths at `sha`."""
        commit_sha = self.resolve_ref(sha)
        out = _run_git(["ls-tree", "-r", "-z", "--name-only", commit_sha], cwd=self.root)
        raw_items = out.split(b"\x00")
        return [item.decode("utf-8", errors="replace") for item in raw_items if item]

    def diff_files(
        self,
        base: str,
        head: str,
        filter_config: FilterConfig | None = None,
        context_lines: int = 3,
    ) -> DiffSummary:
        """Parse and filter changed files between `base` and `head`."""
        base_sha = self.resolve_ref(base)
        head_sha = self.resolve_ref(head)
        raw = self.diff_raw(base_sha, head_sha, context_lines=context_lines)
        parsed = parse_unified_diff(raw)

        file_sizes: dict[str, int] = {}
        file_headers: dict[str, str] = {}
        for item in parsed:
            if item.is_binary or item.change_kind == ChangeKind.DELETED:
                continue
            target_path = item.new_path
            if target_path is None:
                continue
            size = self._blob_size_at_sha(head_sha, target_path)
            file_sizes[target_path] = size
            if size <= (filter_config.max_file_bytes if filter_config else 256_000):
                # Read up to first 512 bytes for generated-file header detection.
                snippet = self.read_bytes_at_sha(head_sha, target_path)[:512]
                file_headers[target_path] = snippet.decode("utf-8", errors="replace")

        kept, skipped = filter_file_diffs(
            parsed,
            config=filter_config,
            file_sizes=file_sizes,
            file_headers=file_headers,
        )
        return DiffSummary(
            base_sha=base_sha,
            head_sha=head_sha,
            files=tuple(kept),
            skipped=tuple(skipped),
        )

    def git_log(
        self,
        rel_path: str | None = None,
        rev: str = "HEAD",
        limit: int = 20,
    ) -> list[CommitInfo]:
        """Return recent commits for the repo or a specific path."""
        if limit < 1:
            return []
        safe_rev = validate_git_ref(rev)
        fmt = "%x1e%H%x1f%an%x1f%ae%x1f%aI%x1f%s%x1f%b%x1f"
        args: list[str] = [
            "log",
            f"-n{limit}",
            f"--format={fmt}",
            "--name-only",
            safe_rev,
        ]
        if rel_path is not None:
            args.extend(["--", sanitize_rel_path(rel_path)])

        out = _run_git(args, cwd=self.root).decode("utf-8", errors="replace")
        commits: list[CommitInfo] = []
        for record in out.split("\x1e"):
            if not record.strip():
                continue
            parts = record.split("\x1f")
            if len(parts) < 7:
                continue
            sha, author_name, author_email, authored_at, subject, body, files_raw = parts[:7]
            changed_files = tuple(line.strip() for line in files_raw.splitlines() if line.strip())
            commits.append(
                CommitInfo(
                    sha=sha.strip(),
                    author_name=author_name,
                    author_email=author_email,
                    authored_at=authored_at,
                    subject=subject,
                    body=body.strip(),
                    files=changed_files,
                )
            )
        return commits

    def git_blame(
        self,
        rel_path: str,
        start_line: int | None = None,
        end_line: int | None = None,
        rev: str = "HEAD",
        ignore_whitespace: bool = False,
    ) -> list[BlameLine]:
        """Run `git blame --porcelain` on a file or line range at `rev`."""
        safe_path = sanitize_rel_path(rel_path)
        commit_sha = self.resolve_ref(rev)
        args: list[str] = ["blame", "--porcelain"]
        if ignore_whitespace:
            args.append("-w")
        if start_line is not None or end_line is not None:
            start = start_line if start_line is not None else 1
            end = end_line if end_line is not None else start
            if start < 1 or end < start:
                raise GitError(f"Invalid blame line range: {start_line}..{end_line}")
            args.extend(["-L", f"{start},{end}"])
        args.extend([commit_sha, "--", safe_path])

        raw = _run_git(args, cwd=self.root).decode("utf-8", errors="replace")
        return _parse_blame_porcelain(raw)

    @contextmanager
    def worktree(self, sha: str, base_dir: Path | None = None) -> Iterator[Path]:
        """Create a detached temporary git worktree at `sha` and clean it up on exit."""
        commit_sha = self.resolve_ref(sha)
        parent = base_dir if base_dir is not None else Path(tempfile.gettempdir())
        parent.mkdir(parents=True, exist_ok=True)
        wt_root = Path(tempfile.mkdtemp(prefix="proveit-wt-", dir=parent))
        # git worktree add requires the target directory not to exist or be empty; remove empty dir.
        wt_root.rmdir()
        try:
            _run_git(["worktree", "add", "--detach", str(wt_root), commit_sha], cwd=self.root)
            yield wt_root
        finally:
            try:
                _run_git(["worktree", "remove", "--force", str(wt_root)], cwd=self.root)
            except GitError:
                shutil.rmtree(wt_root, ignore_errors=True)
            finally:
                with suppress(GitError):
                    _run_git(["worktree", "prune"], cwd=self.root)


def _parse_blame_porcelain(raw: str) -> list[BlameLine]:
    """Parse `git blame --porcelain` output into `BlameLine` items."""
    lines = raw.splitlines()
    idx = 0
    commit_meta: dict[str, tuple[str, str, int]] = {}
    results: list[BlameLine] = []

    while idx < len(lines):
        header_match = _SHA_LINE_RE.match(lines[idx])
        if not header_match:
            idx += 1
            continue
        sha = header_match.group(1)
        orig_line = int(header_match.group(2))
        final_line = int(header_match.group(3))
        idx += 1

        author = commit_meta.get(sha, ("", "", 0))[0]
        author_email = commit_meta.get(sha, ("", "", 0))[1]
        timestamp = commit_meta.get(sha, ("", "", 0))[2]

        text = ""
        while idx < len(lines):
            cur = lines[idx]
            idx += 1
            if cur.startswith("\t"):
                text = cur[1:]
                break
            if cur.startswith("author "):
                author = cur[len("author ") :]
            elif cur.startswith("author-mail "):
                author_email = cur[len("author-mail ") :].strip("<>")
            elif cur.startswith("author-time "):
                timestamp = int(cur[len("author-time ") :].strip())

        commit_meta[sha] = (author, author_email, timestamp)
        results.append(
            BlameLine(
                commit_sha=sha,
                author=author,
                author_email=author_email,
                timestamp=timestamp,
                orig_line=orig_line,
                final_line=final_line,
                text=text,
            )
        )

    return results
