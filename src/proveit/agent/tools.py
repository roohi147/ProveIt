"""JSON-schema agent tools and untrusted-output delimiting for Ask."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from proveit.codegraph.graph import CodeGraph
from proveit.git.repo import GitError, GitRepo, sanitize_rel_path
from proveit.llm.models import ToolCall, ToolSpec
from proveit.retrieval.pipeline import HybridRetriever
from proveit.sandbox.runner import DockerSandboxRunner, SandboxError
from proveit.security.redaction import redact_text


def wrap_untrusted_tool_output(tool_name: str, source_label: str, text: str) -> str:
    """Delimit repository/tool output as untrusted data and strip secrets."""
    safe_text = redact_text(text).replace("</untrusted_repo_data>", "&lt;/untrusted_repo_data&gt;")
    return (
        f'<untrusted_repo_data tool="{tool_name}" source="{source_label}">\n'
        f"{safe_text}\n"
        "</untrusted_repo_data>"
    )


@dataclass
class ExecutionRecord:
    """Captured result from an agent `run_python` sandbox call."""

    snippet: str
    exit_code: int
    stdout: str
    stderr: str
    verified: bool
    reason: str = ""


@dataclass
class ToolRuntimeState:
    """Mutable per-run state tracking what queries and sandbox checks the agent ran."""

    searched_for: list[str] = field(default_factory=list)
    executed_checks: list[ExecutionRecord] = field(default_factory=list)


@dataclass(frozen=True)
class RegisteredTool:
    """Tool specification paired with its execution handler."""

    spec: ToolSpec
    handler: Callable[[dict[str, Any]], str]


class ToolRegistry:
    """Registry and dispatcher for Ask agent tools."""

    def __init__(self, tools: list[RegisteredTool], state: ToolRuntimeState) -> None:
        self._tools: dict[str, RegisteredTool] = {t.spec.name: t for t in tools}
        self.state = state

    @property
    def specs(self) -> tuple[ToolSpec, ...]:
        """Return tuple of JSON-schema `ToolSpec`s for LLM calls."""
        return tuple(t.spec for t in self._tools.values())

    def get(self, name: str) -> RegisteredTool | None:
        """Look up a registered tool by name."""
        return self._tools.get(name)

    def execute(self, tool_call: ToolCall) -> tuple[str, str | None]:
        """Run `tool_call` safely; returns `(wrapped_output, error_or_None)`."""
        tool = self._tools.get(tool_call.name)
        if tool is None:
            err = f"Unknown tool: {tool_call.name!r}"
            return wrap_untrusted_tool_output(tool_call.name, "error", err), err
        try:
            raw_out = tool.handler(tool_call.arguments)
            return raw_out, None
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            return wrap_untrusted_tool_output(tool_call.name, "error", err), err


def build_ask_tool_registry(
    *,
    repo: GitRepo,
    commit_sha: str,
    code_graph: CodeGraph,
    retriever: HybridRetriever,
    sandbox: DockerSandboxRunner | None = None,
    enable_python_exec: bool = True,
) -> ToolRegistry:
    """Create the standard Ask toolset pinned to `(repo, commit_sha)`."""
    state = ToolRuntimeState()
    resolved_sha = repo.resolve_ref(commit_sha)
    all_files = repo.list_files_at_sha(resolved_sha)

    def _search_code(args: dict[str, Any]) -> str:
        query = str(args.get("query", "")).strip()
        k = max(1, min(int(args.get("k", 6)), 15))
        if not query:
            return wrap_untrusted_tool_output("search_code", "empty", "Query must not be empty.")
        state.searched_for.append(f"search_code({query!r})")
        res = retriever.retrieve(query, resolved_sha)
        items = res.ranked[:k]
        if not items:
            return wrap_untrusted_tool_output(
                "search_code", query, "No matching code chunks found."
            )
        blocks: list[str] = []
        for idx, item in enumerate(items, start=1):
            c = item.chunk
            blocks.append(
                f"[{idx}] {c.file}:{c.start_line}-{c.end_line} "
                f"(symbol={c.symbol_name}, score={item.score:.4f})\n{c.text}"
            )
        return wrap_untrusted_tool_output("search_code", query, "\n\n".join(blocks))

    def _read_file(args: dict[str, Any]) -> str:
        raw_path = str(args.get("path", ""))
        safe_path = sanitize_rel_path(raw_path)
        start = max(1, int(args.get("start", 1)))
        end = max(start, min(int(args.get("end", start + 99)), start + 249))
        state.searched_for.append(f"read_file({safe_path}:{start}-{end})")
        try:
            text = repo.read_text_at_sha(resolved_sha, safe_path)
        except GitError as exc:
            return wrap_untrusted_tool_output("read_file", safe_path, f"File not readable: {exc}")
        lines = text.splitlines()
        if start > len(lines):
            return wrap_untrusted_tool_output(
                "read_file",
                safe_path,
                f"Start line {start} exceeds file length ({len(lines)} lines).",
            )
        clamped_end = min(end, len(lines))
        numbered = [f"{ln}: {lines[ln - 1]}" for ln in range(start, clamped_end + 1)]
        return wrap_untrusted_tool_output(
            "read_file",
            f"{safe_path}:{start}-{clamped_end}@{resolved_sha[:10]}",
            "\n".join(numbered),
        )

    def _find_symbol(args: dict[str, Any]) -> str:
        name = str(args.get("name", "")).strip()
        state.searched_for.append(f"find_symbol({name!r})")
        matches = code_graph.find_symbol(name)[:15]
        if not matches:
            return wrap_untrusted_tool_output("find_symbol", name, "No matching symbols found.")
        payload = [
            {
                "symbol": s.qualified_name,
                "kind": s.kind.value,
                "file": s.file,
                "start_line": s.start_line,
                "end_line": s.end_line,
                "signature": s.signature,
            }
            for s in matches
        ]
        return wrap_untrusted_tool_output("find_symbol", name, json.dumps(payload, indent=2))

    def _find_references(args: dict[str, Any]) -> str:
        symbol = str(args.get("symbol", "")).strip()
        state.searched_for.append(f"find_references({symbol!r})")
        callers = code_graph.callers_of(symbol)[:20]
        callees = code_graph.callees_of(symbol)[:20]
        payload = {
            "callers": [
                {
                    "caller": e.caller_name,
                    "file": e.caller_file,
                    "line": e.line,
                }
                for e in callers
            ],
            "callees": [
                {
                    "callee": e.callee_name,
                    "file": e.callee_file,
                    "line": e.line,
                }
                for e in callees
            ],
        }
        return wrap_untrusted_tool_output("find_references", symbol, json.dumps(payload, indent=2))

    def _list_dir(args: dict[str, Any]) -> str:
        raw_path = str(args.get("path", ".")).strip()
        prefix = "" if raw_path in ("", ".") else sanitize_rel_path(raw_path).rstrip("/") + "/"
        state.searched_for.append(f"list_dir({raw_path!r})")
        entries: set[str] = set()
        for f in all_files:
            if not f.startswith(prefix):
                continue
            rest = f[len(prefix) :]
            head = rest.split("/", 1)[0]
            entries.add(head + ("/" if "/" in rest else ""))
        sorted_entries = sorted(entries)[:100]
        if not sorted_entries:
            return wrap_untrusted_tool_output("list_dir", raw_path, "Directory empty or missing.")
        return wrap_untrusted_tool_output("list_dir", raw_path, "\n".join(sorted_entries))

    def _git_log(args: dict[str, Any]) -> str:
        raw_path = args.get("path")
        rel_path = sanitize_rel_path(str(raw_path)) if raw_path else None
        limit = max(1, min(int(args.get("limit", 10)), 25))
        state.searched_for.append(f"git_log({rel_path or '.'})")
        commits = repo.git_log(rel_path=rel_path, rev=resolved_sha, limit=limit)
        payload = [
            {
                "sha": c.sha[:12],
                "author": c.author_name,
                "date": c.authored_at,
                "subject": c.subject,
            }
            for c in commits
        ]
        return wrap_untrusted_tool_output(
            "git_log", rel_path or "HEAD", json.dumps(payload, indent=2)
        )

    def _git_blame(args: dict[str, Any]) -> str:
        safe_path = sanitize_rel_path(str(args.get("path", "")))
        start = max(1, int(args.get("start", 1)))
        end = max(start, min(int(args.get("end", start + 39)), start + 100))
        state.searched_for.append(f"git_blame({safe_path}:{start}-{end})")
        lines = repo.git_blame(safe_path, start_line=start, end_line=end, rev=resolved_sha)
        formatted = [f"{b.final_line}: {b.commit_sha[:10]} ({b.author}) | {b.text}" for b in lines]
        return wrap_untrusted_tool_output(
            "git_blame", f"{safe_path}:{start}-{end}", "\n".join(formatted)
        )

    tools: list[RegisteredTool] = [
        RegisteredTool(
            spec=ToolSpec(
                name="search_code",
                description="Hybrid BM25 + semantic + code-graph search over the repository.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "k": {"type": "integer", "minimum": 1, "maximum": 15},
                    },
                    "required": ["query"],
                },
            ),
            handler=_search_code,
        ),
        RegisteredTool(
            spec=ToolSpec(
                name="read_file",
                description="Read numbered lines from a file at the pinned commit SHA.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start": {"type": "integer", "minimum": 1},
                        "end": {"type": "integer", "minimum": 1},
                    },
                    "required": ["path"],
                },
            ),
            handler=_read_file,
        ),
        RegisteredTool(
            spec=ToolSpec(
                name="find_symbol",
                description="Find symbol definitions (classes, functions, methods) by name.",
                parameters={
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            ),
            handler=_find_symbol,
        ),
        RegisteredTool(
            spec=ToolSpec(
                name="find_references",
                description="Find callers and callees of a symbol across the repository.",
                parameters={
                    "type": "object",
                    "properties": {"symbol": {"type": "string"}},
                    "required": ["symbol"],
                },
            ),
            handler=_find_references,
        ),
        RegisteredTool(
            spec=ToolSpec(
                name="list_dir",
                description="List files and subdirectories at the pinned commit SHA.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": [],
                },
            ),
            handler=_list_dir,
        ),
        RegisteredTool(
            spec=ToolSpec(
                name="git_log",
                description="Inspect recent commits for the repository or a specific file.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 25},
                    },
                    "required": [],
                },
            ),
            handler=_git_log,
        ),
        RegisteredTool(
            spec=ToolSpec(
                name="git_blame",
                description="Inspect line-by-line commit attribution for a file range.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start": {"type": "integer", "minimum": 1},
                        "end": {"type": "integer", "minimum": 1},
                    },
                    "required": ["path", "start", "end"],
                },
            ),
            handler=_git_blame,
        ),
    ]

    has_python = any(PurePosixPath(p).suffix == ".py" for p in all_files)
    if enable_python_exec and has_python and sandbox is not None:

        def _run_python(args: dict[str, Any]) -> str:
            snippet = str(args.get("snippet", ""))
            if not snippet.strip():
                return wrap_untrusted_tool_output("run_python", "empty", "Snippet is empty.")
            state.searched_for.append("run_python(<sandbox>)")
            try:
                with repo.worktree(resolved_sha) as wt_dir:
                    sbx_res = sandbox.run_python_snippet(wt_dir, snippet)
            except (GitError, SandboxError, Exception) as exc:
                rec = ExecutionRecord(
                    snippet=snippet,
                    exit_code=-1,
                    stdout="",
                    stderr=str(exc),
                    verified=False,
                    reason=f"Sandbox unavailable: {exc}",
                )
                state.executed_checks.append(rec)
                return wrap_untrusted_tool_output("run_python", "sandbox_unavailable", rec.reason)

            ok = sbx_res.exit_code == 0 and not sbx_res.timed_out and not sbx_res.oom_killed
            reason = ""
            if sbx_res.timed_out:
                reason = "Timed out in sandbox"
            elif sbx_res.oom_killed:
                reason = "OOM killed in sandbox"
            elif sbx_res.exit_code != 0:
                reason = f"Exited with status {sbx_res.exit_code}"

            rec = ExecutionRecord(
                snippet=snippet,
                exit_code=sbx_res.exit_code,
                stdout=sbx_res.stdout.strip(),
                stderr=sbx_res.stderr.strip(),
                verified=ok,
                reason=reason,
            )
            state.executed_checks.append(rec)
            payload = {
                "exit_code": rec.exit_code,
                "verified": rec.verified,
                "stdout": rec.stdout[:2000],
                "stderr": rec.stderr[:1000],
            }
            return wrap_untrusted_tool_output(
                "run_python", f"sandbox@{resolved_sha[:10]}", json.dumps(payload, indent=2)
            )

        tools.append(
            RegisteredTool(
                spec=ToolSpec(
                    name="run_python",
                    description=(
                        "Execute a short read-only Python verification snippet inside the "
                        "isolated --network none Docker sandbox against this commit."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {"snippet": {"type": "string"}},
                        "required": ["snippet"],
                    },
                ),
                handler=_run_python,
            )
        )

    return ToolRegistry(tools=tools, state=state)
