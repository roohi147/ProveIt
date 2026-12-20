"""Symbol index, cross-file call graph resolution, test mapping, and blast radius."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath

from proveit.codegraph.models import (
    BlastRadiusReport,
    CallEdge,
    CodeChunk,
    FileParseResult,
    ImportRef,
    Language,
    RawCall,
    SymbolDef,
    SymbolKind,
)
from proveit.codegraph.parser import PARSER_VERSION, module_name_from_path, parse_file
from proveit.git.repo import GitRepo


def is_test_file(rel_path: str) -> bool:
    """Return True if a repository-relative path looks like a test file."""
    posix = rel_path.replace("\\", "/")
    pure = PurePosixPath(posix)
    name = pure.name.lower()
    if name == "conftest.py":
        return False
    if (
        name.startswith("test_")
        or name.endswith(("_test.py", ".test.js", ".spec.js", ".test.ts", ".spec.ts"))
        or name.endswith((".test.tsx", ".spec.tsx"))
    ):
        return True
    parts = [p.lower() for p in pure.parts[:-1]]
    return any(p in ("tests", "test", "__tests__") for p in parts) and name.endswith(
        (".py", ".js", ".ts", ".tsx")
    )


def _resolve_relative_module(current_file: str, raw_module: str) -> str:
    """Resolve leading dots in Python relative imports against `current_file`."""
    if not raw_module.startswith("."):
        return raw_module
    dots = len(raw_module) - len(raw_module.lstrip("."))
    rest = raw_module[dots:]
    cur_parts = module_name_from_path(current_file).split(".")
    # For a regular file `pkg.sub.mod`, dots=1 means package `pkg.sub`.
    if PurePosixPath(current_file).stem != "__init__" and len(cur_parts) >= 1:
        cur_parts = cur_parts[:-1]
    up = max(0, dots - 1)
    base_parts = cur_parts[: len(cur_parts) - up] if up < len(cur_parts) else []
    if rest:
        base_parts.extend(rest.split("."))
    return ".".join(base_parts)


class CodeGraph:
    """In-memory symbol index, resolved call graph, and test/blast-radius query engine."""

    def __init__(
        self,
        commit_sha: str,
        file_results: Sequence[FileParseResult],
    ) -> None:
        self.commit_sha = commit_sha
        self.file_results: dict[str, FileParseResult] = {r.file: r for r in file_results}
        self.chunks: list[CodeChunk] = []
        self.symbols_by_id: dict[str, SymbolDef] = {}
        self.symbols_by_qual: dict[str, SymbolDef] = {}
        self.symbols_by_name: dict[str, list[SymbolDef]] = defaultdict(list)
        self.symbols_by_file: dict[str, list[SymbolDef]] = defaultdict(list)
        self.imports_by_file: dict[str, list[ImportRef]] = defaultdict(list)
        self.calls: list[CallEdge] = []
        self._callers_by_id: dict[str, list[CallEdge]] = defaultdict(list)
        self._callees_by_id: dict[str, list[CallEdge]] = defaultdict(list)
        self._callers_by_name: dict[str, list[CallEdge]] = defaultdict(list)
        self._module_to_file: dict[str, str] = {}

        self._build_indices(file_results)

    def _build_indices(self, file_results: Sequence[FileParseResult]) -> None:
        for res in file_results:
            self.chunks.extend(res.chunks)
            self.imports_by_file[res.file].extend(res.imports)
            mod_name = module_name_from_path(res.file)
            self._module_to_file[mod_name] = res.file
            for sym in res.symbols:
                self.symbols_by_id[sym.symbol_id] = sym
                self.symbols_by_qual[sym.qualified_name] = sym
                self.symbols_by_name[sym.name].append(sym)
                self.symbols_by_file[res.file].append(sym)

        for res in file_results:
            import_lookup = self._build_import_lookup(res.file, res.imports)
            for raw_call in res.calls:
                target = self._resolve_call(raw_call, res.file, import_lookup)
                edge = CallEdge(
                    caller_id=raw_call.caller_symbol_id,
                    caller_name=raw_call.caller_name,
                    caller_file=raw_call.file,
                    callee_name=raw_call.callee_name,
                    callee_id=target.symbol_id if target is not None else None,
                    callee_file=target.file if target is not None else None,
                    line=raw_call.line,
                )
                self.calls.append(edge)
                self._callees_by_id[edge.caller_id].append(edge)
                self._callers_by_name[edge.callee_name].append(edge)
                if edge.callee_id is not None:
                    self._callers_by_id[edge.callee_id].append(edge)

    def _build_import_lookup(
        self, file_path: str, imports: Sequence[ImportRef]
    ) -> dict[str, tuple[str, str | None]]:
        """Map local alias/name -> `(resolved_module, imported_symbol_or_None)`."""
        mapping: dict[str, tuple[str, str | None]] = {}
        for imp in imports:
            mod = _resolve_relative_module(file_path, imp.module)
            if imp.name == mod:
                # `import pkg.sub as alias` or `import mod`
                local = imp.alias or mod.split(".")[0]
                mapping[local] = (mod, None)
            elif imp.name == "*":
                mapping[mod] = (mod, None)
            else:
                local = imp.alias or imp.name
                mapping[local] = (mod, imp.name)
        return mapping

    def _resolve_call(
        self,
        raw_call: RawCall,
        file_path: str,
        import_lookup: Mapping[str, tuple[str, str | None]],
    ) -> SymbolDef | None:
        callee = raw_call.callee_name
        base = raw_call.callee_base

        # 1. `self.method()` / `this.method()` inside enclosing class.
        if base in ("self", "this", "cls"):
            caller_sym = self.symbols_by_id.get(raw_call.caller_symbol_id)
            if caller_sym is not None and caller_sym.kind == SymbolKind.METHOD:
                cls_qual = ".".join(caller_sym.qualified_name.split(".")[:-1])
                candidate = self.symbols_by_qual.get(f"{cls_qual}.{callee}")
                if candidate is not None:
                    return candidate

        # 2. Qualified module call `alias.func()` or `mod.func()`.
        if base is not None and base in import_lookup:
            mod, imported_sym = import_lookup[base]
            prefix = f"{mod}.{imported_sym}" if imported_sym else mod
            candidate = self.symbols_by_qual.get(f"{prefix}.{callee}")
            if candidate is not None:
                return candidate

        # 3. Direct call `func()` — check same-file definitions, then imports.
        if base is None:
            for local_sym in self.symbols_by_file.get(file_path, ()):
                if local_sym.kind != SymbolKind.MODULE and local_sym.name == callee:
                    return local_sym
            if callee in import_lookup:
                mod, imported_sym = import_lookup[callee]
                target_name = imported_sym or callee
                candidate = self.symbols_by_qual.get(f"{mod}.{target_name}")
                if candidate is not None:
                    return candidate

        # 4. Unique repo-wide non-test symbol match fallback.
        candidates = [
            sym
            for sym in self.symbols_by_name.get(callee, ())
            if sym.kind != SymbolKind.MODULE and not is_test_file(sym.file)
        ]
        if len(candidates) == 1:
            return candidates[0]
        return None

    def find_symbol(self, name: str) -> list[SymbolDef]:
        """Find symbols matching exact qualified name, symbol name, or suffix."""
        if name in self.symbols_by_qual:
            return [self.symbols_by_qual[name]]
        if name in self.symbols_by_name:
            return list(self.symbols_by_name[name])
        lowered = name.lower()
        return [
            sym
            for sym in self.symbols_by_id.values()
            if sym.qualified_name.lower().endswith(f".{lowered}") or sym.name.lower() == lowered
        ]

    def symbol_at_line(self, rel_path: str, line: int) -> SymbolDef | None:
        """Return the narrowest non-module symbol enclosing `(rel_path, line)`."""
        norm = rel_path.replace("\\", "/")
        matches = [
            sym
            for sym in self.symbols_by_file.get(norm, ())
            if sym.kind != SymbolKind.MODULE and sym.start_line <= line <= sym.end_line
        ]
        if not matches:
            return None
        return min(matches, key=lambda s: s.end_line - s.start_line)

    def callers_of(self, target: str) -> list[CallEdge]:
        """Return call edges pointing to `target` (by symbol_id, qualified name, or short name)."""
        if target in self.symbols_by_id:
            return list(self._callers_by_id.get(target, ()))
        if target in self.symbols_by_qual:
            sym = self.symbols_by_qual[target]
            return list(self._callers_by_id.get(sym.symbol_id, ()))

        matched_syms = self.find_symbol(target)
        if matched_syms:
            seen: set[tuple[str, int]] = set()
            edges: list[CallEdge] = []
            for sym in matched_syms:
                for edge in self._callers_by_id.get(sym.symbol_id, ()):
                    key = (edge.caller_id, edge.line)
                    if key not in seen:
                        seen.add(key)
                        edges.append(edge)
            if edges:
                return edges

        return list(self._callers_by_name.get(target, ()))

    def callees_of(self, caller: str) -> list[CallEdge]:
        """Return outgoing call edges from `caller` (symbol_id or name)."""
        if caller in self.symbols_by_id:
            return list(self._callees_by_id.get(caller, ()))
        matched = self.find_symbol(caller)
        edges: list[CallEdge] = []
        for sym in matched:
            edges.extend(self._callees_by_id.get(sym.symbol_id, ()))
        return edges

    def imports_of(self, rel_path: str) -> list[ImportRef]:
        """Return extracted imports for a repository-relative file path."""
        return list(self.imports_by_file.get(rel_path.replace("\\", "/"), ()))

    def tests_for(self, rel_path: str, symbol_name: str | None = None) -> list[str]:
        """Map a source file (and optional symbol) to related test files."""
        norm = rel_path.replace("\\", "/")
        target_mod = module_name_from_path(norm)
        target_stem = PurePosixPath(norm).stem
        related: set[str] = set()

        # 1. Direct calls from test files to symbols in `norm` (or `symbol_name`).
        target_ids = {
            sym.symbol_id
            for sym in self.symbols_by_file.get(norm, ())
            if symbol_name is None or sym.name == symbol_name
        }
        for edge in self.calls:
            if not is_test_file(edge.caller_file):
                continue
            if edge.callee_id in target_ids or (
                symbol_name is not None and edge.callee_name == symbol_name
            ):
                related.add(edge.caller_file)

        # 2. Imports in test files referencing `target_mod`.
        for file_path, imports in self.imports_by_file.items():
            if not is_test_file(file_path):
                continue
            for imp in imports:
                resolved_mod = _resolve_relative_module(file_path, imp.module)
                if resolved_mod == target_mod or resolved_mod.startswith(f"{target_mod}."):
                    related.add(file_path)
                    break

        # 3. Naming convention fallback (`test_<stem>.py`, `<stem>.test.ts`, etc.).
        for file_path in self.file_results:
            if not is_test_file(file_path):
                continue
            fname = PurePosixPath(file_path).name.lower()
            if fname in (
                f"test_{target_stem.lower()}.py",
                f"{target_stem.lower()}_test.py",
                f"{target_stem.lower()}.test.js",
                f"{target_stem.lower()}.spec.js",
                f"{target_stem.lower()}.test.ts",
                f"{target_stem.lower()}.spec.ts",
            ):
                related.add(file_path)

        return sorted(related)

    def blast_radius(
        self,
        changed_lines_by_file: Mapping[str, Sequence[int]],
    ) -> BlastRadiusReport:
        """Compute impacted symbols, direct callers, and mapped tests for changed lines."""
        impacted_map: dict[str, SymbolDef] = {}
        for rel_path, lines in changed_lines_by_file.items():
            norm = rel_path.replace("\\", "/")
            for line_no in lines:
                sym = self.symbol_at_line(norm, line_no)
                if sym is not None:
                    impacted_map[sym.symbol_id] = sym

        impacted = sorted(impacted_map.values(), key=lambda s: (s.file, s.start_line))
        caller_edges: list[CallEdge] = []
        seen_edges: set[tuple[str, int, str]] = set()
        related_tests: set[str] = set()

        for sym in impacted:
            for edge in self.callers_of(sym.symbol_id):
                key = (edge.caller_id, edge.line, edge.callee_name)
                if key not in seen_edges:
                    seen_edges.add(key)
                    caller_edges.append(edge)
            related_tests.update(self.tests_for(sym.file, sym.name))

        for rel_path in changed_lines_by_file:
            related_tests.update(self.tests_for(rel_path))

        return BlastRadiusReport(
            impacted_symbols=tuple(impacted),
            caller_edges=tuple(caller_edges),
            related_tests=tuple(sorted(related_tests)),
        )


def build_code_graph(
    files: Mapping[str, str],
    commit_sha: str = "",
    *,
    max_chunk_lines: int = 80,
    overlap_lines: int = 4,
) -> CodeGraph:
    """Parse an in-memory `{rel_path: content}` map into a `CodeGraph`."""
    results = [
        parse_file(
            rel_path,
            content,
            commit_sha=commit_sha,
            max_chunk_lines=max_chunk_lines,
            overlap_lines=overlap_lines,
        )
        for rel_path, content in sorted(files.items())
    ]
    return CodeGraph(commit_sha=commit_sha, file_results=results)


_SUPPORTED_INDEX_LANGUAGES: frozenset[Language] = frozenset(
    {
        Language.PYTHON,
        Language.JAVASCRIPT,
        Language.TYPESCRIPT,
        Language.TSX,
        Language.MARKDOWN,
    }
)


def build_code_graph_from_repo(
    repo: GitRepo,
    commit_sha: str,
    *,
    paths: Sequence[str] | None = None,
    max_chunk_lines: int = 80,
    overlap_lines: int = 4,
) -> CodeGraph:
    """Build a `CodeGraph` directly from `GitRepo` contents at `commit_sha`."""
    from proveit.codegraph.parser import detect_language

    resolved_sha = repo.resolve_ref(commit_sha)
    target_paths = list(paths) if paths is not None else repo.list_files_at_sha(resolved_sha)
    selected_paths = [
        rel_path
        for rel_path in target_paths
        if detect_language(rel_path) in _SUPPORTED_INDEX_LANGUAGES
    ]
    contents = repo.read_files_at_sha(resolved_sha, selected_paths)
    return build_code_graph(
        contents,
        commit_sha=resolved_sha,
        max_chunk_lines=max_chunk_lines,
        overlap_lines=overlap_lines,
    )


__all__ = [
    "PARSER_VERSION",
    "CodeGraph",
    "build_code_graph",
    "build_code_graph_from_repo",
    "is_test_file",
]
