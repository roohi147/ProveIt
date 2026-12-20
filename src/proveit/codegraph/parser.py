"""Tree-sitter AST parser and line-partitioning chunker for Python, JS/TS, and Markdown."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath

import tree_sitter
import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_typescript
from tree_sitter import Node

from proveit.codegraph.models import (
    ChunkKind,
    CodeChunk,
    FileParseResult,
    ImportRef,
    Language,
    RawCall,
    SymbolDef,
    SymbolKind,
)

PARSER_VERSION = "1.0"

_EXT_TO_LANGUAGE: dict[str, Language] = {
    ".py": Language.PYTHON,
    ".pyi": Language.PYTHON,
    ".js": Language.JAVASCRIPT,
    ".mjs": Language.JAVASCRIPT,
    ".cjs": Language.JAVASCRIPT,
    ".jsx": Language.JAVASCRIPT,
    ".ts": Language.TYPESCRIPT,
    ".mts": Language.TYPESCRIPT,
    ".cts": Language.TYPESCRIPT,
    ".tsx": Language.TSX,
    ".md": Language.MARKDOWN,
    ".markdown": Language.MARKDOWN,
}


@dataclass(frozen=True)
class _RawRegion:
    start_line: int
    end_line: int
    symbol_name: str
    symbol_kind: SymbolKind
    chunk_kind: ChunkKind
    signature: str = ""
    docstring: str = ""
    stmt_spans: tuple[tuple[int, int], ...] = ()
    register_symbol: bool = True


def detect_language(rel_path: str) -> Language:
    """Detect source or documentation language from file extension."""
    suffix = PurePosixPath(rel_path.replace("\\", "/")).suffix.lower()
    return _EXT_TO_LANGUAGE.get(suffix, Language.TEXT)


def compute_content_hash(content: str) -> str:
    """Return deterministic SHA-256 hex digest of text content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def module_name_from_path(rel_path: str) -> str:
    """Convert a repository-relative path into a dotted module identifier."""
    posix = rel_path.replace("\\", "/").strip("/")
    pure = PurePosixPath(posix)
    parts = list(pure.parts)
    if parts and parts[0] == "src" and len(parts) > 1:
        parts = parts[1:]
    if not parts:
        return "module"
    stem = PurePosixPath(parts[-1]).stem
    if stem == "__init__" and len(parts) > 1:
        return ".".join(parts[:-1])
    parts[-1] = stem
    return ".".join(parts)


@lru_cache(maxsize=8)
def _get_parser(language: Language) -> tree_sitter.Parser:
    if language == Language.PYTHON:
        lang = tree_sitter.Language(tree_sitter_python.language())
    elif language == Language.JAVASCRIPT:
        lang = tree_sitter.Language(tree_sitter_javascript.language())
    elif language == Language.TYPESCRIPT:
        lang = tree_sitter.Language(tree_sitter_typescript.language_typescript())
    elif language == Language.TSX:
        lang = tree_sitter.Language(tree_sitter_typescript.language_tsx())
    else:
        raise ValueError(f"Tree-sitter parser unavailable for language: {language}")
    return tree_sitter.Parser(lang)


def _node_text(source_bytes: bytes, node: Node) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _node_line_span(node: Node, total_lines: int) -> tuple[int, int]:
    start_line = node.start_point[0] + 1
    end_row, end_col = node.end_point
    end_line = end_row if (end_col == 0 and end_row > node.start_point[0]) else end_row + 1
    start_line = max(1, min(start_line, total_lines))
    end_line = max(start_line, min(end_line, total_lines))
    return start_line, end_line


def _find_child(node: Node, *node_types: str) -> Node | None:
    for child in node.children:
        if child.type in node_types:
            return child
    return None


def _extract_py_docstring(source_bytes: bytes, body_node: Node | None) -> str:
    if body_node is None:
        return ""
    for child in body_node.children:
        if child.type == "comment":
            continue
        if child.type == "expression_statement":
            str_node = _find_child(child, "string")
            if str_node is not None:
                raw = _node_text(source_bytes, str_node).strip()
                for quote in ('"""', "'''", '"', "'"):
                    if raw.startswith(quote) and raw.endswith(quote) and len(raw) >= 2 * len(quote):
                        return raw[len(quote) : -len(quote)].strip()
                return raw
        break
    return ""


def _extract_signature(lines: Sequence[str], start_line: int, max_scan: int = 5) -> str:
    collected: list[str] = []
    limit = min(len(lines), start_line + max_scan - 1)
    for line_no in range(start_line, limit + 1):
        stripped = lines[line_no - 1].strip()
        if not stripped:
            continue
        collected.append(stripped)
        if stripped.endswith(":") or "{" in stripped or "=>" in stripped:
            break
    sig = " ".join(collected)
    return sig[:240]


def _extract_python_regions_and_imports(
    root: Node,
    source_bytes: bytes,
    lines: Sequence[str],
    rel_path: str,
    mod_name: str,
) -> tuple[list[_RawRegion], list[ImportRef], list[RawCall]]:
    total_lines = len(lines)
    regions: list[_RawRegion] = []
    imports: list[ImportRef] = []
    calls: list[RawCall] = []
    module_symbol_id = f"{rel_path}::{mod_name}"

    def _collect_calls(node: Node, caller_id: str, caller_name: str) -> None:
        if node.type == "call":
            func_node = node.child_by_field_name("function")
            if func_node is not None:
                line_no = node.start_point[0] + 1
                if func_node.type == "identifier":
                    calls.append(
                        RawCall(
                            caller_symbol_id=caller_id,
                            caller_name=caller_name,
                            callee_name=_node_text(source_bytes, func_node),
                            file=rel_path,
                            line=line_no,
                        )
                    )
                elif func_node.type == "attribute":
                    obj_node = func_node.child_by_field_name("object")
                    attr_node = func_node.child_by_field_name("attribute")
                    if attr_node is not None:
                        base_name = (
                            _node_text(source_bytes, obj_node) if obj_node is not None else None
                        )
                        calls.append(
                            RawCall(
                                caller_symbol_id=caller_id,
                                caller_name=caller_name,
                                callee_name=_node_text(source_bytes, attr_node),
                                callee_base=base_name,
                                file=rel_path,
                                line=line_no,
                            )
                        )
        for child in node.children:
            if child.type in ("function_definition", "class_definition", "decorated_definition"):
                continue
            _collect_calls(child, caller_id, caller_name)

    def _handle_function(fn_node: Node, outer_node: Node, class_name: str | None) -> None:
        name_node = fn_node.child_by_field_name("name")
        if name_node is None:
            return
        fn_name = _node_text(source_bytes, name_node)
        qual = f"{mod_name}.{class_name}.{fn_name}" if class_name else f"{mod_name}.{fn_name}"
        symbol_name = f"{class_name}.{fn_name}" if class_name else fn_name
        kind = SymbolKind.METHOD if class_name else SymbolKind.FUNCTION
        chunk_kind = ChunkKind.METHOD if class_name else ChunkKind.FUNCTION
        start_line, end_line = _node_line_span(outer_node, total_lines)
        body_node = fn_node.child_by_field_name("body")
        stmt_spans: list[tuple[int, int]] = []
        if body_node is not None:
            for stmt in body_node.children:
                if stmt.is_named:
                    stmt_spans.append(_node_line_span(stmt, total_lines))
        sig_start = fn_node.start_point[0] + 1
        regions.append(
            _RawRegion(
                start_line=start_line,
                end_line=end_line,
                symbol_name=symbol_name,
                symbol_kind=kind,
                chunk_kind=chunk_kind,
                signature=_extract_signature(lines, sig_start),
                docstring=_extract_py_docstring(source_bytes, body_node),
                stmt_spans=tuple(stmt_spans),
            )
        )
        caller_id = f"{rel_path}::{qual}"
        if body_node is not None:
            _collect_calls(body_node, caller_id, symbol_name)
        else:
            _collect_calls(fn_node, caller_id, symbol_name)

    def _handle_class(cls_node: Node, outer_node: Node) -> None:
        name_node = cls_node.child_by_field_name("name")
        if name_node is None:
            return
        cls_name = _node_text(source_bytes, name_node)
        start_line, end_line = _node_line_span(outer_node, total_lines)
        body_node = cls_node.child_by_field_name("body")
        sig = _extract_signature(lines, cls_node.start_point[0] + 1)
        doc = _extract_py_docstring(source_bytes, body_node)

        methods: list[tuple[Node, Node]] = []
        if body_node is not None:
            for member in body_node.children:
                if member.type == "function_definition":
                    methods.append((member, member))
                elif member.type == "decorated_definition":
                    inner = _find_child(member, "function_definition")
                    if inner is not None:
                        methods.append((inner, member))

        if not methods:
            regions.append(
                _RawRegion(
                    start_line=start_line,
                    end_line=end_line,
                    symbol_name=cls_name,
                    symbol_kind=SymbolKind.CLASS,
                    chunk_kind=ChunkKind.CLASS,
                    signature=sig,
                    docstring=doc,
                )
            )
            return

        first_method_start = min(_node_line_span(outer, total_lines)[0] for _, outer in methods)
        header_end = max(start_line, first_method_start - 1)
        regions.append(
            _RawRegion(
                start_line=start_line,
                end_line=header_end,
                symbol_name=cls_name,
                symbol_kind=SymbolKind.CLASS,
                chunk_kind=ChunkKind.CLASS_HEADER,
                signature=sig,
                docstring=doc,
            )
        )
        for fn_node, m_outer in methods:
            _handle_function(fn_node, m_outer, cls_name)

    def _handle_import(node: Node) -> None:
        line_no = node.start_point[0] + 1
        if node.type == "import_statement":
            for child in node.children:
                if child.type == "dotted_name":
                    mod = _node_text(source_bytes, child)
                    imports.append(ImportRef(file=rel_path, module=mod, name=mod, line=line_no))
                elif child.type == "aliased_import":
                    mod_node = child.child_by_field_name("name")
                    alias_node = child.child_by_field_name("alias")
                    if mod_node is not None:
                        mod = _node_text(source_bytes, mod_node)
                        alias = _node_text(source_bytes, alias_node) if alias_node else None
                        imports.append(
                            ImportRef(
                                file=rel_path, module=mod, name=mod, alias=alias, line=line_no
                            )
                        )
        elif node.type == "import_from_statement":
            mod_node = node.child_by_field_name("module_name")
            mod = _node_text(source_bytes, mod_node) if mod_node is not None else ""
            past_import_kw = False
            for child in node.children:
                if child.type == "import":
                    past_import_kw = True
                    continue
                if not past_import_kw:
                    continue
                if child.type in ("dotted_name", "identifier"):
                    name = _node_text(source_bytes, child)
                    imports.append(ImportRef(file=rel_path, module=mod, name=name, line=line_no))
                elif child.type == "aliased_import":
                    name_node = child.child_by_field_name("name")
                    alias_node = child.child_by_field_name("alias")
                    if name_node is not None:
                        name = _node_text(source_bytes, name_node)
                        alias = _node_text(source_bytes, alias_node) if alias_node else None
                        imports.append(
                            ImportRef(
                                file=rel_path, module=mod, name=name, alias=alias, line=line_no
                            )
                        )

    for child in root.children:
        if child.type in ("import_statement", "import_from_statement"):
            _handle_import(child)
        elif child.type == "function_definition":
            _handle_function(child, child, None)
        elif child.type == "class_definition":
            _handle_class(child, child)
        elif child.type == "decorated_definition":
            inner_fn = _find_child(child, "function_definition")
            inner_cls = _find_child(child, "class_definition")
            if inner_fn is not None:
                _handle_function(inner_fn, child, None)
            elif inner_cls is not None:
                _handle_class(inner_cls, child)
        else:
            _collect_calls(child, module_symbol_id, mod_name)

    return regions, imports, calls


def _extract_js_ts_regions_and_imports(
    root: Node,
    source_bytes: bytes,
    lines: Sequence[str],
    rel_path: str,
    mod_name: str,
) -> tuple[list[_RawRegion], list[ImportRef], list[RawCall]]:
    total_lines = len(lines)
    regions: list[_RawRegion] = []
    imports: list[ImportRef] = []
    calls: list[RawCall] = []
    module_symbol_id = f"{rel_path}::{mod_name}"

    def _collect_calls(node: Node, caller_id: str, caller_name: str) -> None:
        if node.type == "call_expression":
            fn_node = node.child_by_field_name("function")
            if fn_node is not None:
                line_no = node.start_point[0] + 1
                if fn_node.type == "identifier":
                    calls.append(
                        RawCall(
                            caller_symbol_id=caller_id,
                            caller_name=caller_name,
                            callee_name=_node_text(source_bytes, fn_node),
                            file=rel_path,
                            line=line_no,
                        )
                    )
                elif fn_node.type == "member_expression":
                    obj_node = fn_node.child_by_field_name("object")
                    prop_node = fn_node.child_by_field_name("property")
                    if prop_node is not None:
                        base_name = (
                            _node_text(source_bytes, obj_node) if obj_node is not None else None
                        )
                        calls.append(
                            RawCall(
                                caller_symbol_id=caller_id,
                                caller_name=caller_name,
                                callee_name=_node_text(source_bytes, prop_node),
                                callee_base=base_name,
                                file=rel_path,
                                line=line_no,
                            )
                        )
        for child in node.children:
            if child.type in (
                "function_declaration",
                "generator_function_declaration",
                "class_declaration",
                "method_definition",
                "arrow_function",
                "function_expression",
            ):
                continue
            _collect_calls(child, caller_id, caller_name)

    def _handle_fn(
        fn_node: Node,
        outer_node: Node,
        name: str,
        class_name: str | None = None,
    ) -> None:
        qual = f"{mod_name}.{class_name}.{name}" if class_name else f"{mod_name}.{name}"
        symbol_name = f"{class_name}.{name}" if class_name else name
        kind = SymbolKind.METHOD if class_name else SymbolKind.FUNCTION
        chunk_kind = ChunkKind.METHOD if class_name else ChunkKind.FUNCTION
        start_line, end_line = _node_line_span(outer_node, total_lines)
        body_node = fn_node.child_by_field_name("body")
        stmt_spans: list[tuple[int, int]] = []
        if body_node is not None and body_node.type == "statement_block":
            for stmt in body_node.children:
                if stmt.is_named:
                    stmt_spans.append(_node_line_span(stmt, total_lines))
        regions.append(
            _RawRegion(
                start_line=start_line,
                end_line=end_line,
                symbol_name=symbol_name,
                symbol_kind=kind,
                chunk_kind=chunk_kind,
                signature=_extract_signature(lines, fn_node.start_point[0] + 1),
                stmt_spans=tuple(stmt_spans),
            )
        )
        caller_id = f"{rel_path}::{qual}"
        if body_node is not None:
            _collect_calls(body_node, caller_id, symbol_name)

    def _handle_class(cls_node: Node, outer_node: Node) -> None:
        name_node = cls_node.child_by_field_name("name")
        if name_node is None:
            return
        cls_name = _node_text(source_bytes, name_node)
        start_line, end_line = _node_line_span(outer_node, total_lines)
        body_node = cls_node.child_by_field_name("body")
        sig = _extract_signature(lines, cls_node.start_point[0] + 1)

        methods: list[tuple[Node, str]] = []
        if body_node is not None:
            for member in body_node.children:
                if member.type == "method_definition":
                    m_name_node = member.child_by_field_name("name")
                    if m_name_node is not None:
                        methods.append((member, _node_text(source_bytes, m_name_node)))

        if not methods:
            regions.append(
                _RawRegion(
                    start_line=start_line,
                    end_line=end_line,
                    symbol_name=cls_name,
                    symbol_kind=SymbolKind.CLASS,
                    chunk_kind=ChunkKind.CLASS,
                    signature=sig,
                )
            )
            return

        first_start = min(_node_line_span(m, total_lines)[0] for m, _ in methods)
        header_end = max(start_line, first_start - 1)
        regions.append(
            _RawRegion(
                start_line=start_line,
                end_line=header_end,
                symbol_name=cls_name,
                symbol_kind=SymbolKind.CLASS,
                chunk_kind=ChunkKind.CLASS_HEADER,
                signature=sig,
            )
        )
        for m_node, m_name in methods:
            _handle_fn(m_node, m_node, m_name, class_name=cls_name)

    def _handle_import(imp_node: Node) -> None:
        line_no = imp_node.start_point[0] + 1
        src_node = imp_node.child_by_field_name("source")
        mod = ""
        if src_node is not None:
            mod = _node_text(source_bytes, src_node).strip("'\"")
        clause = _find_child(imp_node, "import_clause")
        if clause is None:
            if mod:
                imports.append(ImportRef(file=rel_path, module=mod, name="*", line=line_no))
            return
        for child in clause.children:
            if child.type == "identifier":
                imports.append(
                    ImportRef(
                        file=rel_path,
                        module=mod,
                        name=_node_text(source_bytes, child),
                        line=line_no,
                    )
                )
            elif child.type == "named_imports":
                for spec in child.children:
                    if spec.type == "import_specifier":
                        n_node = spec.child_by_field_name("name")
                        a_node = spec.child_by_field_name("alias")
                        if n_node is not None:
                            imports.append(
                                ImportRef(
                                    file=rel_path,
                                    module=mod,
                                    name=_node_text(source_bytes, n_node),
                                    alias=_node_text(source_bytes, a_node) if a_node else None,
                                    line=line_no,
                                )
                            )

    def _handle_decl(decl_node: Node, outer_node: Node) -> bool:
        for child in decl_node.children:
            if child.type == "variable_declarator":
                name_node = child.child_by_field_name("name")
                val_node = child.child_by_field_name("value")
                if (
                    name_node is not None
                    and val_node is not None
                    and val_node.type in ("arrow_function", "function_expression")
                ):
                    _handle_fn(val_node, outer_node, _node_text(source_bytes, name_node))
                    return True
        return False

    for child in root.children:
        if child.type == "import_statement":
            _handle_import(child)
        elif child.type in ("function_declaration", "generator_function_declaration"):
            name_node = child.child_by_field_name("name")
            if name_node is not None:
                _handle_fn(child, child, _node_text(source_bytes, name_node))
        elif child.type == "class_declaration":
            _handle_class(child, child)
        elif child.type in ("lexical_declaration", "variable_declaration"):
            if not _handle_decl(child, child):
                _collect_calls(child, module_symbol_id, mod_name)
        elif child.type == "export_statement":
            inner_fn = _find_child(child, "function_declaration", "generator_function_declaration")
            inner_cls = _find_child(child, "class_declaration")
            inner_decl = _find_child(child, "lexical_declaration", "variable_declaration")
            if inner_fn is not None:
                name_node = inner_fn.child_by_field_name("name")
                if name_node is not None:
                    _handle_fn(inner_fn, child, _node_text(source_bytes, name_node))
            elif inner_cls is not None:
                _handle_class(inner_cls, child)
            elif inner_decl is not None and _handle_decl(inner_decl, child):
                pass
            else:
                _collect_calls(child, module_symbol_id, mod_name)
        else:
            _collect_calls(child, module_symbol_id, mod_name)

    return regions, imports, calls


def _extract_markdown_regions(lines: Sequence[str], mod_name: str) -> list[_RawRegion]:
    """Split Markdown into non-overlapping heading sections while ignoring fenced code blocks."""
    total_lines = len(lines)
    if total_lines == 0:
        return []

    heading_starts: list[tuple[int, str]] = []
    in_fence = False
    for idx, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if stripped.startswith("#"):
            hashes, _, rest = stripped.partition(" ")
            if 1 <= len(hashes) <= 6 and hashes == "#" * len(hashes) and rest.strip():
                heading_starts.append((idx, rest.strip()))

    if not heading_starts:
        return [
            _RawRegion(
                start_line=1,
                end_line=total_lines,
                symbol_name=mod_name,
                symbol_kind=SymbolKind.MODULE,
                chunk_kind=ChunkKind.DOC_SECTION,
                register_symbol=False,
            )
        ]

    regions: list[_RawRegion] = []
    if heading_starts[0][0] > 1:
        regions.append(
            _RawRegion(
                start_line=1,
                end_line=heading_starts[0][0] - 1,
                symbol_name=f"{mod_name} (preamble)",
                symbol_kind=SymbolKind.MODULE,
                chunk_kind=ChunkKind.DOC_SECTION,
                register_symbol=False,
            )
        )

    for i, (start_line, title) in enumerate(heading_starts):
        end_line = heading_starts[i + 1][0] - 1 if i + 1 < len(heading_starts) else total_lines
        regions.append(
            _RawRegion(
                start_line=start_line,
                end_line=end_line,
                symbol_name=title,
                symbol_kind=SymbolKind.MODULE,
                chunk_kind=ChunkKind.DOC_SECTION,
                signature=lines[start_line - 1].strip(),
                register_symbol=False,
            )
        )
    return regions


def _split_large_region(
    region: _RawRegion,
    lines: Sequence[str],
    max_chunk_lines: int,
    overlap_lines: int,
) -> list[tuple[int, int, ChunkKind, str]]:
    """Split an oversized region on statement boundaries into disjoint `[s, e]` spans."""
    span_len = region.end_line - region.start_line + 1
    if span_len <= max_chunk_lines:
        return [(region.start_line, region.end_line, region.chunk_kind, "")]

    # Collect valid break points (statement end lines inside the region).
    stmt_ends = sorted(
        {
            end
            for start, end in region.stmt_spans
            if region.start_line <= start <= end < region.end_line
        }
    )

    parts: list[tuple[int, int, ChunkKind, str]] = []
    cur_start = region.start_line
    while cur_start <= region.end_line:
        remaining = region.end_line - cur_start + 1
        if remaining <= max_chunk_lines:
            cur_end = region.end_line
        else:
            limit_end = cur_start + max_chunk_lines - 1
            candidates = [e for e in stmt_ends if cur_start <= e <= limit_end]
            cur_end = candidates[-1] if candidates else limit_end

        overlap = ""
        if parts and overlap_lines > 0:
            ov_start = max(region.start_line, cur_start - overlap_lines)
            overlap = "\n".join(lines[ov_start - 1 : cur_start - 1])

        kind = region.chunk_kind if not parts else ChunkKind.FUNCTION_PART
        parts.append((cur_start, cur_end, kind, overlap))
        cur_start = cur_end + 1

    return parts


def _build_partitioned_chunks(
    rel_path: str,
    language: Language,
    commit_sha: str,
    mod_name: str,
    lines: Sequence[str],
    regions: Sequence[_RawRegion],
    max_chunk_lines: int,
    overlap_lines: int,
) -> list[CodeChunk]:
    """Turn extracted AST/doc regions into a strict, non-overlapping partition of `1..N`."""
    total_lines = len(lines)
    if total_lines == 0:
        return []

    sorted_regions = sorted(regions, key=lambda r: (r.start_line, r.end_line))
    chunks: list[CodeChunk] = []
    cursor = 1

    def _emit_chunk(
        start_line: int,
        end_line: int,
        symbol_name: str,
        symbol_kind: SymbolKind,
        chunk_kind: ChunkKind,
        signature: str = "",
        docstring: str = "",
        overlap_text: str = "",
    ) -> None:
        text = "\n".join(lines[start_line - 1 : end_line])
        c_hash = compute_content_hash(text)
        chunk_id = f"{rel_path}:{start_line}-{end_line}:{c_hash[:12]}"
        chunks.append(
            CodeChunk(
                chunk_id=chunk_id,
                file=rel_path,
                start_line=start_line,
                end_line=end_line,
                symbol_name=symbol_name,
                symbol_kind=symbol_kind,
                chunk_kind=chunk_kind,
                language=language,
                commit_sha=commit_sha,
                content_hash=c_hash,
                text=text,
                signature=signature,
                docstring=docstring,
                overlap_text=overlap_text,
            )
        )

    for region in sorted_regions:
        if region.end_line < cursor:
            continue
        r_start = max(region.start_line, cursor)
        if r_start > cursor:
            gap_kind = ChunkKind.MODULE_HEADER if cursor == 1 else ChunkKind.MODULE_SEGMENT
            _emit_chunk(
                cursor,
                r_start - 1,
                mod_name,
                SymbolKind.MODULE,
                gap_kind,
            )

        effective = _RawRegion(
            start_line=r_start,
            end_line=region.end_line,
            symbol_name=region.symbol_name,
            symbol_kind=region.symbol_kind,
            chunk_kind=region.chunk_kind,
            signature=region.signature,
            docstring=region.docstring,
            stmt_spans=region.stmt_spans,
            register_symbol=region.register_symbol,
        )
        for p_start, p_end, p_kind, overlap_text in _split_large_region(
            effective, lines, max_chunk_lines, overlap_lines
        ):
            _emit_chunk(
                p_start,
                p_end,
                effective.symbol_name,
                effective.symbol_kind,
                p_kind,
                signature=effective.signature if p_start == effective.start_line else "",
                docstring=effective.docstring if p_start == effective.start_line else "",
                overlap_text=overlap_text,
            )
        cursor = region.end_line + 1

    if cursor <= total_lines:
        tail_kind = ChunkKind.MODULE_HEADER if cursor == 1 else ChunkKind.MODULE_SEGMENT
        _emit_chunk(cursor, total_lines, mod_name, SymbolKind.MODULE, tail_kind)

    return chunks


def parse_file(
    rel_path: str,
    content: str,
    commit_sha: str = "",
    *,
    max_chunk_lines: int = 80,
    overlap_lines: int = 4,
) -> FileParseResult:
    """Parse one source or doc file into AST-aware chunks, symbols, imports, and call sites."""
    if max_chunk_lines < 1:
        raise ValueError("max_chunk_lines must be >= 1")
    norm_path = rel_path.replace("\\", "/")
    language = detect_language(norm_path)
    content_hash = compute_content_hash(content)
    lines = content.splitlines()
    mod_name = module_name_from_path(norm_path)

    regions: list[_RawRegion] = []
    imports: list[ImportRef] = []
    calls: list[RawCall] = []

    if lines:
        if language == Language.PYTHON:
            src_bytes = content.encode("utf-8")
            tree = _get_parser(language).parse(src_bytes)
            regions, imports, calls = _extract_python_regions_and_imports(
                tree.root_node, src_bytes, lines, norm_path, mod_name
            )
        elif language in (Language.JAVASCRIPT, Language.TYPESCRIPT, Language.TSX):
            src_bytes = content.encode("utf-8")
            tree = _get_parser(language).parse(src_bytes)
            regions, imports, calls = _extract_js_ts_regions_and_imports(
                tree.root_node, src_bytes, lines, norm_path, mod_name
            )
        elif language == Language.MARKDOWN:
            regions = _extract_markdown_regions(lines, mod_name)

    chunks = _build_partitioned_chunks(
        norm_path,
        language,
        commit_sha,
        mod_name,
        lines,
        regions,
        max_chunk_lines=max_chunk_lines,
        overlap_lines=overlap_lines,
    )

    symbols: list[SymbolDef] = []
    if lines and language in (
        Language.PYTHON,
        Language.JAVASCRIPT,
        Language.TYPESCRIPT,
        Language.TSX,
    ):
        symbols.append(
            SymbolDef(
                symbol_id=f"{norm_path}::{mod_name}",
                name=mod_name.split(".")[-1],
                qualified_name=mod_name,
                kind=SymbolKind.MODULE,
                file=norm_path,
                start_line=1,
                end_line=len(lines),
                language=language,
            )
        )
        # Reconstruct full class end_line when class was split into CLASS_HEADER + METHODs.
        class_end_map: dict[str, int] = {}
        for region in regions:
            if region.symbol_kind in (SymbolKind.CLASS, SymbolKind.METHOD):
                cls_key = region.symbol_name.split(".")[0]
                class_end_map[cls_key] = max(class_end_map.get(cls_key, 0), region.end_line)

        for region in regions:
            if not region.register_symbol:
                continue
            qual = f"{mod_name}.{region.symbol_name}"
            short_name = region.symbol_name.split(".")[-1]
            end_line = (
                class_end_map.get(region.symbol_name, region.end_line)
                if region.symbol_kind == SymbolKind.CLASS
                else region.end_line
            )
            symbols.append(
                SymbolDef(
                    symbol_id=f"{norm_path}::{qual}",
                    name=short_name,
                    qualified_name=qual,
                    kind=region.symbol_kind,
                    file=norm_path,
                    start_line=region.start_line,
                    end_line=end_line,
                    signature=region.signature,
                    docstring=region.docstring,
                    language=language,
                )
            )

    return FileParseResult(
        file=norm_path,
        language=language,
        content_hash=content_hash,
        chunks=tuple(chunks),
        symbols=tuple(symbols),
        imports=tuple(imports),
        calls=tuple(calls),
    )
