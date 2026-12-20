"""Models for AST-aware chunks, symbols, imports, call graphs, and blast radius."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class Language(StrEnum):
    """Supported source and documentation languages."""

    PYTHON = "python"
    JAVASCRIPT = "javascript"
    TYPESCRIPT = "typescript"
    TSX = "tsx"
    MARKDOWN = "markdown"
    TEXT = "text"


class SymbolKind(StrEnum):
    """Structural symbol kinds tracked in the symbol index."""

    MODULE = "module"
    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"


class ChunkKind(StrEnum):
    """Semantic chunk categories produced by the AST/doc chunker."""

    MODULE_HEADER = "module_header"
    MODULE_SEGMENT = "module_segment"
    CLASS = "class"
    CLASS_HEADER = "class_header"
    FUNCTION = "function"
    METHOD = "method"
    FUNCTION_PART = "function_part"
    DOC_SECTION = "doc_section"


class CodeChunk(BaseModel):
    """AST-aware or heading-aware chunk covering a 1-indexed inclusive line span."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    file: str
    start_line: int
    end_line: int
    symbol_name: str
    symbol_kind: SymbolKind
    chunk_kind: ChunkKind
    language: Language
    commit_sha: str
    content_hash: str
    text: str
    signature: str = ""
    docstring: str = ""
    overlap_text: str = ""


class SymbolDef(BaseModel):
    """Definition of a module, class, function, or method in the code graph."""

    model_config = ConfigDict(frozen=True)

    symbol_id: str
    name: str
    qualified_name: str
    kind: SymbolKind
    file: str
    start_line: int
    end_line: int
    signature: str = ""
    docstring: str = ""
    language: Language


class ImportRef(BaseModel):
    """An import statement extracted from a source file."""

    model_config = ConfigDict(frozen=True)

    file: str
    module: str
    name: str
    alias: str | None = None
    line: int


class RawCall(BaseModel):
    """Unresolved call site extracted from an AST function/method/module scope."""

    model_config = ConfigDict(frozen=True)

    caller_symbol_id: str
    caller_name: str
    callee_name: str
    callee_base: str | None = None
    file: str
    line: int


class CallEdge(BaseModel):
    """Resolved or candidate call edge between two symbols."""

    model_config = ConfigDict(frozen=True)

    caller_id: str
    caller_name: str
    caller_file: str
    callee_name: str
    callee_id: str | None = None
    callee_file: str | None = None
    line: int


class FileParseResult(BaseModel):
    """Cached per-file parse output (chunks, symbols, imports, and call sites)."""

    model_config = ConfigDict(frozen=True)

    file: str
    language: Language
    content_hash: str
    chunks: tuple[CodeChunk, ...]
    symbols: tuple[SymbolDef, ...]
    imports: tuple[ImportRef, ...]
    calls: tuple[RawCall, ...]


class BlastRadiusReport(BaseModel):
    """Impacted symbols, callers, and mapped tests for a set of changed files/lines."""

    model_config = ConfigDict(frozen=True)

    impacted_symbols: tuple[SymbolDef, ...]
    caller_edges: tuple[CallEdge, ...]
    related_tests: tuple[str, ...]
