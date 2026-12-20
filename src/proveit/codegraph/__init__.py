"""Tree-sitter parsing, AST-aware chunking, symbol index, call graph, and caching."""

from __future__ import annotations

from proveit.codegraph.cache import CodeGraphCache
from proveit.codegraph.graph import (
    CodeGraph,
    build_code_graph,
    build_code_graph_from_repo,
    is_test_file,
)
from proveit.codegraph.models import (
    BlastRadiusReport,
    CallEdge,
    ChunkKind,
    CodeChunk,
    FileParseResult,
    ImportRef,
    Language,
    RawCall,
    SymbolDef,
    SymbolKind,
)
from proveit.codegraph.parser import (
    PARSER_VERSION,
    compute_content_hash,
    detect_language,
    module_name_from_path,
    parse_file,
)

__all__ = [
    "PARSER_VERSION",
    "BlastRadiusReport",
    "CallEdge",
    "ChunkKind",
    "CodeChunk",
    "CodeGraph",
    "CodeGraphCache",
    "FileParseResult",
    "ImportRef",
    "Language",
    "RawCall",
    "SymbolDef",
    "SymbolKind",
    "build_code_graph",
    "build_code_graph_from_repo",
    "compute_content_hash",
    "detect_language",
    "is_test_file",
    "module_name_from_path",
    "parse_file",
]
