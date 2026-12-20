"""Code-aware identifier tokenizer for SQLite FTS5 BM25 indexing and queries."""

from __future__ import annotations

import re

_SPLIT_IDENT_RE = re.compile(r"[^A-Za-z0-9_]+")
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def tokenize_code_text(text: str) -> list[str]:
    """Tokenize code/docs by splitting `snake_case`, `camelCase`, and dotted/slash paths."""
    if not text:
        return []

    tokens: list[str] = []
    for raw_piece in _SPLIT_IDENT_RE.split(text):
        if not raw_piece:
            continue
        sub_parts: list[str] = []
        for snake_part in raw_piece.split("_"):
            if not snake_part:
                continue
            sub_parts.extend(p.lower() for p in _CAMEL_BOUNDARY_RE.split(snake_part) if p)

        lowered_whole = raw_piece.lower()
        if len(sub_parts) > 1:
            tokens.extend(sub_parts)
            # Keep the combined identifier too for exact snake_case / camelCase matches.
            tokens.append(lowered_whole)
        elif sub_parts:
            tokens.append(sub_parts[0])
    return tokens


def to_fts_document(text: str) -> str:
    """Convert raw text into a whitespace-joined token stream for SQLite FTS5."""
    return " ".join(tokenize_code_text(text))


def to_fts_query(query: str, *, operator: str = "OR") -> str:
    """Build a safe FTS5 match expression from arbitrary user query text."""
    raw_tokens = tokenize_code_text(query)
    if not raw_tokens:
        return ""
    deduped = list(dict.fromkeys(raw_tokens))
    # Quote every token so FTS5 reserved keywords (`NOT`, `OR`, `AND`, `NEAR`) never fail syntax.
    quoted = [f'"{tok}"' for tok in deduped[:32]]
    joiner = f" {operator} "
    return joiner.join(quoted)
