"""Indexing subsystem: code-aware FTS5 tokenization, embeddings, rerankers, and SQLite store."""

from __future__ import annotations

from proveit.index.cache import CachedEmbedder, EmbeddingCache
from proveit.index.embeddings import (
    Embedder,
    EmbeddingLoadError,
    FastEmbedder,
    FastEmbedReranker,
    GeminiEmbedder,
    HashEmbedder,
    LLMReranker,
    Reranker,
    TokenOverlapReranker,
    format_chunk_for_embedding,
)
from proveit.index.store import IndexStats, IndexStore, SearchHit
from proveit.index.tokenizer import to_fts_document, to_fts_query, tokenize_code_text

__all__ = [
    "CachedEmbedder",
    "Embedder",
    "EmbeddingCache",
    "EmbeddingLoadError",
    "FastEmbedReranker",
    "FastEmbedder",
    "GeminiEmbedder",
    "HashEmbedder",
    "IndexStats",
    "IndexStore",
    "LLMReranker",
    "Reranker",
    "SearchHit",
    "TokenOverlapReranker",
    "format_chunk_for_embedding",
    "to_fts_document",
    "to_fts_query",
    "tokenize_code_text",
]
