"""Hybrid retrieval: RRF fusion, re-ranking, graph expansion, and deterministic context packing."""

from __future__ import annotations

from proveit.retrieval.cache import (
    RetrievalCache,
    build_retrieval_config_hash,
    normalize_retrieval_query,
)
from proveit.retrieval.fusion import reciprocal_rank_fusion
from proveit.retrieval.models import PackedContext, RetrievalConfig, RetrievalResult, RetrievedChunk
from proveit.retrieval.pipeline import (
    HybridRetriever,
    expand_with_graph,
    pack_context,
    rewrite_query,
)

__all__ = [
    "HybridRetriever",
    "PackedContext",
    "RetrievalCache",
    "RetrievalConfig",
    "RetrievalResult",
    "RetrievedChunk",
    "build_retrieval_config_hash",
    "expand_with_graph",
    "normalize_retrieval_query",
    "pack_context",
    "reciprocal_rank_fusion",
    "rewrite_query",
]
