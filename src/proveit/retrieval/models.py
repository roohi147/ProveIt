"""Models for hybrid retrieval, fusion, graph expansion, and deterministic context packing."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from proveit.codegraph.models import CodeChunk


class RetrievalConfig(BaseModel):
    """Tunable parameters for hybrid search, re-ranking, graph expansion, and packing."""

    model_config = ConfigDict(frozen=True)

    k_bm25: int = 30
    k_vector: int = 30
    rrf_k: int = 60
    rerank_top_n: int = 30
    final_top_k: int = 8
    graph_expansion: bool = True
    graph_budget: int = 4
    context_token_budget: int = 4000
    query_rewrite: bool = False


class RetrievedChunk(BaseModel):
    """A retrieved chunk with provenance scores across BM25, vector, RRF, rerank, and graph."""

    model_config = ConfigDict(frozen=True)

    chunk: CodeChunk
    score: float
    sources: tuple[str, ...] = ()
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    graph_reason: str | None = None


class PackedContext(BaseModel):
    """Token-budgeted prompt context with deterministic inclusion/exclusion logs."""

    model_config = ConfigDict(frozen=True)

    items: tuple[RetrievedChunk, ...]
    dropped: tuple[RetrievedChunk, ...]
    total_tokens: int
    budget_tokens: int
    context_text: str
    context_hash: str


class RetrievalResult(BaseModel):
    """Complete output of `HybridRetriever.retrieve`."""

    model_config = ConfigDict(frozen=True)

    query: str
    rewritten_queries: tuple[str, ...] = ()
    candidates_count: int
    ranked: tuple[RetrievedChunk, ...]
    packed: PackedContext
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    graph_ms: float = 0.0
    cache_hit: bool = False
