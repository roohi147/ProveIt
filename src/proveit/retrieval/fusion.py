"""Reciprocal Rank Fusion (RRF) for combining BM25 and vector ranked lists."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from proveit.codegraph.models import CodeChunk
from proveit.retrieval.models import RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[CodeChunk]],
    *,
    k: int = 60,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked chunk lists using Reciprocal Rank Fusion (`1 / (k + rank)`)."""
    if k < 0:
        raise ValueError("RRF k must be >= 0")

    scores: dict[str, float] = {}
    chunks_by_id: dict[str, CodeChunk] = {}
    sources_by_id: dict[str, list[str]] = {}
    ranks_by_id: dict[str, dict[str, int]] = {}

    for source_name, items in ranked_lists.items():
        seen_in_source: set[str] = set()
        rank = 0
        for chunk in items:
            if chunk.chunk_id in seen_in_source:
                continue
            seen_in_source.add(chunk.chunk_id)
            rank += 1
            chunks_by_id[chunk.chunk_id] = chunk
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (1.0 / (k + rank))
            sources_by_id.setdefault(chunk.chunk_id, []).append(source_name)
            ranks_by_id.setdefault(chunk.chunk_id, {})[source_name] = rank

    fused: list[RetrievedChunk] = []
    for chunk_id, chunk in chunks_by_id.items():
        src_ranks = ranks_by_id[chunk_id]
        rrf_score = scores[chunk_id]
        fused.append(
            RetrievedChunk(
                chunk=chunk,
                score=rrf_score,
                sources=tuple(sources_by_id[chunk_id]),
                bm25_rank=src_ranks.get("bm25"),
                vector_rank=src_ranks.get("vector"),
                rrf_score=rrf_score,
            )
        )

    fused.sort(
        key=lambda item: (
            -item.rrf_score,
            item.chunk.file,
            item.chunk.start_line,
            item.chunk.chunk_id,
        )
    )
    return fused
