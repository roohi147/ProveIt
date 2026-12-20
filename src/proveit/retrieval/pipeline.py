"""Hybrid retrieval pipeline: BM25 + vector -> RRF -> rerank -> graph expansion -> context pack."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence

import structlog
from pydantic import BaseModel, Field

from proveit.codegraph.graph import CodeGraph
from proveit.codegraph.models import CodeChunk
from proveit.index.embeddings import Reranker, format_chunk_for_embedding
from proveit.index.store import IndexStore
from proveit.llm.client import LLMClient
from proveit.llm.models import ChatMessage, MessageRole
from proveit.llm.pricing import estimate_text_tokens
from proveit.llm.structured import complete_structured
from proveit.retrieval.cache import RetrievalCache, build_retrieval_config_hash
from proveit.retrieval.fusion import reciprocal_rank_fusion
from proveit.retrieval.models import PackedContext, RetrievalConfig, RetrievalResult, RetrievedChunk

_log = structlog.get_logger(__name__)


class _QueryRewriteOut(BaseModel):
    queries: list[str] = Field(default_factory=list)
    symbol_guesses: list[str] = Field(default_factory=list)


def rewrite_query(
    question: str,
    llm_client: LLMClient,
    *,
    model: str | None = None,
) -> tuple[list[str], list[str]]:
    """Use `fast_model` to expand a vague question into search queries and symbol guesses."""
    msg = ChatMessage(
        role=MessageRole.USER,
        content=(
            "Rewrite this codebase question into 1-3 concise code search queries and "
            "probable function/class symbol names.\n"
            'Return JSON: {"queries": [...], "symbol_guesses": [...]}.\n'
            f"Question: {question}"
        ),
    )
    res = complete_structured(
        llm_client,
        [msg],
        _QueryRewriteOut,
        model=model or llm_client.fast_model,
        prompt_version="query_rewrite.v1",
        max_output_tokens=256,
    )
    if res.parsed is None:
        return [], []
    queries = [q.strip() for q in res.parsed.queries if q.strip()][:3]
    symbols = [s.strip() for s in res.parsed.symbol_guesses if s.strip()][:5]
    return queries, symbols


def expand_with_graph(
    selected: Sequence[RetrievedChunk],
    *,
    code_graph: CodeGraph,
    index_store: IndexStore,
    commit_sha: str,
    budget: int = 4,
    symbol_guesses: Sequence[str] = (),
) -> list[RetrievedChunk]:
    """Expand top results with callers, callees, and guessed symbol definitions."""
    if budget <= 0:
        return []

    seen_ids = {item.chunk.chunk_id for item in selected}
    seen_spans = {
        (item.chunk.file, item.chunk.start_line, item.chunk.end_line) for item in selected
    }
    expanded: list[RetrievedChunk] = []

    def _try_add_symbol_chunks(file_path: str, start_line: int, end_line: int, reason: str) -> None:
        if len(expanded) >= budget:
            return
        chunks = index_store.chunks_for_file(
            file_path, commit_sha, start_line=start_line, end_line=end_line
        )
        for chunk in chunks:
            if len(expanded) >= budget:
                return
            span = (chunk.file, chunk.start_line, chunk.end_line)
            if chunk.chunk_id in seen_ids or span in seen_spans:
                continue
            seen_ids.add(chunk.chunk_id)
            seen_spans.add(span)
            expanded.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=0.0,
                    sources=("graph",),
                    graph_reason=reason,
                )
            )

    for guess in symbol_guesses:
        for sym in code_graph.find_symbol(guess):
            _try_add_symbol_chunks(
                sym.file,
                sym.start_line,
                sym.end_line,
                f"symbol match for '{guess}'",
            )

    for item in selected:
        if len(expanded) >= budget:
            break
        mid_line = (item.chunk.start_line + item.chunk.end_line) // 2
        enclosing = code_graph.symbol_at_line(item.chunk.file, mid_line)
        if enclosing is None:
            continue

        for edge in code_graph.callees_of(enclosing.symbol_id):
            if edge.callee_id and edge.callee_id in code_graph.symbols_by_id:
                callee = code_graph.symbols_by_id[edge.callee_id]
                _try_add_symbol_chunks(
                    callee.file,
                    callee.start_line,
                    callee.end_line,
                    f"callee of {enclosing.name}",
                )

        for edge in code_graph.callers_of(enclosing.symbol_id):
            caller = code_graph.symbols_by_id.get(edge.caller_id)
            if caller is not None:
                _try_add_symbol_chunks(
                    caller.file,
                    caller.start_line,
                    caller.end_line,
                    f"caller of {enclosing.name}",
                )

    return expanded


def _format_packed_block(index: int, item: RetrievedChunk) -> str:
    chunk = item.chunk
    via = "+".join(item.sources) if item.sources else "unknown"
    meta = (
        f"[{index}] {chunk.file}:{chunk.start_line}-{chunk.end_line} "
        f"(symbol: {chunk.symbol_name}, via: {via}"
    )
    if item.graph_reason:
        meta += f", graph: {item.graph_reason}"
    meta += ")"
    return f"--- {meta} ---\n{chunk.text}"


def pack_context(
    ranked_chunks: Sequence[RetrievedChunk],
    *,
    budget_tokens: int,
) -> PackedContext:
    """Deterministically pack ranked chunks within `budget_tokens` and log what was cut."""
    if budget_tokens < 1:
        raise ValueError("budget_tokens must be >= 1")

    included: list[RetrievedChunk] = []
    dropped: list[RetrievedChunk] = []
    blocks: list[str] = []
    total_tokens = 0

    for item in ranked_chunks:
        block = _format_packed_block(len(included) + 1, item)
        block_tokens = estimate_text_tokens(block)
        if total_tokens + block_tokens <= budget_tokens:
            included.append(item)
            blocks.append(block)
            total_tokens += block_tokens
        elif not included:
            # Ensure the top chunk still contributes a deterministic bounded prefix.
            max_chars = max(64, budget_tokens * 4)
            truncated = block[:max_chars]
            included.append(item)
            blocks.append(truncated)
            total_tokens = estimate_text_tokens(truncated)
        else:
            dropped.append(item)

    context_text = "\n\n".join(blocks)
    context_hash = hashlib.sha256(context_text.encode("utf-8")).hexdigest()

    _log.debug(
        "retrieval.pack_context",
        included_chunks=[c.chunk.chunk_id for c in included],
        dropped_chunks=[c.chunk.chunk_id for c in dropped],
        total_tokens=total_tokens,
        budget_tokens=budget_tokens,
    )
    return PackedContext(
        items=tuple(included),
        dropped=tuple(dropped),
        total_tokens=total_tokens,
        budget_tokens=budget_tokens,
        context_text=context_text,
        context_hash=context_hash,
    )


class HybridRetriever:
    """End-to-end hybrid retriever: BM25 + vector -> RRF -> rerank -> graph expansion -> pack."""

    def __init__(
        self,
        index_store: IndexStore,
        *,
        code_graph: CodeGraph | None = None,
        reranker: Reranker | None = None,
        llm_client: LLMClient | None = None,
        config: RetrievalConfig | None = None,
        cache: RetrievalCache | None = None,
    ) -> None:
        self.index_store = index_store
        self.code_graph = code_graph
        self.reranker = reranker
        self.llm_client = llm_client
        self.config = config or RetrievalConfig()
        self.cache = cache

    def retrieve(
        self,
        query: str,
        commit_sha: str,
        *,
        config_override: RetrievalConfig | None = None,
    ) -> RetrievalResult:
        """Execute hybrid retrieval for `query` against `commit_sha`."""
        cfg = config_override or self.config
        reranker_id = type(self.reranker).__name__ if self.reranker is not None else ""
        cfg_hash = build_retrieval_config_hash(
            cfg,
            reranker_id=reranker_id,
            has_code_graph=self.code_graph is not None,
        )
        t_start = time.perf_counter()
        if self.cache is not None:
            cached = self.cache.get(commit_sha=commit_sha, config_hash=cfg_hash, query=query)
            if cached is not None:
                cache_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
                return cached.model_copy(
                    update={
                        "cache_hit": True,
                        "retrieval_ms": cache_ms,
                        "rerank_ms": 0.0,
                        "graph_ms": 0.0,
                    }
                )

        rewritten: list[str] = []
        symbol_guesses: list[str] = []
        if cfg.query_rewrite and self.llm_client is not None:
            rewritten, symbol_guesses = rewrite_query(query, self.llm_client)

        all_queries = [query, *[q for q in rewritten if q != query]]
        ranked_lists: dict[str, list[CodeChunk]] = {}

        if cfg.k_bm25 > 0:
            bm25_chunks: list[CodeChunk] = []
            seen_bm25: set[str] = set()
            for q in all_queries:
                for hit in self.index_store.search_bm25(q, commit_sha, top_k=cfg.k_bm25):
                    if hit.chunk.chunk_id not in seen_bm25:
                        seen_bm25.add(hit.chunk.chunk_id)
                        bm25_chunks.append(hit.chunk)
            ranked_lists["bm25"] = bm25_chunks[: cfg.k_bm25]

        if cfg.k_vector > 0:
            vec_chunks: list[CodeChunk] = []
            seen_vec: set[str] = set()
            for q in all_queries:
                for hit in self.index_store.search_vector(q, commit_sha, top_k=cfg.k_vector):
                    if hit.chunk.chunk_id not in seen_vec:
                        seen_vec.add(hit.chunk.chunk_id)
                        vec_chunks.append(hit.chunk)
            ranked_lists["vector"] = vec_chunks[: cfg.k_vector]

        fused = reciprocal_rank_fusion(ranked_lists, k=cfg.rrf_k)
        candidates_count = len(fused)
        retrieval_ms = (time.perf_counter() - t_start) * 1000.0

        t_rerank = time.perf_counter()
        rerank_pool = fused[: cfg.rerank_top_n]
        if self.reranker is not None and rerank_pool:
            docs = [format_chunk_for_embedding(item.chunk) for item in rerank_pool]
            scores = self.reranker.score(query, docs)
            reranked = [
                item.model_copy(update={"rerank_score": sc, "score": sc})
                for item, sc in zip(rerank_pool, scores, strict=True)
            ]
            reranked.sort(
                key=lambda item: (
                    -(item.rerank_score if item.rerank_score is not None else 0.0),
                    -item.rrf_score,
                    item.chunk.file,
                    item.chunk.start_line,
                )
            )
            top_items = reranked[: cfg.final_top_k]
        else:
            top_items = rerank_pool[: cfg.final_top_k]
        rerank_ms = (time.perf_counter() - t_rerank) * 1000.0

        t_graph = time.perf_counter()
        if cfg.graph_expansion and self.code_graph is not None and cfg.graph_budget > 0:
            expanded = expand_with_graph(
                top_items,
                code_graph=self.code_graph,
                index_store=self.index_store,
                commit_sha=commit_sha,
                budget=cfg.graph_budget,
                symbol_guesses=symbol_guesses,
            )
            final_ranked = [*top_items, *expanded]
        else:
            final_ranked = list(top_items)
        graph_ms = (time.perf_counter() - t_graph) * 1000.0

        packed = pack_context(final_ranked, budget_tokens=cfg.context_token_budget)
        result = RetrievalResult(
            query=query,
            rewritten_queries=tuple(rewritten),
            candidates_count=candidates_count,
            ranked=tuple(final_ranked),
            packed=packed,
            retrieval_ms=round(retrieval_ms, 3),
            rerank_ms=round(rerank_ms, 3),
            graph_ms=round(graph_ms, 3),
            cache_hit=False,
        )
        if self.cache is not None:
            self.cache.put(
                commit_sha=commit_sha,
                config_hash=cfg_hash,
                query=query,
                result=result,
            )
        return result
