"""Property and unit tests for RRF fusion, reranking, graph expansion, and context packing."""

from __future__ import annotations

import json
from pathlib import Path

import httpx2
import openai
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from proveit.codegraph import ChunkKind, CodeChunk, Language, SymbolKind, build_code_graph
from proveit.index import (
    FastEmbedder,
    FastEmbedReranker,
    GeminiEmbedder,
    HashEmbedder,
    IndexStore,
    LLMReranker,
    TokenOverlapReranker,
)
from proveit.llm import FakeLLM, LLMClient, LLMResponse
from proveit.retrieval import (
    HybridRetriever,
    RetrievalConfig,
    pack_context,
    reciprocal_rank_fusion,
)


def _make_chunk(idx: int) -> CodeChunk:
    return CodeChunk(
        chunk_id=f"file_{idx}.py:1-2:{idx}",
        file=f"file_{idx}.py",
        start_line=1,
        end_line=2,
        symbol_name=f"fn_{idx}",
        symbol_kind=SymbolKind.FUNCTION,
        chunk_kind=ChunkKind.FUNCTION,
        language=Language.PYTHON,
        commit_sha="sha1",
        content_hash=f"hash_{idx}",
        text=f"def fn_{idx}():\n    return {idx}",
    )


@given(
    bm25_ids=st.lists(st.integers(min_value=0, max_value=15), unique=True, max_size=12),
    vec_ids=st.lists(st.integers(min_value=0, max_value=15), unique=True, max_size=12),
    k=st.integers(min_value=1, max_value=80),
)
@settings(max_examples=80, deadline=None)
def test_rrf_fusion_invariants(bm25_ids: list[int], vec_ids: list[int], k: int) -> None:
    bm25 = [_make_chunk(i) for i in bm25_ids]
    vec = [_make_chunk(i) for i in vec_ids]
    fused = reciprocal_rank_fusion({"bm25": bm25, "vector": vec}, k=k)

    assert len(fused) == len(set(bm25_ids) | set(vec_ids))
    scores = [item.rrf_score for item in fused]
    assert scores == sorted(scores, reverse=True)
    for item in fused:
        assert 0.0 < item.rrf_score <= 2.0 / (k + 1)

    # Overlap bonus: a doc at equal rank in both lists strictly beats single-list doc at same rank.
    by_id = {item.chunk.chunk_id: item for item in fused}
    for _cid, item in by_id.items():
        if item.bm25_rank is not None and item.vector_rank is not None:
            expected = (1.0 / (k + item.bm25_rank)) + (1.0 / (k + item.vector_rank))
            assert item.rrf_score == pytest.approx(expected)


def test_hybrid_retriever_with_rerank_graph_expansion_rewrite_and_packing(tmp_path: Path) -> None:
    files = {
        "billing/tax.py": "def compute_tax(amount: float) -> float:\n    return amount * 0.1\n",
        "billing/invoice.py": (
            "from billing.tax import compute_tax\n\n"
            "def apply_discount(subtotal: float, rate: float) -> float:\n"
            "    taxed = compute_tax(subtotal)\n"
            "    return (subtotal + taxed) * (1.0 - rate)\n"
        ),
        "auth/login.py": "def authenticate_user(user: str) -> bool:\n    return bool(user)\n",
    }
    graph = build_code_graph(files, commit_sha="sha-ret")
    store = IndexStore(tmp_path / "ret.sqlite", HashEmbedder(dimension=64))
    store.index_code_graph(graph)

    fake_llm = FakeLLM(
        [
            LLMResponse(
                provider="fake",
                model="fast",
                content=json.dumps(
                    {
                        "queries": ["compute_tax", "apply_discount"],
                        "symbol_guesses": ["compute_tax"],
                    }
                ),
            ),
            LLMResponse(
                provider="fake",
                model="fast",
                content=json.dumps({"scores": [0.95, 0.4, 0.1]}),
            ),
        ]
    )
    llm_client = LLMClient(provider=fake_llm, fast_model="fast", strong_model="strong")
    retriever = HybridRetriever(
        store,
        code_graph=graph,
        reranker=TokenOverlapReranker(),
        llm_client=llm_client,
        config=RetrievalConfig(
            k_bm25=5,
            k_vector=5,
            rerank_top_n=5,
            final_top_k=1,
            graph_expansion=True,
            graph_budget=2,
            context_token_budget=180,
            query_rewrite=True,
        ),
    )

    result = retriever.retrieve("How is tax computed?", "sha-ret")
    assert result.rewritten_queries == ("compute_tax", "apply_discount")
    assert any(item.chunk.file == "billing/tax.py" for item in result.ranked)
    assert any(item.graph_reason is not None for item in result.ranked)
    assert result.packed.total_tokens <= 180
    assert result.packed.context_hash
    assert len(result.packed.items) >= 1

    # Also verify LLMReranker scoring path with FakeLLM.
    llm_reranker = LLMReranker(llm_client)
    scores = llm_reranker.score("How is tax computed?", ["doc1", "doc2", "doc3"])
    assert scores == [0.95, 0.4, 0.1]

    # Deterministic packing drops trailing chunks cleanly when budget is tight.
    tight = pack_context(result.ranked, budget_tokens=45)
    assert len(tight.items) == 1
    assert len(tight.dropped) == max(0, len(result.ranked) - 1)


def test_gemini_embedder_mocked() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode("utf-8"))
        items = body["input"]
        return httpx2.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"object": "embedding", "index": i, "embedding": [3.0, 4.0, 0.0, 0.0]}
                    for i in range(len(items))
                ],
                "model": "text-embedding-004",
            },
        )

    oai_client = openai.OpenAI(
        api_key="test",
        base_url="https://example.invalid/v1/",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    emb = GeminiEmbedder(api_key="test", client=oai_client)
    vec = emb.embed_query("hello")
    assert vec.shape == (4,)
    assert vec[0] == pytest.approx(0.6)
    assert vec[1] == pytest.approx(0.8)


def test_fastembed_wrappers_with_fake_onnx_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    import numpy as np

    class _FakeTextEmbedding:
        def __init__(self, model_name: str, **_kwargs: object) -> None:
            self.model_name = model_name

        def embed(self, documents: list[str], batch_size: int = 32) -> list[np.ndarray]:
            assert batch_size == 16
            return [np.array([3.0, 4.0, 0.0], dtype=np.float32) for _ in documents]

        def query_embed(self, query: str) -> list[np.ndarray]:
            return [np.array([0.0, 3.0, 4.0], dtype=np.float32)]

    class _FakeCrossEncoder:
        def __init__(self, model_name: str, **_kwargs: object) -> None:
            self.model_name = model_name

        def rerank(self, query: str, documents: list[str], batch_size: int = 32) -> list[float]:
            return [float(i + 1) for i in range(len(documents))]

    fake_fe = types.ModuleType("fastembed")
    fake_fe.TextEmbedding = _FakeTextEmbedding  # type: ignore[attr-defined]
    fake_rerank_pkg = types.ModuleType("fastembed.rerank")
    fake_ce_mod = types.ModuleType("fastembed.rerank.cross_encoder")
    fake_ce_mod.TextCrossEncoder = _FakeCrossEncoder  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "fastembed", fake_fe)
    monkeypatch.setitem(sys.modules, "fastembed.rerank", fake_rerank_pkg)
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", fake_ce_mod)

    emb = FastEmbedder(batch_size=16)
    mat = emb.embed_documents(["a", "b"])
    assert mat.shape == (2, 3)
    assert mat[0][0] == pytest.approx(0.6)
    q_vec = emb.embed_query("q")
    assert q_vec.shape == (3,)
    assert q_vec[1] == pytest.approx(0.6)

    reranker = FastEmbedReranker()
    assert reranker.score("q", ["d1", "d2"]) == [1.0, 2.0]
