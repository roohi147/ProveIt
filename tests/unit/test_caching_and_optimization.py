"""Unit tests for embedding cache, retrieval cache, semantic Ask cache, routing, and sweep."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from proveit.ask import (
    AskEngine,
    DraftAskResponse,
    DraftCitation,
    DraftClaim,
    SemanticAskCache,
)
from proveit.codegraph import build_code_graph_from_repo
from proveit.evals import (
    EvalCategory,
    EvalItem,
    EvalSplit,
    EvidenceSpan,
    evaluate_semantic_cache_thresholds,
)
from proveit.git import GitRepo
from proveit.index import CachedEmbedder, EmbeddingCache, HashEmbedder, IndexStore
from proveit.llm import FakeLLM, LLMClient, LLMResponse
from proveit.retrieval import HybridRetriever, RetrievalCache, RetrievalConfig


class _CountingEmbedder:
    """Deterministic embedder wrapper counting underlying `embed_documents`/`embed_query` calls."""

    def __init__(self, *, version: str = "v1") -> None:
        self._inner = HashEmbedder(dimension=64, model_version=version)
        self.doc_calls = 0
        self.query_calls = 0

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    @property
    def model_version(self) -> str:
        return self._inner.model_version

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    def embed_documents(self, texts: list[str] | tuple[str, ...]) -> NDArray[np.float32]:
        self.doc_calls += 1
        return self._inner.embed_documents(texts)

    def embed_query(self, query: str) -> NDArray[np.float32]:
        self.query_calls += 1
        return self._inner.embed_query(query)


def _make_git_repo(tmp_path: Path) -> GitRepo:
    rdir = tmp_path / "repo"
    rdir.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=rdir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=rdir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "t@e.com"], cwd=rdir, check=True, capture_output=True
    )
    (rdir / "billing.py").write_text(
        "def compute_tax(amount: float, rate: float) -> float:\n"
        "    if rate < 0:\n"
        "        raise ValueError('negative tax rate')\n"
        "    return amount * rate\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=rdir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=rdir, check=True, capture_output=True)
    return GitRepo(rdir)


def test_embedding_cache_dedups_and_invalidates_by_model_version(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "emb.sqlite")
    inner_v1 = _CountingEmbedder(version="v1")
    cached_v1 = CachedEmbedder(inner_v1, cache)

    vecs1 = cached_v1.embed_documents(["alpha", "beta", "alpha"])
    assert inner_v1.doc_calls == 1
    assert vecs1.shape == (3, 64)
    assert np.allclose(vecs1[0], vecs1[2])

    # Second call for identical docs uses cache only (0 inner calls).
    vecs2 = cached_v1.embed_documents(["beta", "alpha"])
    assert inner_v1.doc_calls == 1
    assert np.allclose(vecs2[0], vecs1[1])
    assert cached_v1.hits >= 2

    # Query caching
    q1 = cached_v1.embed_query("how does compute_tax work")
    q2 = cached_v1.embed_query("how does compute_tax work")
    assert inner_v1.query_calls == 1
    assert np.allclose(q1, q2)

    # Model version bump bypasses old cache entries cleanly.
    inner_v2 = _CountingEmbedder(version="v2")
    cached_v2 = CachedEmbedder(inner_v2, cache)
    _ = cached_v2.embed_documents(["alpha"])
    assert inner_v2.doc_calls == 1


def test_retrieval_cache_hits_same_sha_and_misses_on_change(tmp_path: Path) -> None:
    repo = _make_git_repo(tmp_path)
    sha1 = repo.head_sha()
    graph = build_code_graph_from_repo(repo, sha1)
    store = IndexStore(tmp_path / "idx.sqlite", HashEmbedder())
    store.index_code_graph(graph)
    rcache = RetrievalCache(tmp_path / "ret.sqlite")
    retriever = HybridRetriever(store, code_graph=graph, cache=rcache)

    res1 = retriever.retrieve("Where is compute_tax defined?", sha1)
    assert res1.cache_hit is False
    assert rcache.misses == 1
    assert rcache.hits == 0

    res2 = retriever.retrieve("  where is compute_tax defined? ", sha1)
    assert res2.cache_hit is True
    assert res2.packed.context_hash == res1.packed.context_hash
    assert rcache.hits == 1

    # Different RetrievalConfig -> config_hash miss.
    res3 = retriever.retrieve(
        "Where is compute_tax defined?",
        sha1,
        config_override=RetrievalConfig(k_bm25=10, k_vector=0),
    )
    assert res3.cache_hit is False
    assert rcache.misses == 2


def test_semantic_ask_cache_hits_paraphrase_and_invalidates_on_context_or_sha(
    tmp_path: Path,
) -> None:
    repo = _make_git_repo(tmp_path)
    sha1 = repo.head_sha()
    graph1 = build_code_graph_from_repo(repo, sha1)
    embedder = HashEmbedder(dimension=128)
    store = IndexStore(tmp_path / "idx.sqlite", embedder)
    store.index_code_graph(graph1)
    retriever = HybridRetriever(store, code_graph=graph1)
    sem_cache = SemanticAskCache(tmp_path / "sem.sqlite", embedder, default_threshold=0.70)

    draft = DraftAskResponse(
        answer_markdown="`compute_tax` multiplies `amount * rate` and raises on negative rate.",
        claims=(
            DraftClaim(
                text="compute_tax raises ValueError when rate is negative.",
                citations=(
                    DraftCitation(
                        file="billing.py",
                        start_line=1,
                        end_line=4,
                        symbol="compute_tax",
                        quoted_code="raise ValueError('negative tax rate')",
                    ),
                ),
            ),
        ),
        confidence=0.95,
    )
    fake = FakeLLM(
        [
            LLMResponse(
                content=draft.model_dump_json(),
                model="gemini-2.5-flash",
                provider="fake",
            ),
            LLMResponse(
                content=json.dumps({"supported": True, "reason": "quoted lines match"}),
                model="gemini-2.5-flash-lite",
                provider="fake",
            ),
        ]
    )
    client = LLMClient(
        provider=fake,
        fast_model="gemini-2.5-flash-lite",
        strong_model="gemini-2.5-flash",
    )
    engine = AskEngine(
        repo=repo,
        code_graph=graph1,
        retriever=retriever,
        llm_client=client,
        repo_name="acme/billing",
        semantic_cache=sem_cache,
        semantic_cache_threshold=0.70,
    )

    r1 = engine.ask("What happens when compute_tax gets negative rate?", commit_sha=sha1)
    assert r1.cache_hit is False
    assert r1.claims_verified_count == 1
    assert r1.models_used == {
        "synthesis": "gemini-2.5-flash",
        "entailment": "gemini-2.5-flash-lite",
    }
    assert r1.stage_latencies.total_ms >= 0.0
    assert r1.stage_latencies.agent_ms >= 0.0
    assert fake.requests[0].model == "gemini-2.5-flash"
    assert fake.requests[1].model == "gemini-2.5-flash-lite"

    # Paraphrase with heavy token overlap -> semantic cache hit with 0 extra LLM calls!
    calls_before = len(fake.requests)
    r2 = engine.ask("compute_tax negative rate what happens", commit_sha=sha1)
    assert r2.cache_hit is True
    assert r2.total_tokens == 0
    assert r2.cost_usd == 0.0
    assert len(fake.requests) == calls_before

    # Direct context_hash mismatch invalidates semantic cache even at threshold 0.0.
    ret1 = retriever.retrieve("compute_tax negative rate what happens", sha1)
    assert (
        sem_cache.lookup(
            "compute_tax negative rate what happens",
            repo="acme/billing",
            commit_sha=sha1,
            top_context_hash="deadbeef" * 8,
            threshold=0.0,
        )
        is None
    )
    assert sem_cache.context_invalidations == 1

    # Matching context_hash succeeds, different commit_sha misses.
    assert (
        sem_cache.lookup(
            "compute_tax negative rate what happens",
            repo="acme/billing",
            commit_sha="other-sha",
            top_context_hash=ret1.packed.context_hash,
            threshold=0.0,
        )
        is None
    )


def test_semantic_threshold_sweep_computes_hit_and_false_hit_rates() -> None:
    embedder = HashEmbedder(dimension=128)
    anchor1 = EvalItem(
        id="q1",
        repo="org/r",
        license="MIT",
        commit_sha="abc",
        question="Where is compute_tax defined?",
        reference_answer="billing.py:1-4",
        required_evidence=(EvidenceSpan(file="billing.py", start_line=1, end_line=4),),
        category=EvalCategory.LOCATE,
        split=EvalSplit.DEV,
        approved=True,
    )
    para1 = EvalItem(
        id="q1_p",
        repo="org/r",
        license="MIT",
        commit_sha="abc",
        question="Where is compute_tax located?",
        reference_answer="billing.py:1-4",
        required_evidence=(EvidenceSpan(file="billing.py", start_line=1, end_line=4),),
        category=EvalCategory.PARAPHRASE,
        split=EvalSplit.DEV,
        approved=True,
        paraphrase_of="q1",
    )
    other = EvalItem(
        id="q2",
        repo="org/r",
        license="MIT",
        commit_sha="abc",
        question="How does retry backoff handle HTTP 429 headers?",
        reference_answer="retry.py:10-25",
        required_evidence=(EvidenceSpan(file="retry.py", start_line=10, end_line=25),),
        category=EvalCategory.EXPLAIN,
        split=EvalSplit.DEV,
        approved=True,
    )
    report: Any = evaluate_semantic_cache_thresholds(
        [anchor1, para1, other],
        embedder,
        thresholds=(0.50, 0.85, 0.99),
    )
    assert len(report.points) == 3
    assert report.points[0].positive_pairs == 1
    assert report.points[0].negative_pairs == 1
    assert report.paraphrase_mean_similarity > report.negative_mean_similarity
