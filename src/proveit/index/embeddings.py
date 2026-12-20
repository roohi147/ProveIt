"""Embedding and cross-encoder reranking backends (fastembed, Gemini, LLM, and test doubles)."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from proveit.codegraph.models import CodeChunk
from proveit.index.tokenizer import tokenize_code_text
from proveit.llm.models import ChatMessage, MessageRole
from proveit.llm.structured import complete_structured

if TYPE_CHECKING:
    import openai
    from fastembed import TextEmbedding
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    from proveit.llm.client import LLMClient


def format_chunk_for_embedding(chunk: CodeChunk) -> str:
    """Format chunk metadata and body into a compact string for embedding/reranking."""
    header_parts = [f"file: {chunk.file}:{chunk.start_line}-{chunk.end_line}"]
    if chunk.symbol_name:
        header_parts.append(f"symbol: {chunk.symbol_name}")
    if chunk.signature:
        header_parts.append(f"signature: {chunk.signature}")
    if chunk.docstring:
        header_parts.append(f"doc: {chunk.docstring[:200]}")
    header = " | ".join(header_parts)
    if chunk.overlap_text:
        return f"{header}\n{chunk.overlap_text}\n{chunk.text}"
    return f"{header}\n{chunk.text}"


def _l2_normalize(mat: NDArray[np.float32]) -> NDArray[np.float32]:
    if mat.size == 0:
        return mat
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return cast("NDArray[np.float32]", (mat / safe_norms).astype(np.float32))


class Embedder(Protocol):
    """Protocol for dense text/code embedding backends."""

    model_name: str
    model_version: str
    dimension: int

    def embed_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Embed a batch of document texts into L2-normalized `(N, D)` float32 vectors."""
        ...

    def embed_query(self, query: str) -> NDArray[np.float32]:
        """Embed a single query string into an L2-normalized `(D,)` float32 vector."""
        ...


class EmbeddingLoadError(RuntimeError):
    """Raised when loading or downloading an embedding or reranker model fails."""


class FastEmbedder:
    """Local ONNX embedder via `fastembed` (low RAM, zero API calls)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        model_version: str = "fastembed-1",
        dimension: int = 384,
        batch_size: int = 32,
        cache_dir: str | None = None,
        threads: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.model_version = model_version
        self.dimension = dimension
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self.threads = threads
        self._model: TextEmbedding | None = None

    def _get_model(self) -> TextEmbedding:
        if self._model is None:
            try:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=self.cache_dir,
                    threads=self.threads,
                )
            except Exception as exc:
                raise EmbeddingLoadError(
                    f"Could not load embedding model {self.model_name!r}: {exc}"
                ) from exc
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        model = self._get_model()
        vectors = [
            np.asarray(vec, dtype=np.float32)
            for vec in model.embed(texts, batch_size=self.batch_size)
        ]
        mat = np.vstack(vectors).astype(np.float32)
        self.dimension = int(mat.shape[1])
        return _l2_normalize(mat)

    def embed_query(self, query: str) -> NDArray[np.float32]:
        model = self._get_model()
        vec = next(iter(model.query_embed(query)))
        arr = np.asarray(vec, dtype=np.float32).reshape(1, -1)
        self.dimension = int(arr.shape[1])
        return cast("NDArray[np.float32]", _l2_normalize(arr)[0])


class GeminiEmbedder:
    """Optional cloud embedder using Gemini's OpenAI-compatible embeddings endpoint."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "text-embedding-004",
        model_version: str = "gemini-1",
        dimension: int = 768,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/",
        batch_size: int = 32,
        client: openai.OpenAI | None = None,
    ) -> None:
        import openai as oai_mod

        self.model_name = model_name
        self.model_version = model_version
        self.dimension = dimension
        self.batch_size = batch_size
        self._client = client or oai_mod.OpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=2,
        )

    def embed_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors: list[NDArray[np.float32]] = []
        for idx in range(0, len(texts), self.batch_size):
            batch = list(texts[idx : idx + self.batch_size])
            resp = self._client.embeddings.create(model=self.model_name, input=batch)
            for item in resp.data:
                vectors.append(np.asarray(item.embedding, dtype=np.float32))
        mat = np.vstack(vectors).astype(np.float32)
        self.dimension = int(mat.shape[1])
        return _l2_normalize(mat)

    def embed_query(self, query: str) -> NDArray[np.float32]:
        return cast("NDArray[np.float32]", self.embed_documents([query])[0])


class HashEmbedder:
    """Fast, deterministic feature-hashing embedder for offline tests and benchmarks."""

    def __init__(
        self,
        dimension: int = 256,
        *,
        model_name: str = "hash-code-v1",
        model_version: str = "1.0",
    ) -> None:
        if dimension < 8:
            raise ValueError("dimension must be >= 8")
        self.dimension = dimension
        self.model_name = model_name
        self.model_version = model_version

    def _embed_one(self, text: str) -> NDArray[np.float32]:
        vec = np.zeros(self.dimension, dtype=np.float32)
        tokens = tokenize_code_text(text)
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec

    def embed_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack([self._embed_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> NDArray[np.float32]:
        return self._embed_one(query)


class Reranker(Protocol):
    """Protocol for cross-encoder / pairwise relevance scoring."""

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return relevance scores aligned 1-to-1 with `documents` (higher is better)."""
        ...


class FastEmbedReranker:
    """Local ONNX cross-encoder reranker via `fastembed`."""

    def __init__(
        self,
        model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        *,
        batch_size: int = 32,
        cache_dir: str | None = None,
        threads: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self.threads = threads
        self._model: TextCrossEncoder | None = None

    def _get_model(self) -> TextCrossEncoder:
        if self._model is None:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._model = TextCrossEncoder(
                    model_name=self.model_name,
                    cache_dir=self.cache_dir,
                    threads=self.threads,
                )
            except Exception as exc:
                raise EmbeddingLoadError(
                    f"Could not load reranker model {self.model_name!r}: {exc}"
                ) from exc
        return self._model

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        model = self._get_model()
        return [float(s) for s in model.rerank(query, documents, batch_size=self.batch_size)]


class TokenOverlapReranker:
    """Lightweight deterministic lexical-overlap reranker for offline tests."""

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        q_tokens = set(tokenize_code_text(query))
        if not q_tokens:
            return [0.0 for _ in documents]
        scores: list[float] = []
        for doc in documents:
            d_tokens = tokenize_code_text(doc)
            if not d_tokens:
                scores.append(0.0)
                continue
            d_set = set(d_tokens)
            overlap = len(q_tokens & d_set)
            tf_bonus = sum(1 for tok in d_tokens if tok in q_tokens)
            score = (overlap / math.sqrt(len(q_tokens) * len(d_set))) + (0.01 * tf_bonus)
            scores.append(round(score, 6))
        return scores


class _LLMRerankScores(BaseModel):
    scores: list[float]


class LLMReranker:
    """Optional LLM-based listwise reranker selectable for eval ablations."""

    def __init__(self, client: LLMClient, *, model: str | None = None) -> None:
        self.client = client
        self.model = model or client.fast_model

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        numbered = "\n\n".join(f"[{idx}] {doc[:600]}" for idx, doc in enumerate(documents))
        msg = ChatMessage(
            role=MessageRole.USER,
            content=(
                f"Rate relevance (0.0 to 1.0) of each snippet to the question.\n"
                f'Return JSON `{{"scores": [s0, s1, ...]}}` with exactly {len(documents)} floats.\n'
                f"Question: {query}\n\nSnippets:\n{numbered}"
            ),
        )
        res = complete_structured(
            self.client,
            [msg],
            _LLMRerankScores,
            model=self.model,
            prompt_version="rerank.v1",
            max_output_tokens=256,
        )
        if res.parsed is None or len(res.parsed.scores) != len(documents):
            # Neutral fallback preserves RRF order if LLM output fails validation.
            return [0.0 for _ in documents]
        return [float(s) for s in res.parsed.scores]
