"""SQLite embedding cache keyed by `(model_name, model_version, content_hash)`."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from proveit.git.repo import ensure_proveit_gitignore
from proveit.index.embeddings import Embedder


def _hash_text(prefix: str, text: str) -> str:
    return hashlib.sha256(f"{prefix}:{text}".encode("utf-8", errors="replace")).hexdigest()


class EmbeddingCache:
    """Persistent SQLite cache storing float32 L2-normalized embeddings by content hash."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        ensure_proveit_gitignore(self.db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embedding_cache (
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    vector_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (model_name, model_version, content_hash)
                )
                """
            )

    def get_many(
        self,
        *,
        model_name: str,
        model_version: str,
        content_hashes: Sequence[str],
    ) -> dict[str, NDArray[np.float32]]:
        """Fetch cached vectors for `content_hashes` matching `(model_name, model_version)`."""
        if not content_hashes:
            return {}
        unique_hashes = list(dict.fromkeys(content_hashes))
        found: dict[str, NDArray[np.float32]] = {}
        with closing(self._connect()) as conn:
            # Chunk IN-clause to stay well below SQLite's 999 parameter limit.
            for idx in range(0, len(unique_hashes), 500):
                batch = unique_hashes[idx : idx + 500]
                placeholders = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"""
                    SELECT content_hash, dimension, vector_blob
                    FROM embedding_cache
                    WHERE model_name = ? AND model_version = ?
                      AND content_hash IN ({placeholders})
                    """,
                    [model_name, model_version, *batch],
                ).fetchall()
                for row in rows:
                    vec = np.frombuffer(bytes(row["vector_blob"]), dtype=np.float32).astype(
                        np.float32
                    )
                    if vec.size == int(row["dimension"]):
                        found[str(row["content_hash"])] = vec
        return found

    def put_many(
        self,
        *,
        model_name: str,
        model_version: str,
        items: Sequence[tuple[str, NDArray[np.float32]]],
    ) -> None:
        """Persist `(content_hash, vector)` pairs into SQLite."""
        if not items:
            return
        rows = [
            (
                model_name,
                model_version,
                content_hash,
                int(vec.shape[0]),
                np.asarray(vec, dtype=np.float32).tobytes(),
            )
            for content_hash, vec in items
        ]
        with closing(self._connect()) as conn, conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO embedding_cache (
                    model_name, model_version, content_hash, dimension, vector_blob
                ) VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )

    def clear(self) -> int:
        """Delete all cached vectors and return removed row count."""
        with closing(self._connect()) as conn, conn:
            cur = conn.execute("DELETE FROM embedding_cache")
            return int(cur.rowcount)


class CachedEmbedder:
    """`Embedder` wrapper backed by `EmbeddingCache` to avoid redundant embedding computation."""

    def __init__(self, inner: Embedder, cache: EmbeddingCache) -> None:
        self._inner = inner
        self._cache = cache
        self.model_name = inner.model_name
        self.model_version = inner.model_version
        self.dimension = inner.dimension
        self.hits = 0
        self.misses = 0

    def embed_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Return embeddings using cache for previously seen content hashes."""
        if not texts:
            return np.zeros((0, self._inner.dimension), dtype=np.float32)

        hashes = [_hash_text("doc", text) for text in texts]
        cached = self._cache.get_many(
            model_name=self.model_name,
            model_version=self.model_version,
            content_hashes=hashes,
        )

        miss_positions: list[int] = []
        miss_texts: list[str] = []
        seen_miss_hashes: dict[str, int] = {}
        for idx, (text, h) in enumerate(zip(texts, hashes, strict=True)):
            if h in cached:
                self.hits += 1
            else:
                self.misses += 1
                if h not in seen_miss_hashes:
                    seen_miss_hashes[h] = len(miss_texts)
                    miss_positions.append(idx)
                    miss_texts.append(text)

        computed_map: dict[str, NDArray[np.float32]] = {}
        if miss_texts:
            computed = self._inner.embed_documents(miss_texts)
            to_store: list[tuple[str, NDArray[np.float32]]] = []
            for m_idx, orig_idx in enumerate(miss_positions):
                vec = cast("NDArray[np.float32]", computed[m_idx])
                h = hashes[orig_idx]
                computed_map[h] = vec
                to_store.append((h, vec))
            self._cache.put_many(
                model_name=self.model_name,
                model_version=self.model_version,
                items=to_store,
            )

        out_rows = [cached[h] if h in cached else computed_map[h] for h in hashes]
        return np.vstack(out_rows).astype(np.float32)

    def embed_query(self, query: str) -> NDArray[np.float32]:
        """Return query vector using cache keyed by `(model_name, model_version, query_hash)`."""
        q_hash = _hash_text("query", query)
        cached = self._cache.get_many(
            model_name=self.model_name,
            model_version=self.model_version,
            content_hashes=[q_hash],
        )
        if q_hash in cached:
            self.hits += 1
            return cached[q_hash]

        self.misses += 1
        vec = self._inner.embed_query(query)
        self._cache.put_many(
            model_name=self.model_name,
            model_version=self.model_version,
            items=[(q_hash, vec)],
        )
        return vec
