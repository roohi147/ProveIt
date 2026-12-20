"""Semantic Ask cache gated on `(repo, commit_sha, cosine >= threshold, context_hash)`."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from proveit.ask.models import AskResult
from proveit.index.embeddings import Embedder

# Default cosine threshold calibrated via paraphrase evaluation (Phase 8, EXP-008).
DEFAULT_SEMANTIC_CACHE_THRESHOLD = 0.90

_SPACE_RE = re.compile(r"\s+")
_TRAILING_PUNCT_RE = re.compile(r"[?!.]+$")


def normalize_question(question: str) -> str:
    """Normalize whitespace, outer punctuation, and casing for semantic cache embedding."""
    collapsed = _SPACE_RE.sub(" ", question.strip().lower())
    return _TRAILING_PUNCT_RE.sub("", collapsed).strip()


class SemanticCacheMatch(BaseModel):
    """Successful semantic Ask cache hit with similarity diagnostics."""

    model_config = ConfigDict(frozen=True)

    result: AskResult
    similarity: float
    matched_question: str
    context_hash: str


class SemanticAskCache:
    """SQLite semantic cache for Ask with commit-SHA and top-context hash invalidation."""

    def __init__(
        self,
        db_path: Path,
        embedder: Embedder,
        *,
        default_threshold: float = DEFAULT_SEMANTIC_CACHE_THRESHOLD,
    ) -> None:
        self.db_path = db_path
        self.embedder = embedder
        self.default_threshold = default_threshold
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self.context_invalidations = 0
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS semantic_ask_cache (
                    entry_id TEXT PRIMARY KEY,
                    repo TEXT NOT NULL,
                    commit_sha TEXT NOT NULL,
                    normalized_question TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    embedding_version TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    embedding_blob BLOB NOT NULL,
                    context_hash TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_sem_repo_sha
                ON semantic_ask_cache (repo, commit_sha, embedding_model, embedding_version);
                """
            )

    @staticmethod
    def _entry_id(repo: str, commit_sha: str, normalized_question: str) -> str:
        raw = f"{repo}::{commit_sha}::{normalized_question}"
        return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()

    def lookup(
        self,
        question: str,
        *,
        repo: str,
        commit_sha: str,
        top_context_hash: str,
        threshold: float | None = None,
    ) -> SemanticCacheMatch | None:
        """Look up a semantically similar Ask answer with exact SHA + context_hash guards.

        Per spec 5.5, reuse a cached answer ONLY if:
        1. `cosine_similarity >= threshold`, AND
        2. Same `repo` and `commit_sha`, AND
        3. Re-run retrieval returned the exact same `top_context_hash`.
        """
        cutoff = self.default_threshold if threshold is None else threshold
        norm = normalize_question(question)
        if not norm:
            self.misses += 1
            return None

        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT normalized_question, dimension, embedding_blob, context_hash, result_json
                FROM semantic_ask_cache
                WHERE repo = ? AND commit_sha = ?
                  AND embedding_model = ? AND embedding_version = ?
                """,
                (
                    repo,
                    commit_sha,
                    self.embedder.model_name,
                    self.embedder.model_version,
                ),
            ).fetchall()

        if not rows:
            self.misses += 1
            return None

        q_vec = self.embedder.embed_query(norm)
        best_sim = -1.0
        best_row: sqlite3.Row | None = None
        for row in rows:
            vec = np.frombuffer(bytes(row["embedding_blob"]), dtype=np.float32).astype(np.float32)
            if vec.size != int(row["dimension"]) or vec.size != q_vec.size:
                continue
            sim = float(np.dot(q_vec, vec))
            if sim > best_sim:
                best_sim = sim
                best_row = row

        if best_row is None or best_sim < cutoff:
            self.misses += 1
            return None

        cached_ctx_hash = str(best_row["context_hash"])
        if cached_ctx_hash != top_context_hash:
            self.misses += 1
            self.context_invalidations += 1
            return None

        self.hits += 1
        result = AskResult.model_validate_json(str(best_row["result_json"]))
        return SemanticCacheMatch(
            result=result,
            similarity=round(best_sim, 6),
            matched_question=str(best_row["normalized_question"]),
            context_hash=cached_ctx_hash,
        )

    def store(
        self,
        question: str,
        *,
        repo: str,
        commit_sha: str,
        context_hash: str,
        result: AskResult,
    ) -> None:
        """Persist a completed Ask answer alongside its question embedding and context hash."""
        norm = normalize_question(question)
        if not norm:
            return
        q_vec = self.embedder.embed_query(norm)
        entry_id = self._entry_id(repo, commit_sha, norm)
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO semantic_ask_cache (
                    entry_id, repo, commit_sha, normalized_question,
                    embedding_model, embedding_version, dimension, embedding_blob,
                    context_hash, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry_id,
                    repo,
                    commit_sha,
                    norm,
                    self.embedder.model_name,
                    self.embedder.model_version,
                    int(q_vec.shape[0]),
                    np.asarray(q_vec, dtype=np.float32).tobytes(),
                    context_hash,
                    result.model_dump_json(),
                ),
            )

    def clear(self) -> int:
        """Delete all semantic cache entries and return removed count."""
        with closing(self._connect()) as conn, conn:
            cur = conn.execute("DELETE FROM semantic_ask_cache")
            return int(cur.rowcount)
