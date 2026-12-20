"""SQLite retrieval cache keyed by `(commit_sha, config_hash, query_hash)`."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from proveit.retrieval.models import RetrievalConfig, RetrievalResult


def normalize_retrieval_query(query: str) -> str:
    """Collapse surrounding/internal whitespace and lowercase for retrieval cache lookup."""
    return " ".join(query.strip().lower().split())


def build_retrieval_config_hash(
    config: RetrievalConfig,
    *,
    reranker_id: str = "",
    has_code_graph: bool = False,
) -> str:
    """Compute a stable SHA-256 fingerprint of retrieval parameters and active components."""
    payload = {
        "config": config.model_dump(mode="json"),
        "reranker_id": reranker_id,
        "has_code_graph": has_code_graph,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class RetrievalCache:
    """Persistent SQLite cache storing serialized `RetrievalResult` per commit SHA."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS retrieval_cache (
                    commit_sha TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    query_hash TEXT NOT NULL,
                    normalized_query TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (commit_sha, config_hash, query_hash)
                )
                """
            )

    @staticmethod
    def _query_hash(query: str) -> str:
        norm = normalize_retrieval_query(query)
        return hashlib.sha256(norm.encode("utf-8", errors="replace")).hexdigest()

    def get(
        self,
        *,
        commit_sha: str,
        config_hash: str,
        query: str,
    ) -> RetrievalResult | None:
        """Return cached `RetrievalResult` for `(commit_sha, config_hash, query)` or `None`."""
        q_hash = self._query_hash(query)
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT result_json
                FROM retrieval_cache
                WHERE commit_sha = ? AND config_hash = ? AND query_hash = ?
                """,
                (commit_sha, config_hash, q_hash),
            ).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return RetrievalResult.model_validate_json(str(row["result_json"]))

    def put(
        self,
        *,
        commit_sha: str,
        config_hash: str,
        query: str,
        result: RetrievalResult,
    ) -> None:
        """Store `RetrievalResult` keyed by `(commit_sha, config_hash, query_hash)`."""
        norm = normalize_retrieval_query(query)
        q_hash = self._query_hash(query)
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO retrieval_cache (
                    commit_sha, config_hash, query_hash, normalized_query, result_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (commit_sha, config_hash, q_hash, norm, result.model_dump_json()),
            )

    def clear(self) -> int:
        """Remove all retrieval cache entries and return count deleted."""
        with closing(self._connect()) as conn, conn:
            cur = conn.execute("DELETE FROM retrieval_cache")
            return int(cur.rowcount)
