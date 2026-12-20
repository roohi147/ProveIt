"""SQLite FTS5 + sqlite-vec (with numpy fallback) incremental code index."""

from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

import numpy as np
import sqlite_vec  # type: ignore[import-untyped]  # sqlite-vec 0.1.9 ships no py.typed marker
import structlog
from pydantic import BaseModel, ConfigDict

from proveit.codegraph.graph import CodeGraph
from proveit.codegraph.models import ChunkKind, CodeChunk, Language, SymbolKind
from proveit.git.repo import ensure_proveit_gitignore
from proveit.index.embeddings import Embedder, format_chunk_for_embedding
from proveit.index.tokenizer import to_fts_document, to_fts_query

SCHEMA_VERSION = "1"
logger = structlog.get_logger(__name__)


class IndexStats(BaseModel):
    """Summary metrics returned after indexing or inspecting a commit."""

    model_config = ConfigDict(frozen=True)

    commit_sha: str
    files: int
    chunks: int
    languages: dict[str, int]
    db_size_bytes: int
    embedding_model: str
    embedding_version: str
    embedded_new: int = 0
    reused_cached: int = 0
    reindexed_for_model_change: bool = False
    elapsed_ms: float = 0.0


class SearchHit(BaseModel):
    """Single chunk match paired with its retrieval score."""

    model_config = ConfigDict(frozen=True)

    chunk: CodeChunk
    score: float


class IndexStore:
    """Single-file SQLite index combining code-aware FTS5 BM25 and vector search."""

    def __init__(
        self,
        db_path: Path,
        embedder: Embedder,
        *,
        use_sqlite_vec: bool = True,
    ) -> None:
        self.db_path = db_path
        self.embedder = embedder
        self.use_sqlite_vec = use_sqlite_vec
        ensure_proveit_gitignore(self.db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._vec_available = False
        self._pending_model_reindex = False
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        if self.use_sqlite_vec and hasattr(conn, "enable_load_extension"):
            try:
                conn.enable_load_extension(True)
                sqlite_vec.load(conn)
                conn.enable_load_extension(False)
                self._vec_available = True
            except sqlite3.OperationalError:
                self._vec_available = False
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS index_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS commits (
                    commit_sha TEXT PRIMARY KEY,
                    file_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    indexed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content_hash TEXT UNIQUE NOT NULL,
                    symbol_name TEXT NOT NULL,
                    symbol_kind TEXT NOT NULL,
                    chunk_kind TEXT NOT NULL,
                    language TEXT NOT NULL,
                    signature TEXT NOT NULL,
                    docstring TEXT NOT NULL,
                    text TEXT NOT NULL,
                    overlap_text TEXT NOT NULL,
                    embedding BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS commit_chunks (
                    commit_sha TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    file TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    PRIMARY KEY (commit_sha, chunk_id)
                );
                CREATE INDEX IF NOT EXISTS idx_commit_chunks_sha_hash
                    ON commit_chunks (commit_sha, content_hash);
                CREATE INDEX IF NOT EXISTS idx_commit_chunks_sha_file
                    ON commit_chunks (commit_sha, file);
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    content_hash UNINDEXED,
                    symbol_tokens,
                    path_tokens,
                    body_tokens
                );
                """
            )
            self._ensure_vec_table(conn, self.embedder.dimension)
            if self._check_or_update_model_meta(conn):
                self._pending_model_reindex = True

    def _get_vec_table_dimension(self, conn: sqlite3.Connection) -> int | None:
        if not self._vec_available:
            return None
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'vec_chunks'"
        ).fetchone()
        if row is None or not row["sql"]:
            return None
        match = re.search(r"float\[(\d+)\]", str(row["sql"]))
        return int(match.group(1)) if match else None

    def _ensure_vec_table(self, conn: sqlite3.Connection, dimension: int) -> None:
        if not self._vec_available:
            return
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks "
            f"USING vec0(embedding float[{dimension}])"
        )

    def _get_meta(self, conn: sqlite3.Connection) -> dict[str, str]:
        rows = conn.execute("SELECT key, value FROM index_meta").fetchall()
        return {str(r["key"]): str(r["value"]) for r in rows}

    def _check_or_update_model_meta(self, conn: sqlite3.Connection) -> bool:
        """Reset cached embeddings/index if embedding model, version, or dimension changed."""
        meta = self._get_meta(conn)
        prev_model = meta.get("embedding_model")
        prev_ver = meta.get("embedding_version")
        prev_dim = meta.get("embedding_dim")
        cur_dim = str(self.embedder.dimension)
        vec_dim = self._get_vec_table_dimension(conn)

        meta_mismatch = prev_model is not None and (
            prev_model != self.embedder.model_name
            or prev_ver != self.embedder.model_version
            or prev_dim != cur_dim
        )
        vec_dim_mismatch = vec_dim is not None and vec_dim != self.embedder.dimension

        changed = False
        if meta_mismatch or vec_dim_mismatch:
            changed = True
            logger.info(
                "index.embedding_model_changed",
                previous_model=prev_model,
                previous_dim=vec_dim or prev_dim,
                new_model=self.embedder.model_name,
                new_dim=self.embedder.dimension,
            )
            conn.execute("DELETE FROM commit_chunks")
            conn.execute("DELETE FROM commits")
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM chunks_fts")
            if self._vec_available:
                conn.execute("DROP TABLE IF EXISTS vec_chunks")
                self._ensure_vec_table(conn, self.embedder.dimension)

        conn.executemany(
            "INSERT OR REPLACE INTO index_meta (key, value) VALUES (?, ?)",
            [
                ("schema_version", SCHEMA_VERSION),
                ("embedding_model", self.embedder.model_name),
                ("embedding_version", self.embedder.model_version),
                ("embedding_dim", cur_dim),
            ],
        )
        return changed

    def index_chunks(self, chunks: Sequence[CodeChunk], commit_sha: str) -> IndexStats:
        """Incrementally index `chunks` for `commit_sha`, embedding only unseen content hashes."""
        t0 = time.perf_counter()
        # Deduplicate content hashes within the same commit so we embed each unique text once.
        unique_by_hash: dict[str, CodeChunk] = {}
        for chunk in chunks:
            unique_by_hash.setdefault(chunk.content_hash, chunk)

        with closing(self._connect()) as conn, conn:
            reindexed = self._pending_model_reindex or self._check_or_update_model_meta(conn)
            self._pending_model_reindex = False

            existing_hashes: set[str] = set()
            if unique_by_hash:
                rows = conn.execute("SELECT content_hash FROM chunks").fetchall()
                existing_hashes = {str(r["content_hash"]) for r in rows}

            to_embed = [c for h, c in unique_by_hash.items() if h not in existing_hashes]
            embedded_new = len(to_embed)
            reused_cached = len(unique_by_hash) - embedded_new

            if to_embed:
                texts = [format_chunk_for_embedding(c) for c in to_embed]
                vectors = self.embedder.embed_documents(texts)
                # Ensure vec table matches actual embedder dimension if lazily discovered.
                if int(vectors.shape[1]) != self.embedder.dimension:
                    self.embedder.dimension = int(vectors.shape[1])
                    conn.execute(
                        "INSERT OR REPLACE INTO index_meta (key, value) "
                        "VALUES ('embedding_dim', ?)",
                        (str(self.embedder.dimension),),
                    )
                    if self._vec_available:
                        conn.execute("DROP TABLE IF EXISTS vec_chunks")
                        self._ensure_vec_table(conn, self.embedder.dimension)

                for chunk, vec in zip(to_embed, vectors, strict=True):
                    blob = vec.astype(np.float32).tobytes()
                    cur = conn.execute(
                        """
                        INSERT INTO chunks (
                            content_hash, symbol_name, symbol_kind, chunk_kind,
                            language, signature, docstring, text, overlap_text, embedding
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk.content_hash,
                            chunk.symbol_name,
                            chunk.symbol_kind.value,
                            chunk.chunk_kind.value,
                            chunk.language.value,
                            chunk.signature,
                            chunk.docstring,
                            chunk.text,
                            chunk.overlap_text,
                            blob,
                        ),
                    )
                    row_id = cur.lastrowid
                    conn.execute(
                        """
                        INSERT INTO chunks_fts (
                            content_hash, symbol_tokens, path_tokens, body_tokens
                        ) VALUES (?, ?, ?, ?)
                        """,
                        (
                            chunk.content_hash,
                            to_fts_document(f"{chunk.symbol_name} {chunk.signature}"),
                            to_fts_document(chunk.file),
                            to_fts_document(f"{chunk.docstring}\n{chunk.text}"),
                        ),
                    )
                    if self._vec_available and row_id is not None:
                        conn.execute(
                            "INSERT INTO vec_chunks (rowid, embedding) VALUES (?, ?)",
                            (row_id, sqlite_vec.serialize_float32(vec.tolist())),
                        )

            conn.execute("DELETE FROM commit_chunks WHERE commit_sha = ?", (commit_sha,))
            conn.executemany(
                """
                INSERT INTO commit_chunks (
                    commit_sha, chunk_id, file, start_line, end_line, content_hash
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        commit_sha,
                        c.chunk_id,
                        c.file,
                        c.start_line,
                        c.end_line,
                        c.content_hash,
                    )
                    for c in chunks
                ],
            )
            file_count = len({c.file for c in chunks})
            conn.execute(
                "INSERT OR REPLACE INTO commits (commit_sha, file_count, chunk_count) "
                "VALUES (?, ?, ?)",
                (commit_sha, file_count, len(chunks)),
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return self.stats(
            commit_sha,
            embedded_new=embedded_new,
            reused_cached=reused_cached,
            reindexed_for_model_change=reindexed,
            elapsed_ms=elapsed_ms,
        )

    def index_code_graph(self, graph: CodeGraph) -> IndexStats:
        """Index all chunks in a `CodeGraph` for its pinned commit SHA."""
        return self.index_chunks(graph.chunks, graph.commit_sha)

    def gc_commits(self, keep_shas: Sequence[str]) -> int:
        """Remove unreferenced commits and orphaned chunks; returns removed commit count."""
        keep_set = set(keep_shas)
        with closing(self._connect()) as conn, conn:
            all_shas = [
                str(r["commit_sha"])
                for r in conn.execute("SELECT commit_sha FROM commits").fetchall()
            ]
            to_drop = [sha for sha in all_shas if sha not in keep_set]
            for sha in to_drop:
                conn.execute("DELETE FROM commit_chunks WHERE commit_sha = ?", (sha,))
                conn.execute("DELETE FROM commits WHERE commit_sha = ?", (sha,))

            orphan_rows = conn.execute(
                """
                SELECT row_id, content_hash FROM chunks
                WHERE content_hash NOT IN (SELECT DISTINCT content_hash FROM commit_chunks)
                """
            ).fetchall()
            for r in orphan_rows:
                row_id = int(r["row_id"])
                c_hash = str(r["content_hash"])
                conn.execute("DELETE FROM chunks WHERE row_id = ?", (row_id,))
                conn.execute("DELETE FROM chunks_fts WHERE content_hash = ?", (c_hash,))
                if self._vec_available:
                    conn.execute("DELETE FROM vec_chunks WHERE rowid = ?", (row_id,))

        return len(to_drop)

    def stats(
        self,
        commit_sha: str,
        *,
        embedded_new: int = 0,
        reused_cached: int = 0,
        reindexed_for_model_change: bool = False,
        elapsed_ms: float = 0.0,
    ) -> IndexStats:
        """Return index statistics for `commit_sha`."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT cc.file, c.language
                FROM commit_chunks cc
                JOIN chunks c ON c.content_hash = cc.content_hash
                WHERE cc.commit_sha = ?
                """,
                (commit_sha,),
            ).fetchall()
            meta = self._get_meta(conn)

        files_seen: dict[str, str] = {}
        for r in rows:
            files_seen.setdefault(str(r["file"]), str(r["language"]))
        lang_counts = dict(Counter(files_seen.values()))
        db_size = self.db_path.stat().st_size if self.db_path.exists() else 0
        return IndexStats(
            commit_sha=commit_sha,
            files=len(files_seen),
            chunks=len(rows),
            languages=lang_counts,
            db_size_bytes=db_size,
            embedding_model=meta.get("embedding_model", self.embedder.model_name),
            embedding_version=meta.get("embedding_version", self.embedder.model_version),
            embedded_new=embedded_new,
            reused_cached=reused_cached,
            reindexed_for_model_change=reindexed_for_model_change,
            elapsed_ms=elapsed_ms,
        )

    def _row_to_chunk(self, row: sqlite3.Row, commit_sha: str) -> CodeChunk:
        return CodeChunk(
            chunk_id=str(row["chunk_id"]),
            file=str(row["file"]),
            start_line=int(row["start_line"]),
            end_line=int(row["end_line"]),
            symbol_name=str(row["symbol_name"]),
            symbol_kind=SymbolKind(str(row["symbol_kind"])),
            chunk_kind=ChunkKind(str(row["chunk_kind"])),
            language=Language(str(row["language"])),
            commit_sha=commit_sha,
            content_hash=str(row["content_hash"]),
            text=str(row["text"]),
            signature=str(row["signature"]),
            docstring=str(row["docstring"]),
            overlap_text=str(row["overlap_text"]),
        )

    def search_bm25(self, query: str, commit_sha: str, top_k: int = 30) -> list[SearchHit]:
        """Search indexed chunks for `commit_sha` using code-aware FTS5 BM25."""
        fts_expr = to_fts_query(query)
        if not fts_expr or top_k <= 0:
            return []

        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT
                    cc.chunk_id, cc.file, cc.start_line, cc.end_line, cc.content_hash,
                    c.symbol_name, c.symbol_kind, c.chunk_kind, c.language,
                    c.signature, c.docstring, c.text, c.overlap_text,
                    -bm25(chunks_fts, 0.0, 4.0, 2.0, 1.0) AS score
                FROM chunks_fts
                JOIN commit_chunks cc ON cc.content_hash = chunks_fts.content_hash
                JOIN chunks c ON c.content_hash = cc.content_hash
                WHERE chunks_fts MATCH ? AND cc.commit_sha = ?
                ORDER BY score DESC, cc.file ASC, cc.start_line ASC
                LIMIT ?
                """,
                (fts_expr, commit_sha, top_k),
            ).fetchall()

        return [
            SearchHit(chunk=self._row_to_chunk(row, commit_sha), score=float(row["score"]))
            for row in rows
        ]

    def search_vector(self, query: str, commit_sha: str, top_k: int = 30) -> list[SearchHit]:
        """Search indexed chunks for `commit_sha` by cosine similarity (sqlite-vec or numpy)."""
        if top_k <= 0 or not query.strip():
            return []
        query_vec = self.embedder.embed_query(query).astype(np.float32)

        with closing(self._connect()) as conn:
            if self._vec_available:
                vec_count_row = conn.execute("SELECT COUNT(*) AS cnt FROM vec_chunks").fetchone()
                total_vec = int(vec_count_row["cnt"]) if vec_count_row is not None else 0
                if total_vec > 0:
                    fetch_k = min(total_vec, max(top_k * 4, 64))
                    q_blob = sqlite_vec.serialize_float32(query_vec.tolist())
                    rows = conn.execute(
                        """
                        SELECT
                            cc.chunk_id, cc.file, cc.start_line, cc.end_line, cc.content_hash,
                            c.symbol_name, c.symbol_kind, c.chunk_kind, c.language,
                            c.signature, c.docstring, c.text, c.overlap_text,
                            v.distance
                        FROM (
                            SELECT rowid, distance
                            FROM vec_chunks
                            WHERE embedding MATCH ? AND k = ?
                        ) v
                        JOIN chunks c ON c.row_id = v.rowid
                        JOIN commit_chunks cc ON cc.content_hash = c.content_hash
                        WHERE cc.commit_sha = ?
                        ORDER BY v.distance ASC, cc.file ASC, cc.start_line ASC
                        LIMIT ?
                        """,
                        (q_blob, fetch_k, commit_sha, top_k),
                    ).fetchall()
                    if len(rows) >= top_k or fetch_k == total_vec:
                        return [
                            SearchHit(
                                chunk=self._row_to_chunk(row, commit_sha),
                                score=round(1.0 - (float(row["distance"]) ** 2) / 2.0, 6),
                            )
                            for row in rows
                        ]

            # Exact numpy cosine similarity fallback for small repos or multi-commit overlap.
            rows = conn.execute(
                """
                SELECT
                    cc.chunk_id, cc.file, cc.start_line, cc.end_line, cc.content_hash,
                    c.symbol_name, c.symbol_kind, c.chunk_kind, c.language,
                    c.signature, c.docstring, c.text, c.overlap_text, c.embedding
                FROM commit_chunks cc
                JOIN chunks c ON c.content_hash = cc.content_hash
                WHERE cc.commit_sha = ?
                """,
                (commit_sha,),
            ).fetchall()

        if not rows:
            return []
        dim = self.embedder.dimension
        matrix = np.vstack(
            [np.frombuffer(r["embedding"], dtype=np.float32, count=dim) for r in rows]
        )
        sims = matrix @ query_vec
        top_indices = np.argsort(-sims, kind="mergesort")[:top_k]
        return [
            SearchHit(
                chunk=self._row_to_chunk(rows[int(idx)], commit_sha),
                score=round(float(sims[int(idx)]), 6),
            )
            for idx in top_indices
        ]

    def chunks_for_file(
        self,
        rel_path: str,
        commit_sha: str,
        *,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> list[CodeChunk]:
        """Fetch indexed chunks for `rel_path` (optionally overlapping `[start_line, end_line]`)."""
        norm = rel_path.replace("\\", "/")
        with closing(self._connect()) as conn:
            if start_line is not None and end_line is not None:
                rows = conn.execute(
                    """
                    SELECT
                        cc.chunk_id, cc.file, cc.start_line, cc.end_line, cc.content_hash,
                        c.symbol_name, c.symbol_kind, c.chunk_kind, c.language,
                        c.signature, c.docstring, c.text, c.overlap_text
                    FROM commit_chunks cc
                    JOIN chunks c ON c.content_hash = cc.content_hash
                    WHERE cc.commit_sha = ? AND cc.file = ?
                      AND cc.end_line >= ? AND cc.start_line <= ?
                    ORDER BY cc.start_line ASC
                    """,
                    (commit_sha, norm, start_line, end_line),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT
                        cc.chunk_id, cc.file, cc.start_line, cc.end_line, cc.content_hash,
                        c.symbol_name, c.symbol_kind, c.chunk_kind, c.language,
                        c.signature, c.docstring, c.text, c.overlap_text
                    FROM commit_chunks cc
                    JOIN chunks c ON c.content_hash = cc.content_hash
                    WHERE cc.commit_sha = ? AND cc.file = ?
                    ORDER BY cc.start_line ASC
                    """,
                    (commit_sha, norm),
                ).fetchall()
        return [self._row_to_chunk(row, commit_sha) for row in rows]
