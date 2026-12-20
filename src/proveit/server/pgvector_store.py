"""PostgreSQL + pgvector index storage schema and vector search queries for App mode."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from sqlalchemy import text
from sqlalchemy.engine import Engine


class PgVectorMatch(BaseModel):
    """Nearest-neighbor chunk match returned from PostgreSQL `pgvector`."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    repo_slug: str
    commit_sha: str
    file: str
    start_line: int
    end_line: int
    symbol_name: str
    similarity: float


def build_pgvector_ddl(*, dimension: int = 384) -> tuple[str, ...]:
    """Return PostgreSQL DDL statements enabling `pgvector` and the chunk index table."""
    if dimension < 1:
        raise ValueError("dimension must be >= 1")
    return (
        "CREATE EXTENSION IF NOT EXISTS vector;",
        (
            "CREATE TABLE IF NOT EXISTS proveit_chunks_pgvec ("
            "repo_slug TEXT NOT NULL, "
            "commit_sha TEXT NOT NULL, "
            "chunk_id TEXT NOT NULL, "
            "file TEXT NOT NULL, "
            "start_line INTEGER NOT NULL, "
            "end_line INTEGER NOT NULL, "
            "symbol_name TEXT NOT NULL DEFAULT '', "
            "content_hash TEXT NOT NULL, "
            f"embedding vector({dimension}) NOT NULL, "
            "PRIMARY KEY (repo_slug, commit_sha, chunk_id)"
            ");"
        ),
        (
            "CREATE INDEX IF NOT EXISTS idx_proveit_chunks_pgvec_cos "
            "ON proveit_chunks_pgvec USING hnsw (embedding vector_cosine_ops);"
        ),
    )


def format_pgvector_literal(vec: Sequence[float] | NDArray[np.float32]) -> str:
    """Format a float vector into PostgreSQL `pgvector` text literal `'[0.1,0.2,...]'`."""
    arr = [float(x) for x in vec]
    return "[" + ",".join(f"{x:.6f}" for x in arr) + "]"


class PgVectorIndexStore:
    """PostgreSQL + `pgvector` vector store adapter for multi-worker App deployments."""

    def __init__(self, engine: Engine, *, dimension: int = 384) -> None:
        self.engine = engine
        self.dimension = dimension

    def ensure_schema(self) -> None:
        """Execute `CREATE EXTENSION vector` and create table/index on PostgreSQL."""
        with self.engine.begin() as conn:
            for ddl in build_pgvector_ddl(dimension=self.dimension):
                conn.execute(text(ddl))

    def search_similar(
        self,
        *,
        repo_slug: str,
        commit_sha: str,
        query_vector: Sequence[float] | NDArray[np.float32],
        top_k: int = 20,
    ) -> list[PgVectorMatch]:
        """Query top-k nearest chunks by cosine distance (`embedding <=> :qvec`)."""
        literal = format_pgvector_literal(query_vector)
        sql = text(
            "SELECT chunk_id, repo_slug, commit_sha, file, start_line, end_line, symbol_name, "
            "1.0 - (embedding <=> CAST(:qvec AS vector)) AS similarity "
            "FROM proveit_chunks_pgvec "
            "WHERE repo_slug = :repo_slug AND commit_sha = :commit_sha "
            "ORDER BY embedding <=> CAST(:qvec AS vector) ASC "
            "LIMIT :top_k"
        )
        with self.engine.connect() as conn:
            rows = conn.execute(
                sql,
                {
                    "qvec": literal,
                    "repo_slug": repo_slug,
                    "commit_sha": commit_sha,
                    "top_k": top_k,
                },
            ).all()
        return [
            PgVectorMatch(
                chunk_id=str(r._mapping["chunk_id"]),
                repo_slug=str(r._mapping["repo_slug"]),
                commit_sha=str(r._mapping["commit_sha"]),
                file=str(r._mapping["file"]),
                start_line=int(r._mapping["start_line"]),
                end_line=int(r._mapping["end_line"]),
                symbol_name=str(r._mapping["symbol_name"]),
                similarity=float(r._mapping["similarity"]),
            )
            for r in rows
        ]
