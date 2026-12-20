"""Unit tests for code-aware FTS5 tokenizer, embeddings, incremental index, and GC."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from typer.testing import CliRunner

from proveit.cli.app import app
from proveit.codegraph import build_code_graph
from proveit.index import (
    HashEmbedder,
    IndexStore,
    to_fts_query,
    tokenize_code_text,
)


class _CountingEmbedder:
    """Wraps HashEmbedder and counts how many document texts were embedded."""

    def __init__(self, inner: HashEmbedder) -> None:
        self._inner = inner
        self.model_name = inner.model_name
        self.model_version = inner.model_version
        self.dimension = inner.dimension
        self.embedded_texts_count = 0

    def embed_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        self.embedded_texts_count += len(texts)
        return self._inner.embed_documents(texts)

    def embed_query(self, query: str) -> NDArray[np.float32]:
        return self._inner.embed_query(query)


def test_code_aware_tokenizer_and_fts_query_safety() -> None:
    tokens = tokenize_code_text("billing/invoice.py:applyDiscount XMLHTTPParser XmlHttp parse_date")
    assert "billing" in tokens
    assert "invoice" in tokens
    assert "apply" in tokens
    assert "discount" in tokens
    assert "xmlhttp" in tokens
    assert "parser" in tokens
    assert "xml" in tokens
    assert "http" in tokens
    assert "parse" in tokens
    assert "date" in tokens
    assert "parse_date" in tokens

    # FTS5 reserved keywords & punctuation are safely quoted.
    q = to_fts_query('NOT "parse_date" AND (a:b OR NEAR)')
    assert '"not"' in q
    assert '"parse_date"' in q
    assert to_fts_query("   !@#   ") == ""


@pytest.mark.parametrize("use_sqlite_vec", [True, False])
def test_incremental_indexing_search_model_change_and_gc(
    tmp_path: Path, use_sqlite_vec: bool
) -> None:
    files_v1 = {
        "billing/invoice.py": (
            "def apply_discount(total: float, rate: float) -> float:\n"
            "    '''Subtract percentage discount from total.'''\n"
            "    return total * (1.0 - rate)\n"
        ),
        "auth/tokens.py": (
            "def verify_jwt_token(token: str) -> bool:\n"
            "    '''Verify bearer JWT signature.'''\n"
            "    return len(token) > 10\n"
        ),
    }
    db_path = tmp_path / f"index_{use_sqlite_vec}.sqlite"
    embedder = _CountingEmbedder(HashEmbedder(dimension=64))
    store = IndexStore(db_path, embedder, use_sqlite_vec=use_sqlite_vec)

    g1 = build_code_graph(files_v1, commit_sha="sha-1")
    stats1 = store.index_code_graph(g1)
    assert stats1.files == 2
    assert stats1.chunks == len(g1.chunks)
    assert stats1.embedded_new == len(g1.chunks)
    assert stats1.reused_cached == 0
    assert stats1.languages == {"python": 2}
    assert embedder.embedded_texts_count == len(g1.chunks)

    # Search BM25 using camelCase query for snake_case symbol.
    bm25_hits = store.search_bm25("applyDiscount", "sha-1", top_k=5)
    assert bm25_hits
    assert bm25_hits[0].chunk.file == "billing/invoice.py"

    # Vector search finds auth chunk for JWT query.
    vec_hits = store.search_vector("verify bearer JWT token signature", "sha-1", top_k=5)
    assert vec_hits
    assert any(h.chunk.file == "auth/tokens.py" for h in vec_hits)

    # Incremental commit: only auth/tokens.py changes -> billing/invoice.py is NOT re-embedded.
    files_v2 = dict(files_v1)
    files_v2["auth/tokens.py"] = (
        "def verify_jwt_token(token: str) -> bool:\n"
        "    '''Verify bearer JWT signature and expiry.'''\n"
        "    return token.startswith('eyJ')\n"
    )
    g2 = build_code_graph(files_v2, commit_sha="sha-2")
    before_count = embedder.embedded_texts_count
    stats2 = store.index_code_graph(g2)
    assert stats2.embedded_new == 1
    assert stats2.reused_cached == len(g2.chunks) - 1
    assert embedder.embedded_texts_count == before_count + 1

    # GC removes sha-1 and orphans.
    removed = store.gc_commits(keep_shas=["sha-2"])
    assert removed == 1
    assert store.search_bm25("applyDiscount", "sha-2", top_k=3)
    assert store.search_bm25("applyDiscount", "sha-1", top_k=3) == []

    # Changing embedding model version triggers full reindex.
    v2_embedder = HashEmbedder(dimension=64, model_name="hash-code-v2", model_version="2.0")
    store_reindexed = IndexStore(db_path, v2_embedder, use_sqlite_vec=use_sqlite_vec)
    stats3 = store_reindexed.index_code_graph(g2)
    assert stats3.reindexed_for_model_change is True
    assert stats3.embedded_new == len(g2.chunks)


def test_cli_index_command_on_temp_repo(tmp_path: Path) -> None:
    import subprocess

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "T"], cwd=repo_dir, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "t@e.com"], cwd=repo_dir, check=True, capture_output=True
    )
    (repo_dir / "mod.py").write_text("def hello() -> int:\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)

    res = CliRunner().invoke(app, ["index", str(repo_dir), "--hash-embed"])
    assert res.exit_code == 0
    assert "1 files" in res.stdout
    assert "chunks" in res.stdout
