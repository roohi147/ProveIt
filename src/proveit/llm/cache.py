"""SQLite-backed exact response cache keyed by provider, model, prompt version, and input."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from proveit.llm.models import LLMRequest, LLMResponse


def compute_request_hash(provider_name: str, request: LLMRequest) -> str:
    """Compute canonical SHA-256 cache key for an `LLMRequest`."""
    payload: dict[str, Any] = {
        "provider": provider_name,
        "model": request.model,
        "prompt_version": request.prompt_version,
        "temperature": request.temperature,
        "max_output_tokens": request.max_output_tokens,
        "messages": [m.model_dump(mode="json") for m in request.messages],
        "tools": [t.model_dump(mode="json") for t in request.tools],
        "json_schema": request.json_schema,
        "json_schema_name": request.json_schema_name,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ExactLLMCache:
    """Deterministic SQLite exact-match cache for LLM responses."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_exact_cache (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def get(self, provider_name: str, request: LLMRequest) -> LLMResponse | None:
        """Return cached `LLMResponse` with `cache_hit=True`, or None on miss."""
        key = compute_request_hash(provider_name, request)
        with closing(sqlite3.connect(self.db_path)) as conn:
            row = conn.execute(
                "SELECT response_json FROM llm_exact_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        loaded = LLMResponse.model_validate_json(str(row[0]))
        return loaded.model_copy(update={"cache_hit": True, "latency_ms": 0.0})

    def put(self, provider_name: str, request: LLMRequest, response: LLMResponse) -> None:
        """Persist a completed `LLMResponse` in the exact cache."""
        key = compute_request_hash(provider_name, request)
        stored = response.model_copy(update={"cache_hit": False})
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_exact_cache
                (cache_key, provider, model, prompt_version, response_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    key,
                    provider_name,
                    request.model,
                    request.prompt_version,
                    stored.model_dump_json(),
                ),
            )
