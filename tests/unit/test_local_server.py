"""Unit and E2E tests for Phase 14 `proveit serve` loopback server & workspace endpoints."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from proveit.ask import DraftAskResponse, DraftCitation, DraftClaim
from proveit.cli.app import app
from proveit.llm import FakeLLM, LLMClient, LLMResponse
from proveit.review import DraftReviewFinding, DraftReviewResponse, Severity
from proveit.server import (
    LocalWorkspaceService,
    ProveItLocalServer,
)


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _make_workspace(tmp_path: Path) -> Path:
    wdir = tmp_path / "ws"
    wdir.mkdir()
    _git(wdir, "init", "-b", "main")
    _git(wdir, "config", "user.name", "T")
    _git(wdir, "config", "user.email", "t@e.com")
    (wdir / "calc.py").write_text(
        "def split_total(total: float, count: int) -> float:\n"
        "    if count <= 0:\n"
        "        raise ValueError('count must be positive')\n"
        "    return total / count\n",
        encoding="utf-8",
    )
    _git(wdir, "add", ".")
    _git(wdir, "commit", "-m", "initial")
    return wdir


def test_local_server_auth_origin_bind_stream_and_uncommitted_review(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)

    ask_draft = DraftAskResponse(
        answer_markdown="`split_total` divides `total / count` after positive check.",
        claims=(
            DraftClaim(
                text="split_total raises ValueError when count <= 0.",
                citations=(
                    DraftCitation(
                        file="calc.py",
                        start_line=1,
                        end_line=4,
                        symbol="split_total",
                        quoted_code="raise ValueError('count must be positive')",
                    ),
                ),
            ),
        ),
        confidence=0.95,
    )
    rev_draft = DraftReviewResponse(
        pr_summary="Uncommitted edit removed positive check.",
        findings=(
            DraftReviewFinding(
                title="Division by zero in split_total",
                category="bug",
                severity=Severity.HIGH,
                file="calc.py",
                start_line=1,
                end_line=2,
                symbol="split_total",
                quoted_snippet="return total / count",
                summary="count == 0 raises ZeroDivisionError.",
            ),
        ),
    )

    queued: list[LLMResponse] = [
        LLMResponse(content=ask_draft.model_dump_json(), model="strong", provider="fake"),
        LLMResponse(
            content=json.dumps({"verdicts": [{"index": 0, "supported": True, "reason": "exact"}]}),
            model="fast",
            provider="fake",
        ),
        LLMResponse(content=rev_draft.model_dump_json(), model="strong", provider="fake"),
    ]
    fake_llm = FakeLLM(queued)

    def _factory(**kwargs: Any) -> LLMClient:
        return LLMClient(
            provider=fake_llm,
            fast_model=str(kwargs.get("fast_model") or "fast"),
            strong_model=str(kwargs.get("strong_model") or "strong"),
        )

    service = LocalWorkspaceService(repo_path=ws, llm_factory=_factory)

    # Non-loopback bind must be rejected immediately.
    with pytest.raises(ValueError):
        ProveItLocalServer(service, host="0.0.0.0", port=0)

    server = ProveItLocalServer(service, host="127.0.0.1", port=0, session_token="tok-local-123")
    server.start()
    base_url = f"http://127.0.0.1:{server.port}"
    headers = {"Authorization": "Bearer tok-local-123"}

    try:
        with httpx.Client(base_url=base_url, timeout=15.0) as client:
            # /healthz ok without auth
            h = client.get("/healthz")
            assert h.status_code == 200
            assert h.json()["ok"] is True

            # Auth enforced on /v1/* endpoints
            assert client.get("/v1/status").status_code == 401
            assert (
                client.get("/v1/status", headers={"Authorization": "Bearer wrong"}).status_code
                == 401
            )

            # CORS wildcard absent & untrusted Origin rejected with 403
            bad_origin = client.get(
                "/v1/status",
                headers={**headers, "Origin": "https://evil.example.com"},
            )
            assert bad_origin.status_code == 403
            assert bad_origin.headers.get("Access-Control-Allow-Origin") is None

            # Reindex workspace
            idx_resp = client.post("/v1/index", headers=headers, json={"hash_embed": True})
            assert idx_resp.status_code == 200
            assert idx_resp.json()["indexing_state"] == "ready"
            assert idx_resp.json()["indexed_chunks"] >= 1

            # SSE streaming Ask endpoint
            sse_resp = client.post(
                "/v1/ask/stream",
                headers=headers,
                json={"question": "What does split_total raise?", "hash_embed": True},
            )
            assert sse_resp.status_code == 200
            assert "event: stage" in sse_resp.text
            assert "event: result" in sse_resp.text
            result_line = next(
                ln for ln in sse_resp.text.splitlines() if ln.startswith("data:") and "run_id" in ln
            )
            payload = json.loads(result_line[len("data:") :].strip())
            assert payload["claims_verified_count"] == 1

            # Make uncommitted change in working tree -> `/v1/review` catches it!
            (ws / "calc.py").write_text(
                "def split_total(total: float, count: int) -> float:\n    return total / count\n",
                encoding="utf-8",
            )
            rev_resp = client.post(
                "/v1/review",
                headers=headers,
                json={
                    "base_ref": "HEAD",
                    "include_uncommitted": True,
                    "provider": "ollama",
                    "local_only": True,
                    "hash_embed": True,
                },
            )
            assert rev_resp.status_code == 200
            rev_data = rev_resp.json()
            assert len(rev_data["findings"]) == 1
            assert rev_data["policy"]["counts_by_level"]["CONFIRMED"] == 1
    finally:
        server.shutdown()

    # CLI validation: `proveit serve --host 0.0.0.0` exits 1 immediately.
    cli_err = CliRunner().invoke(app, ["serve", "--repo", str(ws), "--host", "0.0.0.0"])
    assert cli_err.exit_code == 1
    assert "non-loopback" in cli_err.stderr.lower()
