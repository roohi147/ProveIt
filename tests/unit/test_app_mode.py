"""Unit, concurrency, and webhook security tests for Phase 17 App Mode."""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
import time
from pathlib import Path

import httpx
import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from sqlalchemy.dialects import postgresql

from proveit.server import (
    REQUIRED_APP_PERMISSIONS,
    AppMetrics,
    AppWorker,
    InstallationToken,
    InstallationTokenManager,
    JobKind,
    JobQueue,
    JobStatus,
    PgVectorIndexStore,
    QueuedJob,
    WorkerExecutionStats,
    build_claim_select,
    build_pgvector_ddl,
    create_app,
    create_app_jwt,
    format_pgvector_literal,
)


def _sign_webhook(payload: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def _ephemeral_rsa_pem() -> tuple[str, str]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    pub = (
        key.public_key()
        .public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode("utf-8")
    )
    return priv, pub


def test_app_jwt_and_installation_token_caching_and_masking() -> None:
    priv_pem, pub_pem = _ephemeral_rsa_pem()
    now_t = time.time()
    tok = create_app_jwt("12345", priv_pem, now=now_t, ttl_seconds=540)
    decoded = jwt.decode(tok, pub_pem, algorithms=["RS256"])
    assert decoded["iss"] == "12345"
    assert decoded["exp"] == int(now_t) + 540

    clock_val = [now_t]
    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.path == "/app/installations/77/access_tokens"
        assert request.headers["Authorization"].startswith("Bearer ")
        return httpx.Response(
            201,
            json={"token": "ghs_secret_install_token_xyz"},
        )

    mgr = InstallationTokenManager(
        app_id="12345",
        private_key_pem=priv_pem,
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
        clock=lambda: clock_val[0],
    )
    t1 = mgr.get_token(77)
    t2 = mgr.get_token(77)
    assert t1 == "ghs_secret_install_token_xyz"
    assert t2 == t1
    assert calls == 1  # Cached installation token reused cleanly!

    masked = InstallationToken(token=t1, expires_at_epoch=now_t + 3600)
    assert "ghs_secret_install_token_xyz" not in repr(masked)
    assert REQUIRED_APP_PERMISSIONS["contents"] == "read"
    assert REQUIRED_APP_PERMISSIONS["pull_requests"] == "write"


def test_skip_locked_sql_and_pgvector_ddl() -> None:
    stmt = build_claim_select(now=100.0)
    compiled = str(stmt.compile(dialect=postgresql.dialect()))
    assert "FOR UPDATE SKIP LOCKED" in compiled

    ddl = build_pgvector_ddl(dimension=384)
    assert any("CREATE EXTENSION IF NOT EXISTS vector" in s for s in ddl)
    assert any("embedding vector(384)" in s for s in ddl)
    assert format_pgvector_literal([0.5, -0.25]) == "[0.500000,-0.250000]"
    assert PgVectorIndexStore.__name__ == "PgVectorIndexStore"


def test_job_queue_idempotency_retry_dead_letter_and_no_double_claim(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'jobs.sqlite').as_posix()}"
    queue = JobQueue(db_url)
    try:
        # Idempotency across identical (repo, PR, head_sha, kind)
        j1, c1 = queue.enqueue(
            repo_slug="acme/widget",
            pr_number=5,
            head_sha="sha111",
            base_sha="sha000",
            kind=JobKind.REVIEW,
            now=5.0,
        )
        j2, c2 = queue.enqueue(
            repo_slug="acme/widget",
            pr_number=5,
            head_sha="sha111",
            base_sha="sha000",
            kind=JobKind.REVIEW,
            now=5.0,
        )
        assert c1 is True and c2 is False and j1.id == j2.id

        # Retries -> dead_letter after max_attempts=2
        flaky_job, _ = queue.enqueue(
            repo_slug="acme/widget",
            pr_number=6,
            head_sha="sha222",
            kind=JobKind.ASK,
            question="Where is auth?",
            max_attempts=2,
            now=10.0,
        )
        claimed1 = queue.claim_next(worker_id="w1", now=10.0)
        assert claimed1 is not None and claimed1.id == j1.id
        queue.mark_succeeded(j1.id, result_json='{"verdict":"CLEAN"}')

        def _always_fails(_job: QueuedJob) -> WorkerExecutionStats:
            raise RuntimeError("boom token=ghs_FakeTestToken1234567890abcdef")

        metrics = AppMetrics()
        worker = AppWorker(queue=queue, handler=_always_fails, metrics=metrics, backoff_seconds=5.0)
        assert worker.process_one(worker_id="w-retry", now=20.0) is True
        after_first = next(j for j in queue.list_jobs() if j.id == flaky_job.id)
        assert after_first.status == JobStatus.PENDING
        assert after_first.attempts == 1
        assert "ghs_FakeTestToken1234567890abcdef" not in after_first.last_error

        # Not ready yet before backoff expires
        assert queue.claim_next(worker_id="w-retry", now=21.0) is None
        # Ready after backoff -> 2nd failure moves to DEAD_LETTER
        assert worker.process_one(worker_id="w-retry", now=30.0) is True
        dead = queue.list_jobs(status=JobStatus.DEAD_LETTER)
        assert len(dead) == 1 and dead[0].id == flaky_job.id

        # Concurrency: enqueue 20 distinct jobs and drain with 6 parallel worker threads!
        for idx in range(20):
            queue.enqueue(
                repo_slug="acme/widget",
                pr_number=100 + idx,
                head_sha=f"head_{idx:03d}",
                kind=JobKind.REVIEW,
            )

        seen_ids: list[int] = []
        seen_lock = threading.Lock()

        def _conc_handler(job: QueuedJob) -> WorkerExecutionStats:
            time.sleep(0.01)
            with seen_lock:
                seen_ids.append(job.id)
            return WorkerExecutionStats(
                tokens=100,
                cost_usd=0.0,
                proof_classifications=("PROVEN_REGRESSION",),
                hallucination_discards=2,
            )

        conc_worker = AppWorker(queue=queue, handler=_conc_handler, metrics=metrics, max_workers=6)
        count = conc_worker.drain_concurrent(max_jobs=100)
        assert count == 20
        assert len(seen_ids) == 20
        assert len(set(seen_ids)) == 20  # ZERO double processing under concurrency!

        prom_bytes, ctype = metrics.render_prometheus()
        prom_text = prom_bytes.decode("utf-8")
        assert "text/plain" in ctype
        assert 'proveit_jobs_total{kind="review",status="succeeded"} 20' in prom_text
        assert 'proveit_proofs_total{classification="PROVEN_REGRESSION"} 20' in prom_text
        assert "proveit_hallucination_discards_total 40" in prom_text
    finally:
        queue.close()


def test_fastapi_webhooks_signature_replay_fork_and_endpoints(tmp_path: Path) -> None:
    secret = "whsec_super_secret_test_key"
    queue = JobQueue(f"sqlite:///{(tmp_path / 'api.sqlite').as_posix()}")
    metrics = AppMetrics()
    app = create_app(queue=queue, webhook_secret=secret, metrics=metrics)

    try:
        client = TestClient(app)
        assert client.get("/healthz").json()["ok"] is True
        assert client.get("/readyz").status_code == 200
        assert "proveit_jobs_total" in client.get("/metrics").text

        pr_payload = {
            "action": "opened",
            "installation": {"id": 42},
            "repository": {"full_name": "acme/widget"},
            "pull_request": {
                "number": 9,
                "base": {"sha": "base111", "repo": {"full_name": "acme/widget"}},
                "head": {"sha": "head999", "repo": {"full_name": "acme/widget"}},
            },
        }
        raw = json.dumps(pr_payload).encode("utf-8")

        # 1. Invalid / missing HMAC rejected with 401
        bad = client.post(
            "/webhooks/github",
            content=raw,
            headers={
                "X-GitHub-Event": "pull_request",
                "X-GitHub-Delivery": "del-bad-1",
                "X-Hub-Signature-256": "sha256=deadbeef",
            },
        )
        assert bad.status_code == 401

        # 2. Valid HMAC accepted -> 202 and job enqueued
        sig = _sign_webhook(raw, secret)
        ok = client.post(
            "/webhooks/github",
            content=raw,
            headers={
                "X-GitHub-Event": "pull_request",
                "X-GitHub-Delivery": "del-pr-9",
                "X-Hub-Signature-256": sig,
            },
        )
        assert ok.status_code == 202
        assert ok.json()["enqueued"] is True

        # 3. Replay delivery ID rejected -> 409
        replay = client.post(
            "/webhooks/github",
            content=raw,
            headers={
                "X-GitHub-Event": "pull_request",
                "X-GitHub-Delivery": "del-pr-9",
                "X-Hub-Signature-256": sig,
            },
        )
        assert replay.status_code == 409

        # 4. Fork PR pull_request ignored safely
        fork_payload = {
            "action": "opened",
            "repository": {"full_name": "acme/widget"},
            "pull_request": {
                "number": 10,
                "base": {"sha": "base111", "repo": {"full_name": "acme/widget"}},
                "head": {"sha": "head000", "repo": {"full_name": "attacker/widget"}},
            },
        }
        fork_raw = json.dumps(fork_payload).encode("utf-8")
        fork_resp = client.post(
            "/webhooks/github",
            content=fork_raw,
            headers={
                "X-GitHub-Event": "pull_request",
                "X-GitHub-Delivery": "del-fork-10",
                "X-Hub-Signature-256": _sign_webhook(fork_raw, secret),
            },
        )
        assert fork_resp.status_code == 200
        assert fork_resp.json()["ignored"] == "fork_pr_requires_maintainer_command"

        # 5. Unauthorized /proveit ask commenter rejected with 403; maintainer accepted
        unauth_comment = {
            "action": "created",
            "repository": {"full_name": "acme/widget"},
            "issue": {"number": 10, "pull_request": {}},
            "comment": {"body": "/proveit ask Where is auth?", "author_association": "NONE"},
        }
        unauth_raw = json.dumps(unauth_comment).encode("utf-8")
        unauth_resp = client.post(
            "/webhooks/github",
            content=unauth_raw,
            headers={
                "X-GitHub-Event": "issue_comment",
                "X-GitHub-Delivery": "del-ic-unauth",
                "X-Hub-Signature-256": _sign_webhook(unauth_raw, secret),
            },
        )
        assert unauth_resp.status_code == 403

        maint_comment = {
            "action": "created",
            "installation": {"id": 42},
            "repository": {"full_name": "acme/widget"},
            "issue": {"number": 10, "pull_request": {}},
            "comment": {"body": "/proveit ask Where is auth?", "author_association": "MEMBER"},
        }
        maint_raw = json.dumps(maint_comment).encode("utf-8")
        maint_resp = client.post(
            "/webhooks/github",
            content=maint_raw,
            headers={
                "X-GitHub-Event": "issue_comment",
                "X-GitHub-Delivery": "del-ic-maint",
                "X-Hub-Signature-256": _sign_webhook(maint_raw, secret),
            },
        )
        assert maint_resp.status_code == 202
        jobs = queue.list_jobs()
        assert len(jobs) == 2
        assert {j.kind for j in jobs} == {JobKind.REVIEW, JobKind.ASK}
    finally:
        queue.close()
