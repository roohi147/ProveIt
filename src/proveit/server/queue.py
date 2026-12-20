"""PostgreSQL (`SELECT ... FOR UPDATE SKIP LOCKED`) + SQLite-compatible job queue."""

from __future__ import annotations

import hashlib
import threading
import time
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict
from sqlalchemy import (
    Column,
    Float,
    Integer,
    MetaData,
    Select,
    String,
    Table,
    Text,
    create_engine,
    select,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

METADATA = MetaData()

WEBHOOK_DELIVERIES_TABLE = Table(
    "webhook_deliveries",
    METADATA,
    Column("delivery_id", String(128), primary_key=True),
    Column("event_name", String(64), nullable=False),
    Column("received_at", Float, nullable=False),
)

JOBS_TABLE = Table(
    "proveit_jobs",
    METADATA,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("idempotency_key", String(256), nullable=False, unique=True),
    Column("repo_slug", String(256), nullable=False),
    Column("pr_number", Integer, nullable=False),
    Column("head_sha", String(64), nullable=False),
    Column("base_sha", String(64), nullable=False, default=""),
    Column("installation_id", Integer, nullable=False, default=0),
    Column("kind", String(32), nullable=False),
    Column("question", Text, nullable=False, default=""),
    Column("status", String(32), nullable=False, default="pending"),
    Column("attempts", Integer, nullable=False, default=0),
    Column("max_attempts", Integer, nullable=False, default=3),
    Column("available_at", Float, nullable=False),
    Column("worker_id", String(128), nullable=False, default=""),
    Column("last_error", Text, nullable=False, default=""),
    Column("result_json", Text, nullable=False, default=""),
    Column("created_at", Float, nullable=False),
    Column("updated_at", Float, nullable=False),
)


class JobStatus(StrEnum):
    """Lifecycle states for queued ProveIt App jobs."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    DEAD_LETTER = "dead_letter"


class JobKind(StrEnum):
    """Supported App worker job types."""

    REVIEW = "review"
    ASK = "ask"


class QueuedJob(BaseModel):
    """Serializable view of one row in `proveit_jobs`."""

    model_config = ConfigDict(frozen=True)

    id: int
    idempotency_key: str
    repo_slug: str
    pr_number: int
    head_sha: str
    base_sha: str
    installation_id: int
    kind: JobKind
    question: str
    status: JobStatus
    attempts: int
    max_attempts: int
    available_at: float
    worker_id: str
    last_error: str
    result_json: str
    created_at: float
    updated_at: float


def compute_job_idempotency_key(
    *,
    repo_slug: str,
    pr_number: int,
    head_sha: str,
    kind: JobKind,
    question: str = "",
) -> str:
    """Build deterministic idempotency key deduplicating `(repo, PR, head_sha, kind)`."""
    q_hash = hashlib.sha256(question.strip().encode("utf-8")).hexdigest()[:12]
    return f"{repo_slug.strip().lower()}#{pr_number}@{head_sha.strip()}:{kind.value}:{q_hash}"


def build_claim_select(now: float) -> Select[Any]:
    """Build `SELECT ... FOR UPDATE SKIP LOCKED` query for claiming the next ready job."""
    return (
        select(JOBS_TABLE)
        .where(JOBS_TABLE.c.status == JobStatus.PENDING.value)
        .where(JOBS_TABLE.c.available_at <= now)
        .order_by(JOBS_TABLE.c.available_at.asc(), JOBS_TABLE.c.id.asc())
        .limit(1)
        .with_for_update(skip_locked=True)
    )


def _row_to_job(row: Any) -> QueuedJob:
    m = row._mapping
    return QueuedJob(
        id=int(m["id"]),
        idempotency_key=str(m["idempotency_key"]),
        repo_slug=str(m["repo_slug"]),
        pr_number=int(m["pr_number"]),
        head_sha=str(m["head_sha"]),
        base_sha=str(m["base_sha"]),
        installation_id=int(m["installation_id"]),
        kind=JobKind(str(m["kind"])),
        question=str(m["question"]),
        status=JobStatus(str(m["status"])),
        attempts=int(m["attempts"]),
        max_attempts=int(m["max_attempts"]),
        available_at=float(m["available_at"]),
        worker_id=str(m["worker_id"]),
        last_error=str(m["last_error"]),
        result_json=str(m["result_json"]),
        created_at=float(m["created_at"]),
        updated_at=float(m["updated_at"]),
    )


class JobQueue:
    """Idempotent PostgreSQL `FOR UPDATE SKIP LOCKED` (and SQLite-safe) job queue."""

    def __init__(self, database_url: str, *, echo: bool = False) -> None:
        self.database_url = database_url
        connect_args: dict[str, Any] = {}
        if database_url.startswith("sqlite"):
            connect_args["check_same_thread"] = False
        self.engine: Engine = create_engine(
            database_url,
            echo=echo,
            future=True,
            connect_args=connect_args,
        )
        self._local_lock = threading.Lock()
        METADATA.create_all(self.engine)

    def close(self) -> None:
        """Dispose database engine connection pool."""
        self.engine.dispose()

    def ping(self) -> bool:
        """Verify DB connectivity for `/readyz`."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def record_webhook_delivery(
        self,
        delivery_id: str,
        event_name: str,
        *,
        now: float | None = None,
    ) -> bool:
        """Persist `delivery_id` atomically; returns False on replay."""
        clean = delivery_id.strip()
        if not clean:
            return False
        ts = time.time() if now is None else now
        with self._local_lock:
            try:
                with self.engine.begin() as conn:
                    conn.execute(
                        WEBHOOK_DELIVERIES_TABLE.insert().values(
                            delivery_id=clean,
                            event_name=event_name,
                            received_at=ts,
                        )
                    )
                return True
            except IntegrityError:
                return False

    def enqueue(
        self,
        *,
        repo_slug: str,
        pr_number: int,
        head_sha: str,
        kind: JobKind,
        base_sha: str = "",
        installation_id: int = 0,
        question: str = "",
        max_attempts: int = 3,
        now: float | None = None,
    ) -> tuple[QueuedJob, bool]:
        """Enqueue a job idempotently; returns `(job, created_new)`."""
        ts = time.time() if now is None else now
        idem_key = compute_job_idempotency_key(
            repo_slug=repo_slug,
            pr_number=pr_number,
            head_sha=head_sha,
            kind=kind,
            question=question,
        )
        with self._local_lock, self.engine.begin() as conn:
            existing = conn.execute(
                select(JOBS_TABLE).where(JOBS_TABLE.c.idempotency_key == idem_key)
            ).first()
            if existing is not None:
                return _row_to_job(existing), False

            res = conn.execute(
                JOBS_TABLE.insert().values(
                    idempotency_key=idem_key,
                    repo_slug=repo_slug,
                    pr_number=pr_number,
                    head_sha=head_sha,
                    base_sha=base_sha,
                    installation_id=installation_id,
                    kind=kind.value,
                    question=question,
                    status=JobStatus.PENDING.value,
                    attempts=0,
                    max_attempts=max(1, max_attempts),
                    available_at=ts,
                    worker_id="",
                    last_error="",
                    result_json="",
                    created_at=ts,
                    updated_at=ts,
                )
            )
            inserted_id = int(res.inserted_primary_key[0])  # type: ignore[index]
            row = conn.execute(select(JOBS_TABLE).where(JOBS_TABLE.c.id == inserted_id)).one()
            return _row_to_job(row), True

    def claim_next(self, *, worker_id: str, now: float | None = None) -> QueuedJob | None:
        """Atomically claim one pending job via `FOR UPDATE SKIP LOCKED`."""
        ts = time.time() if now is None else now
        stmt = build_claim_select(ts)
        with self._local_lock, self.engine.begin() as conn:
            row = conn.execute(stmt).first()
            if row is None:
                return None
            job = _row_to_job(row)
            conn.execute(
                JOBS_TABLE.update()
                .where(JOBS_TABLE.c.id == job.id)
                .where(JOBS_TABLE.c.status == JobStatus.PENDING.value)
                .values(
                    status=JobStatus.RUNNING.value,
                    worker_id=worker_id,
                    attempts=job.attempts + 1,
                    updated_at=ts,
                )
            )
            updated = conn.execute(select(JOBS_TABLE).where(JOBS_TABLE.c.id == job.id)).one()
            return _row_to_job(updated)

    def mark_succeeded(
        self,
        job_id: int,
        *,
        result_json: str = "",
        now: float | None = None,
    ) -> QueuedJob:
        """Mark job completed."""
        ts = time.time() if now is None else now
        with self._local_lock, self.engine.begin() as conn:
            conn.execute(
                JOBS_TABLE.update()
                .where(JOBS_TABLE.c.id == job_id)
                .values(
                    status=JobStatus.SUCCEEDED.value,
                    result_json=result_json,
                    updated_at=ts,
                )
            )
            row = conn.execute(select(JOBS_TABLE).where(JOBS_TABLE.c.id == job_id)).one()
            return _row_to_job(row)

    def mark_failed(
        self,
        job_id: int,
        error: str,
        *,
        backoff_seconds: float = 15.0,
        now: float | None = None,
    ) -> QueuedJob:
        """Schedule exponential retry or move to `dead_letter` once `max_attempts` hit."""
        ts = time.time() if now is None else now
        with self._local_lock, self.engine.begin() as conn:
            row = conn.execute(select(JOBS_TABLE).where(JOBS_TABLE.c.id == job_id)).one()
            job = _row_to_job(row)
            if job.attempts >= job.max_attempts:
                new_status = JobStatus.DEAD_LETTER
                next_avail = ts
            else:
                new_status = JobStatus.PENDING
                next_avail = ts + backoff_seconds * (2.0 ** max(0, job.attempts - 1))
            conn.execute(
                JOBS_TABLE.update()
                .where(JOBS_TABLE.c.id == job_id)
                .values(
                    status=new_status.value,
                    last_error=error[:2000],
                    available_at=next_avail,
                    updated_at=ts,
                )
            )
            updated = conn.execute(select(JOBS_TABLE).where(JOBS_TABLE.c.id == job_id)).one()
            return _row_to_job(updated)

    def list_jobs(self, *, status: JobStatus | None = None) -> list[QueuedJob]:
        """List jobs optionally filtered by status."""
        stmt = select(JOBS_TABLE).order_by(JOBS_TABLE.c.id.asc())
        if status is not None:
            stmt = stmt.where(JOBS_TABLE.c.status == status.value)
        with self.engine.connect() as conn:
            return [_row_to_job(r) for r in conn.execute(stmt).all()]
