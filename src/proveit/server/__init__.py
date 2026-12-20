"""Local VS Code companion server (`proveit serve`) and self-hosted GitHub App mode."""

from proveit.server.app import create_app
from proveit.server.auth import (
    REQUIRED_APP_PERMISSIONS,
    AppAuthError,
    InstallationToken,
    InstallationTokenManager,
    create_app_jwt,
)
from proveit.server.local import (
    LocalAskRequest,
    LocalIndexRequest,
    LocalReviewRequest,
    LocalStatusResponse,
    LocalWorkspaceService,
    ProveItLocalServer,
)
from proveit.server.metrics import AppMetrics
from proveit.server.pgvector_store import (
    PgVectorIndexStore,
    PgVectorMatch,
    build_pgvector_ddl,
    format_pgvector_literal,
)
from proveit.server.queue import (
    JOBS_TABLE,
    WEBHOOK_DELIVERIES_TABLE,
    JobKind,
    JobQueue,
    JobStatus,
    QueuedJob,
    build_claim_select,
    compute_job_idempotency_key,
)
from proveit.server.worker import AppWorker, WorkerExecutionStats, build_default_app_job_handler

__all__ = [
    "JOBS_TABLE",
    "REQUIRED_APP_PERMISSIONS",
    "WEBHOOK_DELIVERIES_TABLE",
    "AppAuthError",
    "AppMetrics",
    "AppWorker",
    "InstallationToken",
    "InstallationTokenManager",
    "JobKind",
    "JobQueue",
    "JobStatus",
    "LocalAskRequest",
    "LocalIndexRequest",
    "LocalReviewRequest",
    "LocalStatusResponse",
    "LocalWorkspaceService",
    "PgVectorIndexStore",
    "PgVectorMatch",
    "ProveItLocalServer",
    "QueuedJob",
    "WorkerExecutionStats",
    "build_claim_select",
    "build_default_app_job_handler",
    "build_pgvector_ddl",
    "compute_job_idempotency_key",
    "create_app",
    "create_app_jwt",
    "format_pgvector_literal",
]
