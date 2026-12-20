"""FastAPI GitHub App webhook server (`/webhooks/github`, `/healthz`, `/readyz`, `/metrics`)."""

from __future__ import annotations

import json
import re
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from proveit import __version__
from proveit.security.boundaries import (
    ReplayGuard,
    is_maintainer_association,
    verify_github_webhook_signature,
)
from proveit.server.auth import REQUIRED_APP_PERMISSIONS
from proveit.server.metrics import AppMetrics
from proveit.server.queue import JobKind, JobQueue

_CMD_RE = re.compile(r"^\s*/proveit\s+(ask|review)(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)


def create_app(
    *,
    queue: JobQueue,
    webhook_secret: str,
    metrics: AppMetrics | None = None,
    replay_guard: ReplayGuard | None = None,
) -> FastAPI:
    """Create configured FastAPI GitHub App service."""
    app_metrics = metrics or AppMetrics()
    guard = replay_guard or ReplayGuard()

    app = FastAPI(
        title="ProveIt GitHub App",
        version=__version__,
        docs_url=None,
        redoc_url=None,
    )
    app.state.queue = queue
    app.state.metrics = app_metrics
    app.state.replay_guard = guard

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "permissions": REQUIRED_APP_PERMISSIONS,
        }

    @app.get("/readyz")
    def readyz() -> Response:
        ok = queue.ping()
        return JSONResponse(
            {"ready": ok},
            status_code=200 if ok else 503,
        )

    @app.get("/metrics")
    def prom_metrics() -> Response:
        payload, media_type = app_metrics.render_prometheus()
        return Response(content=payload, media_type=media_type)

    @app.post("/webhooks/github")
    async def github_webhook(
        request: Request,
        x_hub_signature_256: str | None = Header(default=None),
        x_github_delivery: str | None = Header(default=None),
        x_github_event: str = Header(default=""),
    ) -> Response:
        raw_body = await request.body()
        if not verify_github_webhook_signature(raw_body, x_hub_signature_256, webhook_secret):
            app_metrics.record_webhook_rejection("invalid_signature")
            raise HTTPException(status_code=401, detail="Invalid webhook signature")

        if not x_github_delivery or not guard.accept(x_github_delivery):
            app_metrics.record_webhook_rejection("replay_memory")
            return JSONResponse(
                {"accepted": False, "reason": "duplicate_or_missing_delivery"},
                status_code=409,
            )

        event_name = x_github_event.strip().lower()
        if not queue.record_webhook_delivery(x_github_delivery, event_name):
            app_metrics.record_webhook_rejection("replay_db")
            return JSONResponse(
                {"accepted": False, "reason": "duplicate_delivery"},
                status_code=409,
            )

        try:
            payload: dict[str, Any] = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Malformed JSON payload") from exc

        repo_obj = payload.get("repository") or {}
        repo_slug = str(repo_obj.get("full_name") or "")
        inst_id = int((payload.get("installation") or {}).get("id") or 0)
        action = str(payload.get("action") or "").lower()

        if event_name == "pull_request":
            if action not in ("opened", "synchronize", "reopened"):
                return JSONResponse({"accepted": True, "ignored": f"action:{action}"})
            pr = payload.get("pull_request") or {}
            base = pr.get("base") or {}
            head = pr.get("head") or {}
            base_repo = str((base.get("repo") or {}).get("full_name") or repo_slug)
            head_repo = str((head.get("repo") or {}).get("full_name") or "")
            if head_repo and base_repo and head_repo.lower() != base_repo.lower():
                return JSONResponse(
                    {"accepted": True, "ignored": "fork_pr_requires_maintainer_command"}
                )
            job, created = queue.enqueue(
                repo_slug=repo_slug,
                pr_number=int(pr["number"]),
                head_sha=str(head.get("sha") or ""),
                base_sha=str(base.get("sha") or ""),
                installation_id=inst_id,
                kind=JobKind.REVIEW,
            )
            return JSONResponse(
                {"accepted": True, "job_id": job.id, "enqueued": created},
                status_code=202,
            )

        if event_name == "issue_comment" and action == "created":
            issue = payload.get("issue") or {}
            comment = payload.get("comment") or {}
            if "pull_request" not in issue:
                return JSONResponse({"accepted": True, "ignored": "not_a_pr_comment"})
            assoc = str(comment.get("author_association") or "")
            if not is_maintainer_association(assoc):
                app_metrics.record_webhook_rejection("unauthorized_commenter")
                return JSONResponse(
                    {"accepted": False, "reason": "maintainer_association_required"},
                    status_code=403,
                )
            m = _CMD_RE.match(str(comment.get("body") or ""))
            if m is None:
                return JSONResponse({"accepted": True, "ignored": "no_proveit_command"})
            cmd = m.group(1).lower()
            question = (m.group(2) or "").strip()
            kind = JobKind.ASK if cmd == "ask" else JobKind.REVIEW
            job, created = queue.enqueue(
                repo_slug=repo_slug,
                pr_number=int(issue["number"]),
                head_sha="HEAD",
                installation_id=inst_id,
                kind=kind,
                question=question,
            )
            return JSONResponse(
                {"accepted": True, "job_id": job.id, "enqueued": created},
                status_code=202,
            )

        return JSONResponse({"accepted": True, "ignored": f"event:{event_name}"})

    return app
