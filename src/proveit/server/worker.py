"""Bounded-concurrency background worker processing `SKIP LOCKED` ProveIt App jobs."""

from __future__ import annotations

import json
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from proveit.ask import AskEngine
from proveit.codegraph import build_code_graph_from_repo
from proveit.core import ProveItConfig, ReviewOrchestrator
from proveit.git import GitRepo
from proveit.github import GitHubRESTClient, publish_review_to_pr
from proveit.index import FastEmbedder, HashEmbedder, IndexStore
from proveit.llm import LLMClient
from proveit.retrieval import HybridRetriever
from proveit.sandbox import DockerSandboxRunner
from proveit.security import redact_text
from proveit.server.auth import InstallationTokenManager
from proveit.server.metrics import AppMetrics
from proveit.server.queue import JobKind, JobQueue, QueuedJob


@dataclass(frozen=True)
class WorkerExecutionStats:
    """Telemetry returned by handling one App worker job."""

    tokens: int = 0
    cost_usd: float = 0.0
    proof_classifications: tuple[str, ...] = ()
    hallucination_discards: int = 0
    citation_verified_rate: float | None = None
    result_payload: dict[str, object] = field(default_factory=dict)


JobHandler = Callable[[QueuedJob], WorkerExecutionStats]


def build_default_app_job_handler(
    *,
    token_manager: InstallationTokenManager | None = None,
    static_token: str = "",
    provider: str = "gemini",
    workspace_checkout_fn: Callable[[QueuedJob, str, Path], None] | None = None,
    hash_embed: bool = False,
) -> JobHandler:
    """Build production job handler fetching short-lived tokens and running Ask/Review."""

    def _handle(job: QueuedJob) -> WorkerExecutionStats:
        tok = (
            token_manager.get_token(job.installation_id)
            if token_manager is not None and job.installation_id > 0
            else static_token
        )
        if not tok:
            raise RuntimeError("No GitHub installation token configured for App worker.")

        cfg = ProveItConfig()
        llm = LLMClient.from_preset(provider or cfg.provider, local_only=cfg.local_only)
        gh = GitHubRESTClient(token=tok)
        try:
            with tempfile.TemporaryDirectory(prefix="proveit-app-job-") as tmp_dir:
                repo_dir = Path(tmp_dir)
                if workspace_checkout_fn is not None:
                    workspace_checkout_fn(job, tok, repo_dir)
                git_repo = GitRepo(repo_dir)
                sha = git_repo.resolve_ref(job.head_sha or "HEAD")
                graph = build_code_graph_from_repo(git_repo, sha)

                if job.kind == JobKind.ASK:
                    embedder = HashEmbedder() if hash_embed else FastEmbedder(cfg.embeddings.model)
                    store = IndexStore(repo_dir / ".proveit" / "index.sqlite", embedder)
                    store.index_code_graph(graph)
                    retriever = HybridRetriever(store, code_graph=graph)
                    engine = AskEngine(
                        repo=git_repo,
                        code_graph=graph,
                        retriever=retriever,
                        llm_client=llm,
                        sandbox=DockerSandboxRunner(),
                        repo_name=job.repo_slug,
                        github_repo=job.repo_slug,
                    )
                    ans = engine.ask(job.question, commit_sha=sha)
                    gh.create_issue_comment(job.repo_slug, job.pr_number, ans.answer_markdown)
                    cv_rate = (
                        ans.claims_verified_count / ans.claims_total_count
                        if ans.claims_total_count > 0
                        else 1.0
                    )
                    return WorkerExecutionStats(
                        tokens=ans.total_tokens,
                        cost_usd=ans.cost_usd,
                        citation_verified_rate=cv_rate,
                        result_payload={"run_id": ans.run_id, "abstained": ans.abstained},
                    )

                orch = ReviewOrchestrator(
                    repo=git_repo,
                    llm_client=llm,
                    sandbox=DockerSandboxRunner(),
                    config=cfg,
                    head_graph=graph,
                )
                artifact = orch.run(
                    base_ref=job.base_sha or "HEAD~1",
                    head_ref=sha,
                )
                publish_review_to_pr(
                    gh=gh,
                    repo_slug=job.repo_slug,
                    pr_number=job.pr_number,
                    head_sha=sha,
                    artifact=artifact,
                )
                proof_classes = tuple(r.classification.value for r in artifact.proof_batch.results)
                return WorkerExecutionStats(
                    tokens=artifact.total_tokens,
                    cost_usd=artifact.total_cost_usd,
                    proof_classifications=proof_classes,
                    hallucination_discards=len(artifact.discarded),
                    result_payload={"verdict": artifact.policy.verdict.value},
                )
        finally:
            gh.close()

    return _handle


class AppWorker:
    """Concurrent worker pool polling `JobQueue` and exporting `AppMetrics`."""

    def __init__(
        self,
        *,
        queue: JobQueue,
        handler: JobHandler,
        metrics: AppMetrics | None = None,
        max_workers: int = 4,
        backoff_seconds: float = 15.0,
    ) -> None:
        self.queue = queue
        self.handler = handler
        self.metrics = metrics or AppMetrics()
        self.max_workers = max(1, max_workers)
        self.backoff_seconds = backoff_seconds
        self._stop_event = threading.Event()

    def stop(self) -> None:
        """Signal continuous worker loops to stop cleanly."""
        self._stop_event.set()

    def process_one(self, *, worker_id: str = "worker-1", now: float | None = None) -> bool:
        """Claim and execute at most one pending job; returns True if work ran."""
        job = self.queue.claim_next(worker_id=worker_id, now=now)
        if job is None:
            return False

        t0 = time.perf_counter()
        try:
            stats = self.handler(job)
            dur = time.perf_counter() - t0
            self.queue.mark_succeeded(job.id, result_json=json.dumps(stats.result_payload))
            self.metrics.record_job(kind=job.kind.value, status="succeeded", duration_seconds=dur)
            self.metrics.record_tokens_and_cost(
                kind=job.kind.value, tokens=stats.tokens, cost_usd=stats.cost_usd
            )
            for cls_name in stats.proof_classifications:
                self.metrics.record_proof(cls_name)
            if stats.hallucination_discards > 0:
                self.metrics.record_hallucination_discards(stats.hallucination_discards)
            if stats.citation_verified_rate is not None:
                self.metrics.set_citation_verified_rate(stats.citation_verified_rate)
            return True
        except Exception as exc:
            dur = time.perf_counter() - t0
            safe_err = redact_text(str(exc))
            updated = self.queue.mark_failed(
                job.id,
                safe_err,
                backoff_seconds=self.backoff_seconds,
                now=now,
            )
            self.metrics.record_job(
                kind=job.kind.value,
                status=updated.status.value,
                duration_seconds=dur,
            )
            return True

    def drain_concurrent(self, *, max_jobs: int = 100) -> int:
        """Drain available ready jobs concurrently across `max_workers` threads."""
        processed = 0
        lock = threading.Lock()

        def _worker_loop(idx: int) -> None:
            nonlocal processed
            wid = f"worker-{idx}"
            while not self._stop_event.is_set():
                with lock:
                    if processed >= max_jobs:
                        return
                ran = self.process_one(worker_id=wid)
                if not ran:
                    return
                with lock:
                    processed += 1

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futs = [pool.submit(_worker_loop, i) for i in range(self.max_workers)]
            for fut in futs:
                fut.result()
        return processed

    def run_forever(self, *, poll_interval: float = 1.0) -> None:
        """Poll continuously until `stop()` is called."""
        while not self._stop_event.is_set():
            ran = self.drain_concurrent()
            if ran == 0:
                self._stop_event.wait(poll_interval)
