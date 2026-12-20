"""Prometheus metrics collector for ProveIt App mode (works with or without prometheus_client)."""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any


class AppMetrics:
    """Thread-safe Prometheus metrics for App jobs, latency, tokens, cost, proofs, & quality."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[tuple[str, str], int] = defaultdict(int)
        self._job_duration_sum: float = 0.0
        self._job_duration_count: int = 0
        self._tokens: dict[str, int] = defaultdict(int)
        self._cost_usd: float = 0.0
        self._proofs: dict[str, int] = defaultdict(int)
        self._hallucination_discards: int = 0
        self._citation_verified_rate: float = 1.0
        self._webhook_rejections: dict[str, int] = defaultdict(int)

        # Optional native prometheus_client bridge if installed.
        self._prom_mod: Any = None
        try:
            import importlib

            self._prom_mod = importlib.import_module("prometheus_client")
        except ImportError:
            self._prom_mod = None

    def record_job(self, *, kind: str, status: str, duration_seconds: float) -> None:
        """Record completed/failed/dead-lettered job count and duration."""
        with self._lock:
            self._jobs[(kind, status)] += 1
            self._job_duration_sum += max(0.0, duration_seconds)
            self._job_duration_count += 1

    def record_tokens_and_cost(self, *, kind: str, tokens: int, cost_usd: float) -> None:
        """Increment token and USD counters."""
        with self._lock:
            self._tokens[kind] += max(0, tokens)
            self._cost_usd += max(0.0, cost_usd)

    def record_proof(self, classification: str, count: int = 1) -> None:
        """Record differential proof outcomes by classification."""
        with self._lock:
            self._proofs[classification] += max(0, count)

    def record_hallucination_discards(self, count: int) -> None:
        """Increment discarded hallucinated findings counter."""
        with self._lock:
            self._hallucination_discards += max(0, count)

    def set_citation_verified_rate(self, rate: float) -> None:
        """Update latest Ask citation-verified gauge in `[0.0, 1.0]`."""
        with self._lock:
            self._citation_verified_rate = max(0.0, min(1.0, float(rate)))

    def record_webhook_rejection(self, reason: str) -> None:
        """Count rejected webhook deliveries (`invalid_signature`, `replay`, etc.)."""
        with self._lock:
            self._webhook_rejections[reason] += 1

    def render_prometheus(self) -> tuple[bytes, str]:
        """Render Prometheus text exposition v0.0.4 bytes and content-type."""
        lines: list[str] = []
        with self._lock:
            lines.extend(
                [
                    "# HELP proveit_jobs_total Total ProveIt App jobs by kind and status.",
                    "# TYPE proveit_jobs_total counter",
                ]
            )
            for (kind, status), val in sorted(self._jobs.items()):
                lines.append(f'proveit_jobs_total{{kind="{kind}",status="{status}"}} {val}')

            lines.extend(
                [
                    "# HELP proveit_job_duration_seconds Job execution latency summary.",
                    "# TYPE proveit_job_duration_seconds summary",
                    f"proveit_job_duration_seconds_sum {self._job_duration_sum:.6f}",
                    f"proveit_job_duration_seconds_count {self._job_duration_count}",
                    "# HELP proveit_tokens_total Total LLM tokens processed by job kind.",
                    "# TYPE proveit_tokens_total counter",
                ]
            )
            for kind, tok in sorted(self._tokens.items()):
                lines.append(f'proveit_tokens_total{{kind="{kind}"}} {tok}')

            lines.extend(
                [
                    "# HELP proveit_cost_usd_total Cumulative estimated LLM USD cost.",
                    "# TYPE proveit_cost_usd_total counter",
                    f"proveit_cost_usd_total {self._cost_usd:.6f}",
                    "# HELP proveit_proofs_total Proof results by classification.",
                    "# TYPE proveit_proofs_total counter",
                ]
            )
            for cls_name, cnt in sorted(self._proofs.items()):
                lines.append(f'proveit_proofs_total{{classification="{cls_name}"}} {cnt}')

            lines.extend(
                [
                    "# HELP proveit_hallucination_discards_total Discarded fabricated findings.",
                    "# TYPE proveit_hallucination_discards_total counter",
                    f"proveit_hallucination_discards_total {self._hallucination_discards}",
                    "# HELP proveit_citation_verified_rate Latest Ask claim verification ratio.",
                    "# TYPE proveit_citation_verified_rate gauge",
                    f"proveit_citation_verified_rate {self._citation_verified_rate:.6f}",
                    "# HELP proveit_webhook_rejections_total Rejected webhooks by reason.",
                    "# TYPE proveit_webhook_rejections_total counter",
                ]
            )
            for reason, cnt in sorted(self._webhook_rejections.items()):
                lines.append(f'proveit_webhook_rejections_total{{reason="{reason}"}} {cnt}')

        content_type = "text/plain; version=0.0.4; charset=utf-8"
        return ("\n".join(lines) + "\n").encode("utf-8"), content_type
