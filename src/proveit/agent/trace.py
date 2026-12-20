"""Trace persistence and `proveit explain <run-id>` formatter."""

from __future__ import annotations

from pathlib import Path

from proveit.agent.models import AgentRunTrace
from proveit.git.repo import ensure_proveit_gitignore
from proveit.security.redaction import redact_text


class TraceStore:
    """Stores and loads `AgentRunTrace` records as JSON files under `.proveit/traces/`."""

    def __init__(self, traces_dir: Path) -> None:
        self.traces_dir = traces_dir
        ensure_proveit_gitignore(self.traces_dir)
        self.traces_dir.mkdir(parents=True, exist_ok=True)

    def save(self, trace: AgentRunTrace) -> Path:
        """Persist secret-redacted `trace` to `<traces_dir>/<run_id>.json`."""
        out_path = self.traces_dir / f"{trace.run_id}.json"
        out_path.write_text(redact_text(trace.model_dump_json(indent=2)), encoding="utf-8")
        return out_path

    def load(self, run_id_or_prefix: str) -> AgentRunTrace:
        """Load a trace by exact `run_id` or unique prefix."""
        exact = self.traces_dir / f"{run_id_or_prefix}.json"
        if exact.exists():
            return AgentRunTrace.model_validate_json(exact.read_text(encoding="utf-8"))

        matches = sorted(self.traces_dir.glob(f"{run_id_or_prefix}*.json"))
        if not matches:
            raise FileNotFoundError(f"No trace matching {run_id_or_prefix!r} in {self.traces_dir}")
        if len(matches) > 1:
            names = ", ".join(p.stem for p in matches[:5])
            raise ValueError(f"Ambiguous trace prefix {run_id_or_prefix!r}: {names}")
        return AgentRunTrace.model_validate_json(matches[0].read_text(encoding="utf-8"))

    def list_runs(self, limit: int = 20) -> list[str]:
        """Return recent run IDs sorted newest-first."""
        files = sorted(
            self.traces_dir.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return [p.stem for p in files[:limit]]


def format_trace_explain(trace: AgentRunTrace) -> str:
    """Render a human-readable execution trace for `proveit explain <run-id>`."""
    lines = [
        f"Run ID: {trace.run_id}",
        f"Question: {trace.question}",
        f"Commit SHA: {trace.commit_sha}",
        f"Prompt Version: {trace.prompt_version}",
        f"Status: {trace.stop_reason} (partial={trace.partial})",
        (
            f"Totals: steps={len(trace.steps)}, tokens={trace.total_tokens}, "
            f"cost=${trace.total_cost_usd:.6f}, latency={trace.total_latency_ms:.1f}ms"
        ),
    ]
    if trace.searched_for:
        lines.append("Searched For:")
        for item in trace.searched_for:
            lines.append(f"  - {item}")

    lines.append("\nSteps:")
    for step in trace.steps:
        lines.append(
            f"  [Step {step.step}] model={step.model} "
            f"tokens={step.input_tokens}+{step.output_tokens} "
            f"latency={step.latency_ms:.1f}ms"
        )
        for tc in step.tool_calls:
            status = f"ERROR: {tc.error}" if tc.error else "ok"
            lines.append(
                f"    -> tool {tc.tool_name}({tc.arguments}) [{status}, {tc.duration_ms:.1f}ms]"
            )
    return "\n".join(lines)
