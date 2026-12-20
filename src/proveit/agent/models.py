"""Pydantic models for the explicit tool-calling agent loop and run traces."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AgentLimits(BaseModel):
    """Step, token, cost, and wall-clock limits for an agent run."""

    model_config = ConfigDict(frozen=True)

    max_steps: int = 8
    max_tokens: int | None = 24_000
    max_usd: float | None = 0.25
    wall_timeout_seconds: float = 90.0


class ToolCallTrace(BaseModel):
    """Recorded invocation and outcome of a single agent tool call."""

    model_config = ConfigDict(frozen=True)

    step: int
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    output_preview: str = ""
    duration_ms: float = 0.0
    error: str | None = None


class AgentStepTrace(BaseModel):
    """Recorded telemetry for one LLM step inside the agent loop."""

    model_config = ConfigDict(frozen=True)

    step: int
    model: str
    content: str = ""
    tool_calls: tuple[ToolCallTrace, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0


class AgentRunTrace(BaseModel):
    """Full reproducible trace persisted for `proveit explain <run-id>`."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    question: str
    commit_sha: str
    repo_root: str
    started_at: str
    completed_at: str
    prompt_version: str
    steps: tuple[AgentStepTrace, ...] = ()
    final_content: str = ""
    partial: bool = False
    stop_reason: str = "completed"
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    searched_for: tuple[str, ...] = ()
