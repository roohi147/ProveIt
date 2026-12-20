"""Explicit tool-calling agent loop with step, token, USD, and wall-clock limits."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime

from proveit.agent.models import AgentLimits, AgentRunTrace, AgentStepTrace, ToolCallTrace
from proveit.agent.tools import ToolRegistry
from proveit.agent.trace import TraceStore
from proveit.llm.client import LLMClient
from proveit.llm.models import BudgetExceededError, ChatMessage, LLMRequest, MessageRole


class AgentLoop:
    """Deterministic tool-calling loop: plan -> call tools -> observe -> answer."""

    def __init__(
        self,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        *,
        limits: AgentLimits | None = None,
        trace_store: TraceStore | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.limits = limits or AgentLimits()
        self.trace_store = trace_store
        self._clock = clock

    def run(
        self,
        *,
        question: str,
        commit_sha: str,
        repo_root: str,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        prompt_version: str = "unversioned",
        json_schema: dict[str, object] | None = None,
        json_schema_name: str = "ask_response",
    ) -> AgentRunTrace:
        """Execute up to `limits.max_steps` turns and return an `AgentRunTrace`."""
        target_model = model or self.llm_client.strong_model
        run_id = f"{datetime.now(tz=UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
        started_at = datetime.now(tz=UTC).isoformat()
        t_start = self._clock()

        messages: list[ChatMessage] = [
            ChatMessage(role=MessageRole.SYSTEM, content=system_prompt),
            ChatMessage(role=MessageRole.USER, content=user_prompt),
        ]
        steps: list[AgentStepTrace] = []
        total_tokens = 0
        total_cost = 0.0
        final_content = ""
        partial = False
        stop_reason = "completed"

        for step_num in range(1, self.limits.max_steps + 1):
            elapsed = self._clock() - t_start
            if elapsed >= self.limits.wall_timeout_seconds:
                partial = True
                stop_reason = "wall_timeout"
                break
            if self.limits.max_tokens is not None and total_tokens >= self.limits.max_tokens:
                partial = True
                stop_reason = "token_budget_exhausted"
                break
            if self.limits.max_usd is not None and total_cost >= self.limits.max_usd:
                partial = True
                stop_reason = "usd_budget_exhausted"
                break

            req = LLMRequest(
                model=target_model,
                messages=tuple(messages),
                tools=self.tool_registry.specs,
                json_schema=json_schema,
                json_schema_name=json_schema_name,
                temperature=0.0,
                max_output_tokens=1400,
                prompt_version=prompt_version,
            )
            try:
                resp = self.llm_client.complete(req)
            except BudgetExceededError:
                partial = True
                stop_reason = "client_budget_exhausted"
                break

            total_tokens += resp.usage.total_tokens
            total_cost = round(total_cost + resp.cost_usd, 8)

            if not resp.tool_calls:
                steps.append(
                    AgentStepTrace(
                        step=step_num,
                        model=resp.model,
                        content=resp.content,
                        input_tokens=resp.usage.input_tokens,
                        output_tokens=resp.usage.output_tokens,
                        cost_usd=resp.cost_usd,
                        latency_ms=resp.latency_ms,
                    )
                )
                final_content = resp.content
                stop_reason = "completed"
                break

            messages.append(
                ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content=resp.content,
                    tool_calls=resp.tool_calls,
                )
            )
            tc_traces: list[ToolCallTrace] = []
            for tc in resp.tool_calls:
                t_tool = self._clock()
                wrapped_out, err = self.tool_registry.execute(tc)
                tool_ms = (self._clock() - t_tool) * 1000.0
                tc_traces.append(
                    ToolCallTrace(
                        step=step_num,
                        tool_name=tc.name,
                        arguments=tc.arguments,
                        output_preview=wrapped_out[:300],
                        duration_ms=round(tool_ms, 2),
                        error=err,
                    )
                )
                messages.append(
                    ChatMessage(
                        role=MessageRole.TOOL,
                        tool_call_id=tc.id,
                        name=tc.name,
                        content=wrapped_out,
                    )
                )

            steps.append(
                AgentStepTrace(
                    step=step_num,
                    model=resp.model,
                    content=resp.content,
                    tool_calls=tuple(tc_traces),
                    input_tokens=resp.usage.input_tokens,
                    output_tokens=resp.usage.output_tokens,
                    cost_usd=resp.cost_usd,
                    latency_ms=resp.latency_ms,
                )
            )
        else:
            partial = True
            stop_reason = "max_steps_reached"

        # Synthesize a partial answer if step/budget limits stopped the loop early.
        if partial and not final_content and steps:
            final_content = _try_partial_synthesis(
                self.llm_client,
                messages,
                target_model,
                prompt_version,
                json_schema,
                json_schema_name,
            )

        total_ms = round((self._clock() - t_start) * 1000.0, 2)
        trace = AgentRunTrace(
            run_id=run_id,
            question=question,
            commit_sha=commit_sha,
            repo_root=repo_root,
            started_at=started_at,
            completed_at=datetime.now(tz=UTC).isoformat(),
            prompt_version=prompt_version,
            steps=tuple(steps),
            final_content=final_content,
            partial=partial,
            stop_reason=stop_reason,
            total_tokens=total_tokens,
            total_cost_usd=total_cost,
            total_latency_ms=total_ms,
            searched_for=tuple(dict.fromkeys(self.tool_registry.state.searched_for)),
        )
        if self.trace_store is not None:
            self.trace_store.save(trace)
        return trace


def _try_partial_synthesis(
    client: LLMClient,
    messages: list[ChatMessage],
    model: str,
    prompt_version: str,
    json_schema: dict[str, object] | None,
    json_schema_name: str,
) -> str:
    """Attempt one best-effort final synthesis without tools when limits are hit."""
    summary_msg = ChatMessage(
        role=MessageRole.USER,
        content=(
            "Step/budget limit reached. Summarize what you verified so far based ONLY on the "
            "observations above, or abstain if evidence is insufficient."
        ),
    )
    req = LLMRequest(
        model=model,
        messages=(*messages, summary_msg),
        tools=(),
        json_schema=json_schema,
        json_schema_name=json_schema_name,
        temperature=0.0,
        max_output_tokens=800,
        prompt_version=f"{prompt_version}:partial",
    )
    try:
        return client.complete(req).content
    except Exception:
        return json.dumps(
            {
                "answer_markdown": (
                    "Partial answer: execution reached step/budget limits before final synthesis."
                ),
                "claims": [],
                "abstained": True,
                "confidence": 0.0,
            }
        )
