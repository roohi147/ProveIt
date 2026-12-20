"""Explicit tool-calling agent loop, JSON-schema tools, and execution traces."""

from __future__ import annotations

from proveit.agent.loop import AgentLoop
from proveit.agent.models import AgentLimits, AgentRunTrace, AgentStepTrace, ToolCallTrace
from proveit.agent.tools import (
    ExecutionRecord,
    RegisteredTool,
    ToolRegistry,
    ToolRuntimeState,
    build_ask_tool_registry,
    wrap_untrusted_tool_output,
)
from proveit.agent.trace import TraceStore, format_trace_explain

__all__ = [
    "AgentLimits",
    "AgentLoop",
    "AgentRunTrace",
    "AgentStepTrace",
    "ExecutionRecord",
    "RegisteredTool",
    "ToolCallTrace",
    "ToolRegistry",
    "ToolRuntimeState",
    "TraceStore",
    "build_ask_tool_registry",
    "format_trace_explain",
    "wrap_untrusted_tool_output",
]
