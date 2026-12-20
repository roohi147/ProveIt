"""Pydantic models for static analyzer (`ruff`, `mypy`) diagnostics mapped to diffs."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class StaticTool(StrEnum):
    """Supported static analysis tools."""

    RUFF = "ruff"
    MYPY = "mypy"


class StaticDiagnostic(BaseModel):
    """Single deterministic linter/type-checker diagnostic mapped to a repo file and line span."""

    model_config = ConfigDict(frozen=True)

    tool: StaticTool
    code: str
    message: str
    file: str
    start_line: int
    end_line: int
    column: int = 1
    severity: str = "error"
    in_changed_diff: bool = False


class StaticRunResult(BaseModel):
    """Aggregated outcome from running `ruff` and/or `mypy` inside the sandbox."""

    model_config = ConfigDict(frozen=True)

    diagnostics: tuple[StaticDiagnostic, ...] = ()
    mapped_diagnostics: tuple[StaticDiagnostic, ...] = ()
    ruff_executed: bool = False
    mypy_executed: bool = False
    errors: tuple[str, ...] = ()
