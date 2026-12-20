"""Pydantic models for hardened Docker sandbox limits, env specs, JUnit reports, and run results."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class SandboxLimits(BaseModel):
    """Resource and timeout limits applied to every sandbox container."""

    model_config = ConfigDict(frozen=True)

    cpus: float = 1.0
    memory_limit: str = "1g"
    pids_limit: int = 256
    timeout_seconds: float = 60.0
    tmpfs_size: str = "256m"
    max_output_bytes: int = 128_000


class SandboxConfig(BaseModel):
    """Hardened Docker sandbox configuration."""

    model_config = ConfigDict(frozen=True)

    base_image: str = "python:3.12-slim"
    runtime: str | None = None
    auto_detect_gvisor: bool = True
    non_root_user: str = "65534:65534"
    limits: SandboxLimits = Field(default_factory=SandboxLimits)


class EnvSpec(BaseModel):
    """Declared environment dependencies built in Step 1 (cached image layer)."""

    model_config = ConfigDict(frozen=True)

    base_image: str = "python:3.12-slim"
    python_version: str = "3.12"
    declared_deps: tuple[str, ...] = ()
    install_command: str | None = None


class JUnitCaseStatus(StrEnum):
    """Outcome of a single JUnit XML test case."""

    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    SKIPPED = "skipped"


class JUnitTestCase(BaseModel):
    """Parsed test case outcome from pytest `--junitxml` output."""

    model_config = ConfigDict(frozen=True)

    classname: str
    name: str
    status: JUnitCaseStatus
    time_seconds: float = 0.0
    failure_type: str | None = None
    message: str = ""
    details: str = ""


class JUnitReport(BaseModel):
    """Aggregated JUnit XML execution report."""

    model_config = ConfigDict(frozen=True)

    total: int
    passed: int
    failed: int
    errors: int
    skipped: int
    duration_seconds: float = 0.0
    cases: tuple[JUnitTestCase, ...] = ()


class SandboxResult(BaseModel):
    """Complete result from running a command or test inside the Docker sandbox."""

    model_config = ConfigDict(frozen=True)

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    oom_killed: bool = False
    duration_seconds: float = 0.0
    runtime_used: str = "runc"
    image_used: str = ""
    junit_report: JUnitReport | None = None
    container_kwargs: dict[str, Any] = Field(default_factory=dict)
