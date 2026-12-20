"""Hardened Docker sandbox runner, two-step env builder, and JUnit XML parser."""

from __future__ import annotations

from proveit.sandbox.env_builder import (
    EnvBuilder,
    build_context_tar,
    collect_declared_deps_from_files,
    compute_env_hash,
    parse_requirements_lines,
    render_sandbox_dockerfile,
    validate_dependency_spec,
)
from proveit.sandbox.junit import JUnitParseError, parse_junit_xml
from proveit.sandbox.models import (
    EnvSpec,
    JUnitCaseStatus,
    JUnitReport,
    JUnitTestCase,
    SandboxConfig,
    SandboxLimits,
    SandboxResult,
)
from proveit.sandbox.runner import (
    DockerSandboxRunner,
    DockerUnavailableError,
    SandboxError,
    build_container_kwargs,
    detect_gvisor_runtime,
    detect_js_test_runner,
)

__all__ = [
    "DockerSandboxRunner",
    "DockerUnavailableError",
    "EnvBuilder",
    "EnvSpec",
    "JUnitCaseStatus",
    "JUnitParseError",
    "JUnitReport",
    "JUnitTestCase",
    "SandboxConfig",
    "SandboxError",
    "SandboxLimits",
    "SandboxResult",
    "build_container_kwargs",
    "build_context_tar",
    "collect_declared_deps_from_files",
    "compute_env_hash",
    "detect_gvisor_runtime",
    "detect_js_test_runner",
    "parse_junit_xml",
    "parse_requirements_lines",
    "render_sandbox_dockerfile",
    "validate_dependency_spec",
]
