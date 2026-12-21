"""Validated `.proveit.yml` configuration model, JSON schema, and line-numbered YAML loader."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from proveit.core.models import EvidenceLevel
from proveit.llm.pricing import load_llm_defaults
from proveit.review.models import DEFAULT_REVIEW_CATEGORIES, ReviewCategory


class UnverifiedPolicy(StrEnum):
    """How inline/summary rendering handles `UNVERIFIED` findings."""

    COLLAPSE = "collapse"
    DROP = "drop"


def _default_fast_model() -> str:
    defaults = load_llm_defaults()
    preset = defaults.providers[defaults.default_provider]
    return preset.default_fast_model


def _default_strong_model() -> str:
    defaults = load_llm_defaults()
    preset = defaults.providers[defaults.default_provider]
    return preset.default_strong_model


class ModelsSettings(BaseModel):
    """Fast vs. strong model names (from `defaults.yml` / `.proveit.yml`, never hardcoded)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fast: str = Field(default_factory=_default_fast_model)
    strong: str = Field(default_factory=_default_strong_model)


class RateLimitSettings(BaseModel):
    """Client-side RPM limit for free-tier API protection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rpm: int | None = Field(default=None, ge=1)


class BudgetSettings(BaseModel):
    """Hard pre-call token/USD/proof limits."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_usd_per_query: float = Field(default=0.25, ge=0.0)
    max_usd_per_pr: float = Field(default=1.0, ge=0.0)
    max_proofs_per_pr: int = Field(default=5, ge=0, le=50)
    per_proof_timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)


class RetrievalSettings(BaseModel):
    """Hybrid search, re-ranking, and graph expansion settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    k_bm25: int = Field(default=30, ge=0)
    k_vector: int = Field(default=30, ge=0)
    rerank_top_n: int = Field(default=30, ge=1)
    graph_expansion: bool = True
    graph_budget: int = Field(default=4, ge=0)
    context_token_budget: int = Field(default=4000, ge=256)


class EmbeddingsSettings(BaseModel):
    """Embedding backend configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = "BAAI/bge-small-en-v1.5"


class SemanticCacheSettings(BaseModel):
    """Semantic Ask cache settings (threshold chosen from eval data)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    threshold: float = Field(default=0.90, ge=0.0, le=1.0)


class CacheSettings(BaseModel):
    """Top-level cache settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    semantic: SemanticCacheSettings = Field(default_factory=SemanticCacheSettings)


class AgentSettings(BaseModel):
    """Ask agent execution caps."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_steps: int = Field(default=8, ge=1, le=30)


class PythonSettings(BaseModel):
    """Repository Python install & test command configuration for sandbox env builds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    install: str | None = None
    test_command: str = "pytest -q"


class SandboxSettings(BaseModel):
    """Docker sandbox limits."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    base_image: str = "python:3.12-slim"
    cpus: float = Field(default=1.0, gt=0.0)
    memory_limit: str = "1g"
    pids_limit: int = Field(default=256, ge=16)
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    auto_detect_gvisor: bool = True


class StaticSettings(BaseModel):
    """Static analyzer (`ruff`, `mypy`) confirmation toggles."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_ruff: bool = True
    run_mypy: bool = True
    confirm_on_diff: bool = True
    confirm_on_call_graph: bool = True


class ProveItConfig(BaseModel):
    """Complete `.proveit.yml` schema with safe local defaults (spec 5.11)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: str = "gemini"
    models: ModelsSettings = Field(default_factory=ModelsSettings)
    pricing: dict[str, dict[str, float]] = Field(default_factory=dict)
    rate_limit: RateLimitSettings = Field(default_factory=RateLimitSettings)
    budget: BudgetSettings = Field(default_factory=BudgetSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    embeddings: EmbeddingsSettings = Field(default_factory=EmbeddingsSettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    min_evidence_level: EvidenceLevel = EvidenceLevel.CONFIRMED
    max_inline_comments: int = Field(default=7, ge=0, le=50)
    categories: tuple[ReviewCategory, ...] = DEFAULT_REVIEW_CATEGORIES
    ignore: tuple[str, ...] = ()
    languages: tuple[str, ...] = ("python", "javascript", "typescript")
    python: PythonSettings = Field(default_factory=PythonSettings)
    sandbox: SandboxSettings = Field(default_factory=SandboxSettings)
    static: StaticSettings = Field(default_factory=StaticSettings)
    unverified: UnverifiedPolicy = UnverifiedPolicy.COLLAPSE
    local_only: bool = False


class ConfigValidationIssue(BaseModel):
    """Single config validation failure with 1-indexed source line number."""

    model_config = ConfigDict(frozen=True)

    line: int
    path: str
    message: str


class ConfigValidationResult(BaseModel):
    """Outcome of parsing and validating a `.proveit.yml` file or text."""

    model_config = ConfigDict(frozen=True)

    valid: bool
    config: ProveItConfig | None = None
    issues: tuple[ConfigValidationIssue, ...] = ()


class _LineTrackingLoader(yaml.SafeLoader):
    """YAML SafeLoader recording 1-indexed line numbers for every dotted key path."""


def _build_line_map(
    node: yaml.Node, prefix: tuple[str | int, ...] = ()
) -> dict[tuple[str | int, ...], int]:
    lines: dict[tuple[str | int, ...], int] = {prefix: node.start_mark.line + 1}
    if isinstance(node, yaml.MappingNode):
        for key_node, val_node in node.value:
            key = str(key_node.value) if isinstance(key_node, yaml.ScalarNode) else str(key_node)
            child_path = (*prefix, key)
            lines[child_path] = key_node.start_mark.line + 1
            lines.update(_build_line_map(val_node, child_path))
    elif isinstance(node, yaml.SequenceNode):
        for idx, item_node in enumerate(node.value):
            child_path = (*prefix, idx)
            lines[child_path] = item_node.start_mark.line + 1
            lines.update(_build_line_map(item_node, child_path))
    return lines


def _lookup_line(line_map: dict[tuple[str | int, ...], int], loc: tuple[str | int, ...]) -> int:
    for end in range(len(loc), -1, -1):
        sub = loc[:end]
        if sub in line_map:
            return line_map[sub]
    return 1


def validate_config_yaml(raw_yaml: str) -> ConfigValidationResult:
    """Parse YAML text into `ProveItConfig` and map any errors to 1-indexed lines."""
    if not raw_yaml.strip():
        return ConfigValidationResult(valid=True, config=ProveItConfig())

    try:
        node = yaml.compose(raw_yaml, Loader=_LineTrackingLoader)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        line_no = int(mark.line) + 1 if mark is not None else 1
        return ConfigValidationResult(
            valid=False,
            issues=(
                ConfigValidationIssue(
                    line=line_no,
                    path="<yaml>",
                    message=str(exc),
                ),
            ),
        )

    if node is None:
        return ConfigValidationResult(valid=True, config=ProveItConfig())

    line_map = _build_line_map(node)
    data: Any = yaml.safe_load(raw_yaml)
    if data is None:
        return ConfigValidationResult(valid=True, config=ProveItConfig())
    if not isinstance(data, dict):
        return ConfigValidationResult(
            valid=False,
            issues=(
                ConfigValidationIssue(
                    line=node.start_mark.line + 1,
                    path="<root>",
                    message="Top-level `.proveit.yml` value must be a YAML mapping.",
                ),
            ),
        )

    try:
        cfg = ProveItConfig.model_validate(data)
        return ConfigValidationResult(valid=True, config=cfg)
    except ValidationError as exc:
        issues: list[ConfigValidationIssue] = []
        for err in exc.errors():
            loc = tuple(err.get("loc", ()))
            line_no = _lookup_line(line_map, loc)
            dotted = ".".join(str(part) for part in loc) if loc else "<root>"
            issues.append(
                ConfigValidationIssue(
                    line=line_no,
                    path=dotted,
                    message=str(err.get("msg", "Invalid configuration value")),
                )
            )
        return ConfigValidationResult(valid=False, issues=tuple(issues))


def load_config_file(path: Path) -> ConfigValidationResult:
    """Load and validate a `.proveit.yml` file from disk."""
    if not path.exists():
        return ConfigValidationResult(
            valid=False,
            issues=(
                ConfigValidationIssue(
                    line=1,
                    path=str(path),
                    message=f"Configuration file not found: {path}",
                ),
            ),
        )
    return validate_config_yaml(path.read_text(encoding="utf-8"))


def config_json_schema() -> dict[str, Any]:
    """Return the JSON Schema dictionary for `.proveit.yml`."""
    schema = ProveItConfig.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["title"] = "ProveIt Configuration (.proveit.yml)"
    return schema
