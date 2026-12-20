"""Versioned Jinja2 prompt template registry (`prompts/<name>.v<N>.j2`)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from pydantic import BaseModel, ConfigDict

_TEMPLATE_RE = re.compile(r"^(?P<name>[a-zA-Z0-9_.-]+)\.v(?P<version>\d+)\.j2$")
_BUNDLED_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "_prompts"


def resolve_prompts_dir(prompts_dir: Path | None = None) -> Path:
    """Resolve `prompts/` in cwd/explicit path, falling back to wheel-bundled `_prompts/`."""
    candidate = Path("prompts") if prompts_dir is None else prompts_dir
    if candidate.exists():
        return candidate
    if prompts_dir in (None, Path("prompts")) and _BUNDLED_PROMPTS_DIR.exists():
        return _BUNDLED_PROMPTS_DIR
    return candidate


class RenderedPrompt(BaseModel):
    """Rendered prompt text paired with its exact template version and hash."""

    model_config = ConfigDict(frozen=True)

    name: str
    version: int
    prompt_version: str
    text: str
    template_hash: str


class PromptRegistry:
    """Loads and renders versioned `.vN.j2` templates with strict variable checking."""

    def __init__(self, prompts_dir: Path | None = None) -> None:
        resolved = resolve_prompts_dir(prompts_dir)
        self.prompts_dir = resolved
        self._env = Environment(
            loader=FileSystemLoader(str(resolved)),
            undefined=StrictUndefined,
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
        )

    def available_versions(self, name: str) -> list[int]:
        """Return sorted available integer versions for template `name`."""
        versions: list[int] = []
        if not self.prompts_dir.exists():
            return versions
        for path in self.prompts_dir.iterdir():
            if not path.is_file():
                continue
            match = _TEMPLATE_RE.match(path.name)
            if match and match.group("name") == name:
                versions.append(int(match.group("version")))
        return sorted(versions)

    def render(
        self,
        name: str,
        *,
        version: int | None = None,
        **context: Any,
    ) -> RenderedPrompt:
        """Render `<name>.v<version>.j2` (defaulting to latest version)."""
        resolved_version = version
        if resolved_version is None:
            versions = self.available_versions(name)
            if not versions:
                raise FileNotFoundError(
                    f"No prompt template found for '{name}' in {self.prompts_dir}"
                )
            resolved_version = versions[-1]

        filename = f"{name}.v{resolved_version}.j2"
        template_path = self.prompts_dir / filename
        if not template_path.exists():
            raise FileNotFoundError(f"Prompt template does not exist: {template_path}")

        raw_source = template_path.read_text(encoding="utf-8")
        template_hash = hashlib.sha256(raw_source.encode("utf-8")).hexdigest()[:16]
        template = self._env.get_template(filename)
        rendered = template.render(**context).strip()
        return RenderedPrompt(
            name=name,
            version=resolved_version,
            prompt_version=f"{name}.v{resolved_version}",
            text=rendered,
            template_hash=template_hash,
        )
