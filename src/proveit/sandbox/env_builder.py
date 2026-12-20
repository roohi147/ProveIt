"""Two-step sandbox environment builder (cached dependency layer, offline execution)."""

from __future__ import annotations

import hashlib
import io
import re
import tarfile
from collections.abc import Sequence
from typing import Any, Protocol

from proveit.sandbox.models import EnvSpec

_SAFE_DEP_RE = re.compile(r"^[A-Za-z0-9._\-\[\],=<>!~+@:/ ]+$")


class _ImagesAPI(Protocol):
    def get(self, name: str) -> Any: ...

    def build(self, **kwargs: Any) -> tuple[Any, Any]: ...


class DockerBuildClient(Protocol):
    """Minimal Docker client interface needed for `EnvBuilder`."""

    @property
    def images(self) -> _ImagesAPI: ...


def validate_dependency_spec(dep: str) -> str:
    """Validate a declared Python dependency specifier against shell metacharacters."""
    cleaned = dep.strip()
    if not cleaned or any(bad in cleaned for bad in (";", "&", "|", "$", "`", "\n", "\r")):
        raise ValueError(f"Unsafe dependency specification: {dep!r}")
    if not _SAFE_DEP_RE.match(cleaned):
        raise ValueError(f"Invalid characters in dependency specification: {dep!r}")
    return cleaned


def compute_env_hash(spec: EnvSpec) -> str:
    """Compute deterministic cache tag hash for `EnvSpec`."""
    deps = "\n".join(validate_dependency_spec(d) for d in spec.declared_deps)
    payload = (
        f"base={spec.base_image}\n"
        f"py={spec.python_version}\n"
        f"deps={deps}\n"
        f"cmd={spec.install_command or ''}\n"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def render_sandbox_dockerfile(spec: EnvSpec) -> str:
    """Render a minimal non-root Dockerfile installing only pytest and declared dependencies."""
    lines = [
        f"FROM {spec.base_image}",
        "ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1",
        "RUN groupadd --gid 10001 proveit && "
        "useradd --uid 10001 --gid 10001 --create-home --shell /bin/sh proveit",
        "RUN pip install --no-cache-dir pytest",
    ]
    if spec.declared_deps:
        lines.append("COPY requirements.proveit.txt /tmp/requirements.proveit.txt")
        lines.append(
            "RUN pip install --no-cache-dir -r /tmp/requirements.proveit.txt "
            "&& rm -f /tmp/requirements.proveit.txt"
        )
    if spec.install_command:
        lines.append(f"RUN {spec.install_command}")
    lines.extend(
        [
            "WORKDIR /repo",
            "USER 10001:10001",
        ]
    )
    return "\n".join(lines) + "\n"


def build_context_tar(spec: EnvSpec) -> bytes:
    """Create an in-memory tar build context containing Dockerfile and declared requirements."""
    dockerfile = render_sandbox_dockerfile(spec).encode("utf-8")
    deps_text = "\n".join(validate_dependency_spec(d) for d in spec.declared_deps)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        df_info = tarfile.TarInfo(name="Dockerfile")
        df_info.size = len(dockerfile)
        tf.addfile(df_info, io.BytesIO(dockerfile))

        if spec.declared_deps:
            req_bytes = (deps_text + "\n").encode("utf-8")
            req_info = tarfile.TarInfo(name="requirements.proveit.txt")
            req_info.size = len(req_bytes)
            tf.addfile(req_info, io.BytesIO(req_bytes))
    return buf.getvalue()


class EnvBuilder:
    """Builds and caches sandbox Docker images with declared dependencies only."""

    def __init__(self, image_prefix: str = "proveit-sandbox") -> None:
        self.image_prefix = image_prefix

    def image_tag(self, spec: EnvSpec) -> str:
        """Return deterministic image tag `proveit-sandbox:<hash16>`."""
        return f"{self.image_prefix}:{compute_env_hash(spec)}"

    def ensure_image(
        self,
        spec: EnvSpec,
        docker_client: DockerBuildClient,
        *,
        rebuild: bool = False,
    ) -> str:
        """Return cached image tag or build it in Step 1 (network allowed only here)."""
        tag = self.image_tag(spec)
        if not rebuild:
            try:
                docker_client.images.get(tag)
                return tag
            except Exception:
                pass

        context_bytes = build_context_tar(spec)
        docker_client.images.build(
            fileobj=io.BytesIO(context_bytes),
            custom_context=True,
            tag=tag,
            rm=True,
            pull=False,
        )
        return tag


def parse_requirements_lines(requirements_text: str) -> tuple[str, ...]:
    """Extract clean dependency lines from a `requirements.txt`-style string."""
    deps: list[str] = []
    for raw in requirements_text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith(("-r", "--", "-e", "git+", "http://", "https://")):
            continue
        deps.append(validate_dependency_spec(line))
    return tuple(deps)


def collect_declared_deps_from_files(files: Sequence[tuple[str, str]]) -> tuple[str, ...]:
    """Extract declared dependencies safely from `requirements*.txt` content."""
    collected: list[str] = []
    for path, content in files:
        if path.endswith(".txt") and "requirements" in path.lower():
            collected.extend(parse_requirements_lines(content))
    return tuple(dict.fromkeys(collected))
