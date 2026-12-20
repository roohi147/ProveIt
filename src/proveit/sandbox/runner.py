"""Hardened Docker sandbox runner with gVisor detection, resource caps, and timeout kills."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import stat
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Protocol, cast

from proveit.sandbox.junit import JUnitParseError, parse_junit_xml
from proveit.sandbox.models import JUnitReport, SandboxConfig, SandboxResult

_JUNIT_START = "===PROVEIT_JUNIT_START==="
_JUNIT_END = "===PROVEIT_JUNIT_END==="


class SandboxError(RuntimeError):
    """Raised when sandbox execution fails before running the target command."""


class DockerUnavailableError(SandboxError):
    """Raised when Docker is not installed or the Docker daemon cannot be reached."""


class _ContainerLike(Protocol):
    def wait(self, *, timeout: float | None = None) -> dict[str, Any]: ...

    def logs(self, *, stdout: bool = True, stderr: bool = True) -> bytes: ...

    def kill(self) -> None: ...

    def reload(self) -> None: ...

    def remove(self, *, force: bool = False) -> None: ...

    @property
    def attrs(self) -> dict[str, Any]: ...


class _ContainersAPI(Protocol):
    def run(
        self, image: str, command: list[str] | str | None = None, **kwargs: Any
    ) -> _ContainerLike: ...


class DockerRunnerClient(Protocol):
    """Minimal Docker SDK protocol required by `DockerSandboxRunner`."""

    def info(self) -> dict[str, Any]: ...

    @property
    def containers(self) -> _ContainersAPI: ...


def detect_gvisor_runtime(docker_client: DockerRunnerClient) -> str | None:
    """Return `'runsc'` when gVisor runtime is registered in Docker, else None (`runc`)."""
    try:
        info = docker_client.info()
    except Exception:
        return None
    runtimes = info.get("Runtimes") or {}
    if isinstance(runtimes, Mapping) and "runsc" in runtimes:
        return "runsc"
    return None


def build_container_kwargs(
    *,
    repo_dir: Path,
    config: SandboxConfig,
    extra_dir: Path | None = None,
    runtime: str | None = None,
) -> dict[str, Any]:
    """Build hardened `docker.containers.run` keyword arguments."""
    limits = config.limits
    volumes: dict[str, dict[str, str]] = {
        str(repo_dir.resolve()): {"bind": "/repo", "mode": "ro"},
    }
    if extra_dir is not None:
        volumes[str(extra_dir.resolve())] = {"bind": "/extra", "mode": "ro"}

    kwargs: dict[str, Any] = {
        "detach": True,
        "network_disabled": True,
        "user": config.non_root_user,
        "read_only": True,
        "cap_drop": ["ALL"],
        "security_opt": ["no-new-privileges:true"],
        "pids_limit": limits.pids_limit,
        "nano_cpus": int(limits.cpus * 1_000_000_000),
        "mem_limit": limits.memory_limit,
        "memswap_limit": limits.memory_limit,
        "working_dir": "/repo",
        "volumes": volumes,
        "tmpfs": {
            "/tmp": f"rw,noexec,nosuid,nodev,size={limits.tmpfs_size}",
        },
        "environment": {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
            "PYTEST_ADDOPTS": "-o cache_dir=/tmp/pytest_cache",
            "PYTHONPATH": "/repo:/repo/src:/extra",
        },
    }
    if runtime:
        kwargs["runtime"] = runtime
    return kwargs


def _make_tree_readable(root: Path) -> None:
    """Ensure mounted directories (`0755`) and files (`0644`/`0755`) are readable by uid 65534."""
    if os.name == "nt":
        return
    os.chmod(root, 0o755)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dp = Path(dirpath)
        os.chmod(dp, 0o755)
        for dname in dirnames:
            sub = dp / dname
            if not sub.is_symlink():
                os.chmod(sub, 0o755)
        for fname in filenames:
            fpath = dp / fname
            if not fpath.is_symlink():
                cur = fpath.stat().st_mode
                os.chmod(fpath, 0o755 if (cur & stat.S_IXUSR) else 0o644)


def _is_tree_world_readable(repo_dir: Path) -> bool:
    """Return True on POSIX when uid 65534 (`nobody`) can traverse dirs and read files."""
    if os.name == "nt":
        return True
    try:
        root_mode = os.stat(repo_dir).st_mode
        if (root_mode & 0o005) != 0o005:
            return False
        for dirpath, dirnames, filenames in os.walk(repo_dir, followlinks=False):
            if ".git" in dirnames:
                dirnames.remove(".git")
            dp = Path(dirpath)
            if (os.stat(dp).st_mode & 0o005) != 0o005:
                return False
            for dname in dirnames:
                sub = dp / dname
                if not sub.is_symlink() and (os.stat(sub).st_mode & 0o005) != 0o005:
                    return False
            for fname in filenames:
                fpath = dp / fname
                if not fpath.is_symlink() and (os.stat(fpath).st_mode & 0o004) != 0o004:
                    return False
    except OSError:
        return False
    return True


def _prepare_readable_repo_mount(repo_dir: Path) -> tuple[Path, Path | None]:
    """Return a container-readable `(mount_path, staging_root)` without mutating `repo_dir`."""
    if _is_tree_world_readable(repo_dir):
        return repo_dir, None
    staging_root = Path(tempfile.mkdtemp(prefix="proveit-repo-"))
    staged_repo = staging_root / "repo"
    shutil.copytree(
        repo_dir,
        staged_repo,
        symlinks=False,
        ignore=shutil.ignore_patterns(".git"),
    )
    os.chmod(staging_root, 0o755)
    _make_tree_readable(staged_repo)
    return staged_repo, staging_root


def _write_extra_files(extra_files: Mapping[str, str]) -> Path:
    tmp_dir = Path(tempfile.mkdtemp(prefix="proveit-sbx-"))
    for rel_path, content in extra_files.items():
        clean = rel_path.replace("\\", "/").lstrip("/")
        if ".." in clean.split("/"):
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise SandboxError(f"Unsafe extra file path: {rel_path!r}")
        target = tmp_dir / clean
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _make_tree_readable(tmp_dir)
    return tmp_dir


def _extract_junit_block(stdout_text: str) -> tuple[str, JUnitReport | None]:
    start_idx = stdout_text.find(_JUNIT_START)
    end_idx = stdout_text.find(_JUNIT_END)
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        return stdout_text, None

    xml_body = stdout_text[start_idx + len(_JUNIT_START) : end_idx].strip()
    cleaned_stdout = (stdout_text[:start_idx] + stdout_text[end_idx + len(_JUNIT_END) :]).strip()
    if not xml_body:
        return cleaned_stdout, None
    try:
        report = parse_junit_xml(xml_body)
    except JUnitParseError:
        report = None
    return cleaned_stdout, report


class DockerSandboxRunner:
    """Executes repository commands, pytest suites, and Python snippets in hardened Docker."""

    def __init__(
        self,
        *,
        config: SandboxConfig | None = None,
        docker_client: DockerRunnerClient | None = None,
    ) -> None:
        self.config = config or SandboxConfig()
        self._client = docker_client

    def _get_client(self) -> DockerRunnerClient:
        if self._client is None:
            try:
                docker_client_mod = importlib.import_module("docker.client")
                from_env = docker_client_mod.from_env
                client = from_env()
                if hasattr(client, "ping"):
                    client.ping()
                self._client = cast("DockerRunnerClient", client)
            except Exception as exc:
                raise DockerUnavailableError(
                    f"Docker daemon unreachable or not installed: {exc}"
                ) from exc
        return self._client

    def _resolve_runtime(self, client: DockerRunnerClient) -> str | None:
        if self.config.runtime:
            return self.config.runtime
        if self.config.auto_detect_gvisor:
            return detect_gvisor_runtime(client)
        return None

    def run_command(
        self,
        repo_dir: Path,
        command: Sequence[str],
        *,
        image: str | None = None,
        extra_files: Mapping[str, str] | None = None,
        emit_junit_path: str | None = None,
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        """Run `command` inside a hardened container with `repo_dir` mounted read-only."""
        if not repo_dir.exists():
            raise SandboxError(f"Repository directory does not exist: {repo_dir}")

        client = self._get_client()
        runtime = self._resolve_runtime(client)
        target_image = image or self.config.base_image
        timeout = (
            timeout_seconds if timeout_seconds is not None else self.config.limits.timeout_seconds
        )
        max_out = self.config.limits.max_output_bytes

        extra_dir = _write_extra_files(extra_files) if extra_files else None
        mount_repo_dir, staging_root = _prepare_readable_repo_mount(repo_dir)
        container: _ContainerLike | None = None
        t0 = time.perf_counter()
        timed_out = False
        exit_code = -1
        oom_killed = False
        raw_stdout = b""
        raw_stderr = b""
        kwargs: dict[str, Any] = {}

        try:
            kwargs = build_container_kwargs(
                repo_dir=mount_repo_dir,
                config=self.config,
                extra_dir=extra_dir,
                runtime=runtime,
            )
            if emit_junit_path:
                wrapped_cmd = [
                    "python",
                    "-c",
                    (
                        "import pathlib, subprocess, sys; "
                        f"p = subprocess.run({list(command)!r}); "
                        f"jp = pathlib.Path({emit_junit_path!r}); "
                        f"print({_JUNIT_START!r}); "
                        "print(jp.read_text(encoding='utf-8', errors='replace') "
                        "if jp.exists() else ''); "
                        f"print({_JUNIT_END!r}); "
                        "sys.exit(p.returncode)"
                    ),
                ]
            else:
                wrapped_cmd = list(command)

            container = client.containers.run(target_image, wrapped_cmd, **kwargs)
            try:
                wait_res = container.wait(timeout=timeout)
                exit_code = int(wait_res.get("StatusCode", -1))
            except Exception:
                timed_out = True
                with suppress(Exception):
                    container.kill()
                with suppress(Exception):
                    wait_res = container.wait(timeout=5)
                    exit_code = int(wait_res.get("StatusCode", 137))

            with suppress(Exception):
                container.reload()
                state = container.attrs.get("State") or {}
                oom_killed = bool(state.get("OOMKilled", False))

            with suppress(Exception):
                raw_stdout = container.logs(stdout=True, stderr=False)[:max_out]
            with suppress(Exception):
                raw_stderr = container.logs(stdout=False, stderr=True)[:max_out]
        finally:
            if container is not None:
                with suppress(Exception):
                    container.remove(force=True)
            if extra_dir is not None:
                shutil.rmtree(extra_dir, ignore_errors=True)
            if staging_root is not None:
                shutil.rmtree(staging_root, ignore_errors=True)

        duration = round(time.perf_counter() - t0, 4)
        stdout_text = raw_stdout.decode("utf-8", errors="replace")
        stderr_text = raw_stderr.decode("utf-8", errors="replace")

        junit_report: JUnitReport | None = None
        if emit_junit_path:
            stdout_text, junit_report = _extract_junit_block(stdout_text)

        return SandboxResult(
            exit_code=exit_code,
            stdout=stdout_text,
            stderr=stderr_text,
            timed_out=timed_out,
            oom_killed=oom_killed,
            duration_seconds=duration,
            runtime_used=runtime or "runc",
            image_used=target_image,
            junit_report=junit_report,
            container_kwargs=kwargs,
        )

    def run_pytest(
        self,
        repo_dir: Path,
        *,
        test_files: Mapping[str, str] | None = None,
        pytest_args: Sequence[str] = (),
        image: str | None = None,
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        """Run pytest inside the sandbox with JUnit XML collection."""
        junit_path = "/tmp/proveit-junit.xml"
        extra_paths = [f"/extra/{name.lstrip('/')}" for name in (test_files or {})]
        cmd = [
            "pytest",
            f"--junitxml={junit_path}",
            "-q",
            *pytest_args,
            *extra_paths,
        ]
        return self.run_command(
            repo_dir,
            cmd,
            image=image,
            extra_files=test_files,
            emit_junit_path=junit_path,
            timeout_seconds=timeout_seconds,
        )

    def run_python_snippet(
        self,
        repo_dir: Path,
        snippet: str,
        *,
        image: str | None = None,
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        """Execute a read-only Python verification snippet against `repo_dir` in the sandbox."""
        return self.run_command(
            repo_dir,
            ["python", "/extra/_proveit_check.py"],
            image=image,
            extra_files={"_proveit_check.py": snippet},
            timeout_seconds=timeout_seconds,
        )

    def run_js_test(
        self,
        repo_dir: Path,
        *,
        test_files: Mapping[str, str] | None = None,
        runner: str = "auto",
        runner_args: Sequence[str] = (),
        image: str | None = None,
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        """Run `vitest` or `jest` inside the hardened sandbox with JUnit XML output."""
        selected = detect_js_test_runner(repo_dir) if runner == "auto" else runner.strip().lower()
        junit_path = "/tmp/proveit-junit.xml"
        extra_paths = [f"/extra/{name.lstrip('/')}" for name in (test_files or {})]

        if selected == "jest":
            cmd = [
                "npx",
                "--no-install",
                "jest",
                "--runInBand",
                "--reporters=jest-junit",
                *runner_args,
                *extra_paths,
            ]
        else:
            cmd = [
                "npx",
                "--no-install",
                "vitest",
                "run",
                "--reporter=junit",
                f"--outputFile={junit_path}",
                *runner_args,
                *extra_paths,
            ]
        return self.run_command(
            repo_dir,
            cmd,
            image=image,
            extra_files=test_files,
            emit_junit_path=junit_path,
            timeout_seconds=timeout_seconds,
        )


def detect_js_test_runner(repo_dir: Path) -> str:
    """Detect `vitest` or `jest` from repository `package.json`, defaulting to `vitest`."""
    pkg_json = repo_dir / "package.json"
    if not pkg_json.exists():
        return "vitest"
    try:
        data = json.loads(pkg_json.read_text(encoding="utf-8"))
    except Exception:
        return "vitest"
    if not isinstance(data, dict):
        return "vitest"

    deps: dict[str, object] = {}
    for sec in ("devDependencies", "dependencies"):
        sub = data.get(sec)
        if isinstance(sub, dict):
            deps.update(sub)
    scripts = data.get("scripts")
    test_script = str(scripts.get("test") or "").lower() if isinstance(scripts, dict) else ""

    if "vitest" in deps or "vitest" in test_script:
        return "vitest"
    if "jest" in deps or "jest" in test_script:
        return "jest"
    return "vitest"
