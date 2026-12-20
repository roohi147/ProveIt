"""Unit tests for sandbox hardening kwargs, gVisor detection, EnvBuilder, JUnit XML, and runner."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from typing import Any

import pytest

from proveit.sandbox import (
    DockerSandboxRunner,
    EnvBuilder,
    EnvSpec,
    JUnitCaseStatus,
    JUnitParseError,
    SandboxConfig,
    SandboxError,
    SandboxLimits,
    build_container_kwargs,
    build_context_tar,
    collect_declared_deps_from_files,
    compute_env_hash,
    detect_gvisor_runtime,
    parse_junit_xml,
    render_sandbox_dockerfile,
    validate_dependency_spec,
)


def test_junit_xml_parsing_and_xxe_rejection() -> None:
    xml_data = """<?xml version="1.0" encoding="utf-8"?>
    <testsuites>
      <testsuite name="pytest" tests="4" time="0.42">
        <testcase classname="test_mod" name="test_ok" time="0.01"/>
        <testcase classname="test_mod" name="test_fail" time="0.02">
          <failure type="AssertionError" message="assert 1 == 2">
            AssertionError: assert 1 == 2
          </failure>
        </testcase>
        <testcase classname="test_mod" name="test_err" time="0.03">
          <error message="collection failed">ModuleNotFoundError: No module named 'foo'</error>
        </testcase>
        <testcase classname="test_mod" name="test_skip" time="0.0">
          <skipped message="not applicable"/>
        </testcase>
      </testsuite>
    </testsuites>
    """
    report = parse_junit_xml(xml_data)
    assert report.total == 4
    assert report.passed == 1
    assert report.failed == 1
    assert report.errors == 1
    assert report.skipped == 1
    assert report.duration_seconds == pytest.approx(0.42)
    assert report.cases[0].status == JUnitCaseStatus.PASSED
    assert report.cases[1].failure_type == "AssertionError"
    assert report.cases[2].status == JUnitCaseStatus.ERROR
    assert report.cases[2].failure_type == "ModuleNotFoundError"
    assert report.cases[3].status == JUnitCaseStatus.SKIPPED

    with pytest.raises(JUnitParseError, match="DOCTYPE"):
        parse_junit_xml('<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><testsuite/>')
    with pytest.raises(JUnitParseError, match="Empty"):
        parse_junit_xml("   ")
    with pytest.raises(JUnitParseError, match="Malformed"):
        parse_junit_xml("<testsuite>")


def test_env_builder_validation_tar_and_caching() -> None:
    assert validate_dependency_spec("pydantic>=2.7,<3") == "pydantic>=2.7,<3"
    with pytest.raises(ValueError, match="Unsafe"):
        validate_dependency_spec("pytest; curl evil.example")

    deps = collect_declared_deps_from_files(
        [
            ("requirements.txt", "# comment\nhttpx>=0.27 # inline\n-r base.txt\n"),
            ("README.md", "ignored"),
        ]
    )
    assert deps == ("httpx>=0.27",)

    spec = EnvSpec(declared_deps=deps)
    df = render_sandbox_dockerfile(spec)
    assert "USER 10001:10001" in df
    assert "requirements.proveit.txt" in df

    tar_bytes = build_context_tar(spec)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r") as tf:
        assert set(tf.getnames()) == {"Dockerfile", "requirements.proveit.txt"}

    class _FakeImages:
        def __init__(self) -> None:
            self.existing: set[str] = set()
            self.built: list[str] = []

        def get(self, name: str) -> object:
            if name not in self.existing:
                raise KeyError(name)
            return {"id": name}

        def build(self, **kwargs: Any) -> tuple[object, list[object]]:
            tag = str(kwargs["tag"])
            self.existing.add(tag)
            self.built.append(tag)
            return {"id": tag}, []

    class _FakeBuildClient:
        def __init__(self) -> None:
            self.images = _FakeImages()

    client = _FakeBuildClient()
    builder = EnvBuilder()
    tag1 = builder.ensure_image(spec, client)
    tag2 = builder.ensure_image(spec, client)
    assert tag1 == tag2 == f"proveit-sandbox:{compute_env_hash(spec)}"
    assert client.images.built == [tag1]


def test_container_hardening_kwargs_and_gvisor_detection(tmp_path: Path) -> None:
    cfg = SandboxConfig(
        limits=SandboxLimits(cpus=1.0, memory_limit="1g", pids_limit=256, timeout_seconds=30.0)
    )
    kwargs = build_container_kwargs(repo_dir=tmp_path, config=cfg, runtime="runsc")

    assert kwargs["network_disabled"] is True
    assert kwargs["read_only"] is True
    assert kwargs["cap_drop"] == ["ALL"]
    assert kwargs["security_opt"] == ["no-new-privileges:true"]
    assert kwargs["pids_limit"] == 256
    assert kwargs["mem_limit"] == "1g"
    assert kwargs["memswap_limit"] == "1g"
    assert kwargs["user"] == "65534:65534"
    assert kwargs["runtime"] == "runsc"
    assert kwargs["volumes"][str(tmp_path.resolve())]["mode"] == "ro"
    assert "/var/run/docker.sock" not in str(kwargs["volumes"])
    assert "GEMINI_API_KEY" not in kwargs["environment"]

    class _FakeInfoClient:
        def __init__(self, runtimes: dict[str, object]) -> None:
            self._runtimes = runtimes

        def info(self) -> dict[str, Any]:
            return {"Runtimes": self._runtimes}

        @property
        def containers(self) -> Any:
            return None

    assert detect_gvisor_runtime(_FakeInfoClient({"runc": {}, "runsc": {}})) == "runsc"
    assert detect_gvisor_runtime(_FakeInfoClient({"runc": {}})) is None


def test_runner_timeout_oom_junit_and_snippet_mocked(tmp_path: Path) -> None:
    class _FakeContainer:
        def __init__(
            self,
            *,
            exit_code: int = 0,
            stdout: bytes = b"",
            stderr: bytes = b"",
            timeout_on_wait: bool = False,
            oom_killed: bool = False,
        ) -> None:
            self._exit_code = exit_code
            self._stdout = stdout
            self._stderr = stderr
            self._timeout_on_wait = timeout_on_wait
            self.killed = False
            self.removed = False
            self.attrs: dict[str, Any] = {"State": {"OOMKilled": oom_killed}}

        def wait(self, *, timeout: float | None = None) -> dict[str, Any]:
            if self._timeout_on_wait and not self.killed:
                raise TimeoutError("container timed out")
            return {"StatusCode": 137 if self.killed else self._exit_code}

        def logs(self, *, stdout: bool = True, stderr: bool = True) -> bytes:
            return self._stdout if stdout else self._stderr

        def kill(self) -> None:
            self.killed = True

        def reload(self) -> None:
            return None

        def remove(self, *, force: bool = False) -> None:
            self.removed = True

    class _FakeContainers:
        def __init__(self, next_container: _FakeContainer) -> None:
            self.next_container = next_container
            self.last_cmd: list[str] | str | None = None

        def run(
            self, image: str, command: list[str] | str | None = None, **kwargs: Any
        ) -> _FakeContainer:
            self.last_cmd = command
            return self.next_container

    class _FakeClient:
        def __init__(self, container: _FakeContainer) -> None:
            self._containers = _FakeContainers(container)

        def info(self) -> dict[str, Any]:
            return {"Runtimes": {"runc": {}}}

        @property
        def containers(self) -> _FakeContainers:
            return self._containers

    # 1. Pytest run extracts JUnit XML cleanly and removes temp container.
    junit_payload = (
        b"1 passed\n===PROVEIT_JUNIT_START===\n"
        b'<testsuite tests="1"><testcase classname="t" name="test_a" time="0.1"/></testsuite>\n'
        b"===PROVEIT_JUNIT_END===\n"
    )
    c1 = _FakeContainer(exit_code=0, stdout=junit_payload)
    runner1 = DockerSandboxRunner(docker_client=_FakeClient(c1))
    res1 = runner1.run_pytest(tmp_path, test_files={"test_p.py": "def test_a(): pass\n"})
    assert res1.exit_code == 0
    assert res1.stdout == "1 passed"
    assert res1.junit_report is not None and res1.junit_report.passed == 1
    assert res1.runtime_used == "runc"
    assert c1.removed is True

    # 2. Timeout kills and removes container; OOM flag propagated.
    c2 = _FakeContainer(timeout_on_wait=True, oom_killed=True)
    runner2 = DockerSandboxRunner(docker_client=_FakeClient(c2))
    res2 = runner2.run_python_snippet(tmp_path, "while True: pass\n")
    assert res2.timed_out is True
    assert res2.oom_killed is True
    assert c2.killed is True
    assert c2.removed is True

    # 3. Missing repo dir / unsafe path rejected.
    with pytest.raises(SandboxError, match="does not exist"):
        runner2.run_command(tmp_path / "missing", ["python", "-V"])
    with pytest.raises(SandboxError, match="Unsafe extra file"):
        runner2.run_command(tmp_path, ["python", "-V"], extra_files={"../evil.py": "x=1"})


def test_write_extra_files_and_non_world_readable_repo_staging(tmp_path: Path) -> None:
    import os

    from proveit.sandbox.runner import _prepare_readable_repo_mount, _write_extra_files

    extra_dir = _write_extra_files({"sub/helper.py": "VALUE = 42\n"})
    try:
        helper = extra_dir / "sub" / "helper.py"
        assert helper.read_text(encoding="utf-8") == "VALUE = 42\n"
        if os.name != "nt":
            assert (os.stat(extra_dir).st_mode & 0o777) == 0o755
            assert (os.stat(extra_dir / "sub").st_mode & 0o777) == 0o755
            assert (os.stat(helper).st_mode & 0o777) == 0o644
    finally:
        import shutil

        shutil.rmtree(extra_dir, ignore_errors=True)

    # Non-world-readable repo stages a readable :ro copy without mutating host permissions.
    repo = tmp_path / "locked_repo"
    repo.mkdir()
    secret = repo / "app.py"
    secret.write_text("x = 1\n", encoding="utf-8")
    if os.name != "nt":
        os.chmod(repo, 0o700)
        os.chmod(secret, 0o600)
        mount_dir, staging = _prepare_readable_repo_mount(repo)
        assert staging is not None
        try:
            assert mount_dir != repo
            assert (os.stat(mount_dir).st_mode & 0o777) == 0o755
            assert (os.stat(mount_dir / "app.py").st_mode & 0o777) == 0o644
            assert (os.stat(repo).st_mode & 0o777) == 0o700
            assert (os.stat(secret).st_mode & 0o777) == 0o600
        finally:
            shutil.rmtree(staging, ignore_errors=True)
