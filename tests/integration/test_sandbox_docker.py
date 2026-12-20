"""Real Docker sandbox escape, permission, and resource-limit integration tests."""

from __future__ import annotations

import importlib
import os
import tempfile
from pathlib import Path
from typing import Any

import pytest

from proveit.sandbox import DockerSandboxRunner, SandboxConfig, SandboxLimits

pytestmark = pytest.mark.integration


def _get_docker_client_or_skip() -> Any:
    try:
        docker_client_mod = importlib.import_module("docker.client")
        client = docker_client_mod.from_env()
        client.ping()
        return client
    except Exception as exc:
        if os.environ.get("PROVEIT_REQUIRE_DOCKER") == "1":
            raise AssertionError(f"Docker daemon required in CI but unreachable: {exc}") from exc
        pytest.skip(f"Docker daemon not reachable locally: {exc}")


def _make_runner(client: Any, *, memory_limit: str = "256m") -> DockerSandboxRunner:
    return DockerSandboxRunner(
        config=SandboxConfig(
            limits=SandboxLimits(
                cpus=0.5,
                memory_limit=memory_limit,
                pids_limit=32,
                timeout_seconds=10.0,
            )
        ),
        docker_client=client,
    )


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("do not modify\n", encoding="utf-8")
    return repo


def test_docker_sandbox_network_blocked(tmp_path: Path) -> None:
    runner = _make_runner(_get_docker_client_or_skip())
    res = runner.run_python_snippet(
        _make_repo(tmp_path),
        (
            "import socket\n"
            "try:\n"
            "    socket.create_connection(('1.1.1.1', 53), timeout=1)\n"
            "    raise AssertionError('network should be disabled')\n"
            "except OSError:\n"
            "    print('NETWORK_BLOCKED')\n"
        ),
    )
    assert res.exit_code == 0, res.stderr
    assert "NETWORK_BLOCKED" in res.stdout


def test_docker_sandbox_readonly_root_fs(tmp_path: Path) -> None:
    runner = _make_runner(_get_docker_client_or_skip())
    res = runner.run_python_snippet(
        _make_repo(tmp_path),
        (
            "try:\n"
            "    open('/etc/proveit_escape', 'w').write('x')\n"
            "    raise AssertionError('root FS should be read-only')\n"
            "except OSError:\n"
            "    print('ROOT_RO')\n"
        ),
    )
    assert res.exit_code == 0, res.stderr
    assert "ROOT_RO" in res.stdout


def test_docker_sandbox_readonly_repo(tmp_path: Path) -> None:
    runner = _make_runner(_get_docker_client_or_skip())
    res = runner.run_python_snippet(
        _make_repo(tmp_path),
        (
            "assert open('/repo/README.md').read().strip() == 'do not modify'\n"
            "try:\n"
            "    open('/repo/README.md', 'w').write('hacked')\n"
            "    raise AssertionError('/repo should be read-only')\n"
            "except OSError:\n"
            "    print('REPO_RO')\n"
        ),
    )
    assert res.exit_code == 0, res.stderr
    assert "REPO_RO" in res.stdout


def test_docker_sandbox_non_root_user(tmp_path: Path) -> None:
    runner = _make_runner(_get_docker_client_or_skip())
    res = runner.run_python_snippet(
        _make_repo(tmp_path),
        "import os; assert os.geteuid() == 65534, f'got {os.geteuid()}'; print('NON_ROOT_OK')\n",
    )
    assert res.exit_code == 0, res.stderr
    assert "NON_ROOT_OK" in res.stdout


def test_docker_sandbox_no_host_env_vars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-host-secret-value")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake-aws-secret")
    runner = _make_runner(_get_docker_client_or_skip())
    res = runner.run_python_snippet(
        _make_repo(tmp_path),
        (
            "import os\n"
            "assert 'GEMINI_API_KEY' not in os.environ\n"
            "assert 'AWS_SECRET_ACCESS_KEY' not in os.environ\n"
            "print('ENV_ISOLATED')\n"
        ),
    )
    assert res.exit_code == 0, res.stderr
    assert "ENV_ISOLATED" in res.stdout


def test_docker_sandbox_fork_bomb_contained(tmp_path: Path) -> None:
    runner = _make_runner(_get_docker_client_or_skip())
    res = runner.run_python_snippet(
        _make_repo(tmp_path),
        (
            "import os\n"
            "pids = []\n"
            "try:\n"
            "    for _ in range(100):\n"
            "        p = os.fork()\n"
            "        if p == 0:\n"
            "            import time; time.sleep(5); os._exit(0)\n"
            "        pids.append(p)\n"
            "    raise AssertionError('fork bomb was not bounded')\n"
            "except OSError:\n"
            "    print('FORK_CONTAINED')\n"
        ),
    )
    assert res.exit_code == 0, res.stderr
    assert "FORK_CONTAINED" in res.stdout


def test_docker_sandbox_oom_killed(tmp_path: Path) -> None:
    runner = _make_runner(_get_docker_client_or_skip(), memory_limit="32m")
    res = runner.run_python_snippet(
        _make_repo(tmp_path),
        "buf = bytearray(128 * 1024 * 1024)\nfor i in range(0, len(buf), 4096): buf[i] = 1\n",
    )
    assert res.oom_killed is True or res.exit_code == 137


def test_docker_sandbox_timeout_killed(tmp_path: Path) -> None:
    runner = _make_runner(_get_docker_client_or_skip())
    res = runner.run_python_snippet(
        _make_repo(tmp_path),
        "import time\ntime.sleep(30)\n",
        timeout_seconds=1.5,
    )
    assert res.timed_out is True


def test_docker_sandbox_0700_repo_and_extra_readable_not_writable() -> None:
    """Ensure 0700 repo/extra dirs and 0600 files stay readable to uid 65534 and read-only."""
    runner = _make_runner(_get_docker_client_or_skip())
    with tempfile.TemporaryDirectory(prefix="proveit-0700-") as tmp_dir:
        repo = Path(tmp_dir)
        os.chmod(repo, 0o700)
        secret_note = repo / "note.txt"
        secret_note.write_text("readable-from-0700\n", encoding="utf-8")
        os.chmod(secret_note, 0o600)

        res = runner.run_python_snippet(
            repo,
            (
                "data = open('/repo/note.txt', encoding='utf-8').read().strip()\n"
                "assert data == 'readable-from-0700', data\n"
                "for path in ('/repo/note.txt', '/extra/_proveit_check.py'):\n"
                "    try:\n"
                "        open(path, 'a').write('nope')\n"
                "        raise AssertionError(f'{path} must remain read-only')\n"
                "    except OSError:\n"
                "        pass\n"
                "print('PERMS_AND_RO_OK')\n"
            ),
        )
        assert res.exit_code == 0, res.stderr
        assert "PERMS_AND_RO_OK" in res.stdout
        if os.name != "nt":
            assert (os.stat(repo).st_mode & 0o777) == 0o700
            assert (os.stat(secret_note).st_mode & 0o777) == 0o600
