"""Real Docker sandbox escape and resource-limit integration tests."""

from __future__ import annotations

import importlib
import os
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


def test_docker_sandbox_network_readonly_nonroot_fork_oom_and_timeout(tmp_path: Path) -> None:
    client = _get_docker_client_or_skip()
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("do not modify\n", encoding="utf-8")

    # 1. Network blocked + read-only root FS + read-only /repo + non-root + clean env
    runner = DockerSandboxRunner(
        config=SandboxConfig(
            limits=SandboxLimits(cpus=0.5, memory_limit="256m", pids_limit=32, timeout_seconds=10.0)
        ),
        docker_client=client,
    )
    res_sec = runner.run_python_snippet(
        repo,
        (
            "import os, socket\n"
            "assert os.geteuid() != 0, 'must be non-root'\n"
            "assert 'GEMINI_API_KEY' not in os.environ\n"
            "try:\n"
            "    open('/etc/proveit_escape', 'w').write('x')\n"
            "    raise AssertionError('root FS should be read-only')\n"
            "except OSError:\n"
            "    pass\n"
            "try:\n"
            "    open('/repo/README.md', 'w').write('hacked')\n"
            "    raise AssertionError('/repo should be read-only')\n"
            "except OSError:\n"
            "    pass\n"
            "try:\n"
            "    socket.create_connection(('1.1.1.1', 53), timeout=1)\n"
            "    raise AssertionError('network should be disabled')\n"
            "except OSError:\n"
            "    pass\n"
            "print('SECURITY_OK')\n"
        ),
    )
    assert res_sec.exit_code == 0, res_sec.stderr
    assert "SECURITY_OK" in res_sec.stdout

    # 2. Fork bomb contained by pids_limit=32
    res_fork = runner.run_python_snippet(
        repo,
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
    assert res_fork.exit_code == 0
    assert "FORK_CONTAINED" in res_fork.stdout

    # 3. OOM killed under 32m limit
    oom_runner = DockerSandboxRunner(
        config=SandboxConfig(
            limits=SandboxLimits(cpus=0.5, memory_limit="32m", pids_limit=32, timeout_seconds=10.0)
        ),
        docker_client=client,
    )
    res_oom = oom_runner.run_python_snippet(
        repo,
        "buf = bytearray(128 * 1024 * 1024)\nfor i in range(0, len(buf), 4096): buf[i] = 1\n",
    )
    assert res_oom.oom_killed is True or res_oom.exit_code == 137

    # 4. Timeout killed cleanly
    res_timeout = runner.run_python_snippet(
        repo,
        "import time\ntime.sleep(30)\n",
        timeout_seconds=1.5,
    )
    assert res_timeout.timed_out is True
