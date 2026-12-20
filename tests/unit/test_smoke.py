"""Smoke tests for the Phase 0 ProveIt skeleton."""

from __future__ import annotations

from typer.testing import CliRunner

from proveit import __version__
from proveit.cli.app import app
from proveit.core import EvidenceLevel


def test_version_is_defined() -> None:
    assert __version__ == "0.1.0"


def test_evidence_levels_order() -> None:
    assert [level.value for level in EvidenceLevel] == [
        "PROVEN",
        "CONFIRMED",
        "UNVERIFIED",
    ]


def test_cli_version_and_doctor() -> None:
    runner = CliRunner()

    version_result = runner.invoke(app, ["--version"])
    assert version_result.exit_code == 0
    assert f"proveit {__version__}" in version_result.stdout

    doctor_result = runner.invoke(app, ["doctor"])
    assert doctor_result.exit_code == 0
    assert "skeleton ready" in doctor_result.stdout
