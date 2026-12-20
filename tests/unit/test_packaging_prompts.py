"""Tests for Phase 19 wheel prompt bundling, fallback resolution, and v0.1.0 metadata."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from proveit import __version__
from proveit.llm.pricing import load_llm_defaults
from proveit.llm.prompts import PromptRegistry, resolve_prompts_dir


def test_version_and_pyproject_match_0_1_0() -> None:
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["name"] == "proveit-ai"
    assert pyproject["project"]["version"] == "0.1.0"
    assert pyproject["project"]["scripts"]["proveit"] == "proveit.cli.app:main"
    assert __version__ == "0.1.0"
    force_inc = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    assert force_inc["prompts"] == "proveit/_prompts"
    defaults = load_llm_defaults()
    assert defaults.default_provider == "gemini"


def test_resolve_prompts_dir_falls_back_to_bundled_wheel_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate running `uvx proveit ask` from a repo directory that has NO ./prompts folder.
    bundled = tmp_path / "site-packages" / "proveit" / "_prompts"
    bundled.mkdir(parents=True)
    (bundled / "ask_answer.v1.j2").write_text("Question: {{ question }}", encoding="utf-8")

    foreign_repo = tmp_path / "foreign-repo"
    foreign_repo.mkdir()
    monkeypatch.chdir(foreign_repo)
    monkeypatch.setattr("proveit.llm.prompts._BUNDLED_PROMPTS_DIR", bundled)

    resolved = resolve_prompts_dir(Path("prompts"))
    assert resolved == bundled
    reg = PromptRegistry()
    rendered = reg.render("ask_answer", question="Where is auth?")
    assert rendered.text == "Question: Where is auth?"


def test_docs_and_release_workflows_exist() -> None:
    assert Path("mkdocs.yml").exists()
    assert Path(".github/workflows/release.yml").exists()
    assert Path(".github/workflows/docs.yml").exists()
    for doc in (
        "docs/quickstart.md",
        "docs/configuration.md",
        "docs/how-ask-works.md",
        "docs/how-proofs-work.md",
        "docs/evaluation.md",
        "docs/related-work.md",
        "docs/cost-and-free-tier.md",
        "docs/faq.md",
    ):
        assert Path(doc).exists(), f"Missing doc page: {doc}"


def test_installed_distribution_exposes_proveit_cli_entrypoint() -> None:
    import importlib.metadata
    import json

    dist = importlib.metadata.distribution("proveit-ai")
    scripts = {ep.name: ep for ep in dist.entry_points if ep.group == "console_scripts"}
    assert "proveit" in scripts
    assert scripts["proveit"].value == "proveit.cli.app:main"
    loaded = scripts["proveit"].load()
    assert callable(loaded)

    ext_pkg = json.loads(Path("vscode-extension/package.json").read_text(encoding="utf-8"))
    assert ext_pkg["name"] == "proveit-ai-vscode"
