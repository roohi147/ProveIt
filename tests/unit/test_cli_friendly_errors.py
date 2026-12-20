"""Tests for B3 friendly CLI error messages and `--debug` traceback preservation."""

from __future__ import annotations

import subprocess
from pathlib import Path

import httpx2
import openai
import pytest
from typer.testing import CliRunner

from proveit.cli.app import app
from proveit.git.repo import GitError
from proveit.index.embeddings import EmbeddingLoadError
from proveit.llm.models import ProviderRateLimitError
from proveit.sandbox.runner import DockerUnavailableError


def _init_git_repo(tmp_path: Path, name: str = "repo") -> Path:
    repo = tmp_path / name
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "t@e.com"], cwd=repo, check=True, capture_output=True
    )
    (repo / "app.py").write_text("def greet() -> str:\n    return 'hi'\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    return repo


def test_friendly_error_embedding_download_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)

    def fail_embed(self: object, texts: object) -> object:
        raise EmbeddingLoadError("LocalEntryNotFoundError: HuggingFace unreachable")

    monkeypatch.setattr("proveit.index.embeddings.FastEmbedder.embed_documents", fail_embed)
    res = CliRunner().invoke(app, ["index", str(repo)])
    assert res.exit_code != 0
    assert "Traceback" not in res.output
    assert "--hash-embed" in res.output


def test_friendly_error_ollama_unreachable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _init_git_repo(tmp_path)

    def fail_ollama(self: object, req: object) -> object:
        request = httpx2.Request("POST", "http://localhost:11434/v1/chat/completions")
        raise openai.APIConnectionError(message="Connection refused", request=request)

    monkeypatch.setattr("proveit.llm.providers.OpenAICompatibleProvider.complete", fail_ollama)
    res = CliRunner().invoke(
        app,
        [
            "ask",
            "Where is greet?",
            "--repo",
            str(repo),
            "--provider",
            "ollama",
            "--local-only",
            "--hash-embed",
        ],
    )
    assert res.exit_code != 0
    assert "Traceback" not in res.output
    assert "Can't reach Ollama at http://localhost:11434" in res.output
    assert "ollama serve" in res.output


def test_friendly_error_missing_and_invalid_gemini_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    res_missing = CliRunner().invoke(
        app,
        ["ask", "Where is greet?", "--repo", str(repo), "--provider", "gemini", "--hash-embed"],
    )
    assert res_missing.exit_code != 0
    assert "Traceback" not in res_missing.output
    assert "GEMINI_API_KEY" in res_missing.output
    assert "aistudio.google.com" in res_missing.output

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaInvalidKeyForTestOnly123456")

    def fail_auth(self: object, req: object) -> object:
        request = httpx2.Request("POST", "https://generativelanguage.googleapis.com/v1beta/openai/")
        response = httpx2.Response(401, request=request)
        raise openai.AuthenticationError("API key not valid", response=response, body=None)

    monkeypatch.setattr("proveit.llm.providers.OpenAICompatibleProvider.complete", fail_auth)
    res_invalid = CliRunner().invoke(
        app,
        ["ask", "Where is greet?", "--repo", str(repo), "--provider", "gemini", "--hash-embed"],
    )
    assert res_invalid.exit_code != 0
    assert "Traceback" not in res_invalid.output
    assert "GEMINI_API_KEY" in res_invalid.output
    assert "AIzaInvalidKeyForTestOnly123456" not in res_invalid.output


def test_friendly_error_gemini_rate_limit_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-key")

    def fail_rate_limit(self: object, req: object) -> object:
        raise ProviderRateLimitError("429 quota exceeded", retry_after_seconds=42.0)

    monkeypatch.setattr("proveit.llm.client.LLMClient.complete", fail_rate_limit)
    res = CliRunner().invoke(
        app,
        ["ask", "Where is greet?", "--repo", str(repo), "--provider", "gemini", "--hash-embed"],
    )
    assert res.exit_code != 0
    assert "Traceback" not in res.output
    assert "429" in res.output or "quota" in res.output.lower()
    assert "42s" in res.output


def test_friendly_error_docker_not_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "app.py").write_text("def greet() -> str:\n    return 'bye'\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "change"], cwd=repo, check=True, capture_output=True)
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-key")

    from proveit.llm.models import LLMResponse

    def fake_complete(self: object, req: object) -> LLMResponse:
        return LLMResponse(
            provider="gemini",
            model="gemini-2.5-flash",
            content='{"pr_summary":"changed greet","findings":[]}',
        )

    def fail_docker(self: object) -> object:
        raise DockerUnavailableError("Docker daemon not running")

    monkeypatch.setattr("proveit.llm.client.LLMClient.complete", fake_complete)
    monkeypatch.setattr("proveit.sandbox.runner.DockerSandboxRunner._get_client", fail_docker)
    res = CliRunner().invoke(
        app,
        [
            "review",
            "--repo",
            str(repo),
            "--base",
            "HEAD~1",
            "--head",
            "HEAD",
            "--hash-embed",
            "--no-proof",
        ],
    )
    assert res.exit_code != 0
    assert "Traceback" not in res.output
    assert "Docker" in res.output
    assert "--no-proof --no-static" in res.output


def test_friendly_error_not_a_git_repo_and_unknown_revision(tmp_path: Path) -> None:
    plain_dir = tmp_path / "not_git"
    plain_dir.mkdir()
    res_not_git = CliRunner().invoke(app, ["index", str(plain_dir), "--hash-embed"])
    assert res_not_git.exit_code != 0
    assert "Traceback" not in res_not_git.output
    assert "Not a git repository" in res_not_git.output

    repo = _init_git_repo(tmp_path, "valid_repo")
    res_bad_rev = CliRunner().invoke(
        app, ["index", str(repo), "--rev", "does-not-exist", "--hash-embed"]
    )
    assert res_bad_rev.exit_code != 0
    assert "Traceback" not in res_bad_rev.output
    assert "Unknown git revision" in res_bad_rev.output


def test_debug_flag_preserves_full_traceback(tmp_path: Path) -> None:
    plain_dir = tmp_path / "not_git_debug"
    plain_dir.mkdir()
    res = CliRunner().invoke(app, ["--debug", "index", str(plain_dir), "--hash-embed"])
    assert res.exit_code != 0
    assert isinstance(res.exception, GitError)
