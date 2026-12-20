"""Friendly, actionable one-line error formatting for normal CLI failures."""

from __future__ import annotations

from collections.abc import Iterator

from proveit.git.repo import GitError
from proveit.index.embeddings import EmbeddingLoadError
from proveit.llm.models import ProviderRateLimitError
from proveit.sandbox.runner import DockerUnavailableError
from proveit.security.redaction import redact_secrets


def _iter_chain(exc: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = cur.__cause__ or cur.__context__


def _chain_messages(exc: BaseException) -> str:
    parts: list[str] = []
    for item in _iter_chain(exc):
        parts.append(str(item))
        req = getattr(item, "request", None)
        url = getattr(req, "url", None) if req is not None else None
        if url is not None:
            parts.append(str(url))
    return " | ".join(parts)


def format_friendly_error(exc: BaseException) -> str:
    """Return a concise one-line cause + fix message (redacted) for CLI errors."""
    chain = list(_iter_chain(exc))
    combined = redact_secrets(_chain_messages(exc)).text
    lower = combined.lower()
    type_names = {type(item).__name__ for item in chain}

    # 1. Embedding / HuggingFace offline download failure
    if any(isinstance(item, EmbeddingLoadError) for item in chain) or any(
        marker in lower
        for marker in (
            "localentrynotfounderror",
            "offlinemodeisenabled",
            "hfhubhttperror",
            "could not load model",
            "huggingface.co",
        )
    ):
        return (
            "Embedding model download/load failed (offline or HuggingFace unreachable) — "
            "check your network connection or pass `--hash-embed`."
        )

    # 2. Ollama unreachable on localhost:11434
    if ("11434" in lower or "ollama" in lower) and (
        type_names & {"APIConnectionError", "ConnectError", "ConnectionRefusedError", "URLError"}
        or "connection refused" in lower
        or "failed to connect" in lower
        or "unreachable" in lower
    ):
        return (
            "Can't reach Ollama at http://localhost:11434 — is `ollama serve` running? "
            "Start it with `ollama serve` and ensure the model is pulled."
        )

    # 2b. Other network connection errors (e.g. Gemini unreachable offline)
    if (
        type_names & {"APIConnectionError", "ConnectError", "ConnectionRefusedError", "URLError"}
        or "connection error" in lower
    ):
        return (
            "Cannot reach LLM provider endpoint — check your internet connection, "
            "or run offline with `--provider ollama --local-only`."
        )

    # 3. Missing or invalid GEMINI_API_KEY
    if (
        "missing api key" in lower
        or "api_key_invalid" in lower
        or "api key not valid" in lower
        or "invalid api key" in lower
        or (
            bool(type_names & {"AuthenticationError", "PermissionDeniedError"})
            and "anthropic" not in lower
        )
        or (
            any(getattr(item, "status_code", None) in (401, 403) for item in chain)
            and "anthropic" not in lower
        )
    ):
        return (
            "Missing or invalid GEMINI_API_KEY — get a free key at "
            "https://aistudio.google.com/apikey and set `GEMINI_API_KEY=<key>` "
            "(or use `--provider ollama --local-only`)."
        )

    # 4. Gemini rate limit / free-tier quota exhausted
    rate_exc = next((item for item in chain if isinstance(item, ProviderRateLimitError)), None)
    if (
        rate_exc is not None
        or "ratelimiterror" in {n.lower() for n in type_names}
        or any(getattr(item, "status_code", None) == 429 for item in chain)
        or "resource_exhausted" in lower
        or "quota" in lower
    ):
        retry_hint = (
            f"wait ~{max(1, round(rate_exc.retry_after_seconds))}s and retry"
            if rate_exc is not None and rate_exc.retry_after_seconds is not None
            else "wait ~60s and retry"
        )
        return (
            f"Gemini rate limit or free-tier quota exhausted (HTTP 429) — {retry_hint}, "
            "lower `rate_limit.rpm` in `.proveit.yml`, or use `--provider ollama --local-only`."
        )

    # 5. Docker missing or daemon not running
    if any(isinstance(item, DockerUnavailableError) for item in chain) or (
        "DockerException" in type_names
        or "docker_engine" in lower
        or "docker.sock" in lower
        or "is the docker daemon running" in lower
    ):
        return (
            "Docker is not installed or the daemon is not running — start Docker Desktop / "
            "Docker Engine (required for Ask `run_python`, `proveit review` proofs, and "
            "sandboxed static checks; pass `--no-proof --no-static` to skip)."
        )

    # 6. Not a git repo or unknown git revision
    if any(isinstance(item, GitError) for item in chain):
        if any(
            marker in lower
            for marker in (
                "unknown revision",
                "ambiguous argument",
                "needed a single revision",
                "bad revision",
                "not a valid object name",
            )
        ):
            return (
                "Unknown git revision — check `git branch -a` or `git log --oneline` "
                "and pass a valid branch, tag, or commit SHA (`--base` / `--rev`)."
            )
        return (
            "Not a git repository (or path does not exist) — run inside a git repository "
            "(`git init`) or pass a valid repo path."
        )

    summary = redact_secrets(str(exc)).text.strip()
    if not summary:
        summary = type(exc).__name__
    first_line = summary.splitlines()[0]
    return f"{first_line} (re-run with `--debug` for full traceback)"
