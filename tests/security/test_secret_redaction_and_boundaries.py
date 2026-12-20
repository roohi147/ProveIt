"""Security tests for secret redaction, local_only egress, webhooks, replays, local server."""

from __future__ import annotations

import hashlib
import hmac
import subprocess
from pathlib import Path

import pytest

from proveit.agent import TraceStore
from proveit.ask import AskEngine, DraftAskResponse, DraftCitation, DraftClaim
from proveit.codegraph import build_code_graph_from_repo
from proveit.core import PolicyDecision, ReviewVerdict
from proveit.git import GitRepo
from proveit.index import HashEmbedder, IndexStore
from proveit.llm import FakeLLM, LLMClient, LLMResponse, LocalOnlyViolationError
from proveit.render import (
    ReviewArtifact,
    render_review_json,
    render_review_markdown,
    render_review_sarif,
)
from proveit.retrieval import HybridRetriever
from proveit.review import ReviewCategory, ReviewFinding, Severity
from proveit.security import (
    ReplayGuard,
    is_maintainer_association,
    redact_secrets,
    redact_structlog_event,
    redact_text,
    validate_local_server_bind,
    verify_bearer_token,
    verify_github_webhook_signature,
)


def _fake_secrets() -> dict[str, str]:
    # Constructed dynamically at runtime using synthetic values (never real secrets).
    return {
        "google": "AIza" + "FakeTestKey1234567890AbCdEfGhIj1234",
        "openai": "sk-" + "proj-FakeOpenAITestValue1234567890abcdef",
        "anthropic": "sk-ant-" + "FakeAnthropicTestSecret1234567890ab",
        "github": "ghp_" + "FakeGitHubToken1234567890AbCdEfGh",
        "aws": "AKIA" + "FAKETESTKEY12345",
        "jwt": "eyJhbGciOiJIUzI1NiJ9" + ".eyJzdWIiOiJmYWtlIn0" + ".FakeJwtSig1234567890ab",
        "private_key": (
            "-----BEGIN RSA PRIVATE " + "KEY-----\n"
            "MIIEFAKEKEYMATERIALDATA1234567890\n"
            "-----END RSA PRIVATE " + "KEY-----"
        ),
        "env_val": "SuperFakeEnvPass_998877!",
        "entropy_val": "Zx9QmP2vL8nK4jR7wT5yH3bN6cV1fD0s",
    }


def test_secret_redactor_strips_all_secret_classes_and_preserves_git_shas() -> None:
    secrets = _fake_secrets()
    sha1 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    normal_ident = "billing_compute_annual_recurring_revenue"
    sample = (
        f"commit={sha1}\n"
        f"fn={normal_ident}\n"
        f"g={secrets['google']}\n"
        f"o={secrets['openai']}\n"
        f"a={secrets['anthropic']}\n"
        f"gh={secrets['github']}\n"
        f"aws={secrets['aws']}\n"
        f"Authorization: Bearer {secrets['entropy_val']}\n"
        f"DATABASE_URL=postgres://admin:PgFakePass987@db.internal:5432/app\n"
        f"API_SECRET_KEY={secrets['env_val']}\n"
        f"jwt={secrets['jwt']}\n"
        f"{secrets['private_key']}\n"
        f"rand={secrets['entropy_val']}\n"
    )
    res = redact_secrets(sample)
    assert res.redacted_count >= 9
    for name, val in secrets.items():
        assert val not in res.text, f"Leaked fake secret {name}"
    assert "PgFakePass987" not in res.text
    assert "[REDACTED:private_key]" in res.text
    assert "[REDACTED:google_api_key]" in res.text
    assert "[REDACTED:env_secret]" in res.text
    assert "[REDACTED:url_password]" in res.text
    # Benign 40-char git SHAs & snake_case function identifiers must remain intact.
    assert sha1 in res.text
    assert normal_ident in res.text

    ev = redact_structlog_event(None, "info", {"msg": f"token={secrets['github']}", "count": 2})
    assert secrets["github"] not in ev["msg"]
    assert ev["count"] == 2


def test_secrets_never_reach_llm_traces_or_rendered_outputs(tmp_path: Path) -> None:
    secrets = _fake_secrets()
    rdir = tmp_path / "sec_repo"
    rdir.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=rdir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=rdir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "t@e.com"], cwd=rdir, check=True, capture_output=True
    )
    (rdir / "settings.py").write_text(
        f'API_KEY = "{secrets["google"]}"\ndef get_timeout() -> int:\n    return 30\n',
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=rdir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=rdir, check=True, capture_output=True)

    repo = GitRepo(rdir)
    sha = repo.head_sha()
    graph = build_code_graph_from_repo(repo, sha)
    store = IndexStore(tmp_path / "idx.sqlite", HashEmbedder(dimension=64))
    store.index_code_graph(graph)
    retriever = HybridRetriever(store, code_graph=graph)

    draft = DraftAskResponse(
        answer_markdown=f"Leaked quote: {secrets['google']} and timeout=30.",
        claims=(
            DraftClaim(
                text="get_timeout returns 30.",
                citations=(
                    DraftCitation(
                        file="settings.py",
                        start_line=2,
                        end_line=3,
                        symbol="get_timeout",
                        quoted_code="return 30",
                    ),
                ),
            ),
        ),
        confidence=0.9,
    )
    fake = FakeLLM([LLMResponse(content=draft.model_dump_json(), model="strong", provider="fake")])
    client = LLMClient(provider=fake, fast_model="fast", strong_model="strong")
    trace_store = TraceStore(tmp_path / "traces")
    engine = AskEngine(
        repo=repo,
        code_graph=graph,
        retriever=retriever,
        llm_client=client,
        trace_store=trace_store,
        run_entailment=False,
    )
    ask_res = engine.ask("What does settings.py contain?", commit_sha=sha)

    # Secret never reaches LLM request or trace file or Ask Markdown.
    for req in fake.requests:
        for m in req.messages:
            assert secrets["google"] not in m.content
    assert secrets["google"] not in ask_res.answer_markdown
    trace_text = (tmp_path / "traces" / f"{ask_res.run_id}.json").read_text(encoding="utf-8")
    assert secrets["google"] not in trace_text

    # Rendered review Markdown / JSON / SARIF also redact secrets if quoted in findings.
    art = ReviewArtifact(
        base_sha=sha,
        head_sha=sha,
        merge_base_sha=sha,
        findings=(
            ReviewFinding(
                fingerprint="fp_sec",
                title="Hardcoded token",
                category=ReviewCategory.SECURITY,
                severity=Severity.HIGH,
                file="settings.py",
                start_line=1,
                end_line=1,
                quoted_snippet=f"API_KEY = '{secrets['google']}'",
                summary=f"Found {secrets['github']} in settings.",
            ),
        ),
        policy=PolicyDecision(
            verdict=ReviewVerdict.CLEAN,
            counts_by_level={"PROVEN": 0, "CONFIRMED": 0, "UNVERIFIED": 1},
        ),
    )
    assert secrets["github"] not in render_review_markdown(art)
    assert secrets["google"] not in render_review_json(art)
    assert secrets["github"] not in render_review_sarif(art)


def test_local_only_egress_webhooks_replay_maintainer_and_local_server() -> None:
    for cloud in ("gemini", "openai", "anthropic"):
        with pytest.raises(LocalOnlyViolationError):
            LLMClient.from_preset(cloud, local_only=True, api_key="dummy-key")
    with pytest.raises(LocalOnlyViolationError):
        LLMClient.from_preset(
            "ollama",
            local_only=True,
            base_url="https://remote.example.com/v1",
        )
    ok_local = LLMClient.from_preset("ollama", local_only=True)
    assert ok_local.provider.name == "ollama"

    # Webhook HMAC-SHA256 & replay guard
    secret = "whsec-unit-test"
    payload = b'{"action":"opened","number":42}'
    sig = "sha256=" + hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    assert verify_github_webhook_signature(payload, sig, secret) is True
    assert verify_github_webhook_signature(payload + b" ", sig, secret) is False
    assert verify_github_webhook_signature(payload, "sha1=abc", secret) is False
    assert verify_github_webhook_signature(payload, None, secret) is False

    guard = ReplayGuard(ttl_seconds=60.0)
    assert guard.accept("deliv-1", now=100.0) is True
    assert guard.accept("deliv-1", now=120.0) is False
    assert guard.accept("deliv-1", now=161.0) is True
    assert guard.accept(None) is False

    # Maintainer fork-PR guard (OWNER/MEMBER/COLLABORATOR only)
    assert is_maintainer_association("OWNER") is True
    assert is_maintainer_association("member") is True
    assert is_maintainer_association("COLLABORATOR") is True
    assert is_maintainer_association("CONTRIBUTOR") is False
    assert is_maintainer_association("FIRST_TIME_CONTRIBUTOR") is False
    assert is_maintainer_association(None) is False

    # Local VS Code companion bind & bearer token check
    validate_local_server_bind("127.0.0.1")
    validate_local_server_bind("::1")
    with pytest.raises(ValueError):
        validate_local_server_bind("0.0.0.0")
    assert verify_bearer_token("Bearer session-tok-123", "session-tok-123") is True
    assert verify_bearer_token("Bearer wrong-tok", "session-tok-123") is False
    assert verify_bearer_token(None, "session-tok-123") is False
    assert redact_text("Bearer tok") == "Bearer tok"
