"""Unit and E2E tests for citation verifier, entailment, execution checks, abstention, and CLI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from proveit.agent import TraceStore
from proveit.ask import (
    AskEngine,
    DraftAskResponse,
    DraftCitation,
    DraftClaim,
    verify_ask_claims,
    verify_citation_deterministic,
)
from proveit.cli.app import app
from proveit.codegraph import build_code_graph_from_repo
from proveit.core import EvidenceLevel
from proveit.git import GitRepo
from proveit.index import HashEmbedder, IndexStore
from proveit.llm import FakeLLM, LLMClient, LLMResponse, ToolCall
from proveit.retrieval import HybridRetriever
from proveit.sandbox import SandboxResult


def _make_sample_repo(tmp_path: Path) -> GitRepo:
    rdir = tmp_path / "app_repo"
    rdir.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=rdir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=rdir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "t@e.com"], cwd=rdir, check=True, capture_output=True
    )
    (rdir / "pricing.py").write_text(
        "def apply_discount(price: float, pct: float) -> float:\n"
        "    if pct < 0 or pct > 1:\n"
        "        raise ValueError('pct must be in [0, 1]')\n"
        "    return price * (1.0 - pct)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=rdir, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "add pricing"], cwd=rdir, check=True, capture_output=True
    )
    return GitRepo(rdir)


def test_deterministic_citation_verifier_and_entailment(tmp_path: Path) -> None:
    repo = _make_sample_repo(tmp_path)
    sha = repo.head_sha()
    graph = build_code_graph_from_repo(repo, sha)

    # Valid citation
    cit_ok, snippet = verify_citation_deterministic(
        repo,
        sha,
        graph,
        DraftCitation(
            file="pricing.py",
            start_line=1,
            end_line=4,
            symbol="apply_discount",
            quoted_code="raise ValueError('pct must be in [0, 1]')",
        ),
    )
    assert cit_ok.verified_deterministic is True
    assert "apply_discount" in snippet

    # Bad file, bad lines, wrong quote, wrong symbol
    cit_no_file, _ = verify_citation_deterministic(
        repo, sha, graph, DraftCitation(file="missing.py", start_line=1, end_line=2)
    )
    assert cit_no_file.verified_deterministic is False

    cit_oob, _ = verify_citation_deterministic(
        repo, sha, graph, DraftCitation(file="pricing.py", start_line=1, end_line=99)
    )
    assert cit_oob.verified_deterministic is False

    cit_quote, _ = verify_citation_deterministic(
        repo,
        sha,
        graph,
        DraftCitation(file="pricing.py", start_line=1, end_line=4, quoted_code="not in file"),
    )
    assert cit_quote.verified_deterministic is False

    cit_sym, _ = verify_citation_deterministic(
        repo,
        sha,
        graph,
        DraftCitation(file="pricing.py", start_line=1, end_line=4, symbol="nonexistent_fn"),
    )
    assert cit_sym.verified_deterministic is False

    # Entailment rejects unsupported claim even if file/line exist!
    fake = FakeLLM(
        [
            LLMResponse(
                provider="fake",
                model="fast",
                content=json.dumps(
                    {
                        "verdicts": [
                            {"index": 0, "supported": True, "reason": "Matches ValueError check"},
                            {"index": 1, "supported": False, "reason": "No logging exists"},
                        ]
                    }
                ),
            )
        ]
    )
    client = LLMClient(provider=fake, fast_model="fast", strong_model="strong")
    kept, removed = verify_ask_claims(
        draft_claims=[
            DraftClaim(
                text="apply_discount raises ValueError when pct > 1.",
                supports_execution=True,
                citations=(DraftCitation(file="pricing.py", start_line=2, end_line=3),),
            ),
            DraftClaim(
                text="apply_discount sends telemetry to Datadog.",
                citations=(DraftCitation(file="pricing.py", start_line=1, end_line=4),),
            ),
        ],
        repo=repo,
        commit_sha=sha,
        code_graph=graph,
        llm_client=client,
        prompts_dir=Path("prompts"),
        has_verified_execution=True,
    )
    assert len(kept) == 1
    assert kept[0].evidence_level == EvidenceLevel.PROVEN
    assert len(removed) == 1
    assert "Entailment check rejected" in removed[0].removal_reason


def test_ask_engine_e2e_verified_execution_abstention_and_explain_cli(tmp_path: Path) -> None:
    repo = _make_sample_repo(tmp_path)
    sha = repo.head_sha()
    graph = build_code_graph_from_repo(repo, sha)
    store = IndexStore(tmp_path / "idx.sqlite", HashEmbedder(dimension=64))
    store.index_code_graph(graph)
    retriever = HybridRetriever(store, code_graph=graph)
    traces = TraceStore(tmp_path / "traces")

    class _FakeSandbox:
        def run_python_snippet(self, _repo_dir: Path, snippet: str, **_kw: Any) -> SandboxResult:
            return SandboxResult(
                exit_code=0, stdout="raised ValueError\n", stderr="", runtime_used="runc"
            )

    # 1. Behavioral question verified by run_python + deterministic citation + entailment.
    draft_ok = DraftAskResponse(
        answer_markdown="Calling `apply_discount(100, 1.5)` raises `ValueError`.",
        claims=(
            DraftClaim(
                text="apply_discount validates pct in [0, 1] and raises ValueError otherwise.",
                supports_execution=True,
                citations=(
                    DraftCitation(
                        file="pricing.py",
                        start_line=1,
                        end_line=4,
                        symbol="apply_discount",
                        quoted_code="if pct < 0 or pct > 1:",
                    ),
                ),
            ),
        ),
        abstained=False,
        confidence=0.95,
    )
    fake_ok = FakeLLM(
        [
            LLMResponse(
                provider="fake",
                model="strong",
                tool_calls=(
                    ToolCall(
                        id="c1",
                        name="run_python",
                        arguments={
                            "snippet": (
                                "from pricing import apply_discount\n"
                                "try:\n    apply_discount(100, 1.5)\n"
                                "except ValueError:\n    print('raised ValueError')\n"
                            )
                        },
                    ),
                ),
            ),
            LLMResponse(provider="fake", model="strong", content=draft_ok.model_dump_json()),
            LLMResponse(
                provider="fake",
                model="fast",
                content=json.dumps({"verdicts": [{"index": 0, "supported": True, "reason": "ok"}]}),
            ),
        ]
    )
    engine = AskEngine(
        repo=repo,
        code_graph=graph,
        retriever=retriever,
        llm_client=LLMClient(provider=fake_ok, fast_model="fast", strong_model="strong"),
        sandbox=_FakeSandbox(),  # type: ignore[arg-type]  # test stub
        trace_store=traces,
        prompts_dir=Path("prompts"),
        repo_name="roohi147/sample",
        github_repo="roohi147/sample",
    )
    res_ok = engine.ask("What happens if apply_discount gets pct=1.5?", commit_sha=sha)
    assert res_ok.abstained is False
    assert res_ok.claims_verified_count == 1
    assert res_ok.citation_verified_rate == 1.0
    assert res_ok.claims[0].evidence_level == EvidenceLevel.PROVEN
    assert "Verified by execution" in res_ok.answer_markdown
    assert "https://github.com/roohi147/sample/blob/" in res_ok.answer_markdown
    assert "1/1 claims verified" in res_ok.answer_markdown

    # CLI `proveit explain <run-id>` displays stored trace.
    cli_res = CliRunner().invoke(
        app, ["explain", res_ok.run_id, "--traces-dir", str(tmp_path / "traces")]
    )
    assert cli_res.exit_code == 0
    assert "run_python" in cli_res.stdout

    # 2. Unanswerable question -> abstains with "What I searched".
    fake_abstain = FakeLLM(
        [
            LLMResponse(
                provider="fake",
                model="strong",
                tool_calls=(
                    ToolCall(id="s1", name="search_code", arguments={"query": "Redis cache"}),
                ),
            ),
            LLMResponse(
                provider="fake",
                model="strong",
                content=DraftAskResponse(
                    answer_markdown="",
                    claims=(),
                    abstained=True,
                    confidence=0.0,
                ).model_dump_json(),
            ),
        ]
    )
    engine_abs = AskEngine(
        repo=repo,
        code_graph=graph,
        retriever=retriever,
        llm_client=LLMClient(provider=fake_abstain, fast_model="fast", strong_model="strong"),
        trace_store=traces,
        prompts_dir=Path("prompts"),
    )
    res_abs = engine_abs.ask("Where is Redis clustering configured?", commit_sha=sha)
    assert res_abs.abstained is True
    assert res_abs.citation_verified_rate == 1.0
    assert "What I searched" in res_abs.answer_markdown
    assert "search_code('Redis cache')" in res_abs.answer_markdown

    # 3. Fabricated citation triggers automatic calibrated abstention!
    fake_hallucinated = FakeLLM(
        [
            LLMResponse(
                provider="fake",
                model="strong",
                content=DraftAskResponse(
                    answer_markdown="Auth is in fake_auth.py.",
                    claims=(
                        DraftClaim(
                            text="Auth uses OAuth2.",
                            citations=(
                                DraftCitation(file="fake_auth.py", start_line=1, end_line=5),
                            ),
                        ),
                    ),
                    abstained=False,
                    confidence=0.8,
                ).model_dump_json(),
            )
        ]
    )
    engine_hal = AskEngine(
        repo=repo,
        code_graph=graph,
        retriever=retriever,
        llm_client=LLMClient(provider=fake_hallucinated, fast_model="fast", strong_model="strong"),
        prompts_dir=Path("prompts"),
    )
    res_hal = engine_hal.ask("Where is OAuth2 implemented?", commit_sha=sha)
    assert res_hal.abstained is True
    assert res_hal.claims_verified_count == 0
    assert len(res_hal.removed_claims) == 1
