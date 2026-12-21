"""Unit tests for quota-safe retries, resumable eval checkpoints, and calibration sampling."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx2
import openai
import pytest

from proveit.ask import AskEngine
from proveit.codegraph import build_code_graph_from_repo
from proveit.evals import (
    EvalCategory,
    EvalItem,
    EvalSplit,
    EvidenceSpan,
    LLMJudge,
    export_calibration_sample,
    load_checkpoint_entries,
    run_resumable_ask_eval,
)
from proveit.git.repo import GitRepo
from proveit.index import HashEmbedder, IndexStore
from proveit.llm import (
    ExactLLMCache,
    FakeLLM,
    LLMClient,
    LLMResponse,
    ProviderRateLimitError,
    TokenUsage,
    call_with_retries,
)
from proveit.retrieval import HybridRetriever, RetrievalConfig


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _init_sample_repo(tmp_path: Path) -> tuple[GitRepo, str]:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.email", "test@example.com")
    _git(repo_dir, "config", "user.name", "Test")
    (repo_dir / "auth.py").write_text(
        "def verify_token(token: str) -> bool:\n"
        "    if not token:\n"
        "        return False\n"
        "    return token.startswith('ok_')\n",
        encoding="utf-8",
    )
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "init")
    repo = GitRepo(repo_dir)
    return repo, repo.resolve_ref("HEAD")


def _scripted_ask_resp(file_path: str, symbol: str) -> LLMResponse:
    payload = {
        "answer_markdown": f"`{symbol}` validates tokens.",
        "claims": [
            {
                "text": f"`{symbol}` returns False on empty tokens.",
                "citations": [
                    {
                        "file": file_path,
                        "start_line": 1,
                        "end_line": 4,
                        "symbol": symbol,
                        "quoted_code": "def verify_token(token: str) -> bool:",
                    }
                ],
            }
        ],
        "abstained": False,
        "confidence": 0.9,
    }
    return LLMResponse(
        content=json.dumps(payload),
        model="fake-strong",
        provider="fake",
        usage=TokenUsage(input_tokens=40, output_tokens=20, total_tokens=60),
    )


def _scripted_entail_resp() -> LLMResponse:
    return LLMResponse(
        content=json.dumps({"verdicts": [{"index": 0, "supported": True, "reason": "ok"}]}),
        model="fake-fast",
        provider="fake",
        usage=TokenUsage(input_tokens=20, output_tokens=10, total_tokens=30),
    )


def _scripted_judge_resp() -> LLMResponse:
    return LLMResponse(
        content=json.dumps({"score": 2, "reason": "exact match"}),
        model="fake-fast",
        provider="fake",
        usage=TokenUsage(input_tokens=20, output_tokens=8, total_tokens=28),
    )


def test_call_with_retries_stops_immediately_on_daily_quota_error() -> None:
    req = httpx2.Request("POST", "https://example.test/v1/chat/completions")
    resp = httpx2.Response(
        429,
        request=req,
        json={"error": {"message": "Quota exceeded for quota metric GenerateRequestsPerDay"}},
    )
    exc = openai.RateLimitError(
        "Quota exceeded for quota metric GenerateRequestsPerDayPerProjectPerModel",
        response=resp,
        body=None,
    )
    calls = 0
    slept: list[float] = []

    def fn() -> str:
        nonlocal calls
        calls += 1
        raise exc

    with pytest.raises(ProviderRateLimitError, match="Daily quota exhausted"):
        call_with_retries(fn, max_retries=3, sleep_fn=slept.append)

    assert calls == 1
    assert slept == []


def test_resumable_ask_eval_splits_batches_and_recovers_from_quota_stop(tmp_path: Path) -> None:
    repo, sha = _init_sample_repo(tmp_path)
    graph = build_code_graph_from_repo(repo, sha)
    embedder = HashEmbedder()
    store = IndexStore(tmp_path / "idx.sqlite", embedder)
    store.index_code_graph(graph)
    retriever = HybridRetriever(
        store, code_graph=graph, config=RetrievalConfig(k_bm25=5, k_vector=5, final_top_k=4)
    )

    items = [
        EvalItem(
            id=f"item-{i}",
            repo="org/sample",
            license="MIT",
            commit_sha=sha,
            question=f"How does verify_token check token variant {i}?",
            reference_answer="It checks empty token then startswith('ok_').",
            required_evidence=(EvidenceSpan(file="auth.py", start_line=1, end_line=4),),
            category=EvalCategory.EXPLAIN if i % 2 == 0 else EvalCategory.LOCATE,
            split=EvalSplit.DEV,
            approved=True,
            review="llm-verified",
        )
        for i in range(1, 5)
    ]

    # Run 1: stop cleanly after 2 items (batch limit).
    fake1 = FakeLLM(
        [
            _scripted_ask_resp("auth.py", "verify_token"),
            _scripted_entail_resp(),
            _scripted_judge_resp(),
            _scripted_ask_resp("auth.py", "verify_token"),
            _scripted_entail_resp(),
            _scripted_judge_resp(),
        ]
    )
    cache = ExactLLMCache(tmp_path / "llm_cache.sqlite")
    client1 = LLMClient(
        provider=fake1, fast_model="fake-fast", strong_model="fake-strong", cache=cache
    )
    engine1 = AskEngine(
        repo=repo,
        code_graph=graph,
        retriever=retriever,
        llm_client=client1,
        repo_name="org/sample",
        enable_python_exec=False,
    )
    ckpt = tmp_path / "runs" / "dev" / "checkpoint.jsonl"
    status1 = run_resumable_ask_eval(
        items,
        {"org/sample": engine1},
        LLMJudge(client1),
        checkpoint_path=ckpt,
        name="dev-live",
        dataset_version="ask_qa_v2",
        split="dev",
        runs_dir=tmp_path / "runs",
        max_items_this_batch=2,
    )
    assert status1.stopped_reason == "batch_limit_reached"
    assert status1.completed_items == 2
    assert status1.newly_evaluated == 2
    assert status1.requests_made == 6
    assert status1.run_record is None

    # Run 2: item-3 completes, then item-4 triggers a simulated quota stop.
    fake2 = FakeLLM(
        [
            _scripted_ask_resp("auth.py", "verify_token"),
            _scripted_entail_resp(),
            _scripted_judge_resp(),
            ProviderRateLimitError("Daily quota exhausted", retry_after_seconds=3600.0),
        ]
    )
    client2 = LLMClient(
        provider=fake2, fast_model="fake-fast", strong_model="fake-strong", cache=cache
    )
    engine2 = AskEngine(
        repo=repo,
        code_graph=graph,
        retriever=retriever,
        llm_client=client2,
        repo_name="org/sample",
        enable_python_exec=False,
    )
    status2 = run_resumable_ask_eval(
        items,
        {"org/sample": engine2},
        LLMJudge(client2),
        checkpoint_path=ckpt,
        name="dev-live",
        dataset_version="ask_qa_v2",
        split="dev",
        runs_dir=tmp_path / "runs",
    )
    assert status2.stopped_reason == "quota_exhausted"
    assert status2.completed_items == 3
    assert status2.newly_evaluated == 1
    assert "Daily quota exhausted" in (status2.error_message or "")

    # Run 3: resumes ONLY item-4, completes all 4 with zero duplicate calls on item-1..3.
    fake3 = FakeLLM(
        [
            _scripted_ask_resp("auth.py", "verify_token"),
            _scripted_entail_resp(),
            _scripted_judge_resp(),
        ]
    )
    client3 = LLMClient(
        provider=fake3, fast_model="fake-fast", strong_model="fake-strong", cache=cache
    )
    engine3 = AskEngine(
        repo=repo,
        code_graph=graph,
        retriever=retriever,
        llm_client=client3,
        repo_name="org/sample",
        enable_python_exec=False,
    )
    status3 = run_resumable_ask_eval(
        items,
        {"org/sample": engine3},
        LLMJudge(client3),
        checkpoint_path=ckpt,
        name="dev-live",
        dataset_version="ask_qa_v2",
        split="dev",
        runs_dir=tmp_path / "runs",
    )
    assert status3.stopped_reason == "completed"
    assert status3.completed_items == 4
    assert status3.newly_evaluated == 1
    assert status3.requests_made == 3
    assert status3.run_record is not None
    assert status3.run_record.metrics.n_items == 4
    assert len(load_checkpoint_entries(ckpt)) == 4

    samples = export_calibration_sample(ckpt, tmp_path / "calib.jsonl", sample_size=3)
    assert len(samples) == 3
    assert all(s.human_score is None for s in samples)
