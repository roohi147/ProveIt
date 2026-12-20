"""Unit tests for eval metrics, bootstrap CIs, judge calibration, labeling, runner, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from proveit.cli.app import app
from proveit.codegraph import build_code_graph
from proveit.evals import (
    EvalCategory,
    EvalItem,
    EvalSplit,
    EvidenceSpan,
    ItemEvalOutcome,
    LLMJudge,
    RetrievalEvalMode,
    SmokeGateThresholds,
    aggregate_metrics,
    bootstrap_ci,
    compare_runs,
    compute_abstention_metrics,
    compute_item_retrieval_metrics,
    compute_judge_calibration,
    draft_candidates_from_codegraph,
    estimate_eval_requests,
    evaluate_smoke_gate,
    label_candidates_interactive,
    load_dataset,
    load_eval_run,
    percentile,
    run_retrieval_eval,
    save_dataset,
    save_eval_run,
    spans_overlap,
)
from proveit.index import HashEmbedder, IndexStore
from proveit.llm import FakeLLM, LLMClient, LLMResponse
from proveit.retrieval import HybridRetriever


def _sample_items() -> list[EvalItem]:
    return [
        EvalItem(
            id="q1",
            repo="demo/repo",
            license="MIT",
            commit_sha="sha-1",
            question="Where is compute_tax defined?",
            reference_answer="compute_tax is in billing/tax.py:1-2.",
            required_evidence=(EvidenceSpan(file="billing/tax.py", start_line=1, end_line=2),),
            category=EvalCategory.LOCATE,
            split=EvalSplit.DEV,
            approved=True,
            is_smoke=True,
        ),
        EvalItem(
            id="q2",
            repo="demo/repo",
            license="MIT",
            commit_sha="sha-1",
            question="How does apply_discount work?",
            reference_answer="apply_discount calls compute_tax and applies rate.",
            required_evidence=(EvidenceSpan(file="billing/invoice.py", start_line=3, end_line=5),),
            category=EvalCategory.EXPLAIN,
            split=EvalSplit.DEV,
            approved=True,
            is_smoke=True,
        ),
        EvalItem(
            id="q3",
            repo="demo/repo",
            license="MIT",
            commit_sha="sha-1",
            question="Where is Kubernetes pod autoscaling configured?",
            reference_answer="Not present in codebase; must abstain.",
            required_evidence=(),
            category=EvalCategory.UNANSWERABLE,
            split=EvalSplit.DEV,
            approved=True,
        ),
        EvalItem(
            id="q_unapproved",
            repo="demo/repo",
            license="MIT",
            commit_sha="sha-1",
            question="Draft unapproved item",
            reference_answer="Unapproved.",
            required_evidence=(),
            category=EvalCategory.LOCATE,
            split=EvalSplit.DEV,
            approved=False,
        ),
    ]


def test_retrieval_metrics_bootstrap_and_abstention() -> None:
    req = EvidenceSpan(file="a.py", start_line=10, end_line=20)
    assert spans_overlap(req, EvidenceSpan(file="a.py", start_line=15, end_line=25)) is True
    assert spans_overlap(req, EvidenceSpan(file="a.py", start_line=21, end_line=30)) is False
    assert spans_overlap(req, EvidenceSpan(file="b.py", start_line=10, end_line=20)) is False

    recall, rr = compute_item_retrieval_metrics(
        [req],
        [
            EvidenceSpan(file="other.py", start_line=1, end_line=5),
            EvidenceSpan(file="a.py", start_line=12, end_line=18),
        ],
    )
    assert recall == 1.0
    assert rr == 0.5

    assert percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)
    ci = bootstrap_ci([1.0, 0.5, 1.0, 0.0, 1.0], n_boot=200, seed=7)
    assert 0.0 <= ci.low_95 <= ci.mean <= ci.high_95 <= 1.0
    assert ci.n == 5

    items = _sample_items()[:3]
    outcomes = [
        ItemEvalOutcome(
            item_id="q1",
            category=EvalCategory.LOCATE,
            recall_at_k=1.0,
            reciprocal_rank=1.0,
            abstained=False,
            citation_precision=1.0,
            correctness=1.0,
            latency_ms=12.0,
        ),
        ItemEvalOutcome(
            item_id="q2",
            category=EvalCategory.EXPLAIN,
            recall_at_k=1.0,
            reciprocal_rank=0.5,
            abstained=False,
            citation_precision=0.8,
            correctness=0.5,
            latency_ms=18.0,
        ),
        ItemEvalOutcome(
            item_id="q3",
            category=EvalCategory.UNANSWERABLE,
            abstained=True,
            correctness=1.0,
            latency_ms=10.0,
        ),
    ]
    abs_p, abs_r = compute_abstention_metrics(items, outcomes)
    assert abs_p == 1.0
    assert abs_r == 1.0

    agg = aggregate_metrics(items, outcomes)
    assert agg.n_items == 3
    assert agg.n_answerable == 2
    assert agg.n_unanswerable == 1
    assert agg.recall_at_k.mean == 1.0
    assert agg.mrr.mean == 0.75


def test_judge_and_calibration(tmp_path: Path) -> None:
    pdir = tmp_path / "prompts"
    pdir.mkdir()
    (pdir / "eval_judge.v1.j2").write_text(
        "Q: {{ question }} | {{ category }} | {{ reference_answer }} | {{ candidate_answer }}",
        encoding="utf-8",
    )
    fake = FakeLLM(
        [
            LLMResponse(
                provider="fake",
                model="fast",
                content=json.dumps({"score": 2, "reason": "Exact match."}),
            ),
            LLMResponse(
                provider="fake",
                model="fast",
                content="invalid",
            ),
            LLMResponse(
                provider="fake",
                model="fast",
                content="still invalid",
            ),
        ]
    )
    client = LLMClient(provider=fake, fast_model="fast", strong_model="strong")
    judge = LLMJudge(client, prompts_dir=pdir)

    item = _sample_items()[0]
    v1 = judge.score_answer(item, "compute_tax is in billing/tax.py.")
    assert v1.score == 1.0
    assert v1.raw_score == 2

    v_err = judge.score_answer(item, "bad")
    assert v_err.score == 0.0

    cal = compute_judge_calibration([1.0, 0.5, 0.0, 1.0], [1.0, 0.5, 0.0, 0.5])
    assert cal.n_samples == 4
    assert cal.exact_agreement == 0.75
    assert cal.cohens_kappa > 0.5
    assert cal.mae == pytest.approx(0.125)


def test_dataset_approval_gate_and_interactive_labeling(tmp_path: Path) -> None:
    raw_items = _sample_items()
    drafts_path = tmp_path / "drafts.jsonl"
    out_path = tmp_path / "approved.jsonl"
    save_dataset(drafts_path, raw_items)

    # Default load_dataset excludes unapproved items!
    approved_only = load_dataset(drafts_path)
    assert [i.id for i in approved_only] == ["q1", "q2", "q3"]
    smoke_only = load_dataset(drafts_path, smoke_only=True)
    assert [i.id for i in smoke_only] == ["q1", "q2"]

    # Interactive labeling promotes only approved/edited items into out_path.
    all_unapproved = [i.model_copy(update={"approved": False}) for i in raw_items]
    save_dataset(drafts_path, all_unapproved)
    answers = iter(["a", "e", "Updated Q?", "", "r", "s"])
    app_cnt, rej_cnt, skip_cnt = label_candidates_interactive(
        drafts_path,
        out_path,
        input_fn=lambda _p: next(answers),
        output_fn=lambda _msg: None,
    )
    assert (app_cnt, rej_cnt, skip_cnt) == (2, 1, 1)
    saved = load_dataset(out_path)
    assert [i.id for i in saved] == ["q1", "q2"]
    assert saved[1].question == "Updated Q?"

    # Draft candidate generation from CodeGraph
    graph = build_code_graph(
        {
            "billing/tax.py": (
                "def compute_tax(x: float) -> float:\n"
                "    '''Compute 10% tax.'''\n"
                "    return x * 0.1\n"
            ),
            "billing/invoice.py": (
                "from billing.tax import compute_tax\n\n"
                "def apply_discount(x: float) -> float:\n"
                "    '''Apply discount.'''\n"
                "    return compute_tax(x)\n"
            ),
        },
        commit_sha="sha-cg",
    )
    drafted = draft_candidates_from_codegraph(graph, repo_name="demo/repo", license_name="MIT")
    assert drafted
    assert all(not d.approved for d in drafted)
    assert any(d.category == EvalCategory.CROSS_FILE for d in drafted)


def test_retrieval_eval_runner_compare_gate_and_cli(tmp_path: Path) -> None:
    files = {
        "billing/tax.py": (
            "def compute_tax(amount: float) -> float:\n"
            "    '''Compute 10% tax.'''\n"
            "    return amount * 0.1\n"
        ),
        "billing/invoice.py": (
            "from billing.tax import compute_tax\n\n"
            "def apply_discount(subtotal: float, rate: float) -> float:\n"
            "    taxed = compute_tax(subtotal)\n"
            "    return (subtotal + taxed) * (1.0 - rate)\n"
        ),
    }
    graph = build_code_graph(files, commit_sha="sha-1")
    store = IndexStore(tmp_path / "idx.sqlite", HashEmbedder(dimension=64))
    store.index_code_graph(graph)
    retriever = HybridRetriever(store, code_graph=graph)

    items = [i for i in _sample_items() if i.approved]
    rec_bm25 = run_retrieval_eval(
        items,
        {"demo/repo": retriever},
        name="bm25-base",
        dataset_version="test_v1",
        split="dev",
        mode=RetrievalEvalMode.BM25_ONLY,
        k=4,
    )
    rec_hybrid = run_retrieval_eval(
        items,
        {"demo/repo": retriever},
        name="hybrid-rrf",
        dataset_version="test_v1",
        split="dev",
        mode=RetrievalEvalMode.HYBRID_RRF,
        k=4,
    )

    runs_dir = tmp_path / "runs"
    dir_a = save_eval_run(rec_bm25, runs_dir)
    dir_b = save_eval_run(rec_hybrid, runs_dir)
    loaded = load_eval_run(dir_b)
    assert loaded.run_id == rec_hybrid.run_id

    cmp_md = compare_runs(rec_bm25, rec_hybrid)
    assert "Recall@k" in cmp_md
    assert "Delta" in cmp_md

    passed, failures = evaluate_smoke_gate(
        rec_hybrid.metrics, SmokeGateThresholds(min_recall_at_k=0.5, min_mrr=0.4)
    )
    assert passed is True and failures == []

    failed, reasons = evaluate_smoke_gate(
        rec_hybrid.metrics, SmokeGateThresholds(min_recall_at_k=1.1)
    )
    assert failed is False and len(reasons) == 1

    est_reqs, est_cost = estimate_eval_requests(250)
    assert est_reqs == 1000 and est_cost == 0.0

    # CLI checks: smoke, compare, full --yes guard
    runner = CliRunner()
    smoke_res = runner.invoke(app, ["eval", "--smoke", "--smoke-run", str(dir_b / "metrics.json")])
    assert smoke_res.exit_code == 0
    assert "Smoke gate PASSED" in smoke_res.stdout

    cmp_res = runner.invoke(app, ["eval", "compare", str(dir_a), str(dir_b)])
    assert cmp_res.exit_code == 0
    assert "Recall@k" in cmp_res.stdout

    ds_path = tmp_path / "ds.jsonl"
    save_dataset(ds_path, items)
    full_no_yes = runner.invoke(app, ["eval", "--full", "--dataset", str(ds_path)])
    assert full_no_yes.exit_code == 2
    full_yes = runner.invoke(app, ["eval", "--full", "--dataset", str(ds_path), "--yes"])
    assert full_yes.exit_code == 0
