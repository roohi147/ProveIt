"""Per-repo Trust Score (`proveit bench --repo .`): Review + Ask self-evaluation & badge."""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from html import escape
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from proveit.ask.models import DraftCitation
from proveit.ask.pipeline import AskEngine
from proveit.ask.verifier import verify_citation_deterministic
from proveit.bench.models import BenchCase, BenchRunSummary
from proveit.bench.mutation import build_clean_comment_cases, build_mutation_cases
from proveit.bench.runner import build_offline_scripted_llm, run_bench_suite
from proveit.bench.szz import mine_clean_commits, mine_szz_cases
from proveit.codegraph.graph import CodeGraph, build_code_graph_from_repo
from proveit.core.config import ProveItConfig
from proveit.core.review_orchestrator import ReviewSandbox
from proveit.evals.dataset import draft_candidates_from_codegraph
from proveit.evals.metrics import bootstrap_ci, compute_item_retrieval_metrics
from proveit.evals.models import ConfidenceInterval, EvalItem, EvidenceSpan
from proveit.git.repo import GitRepo
from proveit.index import Embedder, FastEmbedder, HashEmbedder, IndexStore
from proveit.llm.client import LLMClient
from proveit.retrieval import HybridRetriever


class AskTrustItemResult(BaseModel):
    """Measured Ask outcome on one auto-generated docstring/codebase question."""

    model_config = ConfigDict(frozen=True)

    item_id: str
    category: str
    question: str
    recall_at_k: float
    mrr: float
    citation_verified_rate: float
    claims_verified: int
    claims_total: int
    latency_ms: float


class AskTrustSummary(BaseModel):
    """Aggregated Ask reliability metrics on the target repository."""

    model_config = ConfigDict(frozen=True)

    questions_total: int
    retrieval_recall: float
    retrieval_recall_ci: ConfidenceInterval
    mrr: float
    citation_verified_rate: float
    citation_ci: ConfidenceInterval
    mean_latency_ms: float
    mode_label: str = "deterministic-citation-check"
    items: tuple[AskTrustItemResult, ...] = ()


class TrustReport(BaseModel):
    """Complete per-repo ProveIt Trust Score combining Review + Ask evaluations (N7)."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    repo_name: str
    commit_sha: str
    generated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    provider_label: str
    trust_score: int = Field(ge=0, le=100)
    review_score: int = Field(ge=0, le=100)
    ask_score: int = Field(ge=0, le=100)
    tier: str
    review_summary: BenchRunSummary
    ask_summary: AskTrustSummary
    badge_svg: str
    badge_markdown: str
    warnings: tuple[str, ...] = ()


def _score_color(score: int) -> str:
    if score >= 85:
        return "#2ea043"
    if score >= 65:
        return "#d29922"
    return "#cf222e"


def _score_tier(score: int) -> str:
    if score >= 85:
        return "High"
    if score >= 65:
        return "Moderate"
    return "Needs Calibration"


def render_trust_badge_svg(score: int, *, label: str = "ProveIt Trust") -> str:
    """Render a crisp local Shields-style SVG badge for the repository Trust Score."""
    value_text = f"{score}/100"
    left_w = max(84, 14 + len(label) * 7)
    right_w = max(56, 14 + len(value_text) * 7)
    total_w = left_w + right_w
    color = _score_color(score)
    safe_label = escape(label)
    safe_value = escape(value_text)
    left_x = left_w / 2.0
    right_x = left_w + right_w / 2.0
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="20" '
        f'role="img" aria-label="{safe_label}: {safe_value}">\n'
        f'  <linearGradient id="s" x2="0" y2="100%">\n'
        f'    <stop offset="0" stop-color="#bbb" stop-opacity=".1"/>\n'
        f'    <stop offset="1" stop-opacity=".1"/>\n'
        f"  </linearGradient>\n"
        f'  <clipPath id="r"><rect width="{total_w}" height="20" rx="3" fill="#fff"/></clipPath>\n'
        f'  <g clip-path="url(#r)">\n'
        f'    <rect width="{left_w}" height="20" fill="#555"/>\n'
        f'    <rect x="{left_w}" width="{right_w}" height="20" fill="{color}"/>\n'
        f'    <rect width="{total_w}" height="20" fill="url(#s)"/>\n'
        f"  </g>\n"
        f'  <g fill="#fff" text-anchor="middle" '
        f'font-family="Verdana,Geneva,DejaVu Sans,sans-serif" font-size="11">\n'
        f'    <text x="{left_x:.1f}" y="14">{safe_label}</text>\n'
        f'    <text x="{right_x:.1f}" y="14" font-weight="bold">{safe_value}</text>\n'
        f"  </g>\n"
        f"</svg>\n"
    )


def _eval_ask_on_repo(
    *,
    repo: GitRepo,
    graph: CodeGraph,
    sha: str,
    repo_name: str,
    license_name: str,
    max_questions: int = 12,
    hash_embed: bool = False,
    ask_llm_factory: Callable[[], LLMClient] | None = None,
) -> AskTrustSummary:
    raw_items: list[EvalItem] = draft_candidates_from_codegraph(
        graph,
        repo_name=repo_name,
        license_name=license_name,
        max_per_category=max(2, (max_questions + 2) // 3),
    )
    # Prioritize explain (docstring-backed) + locate + cross-file within max_questions.
    explain_items = [i for i in raw_items if i.category.value == "explain"]
    other_items = [i for i in raw_items if i.category.value != "explain"]
    selected = [*explain_items[: max(1, max_questions // 2)], *other_items][:max_questions]

    embedder: Embedder = HashEmbedder() if hash_embed else FastEmbedder()
    with tempfile.TemporaryDirectory(prefix="proveit-trust-idx-") as tmp_dir:
        db_path = Path(tmp_dir) / "index.sqlite"
        store = IndexStore(db_path, embedder)
        store.index_code_graph(graph)
        retriever = HybridRetriever(store, code_graph=graph)

        results: list[AskTrustItemResult] = []
        file_cache: dict[str, list[str]] = {}
        for item in selected:
            t0 = time.perf_counter()
            ret = retriever.retrieve(item.question, commit_sha=sha)
            packed_chunks = [rc.chunk for rc in ret.packed.items]
            retrieved_spans = tuple(
                EvidenceSpan(file=c.file, start_line=c.start_line, end_line=c.end_line)
                for c in packed_chunks
            )
            rec, rr = compute_item_retrieval_metrics(item.required_evidence, retrieved_spans)

            if ask_llm_factory is not None:
                engine = AskEngine(
                    repo=repo,
                    code_graph=graph,
                    retriever=retriever,
                    llm_client=ask_llm_factory(),
                    sandbox=None,
                    repo_name=repo_name,
                )
                ans = engine.ask(item.question, commit_sha=sha)
                total_c = ans.claims_total_count
                verified_c = ans.claims_verified_count
            else:
                # Deterministic self-check verifying top retrieved symbol citation against SHA.
                verified_c = 0
                total_c = 0
                if packed_chunks:
                    top_chunk = packed_chunks[0]
                    snippet_lines = top_chunk.text.splitlines()
                    quoted = snippet_lines[0].strip() if snippet_lines else ""
                    sym_at = graph.symbol_at_line(top_chunk.file, top_chunk.start_line)
                    draft = DraftCitation(
                        file=top_chunk.file,
                        start_line=top_chunk.start_line,
                        end_line=top_chunk.end_line,
                        symbol=sym_at.name if sym_at is not None else None,
                        quoted_code=quoted,
                    )
                    cit, _ = verify_citation_deterministic(
                        repo, sha, graph, draft, file_cache=file_cache
                    )
                    total_c = 1
                    verified_c = 1 if cit.verified_deterministic else 0
            cv_rate = (verified_c / total_c) if total_c > 0 else 0.0
            lat_ms = (time.perf_counter() - t0) * 1000.0
            results.append(
                AskTrustItemResult(
                    item_id=item.id,
                    category=item.category.value,
                    question=item.question,
                    recall_at_k=rec,
                    mrr=rr,
                    citation_verified_rate=cv_rate,
                    claims_verified=verified_c,
                    claims_total=total_c,
                    latency_ms=round(lat_ms, 2),
                )
            )

    recall_ci = bootstrap_ci([r.recall_at_k for r in results])
    cit_ci = bootstrap_ci([r.citation_verified_rate for r in results])
    mean_mrr = (sum(r.mrr for r in results) / len(results)) if results else 0.0
    mean_lat = (sum(r.latency_ms for r in results) / len(results)) if results else 0.0
    return AskTrustSummary(
        questions_total=len(results),
        retrieval_recall=round(recall_ci.mean, 4),
        retrieval_recall_ci=recall_ci,
        mrr=round(mean_mrr, 4),
        citation_verified_rate=round(cit_ci.mean, 4),
        citation_ci=cit_ci,
        mean_latency_ms=round(mean_lat, 2),
        mode_label="live-ask-agent" if ask_llm_factory else "deterministic-citation-check",
        items=tuple(results),
    )


def run_repo_trust_bench(
    repo_path: Path,
    *,
    repo_name: str | None = None,
    license_name: str = "Unknown",
    rev: str = "HEAD",
    max_szz: int = 4,
    max_mutations: int = 6,
    max_clean: int = 3,
    max_ask_questions: int = 12,
    hash_embed: bool = False,
    llm_factory: Callable[[BenchCase], LLMClient] | None = None,
    ask_llm_factory: Callable[[], LLMClient] | None = None,
    sandbox: ReviewSandbox | None = None,
    config: ProveItConfig | None = None,
    prompts_dir: Path | None = None,
    provider_label: str = "offline-scripted-pipeline (0 live LLM calls)",
    run_ablations: bool = False,
    badge_rel_path: str = "trust_badge.svg",
) -> TrustReport:
    """Measure ProveIt Review + Ask reliability directly on a user's repository (N7)."""
    repo = GitRepo(repo_path)
    sha = repo.resolve_ref(rev)
    slug = repo_name or repo.root.name
    graph = build_code_graph_from_repo(repo, sha)

    szz_cases, warnings = mine_szz_cases(
        repo,
        repo_name=slug,
        license_name=license_name,
        rev=sha,
        max_commits=120,
        max_cases=max_szz,
    )
    mut_cases = build_mutation_cases(
        repo,
        graph,
        repo_name=slug,
        license_name=license_name,
        max_cases=max_mutations,
    )
    clean_cases = mine_clean_commits(
        repo,
        repo_name=slug,
        license_name=license_name,
        rev=sha,
        max_commits=100,
        max_cases=max_clean,
        exclude_shas={c.head_sha for c in szz_cases},
    )
    if len(clean_cases) < max_clean:
        clean_cases.extend(
            build_clean_comment_cases(
                repo,
                graph,
                repo_name=slug,
                license_name=license_name,
                max_cases=max_clean - len(clean_cases),
            )
        )

    review_cases: list[BenchCase] = [*szz_cases, *mut_cases, *clean_cases]
    review_summary = run_bench_suite(
        review_cases,
        run_id=f"trust-{slug.replace('/', '_')}-{sha[:8]}",
        manifest_name=slug,
        llm_factory=llm_factory or build_offline_scripted_llm,
        sandbox=sandbox,
        config=config,
        prompts_dir=prompts_dir,
        provider_label=provider_label,
        run_ablations=run_ablations,
    )
    ask_summary = _eval_ask_on_repo(
        repo=repo,
        graph=graph,
        sha=sha,
        repo_name=slug,
        license_name=license_name,
        max_questions=max_ask_questions,
        hash_embed=hash_embed,
        ask_llm_factory=ask_llm_factory,
    )

    rev_ov = review_summary.overall
    rev_raw = 0.6 * rev_ov.recall + 0.4 * max(0.0, 1.0 - min(rev_ov.fp_per_clean_pr, 1.0))
    ask_raw = 0.6 * ask_summary.retrieval_recall + 0.4 * ask_summary.citation_verified_rate
    review_score = round(max(0.0, min(100.0, rev_raw * 100.0)))
    ask_score = round(max(0.0, min(100.0, ask_raw * 100.0)))
    trust_score = round(0.5 * review_score + 0.5 * ask_score)
    tier = _score_tier(trust_score)
    badge_svg = render_trust_badge_svg(trust_score)
    badge_md = f"![ProveIt Trust Score ({trust_score}/100)]({badge_rel_path})"

    return TrustReport(
        repo_name=slug,
        commit_sha=sha,
        provider_label=provider_label,
        trust_score=trust_score,
        review_score=review_score,
        ask_score=ask_score,
        tier=tier,
        review_summary=review_summary,
        ask_summary=ask_summary,
        badge_svg=badge_svg,
        badge_markdown=badge_md,
        warnings=tuple(warnings),
    )


def render_trust_report_markdown(report: TrustReport) -> str:
    """Render per-repo Markdown Trust Report with Review + Ask scores & badge snippet."""
    rv = report.review_summary.overall
    ak = report.ask_summary
    lines = [
        f"# ProveIt Trust Report: `{report.repo_name}`",
        "",
        report.badge_markdown,
        "",
        (
            f"- **Commit SHA:** `{report.commit_sha[:12]}` | "
            f"**Provider Mode:** `{report.provider_label}`"
        ),
        (
            f"- **Composite Trust Score:** **`{report.trust_score}/100`** ({report.tier}) — "
            f"Review `{report.review_score}/100`, Ask `{report.ask_score}/100`"
        ),
        "",
        "## Review Self-Check (SZZ + AST Mutations + Clean Commits)",
        "",
        "| Metric | Value | 95% Bootstrap CI | Sample |",
        "|---|---:|---:|---:|",
        (
            f"| Bug Recall (`±{report.review_summary.tolerance_lines}L`) | `{rv.recall:.4f}` | "
            f"`[{rv.recall_ci.low_95:.4f}, {rv.recall_ci.high_95:.4f}]` | `n={rv.bug_cases}` |"
        ),
        (
            f"| FP / Clean PR | `{rv.fp_per_clean_pr:.4f}` | "
            f"`[{rv.fp_ci.low_95:.4f}, {rv.fp_ci.high_95:.4f}]` | `n={rv.clean_cases}` |"
        ),
        f"| % PROVEN (bug cases) | `{rv.proven_rate:.4f}` | — | `n={rv.bug_cases}` |",
        (
            f"| Hallucination Discard Rate | `{rv.hallucination_discard_rate:.4f}` | "
            f"— | `n={rv.cases}` |"
        ),
        "",
        "## Ask Self-Check (Docstring + Code Graph Questions)",
        "",
        "| Metric | Value | 95% Bootstrap CI | Sample |",
        "|---|---:|---:|---:|",
        (
            f"| Retrieval Recall@k | `{ak.retrieval_recall:.4f}` | "
            f"`[{ak.retrieval_recall_ci.low_95:.4f}, {ak.retrieval_recall_ci.high_95:.4f}]` | "
            f"`n={ak.questions_total}` |"
        ),
        f"| Mean Reciprocal Rank (MRR) | `{ak.mrr:.4f}` | — | `n={ak.questions_total}` |",
        (
            f"| Citation Verified Rate | `{ak.citation_verified_rate:.4f}` | "
            f"`[{ak.citation_ci.low_95:.4f}, {ak.citation_ci.high_95:.4f}]` | "
            f"`n={ak.questions_total}` |"
        ),
        (
            f"| Mean Ask Retrieval Latency | `{ak.mean_latency_ms:.1f} ms` | "
            f"— | `n={ak.questions_total}` |"
        ),
        "",
        "## README Badge Snippet",
        "",
        "```markdown",
        report.badge_markdown,
        "```",
    ]
    if report.warnings:
        lines.extend(["", "## Repository History Notes", ""])
        for w in report.warnings:
            lines.append(f"- {w}")

    lines.extend(["", "## Honest Limitations", ""])
    for lim in report.review_summary.limitations:
        lines.append(f"- {lim}")
    lines.append(
        "- Ask self-check questions are auto-generated from the repo's own symbols and docstrings "
        "(locate/explain/cross-file) and measure retrieval + deterministic citation grounding."
    )
    lines.append("")
    return "\n".join(lines)


def save_trust_report(report: TrustReport, out_dir: Path) -> tuple[Path, Path, Path]:
    """Persist `trust_metrics.json`, `trust_report.md`, and `trust_badge.svg` in `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "trust_metrics.json"
    md_path = out_dir / "trust_report.md"
    svg_path = out_dir / "trust_badge.svg"
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_trust_report_markdown(report), encoding="utf-8")
    svg_path.write_text(report.badge_svg, encoding="utf-8")
    return json_path, md_path, svg_path
