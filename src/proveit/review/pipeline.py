"""Review candidate generation pipeline: diff -> blast radius -> retrieval -> guard -> rank."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from proveit.codegraph.graph import CodeGraph, build_code_graph_from_repo
from proveit.codegraph.models import BlastRadiusReport
from proveit.core.models import EvidenceLevel
from proveit.git.filters import FilterConfig
from proveit.git.models import ChangeKind, DiffLineKind, FileDiff
from proveit.git.repo import GitError, GitRepo
from proveit.llm.client import LLMClient
from proveit.llm.models import ChatMessage, MessageRole
from proveit.llm.prompts import PromptRegistry
from proveit.llm.structured import complete_structured
from proveit.retrieval.models import RetrievalResult
from proveit.retrieval.pipeline import HybridRetriever
from proveit.review.fingerprint import compute_finding_fingerprint
from proveit.review.guard import filter_hallucinated_findings
from proveit.review.models import (
    DEFAULT_REVIEW_CATEGORIES,
    DiffSide,
    DraftReviewResponse,
    ReviewCategory,
    ReviewFinding,
    ReviewPrepareResult,
)
from proveit.review.ranker import dedupe_and_rank_findings
from proveit.security.redaction import redact_text


def wrap_untrusted_pr_data(source: str, text: str) -> str:
    """Delimit untrusted PR metadata, diff text, and repo context with secret redaction."""
    safe_text = redact_text(text).replace("</untrusted_pr_data>", "&lt;/untrusted_pr_data&gt;")
    return f'<untrusted_pr_data source="{source}">\n{safe_text}\n</untrusted_pr_data>'


def format_annotated_diffs(
    diffs: Sequence[FileDiff],
    *,
    max_diff_chars: int = 60_000,
    max_files: int = 40,
) -> tuple[str, bool, str]:
    """Render unified diffs with explicit `[L<line>]` coordinates and size enforcement."""
    sections: list[str] = []
    total_chars = 0
    capped = False
    cap_reasons: list[str] = []

    kept_diffs = list(diffs[:max_files])
    if len(diffs) > max_files:
        capped = True
        cap_reasons.append(
            f"truncated {len(diffs) - max_files} file(s) beyond max_files={max_files}"
        )

    for fd in kept_diffs:
        display_path = fd.new_path or fd.old_path or "<unknown>"
        header = f"=== {display_path} ({fd.change_kind.value}) ==="
        file_lines = [header]
        for hunk in fd.hunks:
            file_lines.append(
                f"@@ -{hunk.old_start},{hunk.old_length} +{hunk.new_start},{hunk.new_length} @@"
            )
            for dl in hunk.lines:
                if dl.kind == DiffLineKind.ADDED:
                    file_lines.append(f"+[L{dl.new_line}] {dl.text}")
                elif dl.kind == DiffLineKind.REMOVED:
                    file_lines.append(f"-[base L{dl.old_line}] {dl.text}")
                else:
                    file_lines.append(f" [L{dl.new_line}] {dl.text}")
        block = "\n".join(file_lines)
        if total_chars + len(block) > max_diff_chars and sections:
            capped = True
            cap_reasons.append(f"diff size cap ({max_diff_chars} chars) reached")
            break
        sections.append(block)
        total_chars += len(block)

    return "\n\n".join(sections), capped, "; ".join(cap_reasons)


def format_blast_radius_summary(report: BlastRadiusReport) -> str:
    """Render impacted symbols, callers, and mapped test files concisely."""
    if not report.impacted_symbols and not report.caller_edges and not report.related_tests:
        return "No impacted code-graph symbols detected in diff."
    parts: list[str] = []
    if report.impacted_symbols:
        sym_list = ", ".join(
            f"{s.file}:{s.start_line} {s.qualified_name}" for s in report.impacted_symbols[:12]
        )
        parts.append(f"Impacted symbols ({len(report.impacted_symbols)}): {sym_list}")
    if report.caller_edges:
        callers = ", ".join(
            f"{c.caller_file}:{c.line} ({c.caller_name} -> {c.callee_name})"
            for c in report.caller_edges[:15]
        )
        parts.append(f"Direct callers ({len(report.caller_edges)}): {callers}")
    if report.related_tests:
        parts.append(
            f"Related test files ({len(report.related_tests)}): "
            + ", ".join(report.related_tests[:12])
        )
    return "\n".join(parts)


class ReviewConfig(BaseModel):
    """Configuration controlling diff sizing, categories, and review retrieval context."""

    model_config = ConfigDict(frozen=True)

    context_lines: int = 3
    max_diff_chars: int = 60_000
    max_files: int = 40
    allowed_categories: tuple[ReviewCategory, ...] = DEFAULT_REVIEW_CATEGORIES
    allow_non_diff_files: bool = False
    use_merge_base: bool = True
    max_output_tokens: int = 2000
    filter_config: FilterConfig = Field(default_factory=FilterConfig)


class ReviewFindingsEngine:
    """Generates candidate review findings with blast radius, retrieval, and verification."""

    def __init__(
        self,
        *,
        repo: GitRepo,
        llm_client: LLMClient,
        retriever: HybridRetriever | None = None,
        head_graph: CodeGraph | None = None,
        prompts_dir: Path | None = None,
        config: ReviewConfig | None = None,
    ) -> None:
        self.repo = repo
        self.llm_client = llm_client
        self.retriever = retriever
        self.head_graph = head_graph
        self.prompts_dir = prompts_dir or Path("prompts")
        self.config = config or ReviewConfig()
        self._registry = PromptRegistry(self.prompts_dir)

    def prepare(
        self,
        *,
        base_ref: str,
        head_ref: str = "HEAD",
        pr_title: str = "",
        pr_body: str = "",
    ) -> ReviewPrepareResult:
        """Ingest diff, build context + blast radius, generate candidates, guard, and rank."""
        t_start = time.perf_counter()
        base_sha = self.repo.resolve_ref(base_ref)
        head_sha = self.repo.resolve_ref(head_ref)
        effective_base = base_sha
        if self.config.use_merge_base and base_sha != head_sha:
            try:
                effective_base = self.repo.merge_base(base_sha, head_sha)
            except GitError:
                effective_base = base_sha

        summary = self.repo.diff_files(
            effective_base,
            head_sha,
            filter_config=self.config.filter_config,
            context_lines=self.config.context_lines,
        )

        head_graph = self.head_graph
        if head_graph is None or head_graph.commit_sha != head_sha:
            head_graph = build_code_graph_from_repo(self.repo, head_sha)

        if not summary.files:
            return ReviewPrepareResult(
                base_sha=base_sha,
                head_sha=head_sha,
                merge_base_sha=effective_base,
                pr_summary="No reviewable file changes after diff filtering.",
                diffs=(),
                skipped_files=summary.skipped,
                blast_radius=BlastRadiusReport(
                    impacted_symbols=(), caller_edges=(), related_tests=()
                ),
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
            )

        changed_lines_by_file: dict[str, list[int]] = {}
        changed_line_sets: dict[str, set[int]] = {}
        head_paths: list[str] = []
        base_paths: list[str] = []

        for fd in summary.files:
            if fd.new_path is not None and fd.change_kind != ChangeKind.DELETED:
                norm_new = fd.new_path.replace("\\", "/")
                head_paths.append(norm_new)
                touched: set[int] = set(fd.added_new_lines())
                for hunk in fd.hunks:
                    has_removed = any(dl.kind == DiffLineKind.REMOVED for dl in hunk.lines)
                    if has_removed:
                        for dl in hunk.lines:
                            if dl.new_line is not None:
                                touched.add(dl.new_line)
                changed_line_sets[norm_new] = touched
                changed_lines_by_file[norm_new] = sorted(touched) if touched else [1]
            if fd.old_path is not None and fd.change_kind != ChangeKind.ADDED:
                base_paths.append(fd.old_path.replace("\\", "/"))

        blast_report = head_graph.blast_radius(changed_lines_by_file)

        # Related code & test retrieval (N6).
        retrieval_res: RetrievalResult | None = None
        if self.retriever is not None:
            symbol_names = [s.name for s in blast_report.impacted_symbols[:8]]
            query_parts = [*head_paths[:8], *symbol_names, *blast_report.related_tests[:4]]
            query = " ".join(dict.fromkeys(query_parts))
            if query:
                retrieval_res = self.retriever.retrieve(query, head_sha)

        annotated_diff, size_capped, cap_msg = format_annotated_diffs(
            summary.files,
            max_diff_chars=self.config.max_diff_chars,
            max_files=self.config.max_files,
        )

        head_texts = self.repo.read_files_at_sha(head_sha, list(dict.fromkeys(head_paths)))
        base_texts = self.repo.read_files_at_sha(effective_base, list(dict.fromkeys(base_paths)))

        sys_rendered = self._registry.render(
            "review_candidates",
            base_sha=effective_base,
            head_sha=head_sha,
        )

        user_sections: list[str] = []
        if pr_title or pr_body:
            meta = f"Title: {pr_title}\n\nDescription:\n{pr_body}".strip()
            user_sections.append(wrap_untrusted_pr_data("pr_metadata", meta))
        user_sections.append(
            wrap_untrusted_pr_data("blast_radius", format_blast_radius_summary(blast_report))
        )
        user_sections.append(wrap_untrusted_pr_data("annotated_diff", annotated_diff))
        if retrieval_res is not None and retrieval_res.packed.context_text:
            user_sections.append(
                wrap_untrusted_pr_data("related_context", retrieval_res.packed.context_text)
            )
        user_prompt = "\n\n".join(user_sections)

        structured = complete_structured(
            self.llm_client,
            [
                ChatMessage(role=MessageRole.SYSTEM, content=sys_rendered.text),
                ChatMessage(role=MessageRole.USER, content=user_prompt),
            ],
            DraftReviewResponse,
            model=self.llm_client.strong_model,
            prompt_version=sys_rendered.prompt_version,
            max_output_tokens=self.config.max_output_tokens,
        )

        draft_resp = structured.parsed or DraftReviewResponse()
        kept_pairs, discarded = filter_hallucinated_findings(
            draft_resp.findings,
            diffs=summary.files,
            head_texts=head_texts,
            base_texts=base_texts,
            code_graph=head_graph,
            allowed_categories=self.config.allowed_categories,
            allow_non_diff_files=self.config.allow_non_diff_files,
        )

        built_findings: list[ReviewFinding] = []
        for draft, category in kept_pairs:
            norm_file = draft.file.replace("\\", "/")
            line_set = changed_line_sets.get(norm_file, set())
            in_hunk = draft.side == DiffSide.HEAD and any(
                ln in line_set for ln in range(draft.start_line, draft.end_line + 1)
            )
            sym_obj = (
                head_graph.symbol_at_line(norm_file, draft.start_line)
                if draft.side == DiffSide.HEAD
                else None
            )
            sym_name = draft.symbol or (sym_obj.name if sym_obj is not None else None)
            callers_count = len(head_graph.callers_of(sym_obj.symbol_id)) if sym_obj else 0
            tests_count = len(head_graph.tests_for(norm_file, sym_name))

            fp = compute_finding_fingerprint(
                file=norm_file,
                category=category,
                symbol=sym_name,
                quoted_snippet=draft.quoted_snippet,
                title=draft.title,
            )
            built_findings.append(
                ReviewFinding(
                    fingerprint=fp,
                    title=draft.title.strip(),
                    category=category,
                    severity=draft.severity,
                    file=norm_file,
                    start_line=draft.start_line,
                    end_line=draft.end_line,
                    side=draft.side,
                    symbol=sym_name,
                    quoted_snippet=draft.quoted_snippet,
                    summary=draft.summary.strip(),
                    suggested_fix=draft.suggested_fix.strip(),
                    expected_failure_mode=draft.expected_failure_mode.strip(),
                    needs_proof=draft.needs_proof,
                    confidence=draft.confidence,
                    evidence_level=EvidenceLevel.UNVERIFIED,
                    in_diff_hunk=in_hunk,
                    blast_radius_callers=callers_count,
                    blast_radius_tests=tests_count,
                    prompt_version=sys_rendered.prompt_version,
                )
            )

        ranked = dedupe_and_rank_findings(built_findings)
        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 3)

        total_tokens = sum(resp.usage.total_tokens for resp in structured.responses)
        cost_usd = round(sum(resp.cost_usd for resp in structured.responses), 8)
        return ReviewPrepareResult(
            base_sha=base_sha,
            head_sha=head_sha,
            merge_base_sha=effective_base,
            pr_summary=draft_resp.pr_summary.strip(),
            diffs=summary.files,
            skipped_files=summary.skipped,
            size_capped=size_capped,
            size_cap_message=cap_msg,
            blast_radius=blast_report,
            retrieved_context=retrieval_res,
            findings=tuple(ranked),
            discarded=tuple(discarded),
            raw_candidates_count=len(draft_resp.findings),
            deduped_count=max(0, len(built_findings) - len(ranked)),
            prompt_version=sys_rendered.prompt_version,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            latency_ms=elapsed_ms,
        )
