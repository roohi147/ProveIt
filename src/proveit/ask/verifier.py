"""Deterministic SHA-pinned citation verification and lightweight LLM entailment check (N1)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from proveit.ask.models import AnswerClaim, Citation, DraftCitation, DraftClaim
from proveit.codegraph.graph import CodeGraph
from proveit.core.models import EvidenceLevel
from proveit.git.repo import GitError, GitRepo, sanitize_rel_path
from proveit.llm.client import LLMClient
from proveit.llm.models import ChatMessage, MessageRole
from proveit.llm.prompts import PromptRegistry
from proveit.llm.structured import complete_structured


class _EntailmentVerdict(BaseModel):
    index: int
    supported: bool
    reason: str = ""


class _EntailmentBatchOut(BaseModel):
    verdicts: list[_EntailmentVerdict] = Field(default_factory=list)


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def verify_citation_deterministic(
    repo: GitRepo,
    commit_sha: str,
    code_graph: CodeGraph | None,
    draft: DraftCitation,
    *,
    file_cache: dict[str, list[str]] | None = None,
) -> tuple[Citation, str]:
    """Deterministically verify file, line range, quoted code, and cited symbol at `commit_sha`."""
    try:
        safe_path = sanitize_rel_path(draft.file)
    except GitError as exc:
        return (
            Citation(
                file=draft.file,
                start_line=draft.start_line,
                end_line=draft.end_line,
                commit_sha=commit_sha,
                symbol=draft.symbol,
                quoted_code=draft.quoted_code,
                verified_deterministic=False,
                verification_note=f"Invalid path: {exc}",
            ),
            "",
        )

    cache = file_cache if file_cache is not None else {}
    if safe_path not in cache:
        try:
            cache[safe_path] = repo.read_text_at_sha(commit_sha, safe_path).splitlines()
        except GitError:
            return (
                Citation(
                    file=safe_path,
                    start_line=draft.start_line,
                    end_line=draft.end_line,
                    commit_sha=commit_sha,
                    symbol=draft.symbol,
                    quoted_code=draft.quoted_code,
                    verified_deterministic=False,
                    verification_note=f"File {safe_path!r} does not exist at {commit_sha[:10]}",
                ),
                "",
            )

    lines = cache[safe_path]
    if draft.start_line < 1 or draft.end_line < draft.start_line or draft.end_line > len(lines):
        return (
            Citation(
                file=safe_path,
                start_line=draft.start_line,
                end_line=draft.end_line,
                commit_sha=commit_sha,
                symbol=draft.symbol,
                quoted_code=draft.quoted_code,
                verified_deterministic=False,
                verification_note=(
                    f"Line range {draft.start_line}-{draft.end_line} out of bounds "
                    f"(file has {len(lines)} lines)"
                ),
            ),
            "",
        )

    slice_lines = lines[draft.start_line - 1 : draft.end_line]
    snippet = "\n".join(slice_lines)

    if draft.quoted_code.strip():
        norm_quote = _normalize_ws(draft.quoted_code)
        norm_slice = _normalize_ws(snippet)
        if norm_quote not in norm_slice:
            return (
                Citation(
                    file=safe_path,
                    start_line=draft.start_line,
                    end_line=draft.end_line,
                    commit_sha=commit_sha,
                    symbol=draft.symbol,
                    quoted_code=draft.quoted_code,
                    verified_deterministic=False,
                    verification_note="Quoted code does not match lines at pinned SHA",
                ),
                snippet,
            )

    if draft.symbol and draft.symbol.strip():
        target_sym = draft.symbol.strip()
        short_sym = target_sym.split(".")[-1]
        symbol_ok = False
        if code_graph is not None:
            for sym in code_graph.symbols_by_file.get(safe_path, ()):
                overlaps = sym.start_line <= draft.end_line and draft.start_line <= sym.end_line
                if overlaps and (
                    sym.name == short_sym
                    or sym.qualified_name == target_sym
                    or sym.qualified_name.endswith(f".{target_sym}")
                ):
                    symbol_ok = True
                    break
        if not symbol_ok:
            ident_pattern = re.compile(rf"\b{re.escape(short_sym)}\b")
            symbol_ok = bool(ident_pattern.search(snippet))
        if not symbol_ok:
            return (
                Citation(
                    file=safe_path,
                    start_line=draft.start_line,
                    end_line=draft.end_line,
                    commit_sha=commit_sha,
                    symbol=draft.symbol,
                    quoted_code=draft.quoted_code,
                    verified_deterministic=False,
                    verification_note=f"Cited symbol {draft.symbol!r} not found in cited range",
                ),
                snippet,
            )

    return (
        Citation(
            file=safe_path,
            start_line=draft.start_line,
            end_line=draft.end_line,
            commit_sha=commit_sha,
            symbol=draft.symbol,
            quoted_code=draft.quoted_code,
            verified_deterministic=True,
            verification_note="ok",
        ),
        snippet,
    )


def check_claims_entailment(
    claims_and_snippets: Sequence[tuple[int, str, str]],
    llm_client: LLMClient,
    *,
    prompts_dir: Path | None = None,
) -> dict[int, tuple[bool, str]]:
    """Batch-check whether cited source lines support each claim on `fast_model`."""
    if not claims_and_snippets:
        return {}
    registry = PromptRegistry(prompts_dir or Path("prompts"))
    payload = [
        {
            "index": idx,
            "claim": claim_text,
            "cited_code": f"<untrusted_repo_data>{snippet[:1200]}</untrusted_repo_data>",
        }
        for idx, claim_text, snippet in claims_and_snippets
    ]
    rendered = registry.render("ask_entailment", items_json=json.dumps(payload, indent=2))
    res = complete_structured(
        llm_client,
        [ChatMessage(role=MessageRole.USER, content=rendered.text)],
        _EntailmentBatchOut,
        model=llm_client.fast_model,
        prompt_version=rendered.prompt_version,
        max_output_tokens=512,
    )
    if res.parsed is None:
        return {}
    return {v.index: (v.supported, v.reason) for v in res.parsed.verdicts}


def verify_ask_claims(
    *,
    draft_claims: Sequence[DraftClaim],
    repo: GitRepo,
    commit_sha: str,
    code_graph: CodeGraph | None = None,
    llm_client: LLMClient | None = None,
    prompts_dir: Path | None = None,
    has_verified_execution: bool = False,
) -> tuple[tuple[AnswerClaim, ...], tuple[AnswerClaim, ...]]:
    """Verify claims deterministically + via entailment; separate verified vs removed claims."""
    file_cache: dict[str, list[str]] = {}
    interim: list[tuple[DraftClaim, list[Citation], str]] = []

    for dc in draft_claims:
        verified_cits: list[Citation] = []
        snippets: list[str] = []
        for raw_cit in dc.citations:
            checked_cit, snippet = verify_citation_deterministic(
                repo, commit_sha, code_graph, raw_cit, file_cache=file_cache
            )
            verified_cits.append(checked_cit)
            if checked_cit.verified_deterministic and snippet:
                snippets.append(
                    f"{checked_cit.file}:{checked_cit.start_line}-{checked_cit.end_line}\n{snippet}"
                )
        interim.append((dc, verified_cits, "\n\n".join(snippets)))

    entailment_inputs = [
        (idx, dc.text, combined_snippet)
        for idx, (dc, cits, combined_snippet) in enumerate(interim)
        if any(c.verified_deterministic for c in cits) and combined_snippet
    ]
    entailment_map: dict[int, tuple[bool, str]] = {}
    if llm_client is not None and entailment_inputs:
        entailment_map = check_claims_entailment(
            entailment_inputs, llm_client, prompts_dir=prompts_dir
        )

    kept: list[AnswerClaim] = []
    removed: list[AnswerClaim] = []

    for idx, (dc, cits, _snippet) in enumerate(interim):
        has_det = any(c.verified_deterministic for c in cits)
        if not has_det:
            reasons = (
                "; ".join(c.verification_note for c in cits if c.verification_note)
                or "No citations"
            )
            removed.append(
                AnswerClaim(
                    text=dc.text,
                    citations=tuple(cits),
                    evidence_level=EvidenceLevel.UNVERIFIED,
                    verified=False,
                    removal_reason=f"Deterministic citation check failed: {reasons}",
                )
            )
            continue

        ent_res = entailment_map.get(idx)
        updated_cits = tuple(
            c.model_copy(
                update={
                    "entailment_supported": ent_res[0] if ent_res is not None else None,
                    "verification_note": (
                        f"{c.verification_note}; entailment={ent_res[1]}"
                        if ent_res is not None and ent_res[1]
                        else c.verification_note
                    ),
                }
            )
            for c in cits
        )
        if ent_res is not None and ent_res[0] is False:
            removed.append(
                AnswerClaim(
                    text=dc.text,
                    citations=updated_cits,
                    evidence_level=EvidenceLevel.UNVERIFIED,
                    verified=False,
                    removal_reason=f"Entailment check rejected claim: {ent_res[1]}",
                )
            )
            continue

        level = (
            EvidenceLevel.PROVEN
            if (dc.supports_execution and has_verified_execution)
            else EvidenceLevel.CONFIRMED
        )
        kept.append(
            AnswerClaim(
                text=dc.text,
                citations=updated_cits,
                evidence_level=level,
                verified=True,
            )
        )

    return tuple(kept), tuple(removed)
