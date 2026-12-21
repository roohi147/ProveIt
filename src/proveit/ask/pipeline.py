"""Ask pipeline orchestrating retrieval, tool loop, verification, execution, and abstention."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from proveit.agent.loop import AgentLoop
from proveit.agent.models import AgentLimits
from proveit.agent.tools import (
    ToolRegistry,
    build_ask_tool_registry,
    wrap_untrusted_tool_output,
)
from proveit.agent.trace import TraceStore
from proveit.ask.cache import DEFAULT_SEMANTIC_CACHE_THRESHOLD, SemanticAskCache
from proveit.ask.models import (
    AnswerClaim,
    AskResult,
    DraftAskResponse,
    ExecutedCheck,
    StageLatencies,
)
from proveit.ask.verifier import verify_ask_claims
from proveit.codegraph.graph import CodeGraph
from proveit.git.repo import GitRepo
from proveit.llm.client import LLMClient
from proveit.llm.models import (
    BudgetExceededError,
    ChatMessage,
    LLMRequest,
    LocalOnlyViolationError,
    MessageRole,
    ProviderRateLimitError,
)
from proveit.llm.prompts import PromptRegistry
from proveit.llm.structured import extract_json_payload
from proveit.retrieval.pipeline import HybridRetriever
from proveit.sandbox.runner import DockerSandboxRunner
from proveit.security.redaction import redact_text


def format_citation_link(
    file_path: str,
    start_line: int,
    end_line: int,
    commit_sha: str,
    *,
    github_repo: str | None = None,
) -> str:
    """Format a clickable SHA-pinned citation link (GitHub permalink or local `file:line`)."""
    label = f"{file_path}:{start_line}-{end_line}"
    if github_repo:
        url = f"https://github.com/{github_repo}/blob/{commit_sha}/{file_path}#L{start_line}-L{end_line}"
        return f"[{label}]({url})"
    return f"`{label}` (`{commit_sha[:10]}`)"


def render_ask_markdown(
    *,
    body_markdown: str,
    claims: Sequence[AnswerClaim],
    removed_claims: Sequence[AnswerClaim],
    executed_checks: Sequence[ExecutedCheck],
    abstained: bool,
    searched_for: Sequence[str],
    commit_sha: str,
    github_repo: str | None = None,
    execution_impossible_reason: str = "",
) -> str:
    """Render verified Ask Markdown with citation links, execution blocks, and abstention notes."""
    sections: list[str] = []
    if abstained:
        sections.append("I couldn't find sufficient verified evidence for this in the codebase.")
        if searched_for:
            searched_lines = "\n".join(f"- `{q}`" for q in searched_for)
            sections.append(f"### What I searched\n{searched_lines}")
        if removed_claims:
            sections.append(
                f"*(Filtered out {len(removed_claims)} unverified claim(s) "
                "lacking citation support.)*"
            )
        return "\n\n".join(sections)

    if body_markdown.strip():
        sections.append(body_markdown.strip())

    if claims:
        claim_lines: list[str] = ["### Verified Claims"]
        for idx, claim in enumerate(claims, start=1):
            cits = ", ".join(
                format_citation_link(
                    c.file,
                    c.start_line,
                    c.end_line,
                    commit_sha,
                    github_repo=github_repo,
                )
                for c in claim.citations
                if c.verified_deterministic
            )
            claim_lines.append(f"{idx}. **[{claim.evidence_level.value}]** {claim.text} ({cits})")
        sections.append("\n".join(claim_lines))

    if removed_claims:
        sections.append(
            f"> Note: {len(removed_claims)} unsupported claim(s) "
            "were removed by the citation verifier."
        )

    for chk in executed_checks:
        if chk.verified_by_execution:
            sections.append(
                "✅ **Verified by execution** (sandbox `--network none`)\n"
                f"```python\n{chk.snippet.strip()}\n```\n"
                f"Observed stdout:\n```text\n{chk.stdout.strip() or '(empty)'}\n```"
            )
        elif chk.impossible_reason or execution_impossible_reason:
            why = chk.impossible_reason or execution_impossible_reason
            sections.append(f"**Execution check skipped/failed:** {why}")

    if not executed_checks and execution_impossible_reason.strip():
        sections.append(f"**Execution check not run:** {execution_impossible_reason.strip()}")

    total_c = len(claims) + len(removed_claims)
    sections.append(f"**{len(claims)}/{total_c} claims verified** at commit `{commit_sha[:10]}`.")
    return redact_text("\n\n".join(sections))


class AskEngine:
    """High-level Ask pipeline combining HybridRetriever, AgentLoop, verifier, and sandbox."""

    def __init__(
        self,
        *,
        repo: GitRepo,
        code_graph: CodeGraph,
        retriever: HybridRetriever,
        llm_client: LLMClient,
        sandbox: DockerSandboxRunner | None = None,
        limits: AgentLimits | None = None,
        trace_store: TraceStore | None = None,
        prompts_dir: Path | None = None,
        repo_name: str = "local/repo",
        github_repo: str | None = None,
        run_entailment: bool = True,
        enable_python_exec: bool = True,
        semantic_cache: SemanticAskCache | None = None,
        semantic_cache_threshold: float = DEFAULT_SEMANTIC_CACHE_THRESHOLD,
    ) -> None:
        self.repo = repo
        self.code_graph = code_graph
        self.retriever = retriever
        self.llm_client = llm_client
        self.sandbox = sandbox
        self.limits = limits or AgentLimits()
        self.trace_store = trace_store
        self.prompts_dir = prompts_dir or Path("prompts")
        self.repo_name = repo_name
        self.github_repo = github_repo
        self.run_entailment = run_entailment
        self.enable_python_exec = enable_python_exec
        self.semantic_cache = semantic_cache
        self.semantic_cache_threshold = semantic_cache_threshold
        self._registry = PromptRegistry(self.prompts_dir)

    def _parse_draft(self, raw_content: str, question: str) -> DraftAskResponse:
        if not raw_content.strip():
            return DraftAskResponse(
                answer_markdown="",
                claims=(),
                abstained=True,
                confidence=0.0,
            )
        payload = extract_json_payload(raw_content)
        try:
            return DraftAskResponse.model_validate_json(payload)
        except (ValidationError, ValueError, json.JSONDecodeError) as first_err:
            # One structured repair attempt if agent final text wasn't valid JSON.
            schema = DraftAskResponse.model_json_schema()
            repair_req = LLMRequest(
                model=self.llm_client.fast_model,
                messages=(
                    ChatMessage(role=MessageRole.ASSISTANT, content=raw_content),
                    ChatMessage(
                        role=MessageRole.USER,
                        content=(
                            f"Reformat your answer for question {question!r} strictly as JSON "
                            f"matching DraftAskResponse schema (error: {first_err}):\n"
                            f"{json.dumps(schema)}"
                        ),
                    ),
                ),
                json_schema=schema,
                json_schema_name="DraftAskResponse",
                temperature=0.0,
                max_output_tokens=1000,
                prompt_version="ask_answer.repair",
            )
            try:
                repaired_resp = self.llm_client.complete(repair_req)
                repaired_payload = extract_json_payload(repaired_resp.content)
                return DraftAskResponse.model_validate_json(repaired_payload)
            except (ProviderRateLimitError, BudgetExceededError, LocalOnlyViolationError):
                raise
            except Exception:
                return DraftAskResponse(
                    answer_markdown="",
                    claims=(),
                    abstained=True,
                    confidence=0.0,
                )

    def ask(self, question: str, *, commit_sha: str = "HEAD") -> AskResult:
        """Answer `question` at pinned `commit_sha` with verified citations and execution checks."""
        t_total = time.perf_counter()
        resolved_sha = self.repo.resolve_ref(commit_sha)
        tool_reg: ToolRegistry = build_ask_tool_registry(
            repo=self.repo,
            commit_sha=resolved_sha,
            code_graph=self.code_graph,
            retriever=self.retriever,
            sandbox=self.sandbox,
            enable_python_exec=self.enable_python_exec,
        )

        # Initial retrieval grounding (0 LLM calls).
        initial_ret = self.retriever.retrieve(question, resolved_sha)
        tool_reg.state.searched_for.append(f"hybrid_retrieve({question!r})")

        cache_lookup_ms = 0.0
        if self.semantic_cache is not None:
            t_cache = time.perf_counter()
            match = self.semantic_cache.lookup(
                question,
                repo=self.repo_name,
                commit_sha=resolved_sha,
                top_context_hash=initial_ret.packed.context_hash,
                threshold=self.semantic_cache_threshold,
            )
            cache_lookup_ms = (time.perf_counter() - t_cache) * 1000.0
            if match is not None:
                total_ms = (time.perf_counter() - t_total) * 1000.0
                return match.result.model_copy(
                    update={
                        "question": question,
                        "cache_hit": True,
                        "cache_similarity": match.similarity,
                        "total_tokens": 0,
                        "cost_usd": 0.0,
                        "latency_ms": round(total_ms, 3),
                        "stage_latencies": StageLatencies(
                            cache_lookup_ms=round(cache_lookup_ms, 3),
                            retrieval_ms=initial_ret.retrieval_ms,
                            rerank_ms=initial_ret.rerank_ms,
                            agent_ms=0.0,
                            verification_ms=0.0,
                            total_ms=round(total_ms, 3),
                        ),
                    }
                )

        rendered_sys = self._registry.render("ask_answer", commit_sha=resolved_sha)
        wrapped_ctx = wrap_untrusted_tool_output(
            "hybrid_retrieve",
            f"top-{len(initial_ret.packed.items)}@{resolved_sha[:10]}",
            initial_ret.packed.context_text or "(no initial matches)",
        )
        user_prompt = (
            f"Question: {question}\n\nInitial retrieved repository context:\n{wrapped_ctx}"
        )

        t_agent = time.perf_counter()
        loop = AgentLoop(
            self.llm_client,
            tool_reg,
            limits=self.limits,
            trace_store=self.trace_store,
        )
        trace = loop.run(
            question=question,
            commit_sha=resolved_sha,
            repo_root=str(self.repo.root),
            system_prompt=rendered_sys.text,
            user_prompt=user_prompt,
            model=self.llm_client.strong_model,
            prompt_version=rendered_sys.prompt_version,
            json_schema=DraftAskResponse.model_json_schema(),
            json_schema_name="DraftAskResponse",
        )
        agent_ms = (time.perf_counter() - t_agent) * 1000.0

        draft = self._parse_draft(trace.final_content, question)
        executed_checks = tuple(
            ExecutedCheck(
                snippet=rec.snippet,
                exit_code=rec.exit_code,
                stdout=rec.stdout,
                stderr=rec.stderr,
                verified_by_execution=rec.verified,
                impossible_reason=rec.reason,
            )
            for rec in tool_reg.state.executed_checks
        )
        has_verified_exec = any(chk.verified_by_execution for chk in executed_checks)

        t_verify = time.perf_counter()
        verified_claims, removed_claims = verify_ask_claims(
            draft_claims=draft.claims,
            repo=self.repo,
            commit_sha=resolved_sha,
            code_graph=self.code_graph,
            llm_client=self.llm_client if self.run_entailment else None,
            prompts_dir=self.prompts_dir,
            has_verified_execution=has_verified_exec,
        )
        verification_ms = (time.perf_counter() - t_verify) * 1000.0

        # Calibrated abstention (N3): abstain if model abstained OR all claims failed verification.
        total_claims = len(verified_claims) + len(removed_claims)
        abstained = draft.abstained or (total_claims > 0 and len(verified_claims) == 0)
        if not draft.abstained and total_claims == 0 and not has_verified_exec:
            abstained = True

        searched_for = tuple(dict.fromkeys(tool_reg.state.searched_for))
        rendered_md = render_ask_markdown(
            body_markdown=draft.answer_markdown,
            claims=verified_claims,
            removed_claims=removed_claims,
            executed_checks=executed_checks,
            abstained=abstained,
            searched_for=searched_for,
            commit_sha=resolved_sha,
            github_repo=self.github_repo,
            execution_impossible_reason=draft.execution_impossible_reason,
        )

        total_ms = (time.perf_counter() - t_total) * 1000.0
        models_used: dict[str, str] = {"synthesis": self.llm_client.strong_model}
        if self.run_entailment and draft.claims:
            models_used["entailment"] = self.llm_client.fast_model
        if self.retriever.config.query_rewrite and self.retriever.llm_client is not None:
            models_used["query_rewrite"] = self.retriever.llm_client.fast_model

        stage_latencies = StageLatencies(
            cache_lookup_ms=round(cache_lookup_ms, 3),
            retrieval_ms=initial_ret.retrieval_ms,
            rerank_ms=initial_ret.rerank_ms,
            agent_ms=round(agent_ms, 3),
            verification_ms=round(verification_ms, 3),
            total_ms=round(total_ms, 3),
        )
        result = AskResult(
            run_id=trace.run_id,
            question=question,
            repo=self.repo_name,
            commit_sha=resolved_sha,
            answer_markdown=rendered_md,
            claims=verified_claims,
            removed_claims=removed_claims,
            executed_checks=executed_checks,
            abstained=abstained,
            searched_for=searched_for,
            confidence=0.0 if abstained else draft.confidence,
            claims_verified_count=len(verified_claims),
            claims_total_count=total_claims,
            partial=trace.partial,
            prompt_version=rendered_sys.prompt_version,
            total_tokens=trace.total_tokens,
            cost_usd=trace.total_cost_usd,
            latency_ms=round(total_ms, 3),
            stage_latencies=stage_latencies,
            cache_hit=False,
            models_used=models_used,
            trace=trace,
        )
        if self.semantic_cache is not None and not trace.partial:
            self.semantic_cache.store(
                question,
                repo=self.repo_name,
                commit_sha=resolved_sha,
                context_hash=initial_ret.packed.context_hash,
                result=result,
            )
        return result
