"""Local loopback HTTP companion server (`proveit serve`) for the VS Code extension."""

from __future__ import annotations

import contextlib
import json
import secrets
import subprocess
import threading
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from proveit import __version__
from proveit.agent import TraceStore
from proveit.ask import AskEngine, AskResult, SemanticAskCache
from proveit.codegraph import CodeGraph, build_code_graph_from_repo
from proveit.core import EvidenceLevel, ProveItConfig, ReviewOrchestrator, apply_review_policy
from proveit.core.review_orchestrator import ReviewSandbox
from proveit.git import GitRepo, filter_file_diffs, parse_unified_diff, validate_git_ref
from proveit.index import (
    CachedEmbedder,
    Embedder,
    EmbeddingCache,
    FastEmbedder,
    HashEmbedder,
    IndexStore,
)
from proveit.llm import LLMClient
from proveit.llm.models import ChatMessage, MessageRole
from proveit.llm.prompts import PromptRegistry
from proveit.llm.structured import complete_structured
from proveit.proof import ProofBatchResult
from proveit.render import ReviewArtifact
from proveit.retrieval import HybridRetriever, RetrievalCache
from proveit.review import filter_hallucinated_findings
from proveit.review.fingerprint import compute_finding_fingerprint
from proveit.review.models import (
    DraftReviewResponse,
    ReviewFinding,
    ReviewPrepareResult,
)
from proveit.review.pipeline import (
    format_annotated_diffs,
    format_blast_radius_summary,
    wrap_untrusted_pr_data,
)
from proveit.review.ranker import dedupe_and_rank_findings
from proveit.sandbox import DockerSandboxRunner
from proveit.security import validate_local_server_bind, verify_bearer_token
from proveit.static import StaticRunResult


class LocalIndexRequest(BaseModel):
    """Request payload for `POST /v1/index`."""

    model_config = ConfigDict(frozen=True)

    rev: str = "HEAD"
    hash_embed: bool = False


class LocalAskRequest(BaseModel):
    """Request payload for `POST /v1/ask` and `POST /v1/ask/stream`."""

    model_config = ConfigDict(frozen=True)

    question: str
    rev: str = "HEAD"
    provider: str | None = None
    fast_model: str | None = None
    strong_model: str | None = None
    api_key: str | None = None
    local_only: bool = False
    hash_embed: bool = False
    no_cache: bool = False


class LocalReviewRequest(BaseModel):
    """Request payload for `POST /v1/review` (workspace uncommitted or branch diff)."""

    model_config = ConfigDict(frozen=True)

    base_ref: str = "HEAD"
    include_uncommitted: bool = True
    provider: str | None = None
    fast_model: str | None = None
    strong_model: str | None = None
    api_key: str | None = None
    local_only: bool = False
    hash_embed: bool = False


class LocalStatusResponse(BaseModel):
    """Workspace indexing & server status returned by `GET /v1/status`."""

    model_config = ConfigDict(frozen=True)

    version: str
    repo_root: str
    commit_sha: str
    indexing_state: str
    indexed_chunks: int


def _workspace_diff_raw(repo: GitRepo, base_ref: str, *, include_uncommitted: bool) -> str:
    safe_base = validate_git_ref(base_ref)
    cmd = ["git", "diff", "-M", "--no-ext-diff", "--no-color", "-U3", safe_base]
    if not include_uncommitted:
        cmd.append("HEAD")
    completed = subprocess.run(
        cmd,
        cwd=repo.root,
        capture_output=True,
        timeout=30.0,
        check=False,
    )
    if completed.returncode != 0:
        err = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git diff failed: {err}")
    return completed.stdout.decode("utf-8", errors="replace")


class LocalWorkspaceService:
    """Thread-safe workspace engine powering `proveit serve` endpoints."""

    def __init__(
        self,
        *,
        repo_path: Path,
        config: ProveItConfig | None = None,
        prompts_dir: Path | None = None,
        llm_factory: Callable[..., LLMClient] | None = None,
        sandbox_factory: Callable[[], ReviewSandbox] | None = None,
    ) -> None:
        self.repo = GitRepo(repo_path)
        self.config = config or ProveItConfig()
        self.prompts_dir = prompts_dir or Path("prompts")
        self._llm_factory = llm_factory
        self._sandbox_factory = sandbox_factory
        self._lock = threading.Lock()
        self.indexing_state = "idle"
        self.indexed_chunks = 0
        self.last_sha = self.repo.head_sha()

    def _build_client(
        self,
        *,
        provider: str | None,
        fast_model: str | None,
        strong_model: str | None,
        api_key: str | None,
        local_only: bool,
        no_cache: bool = False,
    ) -> LLMClient:
        eff_provider = provider or self.config.provider
        eff_local = local_only or self.config.local_only
        cache_path = None if no_cache else (self.repo.root / ".proveit" / "cache" / "llm.sqlite")
        if self._llm_factory is not None:
            return self._llm_factory(
                provider=eff_provider,
                fast_model=fast_model or self.config.models.fast,
                strong_model=strong_model or self.config.models.strong,
                api_key=api_key,
                local_only=eff_local,
                cache_db_path=cache_path,
            )
        return LLMClient.from_preset(
            eff_provider,
            fast_model=fast_model,
            strong_model=strong_model,
            api_key=api_key,
            local_only=eff_local,
            cache_db_path=cache_path,
        )

    def _prepare_index(
        self, *, rev: str, hash_embed: bool, no_cache: bool
    ) -> tuple[str, CodeGraph, IndexStore, Embedder]:
        sha = self.repo.resolve_ref(rev)
        self.indexing_state = "indexing"
        try:
            graph = build_code_graph_from_repo(self.repo, sha)
            cache_dir = self.repo.root / ".proveit" / "cache"
            base_emb: Embedder = (
                HashEmbedder() if hash_embed else FastEmbedder(self.config.embeddings.model)
            )
            embedder: Embedder = (
                base_emb
                if no_cache
                else CachedEmbedder(base_emb, EmbeddingCache(cache_dir / "embeddings.sqlite"))
            )
            store = IndexStore(self.repo.root / ".proveit" / "index" / "index.sqlite", embedder)
            stats = store.index_code_graph(graph)
            self.indexed_chunks = stats.chunks
            self.last_sha = sha
            self.indexing_state = "ready"
            return sha, graph, store, embedder
        except Exception:
            self.indexing_state = "error"
            raise

    def status(self) -> LocalStatusResponse:
        """Return workspace SHA and indexing progress state."""
        return LocalStatusResponse(
            version=__version__,
            repo_root=str(self.repo.root),
            commit_sha=self.last_sha,
            indexing_state=self.indexing_state,
            indexed_chunks=self.indexed_chunks,
        )

    def reindex(self, req: LocalIndexRequest) -> LocalStatusResponse:
        """Rebuild or increment workspace index cleanly."""
        with self._lock:
            self._prepare_index(rev=req.rev, hash_embed=req.hash_embed, no_cache=False)
            return self.status()

    def ask(
        self,
        req: LocalAskRequest,
        *,
        on_stage: Callable[[str], None] | None = None,
    ) -> AskResult:
        """Execute Ask query against workspace with optional progress stage callback."""
        with self._lock:
            if on_stage:
                on_stage("indexing")
            sha, graph, store, embedder = self._prepare_index(
                rev=req.rev, hash_embed=req.hash_embed, no_cache=req.no_cache
            )
            cache_dir = self.repo.root / ".proveit" / "cache"
            ret_cache = None if req.no_cache else RetrievalCache(cache_dir / "retrieval.sqlite")
            retriever = HybridRetriever(store, code_graph=graph, cache=ret_cache)
            client = self._build_client(
                provider=req.provider,
                fast_model=req.fast_model,
                strong_model=req.strong_model,
                api_key=req.api_key,
                local_only=req.local_only,
                no_cache=req.no_cache,
            )
            sem_cache = (
                None
                if req.no_cache
                else SemanticAskCache(cache_dir / "semantic_ask.sqlite", embedder)
            )
            sandbox = DockerSandboxRunner() if self._sandbox_factory is None else None
            engine = AskEngine(
                repo=self.repo,
                code_graph=graph,
                retriever=retriever,
                llm_client=client,
                sandbox=sandbox,
                trace_store=TraceStore(self.repo.root / ".proveit" / "traces"),
                prompts_dir=self.prompts_dir,
                repo_name=self.repo.root.name,
                semantic_cache=sem_cache,
            )
            if on_stage:
                on_stage("reasoning")
            res = engine.ask(req.question, commit_sha=sha)
            if on_stage:
                on_stage("complete")
            return res

    def review_changes(self, req: LocalReviewRequest) -> ReviewArtifact:
        """Review local working-tree/staged changes (or branch diff) vs `base_ref`."""
        with self._lock:
            sha, graph, store, _ = self._prepare_index(
                rev="HEAD", hash_embed=req.hash_embed, no_cache=False
            )
            client = self._build_client(
                provider=req.provider,
                fast_model=req.fast_model,
                strong_model=req.strong_model,
                api_key=req.api_key,
                local_only=req.local_only,
                no_cache=False,
            )
            if not req.include_uncommitted:
                sb: ReviewSandbox = (
                    self._sandbox_factory() if self._sandbox_factory else DockerSandboxRunner()
                )
                orch = ReviewOrchestrator(
                    repo=self.repo,
                    llm_client=client,
                    sandbox=sb,
                    config=self.config,
                    retriever=HybridRetriever(store, code_graph=graph),
                    head_graph=graph,
                    prompts_dir=self.prompts_dir,
                    use_worktrees=False,
                )
                return orch.run(
                    base_ref=req.base_ref,
                    head_ref="HEAD",
                    run_proofs=False,
                    run_static=False,
                )

            raw_diff = _workspace_diff_raw(self.repo, req.base_ref, include_uncommitted=True)
            parsed = parse_unified_diff(raw_diff)
            kept_diffs, skipped = filter_file_diffs(parsed)
            if not kept_diffs:
                base_sha = self.repo.resolve_ref(req.base_ref)
                prep = ReviewPrepareResult(
                    base_sha=base_sha,
                    head_sha=sha,
                    merge_base_sha=base_sha,
                    pr_summary="No uncommitted changes to review.",
                    skipped_files=tuple(skipped),
                )
                policy = apply_review_policy((), min_evidence_level=self.config.min_evidence_level)
                return ReviewArtifact.from_pipeline(
                    prepare=prep,
                    proof_batch=ProofBatchResult(),
                    static_result=StaticRunResult(),
                    findings=(),
                    policy=policy,
                    total_latency_ms=0.0,
                    proveit_version=__version__,
                )

            base_sha = self.repo.resolve_ref(req.base_ref)
            changed_lines: dict[str, list[int]] = {}
            head_texts: dict[str, str] = {}
            base_texts: dict[str, str] = {}
            for fd in kept_diffs:
                if fd.new_path:
                    p = fd.new_path.replace("\\", "/")
                    local_f = self.repo.root / p
                    if local_f.exists():
                        head_texts[p] = local_f.read_text(encoding="utf-8", errors="replace")
                    changed_lines[p] = sorted(fd.added_new_lines()) or [1]
                if fd.old_path:
                    op = fd.old_path.replace("\\", "/")
                    with contextlib.suppress(Exception):
                        base_texts[op] = self.repo.read_text_at_sha(base_sha, op)

            blast = graph.blast_radius(changed_lines)
            annotated, capped, cap_msg = format_annotated_diffs(kept_diffs)
            reg = PromptRegistry(self.prompts_dir)
            sys_r = reg.render("review_candidates", base_sha=base_sha, head_sha=sha)
            user_prompt = "\n\n".join(
                [
                    wrap_untrusted_pr_data("blast_radius", format_blast_radius_summary(blast)),
                    wrap_untrusted_pr_data("annotated_diff", annotated),
                ]
            )
            structured = complete_structured(
                client,
                [
                    ChatMessage(role=MessageRole.SYSTEM, content=sys_r.text),
                    ChatMessage(role=MessageRole.USER, content=user_prompt),
                ],
                DraftReviewResponse,
                model=client.strong_model,
                prompt_version=sys_r.prompt_version,
                max_output_tokens=2000,
            )
            draft_resp = structured.parsed or DraftReviewResponse()
            kept_pairs, discarded = filter_hallucinated_findings(
                draft_resp.findings,
                diffs=kept_diffs,
                head_texts=head_texts,
                base_texts=base_texts,
                code_graph=None,
                allowed_categories=self.config.categories,
            )
            built = [
                ReviewFinding(
                    fingerprint=compute_finding_fingerprint(
                        file=d.file.replace("\\", "/"),
                        category=cat,
                        symbol=d.symbol,
                        quoted_snippet=d.quoted_snippet,
                        title=d.title,
                    ),
                    title=d.title.strip(),
                    category=cat,
                    severity=d.severity,
                    file=d.file.replace("\\", "/"),
                    start_line=d.start_line,
                    end_line=d.end_line,
                    side=d.side,
                    symbol=d.symbol,
                    quoted_snippet=d.quoted_snippet,
                    summary=d.summary.strip(),
                    suggested_fix=d.suggested_fix.strip(),
                    expected_failure_mode=d.expected_failure_mode.strip(),
                    needs_proof=False,
                    confidence=d.confidence,
                    evidence_level=EvidenceLevel.CONFIRMED
                    if any(
                        ln in changed_lines.get(d.file.replace("\\", "/"), [])
                        for ln in range(d.start_line, d.end_line + 1)
                    )
                    else EvidenceLevel.UNVERIFIED,
                    in_diff_hunk=True,
                    prompt_version=sys_r.prompt_version,
                )
                for d, cat in kept_pairs
            ]
            ranked = tuple(dedupe_and_rank_findings(built))
            policy = apply_review_policy(
                ranked,
                min_evidence_level=self.config.min_evidence_level,
                max_inline_comments=self.config.max_inline_comments,
                unverified_policy=self.config.unverified,
            )
            tokens = sum(r.usage.total_tokens for r in structured.responses)
            cost = round(sum(r.cost_usd for r in structured.responses), 8)
            prep = ReviewPrepareResult(
                base_sha=base_sha,
                head_sha=sha,
                merge_base_sha=base_sha,
                pr_summary=draft_resp.pr_summary.strip(),
                diffs=tuple(kept_diffs),
                skipped_files=tuple(skipped),
                size_capped=capped,
                size_cap_message=cap_msg,
                blast_radius=blast,
                findings=ranked,
                discarded=tuple(discarded),
                raw_candidates_count=len(draft_resp.findings),
                prompt_version=sys_r.prompt_version,
                total_tokens=tokens,
                cost_usd=cost,
            )
            return ReviewArtifact.from_pipeline(
                prepare=prep,
                proof_batch=ProofBatchResult(),
                static_result=StaticRunResult(),
                findings=ranked,
                policy=policy,
                total_latency_ms=0.0,
                proveit_version=__version__,
            )


class ProveItLocalServer:
    """Hardened 127.0.0.1 HTTP server with per-session Bearer token authentication."""

    def __init__(
        self,
        service: LocalWorkspaceService,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        session_token: str | None = None,
    ) -> None:
        validate_local_server_bind(host)
        self.service = service
        self.host = host
        self.session_token = session_token or secrets.token_urlsafe(32)
        self._httpd = self._build_httpd(host, port)
        self.port = int(self._httpd.server_address[1])
        self._thread: threading.Thread | None = None

    def _build_httpd(self, host: str, port: int) -> ThreadingHTTPServer:
        service = self.service
        expected_token = self.session_token

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _reject_bad_origin(self) -> bool:
                origin = self.headers.get("Origin")
                if origin and not (
                    origin.startswith("vscode-webview://")
                    or origin.startswith("http://127.0.0.1")
                    or origin.startswith("http://localhost")
                ):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Origin not permitted"})
                    return True
                return False

            def _require_auth(self) -> bool:
                auth = self.headers.get("Authorization")
                if not verify_bearer_token(auth, expected_token):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
                    return False
                return True

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                loaded = json.loads(raw.decode("utf-8"))
                if not isinstance(loaded, dict):
                    raise ValueError("JSON body must be an object")
                return loaded

            def _send_json(self, status: HTTPStatus, payload: Any) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _send_sse(self, event: str, data: Any) -> None:
                encoded = data if isinstance(data, str) else json.dumps(data)
                chunk = f"event: {event}\ndata: {encoded}\n\n".encode()
                self.wfile.write(chunk)
                self.wfile.flush()

            def do_GET(self) -> None:
                if self._reject_bad_origin():
                    return
                if self.path == "/healthz":
                    self._send_json(HTTPStatus.OK, {"ok": True, "version": __version__})
                    return
                if not self._require_auth():
                    return
                if self.path == "/v1/status":
                    self._send_json(HTTPStatus.OK, service.status().model_dump(mode="json"))
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

            def do_POST(self) -> None:
                if self._reject_bad_origin():
                    return
                if not self._require_auth():
                    return
                try:
                    body = self._read_json()
                    if self.path == "/v1/index":
                        res = service.reindex(LocalIndexRequest.model_validate(body))
                        self._send_json(HTTPStatus.OK, res.model_dump(mode="json"))
                        return
                    if self.path == "/v1/ask":
                        ans = service.ask(LocalAskRequest.model_validate(body))
                        self._send_json(HTTPStatus.OK, ans.model_dump(mode="json"))
                        return
                    if self.path == "/v1/ask/stream":
                        req = LocalAskRequest.model_validate(body)
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.close_connection = True

                        def _emit(stage: str) -> None:
                            self._send_sse("stage", {"stage": stage})

                        try:
                            ans = service.ask(req, on_stage=_emit)
                            self._send_sse("result", ans.model_dump(mode="json"))
                        except Exception as exc:
                            self._send_sse("error", {"error": str(exc)})
                        return
                    if self.path == "/v1/review":
                        art = service.review_changes(LocalReviewRequest.model_validate(body))
                        self._send_json(HTTPStatus.OK, art.model_dump(mode="json"))
                        return
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                except (ValidationError, ValueError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        return ThreadingHTTPServer((host, port), _Handler)

    def start(self) -> None:
        """Start serving in a daemon thread."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def serve_forever(self) -> None:
        """Block serving requests until `shutdown()` is called."""
        self._httpd.serve_forever()

    def shutdown(self) -> None:
        """Stop the HTTP server cleanly."""
        self._httpd.shutdown()
        self._httpd.server_close()
