"""ProveIt CLI entrypoint."""

from __future__ import annotations

import json
import os
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import structlog
import typer
import typer.core
from typer._click.core import Context as _TyperClickContext

from proveit import __version__
from proveit.agent import TraceStore, format_trace_explain
from proveit.ask import AskEngine, SemanticAskCache
from proveit.bench import (
    BenchCase,
    build_clean_comment_cases,
    build_mutation_cases,
    compare_bench_runs,
    estimate_bench_requests,
    label_bench_run_interactive,
    load_bench_cases,
    load_bench_run,
    mine_clean_commits,
    mine_szz_cases,
    render_bench_markdown,
    render_trust_report_markdown,
    run_bench_suite,
    run_repo_trust_bench,
    save_bench_cases,
    save_bench_run,
    save_trust_report,
)
from proveit.cli.errors import format_friendly_error
from proveit.codegraph import build_code_graph_from_repo
from proveit.core import (
    ProveItConfig,
    ReviewOrchestrator,
    config_json_schema,
    load_config_file,
)
from proveit.evals import (
    SmokeGateThresholds,
    compare_runs,
    estimate_eval_requests,
    evaluate_smoke_gate,
    label_candidates_interactive,
    load_dataset,
    load_eval_run,
)
from proveit.git import GitRepo
from proveit.github import GitHubRESTClient, run_github_action_event, write_github_outputs
from proveit.index import (
    CachedEmbedder,
    Embedder,
    EmbeddingCache,
    FastEmbedder,
    HashEmbedder,
    IndexStore,
)
from proveit.learn import (
    build_learned_proposal,
    dump_learned_yaml,
    load_feedback_events,
    load_learned_config,
    save_learned_config,
    submit_learned_pr,
)
from proveit.llm import LLMClient
from proveit.render import render_review_json, render_review_markdown, render_review_sarif
from proveit.retrieval import HybridRetriever, RetrievalCache
from proveit.sandbox import DockerSandboxRunner, SandboxConfig, SandboxLimits
from proveit.security import redact_structlog_event
from proveit.server import (
    AppWorker,
    InstallationTokenManager,
    JobQueue,
    LocalWorkspaceService,
    ProveItLocalServer,
    build_default_app_job_handler,
    create_app,
)

structlog.configure(
    processors=[
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        redact_structlog_event,
        structlog.dev.ConsoleRenderer(),
    ]
)


class _FriendlyGroup(typer.core.TyperGroup):
    """Typer group that shows concise actionable errors unless `--debug` is set."""

    def invoke(self, ctx: _TyperClickContext) -> Any:
        try:
            return super().invoke(ctx)
        except (typer.Exit, typer.Abort, SystemExit):
            raise
        except Exception as exc:
            if type(exc).__module__.startswith(("typer.", "click.")):
                raise
            debug = bool(ctx.params.get("debug")) or os.environ.get("PROVEIT_DEBUG") == "1"
            if debug:
                raise
            typer.echo(f"Error: {format_friendly_error(exc)}", err=True)
            raise typer.Exit(code=1) from None


app = typer.Typer(
    name="proveit",
    cls=_FriendlyGroup,
    help="An AI agent for your codebase that proves what it says.",
    no_args_is_help=True,
)
eval_app = typer.Typer(
    name="eval",
    help="Run evaluations, compare runs, and label dataset candidates.",
    no_args_is_help=True,
)
config_app = typer.Typer(
    name="config",
    help="Validate `.proveit.yml` configuration and inspect its JSON schema.",
    no_args_is_help=True,
)
bench_app = typer.Typer(
    name="bench",
    help="ProveBench: SZZ/mutation mining, benchmark runs, comparisons, and proof labeling.",
    no_args_is_help=True,
)
learn_app = typer.Typer(
    name="learn",
    help="Aggregate maintainer feedback and propose `.proveit/learned.yml` PRs.",
    no_args_is_help=True,
)
github_app_cli = typer.Typer(
    name="app",
    help="Self-hosted FastAPI GitHub App webhook server and PostgreSQL worker.",
    no_args_is_help=True,
)
app.add_typer(eval_app, name="eval")
app.add_typer(config_app, name="config")
app.add_typer(bench_app, name="bench")
app.add_typer(learn_app, name="learn")
app.add_typer(github_app_cli, name="app")


class ReviewOutputFormat(StrEnum):
    """Supported output formats for `proveit review`."""

    MARKDOWN = "markdown"
    JSON = "json"
    SARIF = "sarif"


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"proveit {__version__}")
        raise typer.Exit()


@app.callback()
def root(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show the ProveIt version and exit.",
    ),
    debug: bool = typer.Option(
        False,
        "--debug",
        help="Show full Python tracebacks on errors.",
    ),
) -> None:
    """ProveIt: evidence-backed codebase Q&A and PR review."""
    _ = debug


@app.command()
def doctor() -> None:
    """Report basic environment and package status."""
    typer.echo(f"proveit {__version__} skeleton ready")


@app.command()
def index(
    repo_path: Annotated[Path, typer.Argument(help="Path to local git repository.")] = Path("."),
    rev: Annotated[str, typer.Option("--rev", help="Git ref or commit SHA to index.")] = "HEAD",
    db_path: Annotated[
        Path | None,
        typer.Option(
            "--db", help="Optional SQLite index path (defaults to .proveit/index/index.sqlite)."
        ),
    ] = None,
    fast_hash_embed: Annotated[
        bool,
        typer.Option(
            "--hash-embed",
            help="Use lightweight deterministic hash embeddings instead of ONNX fastembed.",
        ),
    ] = False,
) -> None:
    """Build or incrementally update the code graph and hybrid index for a git commit."""
    repo = GitRepo(repo_path)
    sha = repo.resolve_ref(rev)
    graph = build_code_graph_from_repo(repo, sha)
    target_db = db_path or (repo.root / ".proveit" / "index" / "index.sqlite")
    embedder: Embedder = HashEmbedder() if fast_hash_embed else FastEmbedder()
    store = IndexStore(target_db, embedder)
    stats = store.index_code_graph(graph)
    if stats.reindexed_for_model_change:
        typer.echo(
            f"Embedding model changed; rebuilt vector index for "
            f"{stats.embedding_model} ({embedder.dimension} dims)."
        )
    typer.echo(
        f"Indexed {stats.commit_sha[:12]}: {stats.files} files, {stats.chunks} chunks, "
        f"languages={stats.languages}, embedded_new={stats.embedded_new}, "
        f"reused_cached={stats.reused_cached}, size={stats.db_size_bytes}B, "
        f"time={stats.elapsed_ms}ms"
    )


@eval_app.callback(invoke_without_command=True)
def eval_root(
    ctx: typer.Context,
    smoke: Annotated[bool, typer.Option("--smoke", help="Run CI regression smoke gate.")] = False,
    full: Annotated[bool, typer.Option("--full", help="Run full eval suite.")] = False,
    yes: Annotated[bool, typer.Option("--yes", help="Confirm estimated LLM quota/cost.")] = False,
    smoke_run_path: Annotated[
        Path,
        typer.Option("--smoke-run", help="Path to committed smoke baseline metrics JSON."),
    ] = Path("evals/runs/smoke_baseline/metrics.json"),
    dataset_path: Annotated[
        Path,
        typer.Option("--dataset", help="Path to approved eval JSONL dataset."),
    ] = Path("evals/datasets/ask_qa_v1.jsonl"),
) -> None:
    """Run smoke regression gate or full evaluation suite."""
    if ctx.invoked_subcommand is not None:
        return
    if smoke:
        if not smoke_run_path.exists():
            typer.echo(f"Smoke run file not found: {smoke_run_path}", err=True)
            raise typer.Exit(code=1)
        record = load_eval_run(smoke_run_path)
        passed, failures = evaluate_smoke_gate(record.metrics, SmokeGateThresholds())
        typer.echo(
            f"Smoke gate ({record.run_id}): recall@k={record.metrics.recall_at_k.mean:.4f}, "
            f"mrr={record.metrics.mrr.mean:.4f}, n={record.metrics.n_items}"
        )
        if not passed:
            for reason in failures:
                typer.echo(f"FAIL: {reason}", err=True)
            raise typer.Exit(code=1)
        typer.echo("Smoke gate PASSED.")
        return

    if full:
        items = load_dataset(dataset_path) if dataset_path.exists() else []
        est_reqs, est_cost = estimate_eval_requests(len(items))
        typer.echo(
            f"Full eval dataset={dataset_path} ({len(items)} approved items): "
            f"estimated ~{est_reqs} LLM requests, ${est_cost:.4f} (free tier)."
        )
        if not yes:
            typer.echo("Aborted: pass --yes to confirm running full eval.", err=True)
            raise typer.Exit(code=2)
        typer.echo("Full agent eval ready (use proveit.evals.runner for custom runs).")


@eval_app.command("compare")
def eval_compare(
    run_a: Annotated[Path, typer.Argument(help="Path to baseline run dir or metrics.json.")],
    run_b: Annotated[Path, typer.Argument(help="Path to candidate run dir or metrics.json.")],
) -> None:
    """Print a Markdown comparison table between two eval runs."""
    rec_a = load_eval_run(run_a)
    rec_b = load_eval_run(run_b)
    typer.echo(compare_runs(rec_a, rec_b))


@eval_app.command("label")
def eval_label(
    candidates: Annotated[Path, typer.Argument(help="Path to draft candidates JSONL.")],
    out: Annotated[
        Path,
        typer.Option("--out", help="Output path for human-approved items."),
    ] = Path("evals/datasets/ask_qa_v1.jsonl"),
) -> None:
    """Interactively review, edit, and approve candidate Q&A items."""
    approved, rejected, skipped = label_candidates_interactive(candidates, out)
    typer.echo(
        f"Labeling complete: approved={approved}, rejected={rejected}, skipped={skipped} -> {out}"
    )


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="Question about the repository.")],
    repo_path: Annotated[Path, typer.Option("--repo", help="Path to git repository.")] = Path("."),
    rev: Annotated[str, typer.Option("--rev", help="Commit SHA or git ref.")] = "HEAD",
    provider: Annotated[
        str | None,
        typer.Option("--provider", help="LLM preset (gemini, ollama, openai, anthropic)."),
    ] = None,
    local_only: Annotated[
        bool,
        typer.Option("--local-only", help="Refuse non-local LLM providers (Ollama only)."),
    ] = False,
    fast_hash_embed: Annotated[
        bool,
        typer.Option("--hash-embed", help="Use lightweight deterministic hash embeddings."),
    ] = False,
    github_repo: Annotated[
        str | None,
        typer.Option("--github-repo", help="Optional owner/repo slug for GitHub permalinks."),
    ] = None,
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Disable embedding, retrieval, LLM, and semantic caches."),
    ] = False,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Show run ID, tokens, cost, and latency footer.")
    ] = False,
) -> None:
    """Answer a question about the repository with verified citations and sandbox checks."""
    repo = GitRepo(repo_path)
    sha = repo.resolve_ref(rev)
    graph = build_code_graph_from_repo(repo, sha)
    cache_dir = repo.root / ".proveit" / "cache"
    db_path = repo.root / ".proveit" / "index" / "index.sqlite"
    base_embedder: Embedder = HashEmbedder() if fast_hash_embed else FastEmbedder()
    embedder: Embedder = (
        base_embedder
        if no_cache
        else CachedEmbedder(base_embedder, EmbeddingCache(cache_dir / "embeddings.sqlite"))
    )
    store = IndexStore(db_path, embedder)
    store.index_code_graph(graph)
    retrieval_cache = None if no_cache else RetrievalCache(cache_dir / "retrieval.sqlite")
    retriever = HybridRetriever(store, code_graph=graph, cache=retrieval_cache)
    client = LLMClient.from_preset(
        provider,
        local_only=local_only,
        cache_db_path=None if no_cache else cache_dir / "llm.sqlite",
    )
    semantic_cache = (
        None if no_cache else SemanticAskCache(cache_dir / "semantic_ask.sqlite", embedder)
    )
    traces = TraceStore(repo.root / ".proveit" / "traces")
    engine = AskEngine(
        repo=repo,
        code_graph=graph,
        retriever=retriever,
        llm_client=client,
        sandbox=DockerSandboxRunner(),
        trace_store=traces,
        repo_name=github_repo or repo.root.name,
        github_repo=github_repo,
        semantic_cache=semantic_cache,
    )
    result = engine.ask(question, commit_sha=sha)
    typer.echo(result.answer_markdown)
    if verbose:
        st = result.stage_latencies
        typer.echo(
            f"\n---\nrun_id={result.run_id} | cache_hit={result.cache_hit} | "
            f"tokens={result.total_tokens} | cost=${result.cost_usd:.6f} | "
            f"latency={result.latency_ms:.1f}ms "
            f"(ret={st.retrieval_ms:.1f}, rerank={st.rerank_ms:.1f}, "
            f"agent={st.agent_ms:.1f}, verify={st.verification_ms:.1f}) | "
            f"verified={result.claims_verified_count}/{result.claims_total_count}"
        )


@app.command()
def explain(
    run_id: Annotated[
        str | None,
        typer.Argument(help="Run ID or prefix to inspect (lists recent runs if omitted)."),
    ] = None,
    traces_dir: Annotated[
        Path,
        typer.Option("--traces-dir", help="Directory containing Ask run traces."),
    ] = Path(".proveit/traces"),
) -> None:
    """Inspect a stored Ask execution trace (`proveit explain <run-id>`)."""
    store = TraceStore(traces_dir)
    if run_id is None:
        runs = store.list_runs()
        if not runs:
            typer.echo("No traces recorded yet.")
            return
        for rid in runs:
            typer.echo(rid)
        return
    try:
        trace = store.load(run_id)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(format_trace_explain(trace))


@config_app.command("validate")
def config_validate(
    path: Annotated[
        Path,
        typer.Argument(help="Path to `.proveit.yml` configuration file."),
    ] = Path(".proveit.yml"),
    print_schema: Annotated[
        bool,
        typer.Option("--schema", help="Print the `.proveit.yml` JSON schema instead."),
    ] = False,
) -> None:
    """Validate `.proveit.yml` and report schema/YAML errors with exact line numbers."""
    if print_schema:
        typer.echo(json.dumps(config_json_schema(), indent=2))
        return
    res = load_config_file(path)
    if res.valid and res.config is not None:
        typer.echo(f"Valid configuration: {path} (provider={res.config.provider})")
        return
    for issue in res.issues:
        typer.echo(f"Line {issue.line}: {issue.path} — {issue.message}", err=True)
    raise typer.Exit(code=1)


@app.command()
def review(
    base: Annotated[str, typer.Option("--base", help="Base branch, tag, or commit SHA.")] = "main",
    head: Annotated[str, typer.Option("--head", help="Head branch or commit SHA.")] = "HEAD",
    repo_path: Annotated[Path, typer.Option("--repo", help="Path to git repository.")] = Path("."),
    config_path: Annotated[
        Path | None,
        typer.Option("--config", help="Optional `.proveit.yml` path."),
    ] = None,
    output_format: Annotated[
        ReviewOutputFormat,
        typer.Option("--format", help="Output format: markdown, json, or sarif."),
    ] = ReviewOutputFormat.MARKDOWN,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Optional file path to write rendered output."),
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option("--provider", help="LLM preset override (gemini, ollama, openai, anthropic)."),
    ] = None,
    local_only: Annotated[
        bool,
        typer.Option("--local-only", help="Refuse non-local LLM providers (Ollama only)."),
    ] = False,
    fast_hash_embed: Annotated[
        bool,
        typer.Option("--hash-embed", help="Use lightweight deterministic hash embeddings."),
    ] = False,
    no_proof: Annotated[
        bool,
        typer.Option("--no-proof", help="Skip sandboxed differential proof generation."),
    ] = False,
    no_static: Annotated[
        bool,
        typer.Option("--no-static", help="Skip sandboxed ruff/mypy checks."),
    ] = False,
) -> None:
    """Review PR diff with blast radius, static checks, differential proofs, and policy."""
    repo = GitRepo(repo_path)
    cfg = ProveItConfig()
    target_cfg = config_path or (repo.root / ".proveit.yml")
    if target_cfg.exists():
        val = load_config_file(target_cfg)
        if not val.valid or val.config is None:
            for issue in val.issues:
                typer.echo(
                    f"Config error Line {issue.line}: {issue.path} — {issue.message}", err=True
                )
            raise typer.Exit(code=1)
        cfg = val.config

    head_sha = repo.resolve_ref(head)
    graph = build_code_graph_from_repo(repo, head_sha)
    cache_dir = repo.root / ".proveit" / "cache"
    db_path = repo.root / ".proveit" / "index" / "index.sqlite"
    base_emb: Embedder = HashEmbedder() if fast_hash_embed else FastEmbedder(cfg.embeddings.model)
    emb: Embedder = CachedEmbedder(base_emb, EmbeddingCache(cache_dir / "embeddings.sqlite"))
    store = IndexStore(db_path, emb)
    store.index_code_graph(graph)
    retriever = HybridRetriever(
        store,
        code_graph=graph,
        cache=RetrievalCache(cache_dir / "retrieval.sqlite"),
    )

    eff_provider = provider or cfg.provider
    eff_local = local_only or cfg.local_only
    client = LLMClient.from_preset(
        eff_provider,
        local_only=eff_local,
        cache_db_path=cache_dir / "llm.sqlite",
    )
    sb_cfg = SandboxConfig(
        base_image=cfg.sandbox.base_image,
        auto_detect_gvisor=cfg.sandbox.auto_detect_gvisor,
        limits=SandboxLimits(
            cpus=cfg.sandbox.cpus,
            memory_limit=cfg.sandbox.memory_limit,
            pids_limit=cfg.sandbox.pids_limit,
            timeout_seconds=cfg.sandbox.timeout_seconds,
        ),
    )
    orch = ReviewOrchestrator(
        repo=repo,
        llm_client=client,
        sandbox=DockerSandboxRunner(config=sb_cfg),
        config=cfg,
        retriever=retriever,
        head_graph=graph,
    )
    artifact = orch.run(
        base_ref=base,
        head_ref=head,
        run_proofs=not no_proof,
        run_static=not no_static,
    )
    if output_format == ReviewOutputFormat.JSON:
        rendered = render_review_json(artifact)
    elif output_format == ReviewOutputFormat.SARIF:
        rendered = render_review_sarif(artifact)
    else:
        rendered = render_review_markdown(artifact, include_inline_section=True)

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        typer.echo(f"Wrote {output_format.value} review report to {out}")
    else:
        typer.echo(rendered)


@app.command()
def action(
    repo_path: Annotated[Path, typer.Option("--repo", help="Path to checked-out repo.")] = Path(
        "."
    ),
    provider: Annotated[
        str | None,
        typer.Option("--provider", help="LLM preset (gemini, ollama, openai, anthropic)."),
    ] = None,
    local_only: Annotated[
        bool,
        typer.Option("--local-only", help="Refuse non-local LLM providers (Ollama only)."),
    ] = False,
    run_proofs: Annotated[
        bool,
        typer.Option("--run-proofs/--no-run-proofs", help="Enable differential sandbox proofs."),
    ] = True,
    run_static: Annotated[
        bool,
        typer.Option("--run-static/--no-run-static", help="Enable sandboxed ruff/mypy checks."),
    ] = True,
    hash_embed: Annotated[
        bool,
        typer.Option("--hash-embed/--no-hash-embed", help="Use deterministic hash embeddings."),
    ] = False,
) -> None:
    """GitHub Action entrypoint handling `pull_request` and `/proveit` comment events."""
    event_name = os.environ.get("GITHUB_EVENT_NAME", "").strip()
    event_path_raw = os.environ.get("GITHUB_EVENT_PATH", "").strip()
    repo_slug = os.environ.get("GITHUB_REPOSITORY", "").strip()
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not event_name or not event_path_raw or not repo_slug or not token:
        typer.echo(
            "Missing required GitHub Action env vars: "
            "GITHUB_EVENT_NAME, GITHUB_EVENT_PATH, GITHUB_REPOSITORY, GITHUB_TOKEN.",
            err=True,
        )
        raise typer.Exit(code=1)

    event_payload = json.loads(Path(event_path_raw).read_text(encoding="utf-8"))
    git_repo = GitRepo(repo_path)
    cfg = ProveItConfig()
    cfg_path = git_repo.root / ".proveit.yml"
    if cfg_path.exists():
        val = load_config_file(cfg_path)
        if not val.valid or val.config is None:
            for issue in val.issues:
                typer.echo(
                    f"Config error Line {issue.line}: {issue.path} — {issue.message}", err=True
                )
            raise typer.Exit(code=1)
        cfg = val.config

    eff_provider = provider or cfg.provider
    eff_local = local_only or cfg.local_only
    client = LLMClient.from_preset(eff_provider, local_only=eff_local)
    gh = GitHubRESTClient(token=token)
    embedder: Embedder = HashEmbedder() if hash_embed else FastEmbedder(cfg.embeddings.model)
    sandbox = DockerSandboxRunner(
        config=SandboxConfig(
            base_image=cfg.sandbox.base_image,
            auto_detect_gvisor=cfg.sandbox.auto_detect_gvisor,
            limits=SandboxLimits(
                cpus=cfg.sandbox.cpus,
                memory_limit=cfg.sandbox.memory_limit,
                pids_limit=cfg.sandbox.pids_limit,
                timeout_seconds=cfg.sandbox.timeout_seconds,
            ),
        )
    )
    try:
        result = run_github_action_event(
            event_name=event_name,
            event_payload=event_payload,
            repo_slug=repo_slug,
            git_repo=git_repo,
            llm_client=client,
            gh_client=gh,
            sandbox=sandbox,
            config=cfg,
            embedder=embedder,
            run_proofs=run_proofs,
            run_static=run_static,
        )
    finally:
        gh.close()

    gh_out = os.environ.get("GITHUB_OUTPUT", "").strip()
    if gh_out:
        write_github_outputs(Path(gh_out), result)
    typer.echo(result.model_dump_json())


@app.command()
def serve(
    repo_path: Annotated[
        Path, typer.Option("--repo", help="Workspace git repository root.")
    ] = Path("."),
    host: Annotated[str, typer.Option("--host", help="Loopback bind host only.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Port (`0` selects an ephemeral port).")] = 0,
    token: Annotated[
        str | None,
        typer.Option("--token", help="Session Bearer token (random if omitted)."),
    ] = None,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", help="Optional `.proveit.yml` path."),
    ] = None,
) -> None:
    """Start local 127.0.0.1 HTTP + SSE server for the VS Code extension."""
    cfg = ProveItConfig()
    target_cfg = config_path or (Path(repo_path) / ".proveit.yml")
    if target_cfg.exists():
        val = load_config_file(target_cfg)
        if val.valid and val.config is not None:
            cfg = val.config

    service = LocalWorkspaceService(repo_path=repo_path, config=cfg)
    try:
        server = ProveItLocalServer(service, host=host, port=port, session_token=token)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        json.dumps(
            {
                "host": server.host,
                "port": server.port,
                "token": server.session_token,
            }
        ),
        nl=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


@bench_app.callback(invoke_without_command=True)
def bench_main(
    ctx: typer.Context,
    repo: Annotated[
        Path | None,
        typer.Option("--repo", help="Run per-repo Trust Score (Review + Ask) on repository."),
    ] = None,
    repo_name: Annotated[
        str | None,
        typer.Option("--repo-name", help="Display slug for Trust Score report."),
    ] = None,
    license_name: Annotated[
        str,
        typer.Option("--license", help="SPDX license string for Trust Score report."),
    ] = "Unknown",
    rev: Annotated[str, typer.Option("--rev", help="Target ref/SHA for `--repo`.")] = "HEAD",
    max_mutations: Annotated[
        int,
        typer.Option("--max-mutations", help="AST mutations cap for `--repo`."),
    ] = 6,
    max_ask: Annotated[
        int,
        typer.Option("--max-ask", help="Docstring/code-graph Ask questions cap for `--repo`."),
    ] = 12,
    hash_embed: Annotated[
        bool,
        typer.Option("--hash-embed/--no-hash-embed", help="Use deterministic hash embeddings."),
    ] = False,
    small: Annotated[
        bool,
        typer.Option("--small", help="Run the small ProveBench suite (`bench_small_v1.jsonl`)."),
    ] = False,
    cases_path: Annotated[
        Path,
        typer.Option("--cases", help="Path to ProveBench cases JSONL."),
    ] = Path("bench/manifests/bench_small_v1.jsonl"),
    manifest_name: Annotated[
        str,
        typer.Option("--manifest-name", help="Manifest label stored in run summary."),
    ] = "python_oss_v1",
    provider: Annotated[
        str,
        typer.Option(
            "--provider",
            help="Provider preset (`offline` deterministic script, or live `gemini`/`ollama`).",
        ),
    ] = "offline",
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Confirm live benchmark calls above free-tier cap."),
    ] = False,
    ablations: Annotated[
        bool | None,
        typer.Option("--ablations/--no-ablations", help="Run full review ablation ladder."),
    ] = None,
    with_docker: Annotated[
        bool,
        typer.Option("--docker/--no-docker", help="Execute proofs in DockerSandboxRunner."),
    ] = False,
    out_dir: Annotated[
        Path | None,
        typer.Option("--out", help="Output directory for metrics/report/badge files."),
    ] = None,
) -> None:
    """Run ProveBench (`--small`) or per-repo Trust Score (`--repo .`)."""
    if ctx.invoked_subcommand is not None:
        return

    eff_provider = provider.strip().lower()
    is_offline = eff_provider in ("offline", "fake", "")
    sandbox = DockerSandboxRunner() if with_docker else None

    def _live_factory(_case: object) -> LLMClient:
        return LLMClient.from_preset(eff_provider)

    if repo is not None:
        slug = repo_name or repo.resolve().name
        est_live = (max_mutations * 3 + max_ask * 2) if not is_offline else 0
        if not is_offline and est_live > 20 and not yes:
            typer.echo(
                f"Aborted: estimated ~{est_live} live requests (>20); pass --yes to confirm.",
                err=True,
            )
            raise typer.Exit(code=2)
        report = run_repo_trust_bench(
            repo,
            repo_name=slug,
            license_name=license_name,
            rev=rev,
            max_mutations=max_mutations,
            max_ask_questions=max_ask,
            hash_embed=hash_embed,
            llm_factory=None if is_offline else _live_factory,
            ask_llm_factory=None if is_offline else (lambda: LLMClient.from_preset(eff_provider)),
            sandbox=sandbox,
            provider_label=(
                "offline-scripted-pipeline (0 live LLM calls)" if is_offline else eff_provider
            ),
            run_ablations=bool(ablations) if ablations is not None else False,
        )
        target_out = out_dir or Path("bench/results") / f"trust-{slug.replace('/', '_')}"
        jp, mp, sp = save_trust_report(report, target_out)
        typer.echo(render_trust_report_markdown(report))
        typer.echo(f"Saved Trust Report & SVG badge to {jp}, {mp}, {sp}")
        return

    if not small and not cases_path.exists():
        typer.echo(ctx.get_help())
        raise typer.Exit()

    target_cases = Path("bench/manifests/bench_small_v1.jsonl") if small else cases_path
    cases = load_bench_cases(target_cases)
    run_abls = bool(is_offline) if ablations is None else ablations

    if not is_offline:
        est_reqs, est_cost = estimate_bench_requests(cases, run_proofs=True, run_ablations=run_abls)
        typer.echo(
            f"Live ProveBench ({eff_provider}) over {len(cases)} cases: "
            f"estimated ~{est_reqs} LLM requests, ${est_cost:.4f}."
        )
        if est_reqs > 20 and not yes:
            typer.echo(
                "Aborted: estimated requests > 20; pass --yes to confirm live ProveBench run.",
                err=True,
            )
            raise typer.Exit(code=2)

    run_id = "bench-small-offline" if (small and is_offline) else f"bench-{eff_provider}"
    target_out = out_dir or Path("bench/results") / run_id
    summary = run_bench_suite(
        cases,
        run_id=run_id,
        manifest_name=manifest_name,
        llm_factory=None if is_offline else _live_factory,
        sandbox=sandbox,
        provider_label=(
            "offline-scripted-pipeline (0 live LLM calls)" if is_offline else eff_provider
        ),
        run_ablations=run_abls,
    )
    json_path, md_path = save_bench_run(summary, target_out)
    typer.echo(render_bench_markdown(summary))
    typer.echo(f"Saved ProveBench results to {json_path} and {md_path}")


@bench_app.command("mine")
def bench_mine(
    repo_path: Annotated[Path, typer.Argument(help="Path to local git repository.")],
    repo_name: Annotated[str, typer.Option("--repo-name", help="owner/repo slug.")] = "",
    license_name: Annotated[str, typer.Option("--license", help="SPDX license ID.")] = "MIT",
    cutoff_date: Annotated[str, typer.Option("--cutoff", help="ISO cutoff date.")] = "2025-03-01",
    max_commits: Annotated[int, typer.Option("--max-commits")] = 200,
    max_szz: Annotated[int, typer.Option("--max-szz")] = 15,
    max_clean: Annotated[int, typer.Option("--max-clean")] = 8,
    out: Annotated[Path, typer.Option("--out")] = Path("bench/manifests/mined_cases.jsonl"),
) -> None:
    """Mine SZZ bug-introducing commits and clean commits from git history."""
    repo = GitRepo(repo_path)
    slug = repo_name or repo.root.name
    szz_cases, warnings = mine_szz_cases(
        repo,
        repo_name=slug,
        license_name=license_name,
        cutoff_date=cutoff_date,
        max_commits=max_commits,
        max_cases=max_szz,
    )
    for w in warnings:
        typer.echo(f"Warning: {w}", err=True)
    clean_cases = mine_clean_commits(
        repo,
        repo_name=slug,
        license_name=license_name,
        cutoff_date=cutoff_date,
        max_commits=max_commits,
        max_cases=max_clean,
        exclude_shas={c.head_sha for c in szz_cases},
    )
    all_cases: list[BenchCase] = [*szz_cases, *clean_cases]
    save_bench_cases(out, all_cases)
    typer.echo(f"Mined szz={len(szz_cases)}, clean={len(clean_cases)} cases from {slug} -> {out}")


@bench_app.command("mutate")
def bench_mutate(
    repo_path: Annotated[Path, typer.Argument(help="Path to local git repository.")],
    repo_name: Annotated[str, typer.Option("--repo-name", help="owner/repo slug.")] = "",
    license_name: Annotated[str, typer.Option("--license", help="SPDX license ID.")] = "MIT",
    rev: Annotated[str, typer.Option("--rev")] = "HEAD",
    max_mutations: Annotated[int, typer.Option("--max-mutations")] = 12,
    max_clean: Annotated[int, typer.Option("--max-clean")] = 4,
    out: Annotated[Path, typer.Option("--out")] = Path("bench/manifests/mutated_cases.jsonl"),
) -> None:
    """Generate AST-mutation cases (on test-covered functions) and clean comment cases."""
    repo = GitRepo(repo_path)
    sha = repo.resolve_ref(rev)
    slug = repo_name or repo.root.name
    graph = build_code_graph_from_repo(repo, sha)
    mut_cases = build_mutation_cases(
        repo, graph, repo_name=slug, license_name=license_name, max_cases=max_mutations
    )
    clean_cases = build_clean_comment_cases(
        repo, graph, repo_name=slug, license_name=license_name, max_cases=max_clean
    )
    save_bench_cases(out, [*mut_cases, *clean_cases])
    typer.echo(
        f"Generated mutations={len(mut_cases)}, clean={len(clean_cases)} for {slug} -> {out}"
    )


@bench_app.command("label")
def bench_label(
    run_path: Annotated[Path, typer.Argument(help="Path to ProveBench run dir or metrics.json.")],
    max_samples: Annotated[int, typer.Option("--max-samples")] = 20,
) -> None:
    """Interactively label proof validity on a sample of ProveBench results."""
    valid, invalid, skipped = label_bench_run_interactive(run_path, max_samples=max_samples)
    typer.echo(f"Proof labeling complete: valid={valid}, invalid={invalid}, skipped={skipped}")


@bench_app.command("compare")
def bench_compare(
    run_a: Annotated[Path, typer.Argument(help="Baseline ProveBench run dir or metrics.json.")],
    run_b: Annotated[Path, typer.Argument(help="Candidate ProveBench run dir or metrics.json.")],
) -> None:
    """Print a Markdown comparison table between two ProveBench runs."""
    a = load_bench_run(run_a)
    b = load_bench_run(run_b)
    typer.echo(compare_bench_runs(a, b))


@learn_app.command("aggregate")
def learn_aggregate(
    events_path: Annotated[Path, typer.Argument(help="Path to feedback events JSONL.")],
    out: Annotated[
        Path,
        typer.Option("--out", help="Destination `.proveit/learned.yml` path."),
    ] = Path(".proveit/learned.yml"),
    min_samples: Annotated[int, typer.Option("--min-samples")] = 5,
    suppress_threshold: Annotated[float, typer.Option("--suppress-threshold")] = 0.70,
    collapse_threshold: Annotated[float, typer.Option("--collapse-threshold")] = 0.45,
) -> None:
    """Aggregate maintainer feedback events into `.proveit/learned.yml`."""
    from proveit.learn import aggregate_feedback

    events = load_feedback_events(events_path)
    cfg = aggregate_feedback(
        events,
        min_samples=min_samples,
        suppress_threshold=suppress_threshold,
        collapse_threshold=collapse_threshold,
    )
    save_learned_config(out, cfg)
    typer.echo(
        f"Aggregated {cfg.source_events_count} events -> {out} ({len(cfg.rules)} active rule(s))."
    )


@learn_app.command("propose")
def learn_propose(
    events_path: Annotated[Path, typer.Argument(help="Path to feedback events JSONL.")],
    repo_slug: Annotated[str, typer.Option("--repo-slug", help="GitHub owner/repo.")],
    base_branch: Annotated[str, typer.Option("--base")] = "main",
    learned_path: Annotated[Path, typer.Option("--learned")] = Path(".proveit/learned.yml"),
    min_samples: Annotated[int, typer.Option("--min-samples")] = 5,
    submit_pr: Annotated[
        bool,
        typer.Option("--submit-pr/--dry-run", help="Submit GitHub PR using GITHUB_TOKEN."),
    ] = False,
) -> None:
    """Preview or submit a `.proveit/learned.yml` Pull Request proposal."""
    events = load_feedback_events(events_path)
    existing = load_learned_config(learned_path)
    prev_yaml = dump_learned_yaml(existing) if learned_path.exists() else ""
    _, proposal = build_learned_proposal(
        events,
        repo_slug=repo_slug,
        base_branch=base_branch,
        existing_config=existing if learned_path.exists() else None,
        previous_yaml=prev_yaml,
        min_samples=min_samples,
    )
    typer.echo(proposal.body_markdown)
    if submit_pr:
        token = os.environ.get("GITHUB_TOKEN", "").strip()
        if not token:
            typer.echo("Missing GITHUB_TOKEN to submit PR.", err=True)
            raise typer.Exit(code=1)
        gh = GitHubRESTClient(token=token)
        try:
            url = submit_learned_pr(gh, proposal)
        finally:
            gh.close()
        typer.echo(f"Opened `.proveit/learned.yml` PR: {url}")


@github_app_cli.command("serve")
def github_app_serve(
    host: Annotated[str, typer.Option("--host")] = "0.0.0.0",
    port: Annotated[int, typer.Option("--port")] = 8080,
    database_url: Annotated[
        str,
        typer.Option("--database-url", envvar="PROVEIT_DATABASE_URL"),
    ] = "sqlite:///.proveit/app_jobs.sqlite",
    webhook_secret: Annotated[
        str,
        typer.Option("--webhook-secret", envvar="GITHUB_WEBHOOK_SECRET"),
    ] = "",
) -> None:
    """Run self-hosted FastAPI GitHub App webhook & metrics server."""
    if not webhook_secret.strip():
        typer.echo("Missing GITHUB_WEBHOOK_SECRET for webhook HMAC verification.", err=True)
        raise typer.Exit(code=1)

    import uvicorn

    queue = JobQueue(database_url)
    fastapi_app = create_app(queue=queue, webhook_secret=webhook_secret.strip())
    try:
        uvicorn.run(fastapi_app, host=host, port=port)
    finally:
        queue.close()


@github_app_cli.command("worker")
def github_app_worker(
    database_url: Annotated[
        str,
        typer.Option("--database-url", envvar="PROVEIT_DATABASE_URL"),
    ] = "sqlite:///.proveit/app_jobs.sqlite",
    max_workers: Annotated[int, typer.Option("--max-workers")] = 4,
    provider: Annotated[str, typer.Option("--provider")] = "gemini",
    app_id: Annotated[str, typer.Option("--app-id", envvar="GITHUB_APP_ID")] = "",
    private_key_pem: Annotated[
        str,
        typer.Option("--private-key", envvar="GITHUB_APP_PRIVATE_KEY"),
    ] = "",
    once: Annotated[
        bool,
        typer.Option("--once", help="Drain ready jobs once and exit."),
    ] = False,
) -> None:
    """Run ProveIt App queue worker processing `SKIP LOCKED` jobs."""
    queue = JobQueue(database_url)
    tok_mgr = (
        InstallationTokenManager(app_id=app_id, private_key_pem=private_key_pem)
        if app_id.strip() and private_key_pem.strip()
        else None
    )
    handler = build_default_app_job_handler(
        token_manager=tok_mgr,
        static_token=os.environ.get("GITHUB_TOKEN", "").strip(),
        provider=provider,
    )
    worker = AppWorker(queue=queue, handler=handler, max_workers=max_workers)
    try:
        if once:
            processed = worker.drain_concurrent()
            typer.echo(f"Processed {processed} queued job(s).")
        else:
            worker.run_forever()
    except KeyboardInterrupt:
        worker.stop()
    finally:
        if tok_mgr is not None:
            tok_mgr.close()
        queue.close()


def main() -> None:
    """Run the Typer CLI application."""
    app()
