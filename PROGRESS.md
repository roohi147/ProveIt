# ProveIt Build Progress

- **Current Phase:** Phase 20 — Results & Resume Kit (complete — all Phases 0–20 finished)
- **Next Phase:** Optional post-release user steps (human labeling of `ask_qa_v1_candidates.jsonl`, live Gemini evals with `--yes`, pushing tag `v0.1.0`)
- **Resume Command:** `make lint && make typecheck && make test` (or `ruff check src tests && ruff format --check src tests && mypy --strict src && pytest -m "not live and not integration"`)

## Completed Phases
| Phase | Name | Date | Notes |
|---|---|---|---|
| 0 | Setup & Design | 2026-12-19 | Skeleton, CI, docs, CLI stub, smoke tests |
| 1 | Git & Diff Core | 2026-12-19 | Diff parser, line mapping, filters, GitRepo, worktrees, blame/log, property + fixture tests |
| 2 | Code Graph & Chunking | 2026-12-19 | tree-sitter Py/JS/TS/TSX + Markdown parser, line-partition chunking, call graph, test mapping, blast radius, cache |
| 3 | LLM Layer | 2026-12-19 | OpenAI-compat (Gemini/Ollama) + Anthropic + FakeLLM, structured output + repair, tool JSON fallback, budgets, RPM/429 backoff, exact cache, prompt registry |
| 4 | Index & Hybrid Retrieval | 2026-12-19 | Code-aware FTS5 BM25, fastembed + sqlite-vec + numpy fallback, incremental SHA index, RRF, cross-encoder/LLM rerank, graph expansion, packing, 50k-line benchmark |
| 5 | Sandbox | 2026-12-19 | Hardened Docker runner, gVisor detection, two-step EnvBuilder, XXE-safe JUnit XML parser, `docs/security.md`, CI Docker job |
| 6 | Eval Framework + Dataset v1 + Baseline | 2026-12-19 | Eval metrics + 95% bootstrap CIs, LLMJudge + calibration, labeling CLI, 274-item candidate dataset across 5 OSS repos, BM25/Vector/Hybrid RRF baselines, smoke CI gate, `EXPERIMENTS.md`; also added `git cat-file --batch` in `GitRepo` |
| 7 | Ask Agent | 2026-12-19 | Explicit tool loop (8 tools), untrusted delimiters, SHA-pinned deterministic + entailment citation verifier, sandboxed `run_python`, calibrated abstention, traces + `proveit ask`/`explain`, injection suite, graph expansion eval (`EXP-004`/`EXP-005`) |
| 8 | Caching & Optimization | 2026-12-19 | SQLite `EmbeddingCache`/`CachedEmbedder`, SHA-keyed `RetrievalCache`, `SemanticAskCache` (commit SHA + `top_context_hash` guard, `thr=0.90` chosen via `EXP-008`), `StageLatencies`, `fast_model`/`strong_model` routing trace (`models_used`), cross-encoder + held-out test ablations (`EXP-006`..`EXP-008`) |
| 9 | Review Findings | 2026-12-19 | `proveit.review`: merge-base diff + filtering + size caps, `CodeGraph` blast radius + `HybridRetriever` context, `<untrusted_pr_data>` candidate prompt (`prompts/review_candidates.v1.j2`), deterministic hallucination guard, dedupe/ranking, stable fingerprints |
| 10 | Proof Engine | 2026-12-19 | `proveit.proof`: test synthesis & repair prompts (`proof_synthesize.v1.j2`, `proof_repair.v1.j2`), AST import/builtin/path safety pre-checks, differential git worktree sandbox runs, deterministic JUnit XML N4 classifier (`PROVEN_REGRESSION`/`PROVEN_DEFECT`), 3x flake check, budgets |
| 11 | Static + Render + CLI | 2026-12-20 | `.proveit.yml` schema + line-numbered validator (`proveit config validate`), sandboxed `ruff`/`mypy` diff-mapped confirmation (`proveit.static`), N5 policy engine, Markdown/JSON/SARIF 2.1.0 renderers with golden fixtures, `ReviewOrchestrator` + `proveit review` CLI |
| 12 | Security Hardening | 2026-12-20 | `proveit.security`: secret redaction wired into `LLMClient.complete`, `wrap_untrusted_*`, `TraceStore`, `structlog`, & Ask/Review renderers; HMAC/replay/maintainer/loopback boundary guards; Ask+Review injection suites; `local_only` & redaction suites; finalized `threat-model.md`, `privacy.md`, `SECURITY.md`, CI `pip-audit`/`npm audit` |
| 13 | GitHub Action | 2026-12-20 | `proveit.github`: `GitHubRESTClient` (primary/secondary rate-limit backoff, redacted errors), `action.yml`, `docker/Dockerfile`, `proveit action` CLI, in-place summary marker (`<!-- proveit:summary -->`) & deduped fingerprint inlines, fork-safe `pull_request` + maintainer `/proveit ask`/`review` commands, `.github/workflows/proveit-dogfood.yml`, `docs/github-action.md` |
| 14 | VS Code Extension | 2026-12-20 | `proveit.server.local` (`proveit serve` bound to `127.0.0.1`, random Bearer token, strict Origin check, SSE `/v1/ask/stream`, uncommitted `/v1/review`), `vscode-extension/` TypeScript extension (`AskViewProvider`, clickable citations, `ReviewDiagnosticsController` Problems+decorations, `SecretStorage` keys, status bar, `esbuild`, `eslint`/`tsc`, `@vscode/test-electron` suite, `docs/vscode-extension.md`) |
| 15 | ProveBench | 2026-12-20 | `proveit.bench` (`models`, `szz` blame miner ignoring trivial whitespace/comments + clean commits, `mutation` with 7 AST operators on `CodeGraph.tests_for` functions, `metrics` ±3L overlap + bootstrap 95% CIs + contamination splits + Honest Limitations, `runner` ablation ladder, `labeling` proof-validity CLI), `proveit bench` CLI, `bench/manifests/{python_oss_v1.json,bench_small_v1.jsonl}`, `bench/results/bench-small-offline/`, `docs/bench.md`; also extended `filter_hallucinated_findings` for `ClassName.method` symbols |
| 16 | Trust Score & Learning | 2026-12-20 | `proveit.bench.trust` (`proveit bench --repo .` combining Review + docstring Ask self-check, bootstrap CIs, Trust Score report & SVG badge, verified on `jd/tenacity` & `encode/httpx`), `proveit.learn` (`models`, `aggregator`, `proposer` collecting 👍/👎/`resolved_no_change` and opening `.proveit/learned.yml` PR proposals via `GitHubRESTClient`), `.proveit/learned.yml` policy enforcement in `apply_review_policy` + `ReviewOrchestrator`, `proveit learn` CLI, `docs/bench.md` |
| 17 | App Mode | 2026-12-20 | `proveit.server` App Mode: least-privilege GitHub App RS256 JWT + cached `InstallationToken` masking secrets (`auth.py`), `AppMetrics` Prometheus `/metrics` exposition (`metrics.py`), SQLAlchemy 2.x `JobQueue` with `SELECT ... FOR UPDATE SKIP LOCKED`, exponential backoff retries, `dead_letter`, & idempotency (`queue.py`), `PgVectorIndexStore` schema & `<=>` similarity queries (`pgvector_store.py`), bounded-concurrency `AppWorker` (`worker.py`), FastAPI `/webhooks/github` + `/healthz` + `/readyz` + `/metrics` (`app.py`), `proveit app serve`/`worker`, `docker-compose.yml`, `docs/app-mode.md` |
| 18 | JS/TS Proofs | 2026-12-20 | `DockerSandboxRunner.run_js_test` & `detect_js_test_runner` (`vitest`/`jest` with JUnit XML collection), `run_js_ast_precheck` (tree-sitter JS/TS/TSX blocking `fs`/`net`/`http`/`child_process`/`eval`/`Function`/`fetch`), JS module-not-found broken test detection in `classifier.py`, `prompts/proof_synthesize_js.v1.j2`, multi-language routing in `ProofEngine` + `ReviewOrchestrator` TypeScript E2E regression proof tests (`tests/unit/test_js_ts_proofs.py`) |
| 19 | Release & Docs | 2026-12-20 | Bumped `0.1.0`, bundled `prompts/` into wheel via `force-include` + `resolve_prompts_dir` fallback, added `.github/workflows/{release,docs}.yml` (PyPI OIDC, GHCR multi-arch, Marketplace + Open VSX, Pages), `mkdocs.yml` + complete docs (`quickstart`, `configuration`, `how-ask-works`, `how-proofs-work`, `evaluation`, `related-work`, `cost-and-free-tier`, `faq`), updated `README.md`, `CONTRIBUTING.md`, `dependabot.yml`, wheel smoke & packaging tests |
| 20 | Results & Resume Kit | 2026-12-20 | Verified every eval/bench/trust/memory artifact across `evals/runs/`, `bench/results/`, and `docs/dev-setup.md`; updated `docs/evaluation.md` & `README.md` with exact guarded vs. raw semantic-cache numbers; wrote `INTERVIEW_PREP.md` (64 Q&As), `RESUME_BULLETS.md` (3 bullets <= 35 words with full traceability), and `tests/unit/test_phase20_kit.py` |

## Key Decisions Recorded
- Project name kept as **ProveIt** (`proveit`) after checking PyPI/VS Code Marketplace availability (`sandialabs/Prove-It` noted on GitHub in formal math).
- Explicit pipeline/agent loop with no LangChain/LlamaIndex/CrewAI (`docs/DESIGN_DECISIONS.md`).
- Gemini free-tier defaults planned: `gemini-2.5-flash-lite` (`fast`), `gemini-2.5-flash` (`strong`); Ollama local defaults for 8 GB RAM: `qwen3.5:4b` / `qwen2.5-coder:7b`.

## Deferred Items
- `evals/datasets/ask_qa_v1.jsonl` approval: 274 candidates drafted in `evals/datasets/ask_qa_v1_candidates.jsonl` (`approved: false`), awaiting user review via `proveit eval label evals/datasets/ask_qa_v1_candidates.jsonl`.
- 50-item LLM-judge vs. human calibration run deferred until Ask Agent answers exist in Phase 7 (rubric + `compute_judge_calibration` implemented and unit-tested).

## Known Issues / Environment Notes
- On the Windows host shell, `make` is not installed (`wsl --status` returned `Wsl/E_ACCESSDENIED` inside the agent sandbox). `uv 0.14.0`, `pytest-cov 7.1.0`, `unidiff`, `tree-sitter*`, `openai`, `respx`, `freezegun`, and `types-PyYAML` were installed, `uv.lock` was generated (123 packages resolved), and lint/typecheck/tests were verified directly via Python 3.13.
- `sqlite_vec 0.1.9` lacks a `py.typed` marker (`# type: ignore[import-untyped]` in `src/proveit/index/store.py` with inline comment).
- Live LLM smoke tests ([tests/live/test_llm_live_smoke.py](file:///d:/ProveIt/tests/live/test_llm_live_smoke.py)) remain pending local run with `GEMINI_API_KEY` + active Ollama.
- GitHub Action live PR run on a remote test repository (with screenshots) remains pending user push/secrets setup on GitHub (`MockTransport` end-to-end tests verify in-place updates, fingerprint deduplication, and fork guards locally).
- Manual VS Code demo GIF recording & live Electron download (`@vscode/test-electron` Chromium/VS Code binary download) remain pending local interactive UI session.
- `fastembed` (`BAAI/bge-small-en-v1.5`, `Xenova/ms-marco-MiniLM-L-6-v2`) models were warmed locally; measured RSS with both ONNX models + 50,615-line `sqlalchemy` AST graph in memory is `384.9 MB` (well within 8 GB RAM).
- Real Docker integration test ([tests/integration/test_sandbox_docker.py](file:///d:/ProveIt/tests/integration/test_sandbox_docker.py)) skipped on Windows host (`//./pipe/docker_engine` unavailable from agent shell); run `PROVEIT_REQUIRE_DOCKER=1 pytest -m integration -v` inside WSL2 with Docker Desktop running (also configured in CI `docker-integration` job).

## Free-Tier LLM Usage Tracker
| Phase | Requests | Input Tokens | Output Tokens | Estimated Cost ($) |
|---|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | $0.00 |
| 1 | 0 | 0 | 0 | $0.00 |
| 2 | 0 | 0 | 0 | $0.00 |
| 3 | 0 | 0 | 0 | $0.00 |
| 4 | 0 | 0 | 0 | $0.00 |
| 5 | 0 | 0 | 0 | $0.00 |
| 6 | 0 | 0 | 0 | $0.00 |
| 7 | 0 | 0 | 0 | $0.00 |
| 8 | 0 | 0 | 0 | $0.00 |
| 9 | 0 | 0 | 0 | $0.00 |
| 10 | 0 | 0 | 0 | $0.00 |
| 11 | 0 | 0 | 0 | $0.00 |
| 12 | 0 | 0 | 0 | $0.00 |
| 13 | 0 | 0 | 0 | $0.00 |
| 14 | 0 | 0 | 0 | $0.00 |
| 15 | 0 | 0 | 0 | $0.00 |
| 16 | 0 | 0 | 0 | $0.00 |
| 17 | 0 | 0 | 0 | $0.00 |
| 18 | 0 | 0 | 0 | $0.00 |
| 19 | 0 | 0 | 0 | $0.00 |
| 20 | 0 | 0 | 0 | $0.00 |
| **Total** | **0** | **0** | **0** | **$0.00** |
