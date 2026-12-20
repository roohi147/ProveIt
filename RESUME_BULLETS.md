# ProveIt Resume Bullets (Measured Numbers Only)

Each bullet is `<= 35` words and traces every metric directly to committed files in `evals/runs/`, `bench/results/`, `docs/`, or the latest verified test run.

## Final Resume Bullets

- Built ProveIt, an Apache-2.0 codebase AI agent using hybrid BM25/vector RRF plus CodeGraph retrieval (`0.8970` dev / `0.8608` test Recall@12) and context-guarded semantic caching (`0.0000` false hits) within `384.9 MB` RSS.
- Engineered a networkless Docker PR reviewer proving Python/TS bugs via differential base/head test execution, achieving `1.0000` recall, `0.0000` clean-PR false positives, and `0.6250` guard discard on `20` offline ProveBench cases.
- Shipped CLI, GitHub Action, VS Code extension, and FastAPI/Postgres `SKIP LOCKED` App worker (`88%` coverage, `100` offline tests), scoring `85/100` (`jd/tenacity`) and `76/100` (`encode/httpx`) on offline Trust Score runs.

## Number Traceability

| Number / Metric | Meaning | Committed Evidence File |
|---|---|---|
| `0.8970` / `0.8608` Recall@12 | `dev` (`n=165`) & held-out `test` (`n=79`) retrieval recall with additive CodeGraph | [`evals/runs/phase7-dev-hybrid_graph_k12/report.md`](evals/runs/phase7-dev-hybrid_graph_k12/report.md), [`evals/runs/20261219T123230Z-phase8-test-hybrid-graph-k12/report.md`](evals/runs/20261219T123230Z-phase8-test-hybrid-graph-k12/report.md) |
| `0.0000` false hits | `SemanticAskCache` `guarded_false_hit_rate` at cosine `>= 0.90` + `(repo, commit_sha, context_hash)` (`n=25` neg pairs) | [`evals/runs/phase8-semantic-sweep/report.json`](evals/runs/phase8-semantic-sweep/report.json) |
| `384.9 MB` RSS | Measured peak RSS with `FastEmbedder` + `FastEmbedReranker` + `50,615`-line `sqlalchemy` AST graph | [`docs/dev-setup.md`](docs/dev-setup.md#L74-L80) |
| `1.0000` recall, `0.0000` clean FP, `0.6250` discard | ProveBench offline `full_proof` across `15` OSS AST mutations + `5` clean PRs (`FakeLLM` + `OfflineBenchSandbox`) | [`bench/results/bench-small-offline/metrics.json`](bench/results/bench-small-offline/metrics.json) |
| `85/100`, `76/100` | Per-repo Trust Score (`--hash-embed`, offline) on `jd/tenacity` & `encode/httpx` | [`bench/results/trust-jd_tenacity/trust_report.md`](bench/results/trust-jd_tenacity/trust_report.md), [`bench/results/trust-encode_httpx/trust_report.md`](bench/results/trust-encode_httpx/trust_report.md) |
| `88%` coverage, `100` offline tests | `pytest -m "not live and not integration"` statement coverage & test count | Verified in Phase 20 `pytest` run (`pyproject.toml`) |
