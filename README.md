# ProveIt

[![CI](https://github.com/roohi147/ProveIt/actions/workflows/ci.yml/badge.svg)](https://github.com/roohi147/ProveIt/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)

**ProveIt is an open-source, self-hostable AI agent for your codebase that proves what it says—combining citation-verified Q&A (`Ask`) and differential sandbox test proofs (`Review`) on one shared engine.**

---

## Core Principle: Evidence Over Opinion

Every claim in Ask answers and every finding in PR reviews carries an explicit evidence level:

1. **`PROVEN`** — executed inside a network-isolated Docker sandbox (`Verified by execution` Python check for Ask; minimal `pytest` / `vitest` / `jest` test passing on `base` and failing 3x on `head` for Review).
2. **`CONFIRMED`** — backed by deterministic verification (SHA-pinned `file:start-end` citation verifier, sandboxed `ruff`/`mypy` diagnostics on changed hunks, or AST call-graph blast radius).
3. **`UNVERIFIED`** — LLM opinion only (collapsed in summaries or dropped by default).

## Quickstart (< 5 Minutes)

### CLI (`uvx` or `pip`, PyPI package `proveit-ai`)

```bash
export GEMINI_API_KEY="your-google-ai-studio-free-key"
cd /path/to/any-git-repo

uvx --from proveit-ai proveit index .
uvx --from proveit-ai proveit ask "Where is authentication handled?" --verbose
uvx --from proveit-ai proveit review --base main
```

Or install the `proveit` CLI persistently via `pip install proveit-ai` (or `uv tool install proveit-ai`).

100% offline with local Ollama (fits comfortably in 8 GB RAM):

```bash
ollama pull qwen2.5-coder:3b
ollama pull qwen3.5:4b
proveit ask "What happens if count <= 0?" --provider ollama --local-only
```

### GitHub Action, VS Code Extension, & Self-Hosted App
- **GitHub Action:** automated PR reviews + `/proveit ask` & `/proveit review` comments ([setup guide](docs/github-action.md))
- **VS Code Extension:** `Ask ProveIt` sidebar chat with clickable citations + `Review my changes` Problems panel ([extension guide](docs/vscode-extension.md))
- **Self-Hosted App Mode:** FastAPI webhooks + PostgreSQL `SKIP LOCKED` queue + `pgvector` + Prometheus ([App guide](docs/app-mode.md))
- **Demos:** Interactive VS Code Ask & PR review screen recordings can be captured locally once connected to a desktop session & remote test PR (see [quickstart](docs/quickstart.md)).

## Measured Evaluation Snapshot

> **`ask_qa_v2` dataset note:** [`evals/datasets/ask_qa_v2.jsonl`](evals/datasets/ask_qa_v2.jsonl) contains `144` natural developer questions (`97` dev, `47` test; `25` smoke) derived from `150` LLM-generated candidates verified against the pinned source code by an independent LLM review pass (`83` approved unchanged, `61` fixed and approved, `6` rejected; marked `"review": "llm-verified"`, pending live Gemini evaluation in `ask_qa_v2`).

All numbers below trace directly to committed artifacts in [`evals/EXPERIMENTS.md`](evals/EXPERIMENTS.md) and [`bench/results/`](bench/results/):

| Benchmark | Measured Result | Scope & Notes |
|---|---|---|
| **Ask Retrieval** (`EXP-005`, 5 OSS repos) | Recall@12 **`0.8970`** (`[0.8515, 0.9394]`, `dev` `n=165`) / **`0.8608`** (`test` `n=79`), MRR `0.7565` / `0.7485` | Hybrid RRF (`k=60`) + additive `CodeGraph` expansion (`+0.0788` Recall over standalone BM25 `0.8182`) |
| **Semantic Cache Guard** (`EXP-008`) | Guarded false-hit rate **`0.0000`**, raw paraphrase hit `1.0000` (`n=25` pairs) | Threshold `0.90` + mandatory `(repo, commit_sha, context_hash)` check (`guarded_hit_rate=0.0000`) |
| **ProveBench Ablation** (`bench-small-offline`) | Recall `1.0000` (`[1.0000, 1.0000]`, `n=15`), FP/clean PR **`0.0000`** (`n=5`), Guard discard `0.6250` | Deterministic `FakeLLM` + `OfflineBenchSandbox` across 15 OSS AST mutations (7 operators) & 5 clean PRs (`0` live calls) |
| **Per-Repo Trust Score** (`--hash-embed`) | `jd/tenacity`: **`85/100`** (`High`); `encode/httpx`: **`76/100`** (`Moderate`) | Self-check combining AST-mutation Review & docstring Ask retrieval (`bench/results/`) |

## Honest Related Work & How ProveIt Differs

ProveIt builds on open-source and commercial tools including [Qodo PR-Agent](https://github.com/qodo-ai/pr-agent), CodeRabbit, Greptile, Ellipsis, and Sweep, alongside research benchmarks [c-CRAB](https://arxiv.org/abs/2603.23448), CR-Bench, [SWE-QA](https://github.com/peng-weihan/SWE-QA-Bench), and [RepoQA](https://github.com/evalplus/repoqa). See [docs/related-work.md](docs/related-work.md) for details.

ProveIt focuses specifically on combining verified Q&A + differential PR proofs + per-repo self-benchmarking (`proveit bench --repo .`) + transparent `.proveit/learned.yml` PR feedback in one Apache-2.0 engine runnable on Gemini free tier or offline Ollama.

## Documentation

- [Quickstart (< 5 min)](docs/quickstart.md) | [Configuration Reference](docs/configuration.md) | [Cost & Free-Tier Guide](docs/cost-and-free-tier.md)
- [How Ask Works](docs/how-ask-works.md) | [How Proofs Work](docs/how-proofs-work.md) | [Architecture](docs/architecture.md) | [Design Decisions](docs/DESIGN_DECISIONS.md)
- [Evaluation Results](docs/evaluation.md) | [ProveBench & Trust Score](docs/bench.md) | [Related Work](docs/related-work.md)
- [Threat Model](docs/threat-model.md) | [Sandbox Security](docs/security.md) | [Privacy](docs/privacy.md) | [FAQ](docs/faq.md)

## License

[Apache-2.0](LICENSE)
