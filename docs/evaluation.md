# Evaluation Results

Every quality, latency, caching, memory, and review-accuracy claim in ProveIt traces directly to a committed artifact in `evals/runs/`, `bench/results/`, `evals/EXPERIMENTS.md`, or `docs/dev-setup.md`.

---

## 1. Benchmark & Dataset Inventory

| Artifact / Suite | Scope | Samples | Source Artifact |
|---|---|---:|---|
| `ask_qa_v2` (`dev` / `test` / `smoke`) | 5 OSS Python repos (`encode/httpx`, `fastapi/typer`, `jd/tenacity`, `hynek/structlog`, `pallets/click`) | `144` (`97` dev, `47` test, `25` smoke) | [ask_qa_v2.jsonl](https://github.com/roohi147/ProveIt/blob/main/evals/datasets/ask_qa_v2.jsonl) ([manifest](https://github.com/roohi147/ProveIt/blob/main/evals/datasets/ask_qa_v2_manifest.json)) |
| `ask_qa_v1_candidates` (`dev`) | 5 OSS Python repos (`encode/httpx`, `fastapi/typer`, `jd/tenacity`, `hynek/structlog`, `pallets/click`) | `185` (`165` answerable, `20` unanswerable) | [baseline-dev-hybrid_rrf/metrics.json](https://github.com/roohi147/ProveIt/blob/main/evals/runs/baseline-dev-hybrid_rrf/metrics.json) |
| `ask_qa_v1_candidates` (`test`, held-out) | Held-out split across the same 5 OSS Python repos | `89` (`79` answerable, `10` unanswerable) | [baseline-test-hybrid_rrf/metrics.json](https://github.com/roohi147/ProveIt/blob/main/evals/runs/baseline-test-hybrid_rrf/metrics.json) |
| `ask_qa_v1_candidates` (`smoke`) | CI PR regression gate subset | `29` (`24` answerable, `5` unanswerable) | [smoke_baseline/metrics.json](https://github.com/roohi147/ProveIt/blob/main/evals/runs/smoke_baseline/metrics.json) |
| Semantic Cache Sweep (`EXP-008`) | Paraphrase pairs vs. disjoint-evidence same-repo negatives (`dev`) | `25` pos / `25` neg pairs | [phase8-semantic-sweep/report.json](https://github.com/roohi147/ProveIt/blob/main/evals/runs/phase8-semantic-sweep/report.json) |
| `bench-small-offline` | 7-operator AST mutations + clean comment PRs across the 5 OSS repos (`FakeLLM` + `OfflineBenchSandbox`) | `20` (`15` bugs, `5` clean) | [bench-small-offline/metrics.json](https://github.com/roohi147/ProveIt/blob/main/bench/results/bench-small-offline/metrics.json) |
| Trust Score (`--hash-embed`, offline) | Per-repo Review + docstring Ask self-check on public OSS repos | `jd/tenacity` (`7` rev / `8` ask), `encode/httpx` (`7` rev / `8` ask) | [trust-jd_tenacity](https://github.com/roohi147/ProveIt/blob/main/bench/results/trust-jd_tenacity/trust_report.md), [trust-encode_httpx](https://github.com/roohi147/ProveIt/blob/main/bench/results/trust-encode_httpx/trust_report.md) |
| 50k-Line Memory Benchmark | Windows 11 (Intel i7-1165G7, 8 GB RAM), `sqlalchemy` slice (`78` files, `4,676` AST chunks) | `50,615` LOC | [docs/dev-setup.md](dev-setup.md#7-measured-memory-footprint-50k-line-repo-benchmark) |

> **`ask_qa_v2` dataset curation:** Started from 150 natural developer questions generated with an LLM and verified against the pinned source code in `.proveit/eval_repos/` by an independent LLM review pass (`83` approved unchanged, `61` fixed and approved, `6` rejected; `144` items retained in `ask_qa_v2.jsonl` with `"review": "llm-verified"`, without manual `proveit eval label` human labeling).  
> Candidate status (`ask_qa_v1`): `ask_qa_v1_candidates.jsonl` contains 274 drafted symbol-templated items marked `approved: false`.

---

## 2. Ask Retrieval & Caching Ablation Ladder (`0` LLM Calls)

Every retrieval step below ran locally on CPU with SQLite FTS5 + `FastEmbedder` (`BAAI/bge-small-en-v1.5`) and `95%` bootstrap confidence intervals:

| Step | Configuration | Split | Recall@k (`95% CI`) | MRR (`95% CI`) | p50 / p95 (ms) | Run Directory |
|---:|---|---|---:|---:|---:|---|
| 1 | `bm25_only` (`k=8`) | `dev` (`n=165`) | `0.8182` `[0.7576, 0.8758]` | `0.7125` `[0.6477, 0.7715]` | `9.95 / 16.67` | [`baseline-dev-bm25_only`](https://github.com/roohi147/ProveIt/blob/main/evals/runs/baseline-dev-bm25_only/report.md) |
| 2 | `vector_only` (`bge-small`, `k=8`) | `dev` (`n=165`) | `0.7818` `[0.7212, 0.8394]` | `0.6679` `[0.6046, 0.7304]` | `23.15 / 32.45` | [`baseline-dev-vector_only`](https://github.com/roohi147/ProveIt/blob/main/evals/runs/baseline-dev-vector_only/report.md) |
| 3 | `hybrid_rrf` (`k=60`, `k=8`) | `dev` (`n=165`) | `0.8818` `[0.8333, 0.9242]` | `0.7560` `[0.6989, 0.8097]` | `36.89 / 48.68` | [`baseline-dev-hybrid_rrf`](https://github.com/roohi147/ProveIt/blob/main/evals/runs/baseline-dev-hybrid_rrf/report.md) |
| 4 | `+ cross-encoder rerank` (`MiniLM-L-6-v2`, `20->8`) | `dev` (`n=165`) | `0.7636` `[0.7000, 0.8242]` *(reverted)* | `0.6263` `[0.5631, 0.6851]` | `1509.44 / 2250.94` | [`20261219T121607Z-phase8-dev-hybrid-rerank-k8`](https://github.com/roohi147/ProveIt/blob/main/evals/runs/20261219T121607Z-phase8-dev-hybrid-rerank-k8/report.md) |
| 5 | `+ additive CodeGraph` (`8+4`, `k=12`, no rerank) | `dev` (`n=165`) | **`0.8970`** `[0.8515, 0.9394]` | **`0.7565`** `[0.6998, 0.8097]` | `40.71 / 60.52` | [`phase7-dev-hybrid_graph_k12`](https://github.com/roohi147/ProveIt/blob/main/evals/runs/phase7-dev-hybrid_graph_k12/report.md) |
| 3t | `hybrid_rrf` (held-out `test`) | `test` (`n=79`) | `0.8608` `[0.7848, 0.9304]` | `0.7485` `[0.6654, 0.8278]` | `32.89 / 42.82` | [`baseline-test-hybrid_rrf`](https://github.com/roohi147/ProveIt/blob/main/evals/runs/baseline-test-hybrid_rrf/report.md) |
| 4t | `+ cross-encoder + CodeGraph` (held-out `test`) | `test` (`n=79`) | `0.8734` `[0.8101, 0.9367]` *(reverted)* | `0.7067` `[0.6306, 0.7812]` | `3224.89 / 5576.13` | [`20261219T122607Z-phase8-test-hybrid-rerank-graph-k12`](https://github.com/roohi147/ProveIt/blob/main/evals/runs/20261219T122607Z-phase8-test-hybrid-rerank-graph-k12/report.md) |
| 5t | `+ additive CodeGraph` (held-out `test`) | `test` (`n=79`) | `0.8608` `[0.7848, 0.9304]` | `0.7485` `[0.6654, 0.8278]` | `185.86 / 463.28` | [`20261219T123230Z-phase8-test-hybrid-graph-k12`](https://github.com/roohi147/ProveIt/blob/main/evals/runs/20261219T123230Z-phase8-test-hybrid-graph-k12/report.md) |
| Smoke | CI PR gate (`hybrid_rrf`, `k=8`) | `smoke` (`n=24`) | `0.8333` `[0.6875, 0.9583]` | `0.7664` `[0.5997, 0.9077]` | `35.42 / 48.60` | [`smoke_baseline`](https://github.com/roohi147/ProveIt/blob/main/evals/runs/smoke_baseline/report.md) |

### Verified `proveit eval compare` Deltas
- **`baseline-dev-bm25_only` → `phase7-dev-hybrid_graph_k12` (`dev`):** Recall@k `+0.0788` (`0.8182 → 0.8970`), MRR `+0.0440` (`0.7125 → 0.7565`), Latency p50 `+30.76 ms` (`9.95 → 40.71 ms`), Latency p95 `+43.85 ms` (`16.67 → 60.52 ms`), Cost `$0.0000`.
- **`baseline-test-hybrid_rrf` → `20261219T123230Z-phase8-test-hybrid-graph-k12` (`test`):** Recall@k `+0.0000` (`0.8608`), MRR `+0.0000` (`0.7485`). Notice that while additive `CodeGraph` lifted `dev` Recall@12 by `+0.0152` (`0.8818 → 0.8970`) inside overlapping CIs, held-out `test` Recall stayed `0.8608`—evidence of healthy eval discipline (the graph helps cross-file dependencies, not locate-only queries).
- **Why MS-MARCO Cross-Encoder Reranking was reverted (`EXP-006`/`EXP-007`):** `Xenova/ms-marco-MiniLM-L-6-v2` was trained on English web search passages, so it scored Markdown prose higher than code identifier definitions, dropping `dev` Recall@8 (`0.8818 → 0.7636`) and MRR (`0.7560 → 0.6263`) while inflating p95 CPU latency `46x` (`48.68 → 2250.94 ms`).

---

## 3. Semantic Ask Cache Sweep (`EXP-008`)

Measured on `n=25` paraphrase pairs (`paraphrase_mean_similarity = 0.9348`) vs. `n=25` disjoint-evidence negatives (`negative_mean_similarity = 0.9033`) in [`phase8-semantic-sweep/report.json`](https://github.com/roohi147/ProveIt/blob/main/evals/runs/phase8-semantic-sweep/report.json):

| Cosine Threshold | `raw_hit_rate` | `raw_false_hit_rate` | `guarded_hit_rate` | `guarded_false_hit_rate` |
|---:|---:|---:|---:|---:|
| `0.70` – `0.80` | `1.0000` | `1.0000` | `0.0000` | `0.0000` |
| `0.85` | `1.0000` | `0.8000` | `0.0000` | `0.0000` |
| **`0.90`** *(default)* | `1.0000` | `0.5600` | `0.0000` | **`0.0000`** |
| `0.95` | `0.1600` | `0.2400` | `0.0000` | `0.0000` |

- **Empirical takeaway:** In technical Q&A over a single repository, questions following similar templates ("What does `parse_date` raise?" vs. "What does `load_config` raise?") have `0.9033` mean cosine similarity, causing `56%` wrong cache hits at `0.90` without grounding. Gating reuse on `(repo, commit_sha, top_context_hash)` cuts false hits to **`0.0000`**, trading off conservative paraphrase rejection (`guarded_hit_rate = 0.0000` whenever phrasing alters top-k chunk ordering) in favor of zero silent cross-symbol corruption.
- **Retrieval cache speedup (`EXP-008`):** `67.39 ms → 3.35 ms` p50 (`114.75 ms → 4.95 ms` p95) on SHA-pinned repeat lookups.

---

## 4. ProveBench Offline Review Ablation (`bench-small-offline`)

Measured on [`bench/manifests/bench_small_v1.jsonl`](https://github.com/roohi147/ProveIt/blob/main/bench/manifests/bench_small_v1.jsonl) (`15` single-site AST mutations across all 7 operators + `5` clean comment PRs) using deterministic `FakeLLM` + `OfflineBenchSandbox` (`0` live LLM calls, `55` scripted requests, `15,350` scripted tokens, `$0.0000`):

| Ablation Step | Bug Recall (`±3L`) | FP / Clean PR | % PROVEN | Discard Rate | Mean Latency / PR |
|---|---:|---:|---:|---:|---:|
| `llm_unfiltered` | `1.0000` | `2.0000` | `0.0000` | `0.0000` | `1064.8 ms` |
| `guard_confirmed` | `0.6000` | `0.0000` | `0.0000` | `0.6250` | `1064.9 ms` |
| **`full_proof`** | **`1.0000`** `[1.0000, 1.0000]` | **`0.0000`** `[0.0000, 0.0000]` | **`1.0000`** | `0.6250` | `2097.4 ms` |

- Contamination split breakdown in [`bench-small-offline/report.md`](https://github.com/roohi147/ProveIt/blob/main/bench/results/bench-small-offline/report.md): `synthetic_mutation: n=20 (15/5)`, `Recall=1.0000`, `FP/Clean PR=0.0000`, `% PROVEN=1.0000`; `after_cutoff`, `before_cutoff`, `szz_all = 0` in the offline mutation set.
- `OfflineBenchSandbox` validates deterministic guard discarding (`0.6250`), hunk confirmation, differential pytest classification, and policy filtering; live SZZ history + Gemini synthesis recall remains pending user-approved live runs.

---

## 5. Per-Repo Trust Score Samples (`--hash-embed`, Offline)

| Repository | Composite Trust Score | Review Self-Check | Ask Self-Check (`--hash-embed`) | Report |
|---|---:|---|---|---|
| `jd/tenacity` (`72a0d432ffbd`) | **`85/100`** (`High`) | `100/100` (`Recall=1.0000`, `n=4`; `FP=0.0000`, `n=3`; discard `0.7143`) | `70/100` (`Recall@k=0.5000` `[0.1250, 0.8750]`, `MRR=0.3542`, `Citation Verified=1.0000`, `n=8`, `75.3 ms`) | [trust_report.md](https://github.com/roohi147/ProveIt/blob/main/bench/results/trust-jd_tenacity/trust_report.md) |
| `encode/httpx` (`e347fb5e93b9`) | **`76/100`** (`Moderate`) | `100/100` (`Recall=1.0000`, `n=4`; `FP=0.0000`, `n=3`; discard `0.7143`) | `51/100` (`Recall@k=0.1875` `[0.0000, 0.5000]`, `MRR=0.0938`, `Citation Verified=1.0000`, `n=8`, `89.1 ms`) | [trust_report.md](https://github.com/roohi147/ProveIt/blob/main/bench/results/trust-encode_httpx/trust_report.md) |

*(Note: `--hash-embed` intentionally uses fast deterministic hashing rather than ONNX `FastEmbedder`, explaining the lower `0.1875`–`0.5000` Ask recall on single-commit shallow clones while keeping local citation grounding at `1.0000`.)*

---

## 6. Resource Footprint on 8 GB RAM Laptop (`sqlalchemy` 50,615 LOC)

From [docs/dev-setup.md](dev-setup.md#7-measured-memory-footprint-50k-line-repo-benchmark) on Windows 11 (`Intel i7-1165G7`, `8 GB RAM`):
- AST parse + call graph (`78` files, `4,676` chunks): **`0.61s`**, **`141.7 MB`** RSS
- SQLite FTS5 + `sqlite-vec` build (`HashEmbedder` 384-d): **`9.00s`**, **`17.82 MB`** SQLite DB, **`145.4 MB`** RSS
- Local ONNX `FastEmbedder` (`BAAI/bge-small-en-v1.5`, batch 32): **`290.3 MB`** RSS (`18.3 chunks/s`)
- Both ONNX models loaded (`FastEmbedder` + `FastEmbedReranker`): **`384.9 MB`** peak RSS (`< 5%` of 8 GB RAM)

---

## 7. Running Live Evals Within the Gemini Free Tier (`$0.00`)

All committed numbers above used **`0` live LLM API requests** (`$0.00`). If you choose to run live Gemini evaluations after labeling `ask_qa_v1_candidates.jsonl`:
- **Dry-run estimate first:** `proveit eval --full --provider gemini` prints exact estimated requests before running and requires `--yes`.
- **Expected live request budget (approx. 1–2 calls per Ask item for synthesis + entailment):**
  - `smoke` (`29` items): ~`58–87` requests (fits in one free-tier daily quota window with rate limiter enabled).
  - Full `dev` (`185` items): ~`370–555` requests; run across sessions or against local `ollama` (`--provider ollama --local-only`) for `$0.00` offline verification.
