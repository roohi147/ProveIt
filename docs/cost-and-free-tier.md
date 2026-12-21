# Cost & Free-Tier Guide (\$0 / Free Tier)

ProveIt was built and tested to stay comfortably within **$0 free-tier LLM budgets** and **8 GB RAM** laptops.

## Recommended Defaults

| Role | Provider | Model | Cost | Notes |
|---|---|---|---|---|
| **Embeddings** | Local ONNX (`fastembed`) | `BAAI/bge-small-en-v1.5` | `$0.00` | Runs offline in ~290 MB RSS; zero API limits |
| **Fast Routing / Entailment** | Gemini free tier | `gemini-3.5-flash-lite` | `$0.00` | High free-tier RPM/RPD quota |
| **Strong Ask / Proof Synth** | Gemini free tier | `gemini-3.8-flash` | `$0.00` | Stronger multi-file & pytest synthesis |
| **100% Offline Local** | Ollama | `qwen2.5-coder:3b` / `qwen3.5:4b` | `$0.00` | ~3 GB RAM each; fits in 8 GB RAM (`local_only: true`) |

## Built-In Safeguards

- **Pre-Call Hard Budgets:** `budget.max_usd_per_query`, `budget.max_usd_per_pr`, and `budget.max_proofs_per_pr` stop cleanly *before* overspending.
- **429 & Free-Tier Throttling:** Respects HTTP `Retry-After` headers with exponential backoff + jitter and optional `rate_limit.rpm` client throttling.
- **Multi-Layer Caching:** Content-hash `EmbeddingCache`, SHA-pinned `RetrievalCache`, exact `(provider, model, prompt_version, input_hash)` LLM cache, and `context_hash`-guarded `SemanticAskCache` cut repeat calls dramatically.
- **Pre-Flight Estimates:** Any `proveit eval --full` or live `proveit bench` run above 20 requests prints estimated call counts first and aborts cleanly unless `--yes` is passed.
