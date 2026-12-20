# ProveIt Privacy & Data Flow

ProveIt processes source code locally by default and minimizes what leaves your machine.

## 1. Summary by Component

| Operation | Local Only? | What Leaves Your Machine (Default `gemini` Preset) | Destination |
|---|---|---|---|
| `proveit index` (`BAAI/bge-small-en-v1.5`) | **Yes** | Nothing — AST chunks, FTS5 tokens, and ONNX embeddings stay on disk | Local `.proveit/index/index.sqlite` |
| Retrieval & CodeGraph | **Yes** | Nothing — hybrid search, RRF, and call graph run locally | Local machine |
| Secret Redaction | **Yes** | Runs locally **before** any text enters prompts, caches, traces, or rendered comments | Local pre-egress filter |
| `proveit ask` / `proveit review` (LLM calls) | Configurable | Redacted question/diff/context chunks and structured prompt templates (`prompts/*.j2`) | Configured LLM provider (`gemini`, `openai`, `anthropic`, or local `ollama`) |
| `proveit ask` / `proveit review` (Sandbox) | **Yes** | Nothing — containers run with `--network none` | Local Docker Engine |
| Usage Telemetry | **Off** | Nothing — ProveIt includes **no default telemetry**; any future metrics are strictly opt-in and documented | None |

## 2. Offline / Zero-Egress Mode (`local_only: true`)

If you work on proprietary or sensitive repositories and require **zero outbound data**:
1. Set `local_only: true` and `provider: ollama` in `.proveit.yml` (or pass `--provider ollama --local-only` on CLI).
2. Keep `embeddings.model: BAAI/bge-small-en-v1.5` (local CPU ONNX via `fastembed`; do not switch to remote `GeminiEmbedder`).
3. Ensure Ollama is listening only on `http://localhost:11434/v1` (non-localhost URLs are rejected with `LocalOnlyViolationError`).

## 3. What ProveIt Never Sends Intentionally
- `.env` credentials, PEM private keys, JWTs, cloud/GitHub/AI API keys, URL passwords, or high-entropy secret strings detected by `src/proveit/security/redaction.py`.
- Full untruncated repository trees (only bounded diff hunks and top-k token-budgeted context chunks leave the machine in cloud-provider modes).
- Host environment variables into sandbox containers.
