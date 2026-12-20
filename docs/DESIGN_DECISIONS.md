# Design Decisions

This document records major architectural choices, alternatives considered, and the trade-offs accepted.

## DD-001: Explicit Pipeline and Agent Loop (No LangChain / LlamaIndex / CrewAI)
- **Decision:** Build the retrieval pipeline, structured-output parser, tool-calling loop, and verification gates directly in Python using `pydantic`, `openai` / `anthropic` SDKs, and SQLite.
- **Alternatives considered:** LangChain, LlamaIndex, CrewAI, AutoGen.
- **Why:**
  1. **Control & debuggability:** Every prompt, retry, budget check, token count, and trace step is explicit and inspectable via `proveit explain <run-id>`.
  2. **Deterministic safety:** Prompt-injection delimiters, secret redaction, and the citation/hallucination guards cannot be accidentally bypassed by opaque framework abstractions.
  3. **Minimal dependency surface & 8 GB RAM footprint:** Fewer transitive dependencies and faster test startup.
  4. **Testability:** A ~60-line explicit loop is straightforward to unit-test with `FakeLLM`.

## DD-002: SQLite (`FTS5` + `sqlite-vec`) + Local `fastembed` as Default Storage/Embeddings
- **Decision:** Use a single local SQLite file per repo/cache with `FTS5` for code-aware BM25 keyword search, `sqlite-vec` (with numpy fallback) for vector search, and `fastembed` ONNX embeddings/cross-encoder by default.
- **Alternatives considered:** Qdrant/Chroma server, cloud-only Gemini embeddings.
- **Why:** Zero background services needed for CLI/VS Code, stays within an 8 GB RAM laptop budget, avoids burning free-tier API rate limits on indexing, and keeps `local_only: true` offline mode first-class. PostgreSQL + `pgvector` is reserved for multi-tenant App mode.

## DD-003: Gemini OpenAI-Compatible Endpoint + Ollama Local Parity
- **Decision:** Use `openai` SDK pointed at Gemini's OpenAI-compatible base URL (`https://generativelanguage.googleapis.com/v1beta/openai/`) and Ollama (`http://localhost:11434/v1`), alongside an explicit `AnthropicProvider` and `FakeLLM`.
- **Why:** Keeps provider abstractions uniform, supports free-tier cloud testing and zero-cost offline testing on the same code path, and enforces strict budget/rate-limit guards before overspend.
