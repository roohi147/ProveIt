# How Ask Works

ProveIt **Ask** answers questions over a pinned git commit SHA (`commit_sha`) so every claim can be deterministically verified against the exact source snapshot.

## Pipeline Stages

1. **AST-Aware Indexing (`proveit.codegraph` + `proveit.index`):**
   - Tree-sitter splits Python, JavaScript, TypeScript, and TSX files by functions, methods, classes, and module headers; Markdown files split by heading.
   - Chunks are indexed into code-aware SQLite FTS5 (`snake_case` & `camelCase` tokenization) and `sqlite-vec` (local ONNX `BAAI/bge-small-en-v1.5` embeddings, numpy brute-force fallback). Incremental commits re-embed only modified content hashes.
2. **Hybrid Retrieval + CodeGraph Expansion (`proveit.retrieval`):**
   - Fuses top-k BM25 and vector rankings with Reciprocal Rank Fusion (`k=60`).
   - Appends up to `graph_budget=4` structurally linked caller/callee/definition chunks within a deterministic `4000`-token budget (`EXP-005`).
3. **Explicit Tool-Calling Agent (`proveit.agent`):**
   - Bounded loop (`max_steps=8`, token/USD/wall-clock caps) using 8 tools (`search_code`, `read_file`, `find_symbol`, `find_references`, `list_dir`, `git_log`, `git_blame`, sandboxed `run_python`).
   - Untrusted repo files and command outputs are wrapped in `<untrusted_repo_data>` delimiters.
4. **Verification Gates (N1–N3):**
   - **Deterministic Citation Verifier:** verifies file existence, line bounds, exact quoted snippet match, and symbol identity at `commit_sha`.
   - **Lightweight Entailment Check:** rates whether cited lines actually support each claim. Unsupported claims are removed or flagged before display.
   - **Executable Checks (Python):** behavioral questions run tiny verification snippets in `--network none` Docker (`Verified by execution`), or honestly report when DB/network/secrets make execution impossible.
   - **Calibrated Abstention:** when evidence is missing, Ask abstains explicitly and lists `What I searched`.
5. **Context-Guarded Semantic Cache (`proveit.ask.cache`):**
   - Reuses prior answers only when `(repo, commit_sha, cosine >= 0.90, top_context_hash)` all match (`EXP-008`), preventing cross-symbol false hits.
