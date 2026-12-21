# ProveIt VS Code Extension

Ask questions about your open repository with clickable verified citations and sandboxed execution checks, and review local changes before pushing.

## Quickstart (< 5 Minutes)

1. Install the `proveit` CLI in your workspace Python environment from package `proveit-ai` (or via `uv tool install proveit-ai`):
   ```bash
   pip install proveit-ai
   ```
2. Install the **ProveIt** VS Code extension (`roohi147.proveit-ai-vscode`).
3. Store your Gemini free-tier API key securely in VS Code `SecretStorage` (**never** in `settings.json`):
   - Open the Command Palette (`Ctrl+Shift+P` / `Cmd+Shift+P`) -> **`ProveIt: Set Provider API Key (SecretStorage)`**.
4. Open the **ProveIt** Activity Bar icon (`Ask ProveIt` sidebar chat) and ask a question—or run **`ProveIt: Review my changes`** to inspect uncommitted edits in the Problems panel.

## Offline Mode (Ollama + Local ONNX Embeddings)

No internet or API keys required:
1. Pull a compact model in Ollama (fits comfortably in 8 GB RAM alongside IDE + Docker):
   ```bash
   ollama pull qwen2.5-coder:3b
   ollama pull qwen3.5:4b
   ```
2. In VS Code Settings:
   - `proveit.provider`: `ollama`
   - `proveit.localOnly`: `true`
3. Everything stays strictly on `127.0.0.1` (embeddings, retrieval, Ollama inference, and Docker sandbox).

## Architecture & Security Guarantees
- The extension auto-spawns `proveit serve --repo <workspace> --host 127.0.0.1 --port 0` and reads a random per-session Bearer token directly from stdout.
- Non-loopback bindings (`0.0.0.0`) and untrusted cross-origin requests are rejected.
- Provider API keys live exclusively in VS Code `SecretStorage` (`context.secrets`), never written to disk config or logs.
