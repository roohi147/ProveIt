# Quickstart (< 5 Minutes)

## 1. CLI (`uvx` or `pip`)

Run directly against any local git repository with zero permanent install using `uv`:

```bash
export GEMINI_API_KEY="your-free-tier-google-ai-studio-key"
cd /path/to/your-repo

uvx --from proveit-ai proveit index .
uvx --from proveit-ai proveit ask "Where is authentication handled?" --verbose
```

Or install the `proveit` CLI persistently from PyPI package `proveit-ai`:

```bash
pip install proveit-ai
proveit ask "What happens if split_total receives count=0?"
proveit review --base main
```

**Offline / local-only mode (Ollama, 8 GB RAM, \$0):**

```bash
ollama pull qwen2.5-coder:3b
proveit ask "Where is authentication handled?" --provider ollama --local-only
```

## 2. GitHub Action (Zero Hosting)

Add `.github/workflows/proveit.yml` to any repository:

```yaml
name: ProveIt Review & Ask
on:
  pull_request:
    types: [opened, synchronize, reopened]
  issue_comment:
    types: [created]

permissions:
  contents: read
  pull-requests: write
  issues: write

jobs:
  proveit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0
      - uses: roohi147/ProveIt@v0.1.0
        with:
          github_token: ${{ secrets.GITHUB_TOKEN }}
          provider: gemini
        env:
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
```

Fork PRs do not auto-trigger `pull_request` secrets; maintainers can trigger `/proveit review` or `/proveit ask <question>` in comments (`OWNER`/`MEMBER`/`COLLABORATOR` verified).

## 3. VS Code Extension

1. Install the Python CLI (`pip install proveit-ai` or `uv tool install proveit-ai`) in the workspace Python environment.
2. Install **ProveIt — Verifiable Codebase Q&A & Review** (`roohi147.proveit-ai-vscode`).
3. Run Command Palette -> **`ProveIt: Set Provider API Key (SecretStorage)`** (or set `proveit.provider: ollama` and `proveit.localOnly: true`).
4. Open the **ProveIt** sidebar (`Ask ProveIt`) to ask questions with clickable citations, or run **`ProveIt: Review my changes`**.
