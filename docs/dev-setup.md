# Development Setup Guide (Windows 11 + WSL2 Ubuntu + Docker Desktop)

Target machine baseline: **Windows 11 + WSL2 Ubuntu, 8 GB RAM, Docker Desktop**.

## 1. Cap WSL2 Memory for an 8 GB RAM Laptop
Create or edit `%UserProfile%\.wslconfig` on Windows so WSL2 + Docker do not starve Windows or trigger heavy swapping:

```ini
[wsl2]
memory=4GB
processors=4
swap=2GB
```

Apply by running `wsl --shutdown` in PowerShell, then reopen Ubuntu.

## 2. Enable Docker Desktop WSL2 Integration
1. Open **Docker Desktop → Settings → General** and verify **Use the WSL 2 based engine** is enabled.
2. Go to **Settings → Resources → WSL Integration** and enable integration for your **Ubuntu** distro.
3. Verify inside WSL2 Ubuntu:
   ```bash
   docker info --format '{{.ServerVersion}}'
   docker run --rm hello-world
   ```

## 3. Install System Prerequisites inside WSL2 Ubuntu
```bash
sudo apt-get update
sudo apt-get install -y git curl build-essential sqlite3 libsqlite3-dev make
```

### Install `uv` (Python packaging & virtualenvs)
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env
uv --version
```

### Install Python 3.12+ via `uv`
```bash
uv python install 3.12 3.13
```

### Install Node.js 20+ (for the VS Code extension in Phase 14)
```bash
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt-get install -y nodejs
node --version
```

## 4. Clone & Verify ProveIt
> Tip: For heavy file I/O (indexing, git worktrees), cloning inside the WSL2 filesystem (e.g. `~/projects/proveit`) is significantly faster than `/mnt/d/ProveIt`.

```bash
cd /mnt/d/ProveIt   # or ~/projects/proveit
uv sync --dev
uv run pre-commit install
make lint
make typecheck
make test
```

## 5. Recommended Local Ollama Models (8 GB RAM)
Install Ollama on Windows or WSL2, then pull compact models that fit alongside OS + Docker memory:
```bash
ollama pull qwen2.5-coder:3b  # ~3.0 GB; fast coding default (comfortable 8 GB RAM headroom)
ollama pull qwen3.5:4b        # ~3.3 GB; stronger general reasoning (fits in 8 GB RAM)
# Optional if extra RAM free: ollama pull qwen2.5-coder:7b (~6.0 GB Q4_K_M)
```

## 6. Gemini Free-Tier Setup
1. Create an API key in [Google AI Studio](https://aistudio.google.com/).
2. Copy `.env.example` to `.env` and set `GEMINI_API_KEY=...` (never commit `.env`).

## 7. Measured Memory Footprint (50k-Line Repo Benchmark)
Measured on Windows 11 (Intel i7-1165G7, 8 GB RAM) indexing 50,615 lines of `sqlalchemy` (78 files, 4,676 AST chunks):
- **Tree-sitter parse + AST graph:** `0.61s` (`141.7 MB` RSS)
- **Full SQLite FTS5 + `sqlite-vec` build (`HashEmbedder` 384-d):** `9.00s`, `17.82 MB` DB, `145.4 MB` RSS (`39.9 MB` `tracemalloc` peak), `39.7 ms` hybrid query
- **Local ONNX `FastEmbedder` (`BAAI/bge-small-en-v1.5`, batch 32):** `10.94s` per 200 chunks (`18.3 chunks/s`, ~256s estimated initial full build; incremental commits embed only changed chunks), `290.3 MB` RSS
- **With `FastEmbedReranker` (`Xenova/ms-marco-MiniLM-L-6-v2`) loaded:** `384.9 MB` total RSS (`1,559.9 ms` query + top-20 cross-encoder rerank)

