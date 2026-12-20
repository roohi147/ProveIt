# Contributing to ProveIt

Set up a complete local development environment in under 10 minutes.

## Quick Dev Setup

See [docs/dev-setup.md](docs/dev-setup.md) for Windows 11 + WSL2 + Docker Desktop configuration (tuned for 8 GB RAM). On Linux/macOS/WSL2:

```bash
uv sync --dev --extra app --extra docs
uv run pre-commit install
make lint
make typecheck
make test
make eval-smoke
```

For VS Code extension development:

```bash
cd vscode-extension
npm install
npm run typecheck && npm run lint && npm run build && npm test
```

## Working Rules

- Keep Python strictly typed (`mypy --strict src`) and formatted/linted (`ruff`).
- Default tests (`pytest -m "not live and not integration"`) must never make real LLM calls (`FakeLLM` or cached fixtures only).
- Repository code execution (snippets, pytest, vitest/jest) must go through the hardened Docker sandbox.
- Log meaningful retrieval, prompt, or verification changes in [`evals/EXPERIMENTS.md`](evals/EXPERIMENTS.md) before/after running evaluations.
- Follow Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).
