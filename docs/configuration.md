# Configuration Reference (`.proveit.yml`)

Validate any `.proveit.yml` with 1-indexed line-numbered error diagnostics:

```bash
proveit config validate .proveit.yml
proveit config schema
```

## Full Schema & Defaults

```yaml
provider: gemini            # gemini | ollama | openai | anthropic
local_only: false           # true refuses any non-localhost LLM endpoint

models:
  fast: gemini-3.5-flash-lite
  strong: gemini-3.8-flash

pricing: {}                 # optional per-1M token overrides per model

rate_limit:
  rpm: null                 # optional client-side requests/minute throttle

budget:
  max_usd_per_query: 0.25
  max_usd_per_pr: 1.0
  max_proofs_per_pr: 5
  per_proof_timeout_seconds: 60.0

retrieval:
  k_bm25: 30
  k_vector: 30
  rerank_top_n: 30
  graph_expansion: true
  graph_budget: 4
  context_token_budget: 4000

embeddings:
  model: BAAI/bge-small-en-v1.5

cache:
  semantic:
    enabled: true
    threshold: 0.90         # selected via EXP-008 paraphrase sweep

agent:
  max_steps: 8

min_evidence_level: CONFIRMED   # PROVEN | CONFIRMED | UNVERIFIED
max_inline_comments: 7
unverified: collapse            # collapse | drop

categories:
  - bug
  - security
  - concurrency
  - resource_leak
  - error_handling
  - api_misuse
  - performance
  - test_gap

ignore: []
languages:
  - python
  - javascript
  - typescript

python:
  install: null
  test_command: pytest -q

sandbox:
  base_image: python:3.12-slim
  cpus: 1.0
  memory_limit: 1g
  pids_limit: 256
  timeout_seconds: 60.0
  auto_detect_gvisor: true

static:
  run_ruff: true
  run_mypy: true
  confirm_on_diff: true
  confirm_on_call_graph: true
```
