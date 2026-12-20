# ProveIt

**An AI agent for your codebase that proves what it says.**

ProveIt pairs verifiable codebase Q&A (**Ask**) and differential proof-backed PR review (**Review**) over one open-source, self-hostable engine built around a single principle: **evidence over opinion**.

## Evidence Levels

Every claim in Ask answers and every finding in PR reviews carries an explicit evidence level:

1. **`PROVEN`** — backed by executed verification inside an offline Docker sandbox (`Verified by execution` Python snippet for Ask; differential `base` pass / `head` fail test repeated 3x for Review).
2. **`CONFIRMED`** — backed by deterministic checks (SHA-pinned `file:start-end` citation verification, sandboxed `ruff`/`mypy` diagnostics on changed lines, or call-graph reachability).
3. **`UNVERIFIED`** — LLM-only opinion (collapsed or dropped by default).

## Next Steps

- Run your first verified query in under 5 minutes: [Quickstart](quickstart.md)
- Inspect retrieval, cache, and ProveBench measurements: [Evaluation Results](evaluation.md)
- Review ProveIt alongside existing tools & papers: [Related Work](related-work.md)
