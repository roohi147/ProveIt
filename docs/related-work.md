# Related Work & Honest Comparison

ProveIt is **not** the first AI code assistant, execution-based reviewer, or codebase QA agent. It builds on active open-source and commercial tools as well as peer-reviewed benchmarks, aiming to combine Ask + Review under one open-source, self-hostable pipeline built on verifiable citations and sandbox execution.

## Related AI Review & Codebase Q&A Tools

- **[Qodo PR-Agent](https://github.com/qodo-ai/pr-agent):** Open-source PR analysis and command-based review/ask workflows on GitHub.
- **CodeRabbit, Greptile, Ellipsis, Sweep:** Commercial PR review and repository Q&A systems (several using sandboxed execution or multi-hop graph retrieval). ProveIt differs primarily by packaging hybrid retrieval, SHA-pinned citation verification, differential `base` vs `head` proofs, per-repo Trust Scores, and transparent `.proveit/learned.yml` PRs in a single Apache-2.0 codebase runnable offline with Ollama (`$0`).

## Related Benchmarks

- **[c-CRAB](https://arxiv.org/abs/2603.23448):** Execution-driven code review evaluation validating whether generated review findings correspond to reproducible defects.
- **CR-Bench:** Defect-centric code review benchmark evaluating defect detection and practical usefulness.
- **[SWE-QA](https://github.com/peng-weihan/SWE-QA-Bench):** Multi-hop repository-level question answering benchmark.
- **[RepoQA](https://github.com/evalplus/repoqa):** Long-context code search and retrieval evaluation across repositories.

## Scope & Honest Limitations

- ProveIt v0.1 focuses primarily on Python (full Ask retrieval, citation checking, Python snippet execution, and differential pytest proofs) with JS/TS Ask retrieval + Vitest/Jest sandbox proof support added in Phase 18.
- ProveBench's offline ablation suite verifies deterministic guards, JUnit classification, and worktree isolation—live LLM bug-detection recall depends directly on the configured model tier and must be measured per repo via `proveit bench --repo .`.
