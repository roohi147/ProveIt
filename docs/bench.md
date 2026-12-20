# ProveBench — Code Review Benchmark

ProveBench measures ProveIt's PR review accuracy, false-positive discipline, and differential proof validity across permissively licensed Python repositories.

## Benchmark Composition

Manifests live in `bench/manifests/` (starting with `bench/manifests/python_oss_v1.json` across `encode/httpx`, `fastapi/typer`, `jd/tenacity`, `hynek/structlog`, and `pallets/click`).

1. **Historical Bug-Fix Mining (SZZ)** (`proveit bench mine`):
   - Scans commit subjects/trailers for bug fixes (`fix:`, `Fixes #...`, `bug`, `regression`, `crash`), ignoring reverts and doc-only commits.
   - Extracts non-whitespace, non-comment changed Python production lines before the fix commit and blames them (`git blame -w --porcelain`) to attribute the bug-introducing commit SHA and exact `orig_line` ground-truth range.
2. **AST Mutation Injection** (`proveit bench mutate`):
   - Applies 7 Python AST mutation operators (`arithmetic_swap`, `comparison_negate`, `boolean_flip`, `boundary_shift`, `condition_invert`, `return_none`, `exception_swallow`) strictly to production functions mapped to pytest files via `CodeGraph.test_mapping`.
3. **Clean PR Negative Set**:
   - Docs, typing, and clean refactor commits used to measure false positives per clean PR (`fp_per_clean_pr`).
4. **Contamination Tracking**:
   - Every commit is tagged `before_cutoff`, `after_cutoff` (default `2025-03-01`), or `synthetic_mutation` so post-cutoff recall can be audited separately.

## Running ProveBench

```bash
# Offline deterministic ablation & pipeline verification ($0, 0 live LLM calls)
make bench-small

# Mine SZZ + clean cases from a full-history clone
proveit bench mine /path/to/repo --repo-name owner/repo --license MIT --out bench/manifests/mined.jsonl

# Human proof-validity labeling over generated proof snippets
proveit bench label bench/results/bench-small-offline --max-samples 20

# Live free-tier Gemini run (prints request estimate and requires --yes if > 20 requests)
proveit bench --small --provider gemini --docker --yes

# Per-repo Trust Score (Review + Ask + README SVG badge)
proveit bench --repo . --max-mutations 6 --max-ask 12
```

## Per-Repo Trust Score (`proveit bench --repo .`)

Before trusting ProveIt on a repository, run `proveit bench --repo .` to generate `trust_report.md`, `trust_metrics.json`, and `trust_badge.svg`:
- **Review self-check:** SZZ historical bug mining, AST-mutated functions, and clean commit FP checks.
- **Ask self-check:** Auto-generated docstring & code-graph questions checking retrieval Recall@k, MRR, and SHA-pinned citation verification.
- Note: Use `--hash-embed` for offline/air-gapped CI environments; omit it locally (with ONNX `fastembed`) for higher semantic retrieval recall.

## Transparent Feedback Learning (`.proveit/learned.yml`)

Maintainer 👍/👎 reactions on ProveIt PR comments and `resolved_without_change` threads are aggregated transparently (`proveit learn aggregate`) into `.proveit/learned.yml` and proposed via a Pull Request (`proveit learn propose --submit-pr`) that maintainers must review and merge—never silent hidden state. `ReviewOrchestrator` respects merged `.proveit/learned.yml` category/rule suppressions automatically while refusing to silence `PROVEN` defects.

## Honest Limitations

- **SZZ Noise:** Commit-message heuristics miss silent fixes, multi-commit fixes, and pure-addition guards without deleted blame anchors; shallow (`--depth 1`) clones cannot be SZZ-mined without unshallowing.
- **Mutation Realism:** Single-site AST faults test localized reasoning and proof execution rather than complex cross-module architecture bugs.
- **Sample Sizes:** Free-tier budgets keep `bench-small` compact; always read 95% bootstrap confidence intervals before claiming improvements.
- **Scope:** ProveBench v1 evaluates Python only.
- **Offline vs Live Mode:** `make bench-small` (`--provider offline`) exercises real SZZ/mutation diffs, `ReviewOrchestrator`, hallucination guard, differential proof worktrees, and policy enforcement using scripted `FakeLLM` responses (`0` API calls). Live recall and `% PROVEN` numbers must be run explicitly with `--provider gemini --docker --yes`.
