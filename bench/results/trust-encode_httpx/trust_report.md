# ProveIt Trust Report: `encode/httpx`

![ProveIt Trust Score (76/100)](trust_badge.svg)

- **Commit SHA:** `e347fb5e93b9` | **Provider Mode:** `offline-scripted-pipeline (0 live LLM calls)`
- **Composite Trust Score:** **`76/100`** (Moderate) — Review `100/100`, Ask `51/100`

## Review Self-Check (SZZ + AST Mutations + Clean Commits)

| Metric | Value | 95% Bootstrap CI | Sample |
|---|---:|---:|---:|
| Bug Recall (`±3L`) | `1.0000` | `[1.0000, 1.0000]` | `n=4` |
| FP / Clean PR | `0.0000` | `[0.0000, 0.0000]` | `n=3` |
| % PROVEN (bug cases) | `1.0000` | — | `n=4` |
| Hallucination Discard Rate | `0.7143` | — | `n=7` |

## Ask Self-Check (Docstring + Code Graph Questions)

| Metric | Value | 95% Bootstrap CI | Sample |
|---|---:|---:|---:|
| Retrieval Recall@k | `0.1875` | `[0.0000, 0.5000]` | `n=8` |
| Mean Reciprocal Rank (MRR) | `0.0938` | — | `n=8` |
| Citation Verified Rate | `1.0000` | `[1.0000, 1.0000]` | `n=8` |
| Mean Ask Retrieval Latency | `89.1 ms` | — | `n=8` |

## README Badge Snippet

```markdown
![ProveIt Trust Score (76/100)](trust_badge.svg)
```

## Repository History Notes

- encode/httpx: repository has shallow/single-commit history (1 commit); SZZ requires multi-commit history.

## Honest Limitations

- SZZ blame attribution carries label noise: bug-fix commits can blame refactoring lines or miss pure-addition bug fixes without deleted anchors; shallow clones require unshallowing.
- AST mutations test localized injected faults and are easier than cross-file semantic bugs.
- Small/free-tier sample sizes yield wide bootstrap CIs; ignore small noisy deltas.
- ProveBench v1 targets Python only; JS/TS differential proof benchmarking is out of scope.
- Offline scripted mode (`FakeLLM`) validates the deterministic guard/proof/policy pipeline, not live LLM recall.
- Ask self-check questions are auto-generated from the repo's own symbols and docstrings (locate/explain/cross-file) and measure retrieval + deterministic citation grounding.
