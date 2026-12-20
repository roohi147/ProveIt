# ProveBench Report: `bench-small-offline`

- **Manifest:** `python_oss_v1` | **Ablation:** `full_proof`
- **Provider Mode:** `offline-scripted-pipeline (0 live LLM calls)` | **Overlap Tolerance:** `±3` lines
- **Cutoff Date:** `2025-03-01` | **Requests / Tokens / Cost:** `55` / `15350` / `$0.0000`

## Headline Metrics

| Metric | Value | 95% Bootstrap CI | Sample |
|---|---:|---:|---:|
| Bug Recall (`±3L`) | `1.0000` | `[1.0000, 1.0000]` | `n=15` |
| False Positives / Clean PR | `0.0000` | `[0.0000, 0.0000]` | `n=5` |
| % PROVEN (bug cases) | `1.0000` | — | `n=15` |
| Hallucination Discard Rate | `0.6250` | — | `n=20` |
| Proof Validity (human-labeled) | `unlabeled` | — | `n=0` |
| Mean Cost / PR | `$0.0000` | — | `n=20` |
| Mean Latency / PR | `2097.4 ms` | — | `n=20` |

## Contamination & Source Splits

| Split | Cases (Bugs / Clean) | Recall | FP / Clean PR | % PROVEN |
|---|---:|---:|---:|---:|
| `after_cutoff` | `0` (`0/0`) | `0.0000` | `0.0000` | `0.0000` |
| `before_cutoff` | `0` (`0/0`) | `0.0000` | `0.0000` | `0.0000` |
| `synthetic_mutation` | `20` (`15/5`) | `1.0000` | `0.0000` | `1.0000` |
| `szz_all` | `0` (`0/0`) | `0.0000` | `0.0000` | `0.0000` |

## Review Ablation Ladder

| Step | Description | Recall | FP / Clean PR | % PROVEN | Discard | Latency |
|---|---|---:|---:|---:|---:|---:|
| `llm_unfiltered` | Raw candidate output without hallucination guard or confirmation policy | `1.0000` | `2.0000` | `0.0000` | `0.0000` | `1064.8 ms` |
| `guard_confirmed` | + Hallucination guard + diff-hunk CONFIRMED policy | `0.6000` | `0.0000` | `0.0000` | `0.6250` | `1064.9 ms` |
| `full_proof` | + Differential pytest proof engine (sandboxed base vs head + 3x flake check) | `1.0000` | `0.0000` | `1.0000` | `0.6250` | `2097.4 ms` |

## Honest Limitations

- SZZ blame attribution carries label noise: bug-fix commits can blame refactoring lines or miss pure-addition bug fixes without deleted anchors; shallow clones require unshallowing.
- AST mutations test localized injected faults and are easier than cross-file semantic bugs.
- Small/free-tier sample sizes yield wide bootstrap CIs; ignore small noisy deltas.
- ProveBench v1 targets Python only; JS/TS differential proof benchmarking is out of scope.
- Offline scripted mode (`FakeLLM`) validates the deterministic guard/proof/policy pipeline, not live LLM recall.
