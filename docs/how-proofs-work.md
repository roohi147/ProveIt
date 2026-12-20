# How Proofs Work

ProveIt **Review** uses differential sandbox execution (N4) to separate deterministic regressions from LLM speculation.

## Step-by-Step Verification

1. **Diff & Blast Radius (`proveit.git` + `proveit.codegraph`):**
   - Computes merge-base diff, skips binary/lockfiles/vendored/generated files, extracts callers and mapped tests (`blast_radius`).
2. **Candidate Generation & Hallucination Guard (`proveit.review`):**
   - Generates structured findings over `<untrusted_pr_data>` delimited diffs and blast radius summaries.
   - `filter_hallucinated_findings` deterministically drops any candidate whose file path, line range, quoted snippet, category, or cited symbol fails verification against `head`/`base` source files.
3. **Static Confirmation (`proveit.static`):**
   - Runs sandboxed `ruff` and `mypy`, maps diagnostics onto changed hunks, and upgrades corroborated findings to `CONFIRMED`.
4. **Differential Proof Synthesis & Pre-Check (`proveit.proof`):**
   - For bugs marked `needs_proof=true`, synthesizes **one** minimal reproduction test (`pytest` for Python; `vitest`/`jest` for JS/TS) using nearby mapped tests as style examples.
   - Pre-checks parse safety before running containers:
     - **Python (`run_ast_precheck`):** forbids `socket`, `http`, `urllib`, `subprocess`, `shutil`, `ctypes`, `eval`/`exec`/`__import__`, relative imports, and file paths outside `/tmp`.
     - **JS/TS (`run_js_ast_precheck`):** parses with tree-sitter and forbids `node:fs`, `child_process`, `http`/`https`, `net`, `vm`, remote URLs, `eval`, `new Function`, and `fetch`.
   - Up to **2 repair retries** fix broken test imports or syntax.
5. **Differential Execution & 3x Flake Check (`proveit.sandbox`):**
   - Runs the minimal test in `--network none`, read-only-root Docker containers against isolated `head` and `base` git worktrees.
   - **Classification from JUnit XML:**
     - Passes on `base`, fails on `head` with claimed exception -> **`PROVEN_REGRESSION`** (phrased honestly as a behavior change asking whether it was intended).
     - New symbol (`is_new_code=true`) failing on `head` with claimed error -> **`PROVEN_DEFECT`**.
     - Syntax/import/missing-module error or wrong exception -> **NOT proof** (`NOT_PROOF_*`).
   - Re-runs **3x** total on `head` to reject flaky reproductions, and prints a copy-paste one-line repro command (`pytest -q ...` or `npx vitest run ...`).
6. **Policy Filtering (N5):**
   - Inline PR comments default to `PROVEN` and `CONFIRMED` findings only; `UNVERIFIED` opinions are collapsed in the summary or dropped.
