# ProveIt GitHub Action Guide

Run **ProveIt** automatically on pull requests and respond to `/proveit ask <question>` or `/proveit review` comments directly in GitHub with zero external server hosting.

## 1. Quickstart (< 5 Minutes)

Create `.github/workflows/proveit.yml` in your repository and add `GEMINI_API_KEY` (free tier) to **Settings -> Secrets and variables -> Actions**:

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
  review:
    if: >-
      github.event_name == 'pull_request' &&
      github.event.pull_request.head.repo.full_name == github.repository
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0
      - uses: roohi147/ProveIt@v0.1.0
        env:
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
        with:
          github_token: ${{ secrets.GITHUB_TOKEN }}
```

## 2. Minimal `GITHUB_TOKEN` Permissions

ProveIt follows least privilege:
- `contents: read` — read checkout & git history (`merge-base`, SHA-pinned files).
- `pull-requests: write` — post/update review summary and inline findings (never merges or approves PRs).
- `issues: write` — post `/proveit ask` replies and update the `<!-- proveit:summary -->` issue comment.

## 3. Fork-PR Safety Model

> **Why ProveIt refuses `pull_request_target` with fork head checkouts:** Running `pull_request_target` while checking out untrusted fork code exposes repository secrets (`GEMINI_API_KEY`, write `GITHUB_TOKEN`) to malicious build scripts or workflow edits.

Instead:
1. Same-repo PRs (`head.repo.full_name == repository`) run automatically on `pull_request`.
2. External fork PRs skip automatic execution cleanly (`skipped_reason=fork_pr_skipped_require_maintainer_command`).
3. A repository maintainer (`author_association` in `OWNER`, `MEMBER`, or `COLLABORATOR`) can explicitly trigger `/proveit review` or `/proveit ask <question>` after inspecting the diff. Any unauthorized commenter receives `unauthorized_author_association`.

## 4. Re-Push Behavior (Zero Duplicate Comments)
- **Summary comment:** Updated **in place** using the hidden marker `<!-- proveit:summary -->`.
- **Inline comments:** Tagged with `<!-- proveit:fp:<fingerprint> -->`; re-pushes skip already-posted fingerprints even when earlier line numbers shift cleanly.

## 5. Action Outputs
| Output | Description |
|---|---|
| `findings` | Number of verified/eligible findings reported |
| `proven_count` | Findings verified with `PROVEN` differential/contract tests |
| `confirmed_count` | Findings backed by `CONFIRMED` static or call-graph evidence |
| `cost` | Estimated LLM cost in USD (`$0.00` on Gemini free tier) |
| `mode` | Executed mode (`review`, `ask`, `skipped`, `unauthorized`, `noop`) |
