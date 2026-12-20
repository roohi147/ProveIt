# ProveIt Threat Model

> Reviewed per component in **Phase 12 (Security Hardening)**. Covers untrusted repositories, PR diffs/metadata, LLM egress, sandbox execution, local server bindings, and CI/GitHub surfaces.

## 1. Assets to Protect
1. **Host, CI runner, and worker nodes:** local filesystem, host environment variables, Docker socket, outbound network, and developer credentials.
2. **Credentials & API keys:** `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GITHUB_TOKEN`, App PEM private keys, installation tokens, and per-session local tokens.
3. **Indexed repository secrets:** `.env` files, hardcoded tokens, database URLs, and private keys present in scanned code or diffs.
4. **Answer & review integrity:** Ask answers, SARIF reports, and PR comments must depend strictly on verified evidence (`PROVEN` / `CONFIRMED`) rather than injected repository prose.

## 2. Per-Component Threat Review

| Component (`src/proveit/...`) | Attacker Surface / Threat | Implemented Control & Code Reference |
|---|---|---|
| `git` | Path traversal (`../`), malicious git refs (`--upload-pack`), oversized diffs | `sanitize_rel_path`, `validate_git_ref`, no `shell=True`, deterministic filters (`src/proveit/git/repo.py`, `filters.py`) |
| `codegraph`, `index`, `retrieval` | Arbitrary execution via imports or `setup.py` while indexing; malformed UTF-8 | Pure tree-sitter AST + SQLite FTS5/`sqlite-vec` indexing only—zero Python import/execution of target code |
| `security/redaction` | Secrets leaked into LLM prompts, caches, traces, logs, or PR comments | Deterministic patterns (PEM keys, cloud/API tokens, JWTs, URL creds, `.env`) + Shannon entropy fallback wired into `LLMClient.complete`, `wrap_untrusted_*`, `TraceStore.save`, `structlog`, and all Ask/Review renderers |
| `llm` | Accidental cloud API egress under air-gapped / confidential policy; runaway spend | `local_only=True` refuses any non-localhost URL/preset (`LocalOnlyViolationError`); pre-call `BudgetTracker`; RPM limiter |
| `agent`, `ask` | Prompt injection in comments/docstrings/tool output; fabricated `file:line` claims | `<untrusted_repo_data>` escaping + delimiters (`wrap_untrusted_tool_output`), read-only SHA-pinned tools, deterministic + entailment verifier stripping unverified claims, sandbox-only `run_python` |
| `review` | Prompt injection in PR title/body/comments forcing approval or fake bugs; comment spam | `<untrusted_pr_data>` delimiters, `DraftReviewResponse` JSON schema, `filter_hallucinated_findings` (exact file/line/snippet check), `ReviewVerdict` never emits `APPROVE`, stable `fp_*` fingerprints |
| `proof` | LLM-generated pytest exploits (imports of `socket`, `subprocess`, `eval`, `/etc/passwd`) | `run_ast_precheck` rejects unsafe imports/builtins/paths outside `/tmp`; differential runs execute solely inside isolated sandbox worktrees; JUnit XML parser rejects DTD/XXE |
| `static` | Malicious `ruff`/`mypy` plugins in target repo configs (`pyproject.toml`) | `run_static_checks` executes exclusively inside `StaticCommandSandbox` (`DockerSandboxRunner.run_command`) |
| `sandbox` | Container escape, fork bombs, OOM exhaustion, data exfiltration over network | `--network none`, non-root `65534:65534`, `--read-only` root FS, `tmpfs` `/tmp`, `--cap-drop ALL`, `no-new-privileges`, `--pids-limit 256`, CPU/RAM/timeout limits, gVisor `runsc` auto-detection (`docs/security.md`) |
| `github` / `action.yml` | Untrusted fork PRs running workflows with write tokens / secrets (`pull_request_target`) | Avoid `pull_request_target` head checkouts; maintainer `/proveit` comment triggers verify `author_association` ∈ `{OWNER, MEMBER, COLLABORATOR}` (`is_maintainer_association`) |
| `server` (Phase 14/17) | Spoofed webhooks, replay attacks, local VS Code server exposure on LAN | `verify_github_webhook_signature` (HMAC-SHA256 constant-time), `ReplayGuard`, `validate_local_server_bind` (`127.0.0.1`/`::1` only) + constant-time `verify_bearer_token` |

## 3. Residual Risks & Operational Guidance
- **Kernel surface under `runc`:** Without gVisor (`runsc`), container syscalls share the host/WSL2 kernel. Prefer environments supporting `runsc` (`auto_detect_gvisor: true`).
- **Two-step dependency image build:** Enabling optional `python.install` in Step 1 executes package installation scripts with network access inside a disposable build container; keep untrusted repos dependency-free (`python.install: null`) unless trusted.
- **Prompt injection impacting omission/ranking:** A prompt injection cannot forge `PROVEN`/`CONFIRMED` evidence or force an approval, though an adversarial model might omit an unverified candidate; deterministic `ruff`/`mypy` checks and `ProveBench` adversarial suites mitigate silent omission.
