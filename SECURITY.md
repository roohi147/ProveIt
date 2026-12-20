# Security Policy

## Reporting a Vulnerability
Please **do not** open a public GitHub issue or pull request for security vulnerabilities (including sandbox escapes, secret redaction bypasses, prompt-injection escapes, SSRF/egress bypasses, or webhook authentication flaws).

Instead, report vulnerabilities privately via **GitHub Security Advisories** on `roohi147/proveit` (`Security` tab -> `Report a vulnerability`).

### What to Include
- Affected component/file path and ProveIt version (or commit SHA).
- Minimal reproduction steps or Proof of Concept (never include real credentials).
- Impact assessment (e.g., host file access, secret exfiltration, unauthorized PR trigger).

We aim to acknowledge reports within **72 hours** and provide a remediation timeline or coordinated fix within **14 days** for confirmed high/critical issues.

## Supported Versions

| Version | Supported |
|---|---|
| `main` / pre-`0.1.0` | Security fixes applied on `main` |

## Security Guarantees & Design Boundaries
- **Sandboxed code execution:** Untrusted repository code, tests, snippets, and repo-configured `ruff`/`mypy` runs execute inside `--network none`, non-root (`65534:65534`), `--read-only` Docker containers with dropped capabilities (`--cap-drop ALL`), PID limits, CPU/memory/time caps, and optional gVisor (`runsc`).
- **Pre-egress secret redaction:** Private keys, provider tokens, JWTs, authorization headers, URL passwords, `.env` secrets, and high-entropy secret strings are scrubbed before prompts leave to any LLM, before traces/logs persist, and before comments/SARIF render.
- **Zero-egress option:** `local_only: true` refuses all non-localhost LLM endpoints (`LocalOnlyViolationError`).
- **Fork-PR Action safety:** ProveIt never recommends checking out untrusted fork heads under `pull_request_target` with secrets; comment commands require `author_association` ∈ `{OWNER, MEMBER, COLLABORATOR}`.
- **Dependency hygiene:** Continuous `pip-audit` (Python) and `npm audit` (VS Code extension) checks run in CI. See [docs/threat-model.md](docs/threat-model.md) and [docs/privacy.md](docs/privacy.md).
