# ProveIt Self-Hosted GitHub App Mode

For teams that prefer a persistent webhook service, queue, PostgreSQL + `pgvector` index, and Prometheus metrics instead of ephemeral GitHub Actions runners.

## Least-Privilege GitHub App Permissions

Configure your GitHub App with only the minimum required permissions:
- **Repository contents:** `Read-only` (`contents: read`)
- **Pull requests:** `Read & write` (`pull_requests: write`) — inline comments & PR summaries only (ProveIt never approves or merges PRs)
- **Issues:** `Read & write` (`issues: write`) — `/proveit ask` responses
- **Metadata:** `Read-only` (`metadata: read`)
- **Subscribed events:** `Pull request`, `Issue comment`

## Security Architecture

- **Webhook Verification:** `POST /webhooks/github` requires `X-Hub-Signature-256` validated via constant-time HMAC-SHA256 (`verify_github_webhook_signature`).
- **Replay Protection:** `X-GitHub-Delivery` is checked against both a bounded TTL memory cache (`ReplayGuard`) and the `webhook_deliveries` DB primary key (`409 Conflict` on duplicate/missing delivery ID).
- **Fork Safety:** Same-repo PRs auto-enqueue `review`; fork PRs ignore `pull_request` triggers and require explicit `/proveit review` or `/proveit ask` from an `OWNER`/`MEMBER`/`COLLABORATOR`.
- **Token Hygiene:** Short-lived RS256 App JWTs (`<= 10m`) exchange into installation tokens cached cleanly in memory (`InstallationToken` masks tokens in `__repr__` and never logs secrets).

## Deployment (`docker compose`)

```bash
export GITHUB_WEBHOOK_SECRET="replace-with-strong-secret"
export GITHUB_APP_ID="123456"
export GITHUB_APP_PRIVATE_KEY="$(cat private-key.pem)"
export GEMINI_API_KEY="..."

docker compose up -d
```

Endpoints exposed on `:8080`:
- `GET /healthz` — liveness & declared App permissions
- `GET /readyz` — DB connectivity probe (`200` / `503`)
- `GET /metrics` — Prometheus exposition (`proveit_jobs_total`, `proveit_job_duration_seconds`, `proveit_tokens_total`, `proveit_cost_usd_total`, `proveit_proofs_total`, `proveit_hallucination_discards_total`, `proveit_citation_verified_rate`)
- `POST /webhooks/github` — signed GitHub webhook receiver enqueueing idempotent `(repo, PR, head_sha, kind)` jobs claimed by workers via `SELECT ... FOR UPDATE SKIP LOCKED`.
