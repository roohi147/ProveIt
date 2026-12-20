"""GitHub REST v3 client with rate-limit backoff and redacted error handling."""

from __future__ import annotations

import base64
import contextlib
import time
from collections.abc import Callable
from typing import Any

import httpx

from proveit.github.models import GitHubComment, GitHubPullRequest, GitHubReviewComment
from proveit.security.redaction import redact_text


class GitHubAPIError(RuntimeError):
    """Raised when GitHub REST API requests fail after bounded retries."""


class GitHubRESTClient:
    """Thin `httpx` wrapper over GitHub REST API supporting primary & secondary rate limits."""

    def __init__(
        self,
        *,
        token: str,
        api_url: str = "https://api.github.com",
        http_client: httpx.Client | None = None,
        max_retries: int = 3,
        base_delay: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._token = token
        self.api_url = api_url.rstrip("/")
        self.max_retries = max_retries
        self.base_delay = base_delay
        self._sleep_fn = sleep_fn
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=self.api_url,
            timeout=30.0,
            headers={
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "ProveIt-GitHub-Action/0.1",
            },
        )

    def close(self) -> None:
        """Close the underlying HTTP client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        url = path if path.startswith("http") else f"{self.api_url}/{path.lstrip('/')}"
        last_err: str = ""
        for attempt in range(self.max_retries + 1):
            resp = self._client.request(
                method,
                url,
                headers=self._headers(),
                json=json_body,
                params=params,
            )
            if resp.status_code < 400:
                if not resp.content:
                    return None
                return resp.json()

            is_rate_limit = resp.status_code == 429 or (
                resp.status_code == 403
                and (
                    resp.headers.get("X-RateLimit-Remaining") == "0"
                    or "retry-after" in {k.lower() for k in resp.headers}
                    or "rate limit" in resp.text.lower()
                )
            )
            is_transient = resp.status_code >= 500 or is_rate_limit
            safe_body = redact_text(resp.text[:300])
            last_err = f"GitHub API {method} {path} -> HTTP {resp.status_code}: {safe_body}"

            if not is_transient or attempt >= self.max_retries:
                raise GitHubAPIError(last_err)

            retry_after_raw = resp.headers.get("Retry-After")
            delay = self.base_delay * (2.0**attempt)
            if retry_after_raw:
                with contextlib.suppress(ValueError):
                    delay = max(0.0, min(float(retry_after_raw), 60.0))
            self._sleep_fn(delay)

        raise GitHubAPIError(last_err)

    def get_pull_request(self, repo_slug: str, pr_number: int) -> GitHubPullRequest:
        """Fetch pull request metadata (`base`/`head` refs, SHAs, and repo slugs)."""
        data = self._request("GET", f"/repos/{repo_slug}/pulls/{pr_number}")
        base = data.get("base") or {}
        head = data.get("head") or {}
        return GitHubPullRequest(
            number=int(data["number"]),
            title=str(data.get("title") or ""),
            body=str(data.get("body") or ""),
            base_ref=str(base.get("ref") or "main"),
            base_sha=str(base.get("sha") or ""),
            head_ref=str(head.get("ref") or "HEAD"),
            head_sha=str(head.get("sha") or ""),
            base_repo_full_name=str((base.get("repo") or {}).get("full_name") or repo_slug),
            head_repo_full_name=str((head.get("repo") or {}).get("full_name") or ""),
        )

    def list_issue_comments(self, repo_slug: str, issue_number: int) -> list[GitHubComment]:
        """List top-level issue/PR comments (paginated page 1..3 cleanly)."""
        comments: list[GitHubComment] = []
        for page in range(1, 4):
            rows = self._request(
                "GET",
                f"/repos/{repo_slug}/issues/{issue_number}/comments",
                params={"per_page": 100, "page": page},
            )
            if not rows:
                break
            for row in rows:
                comments.append(
                    GitHubComment(
                        id=int(row["id"]),
                        body=str(row.get("body") or ""),
                        user_login=str((row.get("user") or {}).get("login") or ""),
                        author_association=str(row.get("author_association") or "NONE"),
                        html_url=str(row.get("html_url") or ""),
                    )
                )
            if len(rows) < 100:
                break
        return comments

    def create_issue_comment(self, repo_slug: str, issue_number: int, body: str) -> GitHubComment:
        """Create a top-level comment on an issue or PR."""
        safe_body = redact_text(body)
        row = self._request(
            "POST",
            f"/repos/{repo_slug}/issues/{issue_number}/comments",
            json_body={"body": safe_body},
        )
        return GitHubComment(
            id=int(row["id"]),
            body=str(row.get("body") or safe_body),
            user_login=str((row.get("user") or {}).get("login") or ""),
            author_association=str(row.get("author_association") or "NONE"),
            html_url=str(row.get("html_url") or ""),
        )

    def update_issue_comment(self, repo_slug: str, comment_id: int, body: str) -> GitHubComment:
        """Update an existing top-level comment in place."""
        safe_body = redact_text(body)
        row = self._request(
            "PATCH",
            f"/repos/{repo_slug}/issues/comments/{comment_id}",
            json_body={"body": safe_body},
        )
        return GitHubComment(
            id=int(row["id"]),
            body=str(row.get("body") or safe_body),
            user_login=str((row.get("user") or {}).get("login") or ""),
            author_association=str(row.get("author_association") or "NONE"),
            html_url=str(row.get("html_url") or ""),
        )

    def list_pr_review_comments(self, repo_slug: str, pr_number: int) -> list[GitHubReviewComment]:
        """List existing inline PR review comments."""
        out: list[GitHubReviewComment] = []
        for page in range(1, 4):
            rows = self._request(
                "GET",
                f"/repos/{repo_slug}/pulls/{pr_number}/comments",
                params={"per_page": 100, "page": page},
            )
            if not rows:
                break
            for row in rows:
                raw_line = row.get("line") or row.get("original_line")
                out.append(
                    GitHubReviewComment(
                        id=int(row["id"]),
                        path=str(row.get("path") or ""),
                        line=int(raw_line) if raw_line is not None else None,
                        body=str(row.get("body") or ""),
                    )
                )
            if len(rows) < 100:
                break
        return out

    def create_pr_review_comment(
        self,
        repo_slug: str,
        pr_number: int,
        *,
        body: str,
        commit_id: str,
        path: str,
        line: int,
    ) -> GitHubReviewComment:
        """Post one inline PR review comment on a specific file line."""
        safe_body = redact_text(body)
        row = self._request(
            "POST",
            f"/repos/{repo_slug}/pulls/{pr_number}/comments",
            json_body={
                "body": safe_body,
                "commit_id": commit_id,
                "path": path,
                "line": line,
                "side": "RIGHT",
            },
        )
        return GitHubReviewComment(
            id=int(row["id"]),
            path=str(row.get("path") or path),
            line=int(row.get("line") or line),
            body=str(row.get("body") or safe_body),
        )

    def list_comment_reactions(
        self,
        repo_slug: str,
        comment_id: int,
        *,
        is_review_comment: bool = True,
    ) -> list[dict[str, Any]]:
        """List reactions (`+1`, `-1`, etc.) on a PR review or issue comment."""
        sub = "pulls" if is_review_comment else "issues"
        rows = self._request(
            "GET",
            f"/repos/{repo_slug}/{sub}/comments/{comment_id}/reactions",
            params={"per_page": 100},
        )
        return list(rows) if isinstance(rows, list) else []

    def get_branch_sha(self, repo_slug: str, branch: str) -> str:
        """Return head commit SHA of `branch`."""
        data = self._request("GET", f"/repos/{repo_slug}/git/ref/heads/{branch}")
        return str((data.get("object") or {}).get("sha") or "")

    def create_branch(self, repo_slug: str, branch: str, sha: str) -> None:
        """Create `refs/heads/<branch>` pointing to `sha`."""
        self._request(
            "POST",
            f"/repos/{repo_slug}/git/refs",
            json_body={"ref": f"refs/heads/{branch}", "sha": sha},
        )

    def get_file_sha(self, repo_slug: str, path: str, *, ref: str) -> str | None:
        """Return existing blob SHA for `path` at `ref`, or `None` if 404."""
        try:
            data = self._request(
                "GET",
                f"/repos/{repo_slug}/contents/{path.lstrip('/')}",
                params={"ref": ref},
            )
            return str(data.get("sha")) if isinstance(data, dict) and data.get("sha") else None
        except GitHubAPIError as exc:
            if "HTTP 404" in str(exc):
                return None
            raise

    def create_or_update_file(
        self,
        repo_slug: str,
        path: str,
        *,
        content_text: str,
        message: str,
        branch: str,
        sha: str | None = None,
    ) -> None:
        """Commit UTF-8 text content via GitHub Contents API on `branch`."""
        encoded = base64.b64encode(content_text.encode("utf-8")).decode("ascii")
        payload: dict[str, Any] = {
            "message": message,
            "content": encoded,
            "branch": branch,
        }
        if sha:
            payload["sha"] = sha
        self._request(
            "PUT",
            f"/repos/{repo_slug}/contents/{path.lstrip('/')}",
            json_body=payload,
        )

    def create_pull_request(
        self,
        repo_slug: str,
        *,
        title: str,
        body: str,
        head: str,
        base: str,
    ) -> str:
        """Open a pull request and return its HTML URL."""
        safe_body = redact_text(body)
        data = self._request(
            "POST",
            f"/repos/{repo_slug}/pulls",
            json_body={"title": title, "body": safe_body, "head": head, "base": base},
        )
        return str(data.get("html_url") or "")
