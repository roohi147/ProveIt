"""Least-privilege GitHub App JWT signing and short-lived installation token manager."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx
import jwt

from proveit.security.redaction import redact_text

REQUIRED_APP_PERMISSIONS: dict[str, str] = {
    "contents": "read",
    "pull_requests": "write",
    "issues": "write",
    "metadata": "read",
}


class AppAuthError(RuntimeError):
    """Raised when GitHub App JWT creation or installation token exchange fails."""


@dataclass(frozen=True)
class InstallationToken:
    """Short-lived GitHub App installation token (masked in repr to prevent log leaks)."""

    token: str
    expires_at_epoch: float

    def __repr__(self) -> str:
        return f"InstallationToken(token='***', expires_at_epoch={self.expires_at_epoch:.0f})"


def create_app_jwt(
    app_id: str | int,
    private_key_pem: str,
    *,
    now: float | None = None,
    ttl_seconds: int = 540,
) -> str:
    """Create a short-lived RS256 GitHub App JWT (`<= 10 minutes` per GitHub spec)."""
    if not str(app_id).strip():
        raise AppAuthError("GitHub App ID must not be empty.")
    if not private_key_pem.strip():
        raise AppAuthError("GitHub App private key PEM must not be empty.")
    issued = int(time.time() if now is None else now)
    clamped_ttl = max(60, min(ttl_seconds, 600))
    payload: dict[str, Any] = {
        "iat": issued - 60,
        "exp": issued + clamped_ttl,
        "iss": str(app_id),
    }
    encoded = jwt.encode(payload, private_key_pem, algorithm="RS256")
    return encoded if isinstance(encoded, str) else encoded.decode("utf-8")


class InstallationTokenManager:
    """Caches short-lived GitHub App installation access tokens without ever logging them."""

    def __init__(
        self,
        *,
        app_id: str | int,
        private_key_pem: str,
        api_url: str = "https://api.github.com",
        http_client: httpx.Client | None = None,
        clock: Any = time.time,
    ) -> None:
        self.app_id = str(app_id)
        self._private_key_pem = private_key_pem
        self.api_url = api_url.rstrip("/")
        self._clock = clock
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(base_url=self.api_url, timeout=20.0)
        self._cache: dict[int, InstallationToken] = {}

    def close(self) -> None:
        """Close owned HTTP client."""
        if self._owns_client:
            self._client.close()

    def get_token(self, installation_id: int) -> str:
        """Return a valid installation token, refreshing 60s before expiry."""
        now = float(self._clock())
        cached = self._cache.get(installation_id)
        if cached is not None and cached.expires_at_epoch - 60.0 > now:
            return cached.token

        app_jwt = create_app_jwt(self.app_id, self._private_key_pem, now=now)
        resp = self._client.post(
            f"{self.api_url}/app/installations/{installation_id}/access_tokens",
            headers={
                "Authorization": f"Bearer {app_jwt}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        if resp.status_code >= 400:
            raise AppAuthError(
                f"Failed to exchange installation token ({resp.status_code}): "
                f"{redact_text(resp.text[:200])}"
            )
        data = resp.json()
        tok = str(data.get("token") or "")
        if not tok:
            raise AppAuthError("GitHub App token response did not contain a token.")
        # Default 1h validity from GitHub unless expires_at is parsed explicitly.
        exp_epoch = now + 3600.0
        exp_iso = str(data.get("expires_at") or "")
        if exp_iso:
            try:
                from datetime import datetime

                parsed = datetime.fromisoformat(exp_iso.replace("Z", "+00:00"))
                exp_epoch = parsed.timestamp()
            except ValueError:
                pass
        self._cache[installation_id] = InstallationToken(token=tok, expires_at_epoch=exp_epoch)
        return tok
