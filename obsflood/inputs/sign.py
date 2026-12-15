"""Planetary Computer signing of asset hrefs (Azure blob storage needs a SAS token on every read).

With the planetary_computer package importable, its `sign` is used (a forced refresh clears its token cache). Without
it, the SAS token API is called directly: GET <token_url>/<storage account>/<container> -> {"token", "msft:expiry"};
tokens are cached per (account, container) and renewed when less than `margin_s` seconds remain, or on demand
(`force=True`) after a read failed (an expired or revoked token answers HTTP 403 to every read until renewed).
Hrefs that are not Azure blob URLs (local files, other hosts) are returned unchanged. The optional subscription key
(environment PC_SDK_SUBSCRIPTION_KEY) is sent as a header and never logged.
"""
from __future__ import annotations

import os
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from .stac import SEARCH_ATTEMPTS, http_json, with_backoff

SAS_TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token"
DEFAULT_MARGIN_S = 300.0
DEFAULT_LIFETIME_S = 45 * 60.0                  # assumed when the answer carries no expiry
BLOB_SUFFIX = ".blob.core.windows.net"

# fetch(url) -> decoded JSON
TokenFetch = Callable[[str], Mapping]


class SigningError(RuntimeError):
    """The token API answered without a token."""


def blob_location(href: str) -> tuple[str, str] | None:
    """(storage account, container) of an Azure blob URL, else None."""
    parts = urllib.parse.urlsplit(str(href))
    host = (parts.hostname or "").lower()
    if parts.scheme not in ("http", "https") or not host.endswith(BLOB_SUFFIX):
        return None
    account = host[: -len(BLOB_SUFFIX)]
    container = parts.path.lstrip("/").split("/", 1)[0]
    return (account, container) if account and container else None


def unsigned(href: str) -> str:
    """The href without its query string (an old token)."""
    return str(href).split("?", 1)[0]


def parse_expiry(value: Any) -> float | None:
    """Epoch seconds of an ISO timestamp ('2024-01-01T10:00:00Z'); None when missing or unreadable."""
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    if "." in text:                                   # fractional seconds beyond microseconds
        head, _, tail = text.partition(".")
        digits = "".join(ch for ch in tail if ch.isdigit())
        zone = tail[len(digits):]
        text = f"{head}.{digits[:6].ljust(6, '0')}{zone}"
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.timestamp()


def _default_token_fetch(timeout: float) -> TokenFetch:
    def fetch(url: str) -> Mapping:
        key = os.environ.get("PC_SDK_SUBSCRIPTION_KEY")
        return http_json(url, timeout=timeout, headers={"Ocp-Apim-Subscription-Key": key} if key else None)
    return fetch


class Signer:
    """Signs Planetary Computer asset hrefs; thread-safe (one token request at a time)."""

    def __init__(self, *, token_url: str = SAS_TOKEN_URL, fetch: TokenFetch | None = None,
                 use_library: bool | None = None, margin_s: float = DEFAULT_MARGIN_S,
                 clock: Callable[[], float] = time.time, attempts: int = SEARCH_ATTEMPTS,
                 sleep: Callable[[float], None] = time.sleep, timeout: float = 60.0):
        self.token_url = token_url.rstrip("/")
        self.fetch = fetch or _default_token_fetch(timeout)
        self.margin_s = float(margin_s)
        self.clock = clock
        self.attempts = int(attempts)
        self.sleep = sleep
        self._lock = threading.Lock()
        self._tokens: dict[tuple[str, str], tuple[str, float]] = {}
        self.requests = 0                              # token API calls (diagnostics, tests)
        self._library = None
        if use_library or use_library is None:
            try:
                import planetary_computer
                self._library = planetary_computer
            except ImportError:
                if use_library:
                    raise ImportError("planetary_computer is not installed (pip install -r requirements-fetch.txt); "
                                      "use_library=False signs through the SAS token API instead") from None

    @property
    def mode(self) -> str:
        return "planetary_computer" if self._library is not None else "token_api"

    def sign(self, href: str, *, force: bool = False) -> str:
        """The href with a valid SAS token (unchanged when it is not an Azure blob URL)."""
        location = blob_location(href)
        if location is None:
            return str(href)
        base = unsigned(href)
        if self._library is not None:
            if force:
                self._clear_library_cache()
            return str(self._library.sign(base))
        token = self.token(*location, force=force)
        return f"{base}?{token.lstrip('?')}"

    def token(self, account: str, container: str, *, force: bool = False) -> str:
        """The cached token of (account, container), renewed near expiry or when forced."""
        key = (account, container)
        with self._lock:
            now = self.clock()
            cached = self._tokens.get(key)
            if cached is not None and not force and cached[1] - now > self.margin_s:
                return cached[0]
            url = f"{self.token_url}/{urllib.parse.quote(account)}/{urllib.parse.quote(container)}"
            answer = with_backoff(lambda: self.fetch(url), attempts=self.attempts, sleep=self.sleep,
                                  what=f"SAS token {account}/{container}")
            self.requests += 1
            token = answer.get("token") if isinstance(answer, Mapping) else None
            if not token:
                raise SigningError(f"SAS token API answered without a token for {account}/{container}")
            expiry = parse_expiry(answer.get("msft:expiry")) or (now + DEFAULT_LIFETIME_S)
            self._tokens[key] = (str(token), float(expiry))
            return str(token)

    def invalidate(self, href: str | None = None) -> None:
        """Forget the token of an href's container (or every token)."""
        with self._lock:
            location = blob_location(href) if href else None
            if location is None:
                self._tokens.clear()
            else:
                self._tokens.pop(location, None)
        if self._library is not None:
            self._clear_library_cache()

    def resign(self, href: str, force: bool) -> str:
        """The re-signing callback of read.read_onto_grid: sign before a read, force a new token after a failure."""
        return self.sign(href, force=force)

    def _clear_library_cache(self) -> None:
        try:
            from planetary_computer import sas
        except ImportError:
            return
        for name in ("TOKEN_CACHE", "_TOKEN_CACHE", "token_cache"):
            cache = getattr(sas, name, None)
            if isinstance(cache, dict):
                cache.clear()
