"""STAC item search: raw POST /search with next-link paging, a 7-attempt backoff and an on-disk cache.

No client library is needed (pystac-client is optional and unused). A search is one JSON body; its result (every page,
deduplicated by item id, sorted by (datetime, id)) is cached under cache_root/stac/<sha256 of url + body>.json, so a
rerun on the training machine sees the same items without asking the API again (--refresh-stac asks again).
Transient failures (connection errors, timeouts, HTTP 408/425/429/5xx, truncated JSON) wait 2, 4, 8, 16, 32, 60 s
(about 2 minutes in all) before the search gives up; other HTTP errors (400 bad request, 404) fail at once.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..console import get_logger
from ..io import now_iso, read_json_or, write_json

log = get_logger("inputs")

PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
SEARCH_ATTEMPTS = 7
DEFAULT_CAP = 20000
USER_AGENT = "obsflood-inputs (python urllib)"
RETRY_HTTP = (408, 425, 429)

# fetch(url, body or None, method) -> decoded JSON page
Fetch = Callable[[str, Mapping | None, str], Mapping]


class StacError(RuntimeError):
    """A STAC search that cannot complete (bad request, paging loop, malformed response)."""


def search_delay(attempt: int) -> float:
    """Seconds to wait after failed attempt `attempt` (0-based): 2, 4, 8, 16, 32, 60, 60 ..."""
    return float(min(2 ** (attempt + 1), 60))


def http_json(url: str, body: Mapping | None = None, *, method: str | None = None, timeout: float = 60.0,
              headers: Mapping[str, str] | None = None) -> Any:
    """GET (or POST a JSON body) through the environment's proxy settings and decode the JSON answer."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(url, data=data, method=method or ("POST" if data is not None else "GET"),
                                     headers={"User-Agent": USER_AGENT, "Accept": "application/json",
                                              **({"Content-Type": "application/json"} if data is not None else {}),
                                              **dict(headers or {})})
    with urllib.request.build_opener().open(request, timeout=timeout) as response:
        payload = response.read()
    return json.loads(payload.decode("utf-8"))


def default_fetch(timeout: float = 60.0) -> Fetch:
    def fetch(url: str, body: Mapping | None, method: str) -> Any:
        return http_json(url, body if method == "POST" else None, method=method, timeout=timeout)
    return fetch


def retryable(exc: BaseException) -> bool:
    """True for failures worth waiting out (network, throttling, server errors, a cut JSON body)."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in RETRY_HTTP or exc.code >= 500
    return isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException,
                            json.JSONDecodeError, OSError))


def with_backoff(call: Callable[[], Any], *, attempts: int = SEARCH_ATTEMPTS,
                 sleep: Callable[[float], None] = time.sleep, what: str = "request") -> Any:
    """call() with up to `attempts` tries; transient failures wait search_delay(attempt) between tries."""
    attempts = max(1, int(attempts))
    for attempt in range(attempts):
        try:
            return call()
        except Exception as exc:  # noqa: BLE001 - classified below
            if not retryable(exc) or attempt == attempts - 1:
                raise
            delay = search_delay(attempt)
            log.debug(f"{what}: attempt {attempt + 1}/{attempts} failed ({type(exc).__name__}: {exc}); "
                      f"retrying in {delay:.0f} s")
            sleep(delay)
    raise AssertionError("unreachable")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def request_key(url: str, body: Mapping) -> str:
    """sha256 of the canonical request (url + body): the cache file name."""
    return hashlib.sha256(canonical_json({"url": url, "body": body}).encode("utf-8")).hexdigest()


def search_url(stac_url: str) -> str:
    return stac_url.rstrip("/") + "/search"


def datetime_range(start: date, end: date) -> str:
    """The STAC datetime interval covering whole UTC days start..end."""
    if end < start:
        raise ValueError(f"empty datetime range {start}..{end}")
    return f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z"


def box_polygon(box: Sequence[float]) -> dict:
    """A GeoJSON polygon of a lon/lat box (minlon, minlat, maxlon, maxlat)."""
    x0, y0, x1, y1 = (float(v) for v in box)
    if not (x0 < x1 and y0 < y1):
        raise ValueError(f"degenerate box {box}")
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


def _next_request(page: Mapping, body: Mapping) -> tuple[str, Mapping | None, str] | None:
    for link in page.get("links") or []:
        if not isinstance(link, Mapping) or link.get("rel") != "next" or not link.get("href"):
            continue
        method = str(link.get("method") or "GET").upper()
        if method == "POST":
            extra = link.get("body")
            if extra is None:
                new_body = dict(body)
            elif link.get("merge"):
                new_body = {**body, **extra}
            else:
                new_body = dict(extra)
            return str(link["href"]), new_body, "POST"
        return str(link["href"]), None, "GET"
    return None


def _sort_key(item: Mapping) -> tuple[str, str]:
    props = item.get("properties") or {}
    when = props.get("datetime") or props.get("start_datetime") or ""
    return str(when), str(item.get("id", ""))


def search(stac_url: str, body: Mapping, *, cache_dir: str | Path | None = None, fetch: Fetch | None = None,
           attempts: int = SEARCH_ATTEMPTS, sleep: Callable[[float], None] = time.sleep, cap: int = DEFAULT_CAP,
           timeout: float = 60.0, refresh: bool = False) -> list[dict]:
    """Every item matching `body` (a STAC API search body with 'collections'), all pages, deduplicated and sorted by
    (datetime, id). Cached in cache_dir/<request_key>.json unless `refresh`."""
    if not isinstance(body, Mapping) or not body.get("collections"):
        raise StacError(f"search body needs 'collections': {body}")
    url = search_url(stac_url)
    key = request_key(url, body)
    path = Path(cache_dir) / f"{key}.json" if cache_dir else None
    if path is not None and not refresh:
        cached = read_json_or(path, None)
        if isinstance(cached, dict) and cached.get("complete") and isinstance(cached.get("features"), list):
            return cached["features"]
    fetch = fetch or default_fetch(timeout)
    pages, features, seen = 0, [], set()
    request: tuple[str, Mapping | None, str] | None = (url, dict(body), "POST")
    truncated = False
    while request is not None:
        href, page_body, method = request
        marker = (href, canonical_json(page_body))
        if marker in seen:
            raise StacError(f"STAC paging loop at {href} (page {pages + 1})")
        seen.add(marker)
        page = with_backoff(lambda h=href, b=page_body, m=method: fetch(h, b, m), attempts=attempts, sleep=sleep,
                            what=f"STAC search page {pages + 1}")
        if not isinstance(page, Mapping) or not isinstance(page.get("features", []), list):
            raise StacError(f"STAC answer of {href} is not a feature collection")
        pages += 1
        features.extend(f for f in page.get("features", []) if isinstance(f, Mapping))
        if len(features) >= cap:
            truncated = True
            break
        request = _next_request(page, page_body if page_body is not None else body)
    unique: dict[str, dict] = {}
    for item in features:
        item_id = str(item.get("id", ""))
        if item_id and item_id not in unique:
            unique[item_id] = dict(item)
    items = sorted(unique.values(), key=_sort_key)
    if truncated:
        log.warning(f"STAC search capped at {cap} items ({pages} pages); narrow the request "
                    f"(body {canonical_json(body)[:200]})")
    if path is not None:
        write_json(path, {"url": url, "body": body, "key": key, "fetched": now_iso(), "pages": pages,
                          "n": len(items), "truncated": truncated, "complete": not truncated, "features": items})
    return items
