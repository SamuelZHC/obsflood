"""STAC search (paging, backoff, cache) and Planetary Computer signing (token cache, expiry, forced refresh)."""
from __future__ import annotations

import io
import sys
import types
import urllib.error

import pytest

from obsflood.inputs import sign as sign_mod
from obsflood.inputs.sign import Signer, SigningError, blob_location, parse_expiry
from obsflood.inputs.stac import (StacError, box_polygon, datetime_range, request_key, search, search_delay,
                                  with_backoff)

STAC = "https://example.test/api/stac"


def feature(item_id, when):
    return {"type": "Feature", "id": item_id, "properties": {"datetime": when}}


class Pages:
    """A fake STAC API: page 1 links to page 2 by POST (merge), page 2 to page 3 by GET."""

    def __init__(self):
        self.calls = []

    def __call__(self, url, body, method):
        self.calls.append((url, method, dict(body) if body else None))
        if method == "POST" and not (body or {}).get("token"):
            return {"features": [feature("b", "2021-01-02T00:00:00Z"), feature("a", "2021-01-03T00:00:00Z")],
                    "links": [{"rel": "next", "href": url, "method": "POST", "body": {"token": "p2"},
                               "merge": True}]}
        if method == "POST":
            assert body["collections"] == ["sentinel-1-rtc"] and body["token"] == "p2"
            return {"features": [feature("c", "2021-01-01T00:00:00Z"), feature("a", "2021-01-03T00:00:00Z")],
                    "links": [{"rel": "next", "href": f"{url}?page=3"}]}
        assert method == "GET" and url.endswith("page=3")
        return {"features": [feature("d", "2021-01-01T00:00:00Z")], "links": [{"rel": "self", "href": url}]}


def test_search_follows_post_and_get_next_links_dedupes_sorts_and_caches(tmp_path):
    body = {"collections": ["sentinel-1-rtc"], "datetime": "2021-01-01T00:00:00Z/2021-02-01T00:00:00Z", "limit": 2}
    pages = Pages()
    items = search(STAC, body, cache_dir=tmp_path, fetch=pages, sleep=lambda s: None)
    assert [i["id"] for i in items] == ["c", "d", "b", "a"]            # by (datetime, id), "a" once
    assert [c[1] for c in pages.calls] == ["POST", "POST", "GET"] and pages.calls[0][0] == STAC + "/search"
    cached = tmp_path / f"{request_key(STAC + '/search', body)}.json"
    assert cached.is_file()
    again = search(STAC, dict(reversed(list(body.items()))), cache_dir=tmp_path, fetch=pages)
    assert again == items and len(pages.calls) == 3                     # served from the cache, key order free
    search(STAC, body, cache_dir=tmp_path, fetch=pages, refresh=True)
    assert len(pages.calls) == 6
    with pytest.raises(StacError):
        search(STAC, {"datetime": "x"}, fetch=pages)


def test_search_cap_marks_the_cache_incomplete(tmp_path):
    body = {"collections": ["sentinel-1-rtc"]}
    pages = Pages()
    items = search(STAC, body, cache_dir=tmp_path, fetch=pages, cap=2)
    assert len(items) == 2 and len(pages.calls) == 1
    search(STAC, body, cache_dir=tmp_path, fetch=pages, cap=2)
    assert len(pages.calls) == 2                                        # a truncated result is never reused


def test_paging_loop_is_detected():
    def fetch(url, body, method):
        return {"features": [], "links": [{"rel": "next", "href": url, "method": "POST", "body": body}]}
    with pytest.raises(StacError, match="loop"):
        search(STAC, {"collections": ["x"]}, fetch=fetch)


def test_backoff_waits_out_transient_failures_and_not_bad_requests():
    sleeps = []
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] <= 3:
            raise urllib.error.URLError("connection reset")
        return {"ok": True}

    assert with_backoff(flaky, sleep=sleeps.append) == {"ok": True} and sleeps == [2.0, 4.0, 8.0]
    assert [search_delay(a) for a in range(7)] == [2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0]
    sleeps.clear()

    def down():
        raise urllib.error.HTTPError("u", 503, "unavailable", {}, io.BytesIO(b""))
    with pytest.raises(urllib.error.HTTPError):
        with_backoff(down, sleep=sleeps.append)
    assert sleeps == [2.0, 4.0, 8.0, 16.0, 32.0, 60.0]                  # 7 attempts in all
    sleeps.clear()

    def bad():
        raise urllib.error.HTTPError("u", 400, "bad request", {}, io.BytesIO(b""))
    with pytest.raises(urllib.error.HTTPError):
        with_backoff(bad, sleep=sleeps.append)
    assert sleeps == []


def test_search_retries_a_page_then_completes():
    sleeps, state = [], {"n": 0}

    def fetch(url, body, method):
        state["n"] += 1
        if state["n"] == 1:
            raise TimeoutError("read timed out")
        return {"features": [feature("x", "2021-01-01T00:00:00Z")]}
    assert [i["id"] for i in search(STAC, {"collections": ["c"]}, fetch=fetch, sleep=sleeps.append)] == ["x"]
    assert sleeps == [2.0]


def test_helpers():
    assert datetime_range(__import__("datetime").date(2021, 1, 1), __import__("datetime").date(2021, 1, 2)) == \
        "2021-01-01T00:00:00Z/2021-01-02T23:59:59Z"
    assert box_polygon((1, 2, 3, 4))["coordinates"][0][2] == [3.0, 4.0]
    with pytest.raises(ValueError):
        box_polygon((1, 2, 1, 4))


# ------------------------------------------------------------------ signing
BLOB = "https://acct.blob.core.windows.net/cont/a/b.tif"


class Tokens:
    """A fake SAS token endpoint: token n expires `life` seconds after the clock at issue."""

    def __init__(self, clock, life=3600):
        self.clock, self.life, self.urls = clock, life, []

    def __call__(self, url):
        from datetime import datetime, timezone
        self.urls.append(url)
        expiry = datetime.fromtimestamp(self.clock() + self.life, tz=timezone.utc)
        return {"token": f"st=t{len(self.urls)}", "msft:expiry": expiry.strftime("%Y-%m-%dT%H:%M:%SZ")}


def test_token_cache_expiry_margin_and_forced_refresh():
    now = [1_700_000_000.0]
    clock = lambda: now[0]  # noqa: E731
    tokens = Tokens(clock)
    signer = Signer(fetch=tokens, use_library=False, clock=clock, margin_s=300, sleep=lambda s: None)
    assert signer.mode == "token_api"
    assert signer.sign(BLOB + "?old=1") == BLOB + "?st=t1"
    assert tokens.urls == ["https://planetarycomputer.microsoft.com/api/sas/v1/token/acct/cont"]
    now[0] += 3000                                                   # 600 s left > margin: cached
    assert signer.sign(BLOB) == BLOB + "?st=t1" and len(tokens.urls) == 1
    now[0] += 400                                                    # 200 s left < margin: renewed
    assert signer.sign(BLOB) == BLOB + "?st=t2"
    assert signer.resign(BLOB, True) == BLOB + "?st=t3"              # forced after a failed read
    assert signer.sign("/data/local.tif") == "/data/local.tif" and len(tokens.urls) == 3
    assert signer.sign("https://example.org/x.tif") == "https://example.org/x.tif"
    signer.invalidate(BLOB)
    assert signer.sign(BLOB) == BLOB + "?st=t4"


def test_token_endpoint_without_token_and_flaky_endpoint():
    signer = Signer(fetch=lambda url: {"detail": "nope"}, use_library=False, sleep=lambda s: None)
    with pytest.raises(SigningError):
        signer.sign(BLOB)
    state = {"n": 0}

    def flaky(url):
        state["n"] += 1
        if state["n"] == 1:
            raise urllib.error.HTTPError(url, 429, "too many", {}, io.BytesIO(b""))
        return {"token": "ok"}
    sleeps = []
    assert Signer(fetch=flaky, use_library=False, sleep=sleeps.append).sign(BLOB).endswith("?ok") and sleeps == [2.0]


def test_library_signing_when_importable(monkeypatch):
    sas = types.ModuleType("planetary_computer.sas")
    sas.TOKEN_CACHE = {"acct/cont": "cached"}
    lib = types.ModuleType("planetary_computer")
    lib.sas = sas
    lib.sign = lambda href: href + "?lib=1"
    monkeypatch.setitem(sys.modules, "planetary_computer", lib)
    monkeypatch.setitem(sys.modules, "planetary_computer.sas", sas)
    signer = Signer()
    assert signer.mode == "planetary_computer" and signer.sign(BLOB + "?x=1") == BLOB + "?lib=1"
    signer.sign(BLOB, force=True)
    assert sas.TOKEN_CACHE == {}
    monkeypatch.setitem(sys.modules, "planetary_computer", None)       # import fails
    assert Signer().mode == "token_api"
    with pytest.raises(ImportError):
        Signer(use_library=True)


def test_blob_location_and_expiry_parsing():
    assert blob_location(BLOB) == ("acct", "cont")
    assert blob_location("https://acct.blob.core.windows.net/") is None
    assert blob_location("/vsicurl/https://x/y.tif") is None
    assert parse_expiry("2024-01-01T00:00:00Z") == 1704067200.0
    assert parse_expiry("2024-01-01T00:00:00.1234567Z") == pytest.approx(1704067200.123457)
    assert parse_expiry("garbage") is None and parse_expiry(None) is None
    assert sign_mod.unsigned(BLOB + "?a=b") == BLOB
