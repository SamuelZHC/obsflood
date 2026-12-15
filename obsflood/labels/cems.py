"""CEMS rapid-mapping products of development activations: download, strict parsing, rasterisation onto the tile
grids ('cems' layer) and the provenance table (tables/provenance.csv).

Scope and sealing
  Only EMSR codes of DEV and COMPARE tiles are requested. Every code that appears in a T1 or QUARANTINE cluster of
  the freeze (and the registered sealed codes: Kuro Siwo TEST, GEOID reserved) is on the deny-list, checked before
  any request, page, package or file of that code is touched (CodeGate.check). Responses, legacy portal pages and
  packages are screened for activation codes (EMSR<n> in any case, %-escaped, as HTML entities, split by tags, and
  numbers of activation-code fields): one naming a denied code is kept nowhere; one naming any code but the
  requested one is refused too unless labels.cems.refuse_foreign is false. Redirects follow only URLs naming the
  requested activation (and no other). Denied codes are never printed (counts only).
Sources (ported from TRACE-Flood scripts/a36_stage0.py)
  the new-portal API (labels.cems.api, ?code=EMSR<n>; about EMSR656 onward); after HTTP 403/404/410 or an empty answer
  the legacy portal page of the activation (mapping.emergency.copernicus.eu/activations/<code>/) and, when it links no
  vector zip, its product pages (delineation first, monitoring last). CEMS_AUTH (lines "Authorization: ..." or
  "Cookie: ...") is sent to the API host only and never printed or saved. Network errors retry with exponential
  backoff (labels.cems.retries). Zips placed by hand in cems/<code>/manual/ whose name names the code are read too.
Packages
  per AOI one link: a delineation product before first-estimate, grading or monitoring ones, a vector package before
  a map one, of those the lexicographically last name (latest revision); at most labels.cems.max_packages AOIs. When
  that package cannot be had (not a zip, over the size cap, HTTP 4xx) the AOI's next one is tried (at most
  FALLBACKS in all; a server error or a network failure is retried next run instead). A whole-activation bundle
  (<code>_products.zip) is used only when the record links no per-AOI package. A download
  is at most labels.cems.max_package_mb and its body must start with b"PK" (a terms or login page is refused); a zip
  is extracted through a temporary folder (members confined to it, at most labels.cems.max_extract_gb in all).
Strict parser (ported from TRACE-Flood trace_flood/oa/sources.py)
  layers by file stem (observed event / crisis information = flood extent; hydrography is qualified by structured type; area of
  interest and image footprint = domains; source tables); product scope = folder + stem prefix (+ suffix) and revision;
  polygon -> source joins only through explicit keys within one product and revision (no nearest-time or singleton
  fallback); time evidence keeps its precision (a date is never promoted to an instant); outside polygons is unknown.
  Shapefiles are read with pyshp when it is installed (requirements-fetch.txt), else with the built-in minimal
  reader (polygons and dBASE tables only); labels.cems.shapefile_reader: auto | pyshp | builtin.
Rasterisation (pixel-centre rule) onto each tile's canonical grid, 'cems' layer codes:
  0 outside every product AOI (unknown), 1 observed flood, 2 hydrography / reference water, 3 inside an AOI, neither;
  across products a pixel keeps the strongest evidence (1 > 2 > 3 > 0). Observed-event polygons whose class value
  matches labels.cems.exclude_classes (e.g. 'trace') are not burnt as flood. The polygon classes found are recorded.
Provenance (tables/provenance.csv): per tile and product, each image source of its flood polygons on the tile (or the
  product's single post-event source when no flood polygon touches it): sensor class (s1 | sar_other | optical |
  unknown), image time and precision, delta days to the tile's unified post pass, and class same_pass (|delta| <=
  labels.cems.max_delta_days) | near (<= labels.cems.near_days) | far | unknown.
Downloads
  streamed into packages/<name>.part and renamed when complete, on one byte bar (received, rate, open packages);
  labels.cems.workers activations are fetched ahead of the parse loop on background threads. A network error, a
  stall (fewer than labels.cems.stall_kb KB in labels.cems.stall_s s; a silent socket times out after timeout_s) or
  an early end retries with backoff from the bytes already there (HTTP Range; a server that ignores it sends the
  package again). An interrupted run keeps the .part file and the next one resumes it. urllib takes its proxy from
  HTTPS_PROXY / HTTP_PROXY (the banner shows host and port, never credentials).
Parsing keeps only the polygons whose bbox meets one of the activation's tiles in scope (the rasteriser's own
  test, so no tile loses a polygon); tables are kept whole. Geometry is converted ring by ring with numpy and
  parsed.json is written compact; a bar counts the packages and one line per activation reports polygons,
  vertices, polygons outside the tiles and the size of parsed.json.
Resume: cems/<code>/record.json (a final record is not requested again), packages/ (downloads kept, .part files
  resumed), parsed.json ('complete' unless a download or package failed; an incomplete activation is parsed again
  next run; 'window' names the tiles it was parsed for, and a run with other tiles parses it again from the kept
  packages) with its small state file parsed.state.json, provenance.json, rasterised.json (tiles burnt from the
  current products) and DONE; those tiles are not rasterised again unless the products changed or --force.
  Failures (an activation, a tile) go to build/cems_errors.jsonl and the job goes on.
All products (run_cems_all, 'labels cems --all-products'; the candidate references of obsflood/measure/references.py)
  every vector package of every AOI group of the record (map packages skipped, max_package_mb cap, the same gate,
  deny-list and screening) into cems/<code>/all/packages/ (a zip 'labels cems' already downloaded is linked, not
  fetched again; packages.json records URL, AOI and sha256 of each zip), parsed with the tile window of
  parse_activation into cems/<code>/all/parsed.json, each package tagged with its AOI, kind (product_kind),
  base_kind, revision and monitoring number (numbers, so r9 < r10), the sensor classes of its post-event sources and
  s1s2 (every one Sentinel-1 or Sentinel-2). parsed.json, the 'cems' layer and provenance are never touched.
  An offline run parses the kept zips but never marks an incomplete fetch complete (its failures are carried until
  an online run fetches what is missing). Failures go to build/cems_all_errors.jsonl.
The measurement seal (obsflood/measure/seal.py)
  request_codes leaves the tiles of the seal's scope record (<corpus_root>/access/measurement_seal.json) and the tiles
  its exclusion rule left out (store.measure_left_out: they stay sealed; deny_list holds their codes, minus the pilot
  tiles' codes) and the computed confirmation candidates (store.protected_candidates) out of every tile set and parse
  window, so run_cems, run_cems_all, rasterise_eo and class_field_audit never rasterise them, never write a provenance
  row or an error line naming them and never parse polygons for them (sealed_left_out: a
  count in the banner and the result); rows of theirs kept in a provenance.json from before the seal are dropped.
  Their CEMS comes only from fetch_isolated (obsflood.measure.seal.fetch_measure_cems, after a verified
  registration): an explicit tile window per activation, the as-fetched selection and the all-products set parsed
  in the formats above into an isolated root (<corpus_root>/access/measurement_read/cems/<code>/), nothing
  rasterised, no store layer, provenance table or errors file written.
"""
from __future__ import annotations

import collections
import contextlib
import hashlib
import html
import http.client
import io
import json
import math
import numbers
import os
import re
import shutil
import struct
import threading
import time
import traceback
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import Future
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from ..config import ConfigError, get
from ..console import banner, get_logger, human_time, log_table, progress
from ..geo import Grid, canonical_grid, transform_bounds
from ..io import _replace, append_jsonl, now_iso, read_json, read_json_or, touch_done, write_csv, write_json
from ..native import raise_if_environment
from ..store import SealedAccessError, TileStore
from .typed_reference import hydro_decision, identity_matches, reference_identity

log = get_logger("labels")

API = "https://rapidmapping.emergency.copernicus.eu/backend/dashboard-api/public-activations/"
LEGACY_PAGES = ("https://mapping.emergency.copernicus.eu/activations/{code}/",)
AUTH_ENV = "CEMS_AUTH"
AUTH_HOSTS = ("rapidmapping.emergency.copernicus.eu",)
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) obsflood-cems"     # the Copernicus hosts refuse bare clients
LEGACY_AFTER = (403, 404, 410)                                   # API answers after which the legacy portal is read
LEGACY_COMPONENT = "/ems-product-component/"
SEALED_ROLES = ("T1", "T2", "QUARANTINE")
REQUEST_ROLES = ("DEV", "COMPARE")
CEMS_OUTSIDE, CEMS_FLOOD, CEMS_HYDRO, CEMS_AOI = 0, 1, 2, 3
CEMS_NAMES = {CEMS_OUTSIDE: "outside", CEMS_FLOOD: "flood", CEMS_HYDRO: "reference_water", CEMS_AOI: "aoi_other"}
PROVENANCE_CLASSES = ("same_pass", "near", "far", "unknown")
PROVENANCE_COLUMNS = ("tile_id", "emsr", "product", "version", "sensor_class", "sensor_name", "image_time",
                      "precision", "post_time", "post_precision", "delta_days", "class", "basis", "flood_px",
                      "product_px")
DEFAULTS = {"api": API, "max_delta_days": 1.0, "near_days": 3.0, "max_package_mb": 300, "max_extract_gb": 2.0,
            "max_packages": 40, "legacy_follow": 40, "retries": 4, "backoff_s": 2.0, "timeout_s": 60.0,
            "pause_s": 0.5, "workers": 4, "stall_s": 120.0, "stall_kb": 256.0, "refuse_foreign": True,
            "shapefile_reader": "auto", "exclude_classes": ()}

# ------------------------------------------------------------------ activation codes in text
CODE = re.compile(r"^(?:EMSR)?0*(\d+)$", re.IGNORECASE)
NAMED = re.compile(r"EMSR(\d+)", re.IGNORECASE)
RAW_CODE = re.compile(rb"EMSR(\d+)", re.IGNORECASE)
CODE_KEYS = ("emsr", "emsrcode", "activationcode", "eventcode")    # a bare "code" may number an AOI or a product
MAY_NAME = re.compile(r"emsr|[&%<]", re.IGNORECASE)              # text codes_in may decode a code from
DBF_CODE_KEYS = ("emsr", "emsrcode", "activationcode")
INTEGRAL = r"\s*\d+(?:\.0*)?\s*"
INLINE_TAG = re.compile(r"</?(?:a|abbr|b|big|code|em|font|i|mark|s|small|span|strike|strong|sub|sup|tt|u)\b[^>]*>",
                        re.IGNORECASE)
HREF = re.compile(r"""\b(?:href|src|data-href|data-url)\s*=\s*(?:"([^"<>]*)"|'([^'<>]*)'|([^\s"'<>]+))""",
                  re.IGNORECASE)
BARE_URL = re.compile(r"""https?://[^\s"'<>()\\]+""")
TEXT_SIDECARS = (".prj", ".cpg", ".xml", ".txt", ".json", ".geojson", ".csv", ".htm", ".html", ".kml", ".sld",
                 ".qmd", ".qml", ".md")
CHUNK = 16 * 1024 ** 2
NET_CHUNK = 256 * 1024                                           # at most this much per socket read of a download
# package names
AOI = re.compile(r"AOI0*(\d+)", re.IGNORECASE)
LEGACY_AOI = re.compile(r"EMSR\d+_(\d{2})(?=[A-Za-z])", re.IGNORECASE)        # legacy names: EMSR349_01TOWN_...
VECTOR_HINT = re.compile(r"vector|shp|delineation|_del_|del_product|observed", re.IGNORECASE)
VECTOR_FILE = re.compile(r"vector|shp", re.IGNORECASE)
MAP_FILE = re.compile(r"\d+\s*dpi|overview|_map(?![a-z])", re.IGNORECASE)
DELINEATION = re.compile(r"(?<![A-Z0-9])DEL(?![A-Z0-9])|DELINEATION", re.IGNORECASE)
BUNDLE = re.compile(r"_products?\.zip$", re.IGNORECASE)                        # EMSR847_products.zip
FALLBACKS = 3                                       # packages tried per AOI group when one cannot be had


def normalise_code(value: Any) -> str:
    """'EMSR<n>' (leading zeros dropped) from 'EMSR0151', 'emsr151', '151' or 151; ValueError otherwise."""
    text = str(value).strip()
    if isinstance(value, float) and value.is_integer():
        text = str(int(value))
    match = CODE.match(text)
    if not match:
        raise ValueError(f"not an EMSR activation code: {text[:24]!r}")
    return f"EMSR{int(match.group(1))}"


def codes_in(text: str) -> set[str]:
    """EMSR<n> (any case) in a text as written, with HTML entities and %-escapes decoded and tags removed (inline
    tags such as <b> joined, EMSR<b>858</b>; other tags a space)."""
    plain = urllib.parse.unquote(html.unescape(text))
    bare = re.sub(r"<[^>]+>", " ", INLINE_TAG.sub("", plain))
    return {f"EMSR{int(n)}" for form in {text, plain, bare} for n in NAMED.findall(form)}


def named(node: Any, key: str = "") -> set[str]:
    """Every activation code a payload names: EMSR<n> in any key or string value (codes_in) and the integer of an
    activation-code field (CODE_KEYS, letters only, any case)."""
    found = codes_in(key)
    if isinstance(node, Mapping):
        for k, v in node.items():
            found |= named(v, str(k))
        return found
    if isinstance(node, (list, tuple)):
        for v in node:
            found |= named(v, key)
        return found
    if isinstance(node, str):
        found |= codes_in(node)
    if not isinstance(node, bool) and re.sub(r"[^a-z]", "", key.lower()) in CODE_KEYS \
            and re.fullmatch(INTEGRAL, str(node)):
        found.add(f"EMSR{int(float(node))}")
    return found


def names_only(text: Any, code: str) -> bool:
    """Whether a link or file name names `code` and no other activation."""
    return named(str(text)) == {code}


# ------------------------------------------------------------------ deny-list and gate
def registered_sealed_codes() -> set[str]:
    """The registered sealed activations (Kuro Siwo TEST codes, GEOID held-out reserved) from the corpus readers'
    facts; empty when the readers are not importable (the freeze-derived deny-list still applies)."""
    try:
        from ..corpus.readers.base import SealedCodes
    except ImportError:                                           # pragma: no cover - readers always ship
        return set()
    sealed = SealedCodes.defaults()
    return set(sealed.kuro_test_codes) | set(sealed.geoid_reserved)


def _row_codes(row: Mapping) -> set[str]:
    out = set()
    if str(row.get("emsr") or "").strip():
        try:
            out.add(normalise_code(row["emsr"]))
        except ValueError:
            pass
    for key in ("event_id", "aoi", "native_id"):
        out |= codes_in(str(row.get(key) or ""))
    return out


def measure_sealed_codes(corpus_root: str | Path | None, freeze, cfg: Mapping | None = None) -> set[str]:
    """The EMSR codes of the mainline measurement seal (obsflood.measure.seal.denied_codes(corpus_root, freeze, cfg=):
    its record's tiles, the tiles its exclusion rule left out and the computed confirmation candidates, with or
    without a record) when that function exists; an empty set when it cannot be imported. Any other failure of the
    seal propagates (the deny-list fails closed)."""
    try:
        from ..measure.seal import denied_codes
    except (ImportError, AttributeError):
        return set()
    kwargs = {}
    if cfg is not None:                       # a seal module of another version may not take the config
        import inspect
        try:
            if "cfg" in inspect.signature(denied_codes).parameters:
                kwargs["cfg"] = cfg
        except (TypeError, ValueError):
            pass
    out = set()
    for raw in denied_codes(corpus_root, freeze, **kwargs) or ():
        try:
            out.add(normalise_code(raw))
        except ValueError:
            continue
    return out


def _freeze_corpus_root(freeze) -> Path | None:
    """The corpus root of a loaded freeze (<corpus_root>/frozen/<freeze_id>), None when it has no folder."""
    directory = getattr(freeze, "directory", None)
    try:
        return Path(directory).parents[1] if directory is not None else None
    except IndexError:
        return None


def deny_list(freeze, corpus_root: str | Path | None = None, *, measure: bool = True,
              cfg: Mapping | None = None) -> frozenset[str]:
    """Every EMSR code that appears in a cluster holding a T1/T2/QUARANTINE tile (any member, any column naming a
    code), plus the registered sealed codes and (measure) the codes of the measurement seal (measure_sealed_codes;
    corpus_root defaults to the freeze's own; `cfg`: its measure.seal, beside the seal defaults). measure=False:
    without the measurement seal's codes (its own, registered fetch: obsflood.measure.seal.fetch_measure_cems). Never
    printed."""
    sealed_clusters = {freeze.cluster_of[t] for t, role in freeze.roles.items() if role in SEALED_ROLES}
    codes = set(registered_sealed_codes())
    for row in freeze.manifest:
        tile = row["tile_id"]
        if freeze.roles.get(tile) in SEALED_ROLES or freeze.cluster_of.get(tile) in sealed_clusters:
            codes |= _row_codes(row)
    if measure:
        codes |= measure_sealed_codes(corpus_root if corpus_root is not None else _freeze_corpus_root(freeze),
                                      freeze, cfg)
    return frozenset(codes)


def measure_sealed_tiles(corpus_root: str | Path | None, freeze=None, cfg: Mapping | None = None) -> frozenset[str]:
    """Every tile the measurement seal protects: its scope record's tiles (obsflood.measure.seal.load_scope), those
    its exclusion rule left out (store.measure_left_out) and the computed confirmation candidates, with or without a
    record (store.protected_candidates of `freeze`, else the corpus's current frozen manifest, under the seal
    defaults and measure.seal of `cfg`); empty when the seal module cannot be imported; a malformed record, or a
    protected set that cannot be computed, raise: fail closed. Never printed."""
    if corpus_root is None:
        return frozenset()
    try:
        from ..measure.seal import load_scope
    except (ImportError, AttributeError):
        return frozenset()
    from ..store import _current_freeze, measure_left_out, protected_candidates
    scope = load_scope(corpus_root)
    freeze = freeze if freeze is not None else _current_freeze(corpus_root)
    out = protected_candidates(freeze, cfg)
    if scope is not None:
        out |= frozenset(scope.tiles) | measure_left_out(corpus_root, scope, freeze)
    return frozenset(out)


def _sealed_of(freeze, corpus_root: str | Path | None, exclude: Iterable[str] | None) -> frozenset[str]:
    if exclude is not None:
        return frozenset(str(t) for t in exclude)
    return measure_sealed_tiles(corpus_root if corpus_root is not None else _freeze_corpus_root(freeze), freeze)


def sealed_left_out(freeze, scope: str = "dev", roles: Sequence[str] = REQUEST_ROLES, *,
                    corpus_root: str | Path | None = None, exclude: Iterable[str] | None = None) -> int:
    """How many tiles of `roles` within `scope` request_codes leaves out for the measurement seal (a count only)."""
    sealed = _sealed_of(freeze, corpus_root, exclude)
    if not sealed:
        return 0
    return sum(1 for role in roles for tile in freeze.tiles(role, scope) if tile in sealed)


def request_codes(freeze, scope: str = "dev", roles: Sequence[str] = REQUEST_ROLES, *,
                  corpus_root: str | Path | None = None, exclude: Iterable[str] | None = None) -> dict[str, list[str]]:
    """{code: tiles}: the EMSR codes of tiles of `roles` (DEV, COMPARE) within `scope`, from the manifest's emsr
    column (codes on the deny-list included here; CodeGate refuses them). The tiles of the measurement seal's scope
    record (measure_sealed_tiles of corpus_root, default the freeze's own; or `exclude`) are left out entirely: they
    are in no tile set or parse window of a normal run (their CEMS comes only from the registered, isolated fetch of
    obsflood.measure.seal.fetch_measure_cems); a code found only on them is in no set either (sealed_left_out counts
    them)."""
    sealed = _sealed_of(freeze, corpus_root, exclude)
    out: dict[str, list[str]] = {}
    for role in roles:
        for tile in freeze.tiles(role, scope):
            if tile in sealed:
                continue
            raw = str(freeze.manifest_by_id[tile].get("emsr") or "").strip()
            if not raw:
                continue
            try:
                code = normalise_code(raw)
            except ValueError:
                continue
            out.setdefault(code, []).append(tile)
    return {k: sorted(v) for k, v in sorted(out.items(), key=lambda kv: int(kv[0][4:]))}


class CodeGate:
    """Decides every CEMS request and file access by activation code: allowed (DEV/COMPARE codes) and not denied.
    `check` runs before anything of the code is requested, opened or written."""

    def __init__(self, allowed: Iterable[str], denied: Iterable[str]):
        self.denied = frozenset(normalise_code(c) for c in denied)
        self.allowed = frozenset(normalise_code(c) for c in allowed) - self.denied

    def check(self, code: str) -> str:
        try:
            code = normalise_code(code)
        except ValueError as exc:
            raise SealedAccessError(f"refused: {exc}") from None
        if code in self.denied:
            raise SealedAccessError("refused: the activation belongs to a T1/QUARANTINE cluster (CEMS deny-list); "
                                    "nothing requested or opened")
        if code not in self.allowed:
            raise SealedAccessError(f"refused: {code} is not an activation of a DEV/COMPARE tile of the freeze")
        return code

    def screen(self, code: str, payload: Any, *, refuse_foreign: bool = True) -> tuple[Any, str]:
        """(the records of `code` in a response, status): None when it names a denied code, or (refuse_foreign)
        any other code; else {'count', 'results'} with the records naming `code` (and no other)."""
        found = named(payload) - {code}
        if found & self.denied:
            return None, "sealed code in response; nothing kept"
        if found and refuse_foreign:
            return None, f"foreign codes ({len(found)}); nothing kept"
        if isinstance(payload, Mapping) and isinstance(payload.get("results"), list):
            items = payload["results"]
        else:
            items = payload if isinstance(payload, list) else [payload] if isinstance(payload, Mapping) else []
        kept = [r for r in items if code in named(r) and not (named(r) - {code}) & self.denied
                and (not refuse_foreign or named(r) == {code})]
        return {"count": len(kept), "results": kept}, "found" if kept else "empty"


# ------------------------------------------------------------------ HTTP
@dataclass
class Response:
    url: str
    status: int
    headers: Mapping[str, str]
    body: bytes


class HttpError(Exception):
    """An HTTP error status (redirects refused by the code rule arrive as their 3xx status)."""

    def __init__(self, code: int, url: str, headers: Mapping | None = None, body: bytes = b""):
        super().__init__(f"HTTP {code}")
        self.code, self.url, self.headers, self.body = int(code), url, dict(headers or {}), body


def auth_headers() -> dict[str, str]:
    """Login headers from CEMS_AUTH ("Authorization: ..." / "Cookie: ..." lines); never printed or saved."""
    out = {}
    for line in os.environ.get(AUTH_ENV, "").splitlines():
        name, sep, value = line.partition(":")
        if sep and name.strip().lower() in ("authorization", "cookie") and value.strip():
            out[name.strip().title()] = value.strip()
    return out


def _authorise(req: urllib.request.Request) -> None:
    if urllib.parse.urlsplit(req.full_url).hostname in AUTH_HOSTS:
        for name, value in auth_headers().items():
            req.add_unredirected_header(name, value)


class _Stay(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to a URL naming the requested activation and no other."""

    def __init__(self, code: str):
        super().__init__()
        self.code = code

    def redirect_request(self, req, fp, status, msg, headers, newurl):
        if not names_only(newurl, self.code):
            return None
        new = super().redirect_request(req, fp, status, msg, headers, newurl)
        if new is not None:
            _authorise(new)
        return new


def _http_error(exc: urllib.error.HTTPError, url: str) -> HttpError:
    try:
        body = exc.read(65536)
    except Exception:  # noqa: BLE001 - an error without a body
        body = b""
    return HttpError(exc.code, url, dict(exc.headers.items()) if exc.headers else {}, body)


def urllib_opener(url: str, *, code: str, timeout: float, max_bytes: int | None = None) -> Response:
    """GET through the environment's proxy settings; redirects confined to `code`; at most max_bytes + 1 bytes."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    _authorise(req)
    try:
        with urllib.request.build_opener(_Stay(code)).open(req, timeout=timeout) as resp:
            body = resp.read() if max_bytes is None else resp.read(int(max_bytes) + 1)
            return Response(resp.geturl(), int(getattr(resp, "status", 200)), dict(resp.headers.items()), body)
    except urllib.error.HTTPError as exc:
        raise _http_error(exc, url) from None


@dataclass
class Stream:
    """An open download: final URL, HTTP status, headers and the body as an iterator of chunks."""
    url: str
    status: int
    headers: Mapping[str, str]
    chunks: Iterable[bytes]


@contextlib.contextmanager
def urllib_stream(url: str, *, code: str, timeout: float, offset: int = 0, max_bytes: int | None = None):
    """A streamed GET like urllib_opener, from byte `offset` (an HTTP Range request when > 0). Chunks arrive as the
    socket delivers them (at most NET_CHUNK), so a slow transfer still moves and a silent one times out."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if offset > 0:
        req.add_header("Range", f"bytes={int(offset)}-")
    _authorise(req)
    try:
        resp = urllib.request.build_opener(_Stay(code)).open(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise _http_error(exc, url) from None
    with resp:
        read = getattr(resp, "read1", resp.read)
        yield Stream(resp.geturl(), int(getattr(resp, "status", 200)), dict(resp.headers.items()),
                     iter(lambda: read(NET_CHUNK), b""))


def buffered_stream(opener: "Opener") -> Callable:
    """A streamer over an opener that returns whole bodies (an injected opener): no Range, the body in one chunk."""
    @contextlib.contextmanager
    def stream(url: str, *, code: str, timeout: float, offset: int = 0, max_bytes: int | None = None):
        resp = opener(url, code=code, timeout=timeout, max_bytes=max_bytes)
        yield Stream(resp.url, resp.status, resp.headers, iter([resp.body]))
    return stream


def proxy_text() -> str:
    """The proxies urllib takes from the environment, host and port only (never credentials)."""
    found, shown = urllib.request.getproxies(), []
    for scheme in ("https", "http"):
        value = str(found.get(scheme) or "")
        if value:
            parts = urllib.parse.urlsplit(value if "://" in value else f"http://{value}")
            try:
                port = parts.port
            except ValueError:
                port = None
            shown.append(f"{scheme} via {parts.hostname}" + (f":{port}" if port else ""))
    return "; ".join(shown) or "none (direct; HTTPS_PROXY / HTTP_PROXY set one)"


class _Stopped(Exception):
    """The run is ending (an interrupt or an error in the main loop): background downloads stop."""


Opener = Callable[..., Response]
# network failures worth a retry (never SealedAccessError, a PermissionError: refusals always propagate)
TRANSIENT = (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException)


def cems_settings(cfg: Mapping | None) -> dict:
    """labels.cems with defaults, validated."""
    out = dict(DEFAULTS)
    for key in DEFAULTS:
        value = get(cfg or {}, f"labels.cems.{key}", None)
        if value is not None:
            out[key] = value
    for key in ("max_delta_days", "near_days", "max_package_mb", "max_extract_gb", "backoff_s", "timeout_s",
                "pause_s", "stall_s", "stall_kb"):
        out[key] = float(out[key])
        if out[key] < 0:
            raise ConfigError(f"labels.cems.{key} must be >= 0")
    for key in ("max_packages", "legacy_follow", "retries", "workers"):
        out[key] = int(out[key])
        if out[key] < 0:
            raise ConfigError(f"labels.cems.{key} must be >= 0")
    if out["workers"] < 1:
        raise ConfigError("labels.cems.workers must be >= 1")
    if out["near_days"] < out["max_delta_days"]:
        raise ConfigError("labels.cems.near_days must be >= labels.cems.max_delta_days")
    if str(out["shapefile_reader"]) not in ("auto", "pyshp", "builtin"):
        raise ConfigError("labels.cems.shapefile_reader must be auto, pyshp or builtin")
    out["refuse_foreign"] = bool(out["refuse_foreign"])
    classes = out["exclude_classes"] or ()
    if isinstance(classes, str) or not all(isinstance(c, str) for c in classes):
        raise ConfigError("labels.cems.exclude_classes must be a list of strings")
    out["exclude_classes"] = tuple(classes)
    return out


class CemsClient:
    """Records, legacy pages and packages of allowed activations. Every method checks the code through the gate
    before any request; network errors retry with exponential backoff (settings retries, backoff_s)."""

    def __init__(self, root: str | Path, gate: CodeGate, settings: Mapping, *, opener: Opener | None = None,
                 sleep: Callable[[float], None] | None = None, streamer: Callable | None = None,
                 stop: threading.Event | None = None, transfers: "Transfers | None" = None):
        self.root = Path(root)
        self.gate = gate
        self.s = dict(settings)
        self.opener = opener or urllib_opener
        self.streamer = streamer or (urllib_stream if opener is None else buffered_stream(opener))
        self.stop = stop or threading.Event()
        self.sleep = sleep or self.stop.wait                 # a stop ends a backoff wait at once
        self.transfers = transfers

    def check_stop(self) -> None:
        if self.stop.is_set():
            raise _Stopped("the run is ending")

    def folder(self, code: str) -> Path:
        return self.root / self.gate.check(code)

    def get(self, url: str, code: str, *, max_bytes: int | None = None) -> Response:
        code = self.gate.check(code)
        if not names_only(url, code):
            raise SealedAccessError(f"refused: a URL that does not name {code} alone ({url[:120]})")
        attempts = int(self.s["retries"]) + 1
        for attempt in range(attempts):
            self.check_stop()
            try:
                return self.opener(url, code=code, timeout=float(self.s["timeout_s"]), max_bytes=max_bytes)
            except HttpError as exc:
                if exc.code < 500 and exc.code != 429 or attempt == attempts - 1:
                    raise
                reason = f"HTTP {exc.code}"
            except TRANSIENT as exc:
                if attempt == attempts - 1:
                    raise
                reason = type(exc).__name__
            wait = float(self.s["backoff_s"]) * (2 ** attempt)
            log.warning(f"{code}: {reason}; retry {attempt + 1}/{attempts - 1} in {wait:.0f}s")
            self.sleep(wait)
        raise RuntimeError("unreachable")                     # pragma: no cover

    # -------------------------------------------------------------- the activation record
    def record(self, code: str, *, refresh: bool = False) -> tuple[dict | None, str]:
        """(the kept record of `code`, status): a final saved record unless refresh; else the API, then (after
        HTTP 403/404/410 or an empty answer) the legacy portal. Saved under <root>/<code>/record.json."""
        code = self.gate.check(code)
        path = self.root / code / "record.json"
        saved = read_json_or(path) if path.is_file() else None
        if saved is not None and not refresh and _final(saved):
            if saved.get("_http_error"):
                return None, f"HTTP 404; {saved.get('legacy', '')}"
            kept, status = self.gate.screen(code, saved, refuse_foreign=self.s["refuse_foreign"])
            if kept is None:
                path.unlink(missing_ok=True)
                return None, status
            if not kept["results"]:
                return {**kept, "legacy": saved.get("legacy", "")}, f"empty; {saved.get('legacy', '')}"
            return kept, "found (saved)"

        def fallback(status: str) -> tuple[dict | None, str]:
            if isinstance(saved, Mapping) and saved.get("results"):
                kept, _ = self.gate.screen(code, saved, refuse_foreign=self.s["refuse_foreign"])
                if kept is not None and kept["results"]:
                    return kept, f"{status}; saved record used"
            return None, status

        refused = None
        try:
            resp = self.get(f"{self.s['api']}?code={urllib.parse.quote(code)}", code)
            payload = json.loads(resp.body.decode("utf-8"))
        except HttpError as exc:
            if exc.code not in LEGACY_AFTER:
                return fallback(f"FAIL HTTP {exc.code}")
            refused = exc.code
        except (ValueError, *TRANSIENT) as exc:
            return fallback(f"FAIL {type(exc).__name__}")
        if not refused:
            kept, status = self.gate.screen(code, payload, refuse_foreign=self.s["refuse_foreign"])
            if kept is None:
                path.unlink(missing_ok=True)
                return None, status
            if kept["results"]:
                write_json(path, kept)
                return kept, status
        api = "empty" if not refused else f"HTTP {refused}"
        try:
            record, legacy = self.legacy(code)
        except (HttpError, ValueError, *TRANSIENT) as exc:
            record, legacy = None, f"legacy: FAIL {type(exc).__name__}"
        if record is not None:
            kept, status = self.gate.screen(code, record, refuse_foreign=self.s["refuse_foreign"])
            if kept is None or not kept["results"]:
                path.unlink(missing_ok=True)
                return None, f"{api}; legacy: {status}"
            write_json(path, kept)
            return kept, f"{api}; found (legacy portal)"
        if "sealed" in legacy:
            path.unlink(missing_ok=True)
            return None, f"{api}; {legacy}"
        if "FAIL" in legacy or refused not in (None, 404):
            return fallback(f"{api}; {legacy}")
        if refused == 404:
            write_json(path, {"_http_error": 404, "legacy": legacy})
            return None, f"{api}; {legacy}"
        kept = {"count": 0, "results": [], "legacy": legacy}
        write_json(path, kept)
        return kept, f"{api}; {legacy}"

    def page_links(self, code: str, url: str) -> tuple[list[str] | None, str]:
        """(links naming `code` alone on one legacy portal page, status); None when the page fails or names a
        denied code. Links naming other activations (menus) are dropped unread whatever refuse_foreign says."""
        try:
            text = self.get(url, code).body.decode("utf-8", "replace")
        except HttpError as exc:
            return None, f"HTTP {exc.code}" if exc.code in (404, 410) else f"FAIL HTTP {exc.code}"
        except TRANSIENT as exc:
            return None, f"FAIL {type(exc).__name__}"
        found_codes = codes_in(text)
        if found_codes & self.gate.denied:
            return None, "sealed code in page; nothing kept"
        hrefs = ["".join(groups) for groups in HREF.findall(text)]
        hrefs += [u.rstrip(".,;:") for u in BARE_URL.findall(text.replace("\\/", "/"))]
        links = set()
        for h in hrefs:
            try:
                u = urllib.parse.urljoin(url, html.unescape(h.strip()))
            except ValueError:
                continue
            if u.startswith("http") and names_only(u, code):
                links.add(u)
        return sorted(links), f"{len(found_codes - {code})} other code(s) dropped unread"

    def legacy(self, code: str) -> tuple[dict | None, str]:
        """A record of `code` from the legacy portal: its activation page's links naming the code and, when they
        hold no vector zip, those of its product pages (component order, at most legacy_follow)."""
        code = self.gate.check(code)
        tried = []
        for page in LEGACY_PAGES:
            url = page.format(code=code)
            links, status = self.page_links(code, url)
            if links is None and "sealed" in status:
                return None, "legacy: sealed code in page; nothing kept"
            if links is None:
                tried.append(status)
                continue
            found, failed, unread, follow = set(links), [], 0, []
            if not any(is_zip(u) and is_vector(file_name(u)) for u in links):
                follow = sorted((u for u in links if LEGACY_COMPONENT in u), key=component_order)
                cap = int(self.s["legacy_follow"])
                unread = max(0, len(follow) - cap)
                for sub in follow[:cap]:
                    self.sleep(float(self.s["pause_s"]))
                    more, sub_status = self.page_links(code, sub)
                    if more is None and "sealed" in sub_status:
                        return None, "legacy: sealed code in page; nothing kept"
                    if more is None and sub_status.startswith("FAIL"):
                        failed.append(sub_status)
                    found |= set(more or ())
            if any(is_zip(u) for u in found):
                return {"count": 1, "results": [{"activationCode": code, "portal": "legacy", "page": url,
                                                 "links": sorted(found), "failed": len(failed),
                                                 "unread": unread}]}, "found (legacy portal)"
            tried.append(f"FAIL {len(failed)} product page(s)" if failed else f"no zip link ({len(found)} links)")
        return None, "legacy: " + "; ".join(tried)

    # -------------------------------------------------------------- packages
    def download(self, url: str, dest: Path, code: str) -> Path:
        """A package of `code` saved at dest (kept when there): at most max_package_mb, a zip (b'PK') only. Streamed
        into dest + '.part', renamed when complete; network errors, a stall and an early end retry with backoff and
        resume from the bytes already there. A refused body (not a zip, too large) leaves no file."""
        code = self.gate.check(code)
        if dest.is_file() and dest.stat().st_size > 0:
            return dest
        if not names_only(url, code):
            raise SealedAccessError(f"refused: a URL that does not name {code} alone ({url[:120]})")
        cap = int(float(self.s["max_package_mb"]) * 1e6)
        part = dest.with_name(dest.name + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        attempts = int(self.s["retries"]) + 1
        for attempt in range(attempts):
            self.check_stop()
            try:
                self._receive(url, part, code, cap)
                os.replace(part, dest)
                return dest
            except HttpError as exc:
                if 300 <= exc.code < 400:
                    raise ValueError(f"redirect to a link not naming {code} refused (HTTP {exc.code}); download the "
                                     f"package by hand into {self.root / code / 'manual'}") from None
                if exc.code == 416:                      # the kept part no longer fits the file: start again
                    part.unlink(missing_ok=True)
                elif exc.code < 500 and exc.code != 429:
                    raise
                if attempt == attempts - 1:
                    raise
                reason = f"HTTP {exc.code}"
            except TRANSIENT as exc:
                if attempt == attempts - 1:
                    raise
                reason = f"{type(exc).__name__}: {exc}"[:160]
            wait = float(self.s["backoff_s"]) * (2 ** attempt)
            kept = part.stat().st_size if part.is_file() else 0
            log.warning(f"{code}: {file_name(url)}: {reason}; retry {attempt + 1}/{attempts - 1} in {wait:.0f}s"
                        + (f" from {_mb(kept)}" if kept else ""))
            self.sleep(wait)
        raise RuntimeError("unreachable")                     # pragma: no cover

    def _receive(self, url: str, part: Path, code: str, cap: int) -> None:
        """One request of a download into `part` (appended to when the server honours the Range of its size)."""
        have = part.stat().st_size if part.is_file() else 0
        stall_s, stall_bytes = float(self.s["stall_s"]), float(self.s["stall_kb"]) * 1024
        refused = None
        with self.streamer(url, code=code, timeout=float(self.s["timeout_s"]), offset=have,
                           max_bytes=cap) as stream:
            headers = {str(k).lower(): str(v) for k, v in stream.headers.items()}
            start, total = content_range(headers.get("content-range", "")) if stream.status == 206 else (None, None)
            if have and stream.status == 206 and start == have:
                mode, head = "ab", b"PK"                      # the kept part was checked when its first bytes came
                total = total or (have + int(headers.get("content-length") or 0)) or None
            elif stream.status == 206:                        # a range we did not ask for: start again
                part.unlink(missing_ok=True)
                raise ConnectionError(f"unexpected partial answer ({headers.get('content-range', '-')})")
            else:
                have, mode, head = 0, "wb", b""
                total = int(headers.get("content-length") or 0) or None
            if total and total > cap:
                refused = f"package larger than {self.s['max_package_mb']:.0f} MB refused"
            else:
                key = self.transfers.start(code, have, total) if self.transfers else None
                try:
                    with open(part, mode) as out:
                        window, since = 0, time.monotonic()
                        for chunk in stream.chunks:
                            self.check_stop()
                            if not chunk:
                                continue
                            if len(head) < 2:
                                head = (head + chunk)[:2]
                                if not b"PK".startswith(head):
                                    break
                            if have + len(chunk) > cap:
                                refused = f"package larger than {self.s['max_package_mb']:.0f} MB refused"
                                break
                            out.write(chunk)
                            have += len(chunk)
                            if key is not None:
                                self.transfers.add(key, len(chunk))
                            window += len(chunk)
                            now = time.monotonic()
                            if stall_s and now - since >= stall_s:
                                if window < stall_bytes:
                                    raise TimeoutError(f"stalled: {window / 1024:.0f} KB in {now - since:.0f}s")
                                window, since = 0, now
                finally:
                    if key is not None:
                        self.transfers.finish(key)
                if refused is None and head != b"PK":
                    refused = (f"not a zip (content type {headers.get('content-type', '-')}, "
                               f"{headers.get('content-length', '?')} bytes): a terms or login page? download it by "
                               f"hand into {self.root / code / 'manual'}")
        if refused:
            part.unlink(missing_ok=True)
            raise ValueError(refused)
        if total and have < total:
            raise ConnectionError(f"transfer ended at {_mb(have)} of {_mb(total)}")


def content_range(value: str) -> tuple[int | None, int | None]:
    """(first byte, total size or None) of a Content-Range header 'bytes a-b/n' (None, None when unreadable)."""
    m = re.fullmatch(r"\s*bytes\s+(\d+)-\d+/(\d+|\*)\s*", value or "")
    if not m:
        return None, None
    return int(m.group(1)), (None if m.group(2) == "*" else int(m.group(2)))


def _mb(n: float) -> str:
    return f"{n / 1e6:.1f} MB"


class Transfers:
    """The downloads of one run on one byte bar (thread-safe): bytes received, rate and the packages open."""

    def __init__(self, bar=None):
        self.bar, self.lock, self.open, self.received, self.serial = bar, threading.Lock(), {}, 0, 0

    def start(self, code: str, have: int, total: int | None) -> int:
        with self.lock:
            self.serial += 1
            self.open[self.serial] = [code, have, total]
            self._show()
            return self.serial

    def add(self, key: int, n: int) -> None:
        with self.lock:
            self.open[key][1] += n
            self.received += n
            self._show(n)

    def finish(self, key: int) -> None:
        with self.lock:
            self.open.pop(key, None)
            self._show()

    def _show(self, n: int = 0) -> None:
        if self.bar is None:
            return
        shown = [f"{code} {done / 1e6:.0f}/{f'{total / 1e6:.0f}' if total else '?'}MB"
                 for code, done, total in self.open.values()]
        self.bar.set_postfix_str(" | ".join(shown) if shown else "idle", refresh=False)
        if n:
            self.bar.update(n)                              # redrawn at most every mininterval
        else:
            self.bar.refresh()

    def close(self) -> None:
        if self.bar is not None:
            self.bar.close()


class Prefetch:
    """Runs fn(code) for the codes in order on `workers` daemon threads, ahead of the loop that consumes them (an
    interrupt never waits for a download: the threads end with the process, .part files are resumed next run)."""

    def __init__(self, fn: Callable[[str], Any], codes: Sequence[str], workers: int):
        self.fn, self.lock = fn, threading.Lock()
        self.futures: dict[str, Future] = {c: Future() for c in codes}
        self.queue = collections.deque(codes)
        for i in range(min(max(1, int(workers)), len(codes))):
            threading.Thread(target=self._work, name=f"cems-fetch-{i}", daemon=True).start()

    def __contains__(self, code: str) -> bool:
        return code in self.futures

    def _work(self) -> None:
        while True:
            with self.lock:
                if not self.queue:
                    return
                code = self.queue.popleft()
            future = self.futures[code]
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(self.fn(code))
            except BaseException as exc:  # noqa: BLE001 - handed to the consumer
                future.set_exception(exc)

    def result(self, code: str) -> Any:
        return self.futures.pop(code).result()

    def cancel(self) -> None:
        with self.lock:
            self.queue.clear()
        for future in self.futures.values():
            future.cancel()


def _final(saved: Any) -> bool:
    """Whether a saved record is reused without a request (a kept record, or a definite empty / 404 answer)."""
    if not isinstance(saved, Mapping):
        return False
    if "_http_error" in saved:
        return saved["_http_error"] == 404 and "legacy" in saved
    if saved.get("results") == []:
        return "legacy" in saved
    return not any(isinstance(r, Mapping) and r.get("failed") for r in saved.get("results") or [])


def component_order(url: str) -> tuple:
    """Legacy product pages in reading order: delineation before grading, first-estimate and monitoring, vector
    before map, AOI by AOI."""
    name = urllib.parse.urlsplit(url).path.rstrip("/").split(LEGACY_COMPONENT.strip("/"))[-1].strip("/")
    m = AOI.search(name) or LEGACY_AOI.search(name)
    return ("MONIT" in name.upper(), not DELINEATION.search(name), not VECTOR_FILE.search(name),
            int(m.group(1)) if m else 999, name)


def _walk(node: Any, path: str = ""):
    if isinstance(node, Mapping):
        for k, v in node.items():
            yield from _walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v, f"{path}[]")
    else:
        yield path, node


def record_links(payload: Any, code: str) -> list[str]:
    """Download links (zip) naming `code` alone anywhere in a kept record."""
    links = sorted({v for _, v in _walk(payload) if isinstance(v, str) and v.startswith("http")
                    and names_only(v, code)})
    return [u for u in links if is_zip(u)]


def file_name(url: str) -> str:
    """The file a link downloads: its path's last name, or a query value naming a .zip."""
    parts = urllib.parse.urlsplit(url)
    name = Path(parts.path).name
    if name.lower().endswith(".zip"):
        return name
    return next((Path(v).name for vs in urllib.parse.parse_qs(parts.query).values() for v in vs
                 if v.lower().endswith(".zip")), name)


def is_zip(url: str) -> bool:
    return file_name(url).lower().endswith(".zip")


def is_map(name: str) -> bool:
    """A map package: a map marker (dpi, overview, _MAP) and no 'vector' or 'shp'."""
    return bool(MAP_FILE.search(name) and not VECTOR_FILE.search(name))


def is_vector(name: str) -> bool:
    """A vector package: 'vector' or 'shp', else a delineation or observed-event hint without a map marker."""
    return bool(VECTOR_FILE.search(name) or (VECTOR_HINT.search(name) and not MAP_FILE.search(name)))


def _groups(links: Sequence[str]) -> dict[str, list[tuple]]:
    """Package links by AOI group of the file name (map packages dropped), each group best first: a delineation
    product (not monitoring) before others, a vector package before a map one, then the lexicographically last
    name."""
    groups: dict[str, list] = collections.defaultdict(list)
    for url in links:
        name = file_name(url)
        if is_map(name):
            continue
        m = AOI.search(name) or LEGACY_AOI.search(name)
        rank = (0 if DELINEATION.search(name) and "MONIT" not in name.upper() else 1, 0 if is_vector(name) else 1)
        groups[f"AOI{int(m.group(1)):02d}" if m else name].append((rank, name, url))
    for items in groups.values():
        items.sort(key=lambda item: (item[1], item[2]), reverse=True)
        items.sort(key=lambda item: item[0])
    return groups


def choose(links: Sequence[str], limit: int) -> tuple[list[str], list[str]]:
    """(package links to download, AOI groups left out): the best package of each AOI group (_groups); delineation
    groups first, at most `limit` groups."""
    picks = sorted((items[0][0], aoi, items[0][2]) for aoi, items in _groups(links).items())
    return [u for *_, u in picks[:limit]], sorted(a for _, a, _ in picks[limit:])


def package_groups(links: Sequence[str], limit: int) -> tuple[list[list[str]], list[str], int]:
    """(per chosen AOI group its candidates, best first and at most FALLBACKS; AOI groups left out; whole-activation
    bundles skipped): as choose, but a bundle (<code>_products.zip, every AOI at once and often over the size cap)
    is a candidate only when the record links no per-AOI package."""
    groups = _groups(links)
    single = {aoi: items for aoi, items in groups.items() if not all(BUNDLE.search(n) for _, n, _ in items)}
    skipped = len(groups) - len(single) if single else 0
    picks = sorted((items[0][0], aoi, [u for _, _, u in items[:FALLBACKS]])
                   for aoi, items in (single or groups).items())
    return [c for *_, c in picks[:limit]], sorted(a for _, a, _ in picks[limit:]), skipped


def package_name(url: str) -> str:
    """A package's local file name: the URL's file name (unsafe characters replaced) and a short URL hash."""
    name = Path(re.sub(r"[^A-Za-z0-9_.-]", "_", file_name(url)) or "package.zip")
    tag = hashlib.sha256(url.encode("utf-8")).hexdigest()[:10]
    return f"{name.stem}_{tag}{name.suffix or '.zip'}"


def safe_extract(archive: Path, target: Path, max_bytes: float) -> Path:
    """Extract a zip into `target` through `<target>.part` (renamed on success). ValueError when a member leaves
    the folder or the members exceed max_bytes in all."""
    archive, target = Path(archive), Path(target)
    part = target.with_name(target.name + ".part")
    if part.exists():
        shutil.rmtree(part)
    with zipfile.ZipFile(archive) as z:
        members = z.infolist()
        total = sum(m.file_size for m in members)
        if total > max_bytes:
            raise ValueError(f"{archive.name}: {total / 1e9:.2f} GB uncompressed exceeds {max_bytes / 1e9:.2f} GB")
        part.mkdir(parents=True)
        root = part.resolve()
        for m in members:
            dest = (part / m.filename).resolve()
            if root != dest and root not in dest.parents:
                shutil.rmtree(part, ignore_errors=True)
                raise ValueError(f"{archive.name}: member {m.filename!r} leaves its folder; refused")
        z.extractall(part)
    if target.exists():
        shutil.rmtree(target)
    # Windows readers may hold a newly extracted directory briefly; use the same bounded
    # promotion retry as atomic file writes. A persistent denial still fails the package.
    _replace(part, target)
    return target


# ------------------------------------------------------------------ package screening (raw bytes, fail closed)
def raw_codes(stream) -> set[str]:
    """EMSR<n> in the bytes of a stream, read in chunks (a code cut by a chunk end is read whole in the next)."""
    found, tail = set(), b""
    while True:
        part = stream.read(CHUNK)
        data = tail + part
        for m in RAW_CODE.finditer(data):
            if part and m.end() == len(data):
                continue
            found.add(f"EMSR{int(m.group(1))}")
        if not part:
            return found
        tail = data[-64:]


def dbf_raw_codes(data: bytes) -> set[str]:
    """RAW_CODE in a dBASE table read field by field (fixed-width fields have no separator), deleted records
    included; a header that does not add up raises (fail closed)."""
    head_len, size, widths, count = _dbf_layout(data)
    if not RAW_CODE.search(data):                     # a code inside one field is a code in the whole file
        return set()
    cuts = [0, 1]
    for w in widths:
        cuts.append(cuts[-1] + w)
    parts = [data[:head_len]]
    for r in range(count):
        record = data[head_len + r * size: head_len + (r + 1) * size]
        parts += [record[a:b] for a, b in zip(cuts, cuts[1:])]
    parts.append(data[head_len + count * size:])
    return {f"EMSR{int(n)}" for part in parts for n in RAW_CODE.findall(part)}


def package_codes(folder: Path, code: str) -> set[str]:
    """Every activation code an extracted package names other than `code`: in a member path, the bytes of any file
    (a .dbf field by field), a dBASE field name or value or an activation-code field number, the text of a sidecar
    (UTF-8 or UTF-16, entities and %-escapes decoded) and the members of a zip inside it. Unreadable tables raise."""
    other: set[str] = set()
    for p in sorted(Path(folder).rglob("*")):
        other |= named(p.relative_to(folder).as_posix()) - {code}
        if not p.is_file():
            continue
        suffix = p.suffix.lower()
        if suffix == ".dbf":
            data = p.read_bytes()
            other |= dbf_raw_codes(data) - {code}
            fields, records = read_dbf(data, strict=False)
            other |= named(fields) - {code}
            keyed = [f for f in fields if re.sub(r"[^a-z]", "", f.lower()) in DBF_CODE_KEYS]
            for rec in records:
                values = [str(v) for v in rec.values()]
                if MAY_NAME.search("\0".join(values)):     # codes_in finds nothing in text without these
                    other |= named(values) - {code}
                for f in keyed:
                    if rec.get(f) is not None and re.fullmatch(INTEGRAL, str(rec[f])):
                        other.add(f"EMSR{int(float(rec[f]))}")
                other.discard(code)
        else:
            with open(p, "rb") as stream:
                other |= raw_codes(stream) - {code}
        if zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as inner:
                other |= named(inner.namelist()) - {code}
                for m in inner.infolist():
                    with inner.open(m) as stream:
                        other |= raw_codes(stream) - {code}
        if suffix in TEXT_SIDECARS and p.stat().st_size <= 50e6:
            data = p.read_bytes()
            text = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", errors="replace")
            other |= named(text) - {code}
            if suffix in (".json", ".geojson"):
                try:
                    other |= named(json.loads(text)) - {code}
                except ValueError:
                    pass
    return other


# ------------------------------------------------------------------ shapefiles (pyshp, or the built-in reader)
@dataclass
class Shape:
    """A shape as the parser uses it (pyshp's attribute names): shapeType, points, parts, bbox."""
    shapeType: int
    points: list
    parts: list
    bbox: tuple | None = None

    @property
    def __geo_interface__(self) -> dict:
        return polygon_geometry(self.points, self.parts)


@dataclass
class ShapeTable:
    """One layer: field names, records (dicts) and shapes (None for a table without geometry)."""
    fields: list[str]
    records: list[dict]
    shapes: list | None = None


def _dbf_layout(data: bytes) -> tuple[int, int, list[int], int]:
    if len(data) < 33:
        raise ValueError("dBASE table shorter than its header")
    count, head_len, size = struct.unpack("<4xIHH", data[:12])
    widths = []
    for at in range(32, head_len - 1, 32):
        if data[at] == 0x0D:
            break
        widths.append(data[at + 16])
    if 1 + sum(widths) != size:
        raise ValueError("dBASE field widths do not add up to its record length")
    if head_len + count * size > len(data):
        raise ValueError("dBASE header counts more records than the file holds")
    return head_len, size, widths, count


def _dbf_value(raw: bytes, kind: str, decimals: int, encoding: str) -> Any:
    if kind in ("N", "F"):
        text = raw.strip(b" \x00").decode("ascii", "replace")
        if not text or text.startswith("*"):
            return None
        try:
            return int(text) if decimals == 0 and "." not in text else float(text)
        except ValueError:
            try:
                return float(text)
            except ValueError:
                return None
    if kind == "D":
        text = raw.strip(b" \x00").decode("ascii", "replace")
        try:
            return date(int(text[:4]), int(text[4:6]), int(text[6:8])) if len(text) == 8 else None
        except ValueError:
            return None
    if kind == "L":
        value = raw[:1].upper()
        return True if value in (b"Y", b"T") else False if value in (b"N", b"F") else None
    return raw.decode(encoding, "replace").strip(" \x00")


def read_dbf(data: bytes, *, encoding: str = "utf-8", strict: bool = True) -> tuple[list[str], list[dict]]:
    """(field names, records) of a dBASE table. strict: a deleted record raises (the parser needs every record in
    file order); otherwise deleted records are returned too (screening)."""
    head_len, size, _, count = _dbf_layout(data)
    fields = []
    for at in range(32, head_len - 1, 32):
        if data[at] == 0x0D:
            break
        name = data[at:at + 11].split(b"\0", 1)[0].decode("ascii", "replace").strip()
        fields.append((name, chr(data[at + 11]).upper(), data[at + 16], data[at + 17]))
    records = []
    for r in range(count):
        rec = data[head_len + r * size: head_len + (r + 1) * size]
        if rec[:1] == b"*" and strict:
            raise ValueError("deleted dBASE records require explicit index-preserving recovery")
        pos, row = 1, {}
        for name, kind, length, decimals in fields:
            row[name] = _dbf_value(rec[pos:pos + length], kind, decimals, encoding)
            pos += length
        records.append(row)
    return [f[0] for f in fields], records


def read_shp(data: bytes) -> list[Shape]:
    """The shapes of a .shp file in record order (polygon types keep their rings; other types keep no points)."""
    if len(data) < 100 or struct.unpack(">i", data[:4])[0] != 9994:
        raise ValueError("not a shapefile (.shp header)")
    shapes, at = [], 100
    while at + 8 <= len(data):
        _, words = struct.unpack(">2i", data[at:at + 8])
        at += 8
        content = data[at:at + 2 * words]
        at += 2 * words
        if len(content) < 4:
            raise ValueError("truncated shapefile record")
        kind = struct.unpack("<i", content[:4])[0]
        if kind in (5, 15, 25) and len(content) >= 44:
            bbox = struct.unpack("<4d", content[4:36])
            n_parts, n_points = struct.unpack("<2i", content[36:44])
            parts = list(struct.unpack(f"<{n_parts}i", content[44:44 + 4 * n_parts]))
            start = 44 + 4 * n_parts
            if len(content) < start + 16 * n_points:
                raise ValueError("truncated polygon record")
            points = np.frombuffer(content, "<f8", count=2 * n_points, offset=start).reshape(-1, 2)
            shapes.append(Shape(kind, points, parts, bbox))
        else:
            shapes.append(Shape(kind, [], [], None))
    return shapes


def _signed_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _inside(point: Sequence[float], ring: np.ndarray) -> bool:
    """Even-odd ray test of a point against a ring (n x 2, the closing edge included)."""
    x, y = float(point[0]), float(point[1])
    x0, y0 = ring[:, 0], ring[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    crosses = (y0 > y) != (y1 > y)
    dy = np.where(y1 == y0, 1e-300, y1 - y0)
    return bool(np.count_nonzero(crosses & (x < (x1 - x0) * (y - y0) / dy + x0)) % 2)


def polygon_rings(points: Sequence, parts: Sequence[int]) -> list[list[np.ndarray]]:
    """Polygons (lists of rings, n x 2 arrays) of shapefile rings: clockwise rings are exteriors, counter-clockwise
    rings holes of the first polygon whose exterior contains them (an orphan hole becomes an exterior), as pyshp
    does; exteriors whose bbox misses a hole's first point are not tested."""
    pts = np.asarray(points, float).reshape(-1, 2) if len(points) else np.zeros((0, 2))
    bounds = list(parts) + [len(pts)]
    exteriors, holes = [], []
    for a, b in zip(bounds, bounds[1:]):
        if b - a >= 3:
            ring = pts[a:b]
            (exteriors if _signed_area(ring) < 0 else holes).append(ring)
    polygons = [[ring] for ring in exteriors]
    boxes = [(r[:, 0].min(), r[:, 1].min(), r[:, 0].max(), r[:, 1].max()) for r in exteriors]
    for hole in holes:
        x, y = hole[0]
        owner = next((poly for poly, (x0, y0, x1, y1) in zip(polygons, boxes)
                      if x0 <= x <= x1 and y0 <= y <= y1 and _inside((x, y), poly[0])), None)
        if owner is None:
            polygons.append([hole])
            boxes.append((hole[:, 0].min(), hole[:, 1].min(), hole[:, 0].max(), hole[:, 1].max()))
        else:
            owner.append(hole)
    return polygons


def polygon_geometry(points: Sequence, parts: Sequence[int]) -> dict:
    """GeoJSON (Polygon or MultiPolygon) of shapefile rings (polygon_rings)."""
    coords = [[ring.tolist() for ring in poly] for poly in polygon_rings(points, parts)]
    if len(coords) == 1:
        return {"type": "Polygon", "coordinates": coords[0]}
    return {"type": "MultiPolygon", "coordinates": coords}


def points_bbox(points: Sequence) -> tuple[float, float, float, float] | None:
    """The bbox of a shape's points (None when it has none or a coordinate is not finite)."""
    pts = np.asarray(points, float)
    if pts.ndim != 2 or not len(pts) or not np.isfinite(pts[:, :2]).all():
        return None
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def shape_geometry(shape) -> tuple[dict, tuple[float, float, float, float] | None, int]:
    """(GeoJSON geometry with list coordinates, its bbox, vertex count) of a polygon shape (the built-in reader's or
    pyshp's), converted ring by ring with numpy. ValueError when a coordinate is not finite."""
    if isinstance(shape, Shape):
        polys = polygon_rings(shape.points, shape.parts)
        kind = "Polygon" if len(polys) == 1 else "MultiPolygon"
    else:
        geo = shape.__geo_interface__
        kind = geo.get("type")
        if kind not in ("Polygon", "MultiPolygon"):
            geometry = _json(geo)
            return geometry, _bbox(geometry), 0
        polys = [geo["coordinates"]] if kind == "Polygon" else geo["coordinates"]
    lo, hi, count, coords = [math.inf, math.inf], [-math.inf, -math.inf], 0, []
    for poly in polys:
        rings = []
        for ring in poly:
            arr = np.asarray(ring, float)
            if arr.ndim != 2 or arr.shape[1] < 2:
                rings.append(_json(ring))
                continue
            if not np.isfinite(arr).all():
                raise ValueError("a polygon coordinate is not finite")
            if len(arr):
                lo = [min(lo[0], float(arr[:, 0].min())), min(lo[1], float(arr[:, 1].min()))]
                hi = [max(hi[0], float(arr[:, 0].max())), max(hi[1], float(arr[:, 1].max()))]
            count += len(arr)
            rings.append(arr.tolist())
        coords.append(rings)
    geometry = {"type": kind, "coordinates": coords[0] if kind == "Polygon" else coords}
    return geometry, ((lo[0], lo[1], hi[0], hi[1]) if count else None), count


def tile_window(grids: Sequence[Grid]) -> Callable[[str, Sequence[float]], bool]:
    """Whether a bbox (in `crs`) meets one of the grids: the test the rasteriser applies to each tile (grid bounds
    projected into the item CRS), so polygons it drops are never burnt onto these tiles."""
    cache: dict[str, np.ndarray] = {}

    def meets(crs: str, bbox: Sequence[float]) -> bool:
        if crs not in cache:
            boxes = []
            for grid in grids:
                try:
                    boxes.append(transform_bounds(grid.crs, crs, grid.bounds))
                except Exception as exc:  # noqa: BLE001 - a grid that does not project meets nothing (as _on_grid)
                    raise_if_environment(exc, "CEMS CRS check")
            cache[crs] = np.asarray(boxes, float).reshape(-1, 4)
        b = cache[crs]
        return bool(np.any(~((bbox[0] > b[:, 2]) | (bbox[2] < b[:, 0]) | (bbox[1] > b[:, 3]) | (bbox[3] < b[:, 1]))))
    return meets


def shapefile_reader(kind: str = "auto") -> Callable[[Mapping[str, bytes]], ShapeTable]:
    """A function reading {'dbf': bytes, 'shp': bytes, 'shx': bytes} into a ShapeTable: pyshp (lazy import) when
    kind is 'pyshp' or ('auto' and pyshp is installed), else the built-in reader."""
    if kind in ("auto", "pyshp"):
        try:
            import shapefile  # noqa: F401 - pyshp, requirements-fetch.txt
        except ImportError:
            if kind == "pyshp":
                raise ImportError("labels.cems.shapefile_reader=pyshp needs pyshp (pip install pyshp)") from None
        else:
            return _read_pyshp
    return _read_builtin


def _read_builtin(handles: Mapping[str, bytes]) -> ShapeTable:
    fields, records = read_dbf(handles["dbf"])
    shapes = read_shp(handles["shp"]) if "shp" in handles else None
    return ShapeTable(fields, records, shapes)


def _read_pyshp(handles: Mapping[str, bytes]) -> ShapeTable:
    import shapefile
    streams = {ext: io.BytesIO(data) for ext, data in handles.items() if ext in ("dbf", "shp", "shx")}
    try:
        reader = shapefile.Reader(**streams, encoding="utf-8", encodingErrors="replace")
    except TypeError:                                           # an older pyshp without encodingErrors
        reader = shapefile.Reader(**streams)
    try:
        rows = [r.as_dict() for r in reader.iterRecords()]
        if len(rows) != reader.numRecords:
            raise ValueError("deleted dBASE records require explicit index-preserving recovery")
        fields = [f[0] for f in reader.fields[1:]]
        shapes = list(reader.iterShapes()) if "shp" in streams else None
        return ShapeTable(fields, rows, shapes)
    finally:
        reader.close()
        for stream in streams.values():
            stream.close()


# ------------------------------------------------------------------ sensor classes (TRACE ledger/sensors.py)
SENSOR_CLASSES = ("s1", "sar_other", "optical", "unknown")
SAR_OTHER = ("cosmo", "csk", "radarsat", "rcm", "terrasar", "tsx", "paz", "iceye", "capella", "alos", "saocom")
OPTICAL = ("landsat", "spot", "pleiades", "worldview", "geoeye", "planet", "superview", "kompsat", "gaofen", "deimos",
           "kazeosat", "vision")
PREFIX_MIN = 5
PRECEDENCE = ("optical", "sar_other", "s1")
SAR_MEMBERS = re.compile(r"(?<![a-z0-9])(?:gaofen ?3|kompsat ?[56])(?![a-z0-9])")
_SENTINEL = {"s1": re.compile(r"(?<![a-z0-9])(?:sentinel ?1[a-d]?|s1[a-d]?)(?![a-z0-9])"),
             "optical": re.compile(r"(?<![a-z0-9])(?:sentinel ?2[a-d]?|s2[a-d]?)(?![a-z0-9])")}


def fold(name: Any) -> str:
    """Lower-case ASCII with every run of other characters as one space ('Pléiades' -> 'pleiades')."""
    text = unicodedata.normalize("NFKD", str(name if name is not None else ""))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return " ".join(t for t in re.split(r"[^a-z0-9]+", text) if t)


def _brand(tokens: list[str], brand: str) -> bool:
    if len(brand) >= PREFIX_MIN:
        return any(t.startswith(brand) for t in tokens)
    return any(re.match(r"[a-z]*", t).group(0) == brand for t in tokens)


def sensor_classes_of(name: Any) -> set[str]:
    """Every sensor class a source name names (empty: none)."""
    text = fold(name)
    found = {cls for cls, pattern in _SENTINEL.items() if pattern.search(text)}
    if SAR_MEMBERS.search(text):
        found.add("sar_other")
        text = SAR_MEMBERS.sub(" ", text)
    tokens = text.split()
    if any(_brand(tokens, b) for b in SAR_OTHER):
        found.add("sar_other")
    if any(_brand(tokens, b) for b in OPTICAL):
        found.add("optical")
    return found


def sensor_class(name: Any) -> str:
    """s1 | sar_other | optical | unknown of a source name; several classes take the first of optical, sar_other,
    s1 (any optical or other-SAR contribution is something the S1 input did not observe)."""
    found = sensor_classes_of(name)
    return next((c for c in PRECEDENCE if c in found), "unknown")


# ------------------------------------------------------------------ strict parser (TRACE oa/sources.py)
SCHEMA = "obsflood-cems-sources"
SOURCE_ID_FIELDS = ("src_id", "source_id", "sourceid", "srcid", "id", "obj_id", "objectid", "fid")
POLYGON_KEYS = ("dmg_src_id", "org_src_id", "or_src_id")
CLASS_FIELDS = ("notation", "interpret", "obj_type", "event_type", "obj_desc", "type", "class", "name")
LAYER = re.compile(
    r"(?:observed[_-]?event(?:[_-]?[alp])?|crisis[_-]?information(?:[_-]?poly)?|"
    r"image[_-]?footprint(?:[_-]?[alp])?|area[_-]?of[_-]?interest(?:[_-]?[alp])?|"
    r"hydrograph(?:y|ic)?(?:[_-]?[alp])?|sources?)(?=$|[_.-])", re.I)
PRE_PHASE = re.compile(r"\bpre(?:[-_ ]?event)?\b|reference", re.I)
POST_PHASE = re.compile(r"\bpost(?:[-_ ]?event)?\b", re.I)
_MISSING = {"", "none", "null", "nan", "nat", "n/a", "unknown"}
TEXT_CODE = re.compile(r"(?<![A-Za-z0-9])EMSR0*(\d+)(?!\d)", re.I)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    return str(value).strip()


def _present(value: Any) -> bool:
    return _text(value).lower() not in _MISSING


def _json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json(v) for v in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value


def _lower(fields: Mapping) -> dict:
    return {str(k).strip().lower(): v for k, v in fields.items()}


def _first(fields: Mapping, names: Sequence[str]) -> Any:
    return next((fields[k] for k in names if k in fields and _present(fields[k])), None)


def _ids(value: Any) -> tuple[list[str], bool]:
    """IDs and a malformed flag; a malformed token is never silently dropped."""
    if not _present(value):
        return [], False
    if isinstance(value, (bool, np.bool_)):
        return [], True
    if isinstance(value, numbers.Real):
        if math.isfinite(value) and value >= 0 and float(value).is_integer():
            return [str(int(value))], False
        return [], True
    if isinstance(value, (list, tuple)):
        pieces = [_ids(v) for v in value]
        return sorted({i for ids, _ in pieces for i in ids}), any(bad for _, bad in pieces)
    ids, malformed = [], False
    for token in re.split(r"[;,|/\s]+", _text(value)):
        if re.fullmatch(r"\d+(?:\.0+)?", token):
            ids.append(str(int(token.split(".")[0])))
        elif re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]*", token) and token.lower() not in _MISSING:
            ids.append(token)
        else:
            malformed = True
    return sorted(set(ids)), malformed


def time_evidence(day: Any, clock: Any = None) -> dict:
    """{'value', 'precision' (seconds | minutes | date | unknown), 'timezone_evidence', 'reason'}: a UTC instant only
    when a clock is written; a midnight date field without a clock is a date; DD/MM/YYYY is the CEMS convention;
    naive clocks are assumed UTC (recorded); a bad clock keeps the date."""
    unknown = {"value": None, "precision": "unknown", "timezone_evidence": None}
    if not _present(day):
        return {**unknown, "reason": "missing_date"}
    text = _text(day)
    try:
        european = re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})(.*)", text)
        if european:
            dd, mm, yyyy, tail = european.groups()
            text = date(int(yyyy), int(mm), int(dd)).isoformat() + tail
        if re.fullmatch(r"\d{8}", text):
            text = datetime.strptime(text, "%Y%m%d").date().isoformat()
        if re.fullmatch(r"\d{8}T\d{6}Z?", text):
            text = datetime.strptime(text.rstrip("Z"), "%Y%m%dT%H%M%S").isoformat() + ("Z" if text.endswith("Z") else "")
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        written_day = parsed.date()
        if _present(clock):
            raw_clock = re.sub(r"\s*(UTC|GMT)$", "+00:00", _text(clock), flags=re.I).removeprefix("T")
        elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", text) or parsed.time() == dtime(0):
            return {"value": written_day.isoformat(), "precision": "date", "timezone_evidence": None,
                    "reason": "date_only"}
        else:
            raw_clock = re.split(r"[T ]", text, maxsplit=1)[1]
        parts = re.fullmatch(r"(\d{2}):(\d{2})(?::(\d{2})(\.\d{1,9})?)?(Z|[+-]\d{2}:?\d{2})?", raw_clock)
        if not parts:
            raise ValueError("clock lacks an explicit supported precision")
        _, _, ss, fraction, zone = parts.groups()
        if zone and zone != "Z":
            offset = zone.replace(":", "")
            if int(offset[1:3]) > 23 or int(offset[3:5]) > 59:
                raise ValueError("invalid timezone offset")
        explicit = zone is not None
        parsed = datetime.combine(written_day, dtime.fromisoformat(raw_clock.replace("Z", "+00:00")))
        if not explicit:
            parsed = parsed.replace(tzinfo=timezone.utc)
        utc = parsed.astimezone(timezone.utc)
        precision = "seconds" if ss is not None else "minutes"
        value = (utc.replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%S") + (fraction or "") + "Z"
                 if precision == "seconds" else utc.isoformat(timespec="minutes").replace("+00:00", "Z"))
        return {"value": value, "precision": precision,
                "timezone_evidence": "explicit" if explicit else "assumed_utc", "reason": "parsed"}
    except (ValueError, TypeError, OverflowError, IndexError):
        try:
            known_day = date.fromisoformat(text[:10]).isoformat()
        except ValueError:
            return {**unknown, "reason": "invalid_date_or_time"}
        return {"value": known_day, "precision": "date", "timezone_evidence": None, "reason": "invalid_clock"}


def _platform(value: Any) -> str | None:
    folded = re.sub(r"[^a-z0-9]", "", _text(value).lower())
    match = re.fullmatch(r"(?:sentinel|s)([12][a-d])", folded)
    if match:
        return "s" + match.group(1)
    if folded in {"s1", "s2", "sentinel1", "sentinel2", "sar", "optical", "unknown", ""}:
        return None                                             # a sensor family is not one spacecraft
    return folded


@dataclass(frozen=True)
class SourceRecord:
    activation: str
    product_id: str
    version: str | None
    source_id: str | None
    table: str
    row: int
    name: str | None
    sensor_class: str
    platform: str | None
    time: dict
    phase: str | None
    acquisition_id: str | None
    orbit: str | None
    orbit_direction: str | None
    raw_fields: dict
    issues: tuple[str, ...] = ()

    @property
    def identity(self) -> str:
        """Equal duplicated rows merge; different ids, tables, revisions or evidence do not."""
        body = self.as_dict(include_identity=False)
        for key in ("row", "raw_fields", "issues", "dependency_keys"):
            body.pop(key, None)
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def as_dict(self, *, include_identity: bool = True) -> dict:
        out = _json(asdict(self))
        out["dependency_keys"] = [f"activation:{self.activation}", f"product:{self.activation}/{self.product_id}"]
        if self.acquisition_id:
            out["dependency_keys"].append(f"acquisition:{self.acquisition_id}")
        if include_identity:
            out["identity"] = self.identity
        return out


def _time_interval(record: Any):
    stamp = record.time if isinstance(record, SourceRecord) else record.get("time", {})
    value, precision = stamp.get("value"), stamp.get("precision")
    if not value or precision not in {"date", "minutes", "seconds"}:
        return None
    try:
        start = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        width = timedelta(days=1) if precision == "date" else timedelta(minutes=1) if precision == "minutes" \
            else timedelta(0)
        return start, start + width
    except (ValueError, TypeError):
        return None


def _chronology_pairs(records: Sequence[SourceRecord]) -> list[tuple[int, int]]:
    pairs = []
    for i, pre in enumerate(records):
        if not PRE_PHASE.search(pre.phase or ""):
            continue
        a = _time_interval(pre)
        for j, post in enumerate(records):
            if ((pre.activation, pre.product_id, pre.version) != (post.activation, post.product_id, post.version)
                    or not POST_PHASE.search(post.phase or "")):
                continue
            b = _time_interval(post)
            if a and b and (a[0] > b[1] or (a[0] == b[1] and b[0] != b[1])):
                pairs.append((i, j))
    return pairs


def _flag_chronology(records: list[SourceRecord]) -> list[SourceRecord]:
    conflicted = {i for pair in _chronology_pairs(records) for i in pair}
    return [replace(r, issues=(*r.issues, "pre_event_after_post_event"))
            if i in conflicted and "pre_event_after_post_event" not in r.issues else r
            for i, r in enumerate(records)]


def source_records(rows: Iterable[Mapping], *, activation: str, product_id: str, version: str | None = None,
                   table: str = "source") -> list[SourceRecord]:
    """Normalised source-table rows (no id guessing, no cross-product join)."""
    records = []
    for number, raw in enumerate(rows, 1):
        f = _lower(raw)
        ids, bad = _ids(_first(f, SOURCE_ID_FIELDS))
        issues = ["invalid_or_multiple_source_id"] if bad or len(ids) > 1 else []
        name = _text(_first(f, ("source_nam", "source_name", "sensor", "platform", "satellite"))) or None
        records.append(SourceRecord(
            activation=activation, product_id=product_id, version=version,
            source_id=ids[0] if len(ids) == 1 and not bad else None, table=table, row=number, name=name,
            sensor_class=sensor_class(name),
            platform=_platform(_first(f, ("platform", "satellite", "spacecraft", "source_nam", "source_name"))),
            time=time_evidence(_first(f, ("src_date", "source_date", "acq_date", "datetime", "date")),
                               _first(f, ("source_tm", "src_time", "source_time", "acq_time"))),
            phase=_text(_first(f, ("eventphase", "event_phase", "phase"))) or None,
            acquisition_id=_text(_first(f, ("granule_id", "scene_id", "image_id", "acquisition_id"))) or None,
            orbit=_text(_first(f, ("relative_orbit", "rel_orbit", "orbit_no", "orbit"))) or None,
            orbit_direction=_text(_first(f, ("orbit_direction", "orbit_dir", "pass"))).lower() or None,
            raw_fields=_json(raw), issues=tuple(issues)))
    return _flag_chronology(records)


@dataclass(frozen=True)
class PolygonSource:
    source_status: str
    source_reason: str
    source_links: dict
    candidate_sources: tuple
    resolved_source: dict | None

    def as_dict(self) -> dict:
        out = _json(asdict(self))
        out["source_id"] = self.resolved_source.get("source_id") if self.resolved_source else None
        out["source_time"] = self.resolved_source.get("time") if self.resolved_source else None
        return out


def join_polygon_source(fields: Mapping, sources: Sequence[SourceRecord | Mapping], *, activation: str,
                        product_id: str, version: str | None = None) -> PolygonSource:
    """Resolve a polygon's explicit source keys within its product and revision; no precedence fallback."""
    f = _lower(fields)
    links = {k: _json(f[k]) for k in POLYGON_KEYS if k in f and _present(f[k])}
    parsed = [_ids(v) for v in links.values()]
    ids = {i for items, _ in parsed for i in items}
    scoped = [s.as_dict() if isinstance(s, SourceRecord) else dict(s) for s in sources]
    scoped = [s for s in scoped if (s["activation"], s["product_id"], s.get("version")) ==
              (activation, product_id, version)]
    candidates = [s for s in scoped if s.get("source_id") in ids]

    def result(status: str, reason: str, source: dict | None = None) -> PolygonSource:
        return PolygonSource(status, reason, links, tuple(candidates), source)

    if not links:
        return result("unknown", "missing_polygon_source_link")
    if any(bad for _, bad in parsed) or not ids:
        return result("unknown", "invalid_polygon_source_link")
    if ids - {s.get("source_id") for s in candidates}:
        return result("unknown", "source_id_not_found_in_product_version")
    if any(s.get("issues") for s in candidates):
        return result("unknown", "invalid_source_record")
    for source_id in ids:
        if len({s["identity"] for s in candidates if s["source_id"] == source_id}) > 1:
            return result("ambiguous", "conflicting_duplicate_source_id")
    current = [s for s in candidates if not PRE_PHASE.search(s.get("phase") or "")]
    unique = {s["identity"]: s for s in current}
    if not unique:
        return result("unknown", "only_reference_or_pre_event_sources")
    if len(unique) != 1:
        return result("ambiguous", "multiple_post_event_sources")
    return result("resolved", "explicit_product_source_link", next(iter(unique.values())))


def layer_scope(path: Path, base: Path) -> tuple[str, str, str | None] | None:
    """(kind, product, revision) of a layer file: kind observed | hydro | aoi | footprint | source; product = folder +
    stem prefix (+ suffix), lower case; revision (v|r)<n> when the name carries one."""
    match = LAYER.search(path.stem)
    if not match:
        return None
    token = re.sub(r"[^a-z]", "", match.group().lower())
    kind = ("observed" if token.startswith(("observed", "crisis")) else "source" if token.startswith("source")
            else "aoi" if token.startswith("area") else "footprint" if token.startswith("image") else "hydro")
    prefix, suffix = path.stem[:match.start()].rstrip("_.-"), path.stem[match.end():].strip("_.-")
    product = (path.parent.relative_to(base) / (prefix + ("." + suffix if suffix else ""))).as_posix().lower()
    rev = re.search(r"(?:^|[_\-.])((?:v|r)\d+(?:[._]\d+)*)(?:$|[_\-.])", path.stem, re.I)
    return kind, product, rev.group(1).lower() if rev else None


def _foreign(value: Any, activation: str, denied: Iterable[str] | None = None) -> None:
    """ValueError when a path or row text names an activation other than `activation` (denied=None), or a denied
    one (denied given: the lenient mode of labels.cems.refuse_foreign false). Counts only."""
    found = {f"EMSR{int(n)}" for n in TEXT_CODE.findall(json.dumps(_json(value), ensure_ascii=False))} - {activation}
    bad = found if denied is None else found & set(denied)
    if bad:
        raise ValueError(f"package names {len(bad)} other activation code(s); refused")


def _bbox(geometry: Mapping) -> tuple[float, float, float, float] | None:
    coords = []

    def walk(node):
        if isinstance(node, (list, tuple)) and node and isinstance(node[0], numbers.Real):
            coords.append(node[:2])
        elif isinstance(node, (list, tuple)):
            for item in node:
                walk(item)
    walk(geometry.get("coordinates", []))
    if not coords:
        return None
    arr = np.asarray(coords, float)
    return float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 0].max()), float(arr[:, 1].max())


def read_package(path: str | Path, *, activation: str, allowed: Iterable[str], denied: Iterable[str] = (),
                 table_reader: Callable[[Mapping[str, bytes]], ShapeTable] | None = None,
                 refuse_foreign: bool = True, window: Callable[[str, Sequence[float]], bool] | None = None) -> dict:
    """Parse one extracted package folder: polygons (observed event, with their joined source), domains (AOI,
    footprint, hydrography), source records and an audit. The allow/deny check precedes any file access; paths and
    rows naming another activation (refuse_foreign) or a denied one are refused; symlinks leaving the folder are
    refused. window(crs, bbox) (tile_window): polygons of a known CRS whose bbox it rejects are counted
    (audit 'outside_window') and not kept."""
    activation = normalise_code(activation)
    denied = {normalise_code(c) for c in denied}
    if activation in denied or activation not in {normalise_code(c) for c in allowed}:
        raise SealedAccessError("refused: not an allowed development activation (CEMS deny-list); nothing opened")
    lenient = None if refuse_foreign else denied
    base = Path(path).resolve()
    if not base.is_dir():
        raise ValueError(f"{path}: an extracted package must be a directory")
    files = sorted(p for p in base.rglob("*") if p.is_file())
    for file in files:
        _foreign(file.relative_to(base).as_posix(), activation, lenient)
        if not file.resolve().is_relative_to(base):
            raise ValueError("a package symlink leaves its directory; refused")
    reader = table_reader or shapefile_reader("auto")
    hashes: dict[str, str] = {}
    tables: list[SourceRecord] = []
    layers, issues = [], []
    outside, vertices = 0, 0
    by_stem: dict[str, dict[str, Path]] = {}
    for file in files:
        by_stem.setdefault(str(file.with_suffix("")).lower(), {})[file.suffix.lower()] = file

    def read_bytes(file: Path) -> bytes:
        data = file.read_bytes()
        hashes[file.relative_to(base).as_posix()] = hashlib.sha256(data).hexdigest()
        return data

    for parts in by_stem.values():
        dbf = parts.get(".dbf")
        scope = layer_scope(dbf, base) if dbf else None
        if scope is None:
            continue
        kind, product, version = scope
        if kind != "source" and ".shp" not in parts:
            continue
        handles = {ext[1:]: read_bytes(parts[ext]) for ext in (".dbf", ".shp", ".shx")
                   if ext in parts and (kind != "source" or ext == ".dbf")}
        table = reader(handles)
        rows = list(table.records)
        _foreign(rows, activation, lenient)
        name = dbf.relative_to(base).as_posix()
        if kind == "source":
            tables.extend(source_records(rows, activation=activation, product_id=product, version=version,
                                         table=name))
            continue
        crs = None
        if ".prj" in parts:
            raw_prj = read_bytes(parts[".prj"]).decode("utf-8", "replace")
            try:
                from rasterio.crs import CRS
                crs = CRS.from_wkt(raw_prj).to_string()
            except Exception as exc:  # noqa: BLE001 - any unreadable projection is an issue, never a guess
                raise_if_environment(exc, f"CEMS {name}")        # unless rasterio itself cannot load
                issues.append({"layer": name, "issue": "invalid_crs"})
        else:
            issues.append({"layer": name, "issue": "missing_crs"})
        shapes = list(table.shapes or [])
        if len(shapes) != len(rows):
            raise ValueError(f"{name}: polygon geometry and dBASE record counts differ")
        for index, (fields, shape) in enumerate(zip(rows, shapes), 1):
            if shape is None or shape.shapeType not in (5, 15, 25) or not len(shape.points):
                continue
            if window is not None and crs:
                box = points_bbox(shape.points)
                if box is not None and not window(crs, box):
                    outside += 1
                    continue
            low = _lower(fields)
            class_field = next((k for k in CLASS_FIELDS if _present(low.get(k))), None)
            try:
                geometry, box, count = shape_geometry(shape)
            except ValueError as exc:
                raise ValueError(f"{name} record {index}: {exc}") from None
            vertices += count
            layers.append({"polygon_id": f"{name}:{index}", "activation": activation, "product_id": product,
                           "version": version, "layer_kind": kind, "geometry": geometry, "bbox": box,
                           "crs": crs, "fields": _json(fields), "class_field": class_field,
                           "class_value": _text(low[class_field]) if class_field else None,
                           "validity": "polygon_footprint_only" if kind == "observed" else "domain_geometry_only"})
    inline_tables = set()
    for polygon in layers:
        f = _lower(polygon["fields"])
        if (polygon["layer_kind"] == "observed" and not any(_present(f.get(k)) for k in POLYGON_KEYS)
                and _present(f.get("source_nam")) and _present(f.get("src_date"))):
            inline_tables.add(polygon["polygon_id"])
            tables.extend(source_records([f], activation=activation, product_id=polygon["product_id"],
                                         version=polygon["version"], table=polygon["polygon_id"]))
    tables = _flag_chronology(tables)
    inline_sources = {r.table: r for r in tables if r.table in inline_tables}
    polygons, domains = [], []
    for polygon in layers:
        if polygon["layer_kind"] != "observed":
            domains.append(polygon)
            continue
        joined = join_polygon_source(polygon["fields"], tables, activation=activation,
                                     product_id=polygon["product_id"], version=polygon["version"])
        if joined.source_reason == "missing_polygon_source_link" and polygon["polygon_id"] in inline_sources:
            inline = inline_sources[polygon["polygon_id"]]
            if inline.issues:
                joined = PolygonSource("unknown", "invalid_source_record", {}, (inline.as_dict(),), None)
            elif PRE_PHASE.search(inline.phase or ""):
                joined = PolygonSource("unknown", "only_reference_or_pre_event_sources", {}, (inline.as_dict(),),
                                       None)
            else:
                joined = PolygonSource("resolved", "explicit_inline_polygon_source", {}, (inline.as_dict(),),
                                       inline.as_dict())
        polygons.append({**polygon, **joined.as_dict()})
    statuses = {s: sum(p["source_status"] == s for p in polygons) for s in ("resolved", "unknown", "ambiguous")}
    chronology = [{"issue": "pre_event_after_post_event", "pre_source": tables[i].as_dict(),
                   "post_source": tables[j].as_dict()} for i, j in _chronology_pairs(tables)]
    return {"schema": SCHEMA, "activation": activation, "package": base.name, "polygons": polygons,
            "sources": [s.as_dict() for s in tables], "domains": domains,
            "audit": {"files_sha256": hashes, "issues": issues, "polygon_status_counts": statuses,
                      "outside_polygons": "unknown", "class_inference": "none", "singleton_fallback": False,
                      "cross_product_fallback": False, "chronology_conflicts": chronology,
                      "outside_window": outside, "vertices": vertices}}


# ------------------------------------------------------------------ rasterisation and provenance
RANK = np.zeros(256, np.int8)                                  # evidence strength by cems code
RANK[[CEMS_OUTSIDE, CEMS_AOI, CEMS_HYDRO, CEMS_FLOOD]] = [0, 1, 2, 3]


def products_of(packages: Sequence[Mapping]) -> dict[tuple[str, str | None], dict]:
    """{(product_id, version): {'polygons', 'domains', 'sources', 'package'}} over parsed packages; a product key
    found in two packages keeps the first (packages in name order) and records the duplicate."""
    out: dict[tuple[str, str | None], dict] = {}
    for package in sorted(packages, key=lambda p: str(p.get("package", ""))):
        keys = {(p["product_id"], p.get("version")) for p in [*package.get("polygons", []),
                                                              *package.get("domains", [])]}
        keys |= {(s["product_id"], s.get("version")) for s in package.get("sources", [])}
        for key in sorted(keys, key=lambda k: (k[0], k[1] or "")):
            if key in out:
                out[key].setdefault("duplicates", []).append(package.get("package"))
                continue
            out[key] = {"package": package.get("package"),
                        "polygons": [p for p in package.get("polygons", [])
                                     if (p["product_id"], p.get("version")) == key],
                        "domains": [p for p in package.get("domains", [])
                                    if (p["product_id"], p.get("version")) == key],
                        "sources": [s for s in package.get("sources", [])
                                    if (s["product_id"], s.get("version")) == key]}
    return out


def _burn(geometries: Sequence[Mapping], grid: Grid) -> np.ndarray:
    from rasterio.features import rasterize
    if not geometries:
        return np.zeros(grid.shape, bool)
    return rasterize([(g, 1) for g in geometries], out_shape=grid.shape, transform=grid.affine(), fill=0,
                     all_touched=False, dtype="uint8").astype(bool)


def _polygon_pixels(geometries: Sequence[Mapping], grid: Grid) -> list[np.ndarray]:
    """The flat pixel indices each geometry covers on the grid, exactly as _burn([geometry], grid) would give them
    (pixel centres, all_touched off: one geometry's pixels never depend on the others), from three rasterize calls
    instead of one per geometry: the last and the first geometry over each pixel (burn value = index + 1, in order
    and reversed) and the number of geometries over it (MergeAlg.add). A pixel under at most two geometries is
    attributed exactly; when the count disagrees with the two owners anywhere, every geometry is burnt on its own."""
    from rasterio.enums import MergeAlg
    from rasterio.features import rasterize
    n = len(geometries)
    if n == 0:
        return []
    if n == 1:
        return [np.flatnonzero(_burn(geometries, grid))]
    shape, transform = grid.shape, grid.affine()

    def burn(pairs, **kwargs) -> np.ndarray:
        return rasterize(pairs, out_shape=shape, transform=transform, fill=0, all_touched=False, dtype="uint32",
                         **kwargs).ravel()
    count = burn([(g, 1) for g in geometries], merge_alg=MergeAlg.add)
    last = burn([(g, i + 1) for i, g in enumerate(geometries)])
    first = burn([(g, i + 1) for i, g in reversed(list(enumerate(geometries)))])
    covered = np.flatnonzero(last)
    two = first[covered] != last[covered]
    # the count must agree with the first and last owners (one owner: 1, two owners: 2). It does not where three or
    # more geometries meet, and where a multipart geometry lies over itself (counted twice or not at all, depending
    # on the GDAL release); every geometry is then burnt on its own
    if not np.array_equal(count[covered], 1 + two.astype(count.dtype)) or int(np.count_nonzero(count)) > covered.size:
        return [np.flatnonzero(_burn([g], grid)) for g in geometries]
    owners = [last[covered].astype(np.int64) - 1, first[covered][two].astype(np.int64) - 1]
    pixels = [covered, covered[two]]
    owner = np.concatenate(owners)
    pixel = np.concatenate(pixels)
    order = np.argsort(owner, kind="stable")
    owner, pixel = owner[order], pixel[order]
    edges = np.searchsorted(owner, np.arange(n + 1))
    return [np.sort(pixel[edges[i]:edges[i + 1]]) for i in range(n)]


def _on_grid(items: Sequence[Mapping], grid: Grid, cache: dict,
             geometries: dict | None = None) -> list[tuple[Mapping, dict]]:
    """(item, geometry in the grid CRS) of the items whose bbox meets the grid; items without CRS are skipped.
    `cache` holds this grid's bounds per source CRS; `geometries` (optional, shared across the tiles of one
    activation) the reprojected geometries per (polygon id, target CRS)."""
    from rasterio.warp import transform_geom
    out = []
    for item in items:
        crs = item.get("crs")
        if not crs or not item.get("geometry"):
            continue
        if crs not in cache:
            try:
                cache[crs] = transform_bounds(grid.crs, crs, grid.bounds)
            except Exception as exc:  # noqa: BLE001 - a grid that does not project into the source CRS meets nothing
                raise_if_environment(exc, "CEMS CRS check")      # unless pyproj itself cannot load
                cache[crs] = None
        box, bbox = cache[crs], item.get("bbox")
        if box is None or (bbox and (bbox[0] > box[2] or bbox[2] < box[0] or bbox[1] > box[3] or bbox[3] < box[1])):
            continue
        key = (item.get("polygon_id"), grid.crs)
        if geometries is not None and key[0] is not None and key in geometries:
            geometry = geometries[key]
        else:
            geometry = item["geometry"] if _same_crs(crs, grid.crs) else transform_geom(crs, grid.crs,
                                                                                         item["geometry"])
            if geometries is not None and key[0] is not None:
                geometries[key] = geometry
        out.append((item, geometry))
    return out


def _same_crs(a: str, b: str) -> bool:
    if a == b:
        return True
    from pyproj import CRS
    try:
        return CRS.from_user_input(a) == CRS.from_user_input(b)
    except Exception:  # noqa: BLE001
        return False


PLACEHOLDER_CLASSES = {"not applicable", "not_applicable", "n.a.", "na", "-"}
CLASS_MATCH = "informative-fields"     # how exclusions are matched (class_text); a cems_eo layer built otherwise is stale
LABEL_FIELDS = ("notation", "interpret", "obj_desc", "obj_type", "event_type", "type", "class", "name")


def _informative(value: Any) -> bool:
    return _present(value) and _text(value).lower() not in PLACEHOLDER_CLASSES


def class_label(polygon: Mapping) -> str:
    """A readable class of an observed-event polygon: the first informative value of LABEL_FIELDS (notation, then
    the old 'interpret', then the event subtype obj_desc ...). A placeholder such as 'Not Applicable' in 'notation'
    is skipped (the audit of the pilot products: such polygons are 5-Flood / riverine flood features, or 6-Mass
    movement / mudflow), so it never stands for a class."""
    fields = _lower(polygon.get("fields") or {})
    value = next((fields[k] for k in LABEL_FIELDS if k in fields and _informative(fields[k])), None)
    if value is None and _informative(polygon.get("class_value")):
        value = polygon.get("class_value")
    return _text(value)


def class_text(polygon: Mapping) -> str:
    """Every informative class field of a polygon joined (LABEL_FIELDS order): what an exclusion is matched
    against, so that 'mudflow' finds a mass-movement polygon whose notation is a placeholder."""
    fields = _lower(polygon.get("fields") or {})
    values = [_text(fields[k]) for k in LABEL_FIELDS if k in fields and _informative(fields[k])]
    if not values and _informative(polygon.get("class_value")):
        values = [_text(polygon.get("class_value"))]
    return " | ".join(dict.fromkeys(values))


CLASS_TEXT_KEY = "_class_text"          # class_text precomputed on a loaded (read-only) polygon record


def _polygon_class_text(polygon: Mapping) -> str:
    """class_text of a parsed polygon: the value precomputed on the record (CLASS_TEXT_KEY, set by
    with_class_text when a reader loads parsed products it never writes back), else computed."""
    text = polygon.get(CLASS_TEXT_KEY)
    return text if isinstance(text, str) else class_text(polygon)


def with_class_text(packages: Sequence[Mapping] | None) -> Sequence[Mapping] | None:
    """The packages with every polygon's class_text precomputed (CLASS_TEXT_KEY), in place: the candidate
    references rasterise the same activation's polygons for every tile and candidate. Only for records that are
    never written back to parsed.json."""
    for package in packages or ():
        for polygon in package.get("polygons") or ():
            if isinstance(polygon, dict) and CLASS_TEXT_KEY not in polygon:
                polygon[CLASS_TEXT_KEY] = class_text(polygon)
    return packages


def flood_class_excluded(value: Any, excluded: Sequence[str]) -> bool:
    """Whether an observed-event polygon's class value matches one of labels.cems.exclude_classes (case-insensitive
    substrings, e.g. 'trace'); such polygons are not burnt as flood (they stay inside their AOI)."""
    text = _text(value).lower()
    return bool(text) and any(str(e).lower() in text for e in excluded if str(e).strip())


EXCLUDE_MODES = ("dry", "mask")


def rasterise_products(products: Mapping[tuple, Mapping], grid: Grid, *, exclude_classes: Sequence[str] = (),
                       geometries: dict | None = None, exclude_mode: str = "dry") -> tuple[np.ndarray, list[dict]]:
    """('cems' codes (H, W) uint8, per-product records) on one grid (module docstring). A record holds the product
    key, its covered pixels, its flood class values, and per flood source (resolved, or the reason it is not) the
    flood pixels it explains on this grid. `geometries` caches reprojected polygons across calls.

    Hydrography is qualified by typed_reference: allow supplies reference water,
    deny withdraws only that claim, unknown stays outside unless independently
    covered by retained flood or qualified reference water. Place names do not
    identify hydro types. Decisions and their pixel support are returned per product.

    Polygons of an excluded class (exclude_classes) are not burnt as flood. exclude_mode 'dry' leaves their pixels
    to the product's AOI (non-flood: the class is defined as not water at the image time); 'mask' takes them out of
    the reference (code outside, so no comparison counts them) unless another polygon of any product calls them flood
    or reference water."""
    if exclude_mode not in EXCLUDE_MODES:
        raise ValueError(f"exclude_mode {exclude_mode!r} not in {EXCLUDE_MODES}")
    code = np.zeros(grid.shape, np.uint8)
    masked = np.zeros(grid.shape, bool)
    unknown_hydro = np.zeros(grid.shape, bool)
    unknown_by_record = []
    records = []
    cache: dict = {}
    for (product, version), item in sorted(products.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
        aoi_items = _on_grid([d for d in item["domains"] if d["layer_kind"] == "aoi"], grid, cache, geometries)
        raw_hydro_items = _on_grid([d for d in item["domains"] if d["layer_kind"] == "hydro"], grid, cache, geometries)
        typed_hydro = [(d, g, hydro_decision(d.get("fields"))) for d, g in raw_hydro_items]
        hydro_items = [(d, g) for d, g, decision in typed_hydro if decision["decision"] == "allow"]
        unknown_items = [g for _, g, decision in typed_hydro if decision["decision"] == "unknown"]
        product_unknown = _burn(unknown_items, grid)
        unknown_hydro |= product_unknown
        hydro_types = []
        for (domain, _, decision), pixels in zip(typed_hydro, _polygon_pixels([g for _, g, _ in typed_hydro], grid)):
            hydro_types.append({"polygon_id": domain.get("polygon_id"), **decision, "pixel_centres": int(pixels.size)})
        polygons = _on_grid(item["polygons"], grid, cache, geometries)
        flood_items = [(p, g) for p, g in polygons
                       if not flood_class_excluded(_polygon_class_text(p), exclude_classes)]
        if exclude_mode == "mask" and exclude_classes:
            dropped = [g for p, g in polygons if flood_class_excluded(_polygon_class_text(p), exclude_classes)]
            if dropped:
                masked |= _burn(dropped, grid)
        if not (aoi_items or raw_hydro_items or flood_items):
            continue
        aoi = _burn([g for _, g in aoi_items], grid)
        hydro = _burn([g for _, g in hydro_items], grid)
        flood_flat = np.zeros(int(np.prod(grid.shape)), bool)
        by_source: dict[str, dict] = {}
        classes: collections.Counter = collections.Counter()
        # one rasterisation of every flood polygon of the product (_polygon_pixels), not one full-grid burn each
        for (polygon, _geometry), pixels in zip(flood_items, _polygon_pixels([g for _, g in flood_items], grid)):
            if not pixels.size:
                continue
            flood_flat[pixels] = True
            classes[class_label(polygon) or "(none)"] += int(pixels.size)
            source = polygon.get("resolved_source") if polygon.get("source_status") == "resolved" else None
            key = source["identity"] if source else f"~{polygon.get('source_reason')}"
            entry = by_source.setdefault(key, {"source": source, "pixels": [],
                                               "reason": "flood_polygon_source" if source
                                               else str(polygon.get("source_reason") or "unresolved")})
            entry["pixels"].append(pixels)
        flood = flood_flat.reshape(grid.shape)
        covered = aoi | hydro | flood
        if not covered.any() and not raw_hydro_items:
            continue
        product_code = np.zeros(grid.shape, np.uint8)
        product_code[aoi] = CEMS_AOI
        product_code[hydro] = CEMS_HYDRO
        product_code[flood] = CEMS_FLOOD
        better = RANK[product_code] > RANK[code]
        code[better] = product_code[better]
        records.append({"product": product, "version": version, "package": item.get("package"),
                        "product_px": int(covered.sum()), "aoi_px": int(aoi.sum()), "flood_px": int(flood.sum()),
                        "hydro_px": int(hydro.sum()), "overlap_flood_hydro_px": int((flood & hydro).sum()),
                        "hydro_type_decisions": hydro_types,
                        "hydro_decision_counts": dict(collections.Counter(d["decision"] for d in hydro_types)),
                        "hydro_unknown_geometry_px": int(product_unknown.sum()),
                        "has_aoi": any(d["layer_kind"] == "aoi" for d in item["domains"]),
                        "flood_classes": dict(sorted(classes.items())),
                        "sources": [{"source": v["source"],
                                     "flood_px": int(np.unique(np.concatenate(v["pixels"])).size),
                                     "reason": v["reason"]} for _, v in sorted(by_source.items())],
                        "product_sources": list(item.get("sources", []))})
        unknown_by_record.append(np.flatnonzero(product_unknown))
    # An unqualified hydro type supplies no dry evidence. Independent retained
    # flood or explicitly qualified reference water may still cover its footprint.
    hydro_masked = unknown_hydro & (code == CEMS_AOI)
    code[hydro_masked] = CEMS_OUTSIDE
    for record, indices in zip(records, unknown_by_record):
        record["hydro_unknown_masked_px"] = int(np.count_nonzero(hydro_masked.ravel()[indices]))
    if masked.any():
        code[masked & (code == CEMS_AOI)] = CEMS_OUTSIDE
    return code, records


def _instant(value: str) -> datetime:
    stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)


def _stamp(text: str) -> dict | None:
    """{'value', 'precision'} of an ISO date ('date') or timestamp ('seconds', UTC; naive read as UTC)."""
    text = str(text).strip()
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            return {"value": date.fromisoformat(text).isoformat(), "precision": "date"}
        stamp = _instant(re.sub(r"(\.\d{6})\d+", r"\1", text))
    except ValueError:
        return None
    return {"value": stamp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "precision": "seconds"}


def post_pass_time(meta: Mapping | None) -> dict:
    """{'value', 'precision'} of the post pass a unified layer meta records ('unknown' when it does not): keys
    post_pass.datetime (inputs/s1rtc.py) | post_datetime | post_time | post (str or {datetime}) | passes.post |
    passes[role == post] | dates.post. The dataset's own post_date is not the pass and is never used."""
    meta = dict(meta or {})
    post_pass = meta.get("post_pass")
    candidates = [post_pass.get("datetime") if isinstance(post_pass, Mapping) else None,
                  meta.get("post_datetime"), meta.get("post_time")]
    post = meta.get("post")
    candidates.append(post.get("datetime") if isinstance(post, Mapping) else post)
    passes = meta.get("passes")
    if isinstance(passes, Mapping):
        entry = passes.get("post")
        candidates.append((entry.get("datetime") or entry.get("time")) if isinstance(entry, Mapping) else entry)
    elif isinstance(passes, list):
        for entry in passes:
            if isinstance(entry, Mapping) and str(entry.get("role", "")).lower() == "post":
                candidates.append(entry.get("datetime") or entry.get("time") or entry.get("start"))
    dates = meta.get("dates")
    if isinstance(dates, Mapping):
        candidates.append(dates.get("post"))
    for value in candidates:
        if isinstance(value, str) and value.strip():
            stamp = _stamp(value)
            if stamp is not None:
                return stamp
    return {"value": None, "precision": "unknown"}


def delta_days(image: Mapping | None, post: Mapping | None) -> float | None:
    """Image time minus post pass time in days (signed): from instants when both are known to the minute or
    second, else calendar days; None when either is unknown."""
    if not image or not post or not image.get("value") or not post.get("value"):
        return None
    if image.get("precision") == "unknown" or post.get("precision") == "unknown":
        return None
    try:
        if image["precision"] in ("seconds", "minutes") and post["precision"] in ("seconds", "minutes"):
            return (_instant(image["value"]) - _instant(post["value"])).total_seconds() / 86400.0
        return float((date.fromisoformat(str(image["value"])[:10]) -
                      date.fromisoformat(str(post["value"])[:10])).days)
    except (ValueError, TypeError):
        return None


def provenance_class(delta: float | None, max_delta_days: float, near_days: float) -> str:
    """same_pass | near | far | unknown from |delta| (days)."""
    if delta is None or not math.isfinite(delta):
        return "unknown"
    gap = abs(delta)
    return "same_pass" if gap <= max_delta_days else "near" if gap <= near_days else "far"


def _product_entries(record: Mapping) -> list[dict]:
    """The provenance entries of a product on a tile: its flood sources there, else its single post-event source
    (basis product_single_post_source), else one unknown entry."""
    entries = [e for e in record["sources"] if e["flood_px"] > 0]
    if entries:
        return entries
    post_sources = {s["identity"]: s for s in record.get("product_sources", [])
                    if not s.get("issues") and not PRE_PHASE.search(s.get("phase") or "")}
    if len(post_sources) == 1:
        return [{"source": next(iter(post_sources.values())), "flood_px": 0, "reason": "product_single_post_source"}]
    return [{"source": None, "flood_px": 0,
             "reason": "no_product_source" if not post_sources else "several_product_sources"}]


def provenance_rows(tile: str, emsr: str, records: Sequence[Mapping], post: Mapping,
                    settings: Mapping) -> list[dict]:
    """Rows of tables/provenance.csv for one tile (PROVENANCE_COLUMNS; module docstring)."""
    rows = []
    for rec in records:
        for entry in _product_entries(rec):
            source = entry["source"] or {}
            image = source.get("time") or {"value": None, "precision": "unknown"}
            delta = delta_days(image, post) if source else None
            rows.append({"tile_id": tile, "emsr": emsr, "product": rec["product"], "version": rec["version"] or "",
                         "sensor_class": source.get("sensor_class") or "unknown",
                         "sensor_name": source.get("name") or "", "image_time": image.get("value") or "",
                         "precision": image.get("precision") or "unknown", "post_time": post.get("value") or "",
                         "post_precision": post.get("precision") or "unknown",
                         "delta_days": None if delta is None else round(delta, 4),
                         "class": provenance_class(delta, settings["max_delta_days"], settings["near_days"]),
                         "basis": entry["reason"], "flood_px": int(entry["flood_px"]),
                         "product_px": int(rec["product_px"])})
    return rows


def tile_grid(store: TileStore, tile: str, row: Mapping) -> Grid:
    """The tile's canonical grid: the native layer's, else computed from the manifest (label-free metadata)."""
    if store.has(tile, "native"):
        return store.grid(tile)
    from ..corpus.readers.base import row_grid
    return canonical_grid(row_grid(row))


# ------------------------------------------------------------------ the batch job
def _local_zips(folder: Path, code: str) -> list[Path]:
    manual = folder / "manual"
    if not manual.is_dir():
        return []
    return sorted(p for p in manual.glob("*.zip") if p.is_file() and names_only(p.name, code))


def fetch_packages(client: CemsClient, code: str, settings: Mapping, *, refresh: bool = False,
                   offline: bool = False) -> tuple[list[Path], dict]:
    """Downloaded (or hand-placed) package zips of one activation and a status record (packages already there,
    downloaded by this call, their megabytes and the seconds this call took)."""
    code = client.gate.check(code)
    folder = client.root / code
    status = {"record": "offline", "links": 0, "chosen": 0, "left_aois": [], "bundles_skipped": 0, "manual": 0,
              "failed": [], "fallbacks": [], "kept": 0, "downloaded": 0, "mb": 0.0, "seconds": 0.0}
    started = time.monotonic()
    archives: list[Path] = []
    if not offline:
        record, status["record"] = client.record(code, refresh=refresh)
        links = record_links(record, code) if record else []
        groups, left, skipped = package_groups(links, int(settings["max_packages"]))
        status.update(links=len(links), chosen=len(groups), left_aois=left, bundles_skipped=skipped)
        for candidates in groups:
            errors = []
            for url in candidates:
                dest = folder / "packages" / package_name(url)
                kept = dest.is_file() and dest.stat().st_size > 0
                try:
                    archives.append(client.download(url, dest, code))
                except (ValueError, HttpError) as exc:   # this package cannot be had: the next one of its AOI
                    errors.append(f"{file_name(url)}: {type(exc).__name__}: {exc}"[:300])
                    if isinstance(exc, HttpError) and (exc.code >= 500 or exc.code == 429):
                        break                            # the server's trouble: retried next run, not replaced
                    continue
                except TRANSIENT as exc:
                    errors.append(f"{file_name(url)}: {type(exc).__name__}: {exc}"[:300])
                    break
                if errors:
                    status["fallbacks"].append(f"{file_name(candidates[0])} -> {file_name(url)}")
                    errors = []
                if kept:
                    status["kept"] += 1
                else:
                    status["downloaded"] += 1
                    status["mb"] = round(status["mb"] + dest.stat().st_size / 1e6, 3)
                break
            if errors:
                status["failed"].append(errors[0] + (f" (and {len(errors) - 1} other candidate(s))"
                                                     if len(errors) > 1 else ""))
    else:
        archives += sorted((folder / "packages").glob("*.zip")) if (folder / "packages").is_dir() else []
    manual = _local_zips(folder, code)
    status["manual"] = len(manual)
    status["seconds"] = round(time.monotonic() - started, 1)
    return archives + manual, status


def fetch_line(code: str, status: Mapping) -> str:
    """One log line on what fetch_packages did for an activation."""
    parts = [f"{code}: record {status.get('record', '-')}",
             f"{status.get('chosen', 0)} of {status.get('links', 0)} package link(s) chosen"]
    if status.get("kept"):
        parts.append(f"{status['kept']} already here")
    if status.get("downloaded"):
        seconds = max(float(status.get("seconds") or 0), 1e-3)
        parts.append(f"{status['downloaded']} downloaded ({float(status['mb']):.1f} MB in {human_time(seconds)}, "
                     f"{float(status['mb']) * 1e3 / seconds:.0f} KB/s)")
    if status.get("fallbacks"):
        parts.append(f"{len(status['fallbacks'])} AOI(s) from their next package (first: {status['fallbacks'][0]})")
    if status.get("failed"):
        parts.append(f"{len(status['failed'])} failed (first: {status['failed'][0][:160]})")
    if status.get("bundles_skipped"):
        parts.append(f"{status['bundles_skipped']} whole-activation bundle(s) skipped (per-AOI packages chosen)")
    if status.get("left_aois"):
        parts.append(f"{len(status['left_aois'])} AOI(s) over max_packages left out")
    return "; ".join(parts)


def open_package(archive: Path, code: str, gate: CodeGate, settings: Mapping, *, manual: bool,
                 table_reader=None, window=None, notes: list | None = None) -> dict | None:
    """Screen, extract and parse one zip; None (the extraction removed, a downloaded zip deleted, a hand-placed one
    left where it is) when it names a denied activation, or any other one while labels.cems.refuse_foreign holds.
    Member names naming a denied code refuse it unopened; otherwise the content is screened too, so a refusal
    counts every other code and those on the deny-list (appended to `notes`; codes are never shown)."""
    target = archive.with_name(archive.stem + "_x")
    refuse_foreign = bool(settings["refuse_foreign"])

    def refused(other: set[str]) -> bool:
        return bool(other & gate.denied) or (bool(other) and refuse_foreign)

    def drop() -> None:
        for folder in (target, target.with_name(target.name + ".part")):
            shutil.rmtree(folder, ignore_errors=True)
        if not manual:
            archive.unlink(missing_ok=True)
    clean = False
    try:
        with zipfile.ZipFile(archive) as z:
            other = named(z.namelist()) - {code}
        if not other & gate.denied:
            if not target.is_dir():
                safe_extract(archive, target, float(settings["max_extract_gb"]) * 1e9)
            other |= package_codes(target, code)
        if refused(other):
            drop()
            sealed = len(other & gate.denied)
            log.warning(f"{code}: package {archive.name} names {len(other)} other activation code(s), "
                        f"{sealed or 'none'} on the deny-list; not read")
            if notes is not None:
                notes.append({"package": archive.name, "other": len(other), "deny_list": sealed})
            return None
        clean = True
        return read_package(target, activation=code, allowed=gate.allowed, denied=gate.denied,
                            table_reader=table_reader or shapefile_reader(str(settings["shapefile_reader"])),
                            refuse_foreign=refuse_foreign, window=window)
    except Exception:
        if not clean:
            drop()
        raise


def parse_activation(client: CemsClient, code: str, settings: Mapping, *, refresh: bool = False,
                     offline: bool = False, table_reader=None, fetched: tuple[list[Path], dict] | None = None,
                     tiles: Sequence[str] | None = None, grids: Sequence[Grid] | None = None,
                     position: int | None = None) -> dict:
    """Fetch (unless offline, or `fetched` holds what fetch_packages returned), screen and parse every package of
    one activation; writes cems/<code>/parsed.json (compact) with 'complete' (no download or package failed, and
    online or something parsed): an incomplete activation is parsed again by the next run (downloaded zips are kept
    and reused). With the grids of its tiles, only polygons meeting one of them are kept (tile_window) and
    parsed.json records the tiles ('window'); it serves a later run only for those tiles. RuntimeError, after
    writing parsed.json, when packages failed and none could be parsed."""
    code = client.gate.check(code)
    folder = client.root / code
    archives, status = fetched if fetched is not None else fetch_packages(client, code, settings, refresh=refresh,
                                                                          offline=offline)
    manual = {p.resolve() for p in _local_zips(folder, code)}
    window = tile_window(grids) if grids else None
    started = time.monotonic()
    packages, failed, refused, notes = [], list(status["failed"]), [], []
    bar = progress(archives, desc=f"{code} parse", unit="package", leave=False, position=position)
    for archive in bar:
        try:
            package = open_package(archive, code, client.gate, settings, manual=archive.resolve() in manual,
                                   table_reader=table_reader, window=window, notes=notes)
        except SealedAccessError:
            raise
        except Exception as exc:  # noqa: BLE001 - one package's failure is recorded, the others are read
            raise_if_environment(exc, f"CEMS {code}")
            failed.append(f"{archive.name}: {type(exc).__name__}: {exc}"[:300])
            continue
        if package is None:
            note = notes[-1] if notes and notes[-1]["package"] == archive.name else {"other": "?", "deny_list": "?"}
            refused.append(f"{archive.name}: names {note['other']} other activation code(s), {note['deny_list']} on "
                           f"the deny-list; not read")
        else:
            packages.append(package)
    bar.close()
    complete = not failed and (bool(packages) or not offline)
    counts = {"packages": len(notes), "deny_list": sum(1 for n in notes if n["deny_list"])}
    parsed = {"activation": code, "packages": packages, "status": status, "failed": failed, "refused": refused,
              "refused_counts": counts, "complete": complete, "parsed": now_iso()}
    if window is not None:
        parsed["window"] = {"tiles": sorted(tiles or [])}
    state = folder / "parsed.state.json"
    state.unlink(missing_ok=True)                      # an interrupted write leaves no state that names old content
    path = write_json(folder / "parsed.json", parsed, compact=True)
    write_json(state, {"complete": complete, "window": parsed.get("window"), "refused_counts": counts,
                       "parsed": parsed["parsed"]})
    audits = [p.get("audit", {}) for p in packages]
    log.info(f"{code}: parsed {len(packages)} of {len(archives)} package(s) in {human_time(time.monotonic() - started)}"
             f": {sum(len(p['polygons']) for p in packages)} flood and {sum(len(p['domains']) for p in packages)} "
             f"domain polygon(s), {sum(a.get('vertices', 0) for a in audits) / 1e6:.2f} M vertices"
             + (f" kept for {len(tiles or [])} tile(s), {sum(a.get('outside_window', 0) for a in audits)} polygon(s) "
                f"outside them" if window is not None else "")
             + f"; parsed.json {_mb(Path(path).stat().st_size)}" + (f"; {len(failed)} failed" if failed else "")
             + (f"; {counts['packages']} refused for naming other activations ({counts['deny_list']} with a "
                f"deny-list code)" if counts["packages"] else ""))
    if not packages and failed:
        raise RuntimeError(f"no package parsed ({len(failed)} failure(s), first: {failed[0]})")
    return parsed


def tile_cems(store: TileStore, tile: str, row: Mapping, code: str, products: Mapping, settings: Mapping,
              geometries: dict | None = None, *, layer: str = "cems") -> tuple[np.ndarray, dict, list]:
    """(codes map, meta, provenance rows) of one tile's 'cems' layer (or `layer`) from parsed products, in memory:
    what rasterise_tile writes (geometries: rasterise_products cache). Reads the tile grid and the unified meta
    only."""
    grid = tile_grid(store, tile, row)
    codes_map, records = rasterise_products(products, grid, exclude_classes=settings["exclude_classes"],
                                            geometries=geometries, exclude_mode=settings.get("exclude_mode", "dry"))
    post = (post_pass_time(store.read(tile, "unified", keys=[])["meta"]) if store.has(tile, "unified")
            else {"value": None, "precision": "unknown"})
    rows = provenance_rows(tile, code, records, post, settings)
    meta = {"grid": grid.to_dict(), "emsr": code, "codes": CEMS_NAMES,
            "products": [{k: r[k] for k in ("product", "version", "package", "product_px", "aoi_px", "flood_px",
                                            "hydro_px", "overlap_flood_hydro_px", "has_aoi", "flood_classes",
                                            "hydro_type_decisions", "hydro_decision_counts", "hydro_unknown_geometry_px",
                                            "hydro_unknown_masked_px")}
                         for r in records],
            "sensors": sorted({r["sensor_class"] for r in rows}),
            "dates": sorted({r["image_time"] for r in rows if r["image_time"]}),
            "delta_days": [r["delta_days"] for r in rows], "classes": sorted({r["class"] for r in rows}),
            "reference_identity": reference_identity(),
            "post": post, "exclude_classes": list(settings["exclude_classes"]), "layer": layer,
            "exclude_mode": settings.get("exclude_mode", "dry"), "class_match": CLASS_MATCH,
            "rule": "pixel centre; retained flood > typed reference water > AOI; unqualified hydro masks AOI to unknown", "built": now_iso()}
    return codes_map, meta, rows


def rasterise_tile(store: TileStore, tile: str, row: Mapping, code: str, products: Mapping, settings: Mapping,
                   geometries: dict | None = None, *, layer: str = "cems") -> list:
    """Write the 'cems' layer of one tile (or `layer`: the 'cems_eo' sensitivity layer of rasterise_eo) and return
    its provenance rows (geometries: rasterise_products cache)."""
    codes_map, meta, rows = tile_cems(store, tile, row, code, products, settings, geometries, layer=layer)
    store.write(tile, layer, {"cems": codes_map}, meta)
    return rows


EO_EXCLUDE = ("trace", "model", "extrapol", "potential")


def reference_layer_current(store: TileStore, tile: str, layer: str = "cems", settings: Mapping | None = None) -> bool:
    """Reject pre-typing caches and any changed semantic/rasterizer identity."""
    if not store.has(tile, layer):
        return False
    try:
        meta = store.read(tile, layer, keys=[]).get("meta") or {}
    except SealedAccessError:
        raise
    except Exception:
        return False
    if not identity_matches(meta):
        return False
    if settings is None:
        return True
    return (meta.get("class_match") == CLASS_MATCH
            and sorted(str(v).lower() for v in meta.get("exclude_classes", []))
            == sorted(str(v).lower() for v in settings.get("exclude_classes", []))
            and meta.get("exclude_mode", "dry") == settings.get("exclude_mode", "dry"))


def _eo_current(store: TileStore, tile: str, exclude: Sequence[str], parsed_path: Path, mode: str = "mask") -> bool:
    """Whether the tile's 'cems_eo' layer may be kept: built with the same excluded classes and mode, and after both
    the parsed products and the tile's 'cems' layer (a rebuilt parent makes the sensitivity layer stale)."""
    if not store.has(tile, "cems_eo"):
        return False
    try:
        meta = store.read(tile, "cems_eo", keys=[]).get("meta") or {}
        built = store.path(tile, "cems_eo").stat().st_mtime
        newer = [parsed_path.stat().st_mtime] + ([store.path(tile, "cems").stat().st_mtime]
                                                 if store.has(tile, "cems") else [])
    except Exception:  # noqa: BLE001 - an unreadable layer is rebuilt
        return False
    same = sorted(str(x).lower() for x in meta.get("exclude_classes") or []) == sorted(str(x).lower()
                                                                                      for x in exclude)
    return bool(identity_matches(meta) and same and meta.get("exclude_mode", "dry") == mode and meta.get("class_match") == CLASS_MATCH
                and built >= max(newer))


def rasterise_eo(ctx, scope: str = "pilot", *, exclude: Sequence[str] = EO_EXCLUDE, force: bool = False,
                 mode: str = "mask", log: Callable[[str], None] = print) -> dict:
    """The 'cems_eo' sensitivity layer: the parsed products of the DEV/COMPARE activations in `scope` rasterised again,
    offline, with the observed-event polygons whose class value holds one of `exclude` (case-insensitive substrings of
    the class text, e.g. 'Flood trace'; 'model' / 'extrapol' would match model-based extents, which the pilot's
    products do not hold - the archived legacy/round4/tools/r4_cems.py cems-classes lists the class values) not burnt
    as flood. mode 'mask' (default) takes those pixels out of the reference unless another polygon calls them flood or
    reference water; 'dry' leaves them to the AOI as non-flood (rasterise_products). Layout and codes as 'cems' (key
    'cems'), the 'cems' layer untouched. Only activations whose
    cems/<code>/parsed.json exists are used (nothing is downloaded); the deny-list holds as in run_cems.
    Tiles of the measurement seal are left out (request_codes; sealed_left_out counts them).
    No command of this tree calls it (nor class_field_audit): their commands were the archived
    legacy/round4/tools/r4_cems.py cems-eo / cems-fields, which run at commit 62902ce; the mainline uses the
    'cemsref' candidates (the *_trace ones mask the trace classes) instead.
    Returns {'activations', 'tiles', 'written', 'kept', 'not_parsed', 'failed', 'refused', 'sealed_left_out'}."""
    settings = dict(cems_settings(ctx.cfg))
    settings["exclude_classes"] = tuple(str(x) for x in exclude)
    settings["exclude_mode"] = str(mode)
    root = Path(ctx.corpus_root)
    freeze = ctx.freeze
    store = TileStore(root, guard=None)                           # never reads labels
    denied = deny_list(freeze, root, cfg=ctx.cfg)
    by_code = request_codes(freeze, scope, corpus_root=root)       # measurement-sealed tiles left out
    gate = CodeGate([c for c in by_code if c not in denied], denied)
    out = {"activations": 0, "tiles": 0, "written": 0, "kept": 0, "not_parsed": 0, "failed": 0, "refused": 0,
           "sealed_left_out": sealed_left_out(freeze, scope, corpus_root=root)}
    for raw in by_code:
        try:
            code = gate.check(raw)
        except SealedAccessError:
            out["refused"] += 1
            continue
        tiles = by_code[raw]
        parsed_path = root / "cems" / code / "parsed.json"
        if not parsed_path.is_file():
            out["not_parsed"] += 1
            continue
        products = products_of(read_json(parsed_path).get("packages", []))
        out["activations"] += 1
        geometries: dict = {}
        for tile in tiles:
            out["tiles"] += 1
            if not force and _eo_current(store, tile, settings["exclude_classes"], parsed_path, settings["exclude_mode"]):
                out["kept"] += 1
                continue
            try:
                rasterise_tile(store, tile, freeze.manifest_by_id[tile], code, products, settings, geometries,
                               layer="cems_eo")
                out["written"] += 1
            except Exception as exc:  # noqa: BLE001 - one tile failing never stops the job
                out["failed"] += 1
                log(f"cems_eo: {tile}: {type(exc).__name__}: {exc}")
    return out


def class_field_audit(ctx, scope: str = "pilot") -> list[dict]:
    """Per observed-event polygon of the parsed products of the DEV/COMPARE activations in `scope` (deny-list and
    gate as run_cems; nothing downloaded, no label read): the datasets of the activation's tiles, the field the class
    was taken from (CLASS_FIELDS, the first one present), its value, and the value of every other CLASS_FIELDS field.
    It shows what a class value such as 'Not Applicable' stands for: a placeholder in the first field present while
    another field holds the class would make 'class_value' misleading."""
    from ..schema import dataset_of
    root = Path(ctx.corpus_root)
    freeze = ctx.freeze
    denied = deny_list(freeze, root, cfg=ctx.cfg)
    by_code = request_codes(freeze, scope, corpus_root=root)       # measurement-sealed tiles left out
    gate = CodeGate([c for c in by_code if c not in denied], denied)
    rows: list[dict] = []
    for raw in by_code:
        try:
            code = gate.check(raw)
        except SealedAccessError:
            continue
        parsed_path = root / "cems" / code / "parsed.json"
        if not parsed_path.is_file():
            continue
        datasets = "+".join(sorted({dataset_of(t) for t in by_code[raw]}))
        activation = hashlib.sha256(code.encode("utf-8")).hexdigest()[:8]        # an anonymous key per activation
        rows += polygon_class_rows(read_json(parsed_path).get("packages", []), datasets, activation)
    return rows


def polygon_class_rows(packages: Sequence[Mapping], datasets: str = "", activation: str = "") -> list[dict]:
    """One row per observed-event polygon of parsed packages: the class field used, its value and every
    CLASS_FIELDS value (class_field_audit)."""
    rows = []
    for package in packages:
        for polygon in package.get("polygons", []):
            if polygon.get("layer_kind") != "observed":
                continue
            fields = _lower(polygon.get("fields") or {})
            row = {"datasets": datasets, "activation": activation, "class_field": polygon.get("class_field"),
                   "class_value": _text(polygon.get("class_value")), "class_label": class_label(polygon),
                   "class_text": class_text(polygon)}
            for name in CLASS_FIELDS:
                row[name] = _text(fields.get(name)) if name in fields else ""
            rows.append(row)
    return rows


def _parse_state(folder: Path) -> dict | None:
    """'complete' and 'window' of cems/<code>/parsed.json, from its small sidecar parsed.state.json (written after
    it), else from parsed.json itself."""
    for path in (folder / "parsed.state.json", folder / "parsed.json"):
        value = read_json_or(path) if path.is_file() else None
        if isinstance(value, Mapping):
            return {"complete": bool(value.get("complete")), "window": value.get("window"),
                    "refused_counts": value.get("refused_counts")}
    return None


def _reusable(folder: Path, tiles: Sequence[str]) -> bool:
    """Whether a run may take parsed.json as it is: complete, and parsed for every one of `tiles` (no window, or a
    window naming them all)."""
    state = _parse_state(folder)
    if not state or not state["complete"]:
        return False
    window = state.get("window")
    return not isinstance(window, Mapping) or set(tiles) <= set(window.get("tiles") or ())


def _grids(store: TileStore, freeze, tiles: Sequence[str]) -> list[Grid] | None:
    """The canonical grids of an activation's tiles (None, so nothing is filtered, when one cannot be read)."""
    try:
        return [tile_grid(store, t, freeze.manifest_by_id[t]) for t in tiles]
    except Exception as exc:  # noqa: BLE001 - parse everything rather than guess a window
        raise_if_environment(exc, "CEMS tile grids")
        log.warning(f"tile grids unreadable ({type(exc).__name__}: {exc}); every polygon is kept")
        return None


def run_cems(ctx, scope: str = "pilot", *, codes: Sequence[str] | None = None, refresh: bool = False,
             offline: bool = False, force: bool = False, workers: int | None = None, opener: Opener | None = None,
             table_reader=None, sleep: Callable[[float], None] | None = None) -> dict:
    """Download, parse and rasterise the CEMS products of the DEV/COMPARE activations in `scope`; write the 'cems'
    layer of their tiles and tables/provenance.csv. Activations to fetch are downloaded by `workers` background
    threads (default labels.cems.workers) ahead of the parse loop, which takes them in code order. Resumable: a
    parsed activation (cems/<code>/parsed.json) is not fetched again unless refresh or force, a partial download is
    resumed, and only tiles without a 'cems' layer are rasterised unless force. Failures (an activation, a tile) go
    to build/cems_errors.jsonl. Tiles of the measurement seal are in no tile set, parse window, provenance row or
    error line (request_codes; a count only). Returns {'activations', 'failed', 'refused', 'provenance_rows',
    'provenance', 'sealed_left_out'}."""
    settings = cems_settings(ctx.cfg)
    workers = int(settings["workers"] if workers is None else workers)
    if workers < 1:
        raise ConfigError("--workers must be >= 1")
    root = Path(ctx.corpus_root)
    freeze = ctx.freeze
    store = TileStore(root, guard=None)                           # never reads labels
    denied = deny_list(freeze, root, cfg=ctx.cfg)
    sealed = measure_sealed_tiles(root, freeze, ctx.cfg)
    by_code = request_codes(freeze, scope, corpus_root=root, exclude=sealed)      # measurement-sealed tiles left out
    left_out = sealed_left_out(freeze, scope, corpus_root=root, exclude=sealed)
    gate = CodeGate([c for c in by_code if c not in denied], denied)
    refused, todo = 0, []
    for raw in (list(codes) if codes else list(by_code)):
        try:
            todo.append(gate.check(raw))
        except SealedAccessError as exc:
            refused += 1
            log.error(str(exc))
    todo = sorted(set(todo), key=lambda c: int(c[4:]))
    cems_root = root / "cems"
    errors_file = root / "build" / "cems_errors.jsonl"
    to_fetch = [] if offline else [c for c in todo
                                   if refresh or force or not _reusable(cems_root / c, by_code.get(c, []))]
    stop = threading.Event()
    client = CemsClient(cems_root, gate, settings, opener=opener, sleep=sleep, stop=stop)
    banner("labels cems: CEMS rapid-mapping products of DEV/COMPARE activations", {
        "freeze": freeze.freeze_id, "scope": scope,
        "activations": f"{len(todo)} to process ({len(by_code)} with tiles in scope; deny-list of {len(denied)} "
                       f"code(s) never requested; {refused} refused)",
        "tiles": sum(len(by_code.get(c, [])) for c in todo),
        "measurement seal": f"{left_out} tile(s) of the scope left out (their CEMS: 'measure seal fetch')",
        "mode": "offline (saved packages only)" if offline else "CEMS API, then the legacy portal",
        "auth": "CEMS_AUTH set (values never shown)" if auth_headers() else "none",
        "packages": f"<= {settings['max_package_mb']:.0f} MB, <= {settings['max_packages']} per activation, "
                    f"shapefile reader {settings['shapefile_reader']}",
        "downloads": "none (offline)" if offline else
                     f"{len(to_fetch)} activation(s) to fetch, {workers} at a time; resumable (.part); a stall is "
                     f"< {settings['stall_kb']:.0f} KB in {settings['stall_s']:.0f}s, silence {settings['timeout_s']:.0f}s",
        "proxy": "-" if offline else proxy_text(),
        "refresh / force": f"{refresh} / {force}",
        "output": f"{cems_root}/<code>/, tiles/<dataset>/<key>/cems.npz, {root / 'tables' / 'provenance.csv'}",
        "errors": errors_file}, log)
    run_id = now_iso()
    summary_rows: list[dict] = []
    started = time.monotonic()

    def record_error(unit: dict, exc: BaseException) -> None:
        raise_if_environment(exc, f"labels cems {unit.get('emsr', '')}")   # it would fail every activation
        append_jsonl(errors_file, {"run": run_id, "time": now_iso(), **unit,
                                   "error": f"{type(exc).__name__}: {exc}"[:2000],
                                   "trace": "".join(traceback.format_exception(exc))[-3000:]})
        log.warning(f"{' '.join(str(v) for v in unit.values())}: {type(exc).__name__}: {exc}")

    def fetch(code: str) -> tuple[list[Path], dict]:
        out = fetch_packages(client, code, settings, refresh=refresh or force)
        log.info(fetch_line(code, out[1]))
        return out

    bar = progress(todo, desc="cems", unit="activation", position=0)
    client.transfers = Transfers(progress(total=None, desc="download", unit="B", unit_scale=True,
                                          unit_divisor=1024, leave=False, position=1) if to_fetch else None)
    prefetch = Prefetch(fetch, to_fetch, workers)
    try:
        failed_codes, failed_tiles, refusals = _run_loop(
            bar, prefetch, client, store, freeze, settings, by_code, summary_rows, record_error, refresh=refresh,
            force=force, offline=offline, table_reader=table_reader, tile_position=2 if to_fetch else 1,
            sealed=sealed)
    finally:
        stop.set()                                     # background downloads end (their .part files are kept)
        prefetch.cancel()
        client.transfers.close()
    bar.close()
    table = write_provenance(root, [c for c in by_code if c not in denied], exclude=sealed)
    log_table("CEMS activations", summary_rows, logger=log)
    counted = [c for c in refusals if c is not None]
    total = sum(c["packages"] for c in counted)
    if total:
        sealed = sum(c["deny_list"] for c in counted)
        log.info(f"packages refused for naming other activations: {total} ({sealed} with a deny-list code, always "
                 f"refused; {total - sealed} with other codes only, read when labels.cems.refuse_foreign is false)"
                 + (f"; {len(refusals) - len(counted)} activation(s) parsed before these counts were kept"
                    if len(counted) < len(refusals) else ""))
    if table["rows"]:
        log_table("provenance classes (tile x product x source rows)",
                  [{"class": k, "rows": v} for k, v in table["classes"].items()], logger=log)
    log.info(f"cems finished in {human_time(time.monotonic() - started)}; provenance {table['path']}"
             + (f"; failures in {errors_file}" if failed_codes or failed_tiles else ""))
    return {"activations": len(todo), "failed": failed_codes + failed_tiles, "failed_activations": failed_codes,
            "failed_tiles": failed_tiles, "refused": refused, "provenance_rows": table["rows"],
            "provenance": table["path"], "sealed_left_out": left_out}


def _run_loop(bar, prefetch: Prefetch, client: CemsClient, store: TileStore, freeze, settings: Mapping,
              by_code: Mapping[str, list], summary_rows: list, record_error: Callable, *, refresh: bool, force: bool,
              offline: bool, table_reader, tile_position: int,
              sealed: Iterable[str] = frozenset()) -> tuple[int, int, list]:
    """The activations of run_cems in code order: parse (taking a prefetched download), rasterise, provenance.
    Rows of `sealed` tiles (the measurement seal) kept in an activation's provenance.json or rasterised.json from
    before the seal are dropped. Returns (failed activations, failed tiles, per parsed activation its refused-package
    counts or None)."""
    sealed = frozenset(sealed)
    cems_root = client.root
    failed_codes = failed_tiles = 0
    refusals: list[Mapping | None] = []
    for code in bar:
        bar.set_postfix_str(code, refresh=False)
        folder = cems_root / code
        tiles = by_code.get(code, [])
        row = {"emsr": code, "tiles": len(tiles), "record": "", "packages": 0, "mb": 0.0, "refused": "-",
               "polygons": 0, "rasterised": 0, "status": "ok"}
        summary_rows.append(row)
        try:
            if not (refresh or force) and _reusable(folder, tiles):
                parsed = read_json(folder / "parsed.json")
                row["record"] = "parsed earlier"
            else:
                if code in prefetch:
                    bar.set_postfix_str(f"{code} (waiting for its download)")
                fetched = prefetch.result(code) if code in prefetch else None
                bar.set_postfix_str(f"{code} (parsing)")
                parsed = parse_activation(client, code, settings, refresh=refresh or force, offline=offline,
                                          table_reader=table_reader, fetched=fetched, tiles=tiles,
                                          grids=_grids(store, freeze, tiles), position=tile_position)
                bar.set_postfix_str(f"{code} (rasterising)")
                row["record"] = parsed["status"]["record"]
                row["mb"] = round(float(parsed["status"].get("mb") or 0.0), 1)
        except SealedAccessError:
            raise
        except Exception as exc:  # noqa: BLE001 - one activation failing never stops the job
            failed_codes += 1
            row["status"] = f"error: {type(exc).__name__}"
            record_error({"emsr": code}, exc)
            continue
        packages = parsed.get("packages", [])
        products = products_of(packages)
        row["packages"] = len(packages)
        counts = parsed.get("refused_counts")
        refusals.append(counts if isinstance(counts, Mapping) else None)
        if isinstance(counts, Mapping):
            row["refused"] = f"{counts['packages']} ({counts['deny_list']} deny-list)" if counts["packages"] else "0"
        row["polygons"] = sum(len(p.get("polygons", [])) for p in packages)
        prov_path = folder / "provenance.json"
        prov: dict[str, list] = {}
        for item in (read_json_or(prov_path, []) or []):
            if item.get("tile_id") not in sealed:
                prov.setdefault(item["tile_id"], []).append(item)
        fresh = row["record"] != "parsed earlier"                 # products changed: every tile again
        done_path = folder / "rasterised.json"                    # tiles burnt from these products (some have no
        done = set() if fresh or force else set(read_json_or(done_path, []) or []) | set(prov)  # provenance rows)
        done -= sealed
        pending = [t for t in tiles if force or fresh or t not in done
                   or not reference_layer_current(store, t, settings=settings)]
        inner = progress(pending, desc=code, unit="tile", leave=False, position=tile_position)
        bad, geometries = 0, {}
        for tile in inner:
            try:
                prov[tile] = rasterise_tile(store, tile, freeze.manifest_by_id[tile], code, products, settings,
                                            geometries)
                done.add(tile)
                row["rasterised"] += 1
            except Exception as exc:  # noqa: BLE001 - one tile failing never stops the activation
                bad += 1
                record_error({"emsr": code, "tile": tile}, exc)
        inner.close()
        write_json(prov_path, [r for tile in sorted(prov) for r in prov[tile]])
        write_json(done_path, sorted(done))
        failed_tiles += bad
        if bad:
            row["status"] = f"{bad} tile(s) failed"
        elif not parsed.get("complete"):
            row["status"] = "incomplete (retried next run)"
        else:
            touch_done(folder, {"packages": row["packages"], "tiles": len(tiles)})
    return failed_codes, failed_tiles, refusals


def write_provenance(corpus_root: str | Path, codes: Iterable[str], *, exclude: Iterable[str] = ()) -> dict:
    """tables/provenance.csv from the per-activation provenance files of `codes` (allowed codes only), without the
    rows of `exclude` (the measurement-sealed tiles)."""
    root = Path(corpus_root)
    exclude = frozenset(exclude)
    rows = []
    for code in sorted(set(codes), key=lambda c: int(c[4:])):
        path = root / "cems" / code / "provenance.json"
        if path.is_file():
            rows.extend(r for r in read_json(path) if r.get("tile_id") not in exclude)
    rows.sort(key=lambda r: (r["tile_id"], r["product"], r["version"], r["image_time"]))
    path = write_csv(root / "tables" / "provenance.csv", rows, PROVENANCE_COLUMNS)
    return {"path": str(path), "rows": len(rows),
            "classes": dict(sorted(collections.Counter(r["class"] for r in rows).items()))}


# ------------------------------------------------------------------ all products (mainline candidate references)
ALL_FOLDER = "all"                                   # cems/<code>/all/: every vector package of every AOI
MONIT_NUMBER = re.compile(r"MONIT(?:ORING)?[_\- ]?0*(\d+)", re.IGNORECASE)
MONIT_TOKEN = re.compile(r"MONIT(?:ORING)?[_\- ]?\d*", re.IGNORECASE)
REVISION_R = re.compile(r"(?<![A-Za-z0-9])[rR]0*(\d+)(?![A-Za-z0-9])")      # CEMS product revisions: r<n>
REVISION_LEGACY = re.compile(r"(?<![A-Za-z0-9])[vV]0*(\d+)(?![A-Za-z0-9])")  # legacy portal names: the letter v, <n>
PACKAGE_TAG = re.compile(r"_[0-9a-f]{10}(\.zip)$", re.IGNORECASE)            # package_name's URL hash
TAG_KEYS = ("aoi", "kind", "base_kind", "revision", "monit", "sensors", "s1s2")
NETWORK_GIVE_UP = 3                                  # consecutive network failures that end an activation's fetch
EARLIER = "earlier online fetch: "                   # a failure an offline parse carries from an incomplete fetch


def product_kind(product: Any) -> str:
    """The CEMS product family of a product or package name: monitoring (any 'MONIT' product), delineation (DEL,
    DELINEATION), grading (GRA, GRADING), first_estimate (FEP, FIRST), other; 'na' without a name. Port of the round-4
    tools' stage0_lib.product_kind."""
    name = str(product or "").upper()
    if not name:
        return "na"
    if "MONIT" in name:
        return "monitoring"
    if re.search(r"(^|[_\-\s])DEL([_\-\s]|$)|DELINEATION", name):
        return "delineation"
    if re.search(r"(^|[_\-\s])GRA([_\-\s]|$)|GRADING", name):
        return "grading"
    if re.search(r"(^|[_\-\s])FEP([_\-\s]|$)|FIRST", name):
        return "first_estimate"
    return "other"


def base_kind(product: Any) -> str:
    """The family a product belongs to with its monitoring marker removed (a delineation monitoring product:
    delineation); product_kind for a product that is not a monitoring one."""
    name = str(product or "")
    return product_kind(MONIT_TOKEN.sub(" ", name)) if "MONIT" in name.upper() else product_kind(name)


def monitoring_number(product: Any) -> int:
    """The monitoring number of a product name (MONIT01 -> 1, MONIT10 -> 10); 0 when it names none."""
    m = MONIT_NUMBER.search(str(product or ""))
    return int(m.group(1)) if m else 0


def revision_number(*names: Any) -> int:
    """The revision of a product (r<n>, else the legacy letter-v form) from the first name holding one, as a number
    (so r9 < r10); 0 when none does."""
    for pattern in (REVISION_R, REVISION_LEGACY):
        for name in names:
            m = pattern.search(str(name or ""))
            if m:
                return int(m.group(1))
    return 0


def aoi_of(*names: Any) -> str | None:
    """'AOI<nn>' of the first name naming an AOI (AOI<n> or the legacy EMSR<code>_<nn><NAME> form), else None."""
    for name in names:
        text = str(name or "")
        m = AOI.search(text) or LEGACY_AOI.search(text)
        if m:
            return f"AOI{int(m.group(1)):02d}"
    return None


def s1s2_source(source: Mapping) -> bool:
    """Whether a parsed source record is Sentinel-1 or Sentinel-2 imagery: sensor class s1, or optical with platform
    s2a / s2b or a Sentinel-2 / S2 name and no other optical or SAR brand in the name."""
    cls = str(source.get("sensor_class") or "")
    if cls == "s1":
        return True
    if cls != "optical":
        return False
    text = fold(source.get("name"))
    tokens = text.split()
    if any(_brand(tokens, b) for b in OPTICAL + SAR_OTHER):
        return False
    return str(source.get("platform") or "") in ("s2a", "s2b") or bool(_SENTINEL["optical"].search(text))


def package_products(package: Mapping) -> list[str]:
    """The product ids of a parsed package (polygons, domains and source tables), sorted."""
    ids = {p.get("product_id") for p in [*package.get("polygons", []), *package.get("domains", [])]}
    ids |= {s.get("product_id") for s in package.get("sources", [])}
    return sorted(str(i) for i in ids if i)


def package_source_audit(package: Mapping) -> dict:
    """Three-state audit of the existing all-post-sources S1/S2 preference; unknown never confirms it.

    Missing phase remains a candidate post source (legacy parsing), but prevents confirmation. Explicit pre /
    reference sources are outside this rule. This audits source metadata, not the truth of a flood polygon.
    """
    if "sources" not in package:
        # Legacy affirmative tags may have been produced by the old permissive phase rule.
        return {"s1s2_status": "unknown", "s1s2_reason": "source records unavailable; legacy tag not verified",
                "source_phase_missing": 0}
    post = [s for s in package.get("sources", []) if not PRE_PHASE.search(str(s.get("phase") or ""))]
    missing_phase = sum(not str(s.get("phase") or "").strip() for s in post)
    uncertain_phase = any(not POST_PHASE.search(str(s.get("phase") or "")) for s in post)
    known_other = []
    for s in post:
        if s1s2_source(s):
            continue
        tokens = fold(s.get("name")).split()
        if POST_PHASE.search(str(s.get("phase") or "")) and (
                str(s.get("sensor_class") or "") == "sar_other" or any(_brand(tokens, b) for b in OPTICAL + SAR_OTHER)):
            known_other.append(s)
    if known_other:
        status, reason = "known_other", "known non-Sentinel-1/2 post-event source"
    elif not post:
        status, reason = "unknown", "no post-event source"
    elif uncertain_phase:
        status, reason = "unknown", "source phase missing or unresolved"
    elif not all(s1s2_source(s) for s in post):
        status, reason = "unknown", "post-event sensor unresolved"
    else:
        status, reason = "confirmed_s1s2", "every post-event source confirmed Sentinel-1/2"
    return {"s1s2_status": status, "s1s2_reason": reason, "source_phase_missing": missing_phase}


def package_tags(package: Mapping, name: str | None = None) -> dict:
    """{aoi, kind, base_kind, revision, monit, sensors, s1s2} of a parsed package. The names read are the package's
    file name (`name`, else package['file'], else package['package']) and then its product ids; kind, monitoring
    number and revision are taken from the first that holds them (numbers compared as numbers). sensors: the sensor
    classes of its post-event sources (pre-event / reference ones left out); s1s2: there is one and every one is
    Sentinel-1 or Sentinel-2 imagery (s1s2_source)."""
    name = str(name or package.get("file") or package.get("package") or "")
    ids = package_products(package)
    versions = sorted({str(p.get("version")) for p in [*package.get("polygons", []), *package.get("domains", []),
                                                       *package.get("sources", [])] if p.get("version")})
    kind, base = product_kind(name), base_kind(name)
    if kind in ("other", "na"):
        kinds = {product_kind(i) for i in ids} - {"other", "na"}
        if len(kinds) == 1:
            kind = kinds.pop()
            bases = {base_kind(i) for i in ids if product_kind(i) == kind}
            base = bases.pop() if len(bases) == 1 else kind
    monit = monitoring_number(name) or next((monitoring_number(i) for i in ids if monitoring_number(i)), 0)
    if kind == "monitoring" and not monit:
        monit = 1
    aoi = aoi_of(name)
    if aoi is None:
        found = {aoi_of(i) for i in ids} - {None}
        aoi = found.pop() if len(found) == 1 else (Path(name).stem or "AOI?")
    post = [s for s in package.get("sources", []) if not PRE_PHASE.search(str(s.get("phase") or ""))]
    return {"aoi": aoi, "kind": kind, "base_kind": base, "revision": revision_number(name, *ids, *versions),
            "monit": int(monit), "sensors": sorted({str(s.get("sensor_class") or "unknown") for s in post}),
            "s1s2": bool(post) and package_source_audit(package)["s1s2_status"] == "confirmed_s1s2"}


def masked_map(products: Mapping[tuple, Mapping], grid: Grid, code: np.ndarray, exclude_classes: Sequence[str],
               *, geometries: dict | None = None) -> np.ndarray | None:
    """(H, W) bool: the pixels rasterise_products(products, grid, exclude_classes=..., exclude_mode='mask') took out
    of the reference, given its output `code`: those it turned from AOI (their code in the dry exclusion) to outside.
    The mask only changes AOI pixels under a polygon of an excluded class, so they are the outside pixels of `code`
    under such a polygon and inside an AOI layer of a product (the same _on_grid / _burn tests as
    rasterise_products): two burns instead of a second, dry, rasterisation of every polygon. None when nothing can be
    masked (no excluded class, no trace polygon or no AOI on the grid)."""
    if not exclude_classes:
        return None
    cache: dict = {}
    traces, aois, unknown_hydro = [], [], []
    for item in products.values():
        dropped = [p for p in item["polygons"] if flood_class_excluded(_polygon_class_text(p), exclude_classes)]
        traces += [g for _, g in _on_grid(dropped, grid, cache, geometries)]
        aois += [g for _, g in _on_grid([d for d in item["domains"] if d["layer_kind"] == "aoi"], grid, cache,
                                        geometries)]
        unknown_items = [d for d in item["domains"] if d["layer_kind"] == "hydro"
                         and hydro_decision(d.get("fields"))["decision"] == "unknown"]
        unknown_hydro += [g for _, g in _on_grid(unknown_items, grid, cache, geometries)]
    if not traces or not aois:
        return None
    # These pixels already stayed unknown in the dry-exclusion pass: do not
    # misattribute uncertainty from an unqualified hydro type to trace masking.
    return (_burn(traces, grid) & _burn(aois, grid) & (np.asarray(code) == CEMS_OUTSIDE)
            & ~_burn(unknown_hydro, grid))


def masked_pixels(products: Mapping[tuple, Mapping], grid: Grid, code: np.ndarray, exclude_classes: Sequence[str],
                  *, geometries: dict | None = None) -> int:
    """How many pixels the mask took out of the reference (masked_map)."""
    mask = masked_map(products, grid, code, exclude_classes, geometries=geometries)
    return 0 if mask is None else int(mask.sum())


def all_package_groups(links: Sequence[str], limit: int) -> tuple[dict[str, list[str]], list[str], int, int]:
    """({AOI group: every package link of it, best first}, AOI groups left out over `limit`, whole-activation bundles
    skipped, map links skipped): the grouping of package_groups without its FALLBACKS cut (map packages dropped; a
    bundle only when the record links no per-AOI package)."""
    maps = sum(1 for u in links if is_map(file_name(u)))
    groups = _groups(links)
    single = {aoi: items for aoi, items in groups.items() if not all(BUNDLE.search(n) for _, n, _ in items)}
    skipped = len(groups) - len(single) if single else 0
    picks = sorted((items[0][0], aoi, [u for _, _, u in items]) for aoi, items in (single or groups).items())
    return ({aoi: urls for _, aoi, urls in picks[:limit]}, sorted(a for _, a, _ in picks[limit:]), skipped, maps)


def _sha256(path: Path, known: Mapping | None) -> str:
    """sha256 of a zip, reused from its index entry when size and mtime still match."""
    stat = path.stat()
    if known and known.get("sha256") and known.get("bytes") == stat.st_size and known.get("mtime_ns") == \
            stat.st_mtime_ns:
        return str(known["sha256"])
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _zip_entry(path: Path, url: str | None, aoi: str | None, index: Mapping, *, manual: bool) -> dict:
    stat = path.stat()
    return {"zip": path.name, "path": path, "url": url, "aoi": aoi,
            "file": file_name(url) if url else (path.name if manual else PACKAGE_TAG.sub(r"\1", path.name)),
            "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": _sha256(path, index.get(path.name)),
            "manual": manual}


def _obtain(client: CemsClient, url: str, dest: Path, code: str) -> str:
    """'kept' (already in all/packages), 'linked' (the same package downloaded by 'labels cems', linked or copied)
    or 'downloaded' (client.download: gate, URL, cap and zip checks)."""
    code = client.gate.check(code)
    if dest.is_file() and dest.stat().st_size > 0:
        return "kept"
    if not names_only(url, code):
        raise SealedAccessError(f"refused: a URL that does not name {code} alone ({url[:120]})")
    single = client.root / code / "packages" / dest.name
    if single.is_file() and single.stat().st_size > 0 and not dest.with_name(dest.name + ".part").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        tmp.unlink(missing_ok=True)
        try:
            os.link(single, tmp)
        except OSError:
            shutil.copy2(single, tmp)
        os.replace(tmp, dest)
        return "linked"
    client.download(url, dest, code)
    return "downloaded"


def _tick(bar, lock: threading.Lock | None, n: int) -> None:
    if bar is not None and n:
        with lock or contextlib.nullcontext():
            bar.update(n)


def _earlier_failures(folder: Path) -> list[str]:
    """The failures an offline parse of cems/<code>/all/ must carry (it cannot see the record, so it never turns an
    incomplete fetch into a complete one): every failure of an earlier incomplete online parse, and those an earlier
    incomplete offline parse carried itself; each prefixed EARLIER once. From parsed.state.json, else (a state file
    written before it kept them) parsed.json."""
    state = None
    for path in (folder / "parsed.state.json", folder / "parsed.json"):
        value = read_json_or(path) if path.is_file() else None
        if isinstance(value, Mapping) and "failed" in value:
            state = value
            break
    if state is None or state.get("complete"):
        return []
    online = state["online"] if "online" in state else (state.get("status") or {}).get("record") != "offline"
    failed = [str(f) for f in state.get("failed") or []]
    return [(f if f.startswith(EARLIER) else EARLIER + f)[:300] for f in failed if online or f.startswith(EARLIER)]


def fetch_all_packages(client: CemsClient, code: str, settings: Mapping, *, refresh: bool = False,
                       offline: bool = False, bar=None, lock: threading.Lock | None = None) -> tuple[list[dict], dict]:
    """Every vector package of every AOI group of one activation (all_package_groups; at most max_packages groups)
    in cems/<code>/all/packages/, plus the zips placed by hand in cems/<code>/manual/. Every package is tried (one that
    cannot be had is recorded in status['failed'] and tried again next run; after NETWORK_GIVE_UP network failures in
    a row the rest of the activation waits for the next run). Offline: the zips already there, and in
    status['failed'] the failures of an earlier incomplete fetch (_earlier_failures: an offline parse never marks an
    incomplete fetch complete, so the next online run fetches what is missing). Returns (entries {zip, path, url,
    file, aoi, bytes, mtime_ns, sha256, manual}, status); packages.json keeps the entries."""
    code = client.gate.check(code)
    folder = client.root / code
    target = folder / ALL_FOLDER / "packages"
    index_path = folder / ALL_FOLDER / "packages.json"
    index = {e["zip"]: e for e in (read_json_or(index_path, []) or []) if isinstance(e, Mapping) and e.get("zip")}
    status = {"record": "offline", "links": 0, "maps_skipped": 0, "aois": 0, "packages": 0, "left_aois": [],
              "bundles_skipped": 0, "manual": 0, "failed": [], "kept": 0, "linked": 0, "downloaded": 0, "mb": 0.0,
              "seconds": 0.0}
    started = time.monotonic()
    entries: list[dict] = []
    if not offline:
        record, status["record"] = client.record(code, refresh=refresh)
        if record is None and "FAIL" in status["record"]:         # no answer (not 'no products'): retried next run
            status["failed"].append(f"record: {status['record']}"[:300])
        links = record_links(record, code) if record else []
        groups, left, skipped, maps = all_package_groups(links, int(settings["max_packages"]))
        todo = [(aoi, url) for aoi, urls in groups.items() for url in urls]
        status.update(links=len(links), maps_skipped=maps, aois=len(groups), packages=len(todo), left_aois=left,
                      bundles_skipped=skipped)
        if bar is not None:
            with lock or contextlib.nullcontext():
                bar.total = (bar.total or 0) + len(todo)
                bar.refresh()
        network_failures = 0
        for i, (aoi, url) in enumerate(todo):
            if network_failures >= NETWORK_GIVE_UP:
                status["failed"] += [f"{file_name(u)}: not tried after {network_failures} network failures in a row"
                                     for _, u in todo[i:]]
                _tick(bar, lock, len(todo) - i)
                break
            dest = target / package_name(url)
            how = None
            try:
                how = _obtain(client, url, dest, code)
            except (ValueError, HttpError) as exc:              # this package cannot be had now: the next one
                status["failed"].append(f"{file_name(url)}: {type(exc).__name__}: {exc}"[:300])
                server = isinstance(exc, HttpError) and (exc.code >= 500 or exc.code == 429)
                network_failures = network_failures + 1 if server else 0
            except TRANSIENT as exc:
                status["failed"].append(f"{file_name(url)}: {type(exc).__name__}: {exc}"[:300])
                network_failures += 1
            _tick(bar, lock, 1)
            if how is None:
                continue
            network_failures = 0
            status[how] += 1
            if how == "downloaded":
                status["mb"] = round(status["mb"] + dest.stat().st_size / 1e6, 3)
            entries.append(_zip_entry(dest, url, aoi, index, manual=False))
    else:
        if target.is_dir():
            for path in sorted(target.glob("*.zip")):
                known = index.get(path.name) or {}
                entries.append(_zip_entry(path, known.get("url"), known.get("aoi"), index, manual=False))
        status["failed"] += _earlier_failures(folder / ALL_FOLDER)
    manual = _local_zips(folder, code)
    status["manual"] = len(manual)
    entries += [_zip_entry(p, None, None, index, manual=True) for p in manual]
    kept = {e["zip"]: {k: v for k, v in e.items() if k != "path"} for e in entries if not e["manual"]}
    for name, entry in index.items():
        if name not in kept and (target / name).is_file():
            kept[name] = dict(entry)
    if kept or index_path.is_file():
        write_json(index_path, [kept[k] for k in sorted(kept)])
    status["seconds"] = round(time.monotonic() - started, 1)
    return entries, status


def parse_all_packages(client: CemsClient, code: str, settings: Mapping, fetched: tuple[list[dict], dict], *,
                       offline: bool = False, tiles: Sequence[str] | None = None,
                       grids: Sequence[Grid] | None = None, table_reader=None, position: int | None = None) -> dict:
    """Screen and parse every zip fetch_all_packages returned (open_package: refusals as in parse_activation; with
    the grids of the activation's tiles only polygons meeting one of them are kept) and write
    cems/<code>/all/parsed.json = {activation, packages: [PACKAGE + {file, url, zip, sha256, bytes, manual} + TAG_KEYS],
    status, failed, refused, refused_counts, complete, parsed, window} with its state file parsed.state.json.
    RuntimeError, after writing them, when packages failed and none could be parsed."""
    code = client.gate.check(code)
    folder = client.root / code / ALL_FOLDER
    entries, status = fetched
    window = tile_window(grids) if grids else None
    packages, failed, refused, notes = [], list(status.get("failed") or []), [], []
    bar = progress(entries, desc=f"{code} parse", unit="package", leave=False, position=position)
    for entry in bar:
        archive = Path(entry["path"])
        try:
            package = open_package(archive, code, client.gate, settings, manual=bool(entry["manual"]),
                                   table_reader=table_reader, window=window, notes=notes)
        except SealedAccessError:
            raise
        except Exception as exc:  # noqa: BLE001 - one package's failure is recorded, the others are read
            raise_if_environment(exc, f"CEMS {code}")
            failed.append(f"{entry['file']}: {type(exc).__name__}: {exc}"[:300])
            continue
        if package is None:
            note = notes[-1] if notes and notes[-1]["package"] == archive.name else {"other": "?", "deny_list": "?"}
            refused.append(f"{entry['file']}: names {note['other']} other activation code(s), {note['deny_list']} on "
                           f"the deny-list; not read")
            continue
        package.update({k: entry[k] for k in ("file", "url", "zip", "sha256", "bytes", "manual")})
        package.update(package_tags(package, entry["file"]))
        packages.append(package)
    bar.close()
    packages.sort(key=lambda p: (str(p["aoi"]), str(p["file"]), str(p["zip"])))
    complete = not failed and (bool(packages) or not offline)
    counts = {"packages": len(notes), "deny_list": sum(1 for n in notes if n["deny_list"])}
    kinds = dict(sorted(collections.Counter(str(p["kind"]) for p in packages).items()))
    parsed = {"activation": code, "packages": packages, "status": status, "failed": failed, "refused": refused,
              "refused_counts": counts, "complete": complete, "parsed": now_iso(),
              "aois": sorted({str(p["aoi"]) for p in packages}), "kinds": kinds}
    if window is not None:
        parsed["window"] = {"tiles": sorted(tiles or [])}
    folder.mkdir(parents=True, exist_ok=True)
    state = folder / "parsed.state.json"
    state.unlink(missing_ok=True)
    write_json(folder / "parsed.json", parsed, compact=True)
    write_json(state, {"complete": complete, "window": parsed.get("window"), "refused_counts": counts,
                       "parsed": parsed["parsed"], "packages": len(packages), "aois": parsed["aois"],
                       "kinds": kinds, "failed": failed, "online": status.get("record") != "offline"})
    if not packages and failed:
        raise RuntimeError(f"no package parsed ({len(failed)} failure(s), first: {failed[0]})")
    return parsed


def all_line(code: str, status: Mapping, parsed: Mapping | None) -> str:
    """One log line on what the all-products fetch and parse did for an activation."""
    parts = [f"{code}: record {status.get('record', '-')}",
             f"{status.get('packages', 0)} vector package(s) of {status.get('aois', 0)} AOI(s) from "
             f"{status.get('links', 0)} link(s) ({status.get('maps_skipped', 0)} map(s) skipped)"]
    if status.get("kept") or status.get("linked"):
        parts.append(f"{status.get('kept', 0)} already here, {status.get('linked', 0)} linked from packages/")
    if status.get("downloaded"):
        seconds = max(float(status.get("seconds") or 0), 1e-3)
        parts.append(f"{status['downloaded']} downloaded ({float(status['mb']):.1f} MB in {human_time(seconds)})")
    if status.get("manual"):
        parts.append(f"{status['manual']} placed by hand")
    if parsed is not None:
        kinds = ", ".join(f"{k} {v}" for k, v in (parsed.get("kinds") or {}).items()) or "none"
        parts.append(f"parsed {len(parsed.get('packages', []))} ({kinds})")
        if parsed.get("refused"):
            parts.append(f"{len(parsed['refused'])} refused for naming other activations")
        if parsed.get("failed"):
            parts.append(f"{len(parsed['failed'])} failed (first: {parsed['failed'][0][:160]})")
    elif status.get("failed"):
        parts.append(f"{len(status['failed'])} failed (first: {status['failed'][0][:160]})")
    if status.get("left_aois"):
        parts.append(f"{len(status['left_aois'])} AOI(s) over max_packages left out")
    return "; ".join(parts)


def run_cems_all(ctx, scope: str = "pilot", *, codes: Sequence[str] | None = None, offline: bool = False,
                 force: bool = False, workers: int | None = None, log: Callable[[str], None] | None = print,
                 refresh: bool = False, opener: Opener | None = None, table_reader=None,
                 sleep: Callable[[float], None] | None = None) -> dict:
    """The all-products fetch of the DEV/COMPARE activations in `scope` (module docstring, 'All products'): for each
    activation the gate allows (deny-list incl. the measurement seal), every vector package of every AOI into
    cems/<code>/all/packages/ and cems/<code>/all/parsed.json. Downloads run on `workers` background threads (default
    labels.cems.workers) ahead of the parse loop; bars per activation, per package (downloads and parsing) and bytes;
    one `log` line per activation. Resumable: an activation whose all/parsed.json is complete for its tiles is not
    fetched again unless refresh or force, downloaded zips are kept, .part files resumed. Never writes parsed.json,
    the 'cems' layer or provenance. Tiles of the measurement seal are in no tile set or parse window (request_codes;
    a count only). Returns {'activations', 'fetched', 'parsed', 'reused', 'packages', 'incomplete', 'failed',
    'refused', 'errors', 'sealed_left_out'}."""
    say = log or (lambda text: None)
    logger = get_logger("labels")
    settings = cems_settings(ctx.cfg)
    workers = int(settings["workers"] if workers is None else workers)
    if workers < 1:
        raise ConfigError("--workers must be >= 1")
    root = Path(ctx.corpus_root)
    freeze = ctx.freeze
    store = TileStore(root, guard=None)                           # never reads labels
    denied = deny_list(freeze, root, cfg=ctx.cfg)
    sealed = measure_sealed_tiles(root, freeze, ctx.cfg)
    by_code = request_codes(freeze, scope, corpus_root=root, exclude=sealed)      # measurement-sealed tiles left out
    left_out = sealed_left_out(freeze, scope, corpus_root=root, exclude=sealed)
    gate = CodeGate([c for c in by_code if c not in denied], denied)
    refused, todo = 0, []
    for raw in (list(codes) if codes else list(by_code)):
        try:
            todo.append(gate.check(raw))
        except SealedAccessError as exc:
            refused += 1
            logger.error(str(exc))
    todo = sorted(set(todo), key=lambda c: int(c[4:]))
    cems_root = root / "cems"
    errors_file = root / "build" / "cems_all_errors.jsonl"
    to_fetch = [] if offline else [c for c in todo if refresh or force
                                   or not _reusable(cems_root / c / ALL_FOLDER, by_code.get(c, []))]
    stop = threading.Event()
    client = CemsClient(cems_root, gate, settings, opener=opener, sleep=sleep, stop=stop)
    banner("labels cems --all-products: every vector package of every AOI (candidate references)", {
        "freeze": freeze.freeze_id, "scope": scope,
        "activations": f"{len(todo)} to process ({len(by_code)} with tiles in scope; deny-list of {len(denied)} "
                       f"code(s) never requested; {refused} refused)",
        "tiles": sum(len(by_code.get(c, [])) for c in todo),
        "measurement seal": f"{left_out} tile(s) of the scope left out (their CEMS: 'measure seal fetch')",
        "mode": "offline (packages already in all/packages or manual/)" if offline else
                "CEMS API, then the legacy portal; every vector package of each AOI (maps skipped)",
        "packages": f"<= {settings['max_package_mb']:.0f} MB each, <= {settings['max_packages']} AOI(s) per activation",
        "downloads": "none (offline)" if offline else f"{len(to_fetch)} activation(s) to fetch, {workers} at a time; "
                                                      f"resumable (.part)",
        "proxy": "-" if offline else proxy_text(),
        "refresh / force": f"{refresh} / {force}",
        "output": f"{cems_root}/<code>/{ALL_FOLDER}/ (parsed.json and the 'cems' layer untouched)",
        "errors": errors_file}, logger)
    run_id = now_iso()
    rows: list[dict] = []
    started = time.monotonic()
    out = {"activations": len(todo), "fetched": len(to_fetch), "parsed": 0, "reused": 0, "packages": 0,
           "incomplete": 0, "failed": 0, "refused": refused, "errors": str(errors_file), "sealed_left_out": left_out}
    lock = threading.Lock()
    package_bar = progress(total=0, desc="packages", unit="package", leave=False, position=1) if to_fetch else None

    def fetch(code: str) -> tuple[list[dict], dict]:
        return fetch_all_packages(client, code, settings, refresh=refresh or force, bar=package_bar, lock=lock)

    bar = progress(todo, desc="cems all", unit="activation", position=0)
    client.transfers = Transfers(progress(total=None, desc="download", unit="B", unit_scale=True,
                                          unit_divisor=1024, leave=False, position=2) if to_fetch else None)
    prefetch = Prefetch(fetch, to_fetch, workers)
    try:
        for code in bar:
            bar.set_postfix_str(code, refresh=False)
            folder = cems_root / code / ALL_FOLDER
            tiles = by_code.get(code, [])
            row = {"emsr": code, "tiles": len(tiles), "record": "", "aois": 0, "packages": 0, "mb": 0.0,
                   "kinds": "", "status": "ok"}
            rows.append(row)
            status: Mapping = {}
            try:
                if not (refresh or force) and _reusable(folder, tiles):
                    state = read_json_or(folder / "parsed.state.json", {}) or {}
                    row.update(record="parsed earlier", packages=int(state.get("packages") or 0),
                               aois=len(state.get("aois") or []),
                               kinds=" ".join(f"{k}:{v}" for k, v in (state.get("kinds") or {}).items()))
                    out["reused"] += 1
                    out["packages"] += row["packages"]
                    say(f"{code}: all products parsed earlier ({row['packages']} package(s) of {row['aois']} AOI(s): "
                        f"{row['kinds'] or 'none'}); --force fetches the record and parses again")
                    continue
                if code in prefetch:
                    bar.set_postfix_str(f"{code} (waiting for its downloads)")
                    fetched = prefetch.result(code)
                else:
                    fetched = fetch_all_packages(client, code, settings, offline=True)
                status = fetched[1]
                if offline and not fetched[0]:                  # nothing here: no empty all/parsed.json is written
                    out["incomplete"] += 1
                    row["status"] = "no package here (offline)"
                    say(f"{code}: no package in {ALL_FOLDER}/packages or manual/ (offline); nothing written")
                    continue
                bar.set_postfix_str(f"{code} (parsing)")
                parsed = parse_all_packages(client, code, settings, fetched, offline=offline, tiles=tiles,
                                            grids=_grids(store, freeze, tiles), table_reader=table_reader,
                                            position=3 if to_fetch else 1)
            except SealedAccessError:
                raise
            except Exception as exc:  # noqa: BLE001 - one activation failing never stops the job
                raise_if_environment(exc, f"labels cems --all-products {code}")
                out["failed"] += 1
                row["status"] = f"error: {type(exc).__name__}"
                append_jsonl(errors_file, {"run": run_id, "time": now_iso(), "emsr": code,
                                           "error": f"{type(exc).__name__}: {exc}"[:2000],
                                           "trace": "".join(traceback.format_exception(exc))[-3000:]})
                say(f"{all_line(code, status, None)}; error {type(exc).__name__}: {str(exc)[:200]}")
                continue
            out["parsed"] += 1
            out["packages"] += len(parsed["packages"])
            row.update(record=status.get("record", ""), aois=len(parsed["aois"]), packages=len(parsed["packages"]),
                       mb=round(float(status.get("mb") or 0.0), 1),
                       kinds=" ".join(f"{k}:{v}" for k, v in parsed["kinds"].items()))
            if not parsed["complete"]:
                out["incomplete"] += 1
                row["status"] = "incomplete (retried next run)"
            say(all_line(code, status, parsed))
    finally:
        stop.set()                                     # background downloads end (their .part files are kept)
        prefetch.cancel()
        client.transfers.close()
        if package_bar is not None:
            package_bar.close()
    bar.close()
    log_table("CEMS all products", rows, logger=logger)
    logger.info(f"cems all products finished in {human_time(time.monotonic() - started)}: {out['parsed']} parsed, "
                f"{out['reused']} parsed earlier, {out['packages']} package(s), {out['incomplete']} incomplete, "
                f"{out['failed']} failed, {out['refused']} refused" + (f"; failures in {errors_file}"
                                                                       if out["failed"] else ""))
    return out


# ------------------------------------------------------------------ the isolated fetch (measurement seal)
def window_state(folder: str | Path, tiles: Sequence[str]) -> str:
    """The state of a parsed.json folder (cems/<code>/ or its all/) for `tiles`: 'complete' (complete and parsed for
    every one of them: _reusable), 'incomplete' (parsed for them, but a download or package failed), 'missing' (no
    parsed.json, or one parsed for another tile window)."""
    folder = Path(folder)
    state = _parse_state(folder)
    if state is None:
        return "missing"
    window = state.get("window")
    if isinstance(window, Mapping) and not set(tiles) <= set(window.get("tiles") or ()):
        return "missing"
    return "complete" if state["complete"] else "incomplete"


def fetch_isolated(ctx, windows: Mapping[str, Sequence[str]], *, cems_root: str | Path, gate: CodeGate,
                   all_products: bool = True, offline: bool = False, refresh: bool = False,
                   workers: int | None = None, opener: Opener | None = None, table_reader=None,
                   sleep: Callable[[float], None] | None = None) -> dict[str, dict]:
    """Download and parse the CEMS packages of the activations of `windows` ({code: tiles}: an explicit tile
    window per activation) into `cems_root` (<cems_root>/<code>/: record.json, packages/, manual/, parsed.json; and,
    when all_products, all/packages/ and all/parsed.json), in the formats of parse_activation and
    parse_all_packages, each parsed with the window of its own tiles only. `gate` decides every code (the caller's:
    for the measurement seal its codes are allowed and the base deny-list holds). Nothing is rasterised: no store
    layer, no tables/provenance.csv, no build/*_errors.jsonl (failures stay in the parsed files' 'failed' lists and in
    the returned states). Resumable: a part complete for its window is kept unless refresh (downloads kept, .part
    files resumed); an incomplete one is fetched again. Activations run on `workers` threads (default
    labels.cems.workers). Returns {code: {'tiles', 'parsed', 'all' (complete | incomplete | reused | failed |
    missing | skipped), 'error' (type names)}}."""
    from concurrent.futures import ThreadPoolExecutor
    settings = cems_settings(ctx.cfg)
    workers = int(settings["workers"] if workers is None else workers)
    if workers < 1:
        raise ConfigError("--workers must be >= 1")
    cems_root = Path(cems_root)
    windows = {normalise_code(c): sorted({str(t) for t in tiles}) for c, tiles in windows.items()}
    freeze = ctx.freeze
    store = TileStore(ctx.corpus_root, guard=None)               # tile grids only (native meta): label-free
    stop = threading.Event()
    client = CemsClient(cems_root, gate, settings, opener=opener, sleep=sleep, stop=stop)

    def one(code: str) -> tuple[str, dict]:
        code = gate.check(code)
        tiles = windows[code]
        grids = _grids(store, freeze, tiles)
        folder = cems_root / code
        out: dict[str, Any] = {"tiles": len(tiles), "parsed": "missing", "all": "skipped", "error": []}
        if not refresh and _reusable(folder, tiles):
            out["parsed"] = "reused"
        else:
            try:
                parsed = parse_activation(client, code, settings, refresh=refresh, offline=offline,
                                          table_reader=table_reader, tiles=tiles, grids=grids)
                out["parsed"] = "complete" if parsed.get("complete") else "incomplete"
            except SealedAccessError:
                raise
            except Exception as exc:  # noqa: BLE001 - recorded (type only), the other activations go on
                raise_if_environment(exc, "CEMS fetch")
                out["parsed"] = "failed"
                out["error"].append(type(exc).__name__)
        if all_products:
            every = folder / ALL_FOLDER
            if not refresh and _reusable(every, tiles):
                out["all"] = "reused"
            else:
                try:
                    fetched = fetch_all_packages(client, code, settings, refresh=refresh, offline=offline)
                    if offline and not fetched[0]:
                        out["all"] = "missing"
                    else:
                        parsed = parse_all_packages(client, code, settings, fetched, offline=offline, tiles=tiles,
                                                    grids=grids, table_reader=table_reader)
                        out["all"] = "complete" if parsed.get("complete") else "incomplete"
                except SealedAccessError:
                    raise
                except Exception as exc:  # noqa: BLE001 - recorded (type only)
                    raise_if_environment(exc, "CEMS fetch")
                    out["all"] = "failed"
                    out["error"].append(type(exc).__name__)
        return code, out

    codes = sorted(windows, key=lambda c: int(c[4:]))
    results: dict[str, dict] = {}
    try:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(codes) or 1))) as pool:
            for code, out in pool.map(one, codes):
                results[code] = out
    finally:
        stop.set()
    return results
