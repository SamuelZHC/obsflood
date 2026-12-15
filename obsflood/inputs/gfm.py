"""The Copernicus Global Flood Monitoring (GFM) per-scene products on the tile grids (port of the archived round-3
stage-0 GFM tool: fetch, freeze and status; the tile files, FROZEN.json and fetch_log.csv keep their format and
place, so an existing cache stays valid).

fetch   per DEV tile of the scope (pilot | dev, --tiles-from, --datasets, --limit) with a unified layer: the items of
        inputs.gfm.collection (STAC inputs.gfm.stac_url; the environment variables GFM_STAC / GFM_COLLECTION override
        them) whose footprint meets the tile and whose datetime lies within inputs.gfm.days of the unified post pass;
        assets whose key matches a pattern (name=regex; default the ensemble product: flood =
        ensemble_flood_extent, likelihood = ensemble_likelihood, exclusion, refwater, flags; inputs.gfm.assets adds
        or replaces patterns) are read window by window over HTTP (only the COG blocks under the tile; --download or
        inputs.gfm.download instead downloads each whole file once into <cache_root>/stage0/gfm/raw/<item>/<key>.tif,
        resumable: the fallback when GDAL range reads fail through the proxy) and cut onto the tile grid (nearest;
        only items within inputs.gfm.same_pass_minutes of the post pass, i.e. slices of the same acquisition,
        nearest first, later slices filling only where the earlier are nodata) into
        <cache_root>/stage0/gfm/tiles/<dataset>/<key>.npz (uint8, 255 = nodata) with the item ids, datetimes and
        offsets in its meta (hrefs without their query: signatures and tokens are never written). A tile without
        an item is recorded in fetch_log.csv and skipped; a tile file that exists is kept while its meta post is
        the tile's post pass (else it is stale and rebuilt; force rebuilds it anyway); a rebuild (forced or stale)
        that finds no item, no same-pass item or no matching asset removes the old tile file (fetch_log 'dropped'),
        so coverage and the freeze never count a product the current search does not support.
        A fetch that runs to the end over the whole scope (no --limit, --tiles-from or --datasets, not interrupted)
        writes fetch_done_<scope>.json; Ctrl+C cancels the queued tiles and keeps those already cut.
freeze  sha256 of every raw and tile file -> <cache_root>/stage0/gfm/FROZEN.json ({frozen_at, files, sha256});
        refused before a complete fetch of the scope unless a partial reason is given; a fetch is refused while
        FROZEN.json exists unless an unfreeze reason is given (both reasons are appended to FROZEN.log).
status  the share of the scope's tiles (DON tiles separately) holding a GFM tile file, the freeze and the complete
        fetches.
Authentication: an optional bearer token from the environment variable GFM_TOKEN is sent to the STAC host only and
never printed. Only DEV tiles are requested; label-free (the store is opened without a label guard).

    python -m obsflood --config configs/mainline.yaml inputs fetch --layers gfm --scope pilot [--freeze
        [--partial REASON]] [--unfreeze REASON] [--download] [--force] [--tiles-from FILE] [--workers 4]
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import traceback
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from ..config import get
from ..console import banner, progress
from ..io import load_npz, save_npz
from ..measure.common import DON
from .jrc import (LOG, download, keyed_path, label_free_store, post_pass_date, route, select_tiles, tile_bounds)

KIND = "gfm"
DEFAULT_STAC = "https://stac.eodc.eu/api/v1"
DEFAULT_COLLECTION = "GFM"
# the GFM ensemble product (the official output; dlr_ / list_ / tuw_ are its three single-algorithm members)
DEFAULT_ASSETS = {"flood": r"^ensemble_flood_extent$", "likelihood": r"^ensemble_likelihood$",
                  "exclusion": r"^exclusion_mask$", "refwater": r"^reference_water_mask$",
                  "flags": r"^advisory_flags$"}
SAME_PASS_MINUTES = 30.0           # items used for a tile: slices of the post pass's own acquisition
GFM_DIR = "gfm"
NODATA = 255
TIMEOUT = 60.0


# ------------------------------------------------------------------ STAC
class Stac:
    """A minimal STAC API client (root, collections, item search with paging) through urllib (HTTPS_PROXY is used)."""

    def __init__(self, root: str, *, token: str | None = None, timeout: float = TIMEOUT,
                 opener: Callable | None = None):
        self.root = root.rstrip("/")
        self.host = urllib.parse.urlsplit(self.root).hostname or ""
        self.token = token
        self.timeout = timeout
        self.opener = opener or urllib.request.urlopen

    def _request(self, url: str, payload: Mapping | None = None) -> dict:
        headers = {"Accept": "application/json", "User-Agent": "obsflood-inputs"}
        if self.token and (urllib.parse.urlsplit(url).hostname or "") == self.host:
            headers["Authorization"] = f"Bearer {self.token}"
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
        with self.opener(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get(self, path: str = "") -> dict:
        return self._request(f"{self.root}/{path.lstrip('/')}" if path else self.root)

    def search(self, collection: str, bbox: Sequence[float], start: datetime, end: datetime,
               limit: int = 100, max_pages: int = 20) -> list[dict]:
        """Items of `collection` meeting bbox within [start, end] (POST /search, GET on 405; 'next' links followed)."""
        when = f"{_iso(start)}/{_iso(end)}"
        payload = {"collections": [collection], "bbox": [float(b) for b in bbox], "datetime": when, "limit": limit}
        try:
            page = self._request(f"{self.root}/search", payload)
        except urllib.error.HTTPError as error:
            if error.code not in (405, 501):
                raise
            query = urllib.parse.urlencode({"collections": collection, "bbox": ",".join(str(b) for b in bbox),
                                            "datetime": when, "limit": limit})
            page = self._request(f"{self.root}/search?{query}")
        items = list(page.get("features") or [])
        for _ in range(max_pages - 1):
            nxt = next((link for link in page.get("links") or [] if link.get("rel") == "next"), None)
            if not nxt:
                break
            body = nxt.get("body") if str(nxt.get("method", "GET")).upper() == "POST" else None
            page = self._request(nxt["href"], body)
            items += list(page.get("features") or [])
        return items


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def item_time(item: Mapping) -> datetime | None:
    props = item.get("properties") or {}
    text = props.get("datetime") or props.get("start_datetime")
    if not text:
        return None
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None


def match_assets(item: Mapping, patterns: Mapping[str, str]) -> dict[str, tuple[str, str]]:
    """{name: (asset key, href)} of the first asset key matching each pattern (case-insensitive)."""
    out = {}
    assets = item.get("assets") or {}
    for name, pattern in patterns.items():
        rx = re.compile(pattern, re.IGNORECASE)
        for key in sorted(assets):
            if rx.search(key) and assets[key].get("href"):
                out[name] = (key, assets[key]["href"])
                break
    return out


def safe_href(href: str) -> str:
    """The href without its query (signatures and tokens are never written to a file)."""
    parts = urllib.parse.urlsplit(href)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


# ------------------------------------------------------------------ settings and paths
def gfm_settings(cfg: Mapping) -> dict:
    """stac_url, collection, days, same_pass_minutes, asset patterns and download (whole files instead of COG
    windows) (inputs.gfm; GFM_STAC / GFM_COLLECTION override the first two)."""
    patterns = dict(DEFAULT_ASSETS)
    patterns.update({str(k): str(v) for k, v in (get(cfg, "inputs.gfm.assets", {}) or {}).items()})
    return {"stac_url": os.environ.get("GFM_STAC") or str(get(cfg, "inputs.gfm.stac_url", DEFAULT_STAC)),
            "collection": os.environ.get("GFM_COLLECTION") or str(get(cfg, "inputs.gfm.collection",
                                                                      DEFAULT_COLLECTION)),
            "days": float(get(cfg, "inputs.gfm.days", 1.0)),
            "same_pass_minutes": float(get(cfg, "inputs.gfm.same_pass_minutes", SAME_PASS_MINUTES)),
            "patterns": patterns, "download": bool(get(cfg, "inputs.gfm.download", False))}


def gfm_root(cache_root: str | Path) -> Path:
    """<cache_root>/stage0/gfm (the folder the stage-0 tool wrote)."""
    return Path(cache_root) / "stage0" / GFM_DIR


def tile_file(root: str | Path, tile: str) -> Path:
    return keyed_path(Path(root) / "tiles", tile)


def raw_file(root: str | Path, item_id: str, name: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", item_id)
    return Path(root) / "raw" / safe / f"{name}.tif"


# ------------------------------------------------------------------ one tile
_PATH_LOCKS: dict[str, threading.Lock] = {}


def _path_lock(guard: threading.Lock, path: Path) -> threading.Lock:
    """The lock of one raw file (created under `guard`), so tiles sharing an item download it once."""
    with guard:
        return _PATH_LOCKS.setdefault(str(path), threading.Lock())


def post_datetime(store, tile: str) -> datetime | None:
    if not store.has(tile, "unified"):
        return None
    meta = load_npz(store.path(tile, "unified"), keys=[])["meta"]
    rec = meta.get("post_pass") if isinstance(meta.get("post_pass"), Mapping) else {}
    text = rec.get("datetime")
    if text:
        try:
            return datetime.fromisoformat(str(text).replace("Z", "+00:00"))
        except ValueError:
            pass
    day = post_pass_date(meta)
    return None if day is None else datetime(day.year, day.month, day.day, 12, tzinfo=timezone.utc)


def built_post(path: Path) -> str | None:
    """The post pass (ISO UTC, seconds) a GFM tile file was cut for; None when its meta does not say."""
    try:
        text = load_npz(path, keys=[])["meta"].get("post")
        return _iso(datetime.fromisoformat(str(text).replace("Z", "+00:00"))) if text else None
    except Exception:  # noqa: BLE001 - an unreadable meta cannot be judged: the file is kept
        return None


def fetch_tile(store, root: Path, stac: Stac, tile: str, *, collection: str, patterns: Mapping[str, str],
               days: float, lock: threading.Lock, downloader: Callable = download, reader: Callable | None = None,
               same_pass_minutes: float = SAME_PASS_MINUTES, remote: bool = True, force: bool = False) -> dict:
    """{'tile', 'status', ...}: the tile's items, downloads and its GFM tile file. Only items within
    same_pass_minutes of the post pass are used (slices of the same acquisition, nearest first); a tile whose
    nearest item lies further away is recorded as 'no same-pass item' with that offset. remote: read only the
    COG window under the tile over HTTP (GDAL range requests through the configured proxy); else download each
    whole file into raw/ first (an Equi7 tile of 300 km at 20 m, often hundreds of MB per asset). A tile file
    is kept unless force or stale (cut for another post pass: 'stale' in the result); a forced or stale rebuild
    that finds nothing removes it ('dropped' in the result); a failure (exception) never removes it."""
    from .read import SourceMissing, read_onto_grid
    reader = reader or read_onto_grid
    out = tile_file(root, tile)
    when = post_datetime(store, tile)
    stale = False
    if out.is_file() and not force:
        cut_for = built_post(out)
        if when is None or cut_for is None or cut_for == _iso(when):
            return {"tile": tile, "status": "kept"}
        stale = True

    def nothing(result: dict) -> dict:
        """A rebuild that found nothing: the old tile file (forced or stale) goes."""
        if stale:
            result["stale"] = True
        if out.is_file():
            out.unlink()
            result["dropped"] = True
        return result

    if when is None:
        return nothing({"tile": tile, "status": "no post date"})
    grid = store.grid(tile)
    bbox = tile_bounds(grid)
    items = stac.search(collection, bbox, when - timedelta(days=days), when + timedelta(days=days))
    items = [it for it in items if item_time(it) is not None]
    if not items:
        return nothing({"tile": tile, "status": "no item", "post": _iso(when)})
    items.sort(key=lambda it: abs((item_time(it) - when).total_seconds()))
    nearest_h = round((item_time(items[0]) - when).total_seconds() / 3600.0, 2)
    items = [it for it in items if abs((item_time(it) - when).total_seconds()) <= same_pass_minutes * 60.0]
    if not items:
        return nothing({"tile": tile, "status": "no same-pass item", "post": _iso(when),
                        "nearest_offset_hours": nearest_h})
    layers: dict[str, np.ndarray] = {}
    used = []
    for it in items:
        found = match_assets(it, patterns)
        if not found:
            continue
        rec = {"id": it.get("id"), "datetime": _iso(item_time(it)),
               "offset_hours": round((item_time(it) - when).total_seconds() / 3600.0, 2),
               "assets": {n: {"key": k, "href": safe_href(h)} for n, (k, h) in found.items()}}
        for name, (_, href) in found.items():
            if remote:
                try:
                    arr = reader(href, grid, "nearest", src_nodata=NODATA, dst_nodata=np.nan)
                except SourceMissing:
                    rec["assets"][name]["status"] = "missing"
                    continue
            else:
                path = raw_file(root, str(it.get("id")), name)
                with _path_lock(lock, path):                      # one download per file, files in parallel
                    status = downloader(href, path) if not path.is_file() else "ok"
                if status != "ok":
                    rec["assets"][name]["status"] = status
                    continue
                arr = reader(str(path), grid, "nearest", src_nodata=NODATA, dst_nodata=np.nan)
            vals = np.where(np.isfinite(arr), np.clip(np.rint(arr), 0, 254), NODATA).astype(np.uint8)
            if name not in layers:
                layers[name] = vals
            else:
                gap = layers[name] == NODATA
                layers[name][gap] = vals[gap]
        used.append(rec)
    if not layers:
        return nothing({"tile": tile, "status": "no matching asset", "items": len(items)})
    out.parent.mkdir(parents=True, exist_ok=True)
    save_npz(out, layers, meta={"post": _iso(when), "stac": stac.root, "collection": collection, "items": used,
                                "patterns": dict(patterns), "nodata": NODATA})
    return {"tile": tile, "status": "ok", "items": len(used), "layers": ",".join(sorted(layers)),
            "nearest_offset_hours": used[0]["offset_hours"] if used else None, **({"stale": True} if stale else {})}


# ------------------------------------------------------------------ freeze and status
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze_files(root: Path) -> dict:
    """FROZEN.json: sha256 of every .tif and .npz under root, and the sha256 of that listing."""
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".tif", ".npz"))
    record = {"frozen_at": _now(), "files": {str(p.relative_to(root)): sha256(p) for p in files}}
    digest = hashlib.sha256(json.dumps(record["files"], sort_keys=True).encode("utf-8")).hexdigest()
    record["sha256"] = digest
    (root / "FROZEN.json").write_text(json.dumps(record, indent=1, sort_keys=True), encoding="utf-8")
    return record


def _log_freeze(root: Path, action: str, reason: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "FROZEN.log", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": _now(), "action": action, "reason": reason}) + "\n")


def fetch_complete(root: Path, scope: str) -> bool:
    """Did a fetch run over the whole scope finish (not interrupted, no --limit / --tiles-from / --datasets)?"""
    return (Path(root) / f"fetch_done_{scope}.json").is_file()


def freeze(ctx, scope: str = "pilot", *, partial: str | None = None, log=None) -> dict:
    """FROZEN.json over the GFM cache; refused (status 'refused') before a complete fetch of `scope` unless
    `partial` gives the reason (appended to FROZEN.log)."""
    log = log or LOG
    root = gfm_root(ctx.local.cache_root)
    if not root.is_dir():
        log.error(f"gfm freeze: nothing to freeze, {root} does not exist")
        return {"status": "refused", "reason": "no GFM cache"}
    if not fetch_complete(root, scope) and not partial:
        log.error(f"gfm freeze refused: no complete fetch of scope {scope} yet; run the fetch to the end first, or "
                  "pass --partial '<reason>'")
        return {"status": "refused", "reason": f"no complete fetch of scope {scope}"}
    record = freeze_files(root)
    if partial:
        _log_freeze(root, "partial freeze", partial)
    log.info(f"gfm: frozen {len(record['files'])} file(s): sha256 {record['sha256']} -> {root / 'FROZEN.json'}")
    return {"status": "frozen", "files": len(record["files"]), "sha256": record["sha256"]}


def coverage(ctx, scope: str = "pilot", *, store=None) -> dict:
    """GFM tile files among the scope's DEV tiles with a unified layer (DON datasets separately)."""
    root = gfm_root(ctx.local.cache_root)
    tiles, _ = select_tiles(ctx, scope, store=store, require=("unified",))
    have = [t for t in tiles if tile_file(root, t).is_file()]
    don = [t for t in tiles if t.split("/", 1)[0] in DON]
    don_have = [t for t in don if tile_file(root, t).is_file()]
    frozen = root / "FROZEN.json"
    record = json.loads(frozen.read_text(encoding="utf-8")) if frozen.is_file() else {}
    return {"tiles": len(tiles), "with_gfm": len(have), "don_tiles": len(don), "don_with_gfm": len(don_have),
            "don_share": len(don_have) / len(don) if don else float("nan"), "frozen": frozen.is_file(),
            "frozen_sha256": record.get("sha256"), "complete": fetch_complete(root, scope)}


# ------------------------------------------------------------------ the fetch
def _write_log(path: Path, rows: Sequence[Mapping]) -> None:
    """fetch_log.csv (union of keys, first-seen order); no rows: an older file is removed."""
    from ..measure.common import write_rows
    if rows:
        write_rows(path, rows)
    else:
        path.unlink(missing_ok=True)


def run_gfm(ctx, scope: str = "pilot", *, workers: int | None = None, force: bool = False, limit: int | None = None,
            datasets: Iterable[str] | None = None, only: Iterable[str] | None = None, unfreeze: str | None = None,
            freeze_after: bool = False, partial: str | None = None, download_whole: bool | None = None,
            stac: Stac | None = None, reader: Callable | None = None, downloader: Callable = download,
            log=None) -> dict:
    """GFM fetch of the scope's DEV tiles (module docstring), optionally followed by the freeze. download_whole:
    whole files into raw/ instead of COG windows (None: inputs.gfm.download). Returns the summary ('dropped': old
    tile files removed by a rebuild that found nothing); 'refused' is set when a freeze blocks the fetch (or the
    freeze itself is refused)."""
    log = log or LOG
    settings = gfm_settings(ctx.cfg)
    download_whole = settings["download"] if download_whole is None else bool(download_whole)
    store = label_free_store(ctx)
    root = gfm_root(ctx.local.cache_root)
    frozen = root / "FROZEN.json"
    if frozen.is_file():
        if not unfreeze:
            log.error(f"gfm fetch refused: {frozen} exists (frozen downloads); pass --unfreeze '<reason>' to fetch "
                      "again")
            return {"layer": KIND, "status": "refused", "reason": "frozen", "refused": True, "tiles": 0, "ok": 0,
                    "skipped": 0, "failed": 0}
        _log_freeze(root, "unfreeze", unfreeze)
        frozen.unlink()
        log.warning(f"gfm: unfrozen ({unfreeze}); FROZEN.json removed, the reason is in {root / 'FROZEN.log'}")
    tiles, skipped = select_tiles(ctx, scope, store=store, datasets=datasets, limit=limit, only=only,
                                  require=("native", "unified"))
    complete_pass = limit is None and only is None and not datasets
    workers = int(workers if workers is not None else get(ctx.cfg, "inputs.fetch.workers", 8) or 1)
    if stac is None:
        stac = Stac(settings["stac_url"], token=os.environ.get("GFM_TOKEN") or None)
    banner("inputs gfm: Copernicus GFM per-scene products onto the tile grids (label-free)", {
        "freeze": ctx.freeze.freeze_id, "scope": f"{scope} (DEV tiles with a unified layer)", "tiles": len(tiles),
        "left out": dict(skipped) or "-", "source": f"STAC {stac.root}, collection {settings['collection']}",
        "proxy": route(stac.root), "token": "GFM_TOKEN set" if stac.token else "none",
        "window": f"+-{settings['days']:g} day(s), same pass within {settings['same_pass_minutes']:g} min",
        "assets": ", ".join(f"{k}={v}" for k, v in sorted(settings["patterns"].items())),
        "read": "whole files into raw/" if download_whole else "COG windows over HTTP", "cache": root,
        "workers": workers, "force": force, "complete pass": complete_pass}, log)
    lock = threading.Lock()
    rows: list[dict] = []
    failed = 0

    def work(tile):
        return fetch_tile(store, root, stac, tile, collection=settings["collection"], patterns=settings["patterns"],
                          days=settings["days"], lock=lock, downloader=downloader, reader=reader,
                          same_pass_minutes=settings["same_pass_minutes"], remote=not download_whole, force=force)

    done_file = root / f"fetch_done_{scope}.json"
    done_file.unlink(missing_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    interrupted = False
    try:
        futures = {pool.submit(work, t): t for t in tiles}
        for future in progress(as_completed(futures), total=len(futures), desc="gfm", unit="tile"):
            tile = futures[future]
            try:
                rows.append(future.result())
            except Exception as error:  # noqa: BLE001 - a tile's failure is recorded, the run goes on
                failed += 1
                rows.append({"tile": tile, "status": f"error {type(error).__name__}: {error}",
                             "trace": traceback.format_exc(limit=3)})
                if failed == 1:
                    log.warning(f"gfm: first failure ({tile}): {type(error).__name__}: {error}")
    except KeyboardInterrupt:
        interrupted = True
        log.error("gfm: interrupted; queued tiles cancelled, tiles already cut are kept; run the fetch again to "
                  "resume")
        raise
    finally:
        pool.shutdown(wait=not interrupted, cancel_futures=interrupted)
        _write_log(root / "fetch_log.csv", rows)
    if complete_pass:                                # a complete pass over the scope: status and freeze may read it
        done_file.write_text(json.dumps({"scope": scope, "tiles": len(tiles), "attempted": len(rows),
                                         "finished": _now()}), encoding="utf-8")
    counts: Counter = Counter(str(r["status"]).split(":")[0] for r in rows)
    dropped = sum(1 for r in rows if r.get("dropped"))
    stale = sum(1 for r in rows if r.get("stale"))
    log.info(f"gfm: {dict(counts)} ({root / 'fetch_log.csv'})")
    if dropped or stale:
        log.warning(f"gfm: {stale} tile file(s) cut for another post pass rebuilt; {dropped} old tile file(s) removed "
                    "because the rebuild found no product")
    out = {"layer": KIND, "status": "partial" if failed else "done", "tiles": len(tiles), "ok": counts["ok"],
           "skipped": counts["kept"], "failed": failed, "final": {k: v for k, v in counts.items()
                                                                 if k not in ("ok", "kept") and not
                                                                 k.startswith("error")},
           "dropped": dropped, "stale": stale, "left_out": dict(skipped), "complete": complete_pass,
           "log": str(root / "fetch_log.csv")}
    if freeze_after:
        result = freeze(ctx, scope, partial=partial, log=log)
        out["freeze"] = result
        if result["status"] == "refused":
            out["refused"] = True
    return out
