"""JRC Global Surface Water on the tile grids (port of the 'jrc' command of the archived exploratory fetch tool), and
the helpers the external-input modules share (inputs/s2im.py, inputs/gfm.py, inputs/optical_event.py): cache paths,
tile selection, resumable downloads, the proxy route, post dates and the per-tile runner.

JRC GSW (Pekel et al. 2016; 30 m, 10 x 10 degree tiles, EPSG:4326, uint8, 255 = no data): occurrence (% of valid
observations with water, 1984-2021), seasonality (months with water in the last year), recurrence (% of years with
water) and extent (ever water); inputs.jrc.kinds (--kinds; default occurrence, the only one inputs/evidence.py reads)
-> <cache_root>/explore/jrc/<dataset>/<key>.npz {<kind>: uint8 (H, W)}, nearest-resampled onto the tile grid (255 =
no data or outside every source tile), meta {source, hrefs, nodata, resampling, kinds, built, tile} (and sources
{kind: source} when kinds of an earlier build were kept).
Sources (inputs.jrc.source, --source):
  pc     Planetary Computer collection jrc-gsw (one STAC search per 10-degree cell, cached under cache_root/stac;
         assets signed like the Sentinel-1 RTC chain) read by window;
  gcs    the official tiles of https://storage.googleapis.com/global-surface-water/downloads2021/ downloaded whole
         (resumable) into <cache_root>/explore/jrc_sources/<kind>/ and read locally; an HTTP 404 is open sea (no
         data);
  local  tiles already downloaded (e.g. with wget -i from --list-urls FILE) under --local-dir (<kind>/<name> or
         <name>); a missing file fails the tile (the bucket answers 404 for an open-sea cell, so wget leaves it out:
         --source gcs reads such a cell as no data).
The pc collection may hold an earlier release than the gcs tiles (meta records the hrefs).

Tiles of every external fetch: the DEV tiles of the scope (freeze.tiles('DEV', scope), scope pilot | dev) with the
layers the fetch needs (a native layer: the tile grid), restricted by --datasets and --tiles-from (the scope's tiles
named in the file; it never adds a tile) and cut by --limit. A tile whose cache exists is skipped unless force.
Failures go to a jsonl (<cache_root>/explore/jrc_errors.jsonl here) and the run continues. Label-free: the tile store
is opened without a label guard and only grids and layer metadata are read. Ctrl+C cancels the queued tiles (those
running finish and are written).
JRC specifics: a cache counts as present only when it holds every requested kind; a cache lacking one gets the
missing kinds added (the kinds it holds are kept; force rebuilds the requested kinds and keeps the others). Before the
pool starts, probe tiles are built one by one (uncached tiles without a failure in the errors jsonl first, then
those that failed, or as hidden tiles may have failed, before in an order that changes with every recorded failure; a
probe whose GSW source cells equal those of a failed probe is passed over while tiles of other cells are left, and
for good when that probe had no earlier failure, since a tile that failed before may fail for its own reason) until
one succeeds, at most PROBES: when every probe fails the source is taken as unreachable and the fetch stops with the
remedy; otherwise the failed probes are counted and the other tiles follow, so one bad tile (or GSW cell) never
blocks the scope (a rerun probes other tiles first).

    python -m obsflood --config configs/mainline.yaml inputs fetch --layers jrc --scope dev [--source pc|gcs|local]
        [--local-dir DIR] [--kinds occurrence,seasonality] [--tiles-from FILE] [--workers 8] [--force]
        [--refresh-stac]
    python -m obsflood --config configs/mainline.yaml inputs fetch --layers jrc --list-urls jrc_urls.txt
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np

from ..config import ConfigError, get
from ..console import banner, get_logger, progress
from ..io import append_jsonl, load_npz, now_iso, npz_keys, save_npz
from ..schema import dataset_of
from ..store import SEAL_ROLE

LOG = get_logger("inputs")

GSW_EXAMPLE = "https://storage.googleapis.com/global-surface-water/downloads2021/occurrence/occurrence_0E_50Nv1_4_2021.tif"
GSW_BASE = GSW_EXAMPLE.split("occurrence/", 1)[0]
GSW_SUFFIX = GSW_EXAMPLE.rsplit("_50N", 1)[1]                 # the release tag and extension of every tile name
GSW_KINDS = ("occurrence", "seasonality", "recurrence", "extent")
SOURCES = ("pc", "gcs", "local")
PC_COLLECTION = "jrc-gsw"
NODATA = 255
DOWNLOAD_ATTEMPTS = 6
PROBES = 3                         # probe tiles tried before a JRC fetch that cannot build one is stopped
PROBE_SCAN = 64                    # uncached tiles looked at for the probes
EXPLORE_DIR = "explore"
KIND = "jrc"
HINTS = {"pc": "try --source gcs (or --list-urls FILE and --source local)",
         "gcs": "try --source pc, or --list-urls FILE, download elsewhere and --source local",
         "local": "check --local-dir (a GSW tile the bucket answers 404 for, an open-sea cell, is never downloaded by "
                  "wget: --source gcs reads it as no data)"}


# ------------------------------------------------------------------ shared: cache paths
def keyed_path(folder: str | Path, tile: str) -> Path:
    """<folder>/<dataset>/<key>.npz ('/' inside the key becomes '__')."""
    dataset, key = str(tile).split("/", 1)
    return Path(folder) / dataset / f"{key.replace('/', '__')}.npz"


def explore_root(cache_root: str | Path) -> Path:
    return Path(cache_root) / EXPLORE_DIR


def explore_cache_path(cache_root: str | Path, kind: str, tile: str) -> Path:
    """<cache_root>/explore/<kind>/<dataset>/<key>.npz: the caches inputs/evidence.py reads (kind jrc or s2im)."""
    return keyed_path(explore_root(cache_root) / kind, tile)


def errors_file(cache_root: str | Path, kind: str) -> Path:
    """<cache_root>/explore/<kind>_errors.jsonl."""
    return explore_root(cache_root) / f"{kind}_errors.jsonl"


# ------------------------------------------------------------------ shared: tiles
def label_free_store(ctx):
    """The tile store without a label guard: grids and label-free layers only."""
    from ..store import TileStore
    return TileStore(ctx.corpus_root, guard=None)


def select_tiles(ctx, scope: str, *, store=None, datasets: Iterable[str] | None = None, limit: int | None = None,
                 only: Iterable[str] | None = None, require: Sequence[str] = ("native",)
                 ) -> tuple[list[str], Counter]:
    """(DEV tiles of `scope` (pilot | dev) restricted to `datasets` and to `only` (--tiles-from: the scope's tiles it
    names), holding every layer of `require`, cut to `limit`; Counter of the tiles left out by reason). Tile ids
    named in `only` outside the scope are counted, never named."""
    from .batch import check_scope
    check_scope(scope, ("DEV",))
    store = store if store is not None else label_free_store(ctx)
    tiles = sorted(ctx.freeze.tiles("DEV", scope))
    skipped: Counter = Counter()
    if datasets:
        keep = {str(d).strip() for d in datasets if str(d).strip()}
        tiles = [t for t in tiles if dataset_of(t) in keep]
    if only is not None:
        named = set(only)
        inside = [t for t in tiles if t in named]
        if len(named) > len(inside):
            skipped["listed_outside_scope"] = len(named) - len(inside)
        tiles = inside
    kept = []
    for tile in tiles:
        missing = next((layer for layer in require if not store.has(tile, layer)), None)
        if missing is None:
            kept.append(tile)
        else:
            skipped[f"no_{missing}"] += 1
    if limit is not None:
        if int(limit) <= 0:
            raise ConfigError("--limit must be positive")
        kept = kept[: int(limit)]
    return kept, skipped


def unified_meta(store, tile: str) -> dict:
    """The unified layer's meta (no arrays read); {} without the layer."""
    if not store.has(tile, "unified"):
        return {}
    return dict(load_npz(store.path(tile, "unified"), keys=[])["meta"] or {})


def post_pass_date(meta: Mapping) -> date | None:
    """The date of the unified post pass (post_pass.date, else the anchor post_date + post_offset_days)."""
    rec = meta.get("post_pass") if isinstance(meta.get("post_pass"), Mapping) else {}
    for text in (rec.get("date"), str(rec.get("datetime") or "")[:10]):
        try:
            if text:
                return date.fromisoformat(str(text)[:10])
        except ValueError:
            pass
    try:
        anchor = date.fromisoformat(str(meta.get("post_date") or "")[:10])
    except ValueError:
        return None
    offset = meta.get("post_offset_days")
    try:
        return anchor + timedelta(days=int(round(float(offset)))) if offset is not None else anchor
    except (TypeError, ValueError):
        return anchor


def tile_bounds(grid, margin_deg: float = 0.002) -> tuple[float, float, float, float]:
    west, south, east, north = grid.lonlat_bounds()
    return west - margin_deg, south - margin_deg, east + margin_deg, north + margin_deg


# ------------------------------------------------------------------ shared: network
def route(url: str) -> str:
    """'direct' or 'proxy <scheme>://<host>:<port>' (no credentials): how urllib reaches `url` from this
    environment (http_proxy / https_proxy / no_proxy)."""
    parts = urllib.parse.urlsplit(url)
    proxy = urllib.request.getproxies().get(parts.scheme)
    if not proxy or urllib.request.proxy_bypass(parts.hostname or ""):
        return "direct"
    p = urllib.parse.urlsplit(proxy if "://" in proxy else "http://" + proxy)
    return f"proxy {p.scheme}://{p.hostname}:{p.port or ''}".rstrip(":")


def download(url: str, dest: Path, *, attempts: int = DOWNLOAD_ATTEMPTS, timeout: float = 120.0,
             sleep: Callable[[float], None] = time.sleep) -> str:
    """'ok' | 'missing' (HTTP 404) after a resumable download of url into dest (dest.part while running; the size is
    checked against Content-Length / Content-Range before the rename)."""
    dest = Path(dest)
    if dest.is_file():
        return "ok"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last: BaseException | None = None
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.is_file() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.build_opener().open(request, timeout=timeout) as response:
                status = getattr(response, "status", 200)
                total = None
                if status == 206:
                    rng = response.headers.get("Content-Range", "")
                    total = int(rng.rsplit("/", 1)[1]) if "/" in rng and rng.rsplit("/", 1)[1].isdigit() else None
                    mode = "ab"
                else:
                    length = response.headers.get("Content-Length")
                    total = int(length) if length and length.isdigit() else None
                    mode, have = "wb", 0
                with open(part, mode) as fh:
                    while True:
                        block = response.read(1 << 20)
                        if not block:
                            break
                        fh.write(block)
            size = part.stat().st_size
            if total is not None and size != total:
                raise IOError(f"{url}: {size} of {total} bytes")
            part.replace(dest)
            return "ok"
        except urllib.error.HTTPError as error:
            error.close()
            if error.code == 404:
                return "missing"
            if error.code == 416 and part.is_file():          # the part file is already complete
                part.replace(dest)
                return "ok"
            last = error
        except (OSError, urllib.error.URLError) as error:
            last = error
        if attempt < attempts:
            sleep(min(2.0 ** attempt, 60.0))
    raise IOError(f"download of {url} failed after {attempts} attempts: {last}")


# ------------------------------------------------------------------ shared: the per-tile runner
@contextmanager
def thread_pool(workers: int) -> Iterator[ThreadPoolExecutor]:
    """A thread pool whose queued work is cancelled when an exception (Ctrl+C included) leaves the block: the tasks
    already running finish in the background and nothing else starts. A normal exit waits for every task."""
    pool = ThreadPoolExecutor(max_workers=max(1, int(workers)))
    try:
        yield pool
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)


def record_error(path: str | Path, tile: str, error: BaseException, *, hidden: bool = False) -> None:
    """A tile's failure in the errors file; `hidden` (a tile of the measurement seal or another sealed role): no id,
    message or trace, only the dataset and the exception type."""
    if hidden:
        append_jsonl(path, {"time": now_iso(), "tile": "", "dataset": dataset_of(tile), "role": SEAL_ROLE,
                            "error": type(error).__name__, "trace": ""})
        return
    trace = "".join(traceback.format_exception(type(error), error, error.__traceback__, limit=6))
    append_jsonl(path, {"time": now_iso(), "tile": tile, "error": f"{type(error).__name__}: {error}",
                        "trace": trace})


def hidden_tiles(ctx, tiles: Iterable[str]) -> frozenset:
    """The tiles of `tiles` never named on the console or in an errors file: the measurement seal's (its scope record
    and the computed confirmation set; store.reporting_roles) and those of other sealed roles."""
    from ..store import reporting_roles
    from .batch import is_sealed_role, role_of
    roles = reporting_roles(getattr(ctx.freeze, "roles", None) or {}, ctx.corpus_root, ctx)
    return frozenset(t for t in tiles if is_sealed_role(role_of(roles, t)))


def run_tiles(desc: str, tiles: Sequence[str], work: Callable[[str], Any], *, workers: int, force: bool,
              cached: Callable[[str], bool], errors: str | Path, log=None,
              hidden: Iterable[str] = frozenset()) -> Counter:
    """work(tile) for every tile not cached yet (all with force) on a thread pool with a progress bar; counts done /
    cached / failed. A tile's exception is recorded in `errors` (jsonl) and the run continues; Ctrl+C cancels the
    queued tiles. A failure of a `hidden` tile (hidden_tiles) is logged and recorded with its dataset and exception
    type only."""
    log = log or LOG
    hidden = frozenset(hidden)
    todo = [t for t in tiles if force or not cached(t)]
    counts: Counter = Counter(cached=len(tiles) - len(todo))
    if not todo:
        return counts
    failures: Counter = Counter()
    with thread_pool(workers) as pool:
        futures = {pool.submit(work, t): t for t in todo}
        for future in progress(as_completed(futures), total=len(futures), desc=desc, unit="tile"):
            tile = futures[future]
            try:
                future.result()
                counts["done"] += 1
            except Exception as error:  # noqa: BLE001 - per-tile failure: recorded, the run continues
                counts["failed"] += 1
                failures[type(error).__name__] += 1
                record_error(errors, tile, error, hidden=tile in hidden)
                if counts["failed"] <= 5:
                    if tile in hidden:            # neither the id nor the message (it may name the tile or its code)
                        log.warning(f"{dataset_of(tile)} sealed tile: {type(error).__name__}")
                    else:
                        log.warning(f"{tile}: {type(error).__name__}: {str(error)[:300]}")
    if failures:
        log.warning(f"{desc}: failures by type {dict(failures)} (details: {errors})")
    return counts


def summary(layer: str, tiles: Sequence[str], counts: Mapping, skipped: Mapping, **extra) -> dict:
    """The summary every external fetch returns ('ok', 'skipped', 'failed' for the inputs fetch table)."""
    failed = int(counts.get("failed", 0))
    done = int(counts.get("done", 0))
    status = "failed" if failed and not done and not counts.get("cached") else "partial" if failed else "done"
    return {"layer": layer, "status": status, "tiles": len(tiles), "ok": done, "skipped": int(counts.get("cached", 0)),
            "failed": failed, "left_out": dict(skipped), **extra}


# ------------------------------------------------------------------ JRC tile names
def _lon_label(lon: int) -> str:
    return f"{abs(int(lon))}{'E' if lon >= 0 else 'W'}"


def _lat_label(north: int) -> str:
    return f"{abs(int(north))}{'N' if north >= 0 else 'S'}"


def gsw_cells(bounds: Sequence[float]) -> list[tuple[int, int]]:
    """(west longitude, north latitude) of the 10-degree GSW tiles covering lon/lat bounds (west, south, east,
    north)."""
    west, south, east, north = (float(v) for v in bounds)
    if not (west <= east and south <= north):
        raise ValueError(f"bad bounds {bounds} (antimeridian-crossing grids are not supported)")
    lons = range(int(math.floor(west / 10.0)) * 10, int(math.floor(east / 10.0)) * 10 + 1, 10)
    norths = range(int(math.floor(south / 10.0)) * 10 + 10, int(math.floor(north / 10.0)) * 10 + 11, 10)
    return [(lon, n) for n in norths for lon in lons]


def gsw_names(bounds: Sequence[float], kind: str = "occurrence") -> list[str]:
    """File names of the GSW tiles covering lon/lat bounds; a tile is named by its west longitude and north latitude
    ('occurrence_30E_0N' covers 30-40 E, 10 S-0)."""
    return [f"{kind}_{_lon_label(lon)}_{_lat_label(n)}{GSW_SUFFIX}" for lon, n in gsw_cells(bounds)]


def gsw_url(name: str) -> str:
    kind = name.split("_", 1)[0]
    if kind not in GSW_KINDS:
        raise ValueError(f"{name}: not a GSW tile name of {GSW_KINDS}")
    return f"{GSW_BASE}{kind}/{name}"


def parse_kinds(value: str | Sequence[str] | None) -> list[str]:
    items = value.split(",") if isinstance(value, str) else list(value or [])
    kinds = [str(k).strip() for k in items if str(k).strip()]
    wrong = [k for k in kinds if k not in GSW_KINDS]
    if wrong or not kinds:
        raise ConfigError(f"JRC kinds {wrong or kinds}: choose from {', '.join(GSW_KINDS)}")
    return kinds


# ------------------------------------------------------------------ JRC sources
class JrcSources:
    """href lists per (kind, tile grid) for one source mode. search(stac_url, body) -> items, signer (resign) and
    downloader(url, dest) -> 'ok' | 'missing' are injectable (tests); refresh: the pc searches ask the STAC API again
    instead of the search cache (--refresh-stac)."""

    def __init__(self, mode: str, cache_root: str | Path, *, local_dir: str | Path | None = None,
                 kinds: Sequence[str] = GSW_KINDS, search: Callable | None = None, signer=None,
                 downloader: Callable[[str, Path], str] | None = None, stac_url: str | None = None,
                 refresh: bool = False):
        if mode not in SOURCES:
            raise ConfigError(f"JRC source must be pc, gcs or local, got {mode!r}")
        self.mode, self.kinds = mode, tuple(kinds)
        self.cache_root = Path(cache_root)
        self.local_dir = Path(local_dir).expanduser() if local_dir else None
        if mode == "local" and (self.local_dir is None or not self.local_dir.is_dir()):
            raise ConfigError("JRC source local needs --local-dir pointing to the downloaded GSW tiles")
        self.download_dir = explore_root(cache_root) / "jrc_sources"
        self.downloader = downloader or download
        self.signer = signer
        self._search = search
        self.stac_url = stac_url
        self.refresh = bool(refresh)                       # pc: ask the STAC API again instead of the search cache
        self._lock = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}
        self._downloads: dict[str, str] = {}
        self._items: dict[str, list[dict] | Exception] = {}
        if mode == "pc" and self.signer is None:
            from .sign import Signer
            self.signer = Signer()

    def resign(self):
        return self.signer.resign if self.signer is not None else None

    def hrefs(self, kind: str, grid) -> list[str]:
        bounds = tile_bounds(grid)
        if self.mode == "pc":
            return self._pc_hrefs(kind, bounds)
        out = []
        for name in gsw_names(bounds, kind):
            if self.mode == "local":
                for candidate in (self.local_dir / kind / name, self.local_dir / name):
                    if candidate.is_file():
                        out.append(str(candidate))
                        break
                else:
                    raise FileNotFoundError(f"{name} is not under {self.local_dir} (download it from {gsw_url(name)}, "
                                            "or use --source gcs, which reads a tile the bucket answers 404 for, an "
                                            "open-sea cell, as no data)")
            else:
                path = self.download_dir / kind / name
                status = self._download(gsw_url(name), path)
                if status == "ok":
                    out.append(str(path))
        return out

    def _once(self, key: str) -> threading.Lock:
        with self._lock:
            return self._locks.setdefault(key, threading.Lock())

    def _download(self, url: str, path: Path) -> str:
        with self._once(url):                              # one download per source tile, shared by every worker
            if url not in self._downloads:
                self._downloads[url] = self.downloader(url, path)
            return self._downloads[url]

    def _pc_cell_items(self, cell: tuple[int, int]) -> list[dict]:
        """The jrc-gsw items over one 10-degree cell (one cached STAC search per cell)."""
        from .stac import PC_STAC, search
        key = f"{cell[0]}_{cell[1]}"
        with self._once("pc:" + key):
            if key not in self._items:
                lon, north = cell
                body = {"collections": [PC_COLLECTION], "bbox": [lon + 0.01, north - 9.99, lon + 9.99, north - 0.01],
                        "limit": 100}
                try:
                    if self._search is not None:
                        self._items[key] = list(self._search(self.stac_url or PC_STAC, body))
                    else:
                        self._items[key] = search(self.stac_url or PC_STAC, body, cache_dir=self.cache_root / "stac",
                                                  refresh=self.refresh)
                except Exception as error:  # noqa: BLE001 - remembered: the other tiles of the cell fail at once
                    self._items[key] = error
            found = self._items[key]
            if isinstance(found, Exception):
                raise found
            return found

    def _pc_hrefs(self, kind: str, bounds: Sequence[float]) -> list[str]:
        west, south, east, north = bounds
        items: dict[str, dict] = {}
        for cell in gsw_cells(bounds):
            for item in self._pc_cell_items(cell):
                bbox = item.get("bbox") or []
                if len(bbox) >= 4 and (bbox[0] > east or bbox[2] < west or bbox[1] > north or bbox[3] < south):
                    continue
                items[str(item.get("id"))] = item
        if not items:
            raise FileNotFoundError(f"Planetary Computer {PC_COLLECTION}: no item over {bounds} (use --source gcs)")
        out = []
        for item in items.values():
            assets = item.get("assets") or {}
            chosen = assets.get(kind)
            if chosen is None:
                chosen = next((a for a in assets.values() if f"/{kind}" in str((a or {}).get("href", ""))
                               and str((a or {}).get("href", "")).lower().split("?")[0].endswith(".tif")), None)
            if chosen and chosen.get("href"):
                out.append(str(chosen["href"]))
        if not out:
            first = next(iter(items.values()))
            raise KeyError(f"Planetary Computer {PC_COLLECTION}: no '{kind}' asset in {len(items)} item(s) "
                           f"(asset keys {sorted(first.get('assets') or {})}; use --source gcs)")
        return out


def build_jrc_tile(grid, sources: JrcSources, kinds: Sequence[str] | None = None) -> tuple[dict, dict]:
    """({kind: uint8 (H, W)}, meta) of one tile grid: every source tile read nearest onto the grid, first valid;
    `kinds` (default sources.kinds) are the kinds built."""
    from .read import SourceMissing, read_onto_grid
    kinds = list(sources.kinds if kinds is None else kinds)
    arrays, used = {}, {}
    for kind in kinds:
        out = np.full(grid.shape, np.nan, np.float32)
        hrefs = sources.hrefs(kind, grid)
        read_from = []
        for href in hrefs:
            try:
                values = read_onto_grid(href, grid, "nearest", src_nodata=NODATA, dst_nodata=np.nan,
                                        resign=sources.resign())
            except SourceMissing:
                continue
            fill = ~np.isfinite(out) & np.isfinite(values)
            out[fill] = values[fill]
            read_from.append(href.split("?")[0])
        arrays[kind] = np.where(np.isfinite(out), np.clip(np.rint(out), 0, NODATA - 1), NODATA).astype(np.uint8)
        used[kind] = read_from
    meta = {"source": sources.mode, "hrefs": used, "nodata": NODATA, "resampling": "nearest",
            "kinds": kinds, "built": now_iso()}
    return arrays, meta


# ------------------------------------------------------------------ the fetch
def cached_kinds(path: str | Path) -> set[str]:
    """The GSW kinds a JRC cache holds (empty without a readable cache)."""
    try:
        return {k for k in npz_keys(path) if k in GSW_KINDS} if Path(path).is_file() else set()
    except Exception:  # noqa: BLE001 - an unreadable cache counts as absent and is rebuilt
        return set()


def source_cells(grid) -> frozenset:
    """The 10-degree GSW cells a tile grid reads from (probes in the same cells as a failed probe tell nothing new)."""
    return frozenset(gsw_cells(tile_bounds(grid)))


def failed_before(path: str | Path) -> set[str]:
    """The tiles with a failure recorded in an errors jsonl (unreadable lines are ignored)."""
    out: set[str] = set()
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    tile = json.loads(line).get("tile")
                except (ValueError, AttributeError):
                    continue
                if tile:
                    out.add(str(tile))
    except OSError:
        pass
    return out


def failed_hidden(path: str | Path) -> set[str]:
    """The datasets with a failure of a hidden tile recorded in an errors jsonl (record_error(hidden=True) names no
    tile, so failed_before cannot match it: a hidden tile of such a dataset may have failed before)."""
    out: set[str] = set()
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                    if not row.get("tile") and row.get("dataset"):
                        out.add(str(row["dataset"]))
                except (ValueError, AttributeError):
                    continue
    except OSError:
        pass
    return out


def _errors_size(path: str | Path) -> int:
    """The size of an errors jsonl in bytes (0 without one): it grows with every recorded failure."""
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def _rotated(tile: str, salt: int) -> str:
    """A sort key of `tile` that changes with `salt` (the probe order of tiles that failed, or may have failed,
    before: a rerun after another failure probes them in another order, so the same few never stop every rerun)."""
    return hashlib.sha256(f"{salt}:{tile}".encode("utf-8")).hexdigest()


def merge_jrc(old: Mapping[str, np.ndarray], old_meta: Mapping, arrays: Mapping[str, np.ndarray],
              meta: Mapping) -> tuple[dict, dict]:
    """(arrays, meta) of a cache whose new `arrays` are added to the kinds of an earlier build that are not rebuilt:
    meta kinds is their union (GSW order), hrefs and sources ({kind: source}) per kind."""
    kept = {k: v for k, v in old.items() if k not in arrays}
    if not kept:
        return dict(arrays), dict(meta)
    merged = {**kept, **arrays}
    old_sources = old_meta.get("sources") if isinstance(old_meta.get("sources"), Mapping) else {}
    old_hrefs = old_meta.get("hrefs") if isinstance(old_meta.get("hrefs"), Mapping) else {}
    out = dict(meta)
    out["kinds"] = [k for k in GSW_KINDS if k in merged]
    out["hrefs"] = {**{k: list(old_hrefs.get(k) or []) for k in kept}, **dict(meta.get("hrefs") or {})}
    out["sources"] = {**{k: old_sources.get(k, old_meta.get("source")) for k in kept},
                      **{k: meta.get("source") for k in arrays}}
    return merged, out


def list_urls(store, tiles: Sequence[str], kinds: Sequence[str]) -> list[str]:
    """The GCS source tile URLs covering `tiles` (sorted, unique)."""
    names = set()
    for tile in tiles:
        for kind in kinds:
            names.update(gsw_names(tile_bounds(store.grid(tile)), kind))
    return [gsw_url(name) for name in sorted(names)]


def run_jrc(ctx, scope: str = "pilot", *, source: str | None = None, kinds: str | Sequence[str] | None = None,
            local_dir: str | Path | None = None, workers: int | None = None, force: bool = False,
            limit: int | None = None, datasets: Iterable[str] | None = None, only: Iterable[str] | None = None,
            list_urls_to: str | Path | None = None, sources: JrcSources | None = None, log=None,
            refresh_stac: bool = False) -> dict:
    """JRC GSW onto the DEV tiles of the scope (module docstring). With `list_urls_to`, only the GCS source tile URLs
    of the tiles are written to that file (one per line) and nothing is read; refresh_stac: the pc searches ask the
    STAC API again. Returns the summary ('failed' > 0 when a tile failed; 'stopped' when every probe failed)."""
    log = log or LOG
    cfg = ctx.cfg
    source = str(source or get(cfg, "inputs.jrc.source", "pc"))
    kinds = parse_kinds(kinds if kinds is not None else get(cfg, "inputs.jrc.kinds", ["occurrence"]))
    store = label_free_store(ctx)
    cache_root = Path(ctx.local.cache_root)
    tiles, skipped = select_tiles(ctx, scope, store=store, datasets=datasets, limit=limit, only=only)
    if list_urls_to is not None:
        urls = list_urls(store, tiles, kinds)
        path = Path(list_urls_to).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(u + "\n" for u in urls), encoding="utf-8")
        log.info(f"jrc: {len(urls)} GCS source tile URL(s) for {len(tiles)} tile(s) ({', '.join(kinds)}) -> {path}; "
                 f"e.g. wget -c -i {path} -P <dir>/occurrence, then --source local --local-dir <dir>")
        return {"layer": KIND, "status": "done", "tiles": len(tiles), "ok": 0, "skipped": 0, "failed": 0,
                "listed": len(urls), "list": str(path)}
    if source not in SOURCES:
        raise ConfigError(f"JRC source must be pc, gcs or local, got {source!r}")
    workers = int(workers if workers is not None else get(cfg, "inputs.fetch.workers", 8) or 1)
    errors = errors_file(cache_root, KIND)
    target = explore_root(cache_root) / KIND
    where = {"pc": "https://planetarycomputer.microsoft.com", "gcs": GSW_BASE}.get(source)
    banner("inputs jrc: JRC Global Surface Water onto the tile grids (label-free)", {
        "freeze": ctx.freeze.freeze_id, "scope": f"{scope} (DEV tiles)", "tiles": len(tiles),
        "left out": dict(skipped) or "-", "kinds": ", ".join(kinds),
        "source": source + (f" ({local_dir})" if source == "local" else f" ({where})"),
        "proxy": route(where) if where else "-", "cache": target, "workers": workers, "force": force,
        "errors": errors}, log)
    if sources is None:
        sources = JrcSources(source, cache_root, local_dir=local_dir, kinds=kinds,
                             stac_url=get(cfg, "inputs.stac_url", None), refresh=refresh_stac)
    cache = lambda tile: explore_cache_path(cache_root, KIND, tile)  # noqa: E731
    current = lambda tile: set(kinds) <= cached_kinds(cache(tile))  # noqa: E731 - every requested kind cached

    def work(tile: str) -> None:
        grid = store.grid(tile)
        path = cache(tile)
        old: dict = {}
        old_meta: dict = {}
        if path.is_file():
            try:
                data = load_npz(path)
                old_meta = dict(data.pop("meta", None) or {})
                old = {k: v for k, v in data.items() if k in GSW_KINDS and np.shape(v) == tuple(grid.shape)}
            except Exception:  # noqa: BLE001 - an unreadable cache is rebuilt from scratch
                old, old_meta = {}, {}
        build = list(kinds) if force else [k for k in kinds if k not in old]
        if not build:
            return
        arrays, meta = build_jrc_tile(grid, sources, kinds=build)
        arrays, meta = merge_jrc(old, old_meta, arrays, meta)
        meta["tile"] = tile
        save_npz(path, arrays, meta=meta)

    # probes before the pool: a source that cannot be reached stops here, one bad tile does not
    todo = [t for t in tiles if force or not current(t)]
    hidden = hidden_tiles(ctx, todo)
    before = failed_before(errors) if todo else set()
    hidden_failed = failed_hidden(errors) if hidden else set()
    # a hidden tile is recorded without its id: one of a dataset with a recorded hidden failure may have failed before
    maybe = {t for t in hidden if dataset_of(t) in hidden_failed}
    salt = _errors_size(errors)            # grows with every recorded failure: each rerun probes these in a new order
    order = ([t for t in todo if t not in before and t not in maybe]
             + sorted((t for t in todo if t in maybe), key=lambda t: _rotated(t, salt))
             + sorted((t for t in todo if t in before), key=lambda t: _rotated(t, salt)))
    probes: list[str] = []
    fresh_cells: list = []                 # cells of a failed probe without an earlier failure: never probed again
    failed_cells: list = []                # cells of every failed probe: probed again only in the second pass
    probe_ok = None
    for second in (False, True):
        for tile in order[:PROBE_SCAN]:
            if probe_ok is not None or len(probes) >= PROBES:
                break
            if tile in probes:
                continue
            try:
                cells = source_cells(store.grid(tile))
            except Exception:  # noqa: BLE001 - the probe itself reports it
                cells = None
            if cells in fresh_cells or (not second and cells in failed_cells):
                continue
            probes.append(tile)
            try:
                work(tile)
            except Exception as error:  # noqa: BLE001 - recorded; the next probe reads other source cells
                record_error(errors, tile, error, hidden=tile in hidden)
                failed_cells.append(cells)
                if tile not in before and tile not in maybe:
                    # a tile that failed (or may have failed) before may fail for its own reason: the other tiles
                    # of its GSW cells are probed after those of other cells (at most PROBES probes in all)
                    fresh_cells.append(cells)
                log.warning(f"jrc: probe {len(probes)} failed: {type(error).__name__}"
                            + ("" if tile in hidden else f": {str(error)[:300]}"))
                continue
            probe_ok = tile
    if probes and probe_ok is None:
        fresh = sum(t not in before and t not in maybe for t in probes)
        why = ("the source looks unreachable" if fresh else
               "every tile left failed, or (sealed tiles are not named in the errors file) may have failed, in an "
               "earlier run as well" if any(t in maybe for t in probes) else
               "every tile left failed in an earlier run as well")
        rerun = ("; a rerun probes tiles without a recorded failure first" if fresh else
                 "; a rerun probes the tiles left in another order" if len(todo) > len(probes) else "")
        log.error(f"jrc: the first tile failed ({len(probes)} probe(s): {why}); {HINTS[source]}{rerun} "
                  f"(details: {errors})")
        return summary(KIND, tiles, {"failed": len(probes), "cached": len(tiles) - len(todo)}, skipped,
                       source=source, stopped="first tile failed", probes=len(probes), errors=str(errors))
    tried = set(probes)
    counts = run_tiles("jrc", [t for t in tiles if t not in tried], work, workers=workers, force=force,
                       cached=current, errors=errors, log=log, hidden=hidden)
    if probe_ok is not None:
        counts["done"] += 1
    if len(probes) > 1:
        counts["failed"] += len(probes) - 1
        log.warning(f"jrc: {len(probes) - 1} probe tile(s) failed before probe {len(probes)} succeeded "
                    f"(details: {errors})")
    log.info(f"jrc: {dict(counts)} -> {target}")
    return summary(KIND, tiles, counts, skipped, source=source, kinds=kinds, errors=str(errors))


def jrc_status(cache_root: str | Path, tiles: Iterable[str]) -> int:
    """How many of `tiles` hold a JRC cache."""
    return sum(explore_cache_path(cache_root, KIND, t).is_file() for t in tiles)
