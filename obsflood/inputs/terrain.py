"""GLO-30 DEM, ASF GLO-30 HAND and ESA WorldCover 2021 onto tile grids -> 'terrain' and 'landcover' layers.

Sources (public, label-free; port of TRACE-Flood oha/terrain.py plus the DEM):
  dem         Copernicus GLO-30 DEM, 1-degree COGs (EPSG:4326, metres, EGM2008 heights) from the AWS bucket
              copernicus-dem-30m: <base>/<stem>/<stem>.tif, stem Copernicus_DSM_COG_10_<N|S>dd_00_<E|W>ddd_00_DEM
  hand        ASF GLO-30 HAND, same 1-degree tiling (..._HAND.tif)
  worldcover  ESA WorldCover 2021, 3-degree COGs, uint8 classes (0 = no data)
Names use the integer south-west corner. Per tile only the window covering its grid is read (a local copy of the
source tile when present, else /vsicurl), resampled onto the grid (bilinear for dem and hand, nearest for WorldCover)
and mosaicked fill-in-source-order. A missing source tile (open sea) is unknown, never zero, and only an explicit
HTTP 404 makes it missing: any other failure is retried with fresh handles (6 attempts, exponential wait) that
bypass GDAL's /vsicurl cache (CPL_VSIL_CURL_NON_CACHED: a failed open is cached per URL for the life of the process,
so a plain reopen would never reach the server); from the second failed attempt on, the tile's source tiles are
downloaded whole (HTTP Range resume, size check, every block decoded) into cache_root/inputs/terrain/sources/<kind>/
and read locally.

Per tile: dem (valid > -500 m; read onto the grid padded by 5 pixels so slope and relief stay known at the border),
slope (degrees, np.gradient with the metric spacing), relief (9 x 9 max - min), hand (0 <= h < 5000 m), geom
(layover/shadow bits, inputs/geometry.py, look direction from the post pass orbit state of the unified layer;
descending when unknown) -> 'terrain'; WorldCover raw classes -> 'landcover'. A terrain layer is rebuilt when the
orbit state its geometry used (the default, or a recorded one) differs from the current unified post pass, e.g.
after 'inputs fetch --layers s1 --force' moved the post pass to the other orbit direction.
"""
from __future__ import annotations

import http.client
import math
import shutil
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from ..config import ConfigError, get
from ..console import banner, get_logger, human_time, log_table, stage
from ..geo import Grid
from ..io import now_iso, write_json
from ..native import raise_if_environment
from ..schema import GEOM_LAYOVER, GEOM_SHADOW, dataset_of
from .batch import (SCOPE_ROLES, FetchGroup, Outcome, TileInfo, errors_path, make_groups, run_groups, scope_tiles,
                    summarise, tile_infos)
from .geometry import INCIDENCE_DEG, crop, geometry_mask, orbit_state_of, pad_grid, slope_relief

log = get_logger("inputs")

DEM_BASE = "https://copernicus-dem-30m.s3.amazonaws.com/"
HAND_BASE = "https://glo-30-hand.s3.us-west-2.amazonaws.com/v1/2021/"
WORLDCOVER_BASE = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
WORLDCOVER_RELEASE = WORLDCOVER_BASE.rstrip("/").split("/")[-3]      # the release segment, also in tile names
KINDS = ("dem", "hand", "worldcover")
STEP_DEG = {"dem": 1, "hand": 1, "worldcover": 3}
DEM_MIN_M = -500.0
HAND_MAX_M = 5000.0
RETRIES = 6
WHOLE_TILE_AFTER = 2                 # from this failed attempt on, source tiles are downloaded whole
DEM_PAD_PX = 5                       # > half the 9 x 9 relief window
RULES = {"dem": "bilinear, fill in source order, valid finite and > -500 m",
         "hand": "bilinear, fill in source order, valid 0 <= h < 5000 m",
         "worldcover": "nearest, fill in source order, 0 = no data"}


# ------------------------------------------------------------------ names and urls
def _lat(value: int) -> str:
    return ("N" if value >= 0 else "S") + f"{abs(int(value)):02d}"


def _lon(value: int) -> str:
    return ("E" if value >= 0 else "W") + f"{abs(int(value)):03d}"


def source_name(kind: str, lat: int, lon: int) -> str:
    """The official file name of the source tile whose south-west corner is (lat, lon) in whole degrees."""
    if kind == "dem":
        return f"Copernicus_DSM_COG_10_{_lat(lat)}_00_{_lon(lon)}_00_DEM.tif"
    if kind == "hand":
        return f"Copernicus_DSM_COG_10_{_lat(lat)}_00_{_lon(lon)}_00_HAND.tif"
    if kind == "worldcover":
        return f"ESA_WorldCover_10m_2021_{WORLDCOVER_RELEASE}_{_lat(lat)}{_lon(lon)}_Map.tif"
    raise ValueError(f"unknown terrain source kind {kind!r} (known: {KINDS})")


def source_url(kind: str, name: str) -> str:
    if kind == "dem":
        stem = name[:-4] if name.endswith(".tif") else name
        return f"{DEM_BASE}{stem}/{name}"
    if kind == "hand":
        return HAND_BASE + name
    if kind == "worldcover":
        return WORLDCOVER_BASE + name
    raise ValueError(f"unknown terrain source kind {kind!r} (known: {KINDS})")


def footprint(grid: Grid, margin_deg: float = 0.002) -> tuple[float, float, float, float]:
    """Grid bounds in EPSG:4326 with a small margin for the resampling support."""
    west, south, east, north = grid.lonlat_bounds()
    return west - margin_deg, south - margin_deg, east + margin_deg, north + margin_deg


def source_tiles(kind: str, grid: Grid) -> list[str]:
    """Names of the source tiles covering a grid (antimeridian-crossing grids are not supported)."""
    west, south, east, north = footprint(grid)
    if west > east:
        raise ValueError(f"grid crosses the antimeridian: {grid.lonlat_bounds()}")
    step = STEP_DEG[kind]
    lats = range(int(math.floor(south / step)) * step, int(math.floor(north / step)) * step + 1, step)
    lons = range(int(math.floor(west / step)) * step, int(math.floor(east / step)) * step + 1, step)
    return [source_name(kind, lat, lon) for lat in lats for lon in lons]


# ------------------------------------------------------------------ remote checks and whole-tile downloads
def remote_absent(url: str, *, timeout: float = 60.0) -> bool:
    """True only for an explicit HTTP 404 (open sea); other HTTP errors are raised, a reachable file is False."""
    try:
        with urllib.request.build_opener().open(urllib.request.Request(url, method="HEAD"), timeout=timeout):
            return False
    except urllib.error.HTTPError as error:
        error.close()
        if error.code == 404:
            return True
        raise


def decodes(path: str | Path) -> None:
    """Decode every block once: a truncated or corrupt download fails here, not later."""
    import rasterio
    with rasterio.open(path) as src:
        for _, window in src.block_windows(1):
            src.read(1, window=window)


_DOWNLOAD_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _download_lock(path: Path) -> threading.Lock:
    with _LOCKS_GUARD:
        return _DOWNLOAD_LOCKS.setdefault(str(path), threading.Lock())


def fetch_source(kind: str, name: str, cache_dir: str | Path, *, url: str | None = None, attempts: int = 10,
                 wait: float = 5.0, timeout: float = 120.0, sleep: Callable[[float], None] = time.sleep,
                 report: Callable[[str], None] | None = None) -> Path | None:
    """Download one source tile whole into `cache_dir` with HTTP Range resume; None when it does not exist (404).

    A cut response is resumed from the bytes already written ('.part'); the finished file must match the advertised
    size and decode completely before it is renamed into place."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target, part = cache_dir / name, cache_dir / (name + ".part")
    url = url or source_url(kind, name)
    with _download_lock(target):
        if target.is_file():
            return target
        opener = urllib.request.build_opener()          # honours HTTPS_PROXY / NO_PROXY
        total = None
        for attempt in range(1, attempts + 1):
            have = part.stat().st_size if part.exists() else 0
            if total is not None and have == total:
                break
            request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            try:
                with opener.open(request, timeout=timeout) as response:
                    if have and response.status == 206:
                        total = int(response.headers["Content-Range"].rsplit("/", 1)[1])
                        mode = "ab"
                    else:
                        length = response.headers.get("Content-Length")
                        total = int(length) if length else None
                        mode = "wb"
                    with open(part, mode) as sink:
                        shutil.copyfileobj(response, sink, 1 << 20)
            except urllib.error.HTTPError as error:
                error.close()
                if error.code == 404:
                    return None
                if error.code == 416 and have:
                    total = have
                    break
                message = f"HTTP {error.code}"
            except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError, ValueError) as error:
                message = str(error) or type(error).__name__
            else:
                if total is None or part.stat().st_size == total:
                    break
                message = f"short body {part.stat().st_size} of {total} bytes"
            if report:
                report(f"[{kind}] whole-tile download {name}: attempt {attempt} ({message}); resuming")
            sleep(min(60.0, wait * attempt))
        else:
            raise RuntimeError(f"whole-tile download of {name} did not complete after {attempts} attempts")
        if total is not None and part.stat().st_size != total:
            raise RuntimeError(f"whole-tile download of {name} has {part.stat().st_size} of {total} bytes")
        decodes(part)
        part.replace(target)
        return target


# ------------------------------------------------------------------ sources of one worker
@dataclass
class TerrainNetwork:
    """Injectable network side: url_fn(kind, name), opener(path or /vsicurl url) -> dataset, absent_fn(url) -> bool,
    fetch(kind, name, cache_dir, url=...) -> Path | None, sleep, GDAL options."""
    url_fn: Callable[[str, str], str] = source_url
    opener: Callable[[str], Any] | None = None
    absent_fn: Callable[[str], bool] = remote_absent
    fetch: Callable[..., Path | None] = fetch_source
    sleep: Callable[[float], None] = time.sleep
    retry_wait: float = 5.0
    env: Mapping[str, str] | None = None


class SourceSet:
    """Open source datasets of one kind for one worker (one fetch group): local copies first, else /vsicurl."""

    def __init__(self, kind: str, network: TerrainNetwork, *, source_dirs: Sequence[str | Path] = (),
                 cache_dir: str | Path | None = None, report: Callable[[str], None] | None = None):
        if kind not in KINDS:
            raise ValueError(f"unknown terrain source kind {kind!r}")
        self.kind = kind
        self.network = network
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.dirs = [Path(d) for d in source_dirs if d] + ([self.cache_dir] if self.cache_dir else [])
        self.report = report
        self.opened: dict[str, Any] = {}
        self.availability: dict[str, dict] = {}

    def _open(self, path: str) -> Any:
        if self.network.opener is not None:
            return self.network.opener(path)
        import rasterio
        return rasterio.open(path)

    def local(self, name: str) -> Path | None:
        for directory in self.dirs:
            if (directory / name).is_file():
                return directory / name
        return None

    def open(self, name: str) -> Any | None:
        """The open dataset of a source tile, or None when it does not exist (HTTP 404)."""
        if name in self.opened:
            return self.opened[name]
        local = self.local(name)
        if local is not None:
            self.opened[name] = self._open(str(local))
            self.availability[name] = {"name": name, "location": "local", "path": str(local)}
            return self.opened[name]
        url = self.network.url_fn(self.kind, name)
        try:
            self.opened[name] = self._open("/vsicurl/" + url)
            self.availability[name] = {"name": name, "location": "remote", "url": url}
        except Exception:
            # GDAL reports a failed connection and a missing object alike; only an explicit HTTP 404 is absent.
            if self.network.absent_fn(url):
                self.opened[name] = None
                self.availability[name] = {"name": name, "location": "absent", "url": url}
            else:
                raise
        return self.opened[name]

    def close(self, names: Iterable[str] | None = None) -> None:
        for name in list(self.opened if names is None else names):
            handle = self.opened.pop(name, None)
            if handle is not None:
                try:
                    handle.close()
                except Exception:  # noqa: BLE001
                    pass

    def download(self, names: Iterable[str]) -> None:
        """Whole-tile copies of the named sources into the cache (skipped when a local copy exists)."""
        if self.cache_dir is None:
            return
        for name in names:
            if self.local(name) is not None:
                continue
            url = self.network.url_fn(self.kind, name)
            try:
                if self.network.fetch(self.kind, name, self.cache_dir, url=url) is None:
                    self.availability[name] = {"name": name, "location": "absent", "url": url}
            except Exception as exc:  # noqa: BLE001 - the next attempt tries the windowed read again
                if self.report:
                    self.report(f"[{self.kind}] whole-tile download {name} failed: {exc}")


# ------------------------------------------------------------------ resampling
def warp_sources(sources: Sequence[Any], grid: Grid, *, resampling: str, dtype, dst_nodata) -> np.ndarray:
    """Source datasets onto `grid`, fill in source order (the first known value wins).

    Sources sharing one CRS are first merged (rasterio.merge, method 'first', only the window around the grid) so
    the resampling kernel sees across tile seams; sources in different CRSs are resampled one by one."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    method = getattr(Resampling, resampling)
    floating = np.issubdtype(np.dtype(dtype), np.floating)
    value = np.full(grid.shape, dst_nodata, dtype)
    if not sources:
        return value
    if len(sources) > 1 and len({str(s.crs) for s in sources}) == 1:
        from rasterio.merge import merge
        from ..geo import transform_bounds
        src = sources[0]
        x0, y0, x1, y1 = transform_bounds(grid.crs, str(src.crs), grid.bounds)
        rx, ry = abs(src.transform.a), abs(src.transform.e)
        bounds = (x0 - 3 * rx, y0 - 3 * ry, x1 + 3 * rx, y1 + 3 * ry)
        nodata = np.nan if floating else dst_nodata
        merged, transform = merge(list(sources), bounds=bounds, nodata=nodata, dtype=np.dtype(dtype).name,
                                  indexes=[1], method="first")
        reproject(source=merged[0], destination=value, src_transform=transform, src_crs=src.crs, src_nodata=nodata,
                  dst_transform=grid.affine(), dst_crs=grid.crs, dst_nodata=dst_nodata, resampling=method)
        return value
    for src in sources:
        scratch = np.full(grid.shape, dst_nodata, dtype)
        src_nodata = src.nodata if src.nodata is not None else (np.nan if floating else 0)
        reproject(source=rasterio.band(src, 1), destination=scratch, src_transform=src.transform, src_crs=src.crs,
                  src_nodata=src_nodata, dst_transform=grid.affine(), dst_crs=grid.crs, dst_nodata=dst_nodata,
                  resampling=method)
        if floating:
            fill = ~np.isfinite(value) & np.isfinite(scratch)
        else:
            fill = (value == dst_nodata) & (scratch != dst_nodata)
        value[fill] = scratch[fill]
    return value


def resample(kind: str, grid: Grid, sources: Sequence[Any]) -> np.ndarray:
    """dem / hand: float32 metres (NaN unknown); worldcover: uint8 classes (0 unknown)."""
    if kind == "worldcover":
        return warp_sources(sources, grid, resampling="nearest", dtype=np.uint8, dst_nodata=0)
    value = warp_sources(sources, grid, resampling="bilinear", dtype=np.float32, dst_nodata=np.nan)
    with np.errstate(invalid="ignore"):
        if kind == "dem":
            valid = np.isfinite(value) & (value > DEM_MIN_M)
        elif kind == "hand":
            valid = np.isfinite(value) & (value >= 0.0) & (value < HAND_MAX_M)
        else:
            raise ValueError(f"unknown terrain source kind {kind!r}")
    return np.where(valid, value, np.nan).astype(np.float32)


def read_kind(kind: str, grid: Grid, sources: SourceSet, *, retries: int = RETRIES, label: str = "") -> np.ndarray:
    """One kind on one grid, with retries, fresh handles and the whole-tile fallback."""
    import rasterio
    from .gdal_env import gdal_env
    names = source_tiles(kind, grid)
    env = dict(sources.network.env) if sources.network.env is not None else gdal_env()
    for attempt in range(1, retries + 1):
        options = dict(env)
        remote = ["/vsicurl/" + sources.network.url_fn(kind, n) for n in names if sources.local(n) is None]
        if attempt > 1 and remote:                # past the cached failure of the earlier attempt
            options["CPL_VSIL_CURL_NON_CACHED"] = ":".join(filter(None, [env.get("CPL_VSIL_CURL_NON_CACHED"),
                                                                         *remote]))
        try:
            with rasterio.Env(**options):
                opened = [h for h in (sources.open(n) for n in names) if h is not None]
                return resample(kind, grid, opened)
        except Exception as error:  # noqa: BLE001 - stalls surface as RasterioIOError / CPLE errors
            sources.close(names)
            raise_if_environment(error, f"{kind} of {label}")     # a library that cannot load: no retry
            if attempt == retries:
                raise RuntimeError(f"{kind} of {label}: failed after {retries} attempts (sources {names}): "
                                   f"{error}") from error
            if sources.report:
                sources.report(f"[{kind}] {label}: attempt {attempt} failed ({error}); retrying with fresh handles")
            if attempt >= WHOLE_TILE_AFTER:
                sources.download(names)
                continue
            sources.network.sleep(sources.network.retry_wait * 2 ** (attempt - 1))
    raise AssertionError("unreachable")


# ------------------------------------------------------------------ one tile
@dataclass
class TerrainProduct:
    terrain: tuple[dict, dict]
    landcover: tuple[dict, dict]
    info: dict = field(default_factory=dict)


def known(array: np.ndarray) -> float:
    if array.size == 0:
        return 0.0
    if np.issubdtype(array.dtype, np.floating):
        return float(np.isfinite(array).mean())
    return float((array != 0).mean())


def build_tile(info: TileInfo, sources: Mapping[str, SourceSet], *, orbit_state: str | None,
               incidence_deg: float = INCIDENCE_DEG, group_id: str = "") -> TerrainProduct:
    """'terrain' and 'landcover' arrays and meta of one tile."""
    grid = info.grid
    padded = pad_grid(grid, DEM_PAD_PX)
    dem_padded = read_kind("dem", padded, sources["dem"], label=info.tile)
    slope, relief = slope_relief(dem_padded, padded)
    geom, geom_info = geometry_mask(dem_padded, padded, orbit_state, incidence_deg=incidence_deg)
    dem = crop(dem_padded, DEM_PAD_PX)
    slope, relief, geom = crop(slope, DEM_PAD_PX), crop(relief, DEM_PAD_PX), crop(geom, DEM_PAD_PX)
    n = max(1, geom.size)
    geom_info.update(layover_fraction=float(((geom & GEOM_LAYOVER) > 0).sum() / n),
                     shadow_fraction=float(((geom & GEOM_SHADOW) > 0).sum() / n))
    hand = read_kind("hand", grid, sources["hand"], label=info.tile)
    worldcover = read_kind("worldcover", grid, sources["worldcover"], label=info.tile)
    used = {kind: [sources[kind].availability.get(name, {"name": name, "location": "unknown"})
                   for name in source_tiles(kind, padded if kind == "dem" else grid)] for kind in KINDS}
    fractions = {"dem": known(dem), "slope": known(slope), "relief": known(relief), "hand": known(hand),
                 "worldcover": known(worldcover)}
    terrain_meta = {"tile": info.tile, "group": group_id, "grid": grid.to_dict(), "sources": {k: used[k] for k in
                                                                                          ("dem", "hand")},
                    "known_fraction": {k: fractions[k] for k in ("dem", "slope", "relief", "hand")},
                    "geometry": geom_info, "orbit_state": geom_info["orbit_state"],
                    "orbit_state_source": geom_info["orbit_state_source"], "dem_pad_px": DEM_PAD_PX,
                    "rules": {"dem": RULES["dem"], "hand": RULES["hand"],
                              "slope": "degrees, np.gradient with the metric pixel spacing, unknown stencil -> NaN",
                              "relief": "max - min over 9 x 9 pixels, unknown stencil -> NaN",
                              "geom": "bit 1 layover, bit 2 shadow (inputs/geometry.py)"},
                    "heights": "GLO-30 (EGM2008 geoid heights)", "built": now_iso()}
    terrain_arrays = {"dem": dem.astype(np.float32), "slope": slope.astype(np.float16),
                      "relief": relief.astype(np.float16), "hand": hand.astype(np.float16), "geom": geom}
    landcover_meta = {"tile": info.tile, "group": group_id, "grid": grid.to_dict(), "sources": used["worldcover"],
                      "known_fraction": fractions["worldcover"], "classes": "ESA WorldCover 2021 raw classes",
                      "rules": RULES["worldcover"], "release": WORLDCOVER_RELEASE, "built": now_iso()}
    product = TerrainProduct((terrain_arrays, terrain_meta), ({"worldcover": worldcover}, landcover_meta))
    product.info = {"dem_known": fractions["dem"], "hand_known": fractions["hand"],
                    "worldcover_known": fractions["worldcover"], "layover": geom_info["layover_fraction"],
                    "shadow": geom_info["shadow_fraction"], "orbit_state_source": geom_info["orbit_state_source"]}
    return product


# ------------------------------------------------------------------ groups and the command
def _unified_orbit_state(store, tile: str) -> str | None:
    if not store.has(tile, "unified"):
        return None
    try:
        return orbit_state_of(store.read(tile, "unified", keys=[])["meta"])
    except Exception:  # noqa: BLE001 - unreadable meta: default geometry
        return None


def needs_build(store, tile: str, force: bool) -> bool:
    """True when the terrain or landcover layer is missing, or a unified layer with an orbit state exists and the
    geometry's orbit state (the default, or a recorded one) differs from it (the post pass changed since)."""
    if force or not store.has(tile, "terrain") or not store.has(tile, "landcover"):
        return True
    try:
        meta = store.read(tile, "terrain", keys=[])["meta"]
    except Exception:  # noqa: BLE001
        return True
    current = _unified_orbit_state(store, tile)
    if current is not None and (meta.get("orbit_state_source") == "default"
                                or str(meta.get("orbit_state") or "").lower() != current):
        return True
    return False


def process_group(group: FetchGroup, emit: Callable[[Outcome], None], stop: threading.Event, *,
                  infos: Mapping[str, TileInfo], store, network: TerrainNetwork, cache_root: Path,
                  source_dirs: Mapping[str, Sequence[str]], force: bool, incidence_deg: float) -> None:
    gid = group.group_id
    sets = {kind: SourceSet(kind, network, source_dirs=source_dirs.get(kind, ()),
                            cache_dir=cache_root / "inputs" / "terrain" / "sources" / kind, report=log.debug)
            for kind in KINDS}
    try:
        for tile in group.tiles:
            if stop.is_set():
                return
            if not needs_build(store, tile, force):
                emit(Outcome(tile, gid, "skipped", "exists"))
                continue
            try:
                product = build_tile(infos[tile], sets, orbit_state=_unified_orbit_state(store, tile),
                                     incidence_deg=incidence_deg, group_id=gid)
                store.write(tile, "terrain", *product.terrain, purpose="inputs")
                store.write(tile, "landcover", *product.landcover, purpose="inputs")
                emit(Outcome(tile, gid, "ok", "", "", product.info))
            except Exception as exc:  # noqa: BLE001 - recorded; the group stays without DONE
                emit(Outcome(tile, gid, "error", "terrain", f"{type(exc).__name__}: {exc}"))
    finally:
        for source_set in sets.values():
            source_set.close()


def _source_dirs(cfg: Mapping) -> dict[str, list[str]]:
    raw = get(cfg, "inputs.terrain.source_dirs", {}) or {}
    if not isinstance(raw, Mapping):
        raise ConfigError("inputs.terrain.source_dirs must map dem/hand/worldcover to folders")
    out = {}
    for kind, value in raw.items():
        if kind not in KINDS:
            raise ConfigError(f"inputs.terrain.source_dirs: unknown kind {kind!r} (known: {KINDS})")
        out[kind] = [str(v) for v in (value if isinstance(value, (list, tuple)) else [value]) if v]
    return out


def _caches(cfg: Mapping, workers: int) -> str:
    from .gdal_env import cache_note
    block = get(cfg, "inputs.fetch.gdal_block_cache_mb", None)
    return cache_note(workers, None if block is None else int(block), get(cfg, "inputs.fetch.gdal_cache_mb", 512))


def run_terrain(ctx, scope: str = "pilot", *, datasets: Iterable[str] | None = None,
                roles: Sequence[str] = SCOPE_ROLES, workers: int | None = None, force: bool = False,
                limit: int | None = None, network: TerrainNetwork | None = None,
                only: Iterable[str] | None = None) -> dict:
    """Build 'terrain' and 'landcover' of the scope's tiles. Returns a summary with 'failed'."""
    cfg = ctx.cfg
    freeze, store = ctx.freeze, ctx.store
    root, cache_root = Path(ctx.corpus_root), Path(ctx.local.cache_root)
    tiles, missing = scope_tiles(freeze, store, scope, roles=roles, datasets=datasets, limit=limit, only=only)
    workers = int(workers if workers is not None else get(cfg, "inputs.fetch.workers", 8))
    incidence = float(get(cfg, "inputs.geometry.incidence_deg", INCIDENCE_DEG))
    block_km = float(get(cfg, "inputs.s1.group_block_km", 50))
    source_dirs = _source_dirs(cfg)
    banner("inputs terrain: GLO-30 DEM, slope, relief, HAND, layover/shadow -> 'terrain'; WorldCover -> 'landcover'", {
        "freeze": freeze.freeze_id, "scope": scope, "roles": ", ".join(roles),
        "tiles": f"{len(tiles)} with a native layer" + (f"; {sum(missing.values())} without" if missing else ""),
        "sources": f"{DEM_BASE} | {HAND_BASE} | {WORLDCOVER_BASE}",
        "local sources": ", ".join(f"{k}: {v}" for k, v in source_dirs.items()) or "none",
        "whole-tile cache": cache_root / "inputs" / "terrain" / "sources",
        "geometry": f"incidence {incidence:g} deg; look direction from the unified post pass (default descending)",
        "workers": workers, "caches": _caches(cfg, workers), "force": force,
        "errors": errors_path(root, "inputs_terrain")}, log)
    if missing:
        log.warning(f"{sum(missing.values())} scope tile(s) have no native layer yet and are left out")
    started = time.monotonic()
    with stage("tile grids and groups", log) as note:
        infos = tile_infos(freeze, store, tiles)
        groups = make_groups(infos, block_km)
        note["summary"] = f"{len(tiles)} tiles in {len(groups)} groups"
    if network is None:
        from .gdal_env import gdal_env
        network = TerrainNetwork(env=gdal_env(get(cfg, "inputs.fetch.gdal_cache_mb", 512),
                                              low_speed_s=int(get(cfg, "inputs.fetch.timeout_s", 120))))

    def process(group: FetchGroup, emit, stop) -> None:
        process_group(group, emit, stop, infos=infos, store=store, network=network, cache_root=cache_root,
                      source_dirs=source_dirs, force=force, incidence_deg=incidence)

    def done_valid(group: FetchGroup, record: dict) -> bool:
        return set(group.tiles) <= set(record.get("tiles_ok") or []) and \
            not any(needs_build(store, t, False) for t in group.tiles)

    with stage(f"terrain of {len(tiles)} tiles in {len(groups)} groups", log) as note:
        outcomes = run_groups("inputs_terrain", "terrain", groups, process, workers=workers, cache_root=cache_root,
                              corpus_root=root, force=force, done_valid=done_valid, roles=freeze.roles, ctx=ctx)
        counts = Counter(o.status for o in outcomes)
        note["summary"] = ", ".join(f"{counts[s]} {s}" for s in ("ok", "skipped", "error"))
    by = summarise(outcomes)
    stats: dict[str, dict[str, list]] = {}
    for o in outcomes:
        if o.status == "ok":
            for key in ("dem_known", "hand_known", "worldcover_known", "layover", "shadow"):
                stats.setdefault(o.dataset, {}).setdefault(key, []).append(float(o.info.get(key, 0.0)))
    def mean(values: list | None) -> float | None:
        return float(np.mean(values)) if values else None

    rows = []
    for dataset in sorted({dataset_of(t) for t in tiles} | set(missing)):
        c, s = by.get(dataset, Counter()), stats.get(dataset, {})
        rows.append({"dataset": dataset, "tiles": sum(1 for t in tiles if dataset_of(t) == dataset),
                     "no native": missing.get(dataset, 0), "ok": c["ok"], "already": c["skipped"],
                     "errors": c["error"], "dem known": mean(s.get("dem_known")),
                     "hand known": mean(s.get("hand_known")), "worldcover known": mean(s.get("worldcover_known")),
                     "layover": mean(s.get("layover")), "shadow": mean(s.get("shadow"))})
    if rows:
        log_table("inputs terrain summary (known shares and layover/shadow shares: means over tiles built now)",
                  rows, logger=log)
    failed = sum(1 for o in outcomes if o.status in ("final", "error"))
    summary = {"finished": now_iso(), "tiles": len(tiles), "missing_native": sum(missing.values()),
               "ok": counts["ok"], "skipped": counts["skipped"], "failed": failed, "errors": counts["error"],
               "by_dataset": rows}
    write_json(root / "build" / "inputs_terrain_summary.json", summary)
    log.info(f"layers in {root / 'tiles'}; {human_time(time.monotonic() - started)}"
             + (f"; failures in {errors_path(root, 'inputs_terrain')}" if failed else ""))
    return summary
