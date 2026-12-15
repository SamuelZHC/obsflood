"""Windowed reads of (remote) rasters onto a tile grid, and first-valid mosaics.

read_onto_grid opens a raster (a signed https URL through GDAL's /vsicurl, or a local path) and reads only the window
covering the target grid through a WarpedVRT (COG range requests), resampled onto the grid (or onto the grid coarsened
to `out_res`). Transient failures (stalls, HTTP 403 from an expired token, 5xx, connection errors) are retried with
fresh signatures and fresh handles that bypass GDAL's /vsicurl cache (CPL_VSIL_CURL_NON_CACHED for the retried URL):
GDAL caches a failed open per URL for the life of the process, so a retry of an unchanged URL (a re-signing that
returns the same token, or no signer) would otherwise fail without any request. A missing source raises SourceMissing
at once: a remote one only on an explicit HTTP 404 (a cached connection failure reads 'does not exist in the file
system' and is retried), a local one when the file is absent. Ported from TRACE-Flood priors/stac.py
(Backend.read, read_static_tile).
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..geo import Grid
from .gdal_env import gdal_env
from .sign import unsigned

RESAMPLING = ("nearest", "bilinear", "cubic", "average", "mode")
REMOTE_MISSING_MARKERS = ("http response code: 404",)
MISSING_MARKERS = REMOTE_MISSING_MARKERS + ("no such file or directory", "does not exist in the file system")
REMOTE_PREFIXES = ("http://", "https://", "/vsicurl/")

# opener(href) -> an open rasterio dataset
Opener = Callable[[str], Any]
# resign(href, force) -> href to read (force after a failed attempt)
Resign = Callable[[str, bool], str]


class SourceMissing(FileNotFoundError):
    """The raster does not exist (HTTP 404, missing file): never retried."""


class ReadError(RuntimeError):
    """Every attempt to read a raster failed (network, token, decoding)."""


def as_grid(grid: Grid | Mapping) -> Grid:
    """A geo.Grid from a Grid or its dict form ({'crs', 'transform', 'width', 'height'})."""
    if isinstance(grid, Grid):
        return grid
    if isinstance(grid, Mapping) and {"crs", "transform", "width", "height"} <= set(grid):
        return Grid.from_dict(grid)
    raise ValueError(f"not a grid: {grid!r}")


def coarse_grid(grid: Grid | Mapping, res: float) -> Grid:
    """The grid coarsened to `res` metres: same origin and CRS, ceil(width * a / res) x ceil(height * |e| / res)
    pixels (a 10 m grid of H x W at 20 m is ceil(H/2) x ceil(W/2) and may extend half a coarse pixel further)."""
    grid = as_grid(grid)
    a, b, c, d, e, f = grid.transform[:6]
    if b or d:
        raise ValueError("coarse_grid needs a north-up grid without rotation")
    res = float(res)
    if not res > 0:
        raise ValueError(f"resolution must be positive, got {res}")
    fx, fy = res / abs(a), res / abs(e)
    width = max(1, int(math.ceil(grid.width / fx - 1e-9)))
    height = max(1, int(math.ceil(grid.height / fy - 1e-9)))
    return Grid(grid.crs, (math.copysign(res, a), 0.0, c, 0.0, math.copysign(res, e), f), width, height)


def bbox_wgs84(grid: Grid | Mapping) -> tuple[float, float, float, float]:
    """(minlon, minlat, maxlon, maxlat) of a grid (densified edges)."""
    return as_grid(grid).lonlat_bounds()


def is_remote(href: str) -> bool:
    return str(href).lower().startswith(REMOTE_PREFIXES)


def is_missing(exc: BaseException, href: str | None = None) -> bool:
    """Whether a read failure means the source does not exist. For a remote href only an explicit HTTP 404 does:
    GDAL reports a connection failure (refused, reset, DNS, proxy) of a URL whose earlier open failed as 'does not
    exist in the file system', which is transient."""
    text = str(exc).lower()
    if href is not None and is_remote(href):
        return any(marker in text for marker in REMOTE_MISSING_MARKERS)
    return isinstance(exc, FileNotFoundError) or any(marker in text for marker in MISSING_MARKERS)


def uncached_options(options: Mapping[str, str], href: str) -> dict:
    """GDAL options that make /vsicurl skip its cache for `href` (CPL_VSIL_CURL_NON_CACHED: the cached state of a
    failed open is ignored and cleared, so the request reaches the server). Local paths: the options unchanged."""
    out = dict(options)
    if is_remote(href):
        path = str(href) if str(href).startswith("/vsicurl/") else "/vsicurl/" + str(href)
        out["CPL_VSIL_CURL_NON_CACHED"] = ":".join(filter(None, [options.get("CPL_VSIL_CURL_NON_CACHED"), path]))
    return out


class HandleCache:
    """Open datasets of one worker (one fetch group), keyed by the unsigned href (and overview level); closed
    together. Not shared between threads."""

    def __init__(self, opener: Opener | None = None):
        self.opener = opener
        self._open: dict[str, Any] = {}

    def get(self, key: str, href: str, **options) -> Any:
        if key not in self._open:
            self._open[key] = open_raster(href, self.opener, **options)
        return self._open[key]

    def drop(self, key: str) -> None:
        for name in [k for k in self._open if k == key or k.startswith(key + "#")]:
            handle = self._open.pop(name, None)
            if handle is not None:
                try:
                    handle.close()
                except Exception:  # noqa: BLE001 - a broken handle is dropped anyway
                    pass

    def close(self) -> None:
        for key in list(self._open):
            self.drop(key)

    def __len__(self) -> int:
        return len(self._open)

    def __enter__(self) -> "HandleCache":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def open_raster(href: str, opener: Opener | None = None, **options) -> Any:
    """rasterio.open(href, **options), or the injected opener."""
    if opener is not None:
        return opener(href, **options) if options else opener(href)
    import rasterio
    return rasterio.open(href, **options)


def overview_level(src: Any, out_res: float | None, band: int = 1) -> int | None:
    """Index of the coarsest internal overview whose resolution does not exceed `out_res` (projected sources only;
    None when the full resolution should be read)."""
    if not out_res:
        return None
    try:
        crs = src.crs
        if crs is None or not crs.is_projected:
            return None
        factors = list(src.overviews(band))
        res = abs(float(src.transform.a))
    except Exception:  # noqa: BLE001 - a source without overview information is read at full resolution
        return None
    level = None
    for index, factor in enumerate(factors):
        if res * factor <= float(out_res) * 1.001:
            level = index
    return level


def read_onto_grid(href: str, grid: Grid | Mapping, resampling: str = "bilinear", src_nodata: float | None = None,
                   dst_nodata: float = np.nan, out_res: float | None = None, *, band: int = 1, attempts: int = 4,
                   resign: Resign | None = None, opener: Opener | None = None, handles: HandleCache | None = None,
                   sleep: Callable[[float], None] = time.sleep, env: Mapping[str, str] | None = None,
                   use_overview: bool = False) -> np.ndarray:
    """Band `band` of the raster at `href` on `grid` (or on coarse_grid(grid, out_res)) as float32.

    Pixels outside the source or at its nodata (src_nodata, default the file's own) get `dst_nodata` (NaN by
    default). With `use_overview` and `out_res`, the coarsest internal overview not coarser than out_res is read
    (e.g. the 20 m level of a 10 m COG). Up to `attempts` tries: each retry waits 2, 4, 8 ... s (at most 60), asks
    `resign(href, True)` for a fresh signature and opens a fresh handle past GDAL's /vsicurl cache (the cached
    failure of the earlier attempt would answer an unchanged URL without a request). A missing source (an explicit
    HTTP 404; an absent local file) raises SourceMissing without retrying."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    if resampling not in RESAMPLING:
        raise ValueError(f"resampling {resampling!r} not in {RESAMPLING}")
    target = coarse_grid(grid, out_res) if out_res else as_grid(grid)
    method = getattr(Resampling, resampling)
    key = unsigned(href)
    options = dict(env) if env is not None else gdal_env()
    attempts = max(1, int(attempts))
    last: BaseException | None = None
    for attempt in range(1, attempts + 1):
        owned: list[Any] = []

        def acquire(name: str, url: str, owned: list = owned, **open_options) -> Any:
            if handles is not None:
                return handles.get(name, url, **open_options)
            handle = open_raster(url, opener, **open_options)
            owned.append(handle)
            return handle

        try:
            current = resign(href, attempt > 1) if resign is not None else href
            with rasterio.Env(**(uncached_options(options, key) if attempt > 1 else options)):
                src = acquire(key, current)
                level = overview_level(src, out_res, band) if use_overview else None
                if level is not None:
                    src = acquire(f"{key}#ovr{level}", current, overview_level=level)
                nodata = src_nodata if src_nodata is not None else src.nodata
                with WarpedVRT(src, crs=target.crs, transform=target.affine(), width=target.width,
                               height=target.height, resampling=method, src_nodata=nodata, nodata=dst_nodata,
                               dtype="float32") as vrt:
                    out = vrt.read(band)
            return np.asarray(out, np.float32)
        except Exception as exc:  # noqa: BLE001 - classified: missing sources fail at once, others retry
            if handles is not None:
                handles.drop(key)
            if is_missing(exc, key):
                raise SourceMissing(f"{key}: {exc}") from exc
            last = exc
            if attempt < attempts:
                sleep(min(60.0, 2.0 ** attempt))
        finally:
            for handle in owned:
                try:
                    handle.close()
                except Exception:  # noqa: BLE001
                    pass
    raise ReadError(f"{key}: {attempts} attempt(s) failed; last {type(last).__name__}: {last}") from last


def positive(array: np.ndarray) -> np.ndarray:
    """Valid linear power: finite and > 0."""
    with np.errstate(invalid="ignore"):
        return np.isfinite(array) & (array > 0)


def mosaic_first_valid(arrays: Sequence[np.ndarray], *, valid: Callable[[np.ndarray], np.ndarray] | None = None
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel, the first array (in the given order) that is valid there wins. Arrays share one shape (..., H, W);
    a pixel is valid in an array when `valid` (default finite) holds for every leading index. Returns the mosaic
    (float32, NaN where no array is valid) and the filled mask (H, W)."""
    arrays = [np.asarray(a, np.float32) for a in arrays]
    if not arrays:
        raise ValueError("mosaic of no arrays")
    shape = arrays[0].shape
    if len(shape) < 2:
        raise ValueError(f"arrays must end with (H, W), got {shape}")
    if any(arr.shape != shape for arr in arrays):
        raise ValueError(f"mosaic shapes differ: {sorted({a.shape for a in arrays})}")
    out = np.full(shape, np.nan, np.float32)
    filled = np.zeros(shape[-2:], bool)
    for arr in arrays:
        ok = np.asarray((valid or np.isfinite)(arr), bool)
        if ok.shape != shape[-2:]:
            ok = ok.reshape((-1,) + shape[-2:]).all(axis=0)
        take = ok & ~filled
        if take.any():
            out[..., take] = arr[..., take]
            filled |= take
        if filled.all():
            break
    return out, filled
