"""Raster reading with explicit masks and georeference (no silent value-based no-data), strict label decoding and the
grid checks of rasters combined pixel by pixel.

Port of TRACE-Flood prepare/rasters.py and the grid helpers of prepare/sources.py (_corners, grid_offset_px, _Grid,
raster_grid, _check_pairing, _check_stack). Differences: invalid SAR is NaN (not 0), CRS reprojection of corners goes
through pyproj, label codes map to schema codes, and paths may be GDAL virtual paths (/vsisubfile/... into a tar or a
tortilla archive).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ...geo import Grid
from ...native import raise_if_environment
from ...schema import UNKNOWN

PIL_SUFFIXES = (".png", ".jpg", ".jpeg")
STACK_TOLERANCE_PX = 0.5      # files stacked as channels of one array: no shift is tolerable (never resampled)
PAIR_TOLERANCE_PX = 1.0       # rasters paired by resampling to one array size
POWER_FLOOR = 1e-6            # linear power floor before dB (-60 dB)
DEM_MIN_M = -500.0
DEM_FILL = -9999.0


def _rasterio():
    import rasterio
    from rasterio.errors import NotGeoreferencedWarning
    warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
    return rasterio


def _uses_pil(path: str | Path) -> bool:
    text = str(path)
    return not text.startswith("/vsi") and Path(text).suffix.lower() in PIL_SUFFIXES


def _window(window: Sequence[int] | None):
    if window is None:
        return None
    from rasterio.windows import Window
    row, col, height, width = (int(v) for v in window)
    return Window(col, row, width, height)


# ------------------------------------------------------------------ grids from headers
@dataclass
class HeaderGrid:
    """The georeference of a raster from its header only (no pixels): crs, transform (a..f), shape (H, W)."""
    crs: str
    transform: tuple | None
    shape: tuple[int, int]

    @classmethod
    def of(cls, grid: Grid) -> "HeaderGrid":
        return cls(grid.crs, tuple(grid.transform[:6]), grid.shape)

    def to_grid(self) -> Grid:
        if not self.crs or self.transform is None:
            raise ValueError("a raster without georeference has no grid")
        return Grid(self.crs, tuple(float(v) for v in self.transform[:6]), int(self.shape[1]), int(self.shape[0]))


def header(path: str | Path) -> dict:
    """Header of a GeoTIFF (or GDAL virtual path): grid (HeaderGrid), count, dtypes, nodata, descriptions, tags.
    No pixel is read."""
    rasterio = _rasterio()
    with rasterio.open(str(path)) as src:
        t = src.transform
        identity = t.is_identity
        crs = src.crs.to_string() if src.crs else ""
        return {"grid": HeaderGrid(crs if not identity else "", None if identity else (t.a, t.b, t.c, t.d, t.e, t.f),
                                   (int(src.height), int(src.width))),
                "count": int(src.count), "dtypes": list(src.dtypes), "nodata": src.nodata,
                "descriptions": [d or "" for d in src.descriptions], "tags": {str(k): str(v) for k, v in
                                                                               src.tags().items()}}


def raster_grid(path: str | Path | None) -> HeaderGrid | None:
    """The georeference of a GeoTIFF from its header, or None for files without one (PNG, plain arrays)."""
    if path is None or _uses_pil(path):
        return None
    grid = header(path)["grid"]
    return grid if grid.crs and grid.transform is not None else None


def window_grid(grid: HeaderGrid, window: Sequence[int]) -> HeaderGrid:
    """The grid of a pixel window (row, col, height, width) of `grid`."""
    row, col, height, width = (int(v) for v in window)
    if grid.transform is None:
        return HeaderGrid(grid.crs, None, (height, width))
    a, b, c, d, e, f = grid.transform
    return HeaderGrid(grid.crs, (a, b, c + a * col + b * row, d, e, f + d * col + e * row), (height, width))


# ------------------------------------------------------------------ pixels
@dataclass
class Raster:
    """Pixels (H, W, C float32) with their explicit validity and georeference."""
    data: np.ndarray                 # H, W, C float32
    explicit_valid: np.ndarray       # H, W bool: GDAL mask / nodata value / finite
    crs: str = ""
    transform: tuple | None = None   # affine (a, b, c, d, e, f)
    tags: dict = field(default_factory=dict)
    descriptions: list = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.data.shape[0]), int(self.data.shape[1])

    @property
    def grid(self) -> HeaderGrid:
        return HeaderGrid(self.crs, self.transform, self.shape)


def read_raster(path: str | Path, bands: Sequence[int] | None = None, *,
                window: Sequence[int] | None = None) -> Raster:
    """Bands (zero-based; all when None) as H x W x C float32 with the explicit validity (GDAL mask of every band and
    finite values); `window` = (row, col, height, width)."""
    if _uses_pil(path):
        if window is not None:
            raise ValueError(f"{path}: windowed reads need a GeoTIFF")
        from PIL import Image
        array = np.asarray(Image.open(path)).astype(np.float32)
        if array.ndim == 2:
            array = array[..., None]
        if bands is not None:
            if max(bands) >= array.shape[-1]:
                raise ValueError(f"{path}: {array.shape[-1]} channels cannot supply {list(bands)}")
            array = array[..., list(bands)]
        return Raster(array, np.isfinite(array).all(axis=-1))
    rasterio = _rasterio()
    with rasterio.open(str(path)) as src:
        indices = [int(b) + 1 for b in bands] if bands is not None else list(range(1, src.count + 1))
        if not indices or max(indices) > src.count or min(indices) < 1:
            raise ValueError(f"{path}: {src.count} bands cannot supply {list(bands or [])}")
        win = _window(window)
        data = np.moveaxis(src.read(indices, window=win), 0, -1).astype(np.float32)
        mask = (src.read_masks(indices, window=win) > 0).all(axis=0)
        identity = src.transform.is_identity
        t = src.transform
        transform = (t.a, t.b, t.c, t.d, t.e, t.f)
        if window is not None:
            transform = window_grid(HeaderGrid("", transform, (0, 0)), window).transform
        crs = src.crs.to_string() if src.crs else ""
        tags = {str(k): str(v) for k, v in src.tags().items()}
        descriptions = [src.descriptions[i - 1] or "" for i in indices]
    valid = mask & np.isfinite(data).all(axis=-1)
    return Raster(data, valid, crs if not identity else "", None if identity else transform, tags, descriptions)


def read_band(path: str | Path, *, window: Sequence[int] | None = None) -> np.ndarray:
    """Band 1 exactly as stored (no mask, no scaling): masks like Kuro Siwo's `mask` carry label 0 under nodata=0."""
    rasterio = _rasterio()
    with rasterio.open(str(path)) as src:
        return src.read(1, window=_window(window))


def read_codes(path: str | Path, *, window: Sequence[int] | None = None) -> np.ndarray:
    """A label band as int64 without any rescaling; float labels must hold finite integers."""
    if _uses_pil(path):
        from PIL import Image
        array = np.asarray(Image.open(path))
        if array.ndim == 3:
            if not (array == array[..., :1]).all():
                raise ValueError(f"{path}: multi-channel label with differing channels")
            array = array[..., 0]
        if window is not None:
            row, col, height, width = (int(v) for v in window)
            array = array[row:row + height, col:col + width]
    else:
        array = read_band(path, window=window)
    if np.issubdtype(array.dtype, np.floating):
        if not np.isfinite(array).all() or not np.equal(array, np.round(array)).all():
            raise ValueError(f"{path}: label holds non-integer values")
    return array.astype(np.int64)


def footprint_outside(data: np.ndarray) -> np.ndarray:
    """All-zero regions (every band 0) connected to the tile border: outside the acquisition footprint. Interior
    zero pixels, such as calm water quantised to DN 0, stay valid."""
    from scipy import ndimage
    zero = (data == 0).all(axis=-1)
    if not zero.any():
        return zero
    labels, _ = ndimage.label(zero, structure=np.ones((3, 3), bool))
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    border = border[border > 0]
    return np.isin(labels, border)


def sar_valid(raster: Raster) -> np.ndarray:
    """Explicit validity minus the border-connected all-zero fill."""
    return raster.explicit_valid & ~footprint_outside(raster.data)


def optical_nodata_valid(raster: Raster) -> np.ndarray:
    """Optical validity from the no-data mask only: explicit mask and all-band zero fill."""
    return raster.explicit_valid & ~(raster.data == 0).all(axis=-1)


def decode_labels(raw: np.ndarray, codes: Mapping[int, int], where: str) -> tuple[np.ndarray, dict[int, int]]:
    """Strictly map raw label codes to schema codes (uint8, UNKNOWN by default); an unregistered code is an error."""
    table = {int(k): int(v) for k, v in codes.items()}
    values, counts = np.unique(np.asarray(raw), return_counts=True)
    unknown = [int(v) for v in values if int(v) not in table]
    if unknown:
        raise ValueError(f"{where}: unregistered label codes {unknown[:10]}; registered {sorted(table)}. "
                         "Verify the archive semantics before registering them (corpus.<dataset>.label_codes).")
    out = np.full(np.shape(raw), UNKNOWN, np.uint8)
    for code, value in table.items():
        out[raw == code] = value
    return out, {int(v): int(c) for v, c in zip(values, counts)}


def power_to_db(power: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """10 log10(max(P, 1e-6)) where valid, NaN elsewhere (float32)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        db = 10.0 * np.log10(np.maximum(np.asarray(power, np.float64), POWER_FLOOR))
    db = db.astype(np.float32)
    db[..., ~np.asarray(valid, bool)] = np.nan
    return db


def read_dem(path: str | Path, *, window: Sequence[int] | None = None) -> tuple[np.ndarray, HeaderGrid]:
    """Band 1 in metres, NaN where the GDAL mask is off, not finite, below -500 m or the untagged -9999 fill."""
    raster = read_raster(path, [0], window=window)
    dem = raster.data[..., 0]
    valid = raster.explicit_valid & np.isfinite(dem) & (dem > DEM_MIN_M) & (dem != DEM_FILL)
    return np.where(valid, dem, np.nan).astype(np.float32), raster.grid


def resample_to(array: np.ndarray, shape: tuple[int, int], *, nearest: bool) -> np.ndarray:
    """Resize (H, W[, C]) to `shape` with OpenCV (nearest keeps the dtype, bilinear gives float32)."""
    if array.shape[:2] == tuple(shape):
        return array
    import cv2
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    squeeze = array.ndim == 2
    src = array[..., None] if squeeze else array
    channels = [cv2.resize(src[..., i].astype(np.float32), (shape[1], shape[0]), interpolation=interp)
                for i in range(src.shape[-1])]
    out = np.stack(channels, axis=-1)
    out = out[..., 0] if squeeze else out
    return out.astype(array.dtype) if nearest else out.astype(np.float32)


def bounds_of(transform: Sequence[float] | None, height: int, width: int) -> tuple[float, float, float, float] | None:
    """(x0, y0, x1, y1) of a grid in its CRS, or None without a transform."""
    if transform is None:
        return None
    a, b, c, d, e, f = transform[:6]
    xs = [c, c + a * width, c + b * height, c + a * width + b * height]
    ys = [f, f + d * width, f + e * height, f + d * width + e * height]
    return (min(xs), min(ys), max(xs), max(ys))


def pixel_size(transform: Sequence[float] | None, crs: str) -> float | None:
    """Pixel size in CRS units (degrees scaled by 111320 m on geographic CRSs: approximate)."""
    if transform is None:
        return None
    a, b, c, d, e, f = transform[:6]
    size = float(np.sqrt(abs(a * e - b * d)))
    if crs and _is_geographic(crs):
        return size * 111320.0
    return size


def _is_geographic(crs: str) -> bool:
    try:
        from pyproj import CRS
        return bool(CRS.from_user_input(crs).is_geographic)
    except Exception as exc:  # noqa: BLE001 - an unparsable CRS string (a pyproj that cannot load is raised)
        raise_if_environment(exc, "CRS check")
        return str(crs).upper() in {"EPSG:4326", "OGC:CRS84"}


# ------------------------------------------------------------------ grid checks
def _corners(raster) -> list[tuple[float, float]] | None:
    """World coordinates of the four grid corners in pixel order: (row 0, col 0), (row 0, col W), (row H, col 0),
    (row H, col W). Compared corner by corner they catch shifts, scale errors and flipped or rotated axes, which a
    comparison of bounding boxes does not."""
    if raster.transform is None:
        return None
    a, b, c, d, e, f = raster.transform[:6]
    h, w = raster.shape
    return [(c + a * col + b * row, f + d * col + e * row) for row, col in ((0, 0), (0, w), (h, 0), (h, w))]


def _same_crs(a: str, b: str) -> bool:
    if str(a) == str(b):
        return True
    from pyproj import CRS
    return CRS.from_user_input(a) == CRS.from_user_input(b)


def grid_offset_px(reference, other) -> float | None:
    """Largest distance between corresponding grid corners, in reference pixels; None when either raster has no
    georeference. Another CRS is handled by reprojecting the other raster's corners."""
    ref, oth = _corners(reference), _corners(other)
    if ref is None or oth is None or not reference.crs or not other.crs:
        return None
    if not _same_crs(reference.crs, other.crs):
        from ...geo import transform_points
        xs, ys = transform_points(str(other.crs), str(reference.crs), [p[0] for p in oth], [p[1] for p in oth])
        oth = list(zip(xs.tolist(), ys.tolist()))
    a, b, _, d, e, _ = reference.transform[:6]
    px = float(np.hypot(a, d)) or 1.0
    py = float(np.hypot(b, e)) or 1.0
    return float(max(max(abs(r[0] - o[0]), abs(r[1] - o[1])) / min(px, py) for r, o in zip(ref, oth)))


def _record(checks: dict, key: str, offset: float | None) -> None:
    if offset is None:
        checks.setdefault(key, "not_georeferenced")
        return
    previous = checks.get(key)
    checks[key] = max(offset, previous) if isinstance(previous, float) else offset


def check_stack(where: str, reference, others: Sequence, role: str, checks: dict, *,
                tolerance: float = STACK_TOLERANCE_PX) -> None:
    """Rasters combined pixel by pixel (channels, masks read through one window) must have the same size and, when
    georeferenced, the same grid within half a pixel; else one pixel would mix different ground. Records
    checks['<role>_grid_offset_px'] (the largest offset)."""
    for other in others:
        if tuple(other.shape) != tuple(reference.shape):
            raise ValueError(f"{where}: the {role} raster differs in size ({tuple(reference.shape)} vs "
                             f"{tuple(other.shape)}); refusing to combine them pixel by pixel")
        offset = grid_offset_px(reference, other)
        _record(checks, f"{role}_grid_offset_px", offset)
        if offset is not None and offset > tolerance:
            raise ValueError(f"{where}: the {role} raster's grid differs by {offset:.2f} pixels (tolerance "
                             f"{tolerance}); refusing to combine them pixel by pixel")


def check_pairing(where: str, reference, other, role: str, checks: dict) -> None:
    """Rasters paired by resampling to one array size must cover the same ground: corners within one pixel."""
    offset = grid_offset_px(reference, other)
    _record(checks, f"{role}_grid_offset_px", offset)
    if offset is not None and offset > PAIR_TOLERANCE_PX:
        raise ValueError(f"{where}: the {role} raster's footprint is {offset:.1f} pixels away from the reference "
                         f"(tolerance {PAIR_TOLERANCE_PX}); refusing to pair them")


def fraction(mask: np.ndarray) -> float:
    """Share of True values (0.0 for an empty mask)."""
    return float(np.asarray(mask, bool).mean()) if np.size(mask) else 0.0


def describe_array(values: Any) -> dict:
    """Median and quantiles of the finite values (QA notes; never of labels)."""
    arr = np.asarray(values, np.float64)
    arr = arr[np.isfinite(arr)]
    if not arr.size:
        return {"n": 0}
    q = np.percentile(arr, [5, 50, 95])
    return {"n": int(arr.size), "p05": float(q[0]), "p50": float(q[1]), "p95": float(q[2])}
