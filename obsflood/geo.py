"""Grids, projections, footprints and distances.

Every tile lives on one canonical grid: its native grid when that is a projected metric CRS at 10 m (ImpactMesh,
GEOID), otherwise (Kuro Siwo in EPSG:3857, Sen1Floods11 in EPSG:4326) the UTM zone of its centre at 10 m, snapped to
whole 10 m multiples. All layers of a tile (native SAR, labels, the RTC chain, terrain, land cover) are warped onto it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np

EARTH_KM = 6371.0088
TARGET_RES_M = 10.0


@dataclass(frozen=True)
class Grid:
    """A north-up raster grid: crs ('EPSG:32633'), transform (a, b, c, d, e, f) as rasterio.Affine, width, height."""
    crs: str
    transform: tuple
    width: int
    height: int

    @property
    def res(self) -> tuple[float, float]:
        return abs(self.transform[0]), abs(self.transform[4])

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        a, b, c, d, e, f = self.transform[:6]
        xs = (c, c + a * self.width)
        ys = (f, f + e * self.height)
        return min(xs), min(ys), max(xs), max(ys)

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    def affine(self):
        from rasterio.transform import Affine
        return Affine(*self.transform[:6])

    def to_dict(self) -> dict:
        return {"crs": self.crs, "transform": [float(v) for v in self.transform[:6]], "width": int(self.width),
                "height": int(self.height)}

    @classmethod
    def from_dict(cls, data) -> "Grid":
        return cls(str(data["crs"]), tuple(float(v) for v in data["transform"][:6]), int(data["width"]),
                   int(data["height"]))

    def lonlat_bounds(self) -> tuple[float, float, float, float]:
        return transform_bounds(self.crs, "EPSG:4326", self.bounds)


def crs_string(crs) -> str:
    """'EPSG:<code>' when the CRS has one, else its WKT."""
    from pyproj import CRS
    c = CRS.from_user_input(crs)
    code = c.to_epsg()
    return f"EPSG:{code}" if code else c.to_wkt()


def utm_epsg(lon: float, lat: float) -> int:
    zone = int(math.floor((float(lon) + 180.0) / 6.0)) % 60 + 1
    if 56.0 <= lat < 64.0 and 3.0 <= lon < 12.0:          # Norway exception
        zone = 32
    if 72.0 <= lat < 84.0 and lon >= 0.0:                 # Svalbard exceptions
        zone = 31 if lon < 9 else 33 if lon < 21 else 35 if lon < 33 else 37 if lon < 42 else zone
    return (32600 if lat >= 0 else 32700) + zone


@lru_cache(maxsize=256)
def _transformer(src: str, dst: str):
    from pyproj import Transformer
    return Transformer.from_crs(src, dst, always_xy=True)


def transform_points(src: str, dst: str, xs: Sequence[float], ys: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    out = _transformer(str(src), str(dst)).transform(np.asarray(xs, float), np.asarray(ys, float))
    return np.asarray(out[0]), np.asarray(out[1])


def transform_bounds(src: str, dst: str, bounds: Sequence[float], densify: int = 21) -> tuple:
    """Bounds reprojected with densified edges (min/max over the projected outline)."""
    x0, y0, x1, y1 = bounds
    t = np.linspace(0.0, 1.0, densify)
    xs = np.concatenate([x0 + (x1 - x0) * t, np.full_like(t, x1), x1 - (x1 - x0) * t, np.full_like(t, x0)])
    ys = np.concatenate([np.full_like(t, y0), y0 + (y1 - y0) * t, np.full_like(t, y1), y1 - (y1 - y0) * t])
    px, py = transform_points(src, dst, xs, ys)
    ok = np.isfinite(px) & np.isfinite(py)
    if not ok.any():
        raise ValueError(f"bounds {bounds} do not project from {src} to {dst}")
    return float(px[ok].min()), float(py[ok].min()), float(px[ok].max()), float(py[ok].max())


def is_metric_10m(grid: Grid, tolerance: float = 0.05) -> bool:
    from pyproj import CRS
    crs = CRS.from_user_input(grid.crs)
    if not crs.is_projected or crs.to_epsg() in (3857, 900913):
        return False
    rx, ry = grid.res
    return abs(rx - TARGET_RES_M) <= tolerance and abs(ry - TARGET_RES_M) <= tolerance \
        and grid.transform[1] == 0 and grid.transform[3] == 0


def canonical_grid(native: Grid, res: float = TARGET_RES_M) -> Grid:
    """The native grid when it is projected, metric and 10 m; else a UTM 10 m grid covering the native footprint,
    snapped to multiples of `res`."""
    if is_metric_10m(native):
        return native
    lon0, lat0, lon1, lat1 = native.lonlat_bounds()
    epsg = utm_epsg((lon0 + lon1) / 2.0, (lat0 + lat1) / 2.0)
    x0, y0, x1, y1 = transform_bounds(native.crs, f"EPSG:{epsg}", native.bounds)
    x0, y0 = math.floor(x0 / res) * res, math.floor(y0 / res) * res
    x1, y1 = math.ceil(x1 / res) * res, math.ceil(y1 / res) * res
    width, height = max(1, int(round((x1 - x0) / res))), max(1, int(round((y1 - y0) / res)))
    return Grid(f"EPSG:{epsg}", (res, 0.0, x0, 0.0, -res, y1), width, height)


def grid_window(grid: Grid, bounds: Sequence[float]) -> tuple[int, int, int, int]:
    """(row0, col0, row1, col1) of `bounds` (in the grid CRS) clipped to the grid."""
    a, _, c, _, e, f = grid.transform[:6]
    x0, y0, x1, y1 = bounds
    col0, col1 = int(math.floor((x0 - c) / a)), int(math.ceil((x1 - c) / a))
    row0, row1 = int(math.floor((y1 - f) / e)), int(math.ceil((y0 - f) / e))
    return (max(0, row0), max(0, col0), min(grid.height, row1), min(grid.width, col1))


# ------------------------------------------------------------------ distances on lon/lat boxes
def haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def _lon_gap(a0, a1, b0, b1):
    """Longitude gap in degrees between [a0,a1] and [b0,b1] (0 when they overlap), across the antimeridian."""
    gaps = []
    for shift in (-360.0, 0.0, 360.0):
        lo, hi = b0 + shift, b1 + shift
        gaps.append(np.maximum(0.0, np.maximum(lo - a1, a0 - hi)))
    return np.minimum.reduce(gaps)


def box_distance_km(a: Sequence[float], b: Sequence[float]) -> float:
    """Shortest distance between two lon/lat boxes (minlon, minlat, maxlon, maxlat), 0 when they touch."""
    dlon = float(_lon_gap(a[0], a[2], b[0], b[2]))
    dlat = max(0.0, b[1] - a[3], a[1] - b[3])
    lat = (max(a[1], b[1]) + min(a[3], b[3])) / 2.0 if dlat == 0 else (a[1] + a[3] + b[1] + b[3]) / 4.0
    x = math.radians(dlon) * math.cos(math.radians(lat)) * EARTH_KM
    y = math.radians(dlat) * EARTH_KM
    return math.hypot(x, y)


def boxes_within(boxes: np.ndarray, km: float) -> list[tuple[int, int]]:
    """Index pairs (i < j) of lon/lat boxes no more than `km` apart, via a grid hash (no all-pairs loop)."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    if len(boxes) < 2:
        return []
    cell = max(km / 111.0, 0.05) * 2.0                  # degrees; a box may span several cells
    pad_lat = km / 111.0
    index: dict[tuple[int, int], list[int]] = {}
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        pad_lon = km / (111.0 * max(math.cos(math.radians(max(abs(y0), abs(y1)))), 0.05))
        for gx in range(int(math.floor((x0 - pad_lon) / cell)), int(math.floor((x1 + pad_lon) / cell)) + 1):
            for gy in range(int(math.floor((y0 - pad_lat) / cell)), int(math.floor((y1 + pad_lat) / cell)) + 1):
                index.setdefault((gx % int(round(360 / cell)), gy), []).append(i)
    pairs = set()
    for members in index.values():
        if len(members) < 2:
            continue
        for p in range(len(members)):
            for q in range(p + 1, len(members)):
                i, j = members[p], members[q]
                key = (i, j) if i < j else (j, i)
                if key not in pairs and box_distance_km(boxes[i], boxes[j]) <= km:
                    pairs.add(key)
    return sorted(pairs)


# ------------------------------------------------------------------ continents (coarse, deterministic)
CONTINENTS = ("Africa", "Asia", "Europe", "North America", "South America", "Oceania")


def _africa(lon: float, lat: float) -> bool:
    if lat < -36.0 or lat > 37.5:
        return False
    if lon < 11.6:                                   # Atlantic coast, Maghreb (Tunisia reaches 37.3 N)
        return lat < 35.95 or (lon > 7.5 and lat < 37.4)
    if lon < 32.5:                                   # Libya, Egypt; Sicily and Crete stay in Europe
        return lat < 33.5
    if lon < 52.0:                                   # Horn of Africa; the Red Sea line separates Arabia
        return lat < 12.0 or (lat < 30.0 and lon < 43.3 - 0.62 * (lat - 12.6))
    return False


def continent_of(lon: float, lat: float) -> str:
    """A coarse continent from a point (boxes and two coast lines, documented in legacy/round6_8/docs/DATA_EN.md). Deterministic,
    offline, used only to stratify folds and to report; never a source of labels."""
    lon = ((float(lon) + 180.0) % 360.0) - 180.0
    lat = float(lat)
    if lon < -150.0 and lat < 30.0:
        return "Oceania"
    if lon < -30.0:
        return "North America" if lat >= 13.0 or (lat >= 7.0 and lon < -77.0) else "South America"
    if (lon >= 110.0 and lat <= -10.0) or (lon >= 130.0 and lat < 0.0) or (lon >= 150.0 and lat < 20.0):
        return "Oceania"
    if lon >= 60.0:
        return "Asia"
    if _africa(lon, lat):
        return "Africa"
    if lon < 26.0 or (lon < 29.0 and lat > 40.5) or lat >= 46.0:
        return "Europe"
    return "Asia"


def lonlat_area_km2(box: Sequence[float]) -> float:
    x0, y0, x1, y1 = box
    return abs(math.radians(x1 - x0) * (math.sin(math.radians(y1)) - math.sin(math.radians(y0)))) * EARTH_KM ** 2


def union_box(boxes: Iterable[Sequence[float]]) -> tuple[float, float, float, float]:
    arr = np.asarray(list(boxes), float).reshape(-1, 4)
    return float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 2].max()), float(arr[:, 3].max())
