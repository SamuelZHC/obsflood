"""Terrain derivatives on a tile grid (slope, relief) and the SAR layover/shadow mask.

Slope and relief follow TRACE-Flood oha/assets._terrain: central differences (np.gradient) with the metric pixel
spacing of the grid, slope in degrees; relief = max - min over 9 x 9; a value is unknown (NaN) where any pixel of its
stencil is unknown. Callers read the DEM onto the grid padded by a few pixels so the tile border stays known.

Layover/shadow (SPEC 3.5; a local, per-pixel rule, no propagation along range): Sentinel-1 looks right of its
track. Look azimuth (ground direction from the sensor to the target, clockwise from grid north) = heading + 90 deg,
with heading about -12 deg ascending (look about 78 deg, towards east) and about 192 deg descending (look about
-78 deg, towards west). Incidence theta = 39 deg (IW mid swath; constant). The terrain slope along the look
direction s_r = atan(dz/dl) is positive when the terrain faces the sensor (it rises away from the sensor). Layover
where s_r > theta; shadow where -s_r > 90 - theta. Grid north is used for true north (UTM convergence of a few
degrees is ignored). Unknown DEM stencils are flagged neither way.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from ..geo import Grid
from ..schema import GEOM_LAYOVER, GEOM_SHADOW

INCIDENCE_DEG = 39.0
HEADING_DEG = {"ascending": -12.0, "descending": 192.0}
DEFAULT_ORBIT_STATE = "descending"
RELIEF_PX = 9


def look_azimuth_deg(orbit_state: str) -> float:
    """Ground look azimuth (degrees clockwise from north, in (-180, 180]) of a right-looking pass."""
    state = str(orbit_state or "").lower()
    if state not in HEADING_DEG:
        raise ValueError(f"orbit state {orbit_state!r} not in {sorted(HEADING_DEG)}")
    azimuth = HEADING_DEG[state] + 90.0
    while azimuth > 180.0:
        azimuth -= 360.0
    while azimuth <= -180.0:
        azimuth += 360.0
    return azimuth


def pixel_size_m(grid: Grid) -> tuple[float, float]:
    """Ground spacing (dx, dy) in metres of a north-up grid: projected units, Web Mercator scaled by cos(lat) at the
    grid centre, geographic degrees converted at the centre latitude."""
    from pyproj import CRS
    a, b, _, d, e, _ = grid.transform[:6]
    if b or d:
        raise ValueError("terrain derivatives need a north-up grid")
    crs = CRS.from_user_input(grid.crs)
    x0, y0, x1, y1 = grid.bounds
    if crs.is_geographic:
        lat = math.radians((y0 + y1) / 2.0)
        return abs(a) * 111320.0 * max(math.cos(lat), 1e-6), abs(e) * 110574.0
    if not crs.is_projected:
        raise ValueError(f"unsupported CRS for metric spacing: {grid.crs}")
    unit = float(crs.axis_info[0].unit_conversion_factor or 1.0)
    dx, dy = abs(a) * unit, abs(e) * unit
    if crs.to_epsg() in (3857, 900913):
        _, south, _, north = grid.lonlat_bounds()
        scale = math.cos(math.radians((south + north) / 2.0))
        dx, dy = dx * scale, dy * scale
    if not (dx > 0 and dy > 0):
        raise ValueError(f"invalid pixel spacing for {grid}")
    return dx, dy


def _stencil_valid(valid: np.ndarray, size: int) -> np.ndarray:
    from scipy.ndimage import minimum_filter
    return minimum_filter(valid.astype(np.uint8), size=size, mode="constant", cval=0).astype(bool)


def gradient(dem: np.ndarray, grid: Grid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(dz/d east, dz/d north, known) of a DEM (H, W) metres (NaN unknown) on `grid`; unknown where the 3 x 3
    stencil touches an unknown pixel."""
    dem = np.asarray(dem, np.float64)
    if dem.shape != grid.shape:
        raise ValueError(f"DEM shape {dem.shape} does not match the grid {grid.shape}")
    valid = np.isfinite(dem)
    filled = np.where(valid, dem, 0.0)
    if min(dem.shape) < 2:
        zero = np.zeros(dem.shape)
        return zero, zero, np.zeros(dem.shape, bool)
    g_row, g_col = np.gradient(filled)
    dx, dy = pixel_size_m(grid)
    east = g_col / (math.copysign(1.0, grid.transform[0]) * dx)
    north = g_row / (math.copysign(1.0, grid.transform[4]) * dy)
    known = _stencil_valid(valid, 3)
    return east, north, known


def slope_relief(dem: np.ndarray, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """(slope degrees, relief metres over 9 x 9), float32, NaN where a stencil pixel is unknown."""
    from scipy.ndimage import maximum_filter, minimum_filter
    dem = np.asarray(dem, np.float32)
    east, north, known = gradient(dem, grid)
    slope = np.where(known, np.degrees(np.arctan(np.hypot(east, north))), np.nan).astype(np.float32)
    valid = np.isfinite(dem)
    relief_known = _stencil_valid(valid, RELIEF_PX)
    high = maximum_filter(np.where(valid, dem, -np.inf), size=RELIEF_PX, mode="constant", cval=-np.inf)
    low = minimum_filter(np.where(valid, dem, np.inf), size=RELIEF_PX, mode="constant", cval=np.inf)
    with np.errstate(invalid="ignore"):
        relief = np.where(relief_known, high - low, np.nan).astype(np.float32)
    return slope, relief


def range_slope_deg(dem: np.ndarray, grid: Grid, orbit_state: str) -> np.ndarray:
    """s_r: terrain slope (degrees) along the ground look direction, positive when facing the sensor; NaN unknown."""
    east, north, known = gradient(dem, grid)
    az = math.radians(look_azimuth_deg(orbit_state))
    along = east * math.sin(az) + north * math.cos(az)
    return np.where(known, np.degrees(np.arctan(along)), np.nan).astype(np.float32)


def geometry_mask(dem: np.ndarray, grid: Grid, orbit_state: str | None = None, *,
                  incidence_deg: float = INCIDENCE_DEG) -> tuple[np.ndarray, dict]:
    """(geom uint8 with GEOM_LAYOVER | GEOM_SHADOW bits, info). orbit_state None or unknown: descending."""
    state = str(orbit_state or "").lower()
    source = "post_pass"
    if state not in HEADING_DEG:
        state, source = DEFAULT_ORBIT_STATE, "default"
    if not 0.0 < incidence_deg < 90.0:
        raise ValueError(f"incidence {incidence_deg} must be in (0, 90) degrees")
    s_r = range_slope_deg(dem, grid, state)
    known = np.isfinite(s_r)
    with np.errstate(invalid="ignore"):
        layover = known & (s_r > incidence_deg)
        shadow = known & (-s_r > 90.0 - incidence_deg)
    geom = np.zeros(np.shape(dem), np.uint8)
    geom[layover] |= GEOM_LAYOVER
    geom[shadow] |= GEOM_SHADOW
    n = max(1, geom.size)
    info = {"orbit_state": state, "orbit_state_source": source, "look_azimuth_deg": look_azimuth_deg(state),
            "incidence_deg": float(incidence_deg), "layover_fraction": float(layover.sum() / n),
            "shadow_fraction": float(shadow.sum() / n), "known_fraction": float(known.sum() / n),
            "rule": "s_r = atan(dz/dl) along the ground look direction; layover s_r > theta; shadow -s_r > 90 - theta"}
    return geom, info


def pad_grid(grid: Grid, pad: int) -> Grid:
    """The grid grown by `pad` pixels on every side (same CRS and spacing)."""
    a, b, c, d, e, f = grid.transform[:6]
    if b or d:
        raise ValueError("pad_grid needs a north-up grid")
    return Grid(grid.crs, (a, 0.0, c - pad * a, 0.0, e, f - pad * e), grid.width + 2 * pad, grid.height + 2 * pad)


def crop(array: np.ndarray, pad: int) -> np.ndarray:
    return array[..., pad:-pad, pad:-pad] if pad > 0 else array


def orbit_state_of(meta: Mapping | None) -> str | None:
    """The post pass orbit state recorded in a unified layer's meta (None when absent)."""
    if not isinstance(meta, Mapping):
        return None
    for value in (meta.get("orbit_state"), (meta.get("orbit") or {}).get("orbit_state"),
                  (meta.get("post_pass") or {}).get("orbit_state")):
        if value and str(value).lower() in HEADING_DEG:
            return str(value).lower()
    return None
