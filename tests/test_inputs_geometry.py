"""Terrain derivatives and the layover/shadow mask on synthetic ramp DEMs."""
from __future__ import annotations

import math

import numpy as np
import pytest

from inputs_fixtures import UTM, X0, Y0
from obsflood import geo
from obsflood.inputs.geometry import (crop, geometry_mask, gradient, look_azimuth_deg, orbit_state_of, pad_grid,
                                      pixel_size_m, range_slope_deg, slope_relief)
from obsflood.schema import GEOM_LAYOVER, GEOM_SHADOW

GRID = geo.Grid(UTM, (10.0, 0.0, X0, 0.0, -10.0, Y0), 24, 20)


def ramp(east_deg=0.0, north_deg=0.0, grid=GRID):
    """Heights rising towards east / north with the given slopes (degrees)."""
    rows, cols = np.mgrid[: grid.height, : grid.width].astype(np.float64)
    east = cols * 10.0 * math.tan(math.radians(east_deg))
    north = (grid.height - 1 - rows) * 10.0 * math.tan(math.radians(north_deg))
    return (100.0 + east + north).astype(np.float32)


def test_look_azimuths():
    assert look_azimuth_deg("ascending") == pytest.approx(78.0)
    assert look_azimuth_deg("DESCENDING") == pytest.approx(-78.0)
    with pytest.raises(ValueError):
        look_azimuth_deg("sideways")


def test_gradient_orientation_and_metric_spacing():
    east, north, known = gradient(ramp(north_deg=10.0), GRID)
    inner = known
    assert np.allclose(north[inner], math.tan(math.radians(10.0)), atol=1e-6)
    assert np.allclose(east[inner], 0.0, atol=1e-6) and not known[0].any() and known[1:-1, 1:-1].all()
    assert pixel_size_m(GRID) == (10.0, 10.0)
    mercator = geo.Grid("EPSG:3857", (10.0, 0.0, 1113194.9, 0.0, -10.0, 5621521.5), 8, 8)
    dx, dy = pixel_size_m(mercator)
    assert dx == pytest.approx(10.0 * math.cos(math.radians(45.0)), rel=1e-3) and dx == pytest.approx(dy)
    lonlat = geo.Grid("EPSG:4326", (0.0001, 0.0, 9.0, 0.0, -0.0001, 45.0), 8, 8)
    assert pixel_size_m(lonlat)[1] == pytest.approx(11.06, abs=0.01)
    with pytest.raises(ValueError):
        gradient(np.zeros((3, 3), np.float32), GRID)


def test_slope_and_relief_of_a_ramp_with_unknown_pixels():
    dem = ramp(east_deg=20.0)
    dem[10, 10] = np.nan
    slope, relief = slope_relief(dem, GRID)
    assert slope.dtype == np.float32 and relief.dtype == np.float32
    finite = np.isfinite(slope)
    assert np.allclose(slope[finite], 20.0, atol=1e-3)
    assert not finite[9:12, 9:12].any() and finite[5, 5] and not finite[0].any()
    expected = 8 * 10.0 * math.tan(math.radians(20.0))
    known = np.isfinite(relief)
    assert np.allclose(relief[known], expected, atol=1e-3) and not known[:4].any() and not known[10, 14]
    assert known[15, 18]


@pytest.mark.parametrize("state, flag", [("ascending", GEOM_LAYOVER), ("descending", GEOM_SHADOW)])
def test_steep_east_rising_slope_lays_over_for_ascending_and_shadows_for_descending(state, flag):
    dem = ramp(east_deg=60.0)
    geom, info = geometry_mask(dem, GRID, state)
    inner = geom[1:-1, 1:-1]
    assert (inner == flag).all() and (geom[0] == 0).all()
    assert info["orbit_state"] == state and info["orbit_state_source"] == "post_pass"
    assert info["layover_fraction" if flag == GEOM_LAYOVER else "shadow_fraction"] > 0.8
    s_r = range_slope_deg(dem, GRID, state)
    expected = math.degrees(math.atan(math.tan(math.radians(60.0)) * math.sin(math.radians(look_azimuth_deg(state)))))
    assert np.allclose(s_r[1:-1, 1:-1], expected, atol=1e-3)


def test_gentle_flat_and_unknown_terrain_are_not_flagged():
    assert not geometry_mask(ramp(east_deg=10.0), GRID, "ascending")[0].any()
    assert not geometry_mask(ramp(east_deg=45.0), GRID, "descending")[0].any()     # 44 deg < 51 deg
    assert geometry_mask(ramp(east_deg=45.0), GRID, "ascending")[0][5, 5] == GEOM_LAYOVER
    assert not geometry_mask(ramp(), GRID, "ascending")[0].any()
    dem = ramp(east_deg=60.0)
    dem[:, 12:] = np.nan
    geom, info = geometry_mask(dem, GRID, None)                     # unknown orbit: descending
    assert info["orbit_state_source"] == "default" and info["orbit_state"] == "descending"
    assert not geom[:, 11:].any() and geom[5, 5] == GEOM_SHADOW and info["known_fraction"] < 0.6
    with pytest.raises(ValueError):
        geometry_mask(dem, GRID, "ascending", incidence_deg=95.0)


def test_padding_and_orbit_state_from_unified_meta():
    padded = pad_grid(GRID, 5)
    assert padded.shape == (30, 34) and padded.transform[2] == X0 - 50.0 and padded.transform[5] == Y0 + 50.0
    assert crop(np.zeros(padded.shape), 5).shape == GRID.shape and crop(np.zeros((3, 3)), 0).shape == (3, 3)
    assert orbit_state_of({"orbit_state": "Ascending"}) == "ascending"
    assert orbit_state_of({"post_pass": {"orbit_state": "descending"}}) == "descending"
    assert orbit_state_of({"orbit": {"orbit_state": "x"}}) is None and orbit_state_of(None) is None
