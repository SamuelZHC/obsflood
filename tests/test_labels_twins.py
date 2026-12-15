"""labels.twins: grid overlaps (aligned, same CRS unaligned, another UTM zone), cluster pairing, C2S-MS self-twins
and the table writer."""
from __future__ import annotations

import numpy as np
import pytest

from helpers import freeze_from, guarded_store, manifest_row
from labels_fixtures import ctx_for, grid64
from obsflood.config import ConfigError
from obsflood.geo import Grid, transform_bounds, transform_points
from obsflood.io import read_csv
from obsflood.labels.twins import TWIN_COLUMNS, aligned, build_twins, grid_overlap, run_twins
from obsflood.store import TileStore


def test_overlap_of_aligned_grids_in_one_crs():
    a = grid64()
    b = grid64(x0=a.transform[2] + 200.0, y0=a.transform[5] - 100.0)        # 20 px right, 10 px down
    assert aligned(a, b)
    out = grid_overlap(a, b)
    assert out["overlap_px"] == (64 - 20) * (64 - 10) and out["aligned"] and out["crs_relation"] == "same"
    assert out["window_a"] == (10, 20, 64, 64) and out["window_b"] == (0, 0, 54, 44)
    assert grid_overlap(a, grid64(x0=a.transform[2] + 640.0)) is None       # touching edges only
    half = grid64(x0=a.transform[2] + 5.0)                                   # half a pixel off: not aligned
    assert not aligned(a, half)
    out = grid_overlap(a, half)
    assert not out["aligned"] and abs(out["overlap_px"] - 63 * 64) <= 64


def test_overlap_across_utm_zones():
    x, y = transform_points("EPSG:4326", "EPSG:32632", [11.99, 11.98], [45.0, 45.0])
    a = Grid("EPSG:32632", (10.0, 0.0, float(np.floor(x[0] / 10) * 10), 0.0, -10.0, float(np.ceil(y[0] / 10) * 10)),
             64, 64)
    x0, y0, x1, y1 = transform_bounds(a.crs, "EPSG:32633", a.bounds)
    x0, y1 = np.floor(x0 / 10) * 10, np.ceil(y1 / 10) * 10
    b = Grid("EPSG:32633", (10.0, 0.0, x0, 0.0, -10.0, y1), int(np.ceil((x1 - x0) / 10)), int(np.ceil((y1 - y0) / 10)))
    out = grid_overlap(a, b)
    assert out["crs_relation"] == "different" and not out["aligned"]
    assert out["overlap_px"] >= 0.97 * 64 * 64
    shifted = Grid(b.crs, (10.0, 0.0, x0 + 320.0, 0.0, -10.0, y1), b.width, b.height)
    part = grid_overlap(a, shifted)
    assert 0.35 * 4096 < part["overlap_px"] < 0.65 * 4096
    r0, c0, r1, c1 = part["window_a"]
    assert c0 > 20 and r0 == 0 and r1 == 64 and c1 == 64
    far = Grid(b.crs, (10.0, 0.0, x0 + 100000.0, 0.0, -10.0, y1), b.width, b.height)
    assert grid_overlap(a, far) is None


def _corpus(tmp_path):
    a = grid64()
    rows = [manifest_row("kurosiwo/a", event="kurosiwo:1", emsr="EMSR300", transform="10;0;500000;0;-10;4983000"),
            manifest_row("impactmesh/b", event="impactmesh:EMSR300", emsr="EMSR300",
                         transform="10;0;500200;0;-10;4983000"),
            manifest_row("impactmesh/c", event="impactmesh:EMSR300", emsr="EMSR300",
                         transform="10;0;500600;0;-10;4983000"),                       # 4 px overlap only
            manifest_row("kurosiwo/d", event="kurosiwo:2", emsr="EMSR301", transform="10;0;500000;0;-10;4983000"),
            manifest_row("c2sms/e", event="c2sms:u1", asserts="DW", transform="10;0;500000;0;-10;4983000"),
            manifest_row("geoid/t", event="geoid:EMSR300", emsr="EMSR300", transform="10;0;500000;0;-10;4983000")]
    roles = {"kurosiwo/a": "DEV", "impactmesh/b": "DEV", "impactmesh/c": "DEV", "kurosiwo/d": "DEV",
             "c2sms/e": "DEV", "geoid/t": "T1"}
    clusters = {"kurosiwo/a": "c1", "impactmesh/b": "c1", "impactmesh/c": "c1", "kurosiwo/d": "c2",
                "c2sms/e": "c3", "geoid/t": "c4"}
    freeze = freeze_from(tmp_path, rows, roles, clusters=clusters, pilot={"kurosiwo/a", "impactmesh/b"})
    return freeze, a


def test_build_twins_pairs_datasets_within_clusters(tmp_path):
    freeze, a = _corpus(tmp_path)
    store = guarded_store(tmp_path)
    store.write("c2sms/e", "native", {"post": np.zeros((2, 64, 64), np.float16)}, {"grid": a.to_dict()})
    store.write("c2sms/e", "labels", {"label": np.zeros((64, 64), np.uint8),
                                      "label_alt": np.zeros((64, 64), np.uint8)}, {"asserts": "DW"})
    rows = build_twins(freeze, store, scope="dev", min_pixels=500)
    pairs = [(r["tile_a"], r["tile_b"], r["kind"]) for r in rows]
    assert pairs == [("impactmesh/b", "kurosiwo/a", "cross"), ("c2sms/e", "c2sms/e", "self")]
    cross = rows[0]
    assert cross["overlap_px"] == 44 * 64 and cross["emsr"] == "EMSR300" and cross["cluster"] == "c1"
    assert cross["dates"] == "2021-05-01;2021-05-01" and cross["days_apart"] == 0 and cross["aligned"] == 1
    assert rows[1]["overlap_px"] == 64 * 64
    assert build_twins(freeze, store, scope="dev", min_pixels=100)[1]["tile_a"] == "impactmesh/c"   # 4 x 64 = 256
    assert build_twins(freeze, store, scope="pilot", min_pixels=500)[0]["tile_b"] == "kurosiwo/a"
    # without a guard the self-twin check is skipped (no label key listing)
    assert [r["kind"] for r in build_twins(freeze, TileStore(tmp_path), min_pixels=500)] == ["cross"]
    with pytest.raises(ConfigError):
        build_twins(freeze, store, min_pixels=0)


def test_run_twins_writes_the_table(tmp_path):
    freeze, _ = _corpus(tmp_path)
    ctx = ctx_for(tmp_path, freeze, cfg={"protocol": {"min_twin_pixels": 500}}, store=guarded_store(tmp_path))
    out = run_twins(ctx, "dev")
    rows = read_csv(tmp_path / "tables" / "twins.csv")
    assert out["pairs"] == len(rows) == 1 and list(rows[0]) == list(TWIN_COLUMNS)
    assert all(r["tile_a"] != "geoid/t" and r["tile_b"] != "geoid/t" for r in rows)       # T1 never paired
