"""Optional Sentinel-2 composite: reflectance offsets, SCL masking, median compositing and a fake group fetch."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from inputs_fixtures import FakeSearch, SceneFactory, make_corpus, tile_grid, utc, write_tif
from obsflood.inputs.s1rtc import Network
from obsflood.inputs.s2 import BANDS, S2Settings, composite, dn_to_reflectance, run_s2, scl_clear
from obsflood.inputs.sign import Signer
from obsflood.io import read_jsonl
from obsflood.store import TileStore


def test_reflectance_offsets_and_scl():
    dn = np.array([0, 1000, 2000], np.float32)
    assert np.isnan(dn_to_reflectance(dn, "04.00")[0]) and dn_to_reflectance(dn, "04.00")[2] == pytest.approx(0.1)
    assert dn_to_reflectance(dn, "02.09")[1] == pytest.approx(0.1) and dn_to_reflectance(dn, 5.0)[1] == 0.0
    with pytest.raises(ValueError):
        dn_to_reflectance(dn, "n/a")
    assert scl_clear(np.array([4, 5, 9, 3, np.nan])).tolist() == [True, True, False, False, False]


def test_median_composite_over_clear_observations():
    stack = np.stack([np.full((6, 2, 2), v, np.float32) for v in (0.1, 0.2, 0.9)])
    clear = np.ones((3, 2, 2), bool)
    clear[2] = False                                              # the bright one is cloudy
    clear[:, 1, 1] = False
    stack[0, 3, 0, 1] = np.nan                                    # one band missing: that look is unusable
    median, count = composite(stack, clear)
    assert np.allclose(median[:, 0, 0], 0.15) and count.tolist() == [[2, 1], [2, 0]]
    assert np.allclose(median[:, 0, 1], 0.2) and np.isnan(median[:, 1, 1]).all()
    empty, none = composite(np.zeros((0, 6, 2, 2), np.float32), np.zeros((0, 2, 2), bool))
    assert np.isnan(empty).all() and not none.any()


def _feature(item_id, when, factory, *, dn, scl, baseline="04.00", cloud=10.0):
    assets = {}
    for band in BANDS + ("SCL",):
        value = scl if band == "SCL" else dn
        dtype = np.uint8 if band == "SCL" else np.uint16
        path = write_tif(factory.root / f"{item_id}_{band}.tif", np.full((factory.size, factory.size), value, dtype),
                         transform=factory.transform, nodata=0)
        assets[band] = {"href": str(path)}
    props = {"datetime": when.strftime("%Y-%m-%dT%H:%M:%SZ"), "eo:cloud_cover": cloud}
    if baseline is not None:
        props["s2:processing_baseline"] = baseline
    return {"type": "Feature", "id": item_id, "properties": props, "geometry": factory.geometry, "assets": assets}


def test_group_fetch_writes_the_optical_layer(tmp_path):
    factory = SceneFactory(tmp_path / "s2", size=60)
    post = utc(2021, 5, 1)
    features = [_feature("clear_a", post - timedelta(days=10), factory, dn=1500, scl=4, cloud=5.0),
                _feature("clear_b", post - timedelta(days=20), factory, dn=1700, scl=5, cloud=8.0),
                _feature("cloudy", post - timedelta(days=5), factory, dn=9000, scl=9, cloud=1.0),
                _feature("no_baseline", post - timedelta(days=15), factory, dn=9000, scl=4, baseline=None),
                _feature("after", post + timedelta(days=1), factory, dn=9000, scl=4)]
    ctx = make_corpus(tmp_path, {"impactmesh/a": {"grid": tile_grid(), "event": "impactmesh:EMSR1"},
                                 "impactmesh/z": {"grid": tile_grid(), "event": "impactmesh:EMSR1",
                                                  "post_date": ""}})
    search = FakeSearch(features)
    network = Network(search=search, signer=Signer(fetch=lambda u: {"token": "x"}, use_library=False),
                      sleep=lambda s: None)
    summary = run_s2(ctx, "pilot", network=network)
    assert summary["ok"] == 1 and summary["failed"] == 1
    data = TileStore(ctx.corpus_root).read("impactmesh/a", "optical")
    assert data["s2"].shape == (6, 32, 32) and data["s2_valid"].all()
    assert np.allclose(data["s2"].astype(np.float32), 0.06, atol=1e-3)          # median of 0.05 and 0.07
    meta = data["meta"]
    assert [i["id"] for i in meta["items"]] == ["clear_a", "clear_b"] and meta["bands"] == list(BANDS)
    assert meta["skipped"] == {"no_clear_pixel": 1, "no_processing_baseline": 1, "outside_window": 1}
    body = search.bodies[0]
    assert body["collections"] == ["sentinel-2-l2a"] and body["query"] == {"eo:cloud_cover": {"lt": 60.0}}
    assert body["datetime"].startswith("2021-03-02") and body["datetime"].endswith("2021-04-30T23:59:59Z")
    errors = read_jsonl(ctx.corpus_root / "build" / "inputs_s2_errors.jsonl")
    assert errors[0]["tile"] == "impactmesh/z" and errors[0]["reason"] == "no_post_date"
    assert run_s2(ctx, "pilot", network=network)["skipped"] == 2
    assert S2Settings.from_config(ctx.cfg).max_items == 12
