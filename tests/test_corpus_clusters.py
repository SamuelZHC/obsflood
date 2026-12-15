"""Dependency clusters: every edge type, date nearness, merged representative boxes, ids, speed."""
from __future__ import annotations

import time

import numpy as np

from obsflood.corpus.clusters import (box_distances_km, build_clusters, cluster_params, cluster_rows, pairs_within,
                                      representative_boxes)
from obsflood.geo import box_distance_km, boxes_within


def r(tile, event, lon, lat, *, date="2021-05-01", emsr="", aoi="", products="", size=0.01):
    return {"tile_id": tile, "event_id": event, "emsr": emsr, "aoi": aoi, "s1_products": products,
            "minlon": lon, "minlat": lat, "maxlon": lon + size, "maxlat": lat + size, "post_date": date}


def test_pairs_within_matches_geo_boxes_within():
    rng = np.random.default_rng(3)
    for n in (80, 2600):                                   # all-pairs and grid-hash paths
        x0 = rng.uniform(-180, 179.9, n)
        y0 = rng.uniform(-80, 80, n)
        k = n // 3
        x0[:k], y0[:k] = rng.uniform(10, 12, k), rng.uniform(44, 46, k)            # a dense region
        x0[k:k + 10], y0[k:k + 20] = rng.uniform(179.8, 179.95, 10), 10.0          # across the antimeridian
        x0[k + 10:k + 20] = rng.uniform(-180, -179.9, 10)
        w = rng.uniform(0.001, 0.1, n)
        boxes = np.stack([x0, y0, np.minimum(x0 + w, 180), y0 + w], 1)
        assert pairs_within(boxes, 10.0) == boxes_within(boxes, 10.0)
    a, b = np.array([[10, 45, 10.1, 45.1]]), np.array([[10.2, 45, 10.3, 45.1]])
    assert abs(box_distances_km(a, b)[0] - box_distance_km(a[0], b[0])) < 1e-9
    assert pairs_within(np.zeros((1, 4)), 1.0) == []


def test_edges_and_dates():
    rows = [
        r("k/a1", "k:1", 10.0, 45.0), r("k/a2", "k:1", 30.0, 10.0),               # same event, far apart
        r("i/b1", "i:2", 10.05, 45.0, date="2021-05-20"),                           # 4 km, 19 days -> distance edge
        r("i/c1", "i:3", 10.05, 45.05, date="2021-08-01"),                          # near but 92 days later
        r("g/d1", "g:4", 50.0, 0.0, emsr="EMSR7"), r("i/d2", "i:5", 60.0, 5.0, emsr="EMSR7"),
        r("c/e1", "c:6", 70.0, 0.0, products="S1A_X;S1B_Y"), r("s/e2", "s:7", 80.0, 0.0, products="S1B_Y"),
        r("x/f1", "x:8", 90.0, 0.0), r("x/f2", "x:9", 100.0, 0.0),                # linked explicitly
        r("u/g1", "u:10", 10.06, 45.06, date=""),                                    # unknown date counts as near
        r("z/h1", "z:11", 120.0, 0.0),                                               # alone
    ]
    result = cluster_rows(rows, {"corpus": {"clusters": {"distance_km": 10, "days": 30}}}, [("x:8", "x:9"),
                                                                                             ("x:8", "missing:1")])
    of = result.of
    assert of["k/a1"] == of["k/a2"] == of["i/b1"] == of["u/g1"]
    assert of["i/c1"] == of["u/g1"]                       # through the undated tile (conservative)
    assert of["g/d1"] == of["i/d2"] and of["c/e1"] == of["s/e2"] and of["x/f1"] == of["x/f2"]
    assert len({of["k/a1"], of["g/d1"], of["c/e1"], of["x/f1"], of["z/h1"]}) == 5
    cid = of["k/a1"]
    assert result.edges[cid]["event"] == 1 and result.edges[cid]["distance"] >= 2
    assert result.edges[of["g/d1"]] == {"emsr": 1} and result.edges[of["c/e1"]] == {"product": 1}
    assert result.edges[of["x/f1"]] == {"link": 1} and result.links[of["x/f1"]] == ["x:8|x:9"]
    assert result.stats["links_inert"] == 1 and result.stats["links_one_sided"] == 1
    # cluster ids follow the sorted smallest tile id
    assert of["c/e1"] == "c00001" and of["g/d1"] == "c00002"
    assert build_clusters(rows, None, [("x:8", "x:9")]) == of
    # without the undated tile, the 92-day tile stays apart; toggles switch edges off
    dated = [x for x in rows if x["tile_id"] != "u/g1"]
    assert cluster_rows(dated, {"days": 30, "distance_km": 10}).of["i/c1"] != cluster_rows(dated, {}).of["k/a1"]
    off = cluster_rows(rows, {"link_same_emsr": False, "link_same_product": False, "link_same_event": False,
                              "distance_km": 10})
    assert off.of["g/d1"] != off.of["i/d2"] and off.of["c/e1"] != off.of["s/e2"] and off.of["k/a1"] != off.of["k/a2"]


def test_rows_without_a_box_keep_their_event_and_code_edges():
    rows = [r("k/a1", "k:1", 10.0, 45.0), r("k/a2", "k:1", 10.0, 45.0), r("i/b", "i:2", 10.0, 45.0, emsr="EMSR3"),
            r("g/c", "g:3", 99.0, 0.0, emsr="EMSR3")]
    rows[1].update(minlon="", maxlon="")
    rows[3].update(minlon="nan")
    of = cluster_rows(rows, {}).of
    assert of["k/a1"] == of["k/a2"] == of["i/b"] == of["g/c"]


def test_representative_boxes_merge_contiguous_tiles_only():
    grid = {(i, j): (10 + 0.01 * j, 45 + 0.01 * i, 10.01 + 0.01 * j, 45.01 + 0.01 * i) for i in range(5)
            for j in range(5)}
    boxes = {k: box for k, box in enumerate(grid.values())}
    reps, members = representative_boxes({("e", "a", "d"): list(boxes)}, boxes, touch_km=0.5, min_coverage=0.5)
    assert len(reps) == 1 and sorted(members[0]) == list(boxes)
    # an L of two arms: coverage of the union box below the threshold -> tiles kept
    arm = {k: (10 + 0.01 * k, 45.0, 10.01 + 0.01 * k, 45.01) for k in range(10)}
    arm.update({10 + k: (10.0, 45.01 + 0.01 * k, 10.01, 45.02 + 0.01 * k) for k in range(9)})
    reps, members = representative_boxes({("e", "a", "d"): list(arm)}, arm, touch_km=0.5, min_coverage=0.5)
    assert len(reps) == len(arm)
    # two separate patches of one group -> two components
    two = {0: (10.0, 45.0, 10.01, 45.01), 1: (10.01, 45.0, 10.02, 45.01), 2: (11.0, 45.0, 11.01, 45.01)}
    reps, members = representative_boxes({("e", "a", "d"): [0, 1, 2]}, two, touch_km=0.5, min_coverage=0.5)
    assert sorted(len(m) for m in members) == [1, 2]


def test_params_and_speed():
    assert cluster_params(None)["distance_km"] == 10.0
    assert cluster_params({"corpus": {"clusters": {"days": 5}}})["days"] == 5
    rng = np.random.default_rng(0)
    rows = []
    for e in range(150):                                  # 150 events x 120 contiguous tiles = 18000 tiles
        lon, lat = rng.uniform(-120, 140), rng.uniform(-40, 60)
        for k in range(120):
            i, j = divmod(k, 12)
            rows.append(r(f"k/e{e:03d}_{k:03d}", f"k:{e}", lon + 0.02 * j, lat + 0.02 * i, size=0.02,
                          aoi=f"{e}_{k // 60}", date=f"2021-{1 + e % 12:02d}-01"))
    started = time.monotonic()
    result = cluster_rows(rows, {})
    assert time.monotonic() - started < 10.0
    assert result.stats["representative_boxes"] <= 400 and result.stats["clusters"] <= 150


def test_native_dependency_clusters_link_within_a_dataset_and_skip_catch_alls():
    from obsflood.corpus.clusters import cluster_rows
    from helpers import manifest_row
    far = dict(post_date="2021-01-01")
    rows = [manifest_row("geoid/a", event="geoid:EMSR1", lon=10.0, note="tree=main;geoid_cluster=7", **far),
            manifest_row("geoid/b", event="geoid:EMSR2", lon=40.0, note="tree=main;geoid_cluster=7", **far),
            manifest_row("geoid/c", event="geoid:EMSR3", lon=70.0, note="tree=main;geoid_cluster=8", **far)]
    out = cluster_rows(rows, {"corpus": {"clusters": {"distance_km": 10.0}}})
    assert out.of["geoid/a"] == out.of["geoid/b"] != out.of["geoid/c"]
    capped = cluster_rows(rows, {"corpus": {"clusters": {"native_cluster_max_events": 1}}})
    assert len(set(capped.of.values())) == 3 and capped.stats["native_clusters_skipped"] == 1
