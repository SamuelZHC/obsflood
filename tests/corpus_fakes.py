"""Fakes for the corpus tests: dataset readers with call counters, a synthetic multi-dataset world (metadata rows on
real grids, synthetic SAR and labels), a GEOID-X split record and a local paths file. No network, no raw data."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from obsflood import geo
from obsflood.config import load_config
from obsflood.corpus import ingest as ingest_mod
from obsflood.corpus.exposure import canonical_hash
from obsflood.runtime import Context
from obsflood.schema import MANIFEST_COLUMNS, NEW, UNKNOWN, WATER, safe_key

ALL_DATASETS = ["kurosiwo", "impactmesh", "geoid", "c2sms", "sen1floods11", "gf_floodnet"]
GEOIDX_DEV = ["EMSR162", "EMSR235", "EMSR319", "EMSR349", "EMSR431", "EMSR483", "EMSR775", "EMSR776"]
GEOIDX_TEST = ["EMSR901", "EMSR902"]
CALLS: dict[str, Counter] = {"discover": Counter(), "load_inputs": Counter(), "load_labels": Counter()}
SIZE = 24                     # tile pixels
DW = ("c2sms", "sen1floods11", "gf_floodnet")


@dataclass
class FakeInputs:
    grid: geo.Grid
    post: np.ndarray
    pre: np.ndarray
    post_date: str
    pre_dates: list
    extra: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


@dataclass
class FakeLabels:
    label: np.ndarray
    label_alt: np.ndarray | None
    asserts: str
    label_source: str
    meta: dict = field(default_factory=dict)


def tile_grid(dataset: str, lon: float, lat: float, k: int) -> geo.Grid:
    """Tile k of an event anchored at (lon, lat): Web Mercator for kurosiwo, UTM 10 m otherwise; tiles in a row."""
    from pyproj import Transformer
    crs = "EPSG:3857" if dataset == "kurosiwo" else f"EPSG:{geo.utm_epsg(lon, lat)}"
    res = 10.0
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(float(lon), float(lat))
    x0 = math.floor(float(x) / 10.0) * 10.0 + k * SIZE * res
    y1 = math.floor(float(y) / 10.0) * 10.0
    return geo.Grid(crs, (res, 0.0, x0, 0.0, -res, y1), SIZE, SIZE)


def fake_row(dataset: str, key: str, event: str, grid: geo.Grid, **values) -> dict:
    row = {c: "" for c in MANIFEST_COLUMNS}
    x0, y0, x1, y1 = geo.transform_bounds(grid.crs, "EPSG:4326", grid.bounds)
    row.update({"tile_id": f"{dataset}/{safe_key(key)}", "dataset": dataset, "native_id": key, "event_id": event,
                "crs": grid.crs, "transform": ";".join(repr(float(v)) for v in grid.transform[:6]),
                "width": grid.width, "height": grid.height, "res_m": 10.0, "minlon": x0, "minlat": y0, "maxlon": x1,
                "maxlat": y1, "asserts": "DW" if dataset in DW else "DON", "label_source": "fake"})
    row.update(values)
    return row


# dataset, event, tiles, lon, lat, extra columns
WORLD = [
    ("kurosiwo", "kurosiwo:100", 6, 10.0, 45.0, {"official_split": "train", "part": "train",
                                                 "post_date": "2021-05-01"}),
    ("kurosiwo", "kurosiwo:118", 3, 14.0, 41.0, {"official_split": "train", "part": "train", "emsr": "EMSR118",
                                                 "post_date": "2015-02-02"}),
    ("kurosiwo", "kurosiwo:205", 4, 80.0, 7.0, {"official_split": "test", "part": "test", "emsr": "EMSR205",
                                                "post_date": "2017-05-24"}),
    ("kurosiwo", "kurosiwo:277", 3, 22.0, 39.0, {"official_split": "test", "part": "test", "emsr": "EMSR277",
                                                 "post_date": "2018-03-27"}),
    ("kurosiwo", "kurosiwo:273", 3, 19.8, 41.6, {"official_split": "train", "part": "train", "emsr": "EMSR273",
                                                 "post_date": "2018-03-10"}),
    ("kurosiwo", "kurosiwo:301", 4, 2.0, 47.0, {"official_split": "train", "part": "train", "post_date": "2020-01-10"}),
    ("kurosiwo", "kurosiwo:302", 4, 100.0, 20.0, {"official_split": "validation", "part": "validation",
                                                  "post_date": "2020-07-10"}),
    ("kurosiwo", "kurosiwo:303", 3, -90.0, 35.0, {"official_split": "train", "part": "train",
                                                  "post_date": "2019-05-01"}),
    ("kurosiwo", "kurosiwo:304", 3, 30.0, -20.0, {"official_split": "train", "part": "train",
                                                  "post_date": "2021-01-20"}),
    ("impactmesh", "impactmesh:EMSR500", 4, -60.0, -10.0, {"part": "train", "official_split": "train",
                                                          "emsr": "EMSR500", "post_date": "2021-03-01"}),
    ("impactmesh", "impactmesh:EMSR205", 2, 80.6, 7.4, {"part": "test", "official_split": "test", "emsr": "EMSR205",
                                                        "post_date": "2017-05-24"}),
    ("impactmesh", "impactmesh:EMSR118", 2, 14.0, 41.01, {"part": "train", "official_split": "train",
                                                          "emsr": "EMSR118", "post_date": "2015-02-03"}),
    ("impactmesh", "impactmesh:EMSR501", 3, 5.0, 50.0, {"part": "val", "official_split": "val", "emsr": "EMSR501",
                                                        "post_date": "2021-07-15"}),
    ("impactmesh", "impactmesh:EMSR502", 3, 110.0, 30.0, {"part": "train", "official_split": "train",
                                                          "emsr": "EMSR502", "post_date": "2020-06-01"}),
    ("impactmesh", "impactmesh:EMSR503", 3, -100.0, 40.0, {"part": "test", "official_split": "holdout",
                                                           "emsr": "EMSR503", "post_date": "2022-04-01"}),
    ("impactmesh", "impactmesh:EMSR504", 3, 36.0, 0.5, {"part": "train", "official_split": "train", "emsr": "EMSR504",
                                                        "post_date": "2019-11-01"}),
    ("geoid", "geoid:EMSR858", 2, 25.0, 60.0, {"part": "heldout", "emsr": "EMSR858", "aoi": "EMSR858-1",
                                               "post_date": "2025-01-10", "note": "tree=heldout;local_images=1"}),
    ("geoid", "geoid:EMSR857", 2, 18.0, 52.0, {"part": "heldout", "emsr": "EMSR857", "aoi": "EMSR857-1",
                                               "post_date": "2025-01-05", "note": "tree=heldout;local_images=1"}),
    ("geoid", "geoid:EMSR162", 3, -5.0, 40.0, {"part": "main", "emsr": "EMSR162", "aoi": "EMSR162-1",
                                               "post_date": "2016-03-01",
                                               "note": "tree=main;local_images=1;local_labels=1"}),
    ("geoid", "geoid:EMSR235", 3, 120.0, 15.0, {"part": "main", "emsr": "EMSR235", "aoi": "EMSR235-1",
                                                "post_date": "2017-09-01",
                                                "note": "tree=main;local_images=1;local_labels=1"}),
    ("geoid", "geoid:EMSR319", 3, 32.0, 31.0, {"part": "main", "emsr": "EMSR319", "aoi": "EMSR319-1",
                                               "post_date": "2018-10-01",
                                               "note": "tree=main;local_images=1;local_labels=1"}),
    ("geoid", "geoid:EMSR900", 3, -70.0, -30.0, {"part": "main", "emsr": "EMSR900", "aoi": "EMSR900-1",
                                                 "post_date": "2023-02-01",
                                                 "note": "tree=main;local_images=1;local_labels=0"}),
    ("geoid", "geoid:EMSR901", 2, 140.0, -30.0, {"part": "main", "emsr": "EMSR901", "aoi": "EMSR901-1",
                                                 "post_date": "2023-05-01", "note": "tree=main;local_images=1"}),
    ("c2sms", "c2sms:aaaa", 3, 90.0, 24.0, {"post_date": "2020-07-01"}),
    ("c2sms", "c2sms:bbbb", 3, -50.0, -5.0, {"post_date": "2019-04-01"}),
    ("sen1floods11", "sen1floods11:Bolivia", 2, -65.0, -15.0, {"official_split": "bolivia", "part": "bolivia",
                                                               "post_date": "2018-02-15"}),
    ("sen1floods11", "sen1floods11:Spain", 4, -1.0, 38.0, {"post_date": "2019-09-17"}),
    ("gf_floodnet", "gf_floodnet:China", 2, 115.0, 28.0, {}),
]
SPAIN_SPLITS = ["train", "train", "test", "valid"]


def world_rows() -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {d: [] for d in ALL_DATASETS}
    for dataset, event, n, lon, lat, extra in WORLD:
        for k in range(n):
            grid = tile_grid(dataset, lon, lat, k)
            key = f"{event.split(':', 1)[1]}_{k}"
            values = dict(extra)
            if dataset == "sen1floods11" and event.endswith("Spain"):
                values["official_split"] = values["part"] = SPAIN_SPLITS[k]
            if dataset == "kurosiwo" and k == 0:
                values["pflood"] = 12.5                      # a label statistic a careless reader might pass on
            rows[dataset].append(fake_row(dataset, key, event, grid, aoi=values.pop("aoi", key.rsplit("_", 1)[0]),
                                          **values))
    return rows


def row_grid(row) -> geo.Grid:
    return geo.Grid(row["crs"], tuple(float(v) for v in str(row["transform"]).split(";")), int(row["width"]),
                    int(row["height"]))


class FakeReader:
    """Counts every call; labels follow the guard first (like the real readers)."""
    dataset = ""
    rows: list[dict] = []
    labels_raise = False
    inputs_raise = False
    fail_tiles: set = set()
    unit_errors: list = []

    def __init__(self, local, cfg, sealed):
        self.local, self.cfg, self.sealed = local, cfg, sealed
        self.errors = [dict(e) for e in self.unit_errors]

    def discover(self):
        for row in self.rows:
            CALLS["discover"][self.dataset] += 1
            yield dict(row)

    def load_inputs(self, row):
        CALLS["load_inputs"][row["tile_id"]] += 1
        if self.inputs_raise:
            raise AssertionError("load_inputs must not be called here")
        if row["tile_id"] in self.fail_tiles:
            raise OSError("synthetic read failure")
        grid = row_grid(row)
        h, w = grid.shape
        post = np.stack([np.full((h, w), -10.0, np.float32), np.full((h, w), -17.0, np.float32)])
        post[:, :4, :4] = np.nan
        pre = np.full((2, 2, h, w), -9.0, np.float32)
        dem = (100.0 + np.arange(h * w, dtype=np.float32).reshape(h, w) / 10.0)
        return FakeInputs(grid, post, pre, row["post_date"], ["2020-01-01", "2020-01-13"], {"dem": dem},
                          {"files": {"post": f"/fake/{row['tile_id']}.tif"}, "checks": {"offset_px": 0.0}})

    def load_labels(self, row, guard):
        guard.check(row["tile_id"], f"decode:{self.dataset}")
        CALLS["load_labels"][row["tile_id"]] += 1
        if self.labels_raise:
            raise AssertionError("load_labels must not be called here")
        grid = row_grid(row)
        h, w = grid.shape
        label = np.zeros((h, w), np.uint8)
        label[h // 2:, :] = WATER if self.dataset in DW else NEW
        label[:2, :] = UNKNOWN
        return FakeLabels(label, None, "DW" if self.dataset in DW else "DON", "fake", {"codes": "synthetic"})


def reader_classes(rows: dict[str, list[dict]], **attrs) -> dict:
    out = {}
    for dataset in ALL_DATASETS:
        out[dataset] = type(f"Fake_{dataset}", (FakeReader,), {"dataset": dataset, "rows": rows.get(dataset, []),
                                                                **attrs})
    return out


def install(monkeypatch, rows: dict[str, list[dict]] | None = None, **attrs) -> dict:
    """Register fake readers for every dataset (replaces ingest.reader_classes)."""
    for counter in CALLS.values():
        counter.clear()
    classes = reader_classes(rows if rows is not None else world_rows(), **attrs)
    monkeypatch.setattr(ingest_mod, "reader_classes", lambda: dict(classes))
    return classes


def write_geoidx_split(path: Path, *, dev=GEOIDX_DEV, test=GEOIDX_TEST, tamper: bool = False) -> Path:
    body = {"schema": "trace.a35.geoidx_split", "dev": sorted(dev), "test": sorted(test),
            "units": {c: c for c in sorted({*dev, *test})}, "rule": {"assign": "fixture"},
            "inputs": {"purge_sha256": "0" * 64}}
    body["split_sha256"] = canonical_hash(body)
    if tamper:
        body["test"] = sorted(test)[:-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    import json
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def write_local_paths(tmp_path: Path, *, geoidx_split: Path | None = None, extra: str = "") -> Path:
    """tmp_path/local_paths.yaml of the fake world; `geoidx_split` names a GEOID-X split record explicitly (without it
    the GEOID-X test part comes from the freeze)."""
    raw = tmp_path / "raw" / "geoid-x" / "geoid-flood"
    raw.mkdir(parents=True, exist_ok=True)
    local = tmp_path / "local_paths.yaml"
    local.write_text("paths:\n  raw_datasets:\n"
                     f"    geoid_x: {raw}\n"
                     "  obsflood:\n"
                     f"    corpus_root: {tmp_path / 'corpus'}\n"
                     f"    cache_root: {tmp_path / 'cache'}\n"
                     + (f"    geoidx_split: {geoidx_split}\n" if geoidx_split else "") + extra, encoding="utf-8")
    return local


def make_world(tmp_path: Path, monkeypatch, *, overrides: list[str] | None = None, rows=None, test=GEOIDX_TEST,
               **attrs) -> Context:
    """A local paths file naming a GEOID-X split record (a new corpus has no freeze to derive the part from) and fake
    readers; returns a Context for the corpus commands."""
    split = write_geoidx_split(tmp_path / "records" / "geoidx_split.json", test=test)
    local = write_local_paths(tmp_path, geoidx_split=split)
    cfg = load_config("configs/data.yaml", [*OVERRIDES, *(overrides or [])])
    install(monkeypatch, rows, **attrs)
    return Context(cfg=cfg, local_path=str(local))


OVERRIDES = [f"corpus.datasets=[{','.join(ALL_DATASETS)}]", "corpus.folds.k=3", "corpus.loro_min_clusters=2",
             "corpus.pilot.max_tiles_per_event=2", "corpus.pilot.folds=[0,1]",
             "corpus.pilot.max_tiles={kurosiwo: 5, impactmesh: 4, geoid: 4, c2sms: 2, sen1floods11: 2}",
             "corpus.build.workers=0"]
