"""GEOID reader: held-out sub-tiles, reserved activations from names and post headers only, the main tree from the
catalogue (identifiers first, label-derived columns never read), GEOID-X test codes from exposure.geoidx_test (a
verified split record or the freeze),
local images matched by footprint, labels behind the guard and refused for sealed codes."""
from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from obsflood.config import ConfigError
from obsflood.corpus.readers import GeoidReader, SealedCodes
from obsflood.corpus.readers import geoid as gd
from obsflood.corpus.readers.base import parse_note
from obsflood.io import read_csv
from obsflood.schema import DRY, MANIFEST_COLUMNS, NEW, OLD, UNKNOWN
from obsflood.store import LabelGuard, SealedAccessError
from readers_fixtures import (GEOID_SUB, OpenRecorder, geoid_cfg, install_fake_pyarrow, local_paths,
                              make_geoid_heldout, make_geoid_main)


@pytest.fixture
def heldout(tmp_path):
    root = make_geoid_heldout(tmp_path / "geoid-flood-heldout")
    local = local_paths(tmp_path, {"geoid_flood": root})
    return GeoidReader(local, geoid_cfg(geoid_main=False), SealedCodes.defaults())


@pytest.fixture
def world(tmp_path):
    heldout_root = make_geoid_heldout(tmp_path / "data" / "geoid-flood-heldout")
    main = make_geoid_main(tmp_path)
    local = local_paths(tmp_path, {"geoid_flood": heldout_root, "geoid_x": main["main"]},
                        geoidx_split=str(main["split"]), geoid_catalog=str(main["catalogue"]))
    return {"local": local, **main}


def rows_of(reader):
    return {r["native_id"]: r for r in reader.discover()}


# ------------------------------------------------------------------ parsers
def test_codes_geometry_and_dates():
    assert gd.code_of("EMSR0151-1") == "EMSR151" and gd.code_of("tile_17") is None
    with pytest.raises(ValueError):
        gd.code_of("EMSR151_EMSR152")
    assert gd.row_code({"event_id": "", "tile_id": "EMSR12-1-0"}) == "EMSR12"
    assert gd.aoi_id("01") == "1" and gd.aoi_id("1.0") == "1" and gd.cluster_of(3.0) == "3"
    assert str(gd.day_of("20230920T101010", "x")) == "2023-09-20" and gd.day_of("NaT", "x") is None
    with pytest.raises(ValueError, match="shaped"):
        gd.day_of("yesterday", "x")
    ring = [(10.5, 44.25), (10.75, 44.25), (10.75, 44.5), (10.5, 44.5), (10.5, 44.25)]
    wkb = b"\x01" + struct.pack("<I", 3) + struct.pack("<II", 1, len(ring)) + b"".join(
        struct.pack("<dd", x, y) for x, y in ring)
    for form in (wkb, wkb.hex(), "SRID=4326;POLYGON ((10.5 44.25, 10.75 44.25, 10.75 44.5, 10.5 44.5, 10.5 44.25))"):
        assert gd.geometry_box(form) == (10.5, 44.25, 10.75, 44.5)
    assert gd.geometry_box(None) is None and gd.geometry_box("POLYGON EMPTY") is None
    with pytest.raises(ValueError, match="lon/lat"):
        gd.geometry_box("POLYGON ((500000 4980000, 502560 4980000, 502560 4982560, 500000 4980000))")
    with pytest.raises(ValueError, match="truncated"):
        gd.geometry_box(wkb[:20])
    assert gd.crs_text("32632") == "EPSG:32632" and gd.crs_text(32632.0) == "EPSG:32632"


# ------------------------------------------------------------------ held-out tree
def test_heldout_subtiles_and_reserved_header_only(heldout, monkeypatch):
    opened = OpenRecorder(monkeypatch)
    rows = rows_of(heldout)
    keys = {f"EMSR857-1-0_r{r}c{c}" for r in range(2) for c in range(2)}
    assert keys <= set(rows) and {k.replace("857", "858") for k in keys} <= set(rows) and len(rows) == 8
    row = rows["EMSR857-1-0_r0c1"]
    assert set(row) == set(MANIFEST_COLUMNS) and row["exposure"] == ""
    assert row["event_id"] == "geoid:EMSR857" and row["emsr"] == "EMSR857" and row["aoi"] == "EMSR857-1"
    assert row["part"] == "heldout" and row["width"] == GEOID_SUB and row["crs"] == "EPSG:32632"
    assert row["transform"].split(";")[2] == repr(600000.0 + GEOID_SUB * 10.0)
    assert row["post_date"] == "2023-09-20" and row["pre_dates"] == "2023-09-01;2023-09-10"
    note = parse_note(row["note"])
    assert note["local_images"] == "1" and note["local_labels"] == "1" and note["tree"] == "heldout"
    sealed = parse_note(rows["EMSR858-1-0_r0c0"]["note"])
    assert sealed["sealed"] == "header_only" and sealed["local_labels"] == "0"
    # discovery opened post SAR headers only: no label, no validity, no pre file
    assert opened.paths and all("_s1grd_post_" in p for p in opened.paths)
    assert heldout.errors == []


def test_heldout_inputs_and_labels(heldout, monkeypatch):
    rows = rows_of(heldout)
    row = rows["EMSR857-1-0_r1c0"]
    inputs = heldout.load_inputs(row)
    assert inputs.post.shape == (2, GEOID_SUB, GEOID_SUB) and inputs.pre.shape == (2, 2, GEOID_SUB, GEOID_SUB)
    assert inputs.pre_dates == ["2023-09-01", "2023-09-10"] and inputs.post_date == "2023-09-20"
    assert np.nanmax(inputs.post) < 0 and inputs.grid.transform[5] == 5600000.0 - GEOID_SUB * 10.0
    guard = LabelGuard({r["tile_id"]: "DEV" for r in rows.values()})
    labels = heldout.load_labels(row, guard)
    assert labels.asserts == "DON" and labels.label_source == "optical_mixed"
    assert (labels.label[:, :2] == UNKNOWN).all()                       # validity 0 on the first columns
    assert (labels.label[-3:] == UNKNOWN).all()                        # label code 255 at the image bottom
    top = heldout.load_labels(rows["EMSR857-1-0_r0c1"], guard).label
    assert (top[:25] == OLD).all() and (top[25:64] == DRY).all()
    assert (labels.label[0:25, 4:] == NEW).all()                       # rows 64-88 of the tile are flood
    # the raw label identity the measurement seal freezes: path relative to the raw root and size, nothing opened
    opened = OpenRecorder(monkeypatch)
    name, size = heldout.raw_label_source(row)
    assert name.endswith("_label.tif") and not name.startswith("/") and size > 0
    from pathlib import Path
    assert size == Path(labels.meta["files"]["label"]).stat().st_size and not opened.any("_label", "validity")
    # reserved: inputs are SAR only, labels refused even when the guard allows them; label/validity never opened
    reserved = rows["EMSR858-1-0_r0c0"]
    opened = OpenRecorder(monkeypatch)
    assert heldout.load_inputs(reserved).post.shape == (2, GEOID_SUB, GEOID_SUB)
    with pytest.raises(SealedAccessError, match="sealed activation"):
        heldout.load_labels(reserved, guard)
    with pytest.raises(PermissionError):
        heldout.label_path(heldout.locate(reserved)[0])
    assert not opened.any("/label/", "/validity/")


def test_heldout_unknown_label_codes(heldout, tmp_path):
    from readers_fixtures import write_tif
    rows = rows_of(heldout)
    row = rows["EMSR857-1-0_r0c0"]
    tile, _, _ = heldout.locate(row)
    label = np.zeros(tile.grid.shape, np.uint8)
    label[3, 3] = 9
    write_tif(tile.aoi_dir / "label" / f"{tile.tile}_label.tif", label, tile.grid.transform, tile.grid.crs, "uint8")
    with pytest.raises(ValueError, match="unregistered label codes \\[9\\]"):
        heldout.load_labels(row, LabelGuard({row["tile_id"]: "DEV"}))


# ------------------------------------------------------------------ main tree
def test_main_tree_rows_from_the_catalogue(world, monkeypatch):
    reader = GeoidReader(world["local"], geoid_cfg(), SealedCodes.defaults())
    opened = OpenRecorder(monkeypatch)
    rows = rows_of(reader)
    main = {k: v for k, v in rows.items() if v["part"] == "main"}
    assert {k.split("_")[0] for k in main} == {"EMSR700-1-c0", "EMSR700-1-c1", "EMSR701-3-c0", "EMSR702-2-c0"}
    assert len(main) == 16 and reader.sealed.geoid_main_test == frozenset({"EMSR701"})
    north = main["EMSR700-1-c0_r0c0"]
    note = parse_note(north["note"])
    assert note["local_tile"] == "EMSR700-1-5" and note["local_images"] == "1" and note["local_labels"] == "1"
    assert note["post_date_source"] == "file_name" and note["geoid_cluster"] == "3" and "grid" not in note
    assert north["post_date"] == "2023-09-20" and north["crs"] == "EPSG:32632" and north["aoi"] == "EMSR700-1"
    assert north["transform"].split(";")[2:6:3] == [repr(700000.0), repr(5700000.0)]
    assert parse_note(main["EMSR700-1-c1_r0c0"]["note"])["local_tile"] == "EMSR700-1-2"
    test = parse_note(main["EMSR701-3-c0_r0c0"]["note"])
    assert test["local_images"] == "1" and test["local_labels"] == "0" and "delineation_post" not in test
    unmatched = main["EMSR702-2-c0_r0c0"]
    assert parse_note(unmatched["note"])["local_images"] == "0"
    assert parse_note(unmatched["note"])["post_date_source"] == "event_time" and unmatched["post_date"] == "2023-09-19"
    # no label or validity raster was opened for discovery (headers of post SAR only)
    assert not opened.any("/label/", "/validity/") and all("_s1grd_post_" in p for p in opened.paths)
    assert reader.errors == []


def test_main_rows_date_the_post_by_the_matched_image(world):
    """Regression: a main row matched to a local image took the catalogue event_time day (approximate) as its post
    date, so the unified chain's first-after rule picked a pass from before the event instead of the GEOID image's own
    acquisition. The matched image's file-name date and instant are the post anchor now; event_time is kept."""
    from datetime import datetime, timezone
    from obsflood.inputs.s1rtc import Item, Pass, S1Settings, post_anchor, rank_post
    reader = GeoidReader(world["local"], geoid_cfg(), SealedCodes.defaults())
    rows = rows_of(reader)
    for key in ("EMSR700-1-c0_r0c0", "EMSR701-3-c0_r1c1"):                   # a dev and a sealed (GEOID-X test) row
        row = rows[key]
        note = parse_note(row["note"])
        assert row["post_date"] == reader.load_inputs(row).post_date == "2023-09-20", key
        assert note["post_date_source"] == "file_name" and note["post_time"] == "2023-09-20T10:10:10", key
        assert note["event_time"] == "2023-09-19" and row["pre_dates"] == "2023-09-01;2023-09-10", key
    heldout = parse_note(rows["EMSR857-1-0_r0c0"]["note"])
    assert heldout["post_date_source"] == "file_name" and heldout["post_time"] == "2023-09-20T10:10:10"
    unmatched = parse_note(rows["EMSR702-2-c0_r0c0"]["note"])
    assert "post_time" not in unmatched and unmatched["event_time"] == "2023-09-19"

    def a_pass(day, hour, orbit, state):
        when = datetime(2023, 9, day, hour, tzinfo=timezone.utc)
        return Pass(platform="SENTINEL-1A", relative_orbit=orbit, orbit_state=state, items=[Item(
            id=f"S1A_{day}_{orbit}", when=when, platform="SENTINEL-1A", relative_orbit=orbit, orbit_state=state,
            hrefs={})])
    passes = [a_pass(18, 5, 66, "descending"), a_pass(20, 10, 117, "ascending")]   # before the event; the image's
    anchor = post_anchor(rows["EMSR700-1-c0_r0c0"])
    assert anchor is not None and not anchor.approximate and str(anchor.day) == "2023-09-20"
    best = rank_post(passes, anchor, lambda p: 1.0, S1Settings())[0]
    assert best.pass_.relative_orbit == 117 and best.match == "exact"


def test_catalogue_identifiers_first_and_label_columns_never_read(world, monkeypatch, tmp_path):
    parquet = tmp_path / "tile_catalog.parquet"
    parquet.write_bytes(b"not read by the fake")
    rows = read_csv(world["catalogue"])
    fake = install_fake_pyarrow(monkeypatch, rows)
    seen = []

    def decide(code):
        seen.append(code)
        return "skip" if code in gd.GEOID_HELDOUT else "sealed" if code == "EMSR701" else "open"
    out, counts = gd.read_catalogue(parquet, decide)
    assert fake.calls[0] == ["event_id", "tile_id"]                      # identifiers first, alone
    assert fake.calls[1] == list(gd.CATALOG_META)
    assert fake.calls[2] == list(gd.CATALOG_LABEL_TIMES)
    assert not [c for call in fake.calls for c in call if c in ("positive_proportion", "is_valid",
                                                                 "invalid_pixel_frac", "area_m2")]
    assert counts == {"rows": 6, "open": 3, "sealed": 1, "skip": 1, "uncoded": 1}
    sealed = [r for r in out if r["code"] == "EMSR701"]
    assert sealed and all("delineation_time_post" not in r for r in sealed)
    assert all("delineation_time_post" in r for r in out if r["code"] == "EMSR700")


def test_parquet_without_pyarrow_needs_a_csv(world, tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    with pytest.raises(ConfigError, match="pyarrow"):
        gd.read_catalogue(tmp_path / "x" / "tile_catalog.parquet", lambda c: "open")
    sibling = world["catalogue"].with_suffix(".parquet")
    rows, counts = gd.read_catalogue(sibling, lambda c: "open")            # the CSV export beside it
    assert counts["rows"] == 6 and len(rows) == 5


def test_geoidx_split_record_is_required_and_verified(world, tmp_path):
    local = world["local"]
    del local.extra["geoidx_split"]                  # no record and no freeze: the main tree cannot be sealed
    with pytest.raises(ConfigError, match="split record") as info:
        list(GeoidReader(local, geoid_cfg(), SealedCodes.defaults()).discover())
    assert "TRACE" not in str(info.value) and "EMSR701" not in str(info.value)
    only_heldout = rows_of(GeoidReader(local, geoid_cfg(geoid_main=False), SealedCodes.defaults()))
    assert {r["part"] for r in only_heldout.values()} == {"heldout"}
    local.extra["geoidx_split"] = str(tmp_path / "elsewhere.json")
    with pytest.raises(ConfigError, match="missing"):
        list(GeoidReader(local, geoid_cfg(), SealedCodes.defaults()).discover())
    local.extra["geoidx_split"] = str(world["split"])
    record = json.loads(world["split"].read_text())
    record["test"] = ["EMSR702"]
    world["split"].write_text(json.dumps(record))
    with pytest.raises(ConfigError, match="altered"):
        GeoidReader(local, geoid_cfg(), SealedCodes.defaults()).main_test_codes()


def test_main_inputs_and_labels_match_local_images(world, monkeypatch):
    reader = GeoidReader(world["local"], geoid_cfg(), SealedCodes.defaults())
    rows = rows_of(reader)
    row = rows["EMSR700-1-c0_r1c0"]
    inputs = reader.load_inputs(row)
    assert inputs.meta["notes"]["tile"] == "EMSR700-1-5" and inputs.meta["notes"]["window"] == [64, 0, 64, 64]
    assert inputs.meta["checks"]["catalogue_offset_px"] < 0.01
    assert inputs.grid.transform[5] == 5700000.0 - GEOID_SUB * 10.0
    guard = LabelGuard({r["tile_id"]: "DEV" for r in rows.values()})
    labels = reader.load_labels(row, guard)
    assert labels.label.shape == (GEOID_SUB, GEOID_SUB) and set(np.unique(labels.label)) <= {DRY, NEW, UNKNOWN}
    with pytest.raises(FileNotFoundError, match="no extracted main-tree image"):
        reader.load_inputs(rows["EMSR702-2-c0_r0c0"])
    opened = OpenRecorder(monkeypatch)
    sealed = rows["EMSR701-3-c0_r0c0"]
    assert reader.load_inputs(sealed).post.shape == (2, GEOID_SUB, GEOID_SUB)     # SAR only
    with pytest.raises(SealedAccessError, match="sealed activation"):
        reader.load_labels(sealed, guard)
    assert not opened.any("/label/", "/validity/")
    disabled = GeoidReader(world["local"], geoid_cfg(geoid_main=False), SealedCodes.defaults())
    with pytest.raises(SealedAccessError, match="main tree disabled"):
        disabled.load_labels(row, guard)


class _Session:
    roles, session_id = ("T1",), "sealed-read"

    def covers(self, tile):
        return True


def test_reserved_labels_only_inside_the_sealed_read(tmp_path):
    root = make_geoid_heldout(tmp_path / "heldout", codes=("EMSR858",), sealed=())
    reader = GeoidReader(local_paths(tmp_path, {"geoid_flood": root}), geoid_cfg(geoid_main=False), None)
    row = rows_of(reader)["EMSR858-1-0_r0c0"]
    assert parse_note(row["note"])["local_labels"] == "0"                    # not even looked up in discovery
    with pytest.raises(SealedAccessError):
        reader.load_labels(row, LabelGuard({row["tile_id"]: "DEV"}))
    log = tmp_path / "access" / "label_reads.jsonl"
    labels = reader.load_labels(row, LabelGuard({row["tile_id"]: "T1"}, access_log=log, session=_Session()))
    assert (labels.label[:25, 2:] == OLD).all() and log.read_text().count(row["tile_id"]) == 1


def test_a_tile_without_a_post_image_is_listed_excluded_not_unread(tmp_path):
    """Regression: a held-out tile whose s1grd folder has pre-event files but no post-event file (EMSR871-4-6 on the
    training machine) was a reader error, and the freeze refuses a manifest with unread units; the raw data cannot be
    fixed, so its sub-tiles are now listed EXCLUDED (no_post_file) with the grid of the latest pre header."""
    root = make_geoid_heldout(tmp_path / "geoid-flood-heldout")
    sar = root / "EMSR857-1" / "s1grd"
    lone = [p for p in sar.glob("EMSR857-1-0_s1grd_*.tif")]
    for path in lone:                                              # a second tile of the AOI: pre files only
        if "_post_" not in path.name:
            (sar / path.name.replace("EMSR857-1-0", "EMSR857-1-1")).write_bytes(path.read_bytes())
    reader = GeoidReader(local_paths(tmp_path, {"geoid_flood": root}), geoid_cfg(geoid_main=False),
                         SealedCodes.defaults())
    rows = rows_of(reader)
    assert reader.errors == []
    missing = {k: v for k, v in rows.items() if k.startswith("EMSR857-1-1_")}
    assert len(missing) == 4
    note = parse_note(missing["EMSR857-1-1_r0c0"]["note"])
    assert note["EXCLUDED"] == "no_post_file" and note["local_images"] == "0"
    assert missing["EMSR857-1-1_r0c0"]["post_date"] == "" and missing["EMSR857-1-1_r0c0"]["crs"] == "EPSG:32632"
    assert missing["EMSR857-1-1_r0c0"]["pre_dates"] == "2023-09-01;2023-09-10"
    assert all("EXCLUDED" not in parse_note(v["note"]) for k, v in rows.items() if k.startswith("EMSR857-1-0_"))
    assert "EMSR857-1-1" not in {t.tile for t in reader.local_tiles(root / "EMSR857-1")}   # never loaded


def test_main_tree_images_are_found_in_other_layouts(tmp_path):
    """The main-tree root is searched at any depth: <root>/<split>/<aoi>, <root>/geoid-flood/<split>/<aoi> and AOI
    folders without a split folder are found; AOI folders without the SAR layer (labels only) hold no image."""
    from readers_fixtures import write_geoid_tile
    from rasterio.transform import Affine
    rng = np.random.default_rng(3)
    root = tmp_path / "geoid-x" / "geoid-flood"
    tr = Affine(10.0, 0, 700000, 0, -10.0, 5700000)
    write_geoid_tile(root / "geoid-flood" / "val" / "EMSR700-1", "EMSR700-1-0", tr, rng)
    write_geoid_tile(root / "EMSR702-2", "EMSR702-2-0", tr, rng)
    (root / "train" / "EMSR703-1" / "label").mkdir(parents=True)
    local = local_paths(tmp_path, {"geoid_flood": make_geoid_heldout(tmp_path / "heldout"), "geoid_x": root})
    reader = GeoidReader(local, geoid_cfg(), SealedCodes.defaults())
    found = reader.main_aois()
    assert found == {"EMSR700-1": [("val", root / "geoid-flood" / "val" / "EMSR700-1")],
                     "EMSR702-2": [("", root / "EMSR702-2")]}
    text = reader.main_tree_layout()
    assert "2 AOI folder(s) with a 's1grd/' folder" in text and "1 AOI-named folder(s) without 's1grd/'" in text
    empty = tmp_path / "empty" / "geoid-flood"
    (empty / "train" / "s1grd").mkdir(parents=True)
    other = GeoidReader(local_paths(tmp_path, {"geoid_flood": tmp_path / "heldout", "geoid_x": empty}), geoid_cfg(),
                        SealedCodes.defaults())
    assert other.main_aois() == {} and "no folder named EMSR<n>-<aoi> at any depth (top level: train)" in \
        other.main_tree_layout()


def test_a_catalogue_tile_in_another_utm_zone_than_its_image(tmp_path, monkeypatch):
    """Regression: a GEOID main-tree image near a UTM zone boundary (image in zone 33, catalogue utm_crs zone 32)
    was refused at build ('matched image quadrant lies 55296.0 px from the catalogue tile'): the raw origins of the
    two grids were compared across CRSs. The catalogue sub-tile is now projected into the image CRS; a rotated grid
    is accepted when the matched quadrant covers it, and a wrong quadrant is still refused."""
    import readers_fixtures as rf
    from rasterio.transform import Affine
    main = make_geoid_main(tmp_path)
    near_boundary = Affine(10.0, 0, 267500, 0, -10.0, 4985000)     # about 12.05 E, 45 N in zone 33
    monkeypatch.setattr(rf, "GEOID_CRS", "EPSG:32633")
    rf.write_geoid_tile(main["main"] / "train" / "EMSR700-4", "EMSR700-4-0", near_boundary,
                        np.random.default_rng(5))
    ring = rf._lonlat_ring(near_boundary, rf.GEOID_TILE)
    monkeypatch.setattr(rf, "GEOID_CRS", "EPSG:32632")
    row = dict(main["rows"][0], event_id="EMSR700", tile_id="4", geometry=ring, utm_crs="32632")
    with main["catalogue"].open("a", encoding="utf-8") as stream:
        stream.write(",".join(f'"{row[c]}"' for c in main["rows"][0]) + "\n")
    local = local_paths(tmp_path, {"geoid_flood": make_geoid_heldout(tmp_path / "data" / "geoid-flood-heldout"),
                                   "geoid_x": main["main"]},
                        geoidx_split=str(main["split"]), geoid_catalog=str(main["catalogue"]))
    reader = GeoidReader(local, geoid_cfg(), SealedCodes.defaults())
    rows = rows_of(reader)
    assert reader.errors == []
    shifted = {k: v for k, v in rows.items() if k.startswith("EMSR700-4-c0_")}
    assert set(shifted) == {f"EMSR700-4-c0_r{r}c{c}" for r in range(2) for c in range(2)}
    assert parse_note(shifted["EMSR700-4-c0_r0c0"]["note"])["local_images"] == "1"
    assert shifted["EMSR700-4-c0_r0c0"]["crs"] == "EPSG:32632"
    for key, row_ in shifted.items():
        inputs = reader.load_inputs(row_)
        checks = inputs.meta["checks"]
        assert checks["catalogue_share"] >= 0.75 and "EPSG:32633" in checks["catalogue_crs"], (key, checks)
        assert inputs.grid.crs.endswith("32633") or "32633" in str(inputs.meta)
    tile, window, _ = reader.locate(shifted["EMSR700-4-c0_r0c0"])
    other = gd.window_grid(tile.grid, (GEOID_SUB, GEOID_SUB, GEOID_SUB, GEOID_SUB))       # the wrong quadrant
    assert gd.catalogue_agreement(other, gd.row_grid(shifted["EMSR700-4-c0_r0c0"]))[1] < 0.25

    # A real low-overlap quadrant is still rejected; the new recovery never relaxes the cross-zone threshold.
    bad = dict(shifted["EMSR700-4-c0_r0c0"])
    transform = list(gd.row_grid(bad).transform)
    transform[2] += GEOID_SUB * 10 * 0.8
    bad["transform"] = ";".join(map(str, transform))
    with pytest.raises(ValueError, match="minimum 0.5"):
        reader.locate(bad)
    diagnostic = reader.diagnose_location(bad)
    assert diagnostic["location"]["status"] == "refused"
    assert any(c["same_ordinal"] and c["share"] < .5 for c in diagnostic["candidates"])


@pytest.fixture
def overlapping_world(world):
    """A smaller sub-tile footprint matches the wrong overlapping source, unlike the full parent footprint."""
    from rasterio.transform import Affine
    from readers_fixtures import write_geoid_tile
    aoi = world["main"] / "train" / "EMSR700-1"
    write_geoid_tile(aoi, "EMSR700-1-0", Affine(10, 0, 699600, 0, -10, 5700300),
                     np.random.default_rng(8), labels=False)
    reader = GeoidReader(world["local"], geoid_cfg(), SealedCodes.defaults())
    row = rows_of(reader)["EMSR700-1-c0_r0c0"]
    assert parse_note(row["note"])["local_tile"] == "EMSR700-1-5"
    assert reader.match_local("EMSR700", "1", gd.footprint_of(gd.row_grid(row))).tile == "EMSR700-1-0"
    return reader, row


def test_failed_subtile_match_recovers_only_frozen_parent_source(overlapping_world, monkeypatch):
    reader, row = overlapping_world
    def forbidden(*args, **kwargs):
        raise AssertionError("source selection must use headers only")
    for name in ("read_raster", "read_codes", "read_band"):
        monkeypatch.setattr(gd, name, forbidden)
    monkeypatch.setattr(reader, "label_path", forbidden)
    monkeypatch.setattr(reader, "validity_path", forbidden)
    tile, window, checks = reader.locate(row)
    assert tile.tile == "EMSR700-1-5" and window == (0, 0, GEOID_SUB, GEOID_SUB)
    assert checks["catalogue_share"] == 1.0 and checks["catalogue_offset_px"] < .01
    assert checks["catalogue_recovery"] == {"rule": "frozen_parent_source_same_window",
                                            "from_source": "EMSR700-1-0", "to_source": "EMSR700-1-5"}
    diagnostic = reader.diagnose_location(row)
    assert diagnostic["recorded_local_tile"] == "EMSR700-1-5"
    assert diagnostic["legacy_selected_tile"] == "EMSR700-1-0"
    assert diagnostic["location"]["status"] == "ok"
    assert diagnostic["location"]["selected_tile"] == tile.tile
    assert diagnostic["catalogue_grid"] == gd.row_grid(row).to_dict()
    assert diagnostic["thresholds"]["match_window_share"] == .5
    assert diagnostic["share_estimator"]["points"] == 81
    same = {c["source_tile"]: c for c in diagnostic["candidates"] if c["same_ordinal"]}
    assert not same["EMSR700-1-0"]["passes_geometry"]
    assert same["EMSR700-1-5"]["passes_geometry"] and same["EMSR700-1-5"]["source_provenance"]
    assert any(not c["same_ordinal"] for c in diagnostic["candidates"])
    json.dumps(diagnostic, allow_nan=False)


def test_geometry_recovery_handles_out_of_bounds_ordinal_without_changing_it(overlapping_world, monkeypatch):
    from dataclasses import replace
    reader, _ = overlapping_world
    row = rows_of(reader)["EMSR700-1-c0_r1c0"]
    expected_grid = gd.row_grid(row)
    bad = reader.match_local("EMSR700", "1", gd.footprint_of(expected_grid))
    bad = replace(bad, tile="EMSR700-1-0", grid=gd.HeaderGrid.of(expected_grid))
    monkeypatch.setattr(reader, "match_local", lambda *args, **kwargs: bad)
    tile, window, checks = reader.locate(row)
    assert tile.tile == "EMSR700-1-5" and window == (GEOID_SUB, 0, GEOID_SUB, GEOID_SUB)
    assert checks["catalogue_recovery"]["from_source"] == "EMSR700-1-0"


def test_nonfinite_geometry_is_not_accepted_or_serialized_as_nan(overlapping_world, monkeypatch):
    reader, row = overlapping_world
    monkeypatch.setattr(gd, "catalogue_agreement", lambda *args, **kwargs: (float("nan"), float("nan")))
    with pytest.raises(ValueError, match="non-finite"):
        reader.locate(row)
    diagnostic = reader.diagnose_location(row)
    assert diagnostic["location"]["status"] == "refused"
    assert all(c["offset_px"] is None and c["share"] is None for c in diagnostic["candidates"])
    json.dumps(diagnostic, allow_nan=False)


def test_location_diagnostic_records_bad_sar_headers_without_reading_pixels(world, monkeypatch):
    reader = GeoidReader(world["local"], geoid_cfg(), SealedCodes.defaults())
    row = rows_of(reader)["EMSR700-1-c0_r0c0"]
    broken = world["main"] / "train" / "EMSR700-1" / "s1grd" / "EMSR700-1-9_s1grd_post_20230920T101010.tif"
    broken.write_bytes(b"not a raster")
    fresh = GeoidReader(world["local"], geoid_cfg(), SealedCodes.defaults())
    opened = OpenRecorder(monkeypatch)
    diagnostic = fresh.diagnose_location(row)
    assert diagnostic["location"]["status"] == "ok"
    assert len(diagnostic["reader_errors"]) == 1
    assert diagnostic["reader_errors"][0]["unit"] == "EMSR700-1/EMSR700-1-9"
    assert not opened.any("/label/", "/validity/")


@pytest.mark.parametrize("change", ["absent", "wrong_aoi", "split", "post_date", "post_time", "pre_dates",
                                     "date_source", "duplicate"])
def test_recorded_recovery_refuses_identity_or_acquisition_mismatch(overlapping_world, change, monkeypatch):
    from obsflood.corpus.readers.base import format_note
    reader, original = overlapping_world
    row, note = dict(original), parse_note(original["note"])
    if change == "absent":
        note.pop("local_tile")
    elif change == "wrong_aoi":
        note["local_tile"] = "EMSR700-2-5"
    elif change == "split":
        note["local_split"] = "val"
    elif change == "post_date":
        row["post_date"] = "2023-09-22"
    elif change == "post_time":
        note["post_time"] = "2023-09-20T12:00:00"
    elif change == "pre_dates":
        row["pre_dates"] = "2023-08-01"
    elif change == "date_source":
        note["post_date_source"] = "event_time"
    else:
        original_local = reader.local_tiles
        def duplicate(folder, split=""):
            found = original_local(folder, split)
            return found + [t for t in found if t.tile == "EMSR700-1-5"]
        monkeypatch.setattr(reader, "local_tiles", duplicate)
    row["note"] = format_note(note)
    with pytest.raises(ValueError, match="matched image quadrant lies"):
        reader.locate(row)


def test_passing_old_selection_is_never_replaced_by_recorded_source(world):
    from obsflood.corpus.readers.base import format_note
    reader = GeoidReader(world["local"], geoid_cfg(), SealedCodes.defaults())
    row = rows_of(reader)["EMSR700-1-c0_r0c0"]
    note = parse_note(row["note"])
    note["local_tile"] = "EMSR700-1-2"
    row["note"] = format_note(note)
    tile, _, checks = reader.locate(row)
    assert tile.tile == "EMSR700-1-5" and "catalogue_recovery" not in checks


def test_recovery_does_not_search_other_quadrants(overlapping_world):
    reader, row = overlapping_world
    row = dict(row)
    transform = list(gd.row_grid(row).transform)
    transform[2] += GEOID_SUB * 10
    transform[5] -= GEOID_SUB * 10
    row["transform"] = ";".join(map(str, transform))
    with pytest.raises(ValueError, match="matched image quadrant lies"):
        reader.locate(row)
    diagnostic = reader.diagnose_location(row)
    assert diagnostic["location"]["status"] == "refused"
    assert any(c["passes_geometry"] and not c["same_ordinal"] for c in diagnostic["candidates"])
