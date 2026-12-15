"""Reader contract: sealed codes, complete manifest rows, notes, the native array checks, the registry, the label
access order (guard first, then the sealed rules; only a covering SealedSession passes them), raster helpers and
date parsers."""
from __future__ import annotations

import numpy as np
import pytest
from rasterio.transform import Affine

from obsflood.corpus.readers import READERS, NativeInputs, NativeLabels, Reader, SealedCodes, make_reader
from obsflood.corpus.readers import dates as dt
from obsflood.corpus.readers import rasters as rs
from obsflood.corpus.readers.base import emsr_code, format_note, manifest_row, parse_note, row_grid
from obsflood.geo import Grid
from obsflood.schema import DATASETS, DRY, MANIFEST_COLUMNS, NEW, OLD, UNKNOWN, WATER
from obsflood.store import LabelGuard, SealedAccessError
from readers_fixtures import local_paths, write_tif

GRID = Grid("EPSG:32632", (10.0, 0.0, 500000.0, 0.0, -10.0, 5000000.0), 8, 6)


# ------------------------------------------------------------------ sealed codes
def test_sealed_codes_defaults_and_normalisation():
    codes = SealedCodes.defaults()
    assert {"EMSR277", "EMSR321", "EMSR858"} <= codes.impactmesh_name_only
    assert "EMSR1111013" not in codes.kuro_test_codes                          # not a CEMS code
    assert codes.name_only_dates["EMSR277"] == "2018-03-27" and codes.is_kuro_test(" TEST ")
    assert not codes.is_kuro_test("validation") and codes.geoid_sealed("EMSR0858") and codes.geoid_sealed("277")
    custom = SealedCodes.from_mapping({"impactmesh_name_only": ["321", 1111013], "geoid_main_test": ["EMSR0012"]})
    assert custom.impactmesh_name_only == {"EMSR321", "EMSR1111013"} and custom.geoid_main_test == {"EMSR12"}
    assert custom.describe()["geoid_main_test"] == 1 and "EMSR12" not in str(custom.describe())
    with pytest.raises(ValueError):
        SealedCodes.from_mapping({"typo": []})
    with pytest.raises(ValueError):
        SealedCodes(kuro_test_split="")
    exposure_style = SealedCodes(kuro_test_split="test", kuro_test_codes={"EMSR277"}, impactmesh_name_only=set(),
                                 geoid_reserved={"EMSR858"}, geoid_main_test=set(), name_only_dates={})
    assert exposure_style.with_geoid_main_test({"EMSR5"}).geoid_sealed("EMSR5")
    assert emsr_code(151.0) == "EMSR151"
    with pytest.raises(ValueError):
        emsr_code("tile_3")


# ------------------------------------------------------------------ rows and notes
def test_manifest_rows_are_complete():
    row = manifest_row("geoid", "EMSR1-1-0_r0c0", grid=GRID, asserts="DON", label_source="x", event_id="geoid:EMSR1",
                       pre_dates=["2020-01-01", "", "2020-01-05"], note={"local_images": 1, "z": "a b"})
    assert set(row) == set(MANIFEST_COLUMNS) and row["exposure"] == "" and row["tile_id"] == "geoid/EMSR1-1-0_r0c0"
    assert row["transform"] == "10.0;0.0;500000.0;0.0;-10.0;5000000.0" and row["res_m"] == 10.0
    assert row["pre_dates"] == "2020-01-01;2020-01-05" and row["note"] == "local_images=1;z=a_b"
    assert row["minlon"] < row["lon"] < row["maxlon"] and row["continent"] == "Europe"
    assert row_grid(row) == GRID
    with pytest.raises(ValueError, match="unknown columns"):
        manifest_row("geoid", "x", grid=GRID, asserts="DON", label_source="x", colour="red")
    note = format_note({"EXCLUDED": "no;time", "b": "", "c": None, "a": 1})
    assert note == "EXCLUDED=no_time;a=1" and parse_note(note) == {"EXCLUDED": "no_time", "a": "1"}
    mercator = Grid("EPSG:3857", (10.0, 0.0, 1113194.9, 0.0, -10.0, 6800000.0), 4, 4)
    assert 6.0 < manifest_row("kurosiwo", "k1", grid=mercator, asserts="DON", label_source="x")["res_m"] < 7.0


def test_native_arrays_are_checked():
    post = np.zeros((2, 6, 8), np.float32)
    inputs = NativeInputs(GRID, post, np.zeros((0, 2, 6, 8)), "2020-01-01", [])
    assert inputs.pre.dtype == np.float32 and inputs.valid.all()
    with pytest.raises(ValueError, match="post"):
        NativeInputs(GRID, np.zeros((2, 8, 6)), np.zeros((0, 2, 6, 8)), "", [])
    with pytest.raises(ValueError, match="pre dates"):
        NativeInputs(GRID, post, np.zeros((1, 2, 6, 8)), "", [])
    with pytest.raises(ValueError, match="extra"):
        NativeInputs(GRID, post, np.zeros((0, 2, 6, 8)), "", [], extra={"dem": np.zeros((3, 3))})
    label = np.full((6, 8), DRY, np.uint8)
    label[0] = WATER
    NativeLabels(label, label.copy(), "DW", "x")
    label[1] = NEW
    with pytest.raises(ValueError, match="outside"):
        NativeLabels(label, None, "DW", "x")                          # DW labels never assert new water
    with pytest.raises(ValueError, match="uint8"):
        NativeLabels(label.astype(np.int64), None, "DON", "x")
    with pytest.raises(ValueError, match="label_alt"):
        NativeLabels(np.full((6, 8), OLD, np.uint8), np.zeros((5, 8), np.uint8), "DON", "x")


# ------------------------------------------------------------------ registry and access order
def test_registry_covers_every_dataset(tmp_path):
    assert set(READERS) == set(DATASETS)
    local = local_paths(tmp_path, {})
    for name in DATASETS:
        reader = make_reader(name, local, {}, None)
        assert reader.dataset == name and isinstance(reader.sealed, SealedCodes) and reader.errors == []
    with pytest.raises(ValueError, match="no reader"):
        make_reader("other", local)


class _Toy(Reader):
    dataset = "c2sms"
    asserts = "DW"
    label_source = "toy"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.decoded = []

    def sealed_reason(self, row):
        return "toy sealed" if row["native_id"] == "sealed" else None

    def _decode_labels(self, row):
        self.decoded.append(row["native_id"])
        return NativeLabels(np.zeros((2, 2), np.uint8), None, "DW", "toy")


class _Session:
    roles, session_id = ("T1",), "s1"

    def covers(self, tile):
        return True


def test_guard_first_then_sealed_rules(tmp_path):
    reader = _Toy(local_paths(tmp_path, {}), {}, None)
    open_row = {"tile_id": "c2sms/open", "dataset": "c2sms", "native_id": "open"}
    sealed_row = {"tile_id": "c2sms/sealed", "dataset": "c2sms", "native_id": "sealed"}
    with pytest.raises(SealedAccessError, match="LabelGuard"):
        reader.load_labels(open_row, None)
    with pytest.raises(SealedAccessError, match="not in the frozen manifest"):
        reader.load_labels(open_row, LabelGuard({}))
    with pytest.raises(SealedAccessError, match="T1"):
        reader.load_labels(sealed_row, LabelGuard({"c2sms/sealed": "T1"}))
    with pytest.raises(SealedAccessError, match="toy sealed"):
        reader.load_labels(sealed_row, LabelGuard({"c2sms/sealed": "DEV"}))       # a wrong freeze is not enough
    with pytest.raises(SealedAccessError, match="does not match"):
        reader.load_labels(dict(sealed_row, tile_id="c2sms/open"), LabelGuard({"c2sms/open": "DEV"}))
    with pytest.raises(ValueError, match="given to the c2sms reader"):
        reader.load_labels(dict(open_row, dataset="geoid"), LabelGuard({"c2sms/open": "DEV"}))
    assert reader.decoded == []
    reader.load_labels(open_row, LabelGuard({"c2sms/open": "DEV"}))
    log = tmp_path / "reads.jsonl"
    reader.load_labels(sealed_row, LabelGuard({"c2sms/sealed": "T1"}, access_log=log, session=_Session()))
    assert reader.decoded == ["open", "sealed"] and log.read_text().count("c2sms/sealed") == 1


# ------------------------------------------------------------------ rasters
def test_decode_labels_and_db_conversion():
    raw = np.array([[0, 1, 2], [3, 0, -1]])
    out, counts = rs.decode_labels(raw, {0: DRY, 1: OLD, 2: NEW, 3: UNKNOWN, -1: UNKNOWN}, "x")
    assert out.tolist() == [[DRY, OLD, NEW], [UNKNOWN, DRY, UNKNOWN]] and counts == {-1: 1, 0: 2, 1: 1, 2: 1, 3: 1}
    with pytest.raises(ValueError, match="unregistered label codes \\[3\\]"):
        rs.decode_labels(raw, {0: DRY, 1: OLD, 2: NEW, -1: UNKNOWN}, "x")
    power = np.array([[[1.0, 0.1, 0.0]], [[1e-9, 10.0, 1.0]]], np.float32)
    valid = np.array([[True, True, False]])
    db = rs.power_to_db(power, valid)
    assert np.allclose(db[:, 0, :2], [[0.0, -10.0], [-60.0, 10.0]]) and np.isnan(db[:, 0, 2]).all()


def test_footprint_outside_keeps_interior_zeros():
    data = np.ones((6, 6, 1), np.float32)
    data[:, :2] = 0
    data[3, 4] = 0
    outside = rs.footprint_outside(data)
    assert outside[:, :2].all() and not outside[3, 4] and outside.sum() == 12


def test_grid_checks_and_windows(tmp_path):
    a = rs.HeaderGrid("EPSG:32632", (10.0, 0.0, 500000.0, 0.0, -10.0, 5000000.0), (6, 8))
    checks = {}
    rs.check_stack("t", a, [a], "same", checks)
    assert checks["same_grid_offset_px"] == 0.0
    shifted = rs.HeaderGrid("EPSG:32632", (10.0, 0.0, 500010.0, 0.0, -10.0, 5000000.0), (6, 8))
    with pytest.raises(ValueError, match="differs by 1.00 pixels"):
        rs.check_stack("t", a, [shifted], "shifted", checks)
    with pytest.raises(ValueError, match="differs in size"):
        rs.check_stack("t", a, [rs.HeaderGrid(a.crs, a.transform, (6, 9))], "size", checks)
    rs.check_pairing("t", a, shifted, "pair", checks)                        # pairing tolerates one pixel
    utm33 = rs.HeaderGrid("EPSG:32633", (10.0, 0.0, 500000.0, 0.0, -10.0, 5000000.0), (6, 8))
    assert rs.grid_offset_px(a, utm33) > 1000                               # reprojected corners
    path = write_tif(tmp_path / "x.tif", np.arange(48, dtype=np.float32).reshape(6, 8),
                     Affine(10.0, 0.0, 500000.0, 0.0, -10.0, 5000000.0), "EPSG:32632")
    window = rs.read_raster(path, window=(2, 4, 3, 2))
    assert window.data[..., 0].tolist() == [[20, 21], [28, 29], [36, 37]]
    assert window.transform == (10.0, 0.0, 500040.0, 0.0, -10.0, 4999980.0)
    float_label = write_tif(tmp_path / "l.tif", np.full((2, 2), 0.5, np.float32),
                            Affine(10.0, 0.0, 0.0, 0.0, -10.0, 0.0), "EPSG:32632")
    with pytest.raises(ValueError, match="non-integer"):
        rs.read_codes(float_label)


# ------------------------------------------------------------------ dates
def test_date_parsers(tmp_path):
    assert dt.file_date("EMSR1-1-0_s1grd_post_20230920T101010") == "2023-09-20"
    assert dt.file_date("x_20231340") is None and dt.file_timestamp("a_20230920T101010") == "2023-09-20T10:10:10"
    assert dt.known_date("2021-02-01 12:00:00") == "2021-02-01" and dt.known_date("NaT") == ""
    assert dt.event_key("Sri Lanka") == dt.event_key("sri-lanka") == "sri-lanka"
    assert dt.tag_date({"ACQUISITION_DATE": "2020:04:20 10:00"}) == "2020-04-20" and dt.tag_date({"x": "1"}) is None
    assert dt.gf_default_group("Russia Presoy_008") == "Russia" and dt.gf_default_group("Peru_003") == "Peru"
    table = tmp_path / "events.csv"
    table.write_text("scene_id,flood_group,event_date,date_source\nA_1,A,,unknown\nA 1,B,,unknown\n")
    with pytest.raises(ValueError, match="duplicate"):
        dt.load_gf_events(table)
    assert dt.load_sen1_metadata(None)[1]["status"] == "missing"
