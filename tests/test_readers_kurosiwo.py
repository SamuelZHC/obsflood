"""Kuro Siwo reader: label columns dropped, split read first (fail closed), TEST rows metadata only, dB inputs with the
invalid_data validity, D/O/N/U label codes behind the guard, TEST refused even when the guard allows it."""
from __future__ import annotations

import numpy as np
import pytest
import rasterio

from rasterio.transform import Affine

from obsflood.corpus.readers import KuroSiwoReader, SealedCodes
from obsflood.corpus.readers.base import parse_note
from obsflood.schema import DRY, MANIFEST_COLUMNS, NEW, OLD, UNKNOWN
from obsflood.store import LabelGuard, SealedAccessError
from readers_fixtures import KURO_SIZE, OpenRecorder, local_paths, make_kuro_archive, write_tif


def make_reader(tmp_path, table, cfg=None):
    local = local_paths(tmp_path, {"kurosiwo": tmp_path / "geobench_kuro_siwo.tortilla"})
    return KuroSiwoReader(local, cfg or {}, SealedCodes.defaults(), table=table)


def test_discovery_rows_are_complete_and_label_free(tmp_path, monkeypatch):
    table = make_kuro_archive(tmp_path)
    reader = make_reader(tmp_path, table)
    assert "pflood" not in table.columns and "pwater" not in table.columns    # dropped as the table arrives
    opened = OpenRecorder(monkeypatch)
    rows = list(reader.discover())
    assert [r["native_id"] for r in rows] == ["k00000", "k00001", "k00002", "k00003"]
    for row in rows:
        assert set(row) == set(MANIFEST_COLUMNS) and row["exposure"] == ""
        assert row["crs"] == "EPSG:3857" and row["width"] == KURO_SIZE and row["asserts"] == "DON"
        assert row["label_source"] == "sar_expert" and -180 <= row["minlon"] < row["maxlon"] <= 180
    first = rows[0]
    assert first["tile_id"] == "kurosiwo/k00000" and first["event_id"] == "kurosiwo:497"
    assert first["emsr"] == "EMSR497" and first["aoi"] == "497_01" and first["official_split"] == "train"
    assert first["post_date"] == "2021-02-01" and parse_note(first["note"])["post_date_source"] == "flood_date"
    assert 6.0 < first["res_m"] < 7.5                     # 10 Web Mercator units at about 52 N
    assert rows[2]["event_id"] == "kurosiwo:1111009" and rows[2]["emsr"] == ""     # not a CEMS code
    assert rows[3]["official_split"] == "test" and rows[3]["emsr"] == "EMSR277"
    assert parse_note(rows[3]["note"])["sealed"] == "official_test_metadata_only"
    # no label part was resolved or opened for any row; the TEST row resolved its post_event part only
    assert not [p for p in table.resolved if p[1] in ("mask", "invalid_data")]
    assert [p for p in table.resolved if p[0] == 3] == [(3, "post_event")]
    assert not opened.any("mask.tif", "invalid.tif") and reader.errors == []


def test_test_row_footprint_from_row_geometry_skips_the_sample(tmp_path):
    table = make_kuro_archive(tmp_path, geometry_rows=(3,))
    rows = list(make_reader(tmp_path, table).discover())
    assert 3 not in table.reads                           # metadata only: table.read(3) never called
    note = parse_note(rows[3]["note"])
    assert note["footprint_source"] == "row_geometry"
    assert rows[3]["transform"].split(";")[:3] == ["10.0", "0.0", repr(751515.0 + 15000.0)]


def test_split_column_fails_closed(tmp_path):
    table = make_kuro_archive(tmp_path, n=2)
    for row in table.rows:
        row.pop("tortilla:data_split")
    table._refresh()
    with pytest.raises(ValueError, match="tortilla:data_split"):
        list(make_reader(tmp_path, table).discover())
    table = make_kuro_archive(tmp_path / "b", n=2, splits=["train", "holdout"])
    with pytest.raises(ValueError, match="not one of"):
        list(make_reader(tmp_path, table).discover())


def test_inputs_are_db_with_invalid_data_validity(tmp_path):
    table = make_kuro_archive(tmp_path)
    reader = make_reader(tmp_path, table)
    rows = list(reader.discover())
    inputs = reader.load_inputs(rows[0])
    with rasterio.open(table.parts[0]["post_event"]) as src:
        post_power = src.read()
    assert inputs.post.shape == (2, KURO_SIZE, KURO_SIZE) and inputs.pre.shape == (2, 2, KURO_SIZE, KURO_SIZE)
    assert np.allclose(inputs.post[:, :-2], 10 * np.log10(post_power[:, :-2]), atol=1e-4)
    assert np.isnan(inputs.post[:, -2:]).all() and np.isfinite(inputs.post[:, :-2]).all()
    assert np.allclose(inputs.pre[0][:, :-2] - inputs.post[:, :-2], 10 * np.log10(1.1), atol=1e-4)   # pre_event_1
    assert inputs.extra["dem"].shape == (KURO_SIZE, KURO_SIZE) and np.allclose(inputs.extra["dem"], 50.0)
    assert inputs.meta["notes"]["validity_source"] == "invalid_data" and inputs.post_date == "2021-02-01"
    assert inputs.grid.crs == "EPSG:3857" and inputs.meta["checks"]["pre_event_1_grid_offset_px"] == 0.0


def test_test_row_inputs_never_resolve_label_parts(tmp_path, monkeypatch):
    table = make_kuro_archive(tmp_path)
    reader = make_reader(tmp_path, table)
    rows = list(reader.discover())
    opened = OpenRecorder(monkeypatch)
    inputs = reader.load_inputs(rows[3])
    assert inputs.meta["notes"]["validity_source"] == "sar_only"
    assert np.isnan(inputs.post[:, -2:]).all()           # SAR zero -> invalid without invalid_data
    assert not [p for p in table.resolved if p[0] == 3 and p[1] in ("mask", "invalid_data")]
    assert not opened.any("mask.tif", "invalid.tif")


def test_recorded_acquisition_dates_order_the_pre_images(tmp_path):
    table = make_kuro_archive(tmp_path, n=1, dates_rows=(0,))
    reader = make_reader(tmp_path, table)
    row = next(reader.discover())
    assert row["post_date"] == "2021-02-04" and row["pre_dates"] == "2021-01-05;2021-01-17"
    assert parse_note(row["note"])["post_date_source"] == "sample_metadata:post_event_date"
    inputs = reader.load_inputs(row)
    assert inputs.pre_dates == ["2021-01-05", "2021-01-17"]
    assert np.allclose(inputs.pre[0][:, :-2] - inputs.post[:, :-2], 10 * np.log10(0.9), atol=1e-4)  # pre_event_2


def test_labels_decode_behind_the_guard(tmp_path, monkeypatch):
    table = make_kuro_archive(tmp_path)
    reader = make_reader(tmp_path, table)
    rows = list(reader.discover())
    guard = LabelGuard({r["tile_id"]: "DEV" for r in rows[:3]} | {rows[3]["tile_id"]: "T1"})
    labels = reader.load_labels(rows[0], guard)
    assert labels.asserts == "DON" and labels.label.dtype == np.uint8
    assert (labels.label[:8, :] == OLD).all() and (labels.label[8:16] == NEW).all()
    assert (labels.label[16:18] == UNKNOWN).all() and (labels.label[-2:] == UNKNOWN).all()
    assert (labels.label[18:-2] == DRY).all()
    assert labels.meta["code_counts"] == {0: 14 * KURO_SIZE, 1: 8 * KURO_SIZE, 2: 8 * KURO_SIZE, 3: 2 * KURO_SIZE}
    opened = OpenRecorder(monkeypatch)
    with pytest.raises(SealedAccessError):
        reader.load_labels(rows[3], guard)                                   # T1: the guard refuses
    allowing = LabelGuard({rows[3]["tile_id"]: "DEV"})
    with pytest.raises(SealedAccessError, match="official TEST"):
        reader.load_labels(rows[3], allowing)                                # defence in depth
    disguised = dict(rows[3], official_split="train")
    with pytest.raises(SealedAccessError, match="table split"):
        reader.load_labels(disguised, allowing)                              # the table's split decides too
    with pytest.raises(SealedAccessError):
        reader.load_labels(dict(rows[0], native_id="k00003"), guard)         # a tile id that does not match
    with pytest.raises(SealedAccessError):
        reader.load_labels(rows[0], None)
    assert not opened.any("mask.tif", "invalid.tif") and not [p for p in table.resolved if p[0] == 3
                                                               and p[1] in ("mask", "invalid_data")]


def test_unknown_mask_codes_are_refused(tmp_path):
    table = make_kuro_archive(tmp_path, n=1)
    mask = np.zeros((KURO_SIZE, KURO_SIZE), np.uint8)
    mask[5, 5] = 7
    write_tif(table.parts[0]["mask"], mask, Affine(10.0, 0.0, 751515.0, 0.0, -10.0, 6711895.0), "EPSG:3857",
              "uint8", nodata=0)
    reader = make_reader(tmp_path, table)
    row = next(reader.discover())
    with pytest.raises(ValueError, match="unregistered label codes \\[7\\]"):
        reader.load_labels(row, LabelGuard({row["tile_id"]: "DEV"}))


def test_actid_and_ids_are_normalised(tmp_path):
    table = make_kuro_archive(tmp_path, n=2, actids=[497.0, "1111009"])
    rows = list(make_reader(tmp_path, table).discover())
    assert [r["event_id"] for r in rows] == ["kurosiwo:497", "kurosiwo:1111009"]
    table = make_kuro_archive(tmp_path / "b", n=1, actids=[497.5])
    reader = make_reader(tmp_path, table)
    assert list(reader.discover()) == [] and "actid" in reader.errors[0]["error"]
