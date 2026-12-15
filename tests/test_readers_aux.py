"""C2S-MS (S1-side labels, S2-side label_alt), Sen1Floods11 (official split lists incl. Bolivia, dates from the
pinned metadata or the STAC catalogue) and GF-FloodNet (inverted codes, GF-3 DN, country groups) readers."""
from __future__ import annotations

import json

import numpy as np
import pytest

from obsflood.config import ConfigError
from obsflood.corpus.readers import C2SMSReader, GFFloodNetReader, Sen1Floods11Reader, SealedCodes
from obsflood.corpus.readers import dates as dt
from obsflood.corpus.readers import gf_floodnet as gf
from obsflood.corpus.readers import sen1floods11 as s1
from obsflood.corpus.readers.base import parse_note
from obsflood.io import sha256_file
from obsflood.schema import DRY, MANIFEST_COLUMNS, UNKNOWN, WATER
from obsflood.store import LabelGuard, SealedAccessError
from readers_fixtures import AUX_SIZE, local_paths, make_c2sms, make_gf, make_sen1, write_tif


def guard_for(rows):
    return LabelGuard({r["tile_id"]: "DEV" for r in rows.values()})


# ------------------------------------------------------------------ C2S-MS
def test_c2sms_discovery_inputs_and_both_label_sides(tmp_path):
    root = make_c2sms(tmp_path / "c2")
    reader = C2SMSReader(local_paths(tmp_path, {"c2sms_floods": root}), {}, SealedCodes.defaults())
    rows = {r["native_id"]: r for r in reader.discover()}
    assert len(rows) == 4 and reader.errors == []
    row = rows["00aa0000_0-0"]
    assert set(row) == set(MANIFEST_COLUMNS) and row["asserts"] == "DW" and row["label_source"] == "s1_side"
    assert row["event_id"] == "c2sms:00aa0000-0000-4000-8000-000000000000" and row["emsr"] == ""
    assert row["post_date"] == "2020-01-10" and row["s1_products"] == "S1A_IW_GRDH_20200110T000000"
    assert parse_note(row["note"])["label_alt"] == "1" and parse_note(rows["00aa0000_1-0"]["note"])["label_alt"] == "0"
    inputs = reader.load_inputs(row)
    assert inputs.post.shape == (2, AUX_SIZE, AUX_SIZE) and inputs.pre.shape == (0, 2, AUX_SIZE, AUX_SIZE)
    assert np.isfinite(inputs.post).all() and np.nanmedian(inputs.post) < 0          # dB as stored
    edge = reader.load_inputs(rows["00aa0000_1-0"])
    assert np.isnan(edge.post[:, :, :3]).all() and np.isfinite(edge.post[:, :, 3:]).all()   # border zero fill
    guard = guard_for(rows)
    labels = reader.load_labels(row, guard)
    assert set(np.unique(labels.label)) == {DRY, WATER} and labels.label_alt is not None
    assert (labels.label_alt[:2] != labels.label[:2]).all() and (labels.label_alt[2:] == labels.label[2:]).all()
    assert reader.load_labels(rows["00aa0000_1-0"], guard).label_alt is None
    with pytest.raises(SealedAccessError):
        reader.load_labels(row, LabelGuard({}))


def test_c2sms_unknown_codes_refused(tmp_path):
    root = make_c2sms(tmp_path / "c2", events=1, chips=1)
    reader = C2SMSReader(local_paths(tmp_path, {"c2sms_floods": root}), {}, None)
    row = next(reader.discover())
    files = reader.files(row["native_id"])
    from obsflood.corpus.readers.rasters import raster_grid
    grid = raster_grid(files["label"])
    label = np.zeros((AUX_SIZE, AUX_SIZE), np.uint8)
    label[0, 0] = 255
    write_tif(files["label"], label, grid.transform, grid.crs, "uint8")
    with pytest.raises(ValueError, match="unregistered label codes \\[255\\]"):
        reader.load_labels(row, LabelGuard({row["tile_id"]: "DEV"}))
    cfg = {"corpus": {"c2sms": {"label_codes": {0: 0, 1: 3, 255: 255}}}}
    relaxed = C2SMSReader(reader.local, cfg, None)
    assert relaxed.load_labels(row, LabelGuard({row["tile_id"]: "DEV"})).label[0, 0] == UNKNOWN


# ------------------------------------------------------------------ Sen1Floods11
def test_sen1_official_lists_without_header_and_bolivia(tmp_path):
    root = make_sen1(tmp_path / "Sen1Floods11" / "v1.1")
    splits = s1.read_official_splits(root)
    assert splits["Ghana_100"] == "train" and splits["India_101"] == "valid" and splits["Spain_100"] == "test"
    assert splits["Bolivia_101"] == "bolivia" and len(splits) == 8           # first rows kept: no header row
    header = tmp_path / "with_header.csv"
    header.write_text("id,label\nGhana_100_S1Hand.tif,x\n")
    assert s1.read_split_list(header) == ["Ghana_100"]
    clash = root / "splits" / "flood_handlabeled" / "flood_valid_data.csv"
    clash.write_text("India_101_S1Hand.tif,x\nGhana_100_S1Hand.tif,x\n")
    with pytest.raises(ValueError, match="both"):
        s1.read_official_splits(root)


def test_sen1_discovery_dates_inputs_labels(tmp_path, monkeypatch):
    root = make_sen1(tmp_path / "Sen1Floods11" / "v1.1")
    local = local_paths(tmp_path, {"sen1floods11": root}, sen1_metadata=str(tmp_path / "missing.geojson"))
    reader = Sen1Floods11Reader(local, {}, SealedCodes.defaults())
    rows = {r["native_id"]: r for r in reader.discover()}
    assert len(rows) == 8 and reader.errors == []
    bolivia = rows["Bolivia_100"]
    assert bolivia["official_split"] == "bolivia" and bolivia["event_id"] == "sen1floods11:Bolivia"
    assert bolivia["post_date"] == "2019-03-15" and parse_note(bolivia["note"])["post_date_source"] == "stac"
    assert rows["Spain_101"]["official_split"] == "test" and rows["Ghana_101"]["official_split"] == "train"
    assert bolivia["asserts"] == "DW" and bolivia["label_source"] == "hand" and bolivia["crs"] == "EPSG:32633"
    inputs = reader.load_inputs(bolivia)
    assert np.isnan(inputs.post[:, 0, :4]).all() and np.isfinite(inputs.post[:, 1:]).all()
    labels = reader.load_labels(bolivia, guard_for(rows))
    assert (labels.label[-2:] == UNKNOWN).all() and set(np.unique(labels.label[:-2])) <= {DRY, WATER}
    # the official metadata (pinned digest) wins over the catalogue
    meta = tmp_path / "Sen1Floods11_Metadata.geojson"
    meta.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"location": "Bolivia", "s1_date": "2018/02/15"}}]}))
    monkeypatch.setattr(dt, "SEN1_METADATA_SHA256", sha256_file(meta))
    local.extra["sen1_metadata"] = str(meta)
    rows = {r["native_id"]: r for r in Sen1Floods11Reader(local, {}, None).discover()}
    assert rows["Bolivia_100"]["post_date"] == "2018-02-15"
    assert parse_note(rows["Bolivia_100"]["note"])["post_date_source"] == "sen1_official_metadata"
    monkeypatch.setattr(dt, "SEN1_METADATA_SHA256", "0" * 64)
    with pytest.raises(ConfigError, match="pinned"):
        list(Sen1Floods11Reader(local, {}, None).discover())


def test_sen1_missing_lists(tmp_path):
    root = make_sen1(tmp_path / "Sen1Floods11" / "v1.1", splits=False)
    local = local_paths(tmp_path, {"sen1floods11": root})
    with pytest.raises(ConfigError, match="official"):
        list(Sen1Floods11Reader(local, {}, None).discover())
    cfg = {"corpus": {"sen1floods11": {"require_splits": False}}}
    rows = list(Sen1Floods11Reader(local, cfg, None).discover())
    assert len(rows) == 8 and {r["official_split"] for r in rows} == {""}


# ------------------------------------------------------------------ GF-FloodNet
def test_gf_floodnet_groups_dn_and_inverted_codes(tmp_path):
    root = make_gf(tmp_path / "gf")
    reader = GFFloodNetReader(local_paths(tmp_path, {"gf_floodnet": root}), {}, None)
    assert reader.events_path() == gf.GF_EVENTS                         # the repository copy by default
    rows = {r["native_id"]: r for r in reader.discover()}
    assert set(rows) == {"Russia_013_0_0", "Russia_Presoy_008_0_0", "China_072_0_0"}
    assert rows["Russia_Presoy_008_0_0"]["event_id"] == "gf_floodnet:Russia_Presoy"   # the events table's group
    assert parse_note(rows["Russia_Presoy_008_0_0"]["note"])["group_source"] == "events_table"
    missing = GFFloodNetReader(local_paths(tmp_path, {"gf_floodnet": root}, gf_events=str(tmp_path / "none.csv")),
                               {}, None)
    fallback = {r["native_id"]: r for r in missing.discover()}
    assert fallback["Russia_Presoy_008_0_0"]["event_id"] == "gf_floodnet:Russia"      # country-prefix merge
    assert parse_note(fallback["Russia_Presoy_008_0_0"]["note"])["group_source"] == "country_prefix"
    assert rows["China_072_0_0"]["post_date"] == "2020-06-20"
    assert parse_note(rows["China_072_0_0"]["note"])["post_date_source"] == "geotiff_tag"
    inputs = reader.load_inputs(rows["China_072_0_0"])
    assert np.isnan(inputs.post[1]).all() and inputs.extra["optical"].shape == (4, AUX_SIZE, AUX_SIZE)
    assert np.isnan(inputs.post[0][:, :2]).all()                        # border-connected zero: outside
    assert (inputs.post[0][np.isfinite(inputs.post[0])] >= 0).all()
    assert (inputs.post[0][:, 2:] == 0).any()                           # interior calm water DN 0 stays valid
    labels = reader.load_labels(rows["China_072_0_0"], guard_for(rows))
    assert (labels.label[0] == UNKNOWN).all() and set(np.unique(labels.label[1:])) == {DRY, WATER}
    events = tmp_path / "gf_events.csv"
    events.write_text("scene_id,flood_group,event_date,date_source\nRussia Presoy_008,Russia_Presoy,2021-05-01,doc\n")
    reader = GFFloodNetReader(local_paths(tmp_path, {"gf_floodnet": root}, gf_events=str(events)), {}, None)
    rows = {r["native_id"]: r for r in reader.discover()}
    assert rows["Russia_Presoy_008_0_0"]["event_id"] == "gf_floodnet:Russia_Presoy"
    assert rows["Russia_Presoy_008_0_0"]["post_date"] == "2021-05-01"


def test_gf_events_table_is_the_recorded_copy():
    """configs/datasets/gf_floodnet_events.csv is a byte copy of the recorded source (SHA-256 pinned in the reader);
    every GF-FloodNet country has its scenes listed and no date is invented."""
    assert sha256_file(gf.GF_EVENTS) == gf.GF_EVENTS_SHA256
    events = dt.load_gf_events(gf.GF_EVENTS)
    assert len(events) == 19 and {e["flood_group"] for e in events.values()} >= set(dt.GF_COUNTRIES)
    assert all(e["event_date"] is None for e in events.values())


def test_sen1_metadata_default_is_the_official_layout(tmp_path, monkeypatch):
    """No TRACE-Flood default: paths.obsflood.sen1_metadata, else <raw root>/Sen1Floods11_Metadata.geojson (where the
    official bucket keeps it); absent, the dates come from the STAC catalogue with a warning naming the official
    source."""
    import logging
    root = make_sen1(tmp_path / "Sen1Floods11" / "v1.1")
    reader = Sen1Floods11Reader(local_paths(tmp_path, {"sen1floods11": root}), {}, None)
    assert reader.metadata_path() == root / dt.SEN1_METADATA_NAME
    said = []

    class Keep(logging.Handler):
        def emit(self, record):
            said.append(record.getMessage())
    handler = Keep()
    logging.getLogger("obsflood").addHandler(handler)
    try:
        rows = {r["native_id"]: r for r in reader.discover()}
    finally:
        logging.getLogger("obsflood").removeHandler(handler)
    assert parse_note(rows["Bolivia_100"]["note"])["post_date_source"] == "stac"
    text = "\n".join(said)
    assert dt.SEN1_METADATA_URL in text and "TRACE" not in text
    meta = root / dt.SEN1_METADATA_NAME
    meta.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"location": "Bolivia", "s1_date": "2018/02/15"}}]}))
    monkeypatch.setattr(dt, "SEN1_METADATA_SHA256", sha256_file(meta))
    rows = {r["native_id"]: r for r in Sen1Floods11Reader(reader.local, {}, None).discover()}
    assert rows["Bolivia_100"]["post_date"] == "2018-02-15"
    assert parse_note(rows["Bolivia_100"]["note"])["post_date_source"] == "sen1_official_metadata"
