"""The chip builders: the corpus (through the label guard), the official benchmarks (test splits behind the
opt-in and the ledger) and the independent references (discovery, 10 m grid, water fraction, resume)."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from affine import Affine

from data_fixtures import build_store
from readers_fixtures import local_paths, make_kuro_archive, make_sen1, write_tif
from obsflood import ledger
from obsflood.chips import bench, corpus, external
from obsflood.chips import format as fmt
from obsflood.config import load_config


def test_corpus_chips_read_labels_through_the_guard(tmp_path):
    freeze, store, tiles = build_store(tmp_path / "corpus", frames=12)
    cfg = load_config("configs/data.yaml")
    cfg["chips"] = {"corpus": {"size": 32, "roles": ["DEV"]}}
    cs = corpus.build(store, freeze, cfg, tmp_path / "chips", "corpus_dev")
    assert len(cs) > 0 and set(cs.info["datasets"]) == {"kurosiwo", "impactmesh", "sen1floods11"}
    assert all(not r["chip_id"].startswith("kurosiwo__sealed") for r in cs.rows)          # the T1 tile is not read
    chip = cs.load(cs.rows[0])
    assert chip["meta"]["label_scheme"] == "water2" and set(np.unique(chip["label"])) <= {0, 1, 255}
    assert chip["dprime"].shape[0] == 2 and chip["archive_depth"].max() == 12
    splits = {r["split"] for r in cs.rows}
    assert splits <= {"train", "val", "target"}
    for event, rows in cs.events().items():                          # a cluster never spans two splits
        assert len({r["split"] for r in rows}) == 1
    with pytest.raises(ValueError):
        corpus.build(store, freeze, cfg, tmp_path / "chips", "x", tiles=["kurosiwo/sealed_0"])
    with pytest.raises(ValueError):
        corpus.settings({"roles": ["T1"]})


def test_bench_chips_open_test_splits_only_with_the_opt_in(tmp_path):
    table = make_kuro_archive(tmp_path / "kuro", 4)
    from obsflood.corpus.readers.kurosiwo import KuroSiwoReader
    reader = KuroSiwoReader(local_paths(tmp_path, {"kurosiwo": tmp_path / "kuro"}), {}, table=table)
    cs = bench.build("kurosiwo", reader, tmp_path / "chips", "bench_kuro")
    assert cs.info["splits"] == {"train": 2, "validation": 1} and not ledger.read(ledger.ledger_path(tmp_path))
    chip = cs.load(cs.rows[0])
    assert chip["meta"]["sar_channels"] == ["post_vv", "post_vh", "pre_vv", "pre_vh", "pre2_vv", "pre2_vh"]
    assert set(np.unique(chip["label"])) <= {0, 1, 2, 255}
    with pytest.raises(ValueError):
        bench.build("kurosiwo", reader, tmp_path / "chips", "t", allow_test=True)            # no ledger root
    cs = bench.build("kurosiwo", reader, tmp_path / "chips", "bench_kuro_t", allow_test=True, runs_root=tmp_path)
    recs = ledger.read(ledger.ledger_path(tmp_path))
    assert [(r["split"], r["chips"]) for r in recs] == [("test", 1)] and ledger.verify(ledger.ledger_path(tmp_path))
    assert cs.info["exposure"][0]["split"] == "test"


def test_sen1floods11_bench_chips(tmp_path):
    make_sen1(tmp_path / "s11")
    from obsflood.corpus.readers.sen1floods11 import Sen1Floods11Reader
    reader = Sen1Floods11Reader(local_paths(tmp_path, {"sen1floods11": tmp_path / "s11"}), {})
    cs = bench.build("sen1floods11", reader, tmp_path / "chips", "b", allow_test=True, runs_root=tmp_path)
    assert cs.info["splits"] == {"bolivia": 2, "test": 2, "train": 3, "valid": 1}
    assert [r["split"] for r in ledger.read(ledger.ledger_path(tmp_path))] == ["test", "bolivia"]
    chip = cs.load(cs.select(split="train")[0])
    assert chip["meta"]["optical_bands"] == list(fmt.OPTICAL_BANDS) and chip["optical"].shape[0] == 6


def _write_ref(root: Path, name: str, size=150):
    lab = np.zeros((size, size), np.uint8)
    lab[40:110, 20:130] = 1
    lab[:4] = 255
    path = root / "UFO_release" / "data" / "labels" / name
    write_tif(path, lab, Affine(3.0, 0, 500000, 0, -3.0, 4500000), "EPSG:32615", "uint8", nodata=255)
    return path


class FakeFetcher:
    calls = 0
    fail_once: set = set()

    def fetch(self, ref, grid, chip_id):
        FakeFetcher.calls += 1
        if chip_id in FakeFetcher.fail_once:
            FakeFetcher.fail_once.discard(chip_id)
            raise ConnectionError("transient")
        if "NOPASS" in chip_id:
            exc = RuntimeError("no pass")
            exc.reason = "no_post_pass"
            raise exc
        h, w = grid.shape
        hc, wc = math.ceil(h / 2), math.ceil(w / 2)
        stats = np.zeros((5, 2, hc, wc), np.float32)
        stats[0], stats[1] = -10.0, 1.0
        unified = {"post": np.full((2, h, w), -20.0, np.float16), "pre": np.full((2, h, w), -10.0, np.float16),
                   "post_valid": np.ones((h, w), np.uint8), "stats": stats.astype(np.float16),
                   "stats_depth": np.full((hc, wc), 12, np.uint8)}
        start = (ref["time"] + timedelta(hours=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
        meta = {"archive_res_m": 20.0, "post_pass": {"datetime": start}, "orbit_state": "descending"}
        return {"unified": unified, "unified_meta": meta,
                "terrain": {"hand": np.ones((h, w), np.float16), "slope": np.ones((h, w), np.float16),
                            "dem": np.ones((h, w), np.float32), "geom": np.zeros((h, w), np.uint8)},
                "landcover": {"worldcover": np.full((h, w), 40, np.uint8)}, "jrc": np.zeros((h, w), np.uint8),
                "dprime": np.full((2, h, w), 10.0, np.float16)}, meta

    def close(self):
        pass


def test_external_references_resume_and_record_exposure(tmp_path):
    root = tmp_path / "ufo"
    _write_ref(root, "BEI_20190326_072743_1021_a69z.tif")
    _write_ref(root, "BEI_20190327_072743_1021_b111.tif")
    _write_ref(root, "NOPASS_20190327_072743_1021_c222.tif")
    _write_ref(root, "NODATE_label.tif")
    refs = external.discover("ufo", root)
    assert len(refs) == 4 and sum(r["time"] is None for r in refs) == 1
    cfg = {"chips": {"external": {"workers": 2, "require_corpus": False}}}
    with pytest.raises(ValueError):                                   # independence needs the corpus by default
        external.build("ufo", root, tmp_path / "chips", "x", {}, cache_root=tmp_path, runs_root=tmp_path,
                       fetcher_factory=FakeFetcher)
    first = next(r["key"] for r in refs if "a69z" in r["key"])
    FakeFetcher.fail_once = {first}
    with pytest.raises(RuntimeError):
        external.build("ufo", root, tmp_path / "chips", "ref_ufo", cfg, cache_root=tmp_path, runs_root=tmp_path,
                       fetcher_factory=FakeFetcher)
    cs = external.build("ufo", root, tmp_path / "chips", "ref_ufo", cfg, cache_root=tmp_path, runs_root=tmp_path,
                        fetcher_factory=FakeFetcher)
    assert len(cs) == 2 and [r["lag_hours"] for r in cs.rows] == [10.0, 10.0] and all(r["independent"] for r in cs.rows)
    recs = ledger.read(ledger.ledger_path(tmp_path))
    assert len(recs) == 1 and recs[0]["split"] == "reference" and recs[0]["chips"] == 3   # one record, written once
    chip = cs.load(cs.rows[0])
    assert np.nanmax(chip["label_frac"]) == pytest.approx(1.0) and set(np.unique(chip["label"])) <= {0, 1, 255}
    assert (tmp_path / "chips" / "ref_ufo" / "failures.jsonl").read_text().count("no_post_pass") == 1


def test_independence_rule():
    when = datetime(2019, 3, 26, tzinfo=timezone.utc)
    events = [((10.0, 10.0, 10.1, 10.1), when.date())]
    assert not external.is_independent((10.05, 10.05, 10.2, 10.2), when, events, 50, 30)
    assert external.is_independent((40.0, 10.0, 40.1, 10.1), when, events, 50, 30)
    assert external.is_independent((10.05, 10.05, 10.2, 10.2), when + timedelta(days=90), events, 50, 30)


def test_floodplanet_codes_dates_and_macos_artefacts(tmp_path):
    import json
    root = tmp_path / "fp"
    lab = np.ones((90, 90), np.uint8)                       # 1 not water
    lab[30:60, :] = 2                                       # 2 water
    lab[:3] = 0                                             # 0 no data
    for sub in ("FloodPlanet/US-Texas/labels/HRV_1_2.tif", "__MACOSX/FloodPlanet/US-Texas/labels/._HRV_1_2.tif"):
        write_tif(root / sub, lab, Affine(3.0, 0, 500000, 0, -3.0, 4500000), "EPSG:32615", "uint8", nodata=0)
    item = root / "stac_catalog" / "US-Texas" / "labels" / "HRV_1_2" / "HRV_1_2.json"
    item.parent.mkdir(parents=True)
    item.write_text(json.dumps({"properties": {"datetime": "2017-08-31T00:00:00Z"}}))
    refs = external.discover("floodplanet", root)
    assert len(refs) == 1 and refs[0]["event"] == "floodplanet:US-Texas" and refs[0]["exact"] is False
    assert refs[0]["time"].date().isoformat() == "2017-08-31"
    s = external.settings({})
    grid = external.utm_grid(refs[0]["path"])
    frac = external.label_fraction(refs[0]["path"], grid, s["codes"]["floodplanet"]["water"],
                                   s["codes"]["floodplanet"]["dry"])
    water_share = float(np.nanmean(frac))
    assert 0.3 < water_share < 0.4                           # 30 of the 87 labelled rows are water, not 87 of 90
    with pytest.raises(ValueError):
        external.settings({"codes": {"ufo": {"water": [1], "dry": [1]}}})


def test_measurement_sealed_tiles_are_never_read_or_named(tmp_path, caplog):
    from obsflood.store import LabelGuard, TileStore
    freeze, store, tiles = build_store(tmp_path / "corpus", frames=12)
    sealed = "kurosiwo/1_0"
    guard = LabelGuard(freeze.roles, measure_sealed={sealed}, corpus_root=tmp_path / "corpus", freeze=freeze)
    guarded = TileStore(tmp_path / "corpus", guard=guard)
    cfg = load_config("configs/data.yaml")
    cfg["chips"] = {"corpus": {"size": 32}}
    calls = []
    real = TileStore.read

    def spy(self, tile, layer, keys=None, *, purpose="read"):
        calls.append(tile)
        return real(self, tile, layer, keys, purpose=purpose)
    TileStore.read = spy
    try:
        cs = corpus.build(guarded, freeze, cfg, tmp_path / "chips", "c")
    finally:
        TileStore.read = real
    assert sealed not in calls and cs.info["failures"]["withheld_by_guard"] == 1
    assert not any(r["chip_id"].startswith("kurosiwo__1_0") for r in cs.rows)
    assert sealed not in caplog.text


def test_chip_set_settings_decide_reuse(tmp_path):
    from obsflood.chips.build import set_matches
    w = fmt.open_writer(tmp_path, "b", "bench", {"caps": {"train": 0}, "seed": 0, "allow_official_test": True})
    arrays = {"sar": np.zeros((2, 40, 40), np.float32), "valid": np.ones((40, 40), np.uint8)}
    w.add(arrays, {"dataset": "t", "chip_id": "t__a", "event": "e", "split": "train", "sar_channels": ["post_vv",
                                                                                                         "post_vh"]})
    cs = w.close()
    assert set_matches(cs, {"caps": {"train": 0}, "seed": 0, "allow_official_test": False})   # a superset serves
    assert not set_matches(cs, {"caps": {"train": 10}, "seed": 0, "allow_official_test": False})
    w = fmt.open_writer(tmp_path, "c", "bench", {"caps": {}, "seed": 0, "allow_official_test": False})
    w.add(arrays, {"dataset": "t", "chip_id": "t__a", "event": "e", "split": "train", "sar_channels": ["post_vv",
                                                                                                         "post_vh"]})
    assert not set_matches(w.close(), {"caps": {}, "seed": 0, "allow_official_test": True})


def test_corpus_build_stops_on_low_disk_and_resumes(tmp_path):
    freeze, store, tiles = build_store(tmp_path / "corpus", frames=12)
    cfg = load_config("configs/data.yaml")
    cfg["chips"] = {"corpus": {"size": 32}, "min_free_gb": 1e9}             # no disk has that much free
    with pytest.raises(fmt.DiskSpaceError, match="chips.root"):
        corpus.build(store, freeze, cfg, tmp_path / "chips", "c")
    assert not fmt.is_done(tmp_path / "chips" / "c")
    cfg["chips"]["min_free_gb"] = 0
    cs = corpus.build(store, freeze, cfg, tmp_path / "chips", "c")         # resumes and completes
    full = corpus.build(store, freeze, {**cfg, "chips": {**cfg["chips"]}}, tmp_path / "chips2", "c")
    assert sorted(r["chip_id"] for r in cs.rows) == sorted(r["chip_id"] for r in full.rows)
    assert "dem" not in cs.load(cs.rows[0])


def test_a_resumed_build_with_other_settings_starts_again(tmp_path):
    w = fmt.open_writer(tmp_path, "s", "t", {"size": 32})
    w.add({"sar": np.zeros((2, 40, 40), np.float32), "valid": np.ones((40, 40), np.uint8)},
          {"dataset": "t", "chip_id": "t__a", "event": "e", "split": "train", "sar_channels": ["post_vv", "post_vh"]})
    assert fmt.resume_writer(tmp_path, "s", "t", {"size": 32}).has("t__a")
    assert not fmt.resume_writer(tmp_path, "s", "t", {"size": 64}).has("t__a")


def test_c2sms_bench_chips_carry_optical_and_both_labels(tmp_path):
    from readers_fixtures import make_c2sms
    from obsflood.corpus.readers.c2sms import C2SMSReader
    make_c2sms(tmp_path / "c2", events=3, chips=2)
    reader = C2SMSReader(local_paths(tmp_path, {"c2sms_floods": tmp_path / "c2"}), {})
    cs = bench.build("c2sms", reader, tmp_path / "chips", "bench_c2sms")
    assert len(cs) == 6 and set(cs.info["splits"]) <= {"train", "valid", "test"}
    for event, rows in cs.events().items():                     # an event never spans two splits
        assert len({r["split"] for r in rows}) == 1
    with_alt = [r for r in cs.rows if "label_alt" in cs.load(r)]
    assert len(with_alt) == 3                                   # chip 0 of every event has an S2-side label
    chip = cs.load(cs.rows[0])
    assert chip["meta"]["optical_bands"] == ["B02", "B03", "B04", "B08"] and chip["optical"].max() <= 1.0
    assert not ledger.read(ledger.ledger_path(tmp_path))       # no official test split: nothing to record


def test_a_label_without_crs_borrows_the_chip_image_georeference(tmp_path):
    import rasterio
    root = tmp_path / "fp"
    lab = np.ones((90, 90), np.uint8)
    lab[30:60] = 2
    path = root / "FloodPlanet" / "Cambodia" / "labels" / "MEK_1.tif"
    path.parent.mkdir(parents=True)
    with rasterio.open(path, "w", driver="GTiff", height=90, width=90, count=1, dtype="uint8") as dst:
        dst.write(lab, 1)                                                          # no CRS, no transform
    write_tif(root / "FloodPlanet" / "Cambodia" / "PS" / "MEK_1.tif", np.zeros((90, 90), np.uint8),
              Affine(3.0, 0, 500000, 0, -3.0, 4500000), "EPSG:32648", "uint8")
    grid = external.utm_grid(path)
    assert grid.crs == "EPSG:32648" and 25 <= grid.width <= 30
    frac = external.label_fraction(path, grid, [2, 3], [1])
    assert 0.3 < float(np.nanmean(frac)) < 0.37
    (root / "FloodPlanet" / "Cambodia" / "PS" / "MEK_1.tif").unlink()
    with pytest.raises(external.LabelGeoreferenceError):
        external.utm_grid(path)


def test_sealed_tiles_are_cut_only_inside_a_session_that_covers_them(tmp_path):
    """The option of the confirmation read (docs/dev/R14_SPEC.md section 5): `sealed=True` leaves the decision to
    the guard, which passes a sealed tile only inside a measurement session of a registration that covers it."""
    from types import SimpleNamespace
    from obsflood.io import read_jsonl
    from obsflood.store import LabelGuard, TileStore, measurement_session
    freeze, store, tiles = build_store(tmp_path / "corpus", frames=12)
    sealed = "kurosiwo/1_0"
    log = tmp_path / "access.jsonl"
    guard = LabelGuard(freeze.roles, measure_sealed={sealed}, corpus_root=tmp_path / "corpus", freeze=freeze,
                       access_log=log)
    guarded = TileStore(tmp_path / "corpus", guard=guard)
    cfg = load_config("configs/data.yaml")
    cfg["chips"] = {"corpus": {"size": 32}}
    with pytest.raises(Exception):                                          # no session: the tile is withheld, no chip
        corpus.build(guarded, freeze, cfg, tmp_path / "chips", "none", tiles=[sealed], sealed=True)
    other = SimpleNamespace(registration_sha256="a" * 64, session_id="s0", covers=lambda t: False)
    with measurement_session(tmp_path / "corpus", other), pytest.raises(Exception):
        corpus.build(guarded, freeze, cfg, tmp_path / "chips", "other", tiles=[sealed], sealed=True)
    assert not log.is_file()
    session = SimpleNamespace(registration_sha256="b" * 64, session_id="s1", covers=lambda t: t == sealed)
    with measurement_session(tmp_path / "corpus", session):
        cs = corpus.build(guarded, freeze, cfg, tmp_path / "chips", "read", tiles=[sealed], sealed=True,
                          purpose="r14_confirm")
    assert len(cs) and all(r["chip_id"].startswith("kurosiwo__1_0") and r["has_label"] for r in cs.rows)
    assert "withheld_by_guard" not in cs.info["failures"]
    lines = read_jsonl(log)
    assert lines and {x["tile"] for x in lines} == {sealed} and {x["purpose"] for x in lines} == {"r14_confirm"}
    assert {x.get("registration_sha256") for x in lines} == {"b" * 64}
    with pytest.raises(Exception):                                          # the session is over: withheld again
        corpus.build(guarded, freeze, cfg, tmp_path / "chips", "after", tiles=[sealed], sealed=True)
