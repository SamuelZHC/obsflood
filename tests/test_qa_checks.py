"""qa.checks: phase correlation, per-tile checks, duplicates, the G0 gate, the reader cross-check (key 'S' only, DEV
only) and the guard: qa never reads T1 labels."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from helpers import freeze_from, guarded_store, manifest_row
from labels_fixtures import ctx_for, grid64, unified_arrays
from obsflood.config import ConfigError
from obsflood.io import read_csv, read_json, save_npz
from obsflood.labels.observability import derive_tile
from obsflood.qa import checks
from obsflood.qa.checks import (g0_gate, mark_duplicates, phase_correlation, qa_settings, reader_check_tile,
                                run_qa, select_tiles)
from obsflood.schema import DRY, NEW, UNKNOWN
from obsflood.store import SealedAccessError


def smooth_field(seed: int = 0, size: int = 128) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    noise = np.random.default_rng(seed).normal(size=(size, size))
    return (gaussian_filter(noise, 1.0, mode="wrap") * 10.0 - 12.0).astype(np.float64)


def test_phase_correlation_recovers_a_known_shift():
    ref = smooth_field()
    moved = np.roll(ref, (3, -2), axis=(0, 1))
    valid = np.ones(ref.shape, bool)
    valid[:10, :] = False
    full = phase_correlation(ref, moved)
    assert full["method"] == "phase" and abs(full["dy"] - 3.0) < 0.3 and abs(full["dx"] + 2.0) < 0.3
    out = phase_correlation(ref, moved, valid)                                   # a common mask edge
    assert out["method"] == "masked_ncc" and out["pixels"] == valid.sum()
    assert abs(out["dy"] - 3.0) < 0.3 and abs(out["dx"] + 2.0) < 0.3
    holes = np.where(np.random.default_rng(3).random(ref.shape) < 0.2, np.nan, moved)   # scattered invalid pixels
    noisy = phase_correlation(ref, holes)
    assert abs(noisy["dy"] - 3.0) < 0.3 and abs(noisy["dx"] + 2.0) < 0.3
    same = phase_correlation(ref, ref + 0.5)
    assert abs(same["dy"]) < 0.1 and abs(same["dx"]) < 0.1
    freq = np.fft.fftfreq(ref.shape[0])
    half = np.real(np.fft.ifft2(np.fft.fft2(ref) * np.exp(-2j * np.pi * freq[:, None] * 1.5)))   # 1.5 px down
    sub = phase_correlation(ref, half)
    assert abs(sub["dy"] - 1.5) < 0.1 and abs(sub["dx"]) < 0.1
    sub = phase_correlation(ref, half, method="masked_ncc")
    assert abs(sub["dy"] - 1.5) < 0.1 and abs(sub["dx"]) < 0.1
    with pytest.raises(ValueError):
        phase_correlation(ref, half, method="other")
    tiny = phase_correlation(ref, moved, np.zeros(ref.shape, bool))
    assert np.isnan(tiny["dy"]) and tiny["pixels"] == 0
    with pytest.raises(ValueError):
        phase_correlation(ref, ref[:10])


def test_g0_gate_logic():
    settings = qa_settings({})
    good = {"role": "DEV", "has_native": 1, "has_unified": 1, "has_terrain": 1, "has_derived": 1,
            "coreg_shift": 0.2, "coreg_flag": 0, "archive_depth": 12.0}
    rows = [dict(good, tile=f"t{i}") for i in range(20)]
    gate = g0_gate(rows, t1_access=0, settings=settings)
    assert gate["pass"] and [c["pass"] for c in gate["checks"]] == [True] * 4
    rows[0].update(has_derived=0)
    rows[1].update(has_terrain=0)
    rows[2].update(has_unified=0, archive_depth=None, coreg_shift=None, coreg_flag=None)
    gate = g0_gate(rows, t1_access=0, settings=settings)
    assert gate["checks"][0]["value"] == 17 / 20 and not gate["checks"][0]["pass"]
    rows = [dict(good, tile=f"t{i}") for i in range(20)]
    rows[0].update(coreg_shift=2.5, coreg_flag=1)
    rows[1].update(coreg_shift=1.5, coreg_flag=1)
    assert not g0_gate(rows, t1_access=0, settings=settings)["checks"][1]["pass"]           # 10 % > 5 %
    rows = [dict(good, tile=f"t{i}") for i in range(20)]
    for row in rows[:5]:
        row["archive_depth"] = 8.0
    assert not g0_gate(rows, t1_access=0, settings=settings)["checks"][2]["pass"]           # 75 % < 80 %
    rows = [dict(good, tile=f"t{i}") for i in range(20)]
    gate = g0_gate(rows + [dict(good, tile="c", role="COMPARE", has_native=0)], t1_access=1, settings=settings)
    assert gate["tiles"] == 20 and gate["checks"][0]["pass"] and not gate["checks"][3]["pass"] and not gate["pass"]
    assert g0_gate([], t1_access=0, settings=settings)["pass"] is False


def test_duplicates_and_settings():
    rows = [{"tile": "b", "post_sha": "x"}, {"tile": "a", "post_sha": "x"}, {"tile": "c", "post_sha": "y"},
            {"tile": "d"}]
    assert mark_duplicates(rows) == 1 and rows[0]["duplicate_of"] == "a" and "duplicate_of" not in rows[1]
    with pytest.raises(ConfigError):
        qa_settings({"qa": {"g0": {"min_coverage": 2}}})
    freeze = SimpleNamespace(tiles=lambda role, scope: [])
    with pytest.raises(ConfigError):
        select_tiles(freeze, "dev", ("DEV", "T1"))


def _corpus(tmp_path):
    tiles = {"kurosiwo/k00001": "DEV", "kurosiwo/k00002": "DEV", "geoid/EMSR857-1-0_r0c1": "DEV",
             "kurosiwo/k00009": "T1", "impactmesh/q": "QUARANTINE", "sen1floods11/s": "COMPARE"}
    rows = [manifest_row(t, event=f"{t.split('/')[0]}:{i}", part="heldout" if t.startswith("geoid") else "train")
            for i, t in enumerate(tiles)]
    freeze = freeze_from(tmp_path, rows, tiles, pilot=set(tiles))
    store = guarded_store(tmp_path, freeze)
    grid = grid64(32)
    field = smooth_field(1, 32).astype(np.float32)
    offsets = {"geoid/EMSR857-1-0_r0c1": 1.0, "kurosiwo/k00009": 2.0}       # sen1floods11/s duplicates k00001
    for tile, role in tiles.items():
        if role == "QUARANTINE":
            continue
        unified = unified_arrays(32, 32, post_vv=field + offsets.get(tile, 0.0))
        post = unified["post"].astype(np.float32)
        if tile == "kurosiwo/k00002":
            post = np.roll(post, 3, axis=2)                    # a 3 px misregistration of the native post
        store.write(tile, "native", {"post": post.astype(np.float16), "valid": np.ones((32, 32), np.uint8)},
                    {"grid": grid.to_dict(), "native_grid": grid.to_dict()})
        store.write(tile, "unified", unified, {"archive_res_m": 20})
        store.write(tile, "terrain", {"geom": np.zeros((32, 32), np.uint8)})
        derive_tile(store, tile, {})
        label = np.full((32, 32), DRY, np.uint8)
        label[:8] = NEW
        label[-4:] = UNKNOWN
        if role == "T1":                                       # sealed labels on disk, written around the guard
            save_npz(store.path(tile, "labels"), {"label": label}, meta={"asserts": "DON"})
        else:
            store.write(tile, "labels", {"label": label}, {"asserts": "DON"})
    return freeze, store, field


def test_qa_never_reads_t1_labels_and_writes_every_output(tmp_path, monkeypatch):
    freeze, store, _ = _corpus(tmp_path)
    seen = []
    real = store.guard.check

    def spy(tile, purpose="read"):
        seen.append((tile, purpose))
        return real(tile, purpose)
    monkeypatch.setattr(store.guard, "check", spy)
    ctx = ctx_for(tmp_path, freeze, store=store)
    out = run_qa(ctx, "pilot")
    assert out["failed"] == 0
    assert all(freeze.roles[t] == "DEV" for t, _ in seen) and ("kurosiwo/k00009", "qa") not in seen
    assert not (tmp_path / "access" / "label_reads.jsonl").exists()
    rows = {r["tile"]: r for r in read_csv(tmp_path / "qa" / "qa_tiles.csv")}
    assert set(rows) == {"kurosiwo/k00001", "kurosiwo/k00002", "geoid/EMSR857-1-0_r0c1", "sen1floods11/s"}
    assert float(rows["kurosiwo/k00001"]["label_N"]) == 0.25 and float(rows["kurosiwo/k00001"]["label_known"]) == 0.875
    assert rows["sen1floods11/s"]["label_known"] == ""                      # COMPARE: no label statistic
    assert rows["kurosiwo/k00002"]["coreg_flag"] == "1" and abs(float(rows["kurosiwo/k00002"]["coreg_dx"]) + 3) < 0.4
    assert rows["kurosiwo/k00001"]["coreg_flag"] == "0" and float(rows["kurosiwo/k00001"]["coreg_shift"]) < 0.2
    assert rows["kurosiwo/k00001"]["duplicate_of"] == "" and rows["sen1floods11/s"]["duplicate_of"] == "kurosiwo/k00001"
    assert rows["geoid/EMSR857-1-0_r0c1"]["duplicate_of"] == ""
    gate = read_json(tmp_path / "qa" / "g0.json")
    assert gate["checks"][0]["value"] == 1.0 and gate["checks"][2]["value"] == 1.0
    assert not gate["checks"][1]["pass"] and not gate["pass"]                # 1 of 3 DEV tiles misregistered
    summary = read_json(tmp_path / "qa" / "qa_summary.json")
    assert summary["tiles"] == 4 and summary["figures"]            # drawn through reports.figures (or 'skipped ...')
    assert read_csv(tmp_path / "qa" / "dprime_hist.csv")
    # a T1 read recorded in the access log fails the gate
    (tmp_path / "access").mkdir(exist_ok=True)
    (tmp_path / "access" / "label_reads.jsonl").write_text(json.dumps({"tile": "kurosiwo/k00009", "role": "T1"}) + "\n")
    assert checks.access_t1_entries(tmp_path) == 1


def test_reader_check_loads_only_the_post_sar_of_dev_tiles(tmp_path, monkeypatch):
    freeze, store, field = _corpus(tmp_path)
    old = tmp_path / "old"
    for tile, native_id in (("kurosiwo/k00001", "k00001"), ("kurosiwo/k00009", "k00009"),
                            ("geoid/EMSR857-1-0_r0c1", "EMSR857-1-0_r0c1")):
        tree = "kurosiwo" if tile.startswith("kurosiwo") else "geoid_flood"
        base = field + (1.0 if tile.startswith("geoid") else 0.0)
        s = np.stack([base, base - 7.0], -1).astype(np.float32)                 # (H, W, 2) dB
        s[0, 0] = 0.0                                                            # invalid in the old tree
        if tile.startswith("geoid"):
            s[..., 0] += 0.5                                                     # a reader difference
        save_npz(old / tree / "samples" / f"{native_id}.npz", {"S": s, "label": np.ones((32, 32), np.uint8),
                                                               "label_new": np.ones((32, 32), np.uint8)})
    (old / "kurosiwo" / "index.csv").write_text("never,read\n")
    opened = []
    real = checks.load_npz

    def spy(path, keys=None):
        opened.append((str(path), None if keys is None else list(keys)))
        return real(path, keys)
    monkeypatch.setattr(checks, "load_npz", spy)
    local = SimpleNamespace(extra={"old_prepared_root": str(old)})
    ctx = ctx_for(tmp_path, freeze, store=store, local=local)
    run_qa(ctx, "pilot")
    assert opened and all(keys == ["S"] for _, keys in opened)
    assert not any("k00009" in path for path, _ in opened)                     # T1 tile: old sample never opened
    rows = {r["tile"]: r for r in read_csv(tmp_path / "qa" / "reader_check.csv")}
    assert set(rows) == {"kurosiwo/k00001", "geoid/EMSR857-1-0_r0c1"}
    assert rows["kurosiwo/k00001"]["status"] == "ok" and float(rows["kurosiwo/k00001"]["max_abs_db"]) < 0.02
    assert rows["kurosiwo/k00001"]["compared_px"] == str(2 * (32 * 32 - 1))
    assert rows["geoid/EMSR857-1-0_r0c1"]["status"] == "mismatch"
    assert abs(float(rows["geoid/EMSR857-1-0_r0c1"]["p99_abs_db"]) - 0.5) < 0.02
    with pytest.raises(SealedAccessError):
        reader_check_tile(store, freeze, "kurosiwo/k00009", old / "kurosiwo" / "samples" / "k00009.npz", 0.1)


def test_reader_check_runs_only_with_an_explicit_old_prepared_root(tmp_path, monkeypatch):
    """No default location (the old TRACE-Flood checkout is gone): without paths.obsflood.old_prepared_root, or with
    one that does not exist, the cross-check is skipped with a note and no old sample is opened."""
    freeze, store, _ = _corpus(tmp_path)
    assert checks.old_prepared_root(SimpleNamespace(extra={})) == (
        None, "skipped (paths.obsflood.old_prepared_root not configured)")
    none, note = checks.old_prepared_root(SimpleNamespace(extra={"old_prepared_root": str(tmp_path / "gone")}))
    assert none is None and "not found" in note
    opened = []
    monkeypatch.setattr(checks, "load_npz", lambda path, keys=None: opened.append(path))
    run_qa(ctx_for(tmp_path, freeze, store=store), "pilot")
    summary = read_json(tmp_path / "qa" / "qa_summary.json")
    assert summary["reader_check_note"] == \
        "reader cross-check skipped (paths.obsflood.old_prepared_root not configured)"
    assert not opened and not (tmp_path / "qa" / "reader_check.csv").exists()


def test_tile_failures_are_recorded_and_the_run_continues(tmp_path, monkeypatch):
    freeze, store, _ = _corpus(tmp_path)
    real = checks.tile_checks

    def flaky(store_, tile, role, settings):
        if tile == "kurosiwo/k00002":
            raise ValueError("broken tile")
        return real(store_, tile, role, settings)
    monkeypatch.setattr(checks, "tile_checks", flaky)
    out = run_qa(ctx_for(tmp_path, freeze, store=store), "pilot", reader=False)
    assert out["failed"] == 1
    rows = {r["tile"]: r for r in read_csv(tmp_path / "qa" / "qa_tiles.csv")}
    assert rows["kurosiwo/k00002"]["status"] == "error" and "broken tile" in rows["kurosiwo/k00002"]["error"]
    assert (tmp_path / "build" / "qa_errors.jsonl").is_file()


def test_single_channel_dn_native_is_valid_on_its_filled_channel_and_coregistered_in_log_scale(tmp_path):
    """Regression: GF-FloodNet's native layer holds DN in channel 0 and NaN in channel 1 (meta sar_units dn,
    valid_channels [0]); qa took validity over both channels, so the tile was 0 % valid and never co-registered."""
    from obsflood.store import TileStore
    store = TileStore(tmp_path / "corpus")
    db = smooth_field(seed=4, size=96)                         # dB field, -12 +- ~10
    dn = (10.0 ** (db / 20.0) * 1000.0).astype(np.float32)     # amplitude DN of the same scene
    post = np.stack([dn, np.full(dn.shape, np.nan, np.float32)])
    valid = np.ones(dn.shape, np.uint8)
    valid[:4] = 0
    store.write("gf_floodnet/a", "native", {"post": post.astype(np.float32), "pre": np.zeros((0, 2) + dn.shape),
                                            "valid": valid},
                {"grid": {}, "sar_units": "dn", "valid_channels": [0]})
    moved = np.roll(db, (2, -1), axis=(0, 1)).astype(np.float32)
    store.write("gf_floodnet/a", "unified", {"post": np.stack([moved, moved - 7.0]).astype(np.float16),
                                             "post_valid": np.ones(dn.shape, np.uint8)}, {"grid": {}})
    row, _ = checks.tile_checks(store, "gf_floodnet/a", "COMPARE", qa_settings({}))
    assert row["native_valid"] == pytest.approx(1.0 - 4 / 96)
    assert row["valid_flag"] == 0
    assert abs(row["coreg_dy"] - 2.0) < 0.3 and abs(row["coreg_dx"] + 1.0) < 0.3
    assert checks.native_sar({}, 2) == ("db", [0, 1])
    assert checks.native_sar({"sar_units": "DN", "valid_channels": [0, 5]}, 2) == ("dn", [0])


def test_sealed_stage_label_downloads_are_not_counted_as_t1_reads(tmp_path):
    from obsflood.qa import checks
    log = tmp_path / "access" / "label_reads.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("\n".join([
        json.dumps({"tile": "geoid/x", "role": "T1", "purpose": "fetch:t1", "decoded": False}),
        json.dumps({"tile": "geoid/y", "role": "T1", "purpose": "sealed-read"}),
        json.dumps({"tile": "kurosiwo/z", "role": "DEV", "purpose": "read"})]) + "\n")
    assert checks.access_t1_entries(tmp_path) == 1


def test_coreg_report_reads_no_label_and_keeps_the_signs(tmp_path, monkeypatch):
    from obsflood.qa.coreg import run_coreg_report
    freeze, store, field = _corpus(tmp_path)
    water = np.where(field < np.percentile(field, 30), 80, 10).astype(np.uint8)      # dark = water on the map
    for tile in ("kurosiwo/k00001", "kurosiwo/k00002"):
        store.write(tile, "landcover", {"worldcover": water})
    ctx = ctx_for(tmp_path, freeze, store=store)
    run_qa(ctx, "pilot", reader=False)
    seen = []
    monkeypatch.setattr(store.guard, "check", lambda tile, purpose="read": seen.append(tile))
    out = run_coreg_report(ctx, "pilot", sample=5)
    assert seen == [] and out["rows"] >= 3
    rows = {r["tile"]: r for r in read_csv(tmp_path / "qa" / "coreg_diagnosis.csv")}
    moved = rows["kurosiwo/k00002"]                       # the native post rolled 3 px along x
    assert abs(abs(float(moved["dx"])) - 3.0) < 0.3 and abs(float(moved["dy"])) < 0.3 and moved["flag"] == "1"
    assert abs(float(moved["vh_dx"]) - float(moved["dx"])) < 0.3                  # both polarisations move alike
    assert float(rows["kurosiwo/k00001"]["shift"]) < 0.3 and moved["sample"] == "1"
    assert abs(float(moved["unified_wc_shift"])) < 0.5                            # unified sits on the map
    assert abs(float(moved["native_wc_dx"]) + float(moved["dx"])) < 0.5           # the native carries the offset
