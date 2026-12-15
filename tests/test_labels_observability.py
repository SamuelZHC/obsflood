"""labels.observability: d' and strata on a synthetic tile, cover, the reference-water rule, the label-free layer
writer and the resumable batch job."""
from __future__ import annotations

import numpy as np
import pytest

from helpers import freeze_from, manifest_row
from labels_fixtures import ctx_for, grid64, unified_arrays
from obsflood.config import ConfigError
from obsflood.io import read_jsonl
from obsflood.labels import observability as obsmod
from obsflood.labels.observability import (boxcar_db, derive_arrays, derive_params, derive_tile, reference_water,
                                           run_derive)
from obsflood.schema import (COVER_BUILT, COVER_CANOPY, COVER_OTHER, COVER_UNKNOWN, OBS_AMBIGUOUS, OBS_EXCLUDED,
                             OBS_HIDDEN, OBS_VISIBLE)
from obsflood.store import SealedAccessError, TileStore

H = W = 32


def synthetic_tile():
    """Dry -8 dB with archive mean -8 dB / std 1 dB; an open flood (-20 dB), a canopy flood (barely darker), an
    ambiguous patch, a layover strip and a short-archive band; one invalid post pixel."""
    vv = np.full((H, W), -8.0, np.float32)
    vv[4:13, 4:13] = -20.0              # open flood, visible
    vv[4:13, 18:27] = -8.5              # flood under canopy: SAR hardly darkens -> hidden
    vv[14:19, 14:19] = -9.5             # d' = 1.5: ambiguous
    vv[20:25, 4:13] = -20.0             # dark but in layover -> excluded
    vv[2, 30] = np.nan                  # invalid post
    unified = unified_arrays(H, W, post_vv=vv)
    unified["stats_depth"][12:, :] = 5  # fine rows 24..31: archive too short
    unified["meta"] = {"archive_res_m": 20}
    geom = np.zeros((H, W), np.uint8)
    geom[20:25, 4:13] = 1
    worldcover = np.full((H, W), 40, np.uint8)
    worldcover[4:13, 18:27] = 10
    worldcover[0, 0:3] = 50
    worldcover[31, 31] = 0
    return unified, {"geom": geom}, {"worldcover": worldcover}


def test_dprime_and_strata_on_a_synthetic_tile():
    unified, terrain, landcover = synthetic_tile()
    params = derive_params({})
    arrays, meta = derive_arrays(unified, terrain, landcover, params)
    d, obs, cover = arrays["dprime"].astype(np.float32), arrays["obs"], arrays["cover"]
    assert arrays["dprime"].shape == (2, H, W) and arrays["dprime"].dtype == np.float16
    assert abs(d[0, 8, 8] - 12.0) < 0.05 and obs[8, 8] == OBS_VISIBLE              # dark flood visible
    assert abs(d[0, 8, 22] - 0.5) < 0.05 and obs[8, 22] == OBS_HIDDEN             # canopy flood hidden
    assert cover[8, 22] == COVER_CANOPY
    assert abs(d[0, 16, 16] - 1.5) < 0.05 and obs[16, 16] == OBS_AMBIGUOUS
    assert obs[22, 8] == OBS_EXCLUDED and d[0, 22, 8] > 2.0                       # layover excluded though dark
    assert (obs[24:, :] == OBS_EXCLUDED).all()                                     # short archive excluded
    assert obs[2, 30] == OBS_EXCLUDED                                              # invalid post
    assert abs(d[0, 0, 20]) < 0.05 and obs[0, 20] == OBS_HIDDEN                    # normal dry ground
    assert abs(d[1, 8, 8] - 12.0) < 0.05                                           # VH d' stored too
    assert cover[0, 1] == COVER_BUILT and cover[31, 31] == COVER_UNKNOWN and cover[16, 16] == COVER_OTHER
    assert meta["label_free"] and meta["excluded_by"]["geom"] == 45 and meta["excluded_by"]["short_archive"] == 256
    assert abs(sum(meta["shares"].values()) - 1.0) < 1e-9
    # the stratum follows the configured polarisation
    vh = derive_params({"labels": {"dprime": {"polarisation": "VH"}}})
    assert derive_arrays(unified, terrain, landcover, vh)[0]["obs"][8, 8] == OBS_VISIBLE


def test_stats_are_upsampled_bilinearly_and_post_smoothed():
    vv = np.full((H, W), -8.0, np.float32)
    vv[10, 10] = -20.0                  # one dark pixel: a 5 x 5 boxcar dilutes it
    unified = unified_arrays(H, W, post_vv=vv)
    unified["meta"] = {"archive_res_m": 20}
    unified["stats"] = unified["stats"].astype(np.float32)
    unified["stats"][0, 0, :, 8:] = -10.0                                           # a mean step at fine column 16
    arrays, meta = derive_arrays(unified, {"geom": np.zeros((H, W), np.uint8)}, None, derive_params({}))
    d = arrays["dprime"].astype(np.float32)[0]
    single = -10 * np.log10((24 * 10 ** -0.8 + 10 ** -2.0) / 25)                     # boxcar in linear power
    assert abs(d[10, 10] - (-8.0 + single)) < 0.05 and d[10, 10] < 1.0
    assert abs(d[5, 15] - (-0.5)) < 0.05 and abs(d[5, 16] - (-1.5)) < 0.05           # half-way between 20 m pixels
    assert meta["cover_source"].startswith("missing") and (arrays["cover"] == COVER_UNKNOWN).all()
    # the chain's smoothed post (unified.post_smooth) is used as it is
    unified["post_smooth"] = unified["post"].copy()
    unified["meta"]["smoothing"] = {"post_smooth_px": 5, "archive_smooth_px": 3}
    again = derive_arrays(unified, {"geom": np.zeros((H, W), np.uint8)}, None, derive_params({}))
    assert again[0]["dprime"].astype(np.float32)[0, 10, 10] > 10.0
    assert again[1]["post_smoothing"] == "unified.post_smooth (5 px)"
    assert again[1]["reference_water"]["smoothing"] == "input chain (3 px)"
    with pytest.raises(ValueError):
        derive_arrays({**unified, "post_smooth": unified["post"][:, :4]}, {"geom": np.zeros((H, W), np.uint8)},
                      None, derive_params({}))


def test_reference_water_rule():
    frames = np.full((8, 2, 1, 4), np.nan, np.float32)
    frames[:, 0], frames[:, 1] = -8.0, -15.0
    frames[:4, :, 0, 0] = [-20.0, -28.0]          # water in 4 of 8 frames -> R = 1 (>= 0.5)
    frames[:2, :, 0, 1] = [-20.0, -28.0]          # 2 of 8 -> R = 0
    frames[:3, :, 0, 2] = np.nan                  # 5 valid frames < min_frames 6 -> unknown
    frames[:, :, 0, 3] = [-20.0, -18.0]           # VV dark but VH not -> no water
    params = derive_params({})
    assert reference_water(frames, params).tolist() == [[1, 0, 255, 0]]
    assert reference_water(frames[:0], params).tolist() == [[255, 255, 255, 255]]
    strict = derive_params({"labels": {"reference_water": {"fraction": 0.6}}})
    assert reference_water(frames, strict)[0, 0] == 0


def test_refwater_from_stored_frames_on_the_tile_grid():
    unified, terrain, landcover = synthetic_tile()
    archive = unified_arrays(H, W, mean_vv=-8.0)["archive"]
    from obsflood.store import dequantise_db, quantise_db
    db = dequantise_db(archive)
    db[:, 0, :2, :], db[:, 1, :2, :] = -20.0, -28.0    # coarse rows 0-1 are permanent water; the 3 x 3 boxcar
                                                       # keeps row 0 (its window: rows 0-1) and mixes row 1
    db[:5, :, :, 15] = np.nan                          # coarse column 15: 3 valid frames only
    unified["archive"] = quantise_db(db)
    arrays, meta = derive_arrays(unified, terrain, landcover, derive_params({}))
    ref = arrays["refwater"]
    assert ref.shape == (H, W) and ref[0, 5] == 1 and ref[1, 5] == 1 and ref[2, 5] == 0 and ref[20, 5] == 0
    assert ref[5, 31] == 255 and ref[5, 30] == 255
    assert meta["reference_water"]["frames"] == 8 and "boxcar 3" in meta["reference_water"]["smoothing"]


def test_boxcar_keeps_invalid_pixels_and_averages_linear_power():
    db = np.full((1, 5, 5), -10.0, np.float32)
    db[0, 2, 2] = np.nan
    out = boxcar_db(db, 3)
    assert np.isnan(out[0, 2, 2]) and np.allclose(out[0, 0, 0], -10.0, atol=1e-4)
    assert boxcar_db(db, 1) is not db


def test_params_are_validated():
    for bad in ({"labels": {"dprime": {"polarisation": "HH"}}}, {"labels": {"dprime": {"hidden": 3.0}}},
                {"labels": {"dprime": {"std_floor": 0}}}, {"labels": {"reference_water": {"fraction": 0}}}):
        with pytest.raises(ConfigError):
            derive_params(bad)
    unified, _, _ = synthetic_tile()
    with pytest.raises(ValueError):
        derive_arrays(unified, None, None, derive_params({}))                       # terrain required
    loose = derive_params({"labels": {"derive": {"require_terrain": False}}})
    arrays, meta = derive_arrays(unified, None, None, loose)
    assert arrays["obs"][22, 8] == OBS_VISIBLE and meta["geom_source"].startswith("missing")


def _corpus(tmp_path, tiles=("kurosiwo/a", "kurosiwo/b", "impactmesh/c", "kurosiwo/t")):
    rows = [manifest_row(t, event=f"{t.split('/')[0]}:{i}") for i, t in enumerate(tiles)]
    roles = {t: ("T1" if t.endswith("/t") else "DEV") for t in tiles}
    freeze = freeze_from(tmp_path, rows, roles)
    store = TileStore(tmp_path)
    unified, terrain, landcover = synthetic_tile()
    unified.pop("meta")
    grid = grid64(H).to_dict()
    for tile in tiles:
        store.write(tile, "native", {"post": unified["post"], "valid": unified["post_valid"]}, {"grid": grid})
        if tile != "impactmesh/c":                                    # c lacks the RTC chain
            store.write(tile, "unified", unified, {"archive_res_m": 20})
            store.write(tile, "terrain", terrain)
            store.write(tile, "landcover", landcover)
    return freeze, store


def test_derive_tile_writes_the_layer_without_any_label_access(tmp_path):
    freeze, store = _corpus(tmp_path)
    assert store.guard is None                                   # any label read would raise
    summary = derive_tile(store, "kurosiwo/a", {})
    out = store.read("kurosiwo/a", "derived")
    assert set(out) >= {"dprime", "obs", "cover", "refwater", "meta"} and out["meta"]["grid"]["width"] == W
    assert summary["shares"]["visible"] > 0 and out["obs"][8, 8] == OBS_VISIBLE
    with pytest.raises(FileNotFoundError):
        derive_tile(store, "impactmesh/c", {})
    with pytest.raises(SealedAccessError):
        store.read("kurosiwo/a", "labels")


def test_run_derive_is_resumable_and_records_failures(tmp_path, monkeypatch):
    freeze, store = _corpus(tmp_path)
    ctx = ctx_for(tmp_path, freeze)
    out = run_derive(ctx, "dev", workers=1)
    assert out == {**out, "derived": 2, "already": 0, "skipped": 1, "failed": 0}       # T1 tile not selected
    assert not store.has("kurosiwo/t", "derived") and store.has("kurosiwo/b", "derived")
    again = run_derive(ctx, "dev", workers=1)
    assert again["derived"] == 0 and again["already"] == 2
    real = obsmod.derive_arrays

    def broken(unified, *args, **kwargs):
        if np.asarray(unified["post"]).shape and broken.calls == 0:
            broken.calls += 1
            raise ValueError("synthetic failure")
        return real(unified, *args, **kwargs)
    broken.calls = 0
    monkeypatch.setattr(obsmod, "derive_arrays", broken)
    forced = run_derive(ctx, "dev", workers=1, force=True)
    assert forced["failed"] == 1 and forced["derived"] == 1
    errors = read_jsonl(tmp_path / "build" / "derive_errors.jsonl")
    assert len(errors) == 1 and "synthetic failure" in errors[0]["error"]
    with pytest.raises(ConfigError):
        run_derive(ctx, "everything")


def test_run_derive_with_worker_processes(tmp_path):
    freeze, store = _corpus(tmp_path)
    out = run_derive(ctx_for(tmp_path, freeze), "dev", workers=2)
    assert out["derived"] == 2 and out["failed"] == 0
    a = store.read("kurosiwo/a", "derived")["obs"]
    b = derive_arrays(*synthetic_tile(), derive_params({}))[0]["obs"]
    assert np.array_equal(a, b)
    again = run_derive(ctx_for(tmp_path, freeze), "dev", workers=1)      # the workers' input records match
    assert again["already"] == 2 and again["stale"] == 0 and again["derived"] == 0


def test_run_derive_follows_rewritten_inputs(tmp_path):
    """Regression: a tile with a 'derived' layer was skipped although its unified layer was rewritten since
    ('inputs fetch --force'), so d', obs and refwater kept describing the old post acquisition. The derived meta now
    records what it was computed from, and stale layers are derived again (also after a terrain or landcover
    rebuild, a parameter change, and for layers written before the record existed)."""
    freeze, store = _corpus(tmp_path)
    ctx = ctx_for(tmp_path, freeze)
    assert run_derive(ctx, "dev", workers=1)["derived"] == 2
    record = store.read("kurosiwo/a", "derived", keys=[])["meta"]["inputs"]
    assert set(record) == {"unified", "terrain", "landcover", "params"} and all(record.values())
    assert obsmod.staleness(store, "kurosiwo/a", derive_params({})) == ""
    # a forced refetch: the flood moved to another part of the tile
    vv = np.full((H, W), -8.0, np.float32)
    vv[18:28, 18:28] = -20.0
    store.write("kurosiwo/a", "unified", unified_arrays(H, W, post_vv=vv), {"archive_res_m": 20})
    assert obsmod.staleness(store, "kurosiwo/a", derive_params({})) == "unified changed"
    out = run_derive(ctx, "dev", workers=1)
    assert out == {**out, "derived": 1, "stale": 1, "already": 1, "failed": 0}
    stored = store.read("kurosiwo/a", "derived")
    assert stored["obs"][20, 20] == OBS_VISIBLE and stored["obs"][8, 8] == OBS_HIDDEN
    assert stored["meta"]["shares"] == derive_tile(store, "kurosiwo/a", {}, write=False)["shares"]
    assert run_derive(ctx, "dev", workers=1)["already"] == 2                    # current again: nothing to do
    # a terrain rebuild (the geometry mask decides the excluded stratum) and a new landcover layer
    terrain = {"geom": np.zeros((H, W), np.uint8)}
    store.write("kurosiwo/b", "terrain", terrain)
    assert obsmod.staleness(store, "kurosiwo/b", derive_params({})) == "terrain changed"
    assert run_derive(ctx, "dev", workers=1)["stale"] == 1
    store.write("kurosiwo/b", "landcover", {"worldcover": np.full((H, W), 10, np.uint8)})
    assert run_derive(ctx, "dev", workers=1)["stale"] == 1
    assert (store.read("kurosiwo/b", "derived")["cover"] == COVER_CANOPY).all()
    # changed derivation parameters make every layer stale
    ctx.cfg = {"labels": {"dprime": {"visible": 3.0}}}
    assert obsmod.staleness(store, "kurosiwo/a", derive_params(ctx.cfg)) == "parameters changed"
    assert run_derive(ctx, "dev", workers=1)["stale"] == 2
    # a layer written before the record existed is derived again once
    old = store.read("kurosiwo/a", "derived")
    meta = {k: v for k, v in old.pop("meta").items() if k not in ("inputs", "inputs_built")}
    store.write("kurosiwo/a", "derived", old, meta)
    assert obsmod.staleness(store, "kurosiwo/a", derive_params(ctx.cfg)) == "no input record"
    assert run_derive(ctx, "dev", workers=1)["stale"] == 1
    assert run_derive(ctx, "dev", workers=1)["stale"] == 0


def test_run_derive_never_names_measurement_seal_tiles(tmp_path, monkeypatch):
    """Regression: the fresh stage derives measurement-seal tiles (role DEV); a failure wrote the tile id and the
    traceback to build/derive_errors.jsonl and named it on the console. Now: role SEAL, the exception type only."""
    import logging

    from obsflood.io import write_json
    from obsflood.measure.seal import SCHEMA, digest
    from obsflood.store import MEASURE_SEAL_FILE
    freeze, store = _corpus(tmp_path)
    ctx = ctx_for(tmp_path, freeze)
    write_json(tmp_path / "access" / MEASURE_SEAL_FILE,
               {"schema": SCHEMA, "freeze_id": "x", "tiles": ["kurosiwo/b"], "codes": [], "clusters": [],
                "sha256": digest([], ["kurosiwo/b"])})

    def broken(store, tile, cfg, **kwargs):
        raise ValueError(f"{tile}: wrong archive grid")
    monkeypatch.setattr(obsmod, "derive_tile", broken)
    records: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    logger = logging.getLogger("obsflood")
    logger.addHandler(handler)
    try:
        out = run_derive(ctx, "dev", roles=("DEV",), tiles=["kurosiwo/a", "kurosiwo/b"], workers=1)
    finally:
        logger.removeHandler(handler)
    assert out["failed"] == 2
    text = "\n".join(records)
    assert "kurosiwo/b" not in text and "kurosiwo SEAL tile (failure 1 of this role): ValueError" in text
    errors = read_jsonl(tmp_path / "build" / "derive_errors.jsonl")
    assert "kurosiwo/b" not in str(errors)
    assert {e["tile"] for e in errors} == {"kurosiwo/a", ""}
    hidden = [e for e in errors if e["tile"] == ""][0]
    assert hidden["role"] == "SEAL" and hidden["error"] == "ValueError" and hidden["trace"] == ""


def test_run_derive_never_names_sealed_tiles(tmp_path, monkeypatch):
    """Failures of T1 / T2 / QUARANTINE tiles reach the console as dataset, role, a counter and the exception type
    only (the message may name the tile); the full record stays in build/derive_errors.jsonl."""
    import logging
    freeze, store = _corpus(tmp_path)
    ctx = ctx_for(tmp_path, freeze)

    def broken(store, tile, cfg, **kwargs):
        raise ValueError(f"{tile}: synthetic failure")
    monkeypatch.setattr(obsmod, "derive_tile", broken)
    records: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    logger = logging.getLogger("obsflood")
    logger.addHandler(handler)
    try:
        out = run_derive(ctx, "dev", roles=("DEV", "T1"), workers=1)
    finally:
        logger.removeHandler(handler)
    assert out["failed"] == 3
    text = "\n".join(records)
    assert "kurosiwo/t" not in text                                              # the T1 tile is never named
    assert "kurosiwo T1 tile (failure 1 of this role): ValueError" in text
    assert "kurosiwo/a: ValueError: kurosiwo/a: synthetic failure" in text       # DEV failures keep their detail
    errors = read_jsonl(tmp_path / "build" / "derive_errors.jsonl")
    assert {e["tile"] for e in errors} == {"kurosiwo/a", "kurosiwo/b", "kurosiwo/t"}
    assert obsmod.is_sealed_role("QUARANTINE") and obsmod.is_sealed_role("?") and not obsmod.is_sealed_role("DEV")
    assert obsmod.role_of(freeze, "t2/x") == "T2" and obsmod.role_of(freeze, "kurosiwo/t") == "T1"


def test_derive_failures_of_seal_tiles_name_no_tile_before_the_record(tmp_path, monkeypatch):
    """Regression: run_derive hid a tile only when a scope record listed it, so fresh (which works on the computed
    confirmation set while the seal stage has written no record) wrote a confirmation tile's id, message and trace to
    build/derive_errors.jsonl. The computed set, and the caller's own sealed set, are hidden now."""
    import logging

    import scope_fixtures as SF
    from obsflood.schema import dataset_of
    local, _ = SF.build_world(tmp_path)
    ctx = SF.world_ctx(local)
    computed, plain, extra = sorted(SF.CLUSTER_RULE)[0], "geoid/EMSR21-a_1", "kurosiwo/k31_0"

    def failing(tile):
        return {"tile": tile, "dataset": dataset_of(tile), "status": "error", "error_type": "BadZipFile",
                "error": f"BadZipFile: {tile}: File is not a zip file", "trace": f"Traceback ... {tile}"}
    monkeypatch.setattr(obsmod, "prerequisites", lambda store, tile, params: [])
    monkeypatch.setattr(obsmod, "_derive_unit", failing)
    monkeypatch.setattr(obsmod, "_set_state", lambda *a, **k: None)
    lines: list[str] = []

    class Lines(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())
    handler = Lines()
    logging.getLogger("obsflood").addHandler(handler)
    try:
        out = obsmod.run_derive(ctx, tiles=[computed, plain, extra], workers=1, force=True, sealed=[extra])
    finally:
        logging.getLogger("obsflood").removeHandler(handler)
    console = "\n".join(lines)
    assert out["failed"] == 3
    text = (tmp_path / "corpus" / "build" / "derive_errors.jsonl").read_text(encoding="utf-8")
    for hidden in (computed, extra):
        assert hidden not in text and hidden not in console
        assert hidden.split("/")[1].split("_")[0] not in text            # nor its EMSR code / key
    assert plain in text and f"{plain}: BadZipFile" in console
