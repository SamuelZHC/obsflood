"""inputs.register: per-tile registration of the unified and placebo layers to the native SAR (label-free)."""
from __future__ import annotations

import numpy as np

from helpers import freeze_from, manifest_row
from labels_fixtures import ctx_for, grid64
from obsflood.inputs import register as R
from obsflood.qa.checks import phase_correlation
from obsflood.store import TileStore, quantise_db

SETTINGS = R.register_settings({})


def field(seed: int, size: int) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    noise = np.random.default_rng(seed).normal(size=(size, size))
    return (gaussian_filter(noise, 1.5, mode="wrap") * 12.0 - 12.0).astype(np.float64)


def fourier_shift(img: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """img moved by (dy, dx) px (periodic): out(y, x) = img(y - dy, x - dx)."""
    fy = np.fft.fftfreq(img.shape[0])[:, None]
    fx = np.fft.fftfreq(img.shape[1])[None, :]
    return np.real(np.fft.ifft2(np.fft.fft2(img) * np.exp(-2j * np.pi * (fy * dy + fx * dx))))


def write_tile(store: TileStore, tile: str, shift: tuple[float, float], *, vh_shift: tuple[float, float] | None = None,
               placebo_offset: tuple[float, float] | None = None, channels: list[int] | None = None,
               size: int = 96) -> np.ndarray:
    """native = truth; unified post = truth moved by `shift` (VH by vh_shift); 20 m arrays moved by half; a placebo
    archive moved by half the shift plus placebo_offset (20 m px)."""
    truth = field(1, size)
    coarse = field(2, size // 2)
    vh = vh_shift or shift
    unified_post = np.stack([fourier_shift(truth, *shift), fourier_shift(truth, *vh) - 7.0]).astype(np.float16)
    native_post = np.stack([truth, truth - 7.0]).astype(np.float16)
    half = fourier_shift(coarse, shift[0] / 2, shift[1] / 2)
    stats = np.zeros((5, 2, size // 2, size // 2), np.float32)
    stats[:, 0], stats[:, 1] = half, half - 7.0
    archive = np.stack([np.stack([half, half - 7.0])] * 4)
    grid = grid64(size)
    meta = {"grid": grid.to_dict()}
    if channels is not None:
        meta["valid_channels"] = channels
    store.write(tile, "native", {"post": native_post, "valid": np.ones((size, size), np.uint8)}, meta)
    store.write(tile, "unified", {"post": unified_post, "post_valid": np.ones((size, size), np.uint8),
                                  "post_smooth": unified_post.copy(), "pre": unified_post.copy(),
                                  "archive": quantise_db(archive), "archive_days": np.arange(4, dtype=np.int16),
                                  "stats": stats.astype(np.float16),
                                  "stats_depth": np.full((size // 2, size // 2), 4, np.uint8)},
                {"grid": grid.to_dict(), "post_match": "exact"})
    if placebo_offset is not None:
        p = fourier_shift(coarse, shift[0] / 2 + placebo_offset[0], shift[1] / 2 + placebo_offset[1])
        pstats = np.zeros((5, 2, size // 2, size // 2), np.float32)
        pstats[:, 0], pstats[:, 1] = p, p - 7.0
        store.write(tile, "placebo", {"archive": quantise_db(np.stack([np.stack([p, p - 7.0])] * 4)),
                                      "archive_days": np.arange(4, dtype=np.int16), "stats": pstats.astype(np.float16),
                                      "stats_depth": np.full((size // 2, size // 2), 4, np.uint8)},
                    {"grid": grid.to_dict(), "placebo": "wrong_orbit"})
    return coarse


def interior(a: np.ndarray, m: int = 8) -> np.ndarray:
    return np.asarray(a, np.float64)[m:-m, m:-m]


def test_a_shifted_tile_is_moved_onto_the_native_and_its_placebo_with_it(tmp_path):
    store = TileStore(tmp_path)
    coarse = write_tile(store, "kurosiwo/k1", (-1.2, -0.8), placebo_offset=(0.6, -0.4))
    out = R.register_tile(store, "kurosiwo/k1", SETTINGS)
    assert out["status"] == "shifted" and abs(out["dy"] + 1.2) < 0.15 and abs(out["dx"] + 0.8) < 0.15
    assert out["placebo"] == "own_offset"
    native = store.read("kurosiwo/k1", "native", ["post"])["post"].astype(np.float64)
    unified = store.read("kurosiwo/k1", "unified")
    for c in (0, 1):                                                   # both polarisations now on the native
        after = phase_correlation(interior(native[c]), interior(unified["post"][c]))
        assert abs(after["dy"]) < 0.2 and abs(after["dx"]) < 0.2
    stats = unified["stats"].astype(np.float64)
    moved = phase_correlation(interior(coarse, 4), interior(stats[0, 0], 4))          # 20 m arrays by half
    assert abs(moved["dy"]) < 0.15 and abs(moved["dx"]) < 0.15
    assert unified["post"].dtype == np.float16 and unified["archive"].dtype == np.uint8
    assert unified["stats_depth"].dtype == np.uint8
    assert unified["post_valid"][:2].sum() < unified["post_valid"][40:42].sum()                # moved in: invalid
    record = unified["meta"]["registration"]
    assert record["status"] == "shifted" and len(record["estimates_vv_vh"]) == 2
    assert unified["meta"]["post_match"] == "exact"                                   # the rest of the meta kept
    placebo = store.read("kurosiwo/k1", "placebo")
    p = phase_correlation(interior(coarse, 4), interior(placebo["stats"][0, 0].astype(np.float64), 4))
    assert abs(p["dy"]) < 0.2 and abs(p["dx"]) < 0.2 and placebo["meta"]["registration"]["status"] == "own_offset"
    again = R.register_tile(store, "kurosiwo/k1", SETTINGS)                           # registered: left as it is
    assert again["status"] == "already"
    forced = R.register_tile(store, "kurosiwo/k1", SETTINGS, force=True)             # measured against itself
    assert forced["status"] == "already" and np.array_equal(store.read("kurosiwo/k1", "unified", ["post"])["post"],
                                                            unified["post"], equal_nan=True)


def test_disagreeing_polarisations_single_channels_and_aligned_tiles_are_not_moved(tmp_path):
    store = TileStore(tmp_path)
    write_tile(store, "geoid/a", (-1.0, -1.0), vh_shift=(1.0, 1.0))
    before = store.read("geoid/a", "unified", ["post"])["post"].copy()
    assert R.register_tile(store, "geoid/a", SETTINGS)["status"] == "unreliable"
    after = store.read("geoid/a", "unified")
    assert np.array_equal(after["post"], before) and after["meta"]["registration"]["status"] == "unreliable"
    write_tile(store, "geoid/b", (-1.0, -1.0), channels=[0])
    assert R.register_tile(store, "geoid/b", SETTINGS)["status"] == "single_channel"
    write_tile(store, "impactmesh/c", (0.0, 0.0))
    before = store.read("impactmesh/c", "unified", ["post"])["post"].copy()
    assert R.register_tile(store, "impactmesh/c", SETTINGS)["status"] == "aligned"
    assert np.array_equal(store.read("impactmesh/c", "unified", ["post"])["post"], before)


def test_run_register_counts_per_dataset_and_reads_no_label(tmp_path, monkeypatch):
    tiles = {"kurosiwo/k1": "DEV", "impactmesh/c": "DEV", "sen1floods11/s": "COMPARE"}
    rows = [manifest_row(t, event=f"{t.split('/')[0]}:{i}") for i, t in enumerate(tiles)]
    freeze = freeze_from(tmp_path, rows, tiles, pilot=set(tiles))
    store = TileStore(tmp_path)
    write_tile(store, "kurosiwo/k1", (-1.2, -0.8))
    write_tile(store, "impactmesh/c", (0.0, 0.0))
    write_tile(store, "sen1floods11/s", (0.9, -1.1))
    monkeypatch.setattr(TileStore, "_guard", lambda self: (_ for _ in ()).throw(AssertionError("label read")))
    out = R.run_register(ctx_for(tmp_path, freeze, store=store), "pilot", workers=1)
    assert out["tiles"] == 3 and out["counts"] == {"shifted": 2, "aligned": 1} and out["failed"] == 0
    again = R.run_register(ctx_for(tmp_path, freeze, store=store), "pilot", workers=2)      # worker processes
    assert again["counts"] == {"already": 3}


def test_a_refused_tile_takes_its_scenes_shift(tmp_path):
    tiles = {f"kurosiwo/k{i}": "DEV" for i in range(5)}
    rows = [manifest_row(t, event="kurosiwo:one") for t in tiles]
    freeze = freeze_from(tmp_path, rows, tiles, pilot=set(tiles))
    store = TileStore(tmp_path)
    for i in range(4):                                               # four agreeing tiles of one scene
        write_tile(store, f"kurosiwo/k{i}", (-1.2 + 0.05 * i, -0.8))
    write_tile(store, "kurosiwo/k4", (-1.2, -0.8), vh_shift=(1.0, 1.0), placebo_offset=(0.0, 0.0))  # VH disagrees
    for t in tiles:                                                  # one RTC post pass for the scene
        unified = store.read(t, "unified")
        meta = unified.pop("meta")
        store.write(t, "unified", unified, {**meta, "post_pass": {"id": "S1A_ASC_001_x"}})
    out = R.run_register(ctx_for(tmp_path, freeze, store=store), "pilot", workers=1)
    assert out["counts"]["unreliable"] == 1 and out["final"] == {"shifted": 4, "scene_shift": 1}
    moved = store.read("kurosiwo/k4", "unified")
    record = moved["meta"]["registration"]
    assert record["status"] == "scene_shift" and record["scene_tiles"] == 4 and record["own"]["status"] == "unreliable"
    native = store.read("kurosiwo/k4", "native", ["post"])["post"].astype(np.float64)
    after = phase_correlation(interior(native[0]), interior(moved["post"][0]))      # VV now on the native
    assert abs(after["dy"]) < 0.2 and abs(after["dx"]) < 0.2
    placebo = store.read("kurosiwo/k4", "placebo")["meta"]["registration"]
    assert placebo["scene_shift"] == [round(record["dy"] / 2, 4), round(record["dx"] / 2, 4)]
    again = R.run_register(ctx_for(tmp_path, freeze, store=store), "pilot", workers=1)
    assert again["counts"] == {"already": 5} and again["final"] == out["final"]       # nothing moves twice


def test_a_large_agreeing_shift_is_left_to_the_rule_and_taken_when_it_allows_it(tmp_path):
    tiles = {f"geoid/g{i}": "DEV" for i in range(4)}
    rows = [manifest_row(t, event="geoid:one") for t in tiles]
    freeze = freeze_from(tmp_path, rows, tiles, pilot=set(tiles))
    store = TileStore(tmp_path)
    for i in range(3):
        write_tile(store, f"geoid/g{i}", (-1.2, -0.8))
    write_tile(store, "geoid/g3", (-6.0, 3.0), placebo_offset=(0.0, 0.0))      # both polarisations: 6.7 px
    for t in tiles:
        unified = store.read(t, "unified")
        meta = unified.pop("meta")
        store.write(t, "unified", unified, {**meta, "post_pass": {"id": "S1A_DES_002_y"}})
    narrow = ctx_for(tmp_path, freeze, store=store, cfg={"inputs": {"register": {"max_shift_px": 5}}})
    first = R.run_register(narrow, "pilot", workers=1)
    assert first["final"] == {"shifted": 3, "unreliable": 1}                     # not given the scene's 1.4 px
    wider = ctx_for(tmp_path, freeze, store=store)                               # the default bound: 16 px
    second = R.run_register(wider, "pilot", workers=1)                           # refused tiles are tried again
    assert second["counts"] == {"already": 3, "shifted": 1} and second["final"] == {"shifted": 4}
    record = store.read("geoid/g3", "unified", keys=[])["meta"]["registration"]
    assert abs(record["dy"] + 6.0) < 0.2 and abs(record["dx"] - 3.0) < 0.2
    assert record["previous"]["status"] == "unreliable"
    native = store.read("geoid/g3", "native", ["post"])["post"].astype(np.float64)
    after = phase_correlation(interior(native[0], 12), interior(store.read("geoid/g3", "unified")["post"][0], 12))
    assert abs(after["dy"]) < 0.25 and abs(after["dx"]) < 0.25
    assert store.read("geoid/g3", "placebo", keys=[])["meta"]["registration"]["further"]


def test_stored_estimates_without_values_count_as_unmeasured():
    record = {"status": "unmeasured", "estimates_vv_vh": [[None, None], [None, None]]}      # NaN after JSON
    assert R.refusal(record, SETTINGS) == "unmeasured" and R.measured(record) is None
    assert R.refusal({"status": "unreliable", "estimates_vv_vh": [[-6.0, 3.0], [-6.1, 3.1]]}, SETTINGS) == "large"
    assert R.refusal({"status": "unreliable", "estimates_vv_vh": [[-1.0, 0.0], [1.0, 0.0]]}, SETTINGS) == "disagree"
    assert R.refusal({"status": "shifted", "estimates_vv_vh": [[-1.0, 0.0], [-1.0, 0.0]]}, SETTINGS) == ""
