"""A tiny synthetic tile store for the data and train tests: a frozen manifest with one fold, and per tile the
native, unified (archive grid 2x coarser), terrain, landcover, derived and labels layers written directly.

Physics-like content: dry land -8 dB VV / -14 dB VH, open water -20 / -26 dB; a permanent lake (old water, in the
archive) in the top-left corner and a flood square (new water, dark only after the event) in the middle; a dry region
that brightens after the event (BRIGHT, +7 dB: d' <= -2, labelled dry); archive frames are the pre-event scene with
1 dB noise; d' = (archive mean - post) / max(archive std, 0.5). The terrain geom marks layover (GEOM_LAYOVER) and
shadow (GEOM_SHADOW) patches on dry land, where the derived obs is excluded (as labels/observability.py derives it);
WorldCover (LANDCOVER) is cropland with the lake as permanent water, a wetland strip, tree, built, grass, shrub and
bare patches and a nodata patch, and the derived cover follows it (labels.observability.cover_from_worldcover). The
manifest carries each dataset's label_source and the unified meta a post_offset_days per event (POST_OFFSET_DAYS:
same-pass, near and far label timing; impactmesh's timing comes from CEMS provenance, absent here)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from helpers import freeze_from, grid_dict, guarded_store, manifest_row
from obsflood.labels.observability import cover_from_worldcover
from obsflood.schema import (DRY, GEOM_LAYOVER, GEOM_SHADOW, NEW, OBS_AMBIGUOUS, OBS_EXCLUDED, OBS_HIDDEN,
                             OBS_VISIBLE, OLD, UNKNOWN, WATER)
from obsflood.store import quantise_db

DRY_DB, WATER_DB = (-8.0, -14.0), (-20.0, -26.0)
LAKE = (slice(2, 14), slice(2, 14))
FLOOD = (slice(24, 44), slice(20, 44))
BRIGHT = (slice(48, 58), slice(28, 52))   # dry land brighter after the event (labelled dry)
BRIGHT_DB = 7.0
LAYOVER = (slice(16, 22), slice(50, 58))  # terrain geom bits on dry land (obs excluded there)
SHADOW = (slice(24, 30), slice(50, 58))
# WorldCover classes: cropland (40) everywhere else; the lake is permanent water (80)
LANDCOVER = {90: (slice(16, 22), slice(2, 14)), 10: (slice(16, 22), slice(20, 34)), 50: (slice(16, 22), slice(36, 46)),
             30: (slice(46, 60), slice(2, 10)), 20: (slice(2, 10), slice(48, 56)), 60: (slice(2, 10), slice(40, 46)),
             0: (slice(58, 61), slice(40, 46))}
DATASETS_EVENTS = {                       # dataset -> events (2 tiles each)
    "kurosiwo": ["kurosiwo:1", "kurosiwo:2", "kurosiwo:3"],
    "impactmesh": ["impactmesh:EMSR1", "impactmesh:EMSR2"],
    "sen1floods11": ["sen1floods11:bol"],
}
FOLD = {"test": ["c_kurosiwo_3"], "cal": ["c_kurosiwo_2", "c_impactmesh_EMSR2"],
        "train": ["c_kurosiwo_1", "c_impactmesh_EMSR1", "c_sen1floods11_bol"]}
SOURCES = {"kurosiwo": "sar_expert", "impactmesh": "cems_mixed", "sen1floods11": "hand"}
# unified meta post_offset_days per event (label timing: |d| <= 1 same_pass, <= 3 near, else far)
POST_OFFSET_DAYS = {"kurosiwo:1": 0.0, "kurosiwo:2": 2.0, "kurosiwo:3": 0.0, "impactmesh:EMSR1": 0.0,
                    "impactmesh:EMSR2": 0.0, "sen1floods11:bol": 8.0}


def _cluster(event: str) -> str:
    return "c_" + event.replace(":", "_")


def scene(size: int, rng: np.random.Generator, *, flood: bool) -> np.ndarray:
    """(2, H, W) dB: dry land, the permanent lake and (after the event) the flood square, plus 0.5 dB noise."""
    out = np.empty((2, size, size), np.float32)
    for p in range(2):
        out[p] = DRY_DB[p]
        out[p][LAKE] = WATER_DB[p]
        if flood:
            out[p][FLOOD] = WATER_DB[p]
    return out + rng.normal(0.0, 0.5, out.shape).astype(np.float32)


def coarse(arr: np.ndarray) -> np.ndarray:
    """2 x 2 block mean onto the archive grid (h = ceil(H / 2))."""
    h, w = arr.shape[-2:]
    hh, ww = math.ceil(h / 2), math.ceil(w / 2)
    padded = np.full(arr.shape[:-2] + (hh * 2, ww * 2), np.nan, np.float32)
    padded[..., :h, :w] = arr
    blocks = padded.reshape(arr.shape[:-2] + (hh, 2, ww, 2))
    return np.nanmean(blocks, axis=(-3, -1)).astype(np.float32)


def worldcover(size: int) -> np.ndarray:
    """(H, W) uint8 ESA WorldCover classes of a fixture tile (module docstring)."""
    wc = np.full((size, size), 40, np.uint8)
    wc[LAKE] = 80
    for value, region in LANDCOVER.items():
        wc[region] = value
    return wc


def geom_bits(size: int) -> np.ndarray:
    """(H, W) uint8 layover / shadow bits of a fixture tile."""
    geom = np.zeros((size, size), np.uint8)
    geom[LAYOVER] = GEOM_LAYOVER
    geom[SHADOW] = GEOM_SHADOW
    return geom


def write_tile(store, tile: str, *, size: int, seed: int, asserts: str, source: str, frames: int = 4,
               layers=("native", "unified", "terrain", "landcover", "derived", "labels"),
               post_offset_days: float | None = None) -> None:
    rng = np.random.default_rng(seed)
    grid = grid_dict(size)
    post = scene(size, rng, flood=True)
    pre = scene(size, rng, flood=False)
    post[(slice(None),) + BRIGHT] += BRIGHT_DB                   # brightening after the event (no rng draw)
    post[:, -3:, :5] = np.nan                                    # a corner without post SAR
    if "native" in layers:
        valid = np.isfinite(post).all(0).astype(np.uint8)
        store.write(tile, "native", {"post": post.astype(np.float16), "pre": pre[None].astype(np.float16),
                                     "valid": valid}, {"grid": grid, "native_grid": grid})
    archive = np.stack([coarse(scene(size, rng, flood=False)) + rng.normal(0, 1.0, (2, math.ceil(size / 2),
                                                                                       math.ceil(size / 2)))
                        for _ in range(frames)]).astype(np.float32)
    mean, std = archive.mean(0), archive.std(0)
    stats = np.stack([mean, std, np.quantile(archive, 0.1, 0), np.median(archive, 0), np.quantile(archive, 0.9, 0)])
    if "unified" in layers:
        store.write(tile, "unified", {"post": post.astype(np.float16), "pre": pre.astype(np.float16),
                                      "post_valid": np.isfinite(post).all(0).astype(np.uint8),
                                      "archive": quantise_db(archive),
                                      "archive_days": np.arange(frames, 0, -1).astype(np.int16) * 12,
                                      "stats": stats.astype(np.float16),
                                      "stats_depth": np.full(mean.shape[-2:], frames, np.uint8)},
                    {"grid": grid, "archive_res_m": 20.0,
                     **({"post_offset_days": float(post_offset_days)} if post_offset_days is not None else {})})
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dem = 100.0 + 0.5 * yy + 0.2 * xx
    dem[FLOOD] -= 3.0                                            # the flood fills a valley
    if "terrain" in layers:
        dem_nan = dem.copy()
        dem_nan[0, :4] = np.nan                                  # a few DEM voids
        hand = np.clip(dem - dem.min(), 0, None)
        store.write(tile, "terrain", {"dem": dem_nan, "slope": np.full((size, size), 1.5, np.float16),
                                      "relief": np.full((size, size), 4.0, np.float16),
                                      "hand": hand.astype(np.float16), "geom": geom_bits(size)},
                    {"grid": grid})
    wc = worldcover(size)
    if "landcover" in layers:
        store.write(tile, "landcover", {"worldcover": wc}, {"grid": grid})
    up = np.repeat(np.repeat(np.stack([mean, std]), 2, -2), 2, -1)[..., :size, :size]
    dprime = (up[0] - post) / np.maximum(up[1], 0.5)
    obs = np.where(dprime[0] >= 2, OBS_VISIBLE, np.where(dprime[0] >= 1, OBS_AMBIGUOUS, OBS_HIDDEN)).astype(np.uint8)
    obs[~np.isfinite(dprime[0])] = OBS_EXCLUDED
    if "terrain" in layers:                                      # layover / shadow known: excluded
        obs[geom_bits(size) != 0] = OBS_EXCLUDED
    refwater = np.zeros((size, size), np.uint8)
    refwater[LAKE] = 1
    if "derived" in layers:
        cover = cover_from_worldcover(wc if "landcover" in layers else None, (size, size))
        store.write(tile, "derived", {"dprime": dprime.astype(np.float16), "obs": obs, "cover": cover,
                                      "refwater": refwater}, {"grid": grid})
    if "labels" in layers:
        label = np.full((size, size), DRY, np.uint8)
        if asserts == "DON":
            label[LAKE] = OLD
            label[FLOOD] = NEW
        else:
            label[LAKE] = WATER
            label[FLOOD] = WATER
        label[:2, :] = UNKNOWN
        store.write(tile, "labels", {"label": label}, {"asserts": asserts, "label_source": source})


def build_store(root: Path, *, size: int = 64, frames: int = 4, sealed: bool = True, skip: dict | None = None):
    """(freeze, store, tiles) of the synthetic corpus; `skip` = {tile: [layers not written]}."""
    rows, roles, clusters = [], {}, {}
    tiles = []
    for dataset, events in DATASETS_EVENTS.items():
        asserts = "DW" if dataset == "sen1floods11" else "DON"
        for event in events:
            for k in range(2):
                tile = f"{dataset}/{event.split(':')[1]}_{k}"
                rows.append(manifest_row(tile, event=event, asserts=asserts, label_source=SOURCES[dataset]))
                roles[tile] = "DEV"
                clusters[tile] = _cluster(event)
                tiles.append(tile)
    if sealed:
        rows.append(manifest_row("kurosiwo/sealed_0", event="kurosiwo:99", label_source=SOURCES["kurosiwo"]))
        roles["kurosiwo/sealed_0"] = "T1"
        clusters["kurosiwo/sealed_0"] = "c_sealed"
    split = {"params": {}, "folds": {"0": FOLD}, "lodo": {"kurosiwo": {"test": ["c_kurosiwo_1", "c_kurosiwo_2"],
                                                                      "cal": ["c_impactmesh_EMSR2"],
                                                                      "train": ["c_impactmesh_EMSR1",
                                                                                "c_sen1floods11_bol"]}},
             "loro": {}}
    freeze = freeze_from(root, rows, roles, clusters=clusters, split_json=split, pilot=set(tiles))
    store = guarded_store(root, freeze)
    skip = skip or {}
    for i, tile in enumerate(tiles):
        dataset = tile.split("/")[0]
        layers = [layer for layer in ("native", "unified", "terrain", "landcover", "derived", "labels")
                  if layer not in skip.get(tile, ())]
        write_tile(store, tile, size=size, seed=100 + i, asserts="DW" if dataset == "sen1floods11" else "DON",
                   source=SOURCES[dataset], frames=frames, layers=layers,
                   post_offset_days=POST_OFFSET_DAYS[freeze.manifest_by_id[tile]["event_id"]])
    return freeze, store, tiles


def local_paths(tmp_path: Path, corpus: Path) -> Path:
    path = tmp_path / "local_paths.yaml"
    path.write_text("paths:\n  obsflood:\n"
                    f"    corpus_root: {corpus}\n"
                    f"    runs_root: {tmp_path / 'runs'}\n"
                    f"    cache_root: {tmp_path / 'cache'}\n", encoding="utf-8")
    return path


# CPU-sized overrides of configs/data.yaml for training cells on this store: six training tiles in fold f0, so
# six crops per epoch (the round-1 'every training tile once'), a CAL pass after every epoch, tiny widths
TINY = ["runtime.device=cpu", "runtime.workers=0", "runtime.amp=false", "data.crop=32", "train.batch_size=2",
        "train.max_epochs=2", "train.samples_per_epoch=6", "train.cal_every=1", "train.min_epochs=1",
        "train.patience=5", "train.warmup_epochs=1", "data.normalize.max_tiles=50",
        "data.normalize.pixels_per_tile=512",
        "models.mit_b1.encoder=mit_tiny", "models.mit_b1.pretrained=false", "models.mit_b1.decoder_channels=16"]
