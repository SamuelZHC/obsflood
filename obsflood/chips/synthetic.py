"""A synthetic world with known physics, written as chip sets (legacy/round6_8/docs/dev/R6_SPEC.md section 3).

It exists so that every stage of the pilot can run offline and so that tests can check that each analysis recovers
an effect that was put in on purpose:

    visible water     open land flooded: post VV/VH drop by ~10 dB against the archive (d' >= 2)
    weak water        flooded herbaceous wetland and shrub: a partial drop (1 <= d' < 2)
    hidden water      flooded tree cover and built-up land: no drop, a double-bounce brightening instead (d' <= -2)
    permanent water   dark in the archive and in the post image (d' ~ 0), JRC occurrence high
    event drift       a regional radiometric offset (archive and post alike) and wind roughening of open water
                      (post only): the global threshold of a trained model is off by a different amount in every
                      event (K1, line B)
    lag               the reference (optical) is acquired `lag_hours` before the SAR; the flood recedes with time, so a
                      longer lag leaves more reference water outside the SAR-visible tier (K2 lag strata)
    cloud             optical pixels under cloud are invalid
    second label      `label_alt` marks the optically visible water only (the S2-side label of C2S-MS)

Sets (each one a chip set of obsflood.chips.format):

    syn_dev      dataset synthetic_dev, splits train / val / test by event, water2, optical, archive, label_alt
    syn_target   dataset synthetic_target, split target, stronger drift, water2 (K1 and line B)
    syn_ref      dataset synthetic_ref, split reference, label_frac of optically visible water, lag, independent (K2)
    syn_kuro     dataset kurosiwo, splits train / validation / test, kuro3, SAR post + two pre (K0)
    syn_s11      dataset sen1floods11, splits train / valid / test / bolivia, water2, SAR post only (K0)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from . import format as fmt

TREE, SHRUB, GRASS, CROP, BUILT, BARE, WATER, WETLAND = 10, 20, 30, 40, 50, 60, 80, 90
# dry backscatter (dB) per cover: (VV, VH)
DRY_DB = {TREE: (-7.5, -13.5), SHRUB: (-9.0, -15.5), GRASS: (-10.5, -17.0), CROP: (-10.0, -16.5),
          BUILT: (-4.5, -11.0), BARE: (-13.0, -21.0), WATER: (-21.0, -28.0), WETLAND: (-11.5, -18.0)}
OPEN_WATER_DB = (-20.5, -27.5)
# what a flood does to the post backscatter of a cover: 'open' (dark), 'partial' (half-way), 'bright' (+dB)
FLOOD_RESPONSE = {TREE: ("bright", 2.5), SHRUB: ("partial", 0.45), GRASS: ("open", 1.0), CROP: ("open", 1.0),
                  BUILT: ("bright", 3.0), BARE: ("open", 1.0), WATER: ("open", 1.0), WETLAND: ("partial", 0.45)}
OPTICAL_HIDDEN = (TREE, BUILT)            # flood under these covers is not visible to an optical sensor
# reflectance (B02, B03, B04, B08, B11, B12) per cover and of open water
REFLECTANCE = {TREE: (0.03, 0.06, 0.04, 0.32, 0.16, 0.08), SHRUB: (0.05, 0.08, 0.08, 0.26, 0.22, 0.13),
               GRASS: (0.05, 0.09, 0.07, 0.30, 0.24, 0.14), CROP: (0.06, 0.10, 0.09, 0.28, 0.25, 0.15),
               BUILT: (0.12, 0.14, 0.16, 0.22, 0.25, 0.22), BARE: (0.12, 0.15, 0.19, 0.25, 0.32, 0.26),
               WETLAND: (0.04, 0.07, 0.06, 0.20, 0.12, 0.07)}
WATER_REFL = (0.06, 0.07, 0.05, 0.03, 0.015, 0.01)
SETS = ("syn_dev", "syn_target", "syn_ref", "syn_kuro", "syn_s11")


@dataclass(frozen=True)
class WorldSettings:
    size: int = 64                 # chip side (px, 10 m)
    chips_per_event: int = 4
    dev_events: int = 9            # split 5 train / 2 val / 2 test
    target_events: int = 8
    ref_events: int = 8
    bench_events: int = 6
    archive_frames: int = 12
    drift_db: float = 1.5          # sd of the event drift in syn_dev
    target_drift_db: float = 3.5   # sd of the event drift in syn_target
    speckle_looks: float = 4.0
    seed: int = 7
    dry_share: float = 0.0         # share of each event's chips with no flood and no permanent water (non-flood
                                   # scenes for false-alarm checks); 0 leaves the world exactly as before

    @classmethod
    def from_mapping(cls, raw: Mapping | None) -> "WorldSettings":
        raw = dict(raw or {})
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"synthetic: unknown settings {unknown} (known {sorted(known)})")
        out = cls(**raw)
        if out.size < 32:
            raise ValueError("synthetic: size must be at least 32 px (the U-Net minimum)")
        if min(out.chips_per_event, out.dev_events, out.target_events, out.ref_events, out.bench_events) < 1:
            raise ValueError("synthetic: every count must be positive")
        if out.dev_events < 3:
            raise ValueError("synthetic: dev_events must be at least 3 (train, val and test events)")
        if out.archive_frames < 9:
            raise ValueError("synthetic: archive_frames must be at least 9 (evidence.min_archive_frames)")
        if not 0.0 <= out.dry_share < 1.0:
            raise ValueError("synthetic: dry_share must lie in [0, 1)")
        return out


def _smooth(rng: np.random.Generator, size: int, scale: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    field = gaussian_filter(rng.standard_normal((size, size)), sigma=scale, mode="wrap")
    field -= field.mean()
    sd = field.std()
    return field / (sd if sd > 0 else 1.0)


def _speckle_db(rng: np.random.Generator, shape, looks: float) -> np.ndarray:
    gamma = rng.gamma(looks, 1.0 / looks, size=shape)
    return 10.0 * np.log10(np.maximum(gamma, 1e-6))


def _terrain(rng, size):
    dem = 3.0 * _smooth(rng, size, 9.0) + 0.3 * _smooth(rng, size, 3.0) + 100.0
    gy, gx = np.gradient(dem, 10.0)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    from scipy.ndimage import minimum_filter, uniform_filter
    drain = uniform_filter(minimum_filter(dem, size=max(9, size // 3), mode="nearest"), size=9, mode="nearest")
    hand = np.maximum(dem - drain, 0.0)
    return dem.astype(np.float32), slope.astype(np.float32), hand.astype(np.float32)


def _cover(rng, size, hand, urban_share: float, tree_share: float):
    a, b, c = _smooth(rng, size, 6.0), _smooth(rng, size, 5.0), _smooth(rng, size, 4.0)
    cover = np.full((size, size), CROP, np.uint8)
    cover[c > 0.4] = GRASS
    cover[(c < -0.9)] = SHRUB
    cover[a > np.quantile(a, 1.0 - tree_share)] = TREE
    cover[b > np.quantile(b, 1.0 - urban_share)] = BUILT
    cover[(hand < 1.5) & (c < -0.2) & (cover != BUILT)] = WETLAND
    perm = (hand < np.quantile(hand, 0.04)) & (cover != BUILT)
    cover[perm] = WATER
    cover[(c > 1.6) & (cover == CROP)] = BARE
    return cover


def _event(rng, kind: str, s: WorldSettings) -> dict:
    """Event-level settings. `offset` shifts the whole radiometry of the region (archive and post alike: d' is
    unaffected, absolute backscatter is not); `wind` roughens open water in the post image (water less dark: d' and
    absolute backscatter both move); `post_drift` is a small calibration offset of the post image only."""
    drift_sd = s.target_drift_db if kind == "target" else s.drift_db
    return {"offset": float(rng.normal(0.0, drift_sd)), "wind": float(rng.uniform(0.0, 1.6 * drift_sd)),
            "post_drift": float(rng.normal(0.0, 0.3)), "level_q": float(rng.uniform(0.15, 0.4)),
            "urban": float(rng.uniform(0.05, 0.25)), "tree": float(rng.uniform(0.1, 0.35)),
            "cloud": float(rng.uniform(0.0, 0.4)),
            "lag_hours": float(rng.choice([2.0, 6.0, 20.0, 40.0, 70.0])) if kind == "ref" else 0.0,
            "recede_m_per_day": float(rng.uniform(0.3, 0.9))}


def _chip(rng, ev: dict, s: WorldSettings, dry: bool = False) -> dict:
    """One chip. `dry`: no flood and no permanent water (open water becomes grass); every random draw is made as for
    a wet chip, so the draws of the other chips do not change."""
    n = s.size
    dem, slope, hand = _terrain(rng, n)
    cover = _cover(rng, n, hand, ev["urban"], ev["tree"])
    level = float(np.quantile(hand, ev["level_q"]))
    flood_ref = (hand <= level) & (slope < 8.0) & (cover != WATER)          # at the reference (optical) time
    receded = max(level - ev["recede_m_per_day"] * ev["lag_hours"] / 24.0, 0.0)
    flood_sar = (hand <= receded) & (slope < 8.0) & (cover != WATER)        # at the SAR time
    if dry:
        cover[cover == WATER] = GRASS
        flood_ref[:] = False
        flood_sar[:] = False
    perm = cover == WATER
    # archive: dry state, frame-to-frame variation and speckle
    k = s.archive_frames
    base = np.zeros((2, n, n), np.float32)
    for code, (vv, vh) in DRY_DB.items():
        base[0][cover == code], base[1][cover == code] = vv, vh
    texture = 1.2 * _smooth(rng, n, 2.0)
    base += texture[None] + ev["offset"]
    archive = np.stack([base + rng.normal(0, 0.6) + _speckle_db(rng, base.shape, 4 * s.speckle_looks)
                        for _ in range(k)]).astype(np.float32)                 # (K,2,H,W)
    mean, std = archive.mean(0), archive.std(0)
    # post: flood responses, event drift, speckle
    post = base.copy()
    for code, (mode, amount) in FLOOD_RESPONSE.items():
        m = flood_sar & (cover == code)
        for p in (0, 1):
            water_db = OPEN_WATER_DB[p] + ev["offset"] + ev["wind"]
            if mode == "open":
                post[p][m] = water_db
            elif mode == "partial":
                post[p][m] = base[p][m] + amount * (water_db - base[p][m])
            else:
                post[p][m] = base[p][m] + amount
    post += ev["post_drift"] + _speckle_db(rng, post.shape, s.speckle_looks)
    from ..evidence import boxcar_db, dprime
    smooth = np.stack([boxcar_db(post[p], 5) for p in (0, 1)])
    dp = np.stack([dprime(smooth[p], mean[p], std[p], 0.5) for p in (0, 1)])
    # optical at the reference time
    refl = np.zeros((6, n, n), np.float32)
    for code, values in REFLECTANCE.items():
        refl[:, cover == code] = np.asarray(values, np.float32)[:, None]
    visible_opt = (flood_ref & ~np.isin(cover, OPTICAL_HIDDEN)) | perm
    refl[:, visible_opt] = np.asarray(WATER_REFL, np.float32)[:, None]
    refl *= (1.0 + 0.05 * rng.standard_normal((6, n, n))).astype(np.float32)
    refl = np.clip(refl, 0.0, 1.0)
    cloud_field = _smooth(rng, n, 6.0)
    cloud = cloud_field > np.quantile(cloud_field, 1.0 - ev["cloud"]) if ev["cloud"] > 0.02 else np.zeros((n, n), bool)
    refl[:, cloud] = 0.45
    optical_valid = (~cloud).astype(np.uint8)
    # labels
    water_now = flood_sar | perm                                               # all water at the SAR time
    label = water_now.astype(np.uint8)
    label_alt = ((flood_sar & ~np.isin(cover, OPTICAL_HIDDEN)) | perm).astype(np.uint8)
    label_alt[cloud] = fmt.IGNORE
    from scipy.ndimage import gaussian_filter
    frac = np.clip(gaussian_filter(visible_opt.astype(np.float32), 0.7), 0.0, 1.0)
    jrc = np.where(perm, rng.integers(80, 101, size=(n, n)), np.where(flood_ref, rng.integers(0, 15, size=(n, n)), 0))
    geom = np.zeros((n, n), np.uint8)
    geom[slope > 6.0] = 1                                                   # steep patches: layover
    return {"post": post, "pre": archive[-1], "pre2": archive[-2], "dprime": dp, "arch_mean": mean,
            "depth": np.full((n, n), k, np.uint8), "optical": refl, "optical_valid": optical_valid, "hand": hand,
            "slope": slope, "dem": dem, "geom": geom, "worldcover": cover, "jrc": jrc.astype(np.uint8),
            "label": label, "label_alt": label_alt, "label_frac": frac, "flood_sar": flood_sar, "perm": perm}


def _arrays(c: dict, *, sar: tuple[str, ...], optical: bool, archive: bool, label: np.ndarray | None,
            label_alt: bool = False, frac: bool = False) -> dict:
    stack = {"post_vv": c["post"][0], "post_vh": c["post"][1], "pre_vv": c["pre"][0], "pre_vh": c["pre"][1],
             "pre2_vv": c["pre2"][0], "pre2_vh": c["pre2"][1]}
    out = {"sar": np.stack([stack[k] for k in sar]), "valid": np.isfinite(c["post"]).all(0).astype(np.uint8),
           "hand": c["hand"], "slope": c["slope"], "geom": c["geom"], "worldcover": c["worldcover"],
           "jrc": c["jrc"]}
    if archive:
        out.update({"dprime": c["dprime"], "arch_mean": c["arch_mean"], "archive_depth": c["depth"]})
    if optical:
        out.update({"optical": c["optical"], "optical_valid": c["optical_valid"]})
    if label is not None:
        out["label"] = label
    if label_alt:
        out["label_alt"] = c["label_alt"]
    if frac:
        out["label_frac"] = c["label_frac"]
    return out


def _kuro_label(c: dict) -> np.ndarray:
    out = np.zeros_like(c["label"])
    out[c["flood_sar"]] = 2
    out[c["perm"]] = 1
    return out


def build_world(root: str | Path, settings: Mapping | None = None, *, force: bool = False,
                sets: tuple[str, ...] = SETS) -> dict[str, Path]:
    """Write the synthetic chip sets under `root`; returns {set name: path}. Deterministic in the seed."""
    s = WorldSettings.from_mapping(settings)
    unknown = sorted(set(sets) - set(SETS))
    if unknown:
        raise ValueError(f"synthetic: unknown sets {unknown} (known {SETS})")
    out: dict[str, Path] = {}
    # dry_share 0 is left out of the recorded settings, so worlds built before it existed are reused unchanged
    stored = {k: v for k, v in s.__dict__.items() if not (k == "dry_share" and not v)}
    bands = list(fmt.OPTICAL_BANDS)
    common = {"optical_bands": bands, "label_source": "synthetic", "source": "synthetic", "post_time": "",
              "ref_time": ""}

    def write(name, dataset, events, kind, split_of, *, sar, optical, archive, scheme, label_fn, alt=False,
              frac=False, independent=False):
        if name not in sets:
            return
        existing = Path(root) / name
        if not force and fmt.is_done(existing):
            info = fmt.read_json(existing / "set.json")
            if info.get("settings", {}).get("settings") == stored:
                out[name] = existing                         # same settings: the set is reused
                return
        rng = np.random.default_rng([s.seed, SETS.index(name)])
        w = fmt.open_writer(root, name, "synthetic", {"settings": stored, "set": name}, force=True)
        n_dry = int(round(s.dry_share * s.chips_per_event))
        for e in range(events):
            ev = _event(rng, kind, s)
            event = f"{dataset}:E{e:02d}"
            for j in range(s.chips_per_event):
                c = _chip(rng, ev, s, dry=j >= s.chips_per_event - n_dry)
                meta = {**common, "dataset": dataset, "chip_id": fmt.safe_id(dataset, f"E{e:02d}", f"c{j}"),
                        "event": event, "cluster": event, "split": split_of(e), "sar_channels": list(sar),
                        "label_scheme": scheme, "lag_hours": ev["lag_hours"], "optical_lag_hours": ev["lag_hours"],
                        "independent": independent, "truth": {k: ev[k] for k in ("offset", "wind", "post_drift", "lag_hours")},
                        "grid": {"crs": "EPSG:32633", "transform": [10.0, 0.0, 500000.0 + 1e4 * e, 0.0, -10.0,
                                                                     4.6e6 - 1e3 * j], "width": s.size,
                                 "height": s.size}}
                if not optical:
                    meta.pop("optical_bands")
                w.add(_arrays(c, sar=sar, optical=optical, archive=archive, label=label_fn(c), label_alt=alt,
                              frac=frac), meta)
        w.notes.append("synthetic world: physics in obsflood/chips/synthetic.py")
        out[name] = w.close({"synthetic": True}).path

    n = s.dev_events
    n_val = max(1, n // 4)
    n_test = max(1, n // 4)

    def dev_split(e):
        return "train" if e < n - n_val - n_test else ("val" if e < n - n_test else "test")

    six = ("post_vv", "post_vh", "pre_vv", "pre_vh", "pre2_vv", "pre2_vh")
    write("syn_dev", "synthetic_dev", s.dev_events, "dev", dev_split, sar=six, optical=True, archive=True,
          scheme="water2", label_fn=lambda c: c["label"], alt=True)
    write("syn_target", "synthetic_target", s.target_events, "target", lambda e: "target", sar=six, optical=True,
          archive=True, scheme="water2", label_fn=lambda c: c["label"])
    write("syn_ref", "synthetic_ref", s.ref_events, "ref", lambda e: "reference", sar=six, optical=True,
          archive=True, scheme="water2", label_fn=lambda c: (c["label_frac"] >= 0.5).astype(np.uint8), frac=True,
          independent=True)
    b = s.bench_events
    write("syn_kuro", "kurosiwo", b, "dev",
          lambda e: "train" if e < b - 2 else ("validation" if e == b - 2 else "test"),
          sar=("post_vv", "post_vh", "pre_vv", "pre_vh", "pre2_vv", "pre2_vh"), optical=False, archive=False,
          scheme="kuro3", label_fn=_kuro_label)
    write("syn_s11", "sen1floods11", b + 1, "dev",
          lambda e: "train" if e < b - 2 else ("valid" if e == b - 2 else ("test" if e == b - 1 else "bolivia")),
          sar=("post_vv", "post_vh"), optical=True, archive=False, scheme="water2", label_fn=lambda c: c["label"])
    return out
