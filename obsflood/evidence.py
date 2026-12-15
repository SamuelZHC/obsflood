"""Sentinel-1 evidence on any grid (legacy/round6_8/docs/dev/R6_SPEC.md section 4): d', evidence tiers and the bright flag.

d' = (archive mean − post) / max(archive std, floor), per polarisation, in dB; positive means darker than usual.
Tiers (the round-5 ladder rungs 1–3 and 7, labels/evidence.py):

    visible   d'VV >= visible (2)
    weak      d'VH >= visible, or max(d'VV, d'VH) in [weak, visible)  (1 <= ... < 2)
    none      otherwise
    excluded  layover or shadow, a short archive, an invalid post pixel or an undefined d'

`bright` marks min(d'VV, d'VH) <= bright (−2): a brightening that open water does not cause but double bounce
under canopy or between buildings can. It is reported inside the tiers, never as a tier of its own.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np

VISIBLE, WEAK, NONE, EXCLUDED = 0, 1, 2, 3
TIERS = ("visible", "weak", "none", "excluded")
TIER_CODES = {name: i for i, name in enumerate(TIERS)}
# d' itself is computed by the builders (labels.dprime of configs/data.yaml: std floor 0.5, post smoothing 5 px);
# these settings decide the tiers only
DEFAULTS = {"visible": 2.0, "weak": 1.0, "bright": -2.0, "min_archive_frames": 9}


def settings(raw: Mapping | None = None) -> dict:
    out = dict(DEFAULTS)
    for key, value in (raw or {}).items():
        if key not in DEFAULTS:
            raise ValueError(f"evidence: unknown key {key!r} (known: {sorted(DEFAULTS)})")
        out[key] = value
    if not float(out["weak"]) < float(out["visible"]):
        raise ValueError("evidence: weak must be below visible")
    if float(out["bright"]) >= 0:
        raise ValueError("evidence: bright must be negative (a brightening threshold in units of d')")
    return out


def boxcar_db(db: np.ndarray, px: int) -> np.ndarray:
    """A px × px boxcar mean in linear power (NaN ignored), back in dB; px <= 1 returns a float32 copy."""
    db = np.asarray(db, dtype=np.float32)
    if px is None or int(px) <= 1:
        return db.copy()
    from scipy.ndimage import uniform_filter
    lin = np.where(np.isfinite(db), np.power(10.0, db / 10.0, dtype=np.float32), 0.0).astype(np.float32)
    ok = np.isfinite(db).astype(np.float32)
    size = int(px)
    s = uniform_filter(lin, size=size, mode="nearest")
    n = uniform_filter(ok, size=size, mode="nearest")
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(n > 1e-6, s / np.maximum(n, 1e-6), np.nan)
        out = 10.0 * np.log10(np.maximum(mean, 1e-10))
    out[~np.isfinite(db) | (n <= 1e-6)] = np.nan
    return out.astype(np.float32)


def dprime(post_db: np.ndarray, mean_db: np.ndarray, std_db: np.ndarray, floor: float = 0.5) -> np.ndarray:
    """(mean − post) / max(std, floor); NaN where any input is not finite."""
    post_db = np.asarray(post_db, dtype=np.float32)
    mean_db = np.asarray(mean_db, dtype=np.float32)
    std_db = np.asarray(std_db, dtype=np.float32)
    with np.errstate(invalid="ignore"):
        out = (mean_db - post_db) / np.maximum(std_db, np.float32(floor))
    out[~(np.isfinite(post_db) & np.isfinite(mean_db) & np.isfinite(std_db))] = np.nan
    return out.astype(np.float32)


def excluded_mask(dprime_vv: np.ndarray, dprime_vh: np.ndarray, *, valid: np.ndarray | None = None,
                  geom: np.ndarray | None = None, depth: np.ndarray | None = None,
                  min_archive_frames: int = 9) -> np.ndarray:
    """Pixels on which no Sentinel-1 evidence is defined."""
    ex = ~np.isfinite(np.asarray(dprime_vv)) | ~np.isfinite(np.asarray(dprime_vh))
    if valid is not None:
        ex |= np.asarray(valid) == 0
    if geom is not None:
        ex |= (np.asarray(geom).astype(np.uint8) & 3) != 0
    if depth is not None:
        ex |= np.asarray(depth) < int(min_archive_frames)
    return ex


def tiers(dprime_vv: np.ndarray, dprime_vh: np.ndarray, excluded: np.ndarray | None = None, *,
          visible: float = 2.0, weak: float = 1.0) -> np.ndarray:
    """uint8 tier codes (VISIBLE, WEAK, NONE, EXCLUDED)."""
    dvv = np.asarray(dprime_vv, dtype=np.float32)
    dvh = np.asarray(dprime_vh, dtype=np.float32)
    if dvv.shape != dvh.shape:
        raise ValueError(f"tiers: d' shapes differ {dvv.shape} vs {dvh.shape}")
    out = np.full(dvv.shape, NONE, dtype=np.uint8)
    with np.errstate(invalid="ignore"):
        hi = np.fmax(dvv, dvh)
        weak_mask = (dvh >= visible) | ((hi >= weak) & (hi < visible))
        out[weak_mask] = WEAK
        out[dvv >= visible] = VISIBLE
    ex = ~np.isfinite(dvv) | ~np.isfinite(dvh)
    if excluded is not None:
        ex = ex | np.asarray(excluded, dtype=bool)
    out[ex] = EXCLUDED
    return out


def bright_mask(dprime_vv: np.ndarray, dprime_vh: np.ndarray, bright: float = -2.0) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        lo = np.fmin(np.asarray(dprime_vv, dtype=np.float32), np.asarray(dprime_vh, dtype=np.float32))
        return np.isfinite(lo) & (lo <= bright)


def chip_tiers(arrays: Mapping[str, np.ndarray], cfg: Mapping | None = None) -> np.ndarray | None:
    """Tier codes of a chip (obsflood.chips arrays); None when the chip has no d'."""
    if "dprime" not in arrays:
        return None
    s = settings(cfg)
    dp = np.asarray(arrays["dprime"], dtype=np.float32)
    ex = excluded_mask(dp[0], dp[1], valid=arrays.get("valid"), geom=arrays.get("geom"),
                       depth=arrays.get("archive_depth"), min_archive_frames=int(s["min_archive_frames"]))
    return tiers(dp[0], dp[1], ex, visible=float(s["visible"]), weak=float(s["weak"]))
