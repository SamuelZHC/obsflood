"""The round-3 evidence definitions (registered in R3.0, legacy/round4/docs/ROUND3_REGISTRATION_ZH.md section 2),
shared by the stage-0 tools (legacy/round4/tools/stage0_lib.py) and stage 1 (the 'evidence' store layer, its input
groups and losses).

Evidence ladder, per pixel, label-free, first match (edges (a, b) = (1, 2), the round-2 change edges):
  1   VV darkens            VV d' >= b
  2   only VH darkens       VH d' >= b
  3   weak SAR change       a <= VV d' < b or a <= VH d' < b
  4   only optical          event-time S2 clear-sky (SCL 4-7) and MNDWI > 0
  5   only a later pass     post2 (ImpactMesh's second post pass) is water, or its VV is >= 3 dB darker than the post
  7   excluded              obs excluded (layover / shadow, short archive, d' undefined)
  6a / 6b / 6c              no evidence: cloud / clear and optically dry / no optical
SAR rungs use only non-excluded pixels with a finite d' in that polarisation.

Three tiers of the claims (R3.1 section 3): visible (rung 1), weak (rungs 2 and 3), none (rungs 4-6), excluded (7).

Three-state reference water R3 (perm / unc / no / na): perm = R = 1 (unless false: R = 1, JRC never water and
WorldCover neither water nor wetland), or JRC >= 90 %, or WorldCover permanent water (80); unc = not perm and
(25 <= JRC < 90, WorldCover wetland (90) or archive water share >= 0.25); no = the rest where R is known (or false);
na = R unknown and no evidence.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

RUNGS = ("1", "2", "3", "4", "5", "6a", "6b", "6c", "7")
RUNG_NAMES = {"1": "VV darkens", "2": "only VH darkens", "3": "weak SAR change", "4": "only optical",
              "5": "only a later pass", "6a": "no evidence: cloud", "6b": "no evidence: clear dry",
              "6c": "no evidence: no optical", "7": "excluded"}
RUNG_GROUPS = {"1": ("1",), "2": ("2",), "3": ("3",), "2+3": ("2", "3"), "4": ("4",), "5": ("5",),
               "4+5": ("4", "5"), "6": ("6a", "6b", "6c"), "7": ("7",), "6+7": ("6a", "6b", "6c", "7")}
TIERS = ("visible", "weak", "none", "excluded")
TIER_OF_RUNG = {"1": "visible", "2": "weak", "3": "weak", "4": "none", "5": "none", "6a": "none", "6b": "none",
                "6c": "none", "7": "excluded"}
BASE_EDGES = (1.0, 2.0)
R3 = ("perm", "unc", "no", "na")
# code orders of the archived exploration audit (legacy/round4/tools/explore_audit.OPT and .POST2)
OPT = ("water", "dry", "cloud", "na")               # event-time optical codes
POST2 = ("water", "darker", "none", "na")           # post2 codes
OPT_WATER, OPT_DRY, OPT_CLOUD, OPT_NA = 0, 1, 2, 3
POST2_WATER, POST2_DARKER = 0, 1
POST2_DARKER_DB = 3.0
WATER_SHARE_UNC = 0.25
NODATA = 255


# ------------------------------------------------------------------ the ladder
def rung_codes(dvv: np.ndarray, ok_vv: np.ndarray, dvh: np.ndarray, ok_vh: np.ndarray, opt: np.ndarray,
               post2: np.ndarray, excluded: np.ndarray, edges: Sequence[float] = BASE_EDGES) -> np.ndarray:
    """Index into RUNGS of every pixel (module docstring). opt / post2 hold OPT / POST2 codes."""
    a, b = float(edges[0]), float(edges[1])
    if not 0 < a < b:
        raise ValueError(f"change edges must satisfy 0 < a < b, got {edges}")
    excluded = np.asarray(excluded, bool)
    vv_ok = np.asarray(ok_vv, bool) & ~excluded & np.isfinite(dvv)
    vh_ok = np.asarray(ok_vh, bool) & ~excluded & np.isfinite(dvh)
    with np.errstate(invalid="ignore"):
        r1 = vv_ok & (dvv >= b)
        r2 = ~r1 & vh_ok & (dvh >= b)
        weak = (vv_ok & (dvv >= a) & (dvv < b)) | (vh_ok & (dvh >= a) & (dvh < b))
    out = np.full(np.shape(excluded), RUNGS.index("6c"), np.int64)
    taken = r1 | r2
    r3 = ~taken & weak
    taken |= r3
    opt = np.asarray(opt)
    r4 = ~taken & (opt == OPT_WATER)
    taken |= r4
    r5 = ~taken & np.isin(np.asarray(post2), (POST2_WATER, POST2_DARKER))
    taken |= r5
    r7 = ~taken & excluded
    taken |= r7
    out[~taken & (opt == OPT_CLOUD)] = RUNGS.index("6a")
    out[~taken & (opt == OPT_DRY)] = RUNGS.index("6b")
    for mask, name in ((r1, "1"), (r2, "2"), (r3, "3"), (r4, "4"), (r5, "5"), (r7, "7")):
        out[mask] = RUNGS.index(name)
    return out


def tier_codes(rungs: np.ndarray) -> np.ndarray:
    """Index into TIERS of every rung code (rungs outside RUNGS, e.g. NODATA, give len(TIERS))."""
    lut = np.full(256, len(TIERS), np.int64)
    for i, name in enumerate(RUNGS):
        lut[i] = TIERS.index(TIER_OF_RUNG[name])
    return lut[np.clip(np.asarray(rungs).astype(np.int64), 0, 255)]


def opt_codes(mndwi: np.ndarray | None, clear: np.ndarray | None, shape) -> np.ndarray:
    """OPT codes from an event-time MNDWI and its clear-sky mask (1 clear; anything else cloud); na without S2."""
    out = np.full(shape, OPT_NA, np.int64)
    if mndwi is None or clear is None:
        return out
    c = np.asarray(clear) == 1
    m = np.asarray(mndwi, np.float32)
    out[np.asarray(clear) == 0] = OPT_CLOUD
    with np.errstate(invalid="ignore"):
        out[c & np.isfinite(m) & (m > 0)] = OPT_WATER
        out[c & np.isfinite(m) & (m <= 0)] = OPT_DRY
    return out


def post2_codes(post2_smoothed: np.ndarray | None, post_smoothed: np.ndarray, vv_db: float, vh_db: float,
                shape) -> np.ndarray:
    """POST2 codes: water where both smoothed post2 polarisations lie below the reference-water thresholds, darker
    where its VV is at least POST2_DARKER_DB below the smoothed post, none elsewhere it is valid, na without it."""
    out = np.full(shape, POST2.index("na"), np.int64)
    if post2_smoothed is None:
        return out
    p2 = np.asarray(post2_smoothed, np.float32)
    if p2.shape != (2,) + tuple(shape):
        return out
    ok2 = np.isfinite(p2).all(0)
    with np.errstate(invalid="ignore"):
        water = ok2 & (p2[0] < vv_db) & (p2[1] < vh_db)
        darker = ok2 & ~water & (p2[0] <= np.asarray(post_smoothed, np.float32)[0] - POST2_DARKER_DB)
    out[ok2] = POST2.index("none")
    out[darker] = POST2.index("darker")
    out[water] = POST2.index("water")
    return out


# ------------------------------------------------------------------ three-state reference water
def water_share(frames: np.ndarray | None, vv_db: float, vh_db: float, min_frames: int, shape) -> np.ndarray:
    """Share of the valid archive frames (K, 2, H, W dB) below both reference-water thresholds; NaN with fewer than
    min_frames valid frames or without frames."""
    if frames is None or np.asarray(frames).shape[0] == 0:
        return np.full(shape, np.nan, np.float32)
    fr = np.asarray(frames, np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        both = np.isfinite(fr).all(1)
        water = both & (fr[:, 0] < vv_db) & (fr[:, 1] < vh_db)
        n_valid = both.sum(0)
        return np.where(n_valid >= min_frames, water.sum(0) / np.maximum(n_valid, 1), np.nan).astype(np.float32)


def r3_codes(refwater: np.ndarray, occurrence: np.ndarray, worldcover: np.ndarray | None,
             share: np.ndarray) -> np.ndarray:
    """Index into R3 (module docstring); occurrence in percent with NaN unknown, worldcover None when absent."""
    ref = np.asarray(refwater)
    occ = np.asarray(occurrence, np.float64)
    share = np.asarray(share, np.float64)
    wc = np.full(ref.shape, -1, np.int64) if worldcover is None else np.asarray(worldcover).astype(np.int64)
    known_occ = np.isfinite(occ)
    with np.errstate(invalid="ignore"):
        false_r = (ref == 1) & known_occ & (occ == 0) & (wc >= 0) & ~np.isin(wc, (80, 90))
        perm = ((ref == 1) & ~false_r) | (known_occ & (occ >= 90)) | (wc == 80)
        unc = ~perm & ((known_occ & (occ >= 25) & (occ < 90)) | (wc == 90) |
                       (np.isfinite(share) & (share >= WATER_SHARE_UNC)))
    out = np.full(ref.shape, R3.index("na"), np.int64)
    out[~perm & ~unc & ((ref == 0) | false_r)] = R3.index("no")
    out[unc] = R3.index("unc")
    out[perm] = R3.index("perm")
    return out
