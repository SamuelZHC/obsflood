"""Archive background quantiles and standardised residuals (the round-4 AI branch,
legacy/round4/docs/R4_PILOT_ZH.md section 3.7; legacy/round4/docs/PLAN_A_METHODS_ZH.md section 5.2). Label-free.

Measurement domain: dB on the 20 m archive grid. The same fixed transform T_s (a box mean in linear power of size
SCALES[s] on the archive grid; size 1 = the stored frame) is applied to every archive frame and to the post
reference, so the residual compares like with like. The post reference R is the 10 m post degraded like the stored
frames: the block mean over the archive pixel in linear power, then the frames' boxcar (archive_smoothing of the
unified meta, 3 x 3 by default).

Layers (store LAYERS 'arq' and 'bgq'; written by the round-4 tool legacy/round4/tools/r4_ai.py bg-predict; q quantised
like the archive frames, store.quantise_db: uint8 codes over -30..5 dB, 255 = no data, about 0.3 MB per tile and layer):
  arq   the empirical quantiles q (len(SCALES), 3, 2, h, w) dB [q10, q50, q90] x [VV, VH] of the transformed
        frames (numpy's 'linear' quantiles over the frames valid at a pixel; NaN with fewer than MIN_FRAMES), and
        count (h, w) uint8 (valid frames)
  bgq   the learned quantiles of the post date (models/bgq.py) in the same layout, and count
Residual channels (data.inputs groups 'arres' from arq, 'bgres' from bgq; CHANNELS there), on the archive grid then
bilinear to the tile grid:
  r_s   = (q50_s - T_s(R)) / max((q90_s - q10_s) / Z_SPAN, RESIDUAL_FLOOR_DB)     s = 0, 1, 2, VV and VH
          (positive = darker than the background, as d')
  spread = log(max(q90_0 - q10_0, SPREAD_FLOOR_DB))                               VV and VH

History-only background of the mainline diagnostic E (docs/dev/MAINLINE_SPEC.md section 3.11; the second half of
this module): read_history (the archive with each frame's day of year, platform, relative orbit and orbit state from
the unified meta 'archive_passes'), the strictly older inputs of a target (history_inputs) and the evaluation
origins (origin_frames), the regimes by the valid history count n (zero / few / sufficient), the baselines
(median / MAD, empirical, season-matched), the regime switch (regime_product), the per-pixel scores (pinball terms,
interval score IS_0.2, exceedances), the censoring at the quantisation floor and the block mode of land cover.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

SCALES = (1, 3, 7)
QUANTILES = (0.1, 0.5, 0.9)
Z_SPAN = 2.0 * 1.2815516                     # z(0.9) - z(0.1): the 10-90 % span of a unit normal
RESIDUAL_FLOOR_DB = 0.25
SPREAD_FLOOR_DB = 0.1
MIN_FRAMES = 4
RESIDUAL_CLIP = 20.0
LAYER_KEYS = ("q", "count")


def scale_transform(db: np.ndarray, size: int) -> np.ndarray:
    """The fixed transform T: a size x size NaN-aware mean of (..., h, w) dB values in linear power (size 1: copy)."""
    from ..labels.observability import boxcar_db
    return np.asarray(db, np.float32).copy() if int(size) <= 1 else boxcar_db(db, int(size))


def frames_at_scales(frames: np.ndarray) -> np.ndarray:
    """(K, 2, h, w) dB -> (len(SCALES), K, 2, h, w)."""
    frames = np.asarray(frames, np.float32)
    return np.stack([scale_transform(frames, s) for s in SCALES])


def block_power(db: np.ndarray, factor: int, out_shape: Sequence[int]) -> np.ndarray:
    """(2, H, W) dB -> (2, h, w) linear power: the NaN-aware mean of each factor x factor block."""
    db = np.asarray(db, np.float64)
    h, w = int(out_shape[0]), int(out_shape[1])
    lin = np.where(np.isfinite(db), 10.0 ** (np.where(np.isfinite(db), db, 0.0) / 10.0), np.nan)
    pad = np.full(db.shape[:-2] + (h * factor, w * factor), np.nan)
    hh, ww = min(db.shape[-2], h * factor), min(db.shape[-1], w * factor)
    pad[..., :hh, :ww] = lin[..., :hh, :ww]
    blocks = pad.reshape(db.shape[:-2] + (h, factor, w, factor))
    ok = np.isfinite(blocks)
    num = np.where(ok, blocks, 0.0).sum(axis=(-3, -1))
    den = ok.sum(axis=(-3, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def post_reference(post: np.ndarray, factor: int, coarse: Sequence[int], archive_px: int = 3) -> np.ndarray:
    """(2, h, w) dB: the 10 m post degraded like the stored archive frames (module docstring)."""
    from ..inputs.s1rtc import boxcar_power, power_to_db
    power = block_power(post, max(1, int(factor)), coarse).astype(np.float32)
    if int(archive_px) > 1:
        power = boxcar_power(power, int(archive_px))
    return power_to_db(power)


def empirical_quantiles(frames_s: np.ndarray, min_frames: int = MIN_FRAMES) -> tuple[np.ndarray, np.ndarray]:
    """(S, K, 2, h, w) transformed frames -> q (S, 3, 2, h, w) float32 and count (h, w) of the frames valid in both
    polarisations at the base scale; NaN where fewer than min_frames."""
    frames_s = np.asarray(frames_s, np.float32)
    s, k = frames_s.shape[:2]
    h, w = frames_s.shape[-2:]
    out = np.full((s, len(QUANTILES), 2, h, w), np.nan, np.float32)
    if k == 0:
        return out, np.zeros((h, w), np.uint8)
    from .s1rtc import valid_quantiles
    both = np.isfinite(frames_s[0]).all(axis=1)                                 # (K, h, w)
    count = both.sum(0)
    for si in range(s):
        vals = np.where(both[:, None], frames_s[si], np.nan)                    # finite exactly where `both`
        for p in range(2):
            qs = valid_quantiles(vals[:, p], count, QUANTILES)                  # vectorised np.nanquantile
            for qi, q in enumerate(qs):
                out[si, qi, p] = np.where(count >= int(min_frames), q, np.nan)
    return out, np.clip(count, 0, 255).astype(np.uint8)


def residual_channels(q: np.ndarray, reference_s: np.ndarray) -> np.ndarray:
    """q (S, 3, 2, h, w), reference_s (S, 2, h, w) -> (2 S + 2, h, w): r_s VV, r_s VH for every scale, then the
    log spread VV, VH (module docstring); NaN where a quantile or the reference is missing."""
    q = np.asarray(q, np.float32)
    ref = np.asarray(reference_s, np.float32)
    parts = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for si in range(q.shape[0]):
            scale = np.maximum((q[si, 2] - q[si, 0]) / Z_SPAN, RESIDUAL_FLOOR_DB)
            r = np.clip((q[si, 1] - ref[si]) / scale, -RESIDUAL_CLIP, RESIDUAL_CLIP)
            parts.extend([r[0], r[1]])
        spread = np.log(np.maximum(q[0, 2] - q[0, 0], SPREAD_FLOOR_DB))
    parts.extend([spread[0], spread[1]])
    return np.stack(parts).astype(np.float32)


def pinball(q: np.ndarray, target: np.ndarray, taus: Sequence[float] = QUANTILES) -> float:
    """Mean pinball loss of quantiles q (3, ...) against target (...) over the finite pixels."""
    q = np.asarray(q, np.float64)
    t = np.asarray(target, np.float64)
    ok = np.isfinite(t) & np.isfinite(q).all(0)
    if not ok.any():
        return math.nan
    total = 0.0
    for i, tau in enumerate(taus):
        u = t[ok] - q[i][ok]
        total += float(np.mean(np.maximum(tau * u, (tau - 1) * u)))
    return total / len(taus)


def coverage(q: np.ndarray, target: np.ndarray) -> float:
    """Share of the finite target pixels inside [q10, q90]."""
    q = np.asarray(q, np.float64)
    t = np.asarray(target, np.float64)
    ok = np.isfinite(t) & np.isfinite(q[0]) & np.isfinite(q[2])
    if not ok.any():
        return math.nan
    return float(np.mean((t[ok] >= q[0][ok]) & (t[ok] <= q[2][ok])))


def read_frames(store, tile: str) -> dict | None:
    """The unified archive frames of a tile on the archive grid: {'frames' (K, 2, h, w) dB, 'days' (K,) days before
    the post, 'meta', 'factor' (archive px / tile px), 'archive_px' (the frames' boxcar)}; None without frames."""
    from ..data.inputs import archive_factor
    from ..labels.observability import archive_smoothing
    from ..store import dequantise_db
    if not store.has(tile, "unified"):
        return None
    from ..data.inputs import _read
    data = _read(store, tile, "unified", ("archive", "archive_days"), required=("archive",))
    archive = np.asarray(data.get("archive"))
    if archive.ndim != 4 or archive.shape[1] != 2 or archive.shape[0] == 0:
        return None
    frames = dequantise_db(archive).astype(np.float32)
    k = frames.shape[0]
    days = np.asarray(data.get("archive_days", np.full(k, -1)), np.int64).reshape(-1)
    if days.size != k:
        days = np.full(k, -1, np.int64)
    meta = data.get("meta") or {}
    factor = archive_factor(meta)
    return {"frames": frames, "days": days, "meta": meta, "factor": factor,
            "archive_px": archive_smoothing(meta) or 3}


def write_layer(store, tile: str, layer: str, q: np.ndarray, count: np.ndarray, meta: Mapping) -> None:
    if layer not in ("arq", "bgq"):
        raise ValueError(f"background layer must be arq or bgq, got {layer!r}")
    from ..store import quantise_db
    store.write(tile, layer, {"q": quantise_db(np.asarray(q, np.float32)), "count": np.asarray(count, np.uint8)},
                meta={**dict(meta), "q_encoding": "store.quantise_db"})


def residual_group(store, tile: str, shape: tuple[int, int], post: np.ndarray, *, layer: str,
                   tile_res: float | None = None) -> np.ndarray:
    """(8, H, W) the residual channels of a tile from its 'arq' or 'bgq' layer and its 10 m post (dB)."""
    from ..data.inputs import _float, _read, upsample_to
    from ..store import dequantise_db
    data = _read(store, tile, layer, ("q", "count"), required=("q",))
    raw = np.asarray(data["q"])
    q = dequantise_db(raw) if raw.dtype == np.uint8 else _float(raw)
    meta = data.get("meta") or {}
    if q.ndim != 5 or q.shape[:3] != (len(SCALES), len(QUANTILES), 2):
        raise ValueError(f"{tile}: {layer}.q must be ({len(SCALES)}, {len(QUANTILES)}, 2, h, w), got {q.shape}")
    coarse = tuple(q.shape[-2:])
    factor = meta.get("factor")
    try:
        factor = float(factor) if factor else None
    except (TypeError, ValueError):
        factor = None
    f = int(round(factor)) if factor else max(1, int(round(shape[0] / coarse[0])))
    ref = post_reference(post, f, coarse, int(meta.get("archive_px") or 3))
    ref_s = np.stack([scale_transform(ref, s) for s in SCALES])
    chans = residual_channels(q, ref_s)
    return upsample_to(chans, shape, factor=float(f)).astype(np.float32)


# ------------------------------------------------------------------ history-only background (mainline diagnostic E)
# docs/dev/MAINLINE_SPEC.md section 3.11. A target frame of a tile's archive is described by the frames strictly
# before its date only (their validity and true day gaps) and by covariates known at the target time; the history
# count n of a pixel (frames valid in both polarisations) decides its regime. Everything here is numpy and label-free;
# the learned model is models/bgq.HistoryBGQ, the stage obsflood/diag/background.py.
YEAR_DAYS = 365.25
Z90 = 1.2815516                              # z(0.9)
MAD_SCALE = 1.4826                           # MAD -> standard deviation of a normal
IS_ALPHA = 0.2                               # interval score of the central 80 % interval [q10, q90]
REGIMES = ("zero", "few", "sufficient")
REGIME_ZERO, REGIME_FEW, REGIME_SUFFICIENT = 0, 1, 2
BRIGHTNESS = ("<-20dB", "-20..-15dB", "-15..-10dB", ">=-10dB", "na")
BRIGHTNESS_EDGES = (-20.0, -15.0, -10.0)
BRIGHTNESS_NA = len(BRIGHTNESS) - 1
PLATFORMS = ("S1A", "S1B", "S1C", "other")
ORBIT_STATES = ("ascending", "descending", "unknown")
FEW_BASELINES = ("median_mad", "empirical")


def floor_db() -> float:
    """The lower end of the archive quantisation (store.ARCHIVE_DB_RANGE): stored values there are censored."""
    from ..store import ARCHIVE_DB_RANGE
    return float(ARCHIVE_DB_RANGE[0])


def censor_level(floor: float | None = None) -> float:
    """Values below this sit in the lowest quantisation code (the floor plus half a code step)."""
    from ..store import ARCHIVE_DB_RANGE
    lo, hi = ARCHIVE_DB_RANGE
    return (float(lo) if floor is None else float(floor)) + 0.5 * (hi - lo) / 254.0


def censored(target: np.ndarray, floor: float | None = None) -> np.ndarray:
    """True where a target value sits at the quantisation floor (store.ARCHIVE_DB_RANGE: the stored code 0; the
    true backscatter is at or below the floor)."""
    t = np.asarray(target, np.float64)
    with np.errstate(invalid="ignore"):
        return np.isfinite(t) & (t < censor_level(floor))


def valid_both(frames: np.ndarray) -> np.ndarray:
    """(K, 2, h, w) dB -> (K, h, w): the frame is valid at the pixel in both polarisations."""
    return np.isfinite(np.asarray(frames)).all(axis=1)


def history_count(frames: np.ndarray) -> np.ndarray:
    """(K, 2, h, w) -> (h, w) int: the valid history count n of every pixel."""
    frames = np.asarray(frames)
    if frames.shape[0] == 0:
        return np.zeros(frames.shape[-2:], np.int64)
    return valid_both(frames).sum(0).astype(np.int64)


def usable_history(frames: np.ndarray, days: np.ndarray) -> list[int]:
    """Indices of the frames with a valid pixel somewhere and a known date (days before the post >= 0)."""
    frames = np.asarray(frames)
    if frames.shape[0] == 0:
        return []
    has = valid_both(frames).reshape(frames.shape[0], -1).any(axis=1)
    days = np.asarray(days)
    return [i for i in range(frames.shape[0]) if has[i] and days[i] >= 0]


def history_inputs(days: np.ndarray, usable: Sequence[int], target: int) -> list[int]:
    """The usable frames strictly before the target's date (more days before the post), oldest first."""
    days = np.asarray(days)
    older = [int(i) for i in usable if int(i) != int(target) and days[i] > days[target]]
    return sorted(older, key=lambda i: (-int(days[i]), i))


def origin_frames(days: np.ndarray, usable: Sequence[int], count: int) -> list[int]:
    """The `count` latest usable frames that have at least one usable frame strictly before them, latest first:
    the evaluation origins of a tile."""
    days = np.asarray(days)
    order = sorted(usable, key=lambda i: (int(days[i]), i))
    out = [int(t) for t in order if history_inputs(days, usable, t)]
    return out[: max(0, int(count))]


def regimes(n: np.ndarray, min_frames: int) -> np.ndarray:
    """(h, w) uint8 REGIMES index: zero (n = 0), few (1 <= n < min_frames), sufficient (n >= min_frames)."""
    n = np.asarray(n)
    out = np.full(n.shape, REGIME_SUFFICIENT, np.uint8)
    out[n < int(min_frames)] = REGIME_FEW
    out[n <= 0] = REGIME_ZERO
    return out


def brightness_index(median_db: np.ndarray) -> np.ndarray:
    """BRIGHTNESS index of a history median (dB): < -20, -20..-15, -15..-10, >= -10; 'na' where NaN."""
    m = np.asarray(median_db, np.float64)
    idx = np.searchsorted(np.asarray(BRIGHTNESS_EDGES), np.where(np.isfinite(m), m, 0.0), side="right")
    return np.where(np.isfinite(m), idx, BRIGHTNESS_NA).astype(np.int64)


def _masked(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(values (K, 2, h, w) finite exactly where both polarisations are, both (K, h, w), count (h, w))."""
    frames = np.asarray(frames, np.float64)
    both = valid_both(frames)
    vals = np.where(both[:, None], frames, np.nan)
    return vals, both, both.sum(0)


def median_mad(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(median (2, h, w), MAD (2, h, w), n (h, w)) of the history frames valid in both polarisations (numpy's
    median: the 'linear' 0.5 quantile); NaN where n = 0."""
    from .s1rtc import valid_quantiles
    frames = np.asarray(frames, np.float64)
    h, w = frames.shape[-2:]
    med = np.full((2, h, w), np.nan)
    mad = np.full((2, h, w), np.nan)
    if frames.shape[0] == 0:
        return med, mad, np.zeros((h, w), np.int64)
    vals, _, count = _masked(frames)
    for p in range(2):
        m = valid_quantiles(vals[:, p], count, (0.5,))[0]
        dev = np.abs(vals[:, p] - m[None])                                     # NaN exactly where vals is
        d = valid_quantiles(dev, count, (0.5,))[0]
        med[p] = np.where(count > 0, m, np.nan)
        mad[p] = np.where(count > 0, d, np.nan)
    return med, mad, count.astype(np.int64)


def median_mad_quantiles(frames: np.ndarray) -> np.ndarray:
    """(3, 2, h, w) [q10, q50, q90]: q50 = median, q10 / q90 = median -/+ 1.2816 * 1.4826 * MAD; NaN where n = 0."""
    med, mad, _ = median_mad(frames)
    half = Z90 * MAD_SCALE * mad
    return np.stack([med - half, med, med + half]).astype(np.float32)


def empirical_history_quantiles(frames: np.ndarray) -> np.ndarray:
    """(3, 2, h, w): empirical_quantiles of the history at the base scale with no frame minimum (n >= 1)."""
    frames = np.asarray(frames, np.float32)
    q, _ = empirical_quantiles(frames[None], min_frames=1)
    return q[0]


def season_frames(gaps: np.ndarray, season_days: float) -> np.ndarray:
    """(k,) bool: frames dated within +- season_days of the target's day of year in an earlier year, i.e. whose gap
    to the target (days, > 0) lies within season_days of a whole number m >= 1 of years."""
    g = np.asarray(gaps, np.float64)
    m = np.round(g / YEAR_DAYS)
    with np.errstate(invalid="ignore"):
        return np.isfinite(g) & (m >= 1) & (np.abs(g - m * YEAR_DAYS) <= float(season_days))


def power_mean_db(frames: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(K, 2, h, w) dB, valid (K, h, w) -> (2, h, w): 10 log10 of the mean linear power of the valid frames."""
    frames = np.asarray(frames, np.float64)
    ok = np.asarray(valid, bool)[:, None] & np.isfinite(frames)
    lin = np.where(ok, 10.0 ** (np.where(ok, frames, 0.0) / 10.0), 0.0)
    den = ok.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, 10.0 * np.log10(lin.sum(0) / np.maximum(den, 1)), np.nan)


def season_matched_quantiles(frames: np.ndarray, gaps: np.ndarray, season_days: float,
                             mad: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(q (3, 2, h, w), available (h, w)): q50 = the linear-power mean (dB) of the season-matched history frames
    valid at the pixel (season_frames), q10 / q90 = q50 -/+ 1.2816 * 1.4826 * MAD of all history frames; NaN where
    no season-matched frame is valid (not available)."""
    frames = np.asarray(frames, np.float64)
    h, w = frames.shape[-2:]
    if mad is None:
        mad = median_mad(frames)[1]
    sel = season_frames(gaps, season_days)
    if frames.shape[0] == 0 or not sel.any():
        return np.full((3, 2, h, w), np.nan, np.float32), np.zeros((h, w), bool)
    both = valid_both(frames[sel])
    available = both.any(0)
    centre = power_mean_db(frames[sel], both)
    half = Z90 * MAD_SCALE * np.asarray(mad, np.float64)
    q = np.stack([centre - half, centre, centre + half])
    q = np.where(available[None, None] & np.isfinite(q), q, np.nan)
    return q.astype(np.float32), available & np.isfinite(q).all(axis=(0, 1))


def regime_product(model_q: np.ndarray, few_q: np.ndarray, n: np.ndarray, min_frames: int) -> dict:
    """The regime-switching background of one origin: the model where n >= min_frames, the finite-sample baseline
    `few_q` where 1 <= n < min_frames (flagged low_support: its tails are not claimed calibrated), NaN and the
    `unestimable` flag where n = 0. {'q' (3, 2, h, w), 'regime' (h, w) uint8, 'unestimable', 'low_support'}."""
    reg = regimes(n, min_frames)
    q = np.where((reg == REGIME_SUFFICIENT)[None, None], np.asarray(model_q, np.float32),
                 np.where((reg == REGIME_FEW)[None, None], np.asarray(few_q, np.float32), np.nan))
    return {"q": q.astype(np.float32), "regime": reg, "unestimable": reg == REGIME_ZERO,
            "low_support": reg == REGIME_FEW}


# ------------------------------------------------------------------ scores (per pixel)
def pinball_terms(q: np.ndarray, target: np.ndarray, taus: Sequence[float] = QUANTILES) -> np.ndarray:
    """(len(taus), ...) pinball loss rho_tau(y - q_tau) = max(tau (y - q), (tau - 1) (y - q)) per pixel."""
    q = np.asarray(q, np.float64)
    y = np.asarray(target, np.float64)
    u = y[None] - q
    tau = np.asarray(taus, np.float64).reshape((-1,) + (1,) * y.ndim)
    return np.maximum(tau * u, (tau - 1.0) * u)


def interval_score(lower: np.ndarray, upper: np.ndarray, target: np.ndarray, alpha: float = IS_ALPHA) -> np.ndarray:
    """IS_alpha = (u - l) + (2 / alpha) (l - y)+ + (2 / alpha) (y - u)+ per pixel (alpha 0.2: the factor 10)."""
    lo, up, y = (np.asarray(a, np.float64) for a in (lower, upper, target))
    k = 2.0 / float(alpha)
    return (up - lo) + k * np.maximum(lo - y, 0.0) + k * np.maximum(y - up, 0.0)


def exceedances(lower: np.ndarray, upper: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(below q10, above q90) per pixel (nominal 0.1 each for [q10, q90])."""
    lo, up, y = (np.asarray(a, np.float64) for a in (lower, upper, target))
    return y < lo, y > up


# ------------------------------------------------------------------ land cover and covariates
def mode_downsample(classes: np.ndarray, factor: int, shape: Sequence[int], n_classes: int,
                    unknown: int) -> np.ndarray:
    """(H, W) class indices -> `shape` (h, w): the most frequent known class of every factor x factor block (ties:
    the smaller index), `unknown` where a block holds no known class or lies outside the input."""
    classes = np.asarray(classes, np.int64)
    f = max(1, int(factor))
    h, w = int(shape[0]), int(shape[1])
    pad = np.full((h * f, w * f), int(unknown), np.int64)
    hh, ww = min(classes.shape[0], h * f), min(classes.shape[1], w * f)
    pad[:hh, :ww] = classes[:hh, :ww]
    blocks = pad.reshape(h, f, w, f).transpose(0, 2, 1, 3).reshape(h, w, f * f)
    counts = np.stack([(blocks == c).sum(-1) for c in range(int(n_classes))], -1)
    counts[..., int(unknown)] = 0
    best = counts.argmax(-1)
    return np.where(counts.max(-1) > 0, best, int(unknown)).astype(np.int64)


def platform_code(text) -> int:
    """PLATFORMS index of a platform name ('SENTINEL-1A', 's1b', ...); 'other' when unknown."""
    t = str(text or "").upper().replace("-", "").replace("_", "").replace(" ", "")
    for i, tail in enumerate(("1A", "1B", "1C")):
        if t.endswith(tail):
            return i
    return len(PLATFORMS) - 1


def orbit_state_code(text) -> int:
    t = str(text or "").lower()
    if t.startswith("asc"):
        return 0
    if t.startswith("desc"):
        return 1
    return len(ORBIT_STATES) - 1


def _date(text):
    from datetime import date
    try:
        return date.fromisoformat(str(text)[:10]) if text else None
    except ValueError:
        return None


def _post_pass_date(meta: Mapping, post_date: str | None):
    """(date, source) of the post acquisition: the actual post pass of the unified meta ('post_pass' date, the pass
    archive_days count from), else the meta's post_date, else `post_date`; both of the latter may be the manifest
    anchor, days away from the pass. (None, None) when none is readable."""
    record = meta.get("post_pass") if isinstance(meta.get("post_pass"), Mapping) else {}
    for value, source in ((record.get("date") or record.get("datetime"), "post_pass"),
                          (meta.get("post_date"), "meta post_date"), (post_date, "manifest post_date")):
        day = _date(value)
        if day is not None:
            return day, source
    return None, None


def _frame_dates(meta: Mapping, k: int) -> list:
    """The acquisition date of each of the k stored frames from the unified meta ('archive_passes' date, else
    'archive_dates'); None per frame (or all) when not recorded."""
    passes = meta.get("archive_passes")
    if isinstance(passes, list) and len(passes) == k:
        dates = [_date((p or {}).get("date") or (p or {}).get("datetime")) if isinstance(p, Mapping) else None
                 for p in passes]
        if any(d is not None for d in dates):
            return dates
    listed = meta.get("archive_dates")
    if isinstance(listed, list) and len(listed) == k:
        return [_date(d) for d in listed]
    return [None] * k


def read_history(store, tile: str, *, post_date: str | None = None, quantised: bool = False) -> dict | None:
    """A tile's unified archive with what is known about every frame: {'frames' (K, 2, h, w) dB NaN missing (or
    'codes', the stored uint8 store.quantise_db codes, with quantised=True), 'days' (K,) days before the post,
    'doy' (K,) day of year of each frame (NaN when its date is unknown), 'platform' (K,) PLATFORMS index, 'orbit'
    (K,) relative orbit (-1 unknown), 'state' (K,) ORBIT_STATES index, 'usable' frame indices, 'factor' (archive px /
    tile px), 'post_date' (the post acquisition date) and 'post_date_source', 'meta'}. Frame covariates come from the
    unified meta 'archive_passes' (one record per stored frame). A frame's day of year is that of its own
    acquisition date (archive_passes, else archive_dates); without one, the post date minus its archive_days, the
    post date being the actual post pass (meta 'post_pass', from which archive_days count), else the meta's
    post_date, else `post_date` (the manifest's; these two may be the manifest anchor, not the pass date). None
    without archive frames."""
    from datetime import timedelta

    from ..data.inputs import _read, archive_factor
    from ..store import dequantise_db, quantise_db
    if not store.has(tile, "unified"):
        return None
    data = _read(store, tile, "unified", ("archive", "archive_days"), required=("archive",))
    raw = np.asarray(data.get("archive"))
    if raw.ndim != 4 or raw.shape[1] != 2 or raw.shape[0] == 0:
        return None
    k = raw.shape[0]
    days = np.asarray(data.get("archive_days", np.full(k, -1)), np.int64).reshape(-1)
    if days.size != k:
        days = np.full(k, -1, np.int64)
    meta = data.get("meta") or {}
    post, post_source = _post_pass_date(meta, post_date)
    acquired = _frame_dates(meta, k)
    when = [a if a is not None else (post - timedelta(days=int(d)) if post is not None and d >= 0 else None)
            for a, d in zip(acquired, days)]
    doy = np.array([float(w.timetuple().tm_yday) if w is not None else np.nan for w in when], np.float64)
    passes = meta.get("archive_passes") if isinstance(meta.get("archive_passes"), list) else []
    if len(passes) == k:
        platform = np.array([platform_code((p or {}).get("platform")) for p in passes], np.int64)
        state = np.array([orbit_state_code((p or {}).get("orbit_state")) for p in passes], np.int64)
        orbit = []
        for p in passes:
            try:
                orbit.append(int((p or {}).get("relative_orbit")))
            except (TypeError, ValueError):
                orbit.append(-1)
        orbit = np.asarray(orbit, np.int64)
    else:
        platform = np.full(k, len(PLATFORMS) - 1, np.int64)
        state = np.full(k, len(ORBIT_STATES) - 1, np.int64)
        orbit = np.full(k, -1, np.int64)
    codes = raw if raw.dtype == np.uint8 else quantise_db(raw)
    frames = dequantise_db(codes) if raw.dtype == np.uint8 else raw.astype(np.float32)
    out = {"days": days, "doy": doy, "platform": platform, "orbit": orbit, "state": state, "meta": meta,
           "factor": archive_factor(meta), "usable": usable_history(frames, days),
           "post_date": post.isoformat() if post is not None else None, "post_date_source": post_source,
           "shape": tuple(raw.shape[-2:])}
    if quantised:
        out["codes"] = np.ascontiguousarray(codes)
    else:
        out["frames"] = frames
    return out


def history_frames(archive: Mapping, index: Sequence[int], window: tuple | None = None) -> np.ndarray:
    """(len(index), 2, h, w) float32 dB of the archive's frames (decoded from 'codes' when quantised), optionally
    cut to window (r0, r1, c0, c1)."""
    idx = [int(i) for i in index]
    quantised = "codes" in archive
    src = archive["codes"] if quantised else archive["frames"]
    sub = src[idx] if idx else src[:0]
    if window is not None:
        r0, r1, c0, c1 = window
        sub = sub[..., r0:r1, c0:c1]
    if quantised:
        from ..store import dequantise_db
        return dequantise_db(np.asarray(sub))
    return np.asarray(sub, np.float32)
