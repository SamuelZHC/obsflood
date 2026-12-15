"""Corpus quality checks ('qa run') and the G0 gate.

Per tile (roles DEV, COMPARE, XSENSOR within the scope):
  layers        which of native, unified, terrain, landcover, derived, cems, labels exist
  valid         native and unified post validity shares (flag below qa.min_valid_fraction); the native share over
                the channels its reader filled (meta valid_channels, e.g. GF-FloodNet's single DN channel)
  co-registration  phase correlation (numpy FFT; 3 x 3 pre-smoothing; the masked normalised form when either
                image has invalid pixels; sub-pixel peak) between the native and the unified post VV dB -> (dy, dx)
                px of unified relative to native; flagged when the shift exceeds qa.coregistration_max_px (a native
                SAR not in dB, meta sar_units, enters as 10 log10 of its values; a single-channel one by its channel)
  archive       median stats_depth of the unified archive (frames behind the per-pixel statistics), stored frames
  duplicates    sha256 of the native post rounded to 0.1 dB: tiles with identical inputs (duplicate_of)
  labels        DEV tiles only, through the label guard: known share and class shares (D, O, N, W, U)
  d'            VV d' quantiles over non-excluded pixels, obs, cover and reference-water shares; per-dataset d'
                histograms (qa/dprime_hist.csv, figure through obsflood.reports.figures when available)
Reader cross-check (qa.reader_check_tiles DEV tiles per dataset; only when paths.obsflood.old_prepared_root names an
  existing copy of the old TRACE-Flood prepared trees, otherwise skipped with a note: nothing is looked up by default):
  the post SAR array 'S' of old samples/<id>.npz (only that key is loaded: never a label array, never index.csv,
  events.csv or label_codes.csv) against the new native layer (old S warped onto the tile grid exactly as the build
  warps the reader output when the grids differ) -> max / p99 / mean absolute dB difference. Kuro Siwo ids are the
  native ids (k00000...); GEOID held-out sub-tiles keep the old <tile>_r<i>c<j> ids. Only DEV tiles are opened.
G0 gate (qa/g0.json): coverage >= qa.g0.min_coverage of the scope's DEV tiles with native + unified + terrain +
  derived; co-registration flagged <= qa.g0.max_coregistration_flagged of the measured tiles; >= qa.g0.min_archive_share
  of the tiles with a unified layer have an archive of >= qa.g0.archive_frames frames; the label access log holds no
  T1 entry. Outputs: qa/qa_tiles.csv, qa/qa_summary.json, qa/g0.json, qa/reader_check.csv, qa/dprime_hist.csv.
"""
from __future__ import annotations

import hashlib
import math
import re
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..config import ConfigError, get
from ..console import banner, get_logger, human_time, log_table, progress, stage
from ..geo import Grid
from ..io import append_jsonl, load_npz, now_iso, read_jsonl, write_csv, write_json
from ..native import raise_if_environment
from ..schema import (COVER_NAMES, DRY, LABEL_NAMES, LABEL_READABLE_ROLES, NEW, OBS_EXCLUDED, OBS_NAMES, OLD, ROLES,
                      UNKNOWN, WATER, dataset_of)
from ..store import SealedAccessError, TileStore

log = get_logger("qa")
QA_ROLES = LABEL_READABLE_ROLES                      # DEV, COMPARE, XSENSOR (T1 and QUARANTINE never)
LAYER_FLAGS = ("native", "unified", "terrain", "landcover", "derived", "cems", "labels")
G0_LAYERS = ("native", "unified", "terrain", "derived")
MIN_COREG_PX = 1024
DPRIME_EDGES = np.round(np.arange(-10.0, 20.0001, 0.25), 6)
OLD_TREES = {"kurosiwo": "kurosiwo", "geoid": "geoid_flood"}      # ObsFlood dataset -> old prepared tree
OLD_ID_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")
G0_DEFAULTS = {"min_coverage": 0.9, "max_coregistration_flagged": 0.05, "archive_frames": 12,
               "min_archive_share": 0.8}
TILE_COLUMNS = (
    "tile", "dataset", "role", "status", "error", *[f"has_{k}" for k in LAYER_FLAGS], "native_valid",
    "unified_valid", "valid_flag", "coreg_dy", "coreg_dx", "coreg_shift", "coreg_peak", "coreg_px", "coreg_method",
    "coreg_flag",
    "archive_depth", "archive_frames", "post_sha", "duplicate_of", "label_known",
    *[f"label_{LABEL_NAMES[c]}" for c in (DRY, OLD, NEW, WATER, UNKNOWN)], "dprime_q10", "dprime_q50", "dprime_q90",
    *[f"obs_{OBS_NAMES[k]}" for k in sorted(OBS_NAMES)], *[f"cover_{COVER_NAMES[k]}" for k in sorted(COVER_NAMES)],
    "refwater_share")
READER_COLUMNS = ("tile", "dataset", "old_tree", "old_id", "status", "compared_px", "max_abs_db", "p99_abs_db",
                  "mean_abs_db", "warp", "note")


# ------------------------------------------------------------------ settings
def qa_settings(cfg: Mapping | None) -> dict:
    """qa.* with defaults, validated."""
    cfg = cfg or {}
    out = {"coregistration_max_px": float(get(cfg, "qa.coregistration_max_px", 1.0)),
           "min_valid_fraction": float(get(cfg, "qa.min_valid_fraction", 0.5)),
           "reader_check_tiles": int(get(cfg, "qa.reader_check_tiles", 30)),
           "reader_check_max_db": float(get(cfg, "qa.reader_check_max_db", 0.1)),
           "reader_check_salt": str(get(cfg, "qa.reader_check_salt", "obsflood-qa-reader")),
           "polarisation": str(get(cfg, "labels.dprime.polarisation", "VV")).upper()}
    for key, default in G0_DEFAULTS.items():
        out[key] = float(get(cfg, f"qa.g0.{key}", default))
    if out["coregistration_max_px"] <= 0 or not 0 <= out["min_valid_fraction"] <= 1:
        raise ConfigError("qa.coregistration_max_px must be > 0 and qa.min_valid_fraction in [0, 1]")
    if out["reader_check_tiles"] < 0 or out["reader_check_max_db"] < 0:
        raise ConfigError("qa.reader_check_tiles and qa.reader_check_max_db must be >= 0")
    for key in ("min_coverage", "max_coregistration_flagged", "min_archive_share"):
        if not 0 <= out[key] <= 1:
            raise ConfigError(f"qa.g0.{key} must be in [0, 1]")
    if out["polarisation"] not in ("VV", "VH"):
        raise ConfigError("labels.dprime.polarisation must be VV or VH")
    return out


# ------------------------------------------------------------------ co-registration
def _smooth(image: np.ndarray, valid: np.ndarray, size: int) -> np.ndarray:
    """A size x size mean over the valid neighbours (0 outside `valid`)."""
    values = np.where(valid, image, 0.0)
    if size <= 1:
        return values
    from scipy.ndimage import uniform_filter
    num = uniform_filter(values, size=size, mode="constant", cval=0.0)
    den = uniform_filter(valid.astype(np.float64), size=size, mode="constant", cval=0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 1e-9, num / np.maximum(den, 1e-12), 0.0)
    return np.where(valid, out, 0.0)


def _parabola(values: Sequence[float]) -> float:
    left, centre, right = values
    denom = left - 2.0 * centre + right
    if abs(denom) < 1e-12 or not all(math.isfinite(v) for v in values):
        return 0.0
    return float(np.clip(0.5 * (left - right) / denom, -0.5, 0.5))


def _gauss_peak(values: Sequence[float]) -> float:
    """Sub-pixel offset of a Gaussian-like peak: a parabola through the logarithms (plain values when one is not
    positive)."""
    if all(math.isfinite(v) and v > 0 for v in values):
        return _parabola([math.log(v) for v in values])
    return _parabola(values)


def _crop(valid_a: np.ndarray, valid_b: np.ndarray, size: int) -> tuple[slice, slice]:
    """A size x size window centred on the bounding box of the pixels valid in both images."""
    both = valid_a & valid_b
    rows, cols = np.nonzero(both) if both.any() else (np.array([0]), np.array([0]))
    out = []
    for coords, length in ((rows, both.shape[0]), (cols, both.shape[1])):
        if length <= size:
            out.append(slice(0, length))
            continue
        centre = (int(coords.min()) + int(coords.max())) // 2
        start = min(max(0, centre - size // 2), length - size)
        out.append(slice(start, start + size))
    return out[0], out[1]


def _classic(a: np.ndarray, b: np.ndarray, lowpass: float) -> np.ndarray:
    """Phase correlation surface (circular lags, fftshifted so lag 0 is at the centre): the whitened cross-power
    spectrum of the Hann-windowed images, weighted by a Gaussian low-pass (sigma `lowpass` cycles per pixel) so the
    peak is a smooth Gaussian whose sub-pixel position a log-parabola finds."""
    height, width = a.shape
    window = np.outer(np.hanning(height), np.hanning(width))
    fa, fb = np.fft.fft2((a - a.mean()) * window), np.fft.fft2((b - b.mean()) * window)
    cross = np.conj(fa) * fb
    cross /= np.abs(cross) + 1e-12
    if lowpass > 0:
        fy, fx = np.fft.fftfreq(height)[:, None], np.fft.fftfreq(width)[None, :]
        cross *= np.exp(-(fy ** 2 + fx ** 2) / (2.0 * lowpass ** 2))
    return np.fft.fftshift(np.real(np.fft.ifft2(cross)))


def _masked(a: np.ndarray, ma: np.ndarray, b: np.ndarray, mb: np.ndarray, overlap_ratio: float) -> np.ndarray:
    """Masked normalised cross-correlation (Padfield 2012; scikit-image's masked phase_cross_correlation): at each
    lag only pixels valid in both images count, so mask edges create no false peak. Linear lags, centred like
    _classic (shape 2H-1 x 2W-1); lags whose overlap is below overlap_ratio of the largest are -inf."""
    height, width = a.shape
    shape = (2 * height - 1, 2 * width - 1)
    fast = tuple(int(2 ** math.ceil(math.log2(n))) for n in shape)
    ma, mb = ma.astype(np.float64), mb.astype(np.float64)
    a, b = a * ma, b * mb

    def fft(x):
        return np.fft.rfft2(x, fast)

    def corr(fx, fy):
        full = np.fft.irfft2(np.conj(fx) * fy, fast)
        return np.fft.fftshift(full)[fast[0] // 2 - (height - 1): fast[0] // 2 + height,
                                     fast[1] // 2 - (width - 1): fast[1] // 2 + width]
    f_a, f_aa, f_ma = fft(a), fft(a * a), fft(ma)
    f_b, f_bb, f_mb = fft(b), fft(b * b), fft(mb)
    n = np.maximum(np.round(corr(f_ma, f_mb)), 1.0)
    s_a, s_b = corr(f_a, f_mb), corr(f_ma, f_b)
    num = corr(f_a, f_b) - s_a * s_b / n
    den_a = np.maximum(corr(f_aa, f_mb) - s_a ** 2 / n, 0.0)
    den_b = np.maximum(corr(f_ma, f_bb) - s_b ** 2 / n, 0.0)
    den = np.sqrt(den_a * den_b)
    out = np.full(shape, -np.inf)
    ok = (den > 1e-9 * max(float(den.max()), 1e-30)) & (n >= overlap_ratio * float(n.max()))
    out[ok] = np.clip(num[ok] / den[ok], -1.0, 1.0)
    return out


def phase_correlation(reference: np.ndarray, moving: np.ndarray, valid: np.ndarray | None = None, *,
                      smooth: int = 3, min_pixels: int = MIN_COREG_PX, max_shift: int = 32, crop: int = 256,
                      overlap_ratio: float = 0.3, lowpass: float = 0.1, method: str = "auto") -> dict:
    """{'dy', 'dx', 'peak', 'pixels', 'method'}: the shift of `moving` relative to `reference` (moving(y, x) ~
    reference(y - dy, x - dx)), searched within +-max_shift px. Both images are smoothed (size x size over valid
    pixels) and cropped to a crop x crop window around their common valid pixels. method 'auto': classic phase
    correlation (_classic) when every pixel is valid, else the masked normalised form (_masked), as zero-filled masks
    would pull the peak to zero shift; 'phase' or 'masked_ncc' force one. Sub-pixel by a (log-)parabola through the
    peak and its neighbours. NaN shifts when fewer than min_pixels are valid in both."""
    if method not in ("auto", "phase", "masked_ncc"):
        raise ValueError(f"phase_correlation method {method!r} (auto, phase, masked_ncc)")
    ref = np.asarray(reference, np.float64)
    mov = np.asarray(moving, np.float64)
    if ref.shape != mov.shape or ref.ndim != 2:
        raise ValueError(f"phase_correlation needs two (H, W) images of one shape, got {ref.shape} and {mov.shape}")
    va, vb = np.isfinite(ref), np.isfinite(mov)
    if valid is not None:
        valid = np.asarray(valid, bool)
        va, vb = va & valid, vb & valid
    n = int((va & vb).sum())
    if n < min_pixels or min(ref.shape) < 8:
        return {"dy": math.nan, "dx": math.nan, "peak": math.nan, "pixels": n, "method": "none"}
    rows, cols = _crop(va, vb, crop)
    va, vb = va[rows, cols], vb[rows, cols]
    a, b = _smooth(ref[rows, cols], va, smooth), _smooth(mov[rows, cols], vb, smooth)
    if method == "phase" or (method == "auto" and va.all() and vb.all()):
        surface, method = _classic(a, b, lowpass), "phase"
        centre = (a.shape[0] // 2, a.shape[1] // 2)
    else:
        mean_a, mean_b = a[va].mean(), b[vb].mean()
        surface, method = _masked(a - mean_a, va, b - mean_b, vb, overlap_ratio), "masked_ncc"
        centre = (a.shape[0] - 1, a.shape[1] - 1)
    lag_y = np.arange(surface.shape[0]) - centre[0]
    lag_x = np.arange(surface.shape[1]) - centre[1]
    allowed = (np.abs(lag_y)[:, None] <= max_shift) & (np.abs(lag_x)[None, :] <= max_shift)
    search = np.where(allowed, surface, -np.inf)
    if not np.isfinite(search).any():
        return {"dy": math.nan, "dx": math.nan, "peak": math.nan, "pixels": n, "method": method}
    py, px = np.unravel_index(int(np.argmax(search)), search.shape)

    def at(y: int, x: int) -> float:
        inside = 0 <= y < search.shape[0] and 0 <= x < search.shape[1]
        return float(search[y, x]) if inside and np.isfinite(search[y, x]) else math.nan
    refine = _gauss_peak if method == "phase" else _parabola
    sy = refine([at(py - 1, px), at(py, px), at(py + 1, px)])
    sx = refine([at(py, px - 1), at(py, px), at(py, px + 1)])
    return {"dy": float(lag_y[py] + sy), "dx": float(lag_x[px] + sx), "peak": float(search[py, px]), "pixels": n,
            "method": method}


# ------------------------------------------------------------------ per tile
def _share(mask: np.ndarray, total: int) -> float | None:
    return float(mask.sum() / total) if total else None


def post_digest(post: np.ndarray) -> str:
    """sha256 of a post image rounded to 0.1 dB (NaN as a fixed value), with its shape."""
    arr = np.asarray(post, np.float32)
    rounded = np.where(np.isfinite(arr), np.round(arr * 10.0), -99999.0).astype(np.int32)
    digest = hashlib.sha256(str(arr.shape).encode("ascii"))
    digest.update(rounded.tobytes())
    return digest.hexdigest()


def native_sar(meta: Mapping, channels: int = 2) -> tuple[str, list[int]]:
    """(units, channels) of a native layer's SAR: meta sar_units ('db' when absent) and valid_channels (the
    channels the reader filled, e.g. [0] for GF-FloodNet's single-channel DN; every channel when absent)."""
    units = str(meta.get("sar_units") or "db").strip().lower()
    filled = [int(c) for c in (meta.get("valid_channels") or []) if 0 <= int(c) < channels]
    return units, filled or list(range(channels))


def tile_checks(store: TileStore, tile: str, role: str, settings: Mapping) -> tuple[dict, np.ndarray | None]:
    """(qa row of one tile, VV d' histogram counts over non-excluded pixels or None). Labels are read only for DEV
    tiles and only through the store's label guard."""
    row: dict[str, Any] = {"tile": tile, "dataset": dataset_of(tile), "role": role, "status": "ok", "error": ""}
    for layer in LAYER_FLAGS:
        row[f"has_{layer}"] = int(store.has(tile, layer))
    hist = None
    native = unified = None
    native_units, native_channels = "db", [0, 1]
    if row["has_native"]:
        native = store.read(tile, "native", ["post", "valid"])
        post = np.asarray(native["post"], np.float32)
        native_units, native_channels = native_sar(native.get("meta") or {}, post.shape[0])
        nvalid = np.asarray(native["valid"]).astype(bool) & np.isfinite(post[native_channels]).all(0)
        row["native_valid"] = float(nvalid.mean())
        row["post_sha"] = post_digest(post)
    if row["has_unified"]:
        from ..io import npz_keys
        keys = [k for k in ("post", "post_valid", "stats_depth", "archive") if k in npz_keys(store.path(tile,
                                                                                                         "unified"))]
        unified = store.read(tile, "unified", keys)
        upost = np.asarray(unified["post"], np.float32)
        uvalid = np.isfinite(upost).all(0)
        if "post_valid" in unified:
            uvalid &= np.asarray(unified["post_valid"]).astype(bool)
        row["unified_valid"] = float(uvalid.mean())
        depth = np.asarray(unified.get("stats_depth", np.zeros((1, 1), np.uint8)))
        row["archive_depth"] = float(np.median(depth[depth > 0])) if (depth > 0).any() else 0.0
        row["archive_frames"] = int(np.asarray(unified["archive"]).shape[0]) if "archive" in unified else 0
    flags = [v for v in (row.get("native_valid"), row.get("unified_valid")) if v is not None]
    row["valid_flag"] = int(bool(flags) and min(flags) < settings["min_valid_fraction"])
    if native is not None and unified is not None:
        pol = 0 if settings["polarisation"] == "VV" else 1
        npol = pol if pol in native_channels else native_channels[0]       # a single-channel SAR: its channel
        a = np.where(nvalid, np.asarray(native["post"], np.float32)[npol], np.nan)
        if native_units != "db":                                           # DN / linear values: log scale like dB
            with np.errstate(invalid="ignore", divide="ignore"):
                a = np.where(a > 0, 10.0 * np.log10(np.where(a > 0, a, 1.0)), np.nan)
        b = np.where(uvalid, np.asarray(unified["post"], np.float32)[pol], np.nan)
        if a.shape == b.shape:
            shift = phase_correlation(a, b)
            row.update(coreg_dy=shift["dy"], coreg_dx=shift["dx"], coreg_peak=shift["peak"],
                       coreg_px=shift["pixels"], coreg_method=shift["method"])
            if math.isfinite(shift["dy"]):
                row["coreg_shift"] = float(math.hypot(shift["dy"], shift["dx"]))
                row["coreg_flag"] = int(row["coreg_shift"] > settings["coregistration_max_px"])
        else:
            row["error"] = f"native {a.shape} and unified {b.shape} grids differ"
            row["coreg_flag"] = 1
    if role == "DEV" and row["has_labels"]:
        label = np.asarray(store.read(tile, "labels", ["label"], purpose="qa")["label"])
        total = int(label.size)
        row["label_known"] = _share(label != UNKNOWN, total)
        for code in (DRY, OLD, NEW, WATER, UNKNOWN):
            row[f"label_{LABEL_NAMES[code]}"] = _share(label == code, total)
    if row["has_derived"]:
        derived = store.read(tile, "derived", ["dprime", "obs", "cover", "refwater"])
        obs = np.asarray(derived["obs"])
        total = int(obs.size)
        for k, name in OBS_NAMES.items():
            row[f"obs_{name}"] = _share(obs == k, total)
        cover = np.asarray(derived["cover"])
        for k, name in COVER_NAMES.items():
            row[f"cover_{name}"] = _share(cover == k, total)
        row["refwater_share"] = _share(np.asarray(derived["refwater"]) == 1, total)
        pol = 0 if settings["polarisation"] == "VV" else 1
        d = np.asarray(derived["dprime"], np.float32)[pol]
        keep = (obs != OBS_EXCLUDED) & np.isfinite(d)
        if keep.any():
            q10, q50, q90 = np.percentile(d[keep], [10, 50, 90])
            row.update(dprime_q10=float(q10), dprime_q50=float(q50), dprime_q90=float(q90))
            hist = np.histogram(np.clip(d[keep], DPRIME_EDGES[0], DPRIME_EDGES[-1]), bins=DPRIME_EDGES)[0]
    return row, hist


def mark_duplicates(rows: list[dict]) -> int:
    """Set duplicate_of (the first tile, in tile order, with the same post digest); returns the duplicate count."""
    first: dict[str, str] = {}
    count = 0
    for row in sorted(rows, key=lambda r: r["tile"]):
        sha = row.get("post_sha")
        if not sha:
            continue
        if sha in first:
            row["duplicate_of"] = first[sha]
            count += 1
        else:
            first[sha] = row["tile"]
    return count


# ------------------------------------------------------------------ reader cross-check
def old_prepared_root(local) -> tuple[Path | None, str]:
    """(root, note): paths.obsflood.old_prepared_root when it is configured and exists, else (None, why the reader
    cross-check is skipped). There is no default location."""
    extra = getattr(local, "extra", {}) or {}
    if not extra.get("old_prepared_root"):
        return None, "skipped (paths.obsflood.old_prepared_root not configured)"
    from ..config import resolve
    root = resolve(extra["old_prepared_root"])
    if not root.is_dir():
        return None, f"skipped (paths.obsflood.old_prepared_root {root} not found)"
    return root, ""


def old_sample_path(old_root: Path, row: Mapping) -> tuple[str, str, Path] | None:
    """(old tree, old id, path) of a manifest row's old sample, or None when the dataset has no id mapping:
    Kuro Siwo native ids (k00000...) in 'kurosiwo'; GEOID held-out sub-tiles (<tile>_r<i>c<j>) in 'geoid_flood'."""
    dataset = str(row.get("dataset") or dataset_of(row["tile_id"]))
    tree = OLD_TREES.get(dataset)
    if tree is None:
        return None
    if dataset == "geoid" and str(row.get("part") or "") != "heldout":
        return None
    old_id = OLD_ID_UNSAFE.sub("_", str(row.get("native_id") or ""))[:180]    # TRACE prepare.sources.safe_id
    if not old_id.strip("_.") or old_id.startswith("."):
        return None
    return tree, old_id, Path(old_root) / tree / "samples" / f"{old_id}.npz"


def _salted(salt: str, tile: str) -> str:
    return hashlib.sha256(f"{salt}:{tile}".encode("utf-8")).hexdigest()


def reader_check_tile(store: TileStore, freeze, tile: str, path: Path, tol_db: float) -> dict:
    """Compare the old sample's 'S' (post SAR, dB, (H, W, 2), 0 invalid) with the tile's native post. Only DEV
    tiles; only the key 'S' is loaded."""
    if freeze.roles.get(tile) != "DEV":
        raise SealedAccessError(f"{tile}: reader check opens old samples of DEV tiles only")
    old = np.asarray(load_npz(path, keys=["S"])["S"], np.float32)
    if old.ndim != 3:
        raise ValueError(f"old S has shape {old.shape}, expected (H, W, 2)")
    if old.shape[-1] == 2 and old.shape[0] != 2:
        old = np.moveaxis(old, -1, 0)
    if old.shape[0] != 2:
        raise ValueError(f"old S has shape {old.shape}, expected two polarisations")
    old = np.where((old == 0).all(0, keepdims=True) | ~np.isfinite(old), np.nan, old)
    native = store.read(tile, "native", ["post"])
    meta = native["meta"]
    grid, native_grid = Grid.from_dict(meta["grid"]), Grid.from_dict(meta.get("native_grid", meta["grid"]))
    out = {"note": ""}
    if tuple(old.shape[-2:]) != native_grid.shape:
        return {"status": "shape_mismatch", "note": f"old {old.shape[-2:]} vs native grid {native_grid.shape}"}
    new = np.asarray(native["post"], np.float32)
    from ..corpus.build import same_grid, warp_db
    if same_grid(native_grid, grid):
        out["warp"] = "identity"
    else:
        old = warp_db(old, native_grid, grid)
        out["warp"] = "old S warped as the build warps"
    both = np.isfinite(old) & np.isfinite(new)
    n = int(both.sum())
    if n == 0:
        return {**out, "status": "no_common_pixels", "compared_px": 0}
    diff = np.abs(old[both] - new[both])
    p99 = float(np.percentile(diff, 99))
    return {**out, "status": "ok" if p99 <= tol_db else "mismatch", "compared_px": n,
            "max_abs_db": float(diff.max()), "p99_abs_db": p99, "mean_abs_db": float(diff.mean())}


def reader_check(store: TileStore, freeze, tiles: Iterable[str], old_root: Path | None, settings: Mapping) -> list[dict]:
    """Old-vs-new comparison of up to qa.reader_check_tiles DEV tiles per dataset (salted order) that have a
    native layer and an old sample (module docstring). Never raises for a tile; refusals propagate."""
    if old_root is None or settings["reader_check_tiles"] <= 0:
        return []
    per_dataset: dict[str, list[str]] = defaultdict(list)
    for tile in tiles:
        if freeze.roles.get(tile) == "DEV" and store.has(tile, "native"):
            per_dataset[dataset_of(tile)].append(tile)
    picked: list[tuple[str, str, str, Path]] = []
    for dataset, items in sorted(per_dataset.items()):
        if dataset not in OLD_TREES:
            continue
        count = 0
        for tile in sorted(items, key=lambda t: _salted(settings["reader_check_salt"], t)):
            if count >= settings["reader_check_tiles"]:
                break
            found = old_sample_path(old_root, freeze.manifest_by_id[tile])
            if found is None or not found[2].is_file():
                continue
            picked.append((tile, found[0], found[1], found[2]))
            count += 1
    rows = []
    for tile, tree, old_id, path in progress(picked, desc="reader check", unit="tile", leave=False):
        row = {"tile": tile, "dataset": dataset_of(tile), "old_tree": tree, "old_id": old_id}
        try:
            row.update(reader_check_tile(store, freeze, tile, path, settings["reader_check_max_db"]))
        except SealedAccessError:
            raise
        except Exception as exc:  # noqa: BLE001 - one tile failing is a row, not a stop
            raise_if_environment(exc, "qa reader check")
            row.update(status="error", note=f"{type(exc).__name__}: {exc}"[:300])
        rows.append(row)
    return rows


# ------------------------------------------------------------------ the G0 gate
def access_t1_entries(corpus_root: str | Path) -> int:
    """Entries of the label access log that decoded a T1 label (any such read before the sealed read fails G0).
    Byte downloads of the sealed stage ('fetch:...' purposes, decoded false) are not reads."""
    entries = read_jsonl(Path(corpus_root) / "access" / "label_reads.jsonl")
    return sum(1 for e in entries if e.get("role") == "T1" and e.get("decoded") is not False
               and not str(e.get("purpose") or "").startswith("fetch:"))


def g0_gate(rows: Sequence[Mapping], *, t1_access: int, settings: Mapping) -> dict:
    """The G0 gate from qa rows (module docstring). Each check: name, value, threshold, op, pass, n."""
    scope = [r for r in rows if r.get("role") == "DEV"] or list(rows)
    checks = []

    def check(name: str, value: float | None, threshold: float, op: str, n: int) -> None:
        ok = value is not None and (value >= threshold if op == ">=" else value <= threshold)
        checks.append({"name": name, "value": value, "threshold": threshold, "op": op, "pass": bool(ok), "n": n})

    covered = [all(int(r.get(f"has_{k}") or 0) for k in G0_LAYERS) for r in scope]
    check("coverage: native+unified+terrain+derived", float(np.mean(covered)) if covered else None,
          settings["min_coverage"], ">=", len(covered))
    measured = [r for r in scope if r.get("coreg_shift") is not None and r.get("coreg_shift") == r.get("coreg_shift")]
    flagged = [int(r.get("coreg_flag") or 0) for r in measured]
    check("co-registration flagged share", float(np.mean(flagged)) if flagged else None,
          settings["max_coregistration_flagged"], "<=", len(flagged))
    with_archive = [r for r in scope if int(r.get("has_unified") or 0)]
    deep = [float(r.get("archive_depth") or 0.0) >= settings["archive_frames"] for r in with_archive]
    check(f"archive >= {settings['archive_frames']:.0f} frames share", float(np.mean(deep)) if deep else None,
          settings["min_archive_share"], ">=", len(deep))
    check("label access log: T1 entries", float(t1_access), 0.0, "<=", int(t1_access))
    return {"gate": "G0", "pass": all(c["pass"] for c in checks), "checks": checks, "tiles": len(scope),
            "note": "computed on the DEV tiles of the scope" if any(r.get("role") == "DEV" for r in rows)
            else "no DEV tile in scope: computed on every QA tile"}


# ------------------------------------------------------------------ the command
def _figures(qa_dir: Path, hist: Mapping[str, np.ndarray], cfg: Mapping) -> str:
    """The d' histogram figure through obsflood.reports.figures when that package is importable (it is optional:
    the QA tables never depend on it; the round-2 reports package is archived in legacy/round4/, so the figure is
    skipped in this tree)."""
    try:
        from ..reports import figures
    except Exception as exc:  # noqa: BLE001 - absent or broken optional package: the figure is skipped
        return f"skipped (obsflood.reports not available: {type(exc).__name__})"
    fn = getattr(figures, "dprime_histograms", None)
    if fn is None:
        return "skipped (reports.figures has no dprime_histograms)"
    try:
        fn({k: (DPRIME_EDGES, v) for k, v in hist.items()}, qa_dir / "figures", cfg)
    except Exception as exc:  # noqa: BLE001 - a figure never fails the QA
        return f"failed ({type(exc).__name__}: {exc})"
    return f"written to {qa_dir / 'figures'}"


def select_tiles(freeze, scope: str, roles: Sequence[str] = QA_ROLES) -> list[tuple[str, str]]:
    """(tile, role) of `roles` within `scope`; T1/T2/QUARANTINE are refused."""
    sealed = [r for r in roles if r not in LABEL_READABLE_ROLES]
    if sealed:
        raise ConfigError(f"qa never runs on {sealed} tiles")
    bad = [r for r in roles if r not in ROLES]
    if bad:
        raise ConfigError(f"unknown role(s) {bad}")
    if scope not in ("pilot", "dev"):
        raise ConfigError(f"unknown scope {scope!r} (pilot, dev)")
    return sorted((t, role) for role in roles for t in freeze.tiles(role, scope))


def run_qa(ctx, scope: str = "pilot", *, roles: Sequence[str] = QA_ROLES, reader: bool = True,
           limit: int | None = None) -> dict:
    """Run every check over the scope; write qa/qa_tiles.csv, qa_summary.json, g0.json, reader_check.csv and
    dprime_hist.csv. Returns {'g0', 'failed', 'paths'}."""
    settings = qa_settings(ctx.cfg)
    root = Path(ctx.corpus_root)
    freeze = ctx.freeze
    store: TileStore = ctx.store
    if store.guard is None:
        raise ConfigError("qa needs the label guard of the freeze (corpus freeze first)")
    selected = select_tiles(freeze, scope, tuple(roles))
    if limit is not None:
        selected = selected[: int(limit)]
    qa_dir = root / "qa"
    errors_file = root / "build" / "qa_errors.jsonl"
    old_root, skipped = old_prepared_root(ctx.local) if reader else (None, "off")
    banner("qa: co-registration, validity, archive depth, duplicates, labels (DEV, via the guard), d', G0", {
        "freeze": freeze.freeze_id, "scope": scope, "roles": ", ".join(roles), "tiles": len(selected),
        "co-registration": f"flag > {settings['coregistration_max_px']} px (phase correlation, "
                           f"{settings['polarisation']})",
        "valid fraction": f"flag < {settings['min_valid_fraction']}",
        "reader check": (f"{settings['reader_check_tiles']} DEV tiles per dataset against {old_root} (key 'S' only)"
                         if old_root else skipped),
        "G0": f"coverage >= {settings['min_coverage']}, co-registration flagged <= "
              f"{settings['max_coregistration_flagged']}, archive >= {settings['archive_frames']:.0f} frames in >= "
              f"{settings['min_archive_share']} of tiles, no T1 access", "output": qa_dir, "errors": errors_file}, log)
    run_id = now_iso()
    rows: list[dict] = []
    hist: dict[str, np.ndarray] = {}
    failed = 0
    started = time.monotonic()
    with stage(f"qa of {len(selected)} tile(s)", log) as note:
        bar = progress(selected, desc="qa", unit="tile", position=0)
        for tile, role in bar:
            try:
                row, counts = tile_checks(store, tile, role, settings)
                if counts is not None:
                    hist[row["dataset"]] = hist.get(row["dataset"], 0) + counts
            except SealedAccessError:
                raise
            except Exception as exc:  # noqa: BLE001 - one tile failing never stops the QA
                raise_if_environment(exc, f"qa {dataset_of(tile)}")      # a library that cannot load: stop
                failed += 1
                row = {"tile": tile, "dataset": dataset_of(tile), "role": role, "status": "error",
                       "error": f"{type(exc).__name__}: {exc}"[:500]}
                for layer in LAYER_FLAGS:
                    row[f"has_{layer}"] = int(store.has(tile, layer))
                append_jsonl(errors_file, {"run": run_id, "time": now_iso(), "tile": tile, "error": row["error"],
                                           "trace": "".join(traceback.format_exception(exc))[-3000:]})
                if failed <= 20:
                    log.warning(f"{tile}: {row['error']}")
            rows.append(row)
            bar.set_postfix(failed=failed, refresh=False)
        bar.close()
        duplicates = mark_duplicates(rows)
        note["summary"] = f"{len(rows) - failed} checked, {failed} failed, {duplicates} duplicate input(s)"
    reader_rows = reader_check(store, freeze, [t for t, _ in selected], old_root, settings) if old_root else []
    t1 = access_t1_entries(root)
    gate = g0_gate(rows, t1_access=t1, settings=settings)
    gate.update({"scope": scope, "freeze_id": freeze.freeze_id, "created": now_iso(),
                 "indication": "pilot preparation gate (corpus completeness), not a result"})
    paths = {"tiles": str(write_csv(qa_dir / "qa_tiles.csv", rows, TILE_COLUMNS)),
             "g0": str(write_json(qa_dir / "g0.json", gate))}
    if reader_rows:
        paths["reader_check"] = str(write_csv(qa_dir / "reader_check.csv", reader_rows, READER_COLUMNS))
    hist_rows = [{"dataset": d, "lo": float(DPRIME_EDGES[i]), "hi": float(DPRIME_EDGES[i + 1]), "count": int(c)}
                 for d, counts in sorted(hist.items()) for i, c in enumerate(counts)]
    paths["dprime_hist"] = str(write_csv(qa_dir / "dprime_hist.csv", hist_rows, ("dataset", "lo", "hi", "count")))
    summary = _summary(rows, reader_rows, gate, settings, duplicates, failed)
    summary.update({"scope": scope, "freeze_id": freeze.freeze_id, "created": now_iso(), "paths": dict(paths)})
    if old_root is None:
        summary["reader_check_note"] = f"reader cross-check {skipped}"
    summary["figures"] = _figures(qa_dir, hist, ctx.cfg)
    paths["summary"] = str(write_json(qa_dir / "qa_summary.json", summary))
    log_table("qa per dataset (qa_summary.json holds every column)", summary["datasets"],
              ["dataset", "tiles", "failed", "native", "unified", "terrain", "derived", "coreg_flagged",
               "coreg_median_px", "archive_<6", "archive_6-11", "archive_>=12", "duplicates", "label_known",
               "obs_visible", "obs_hidden", "obs_excluded"], logger=log)
    if summary["reader_check"]:
        log_table("reader cross-check (old prepared trees, key 'S' only)", summary["reader_check"], logger=log)
    elif old_root is None and reader:
        log.info(f"reader cross-check {skipped}")
    log_table("G0 gate", [{"check": c["name"], "value": c["value"], "op": c["op"], "threshold": c["threshold"],
                           "n": c["n"], "pass": "PASS" if c["pass"] else "FAIL"} for c in gate["checks"]],
              logger=log)
    log.info(f"G0 {'PASS' if gate['pass'] else 'FAIL'}; figures {summary['figures']}")
    log.info(f"qa finished in {human_time(time.monotonic() - started)}; outputs: "
             + ", ".join(f"{k} {v}" for k, v in paths.items()) + (f"; failures in {errors_file}" if failed else ""))
    return {"g0": gate, "failed": failed, "paths": paths}


def _mean(values: Iterable[Any]) -> float | None:
    clean = [float(v) for v in values if v is not None and v == v]
    return float(np.mean(clean)) if clean else None


def _summary(rows: Sequence[Mapping], reader_rows: Sequence[Mapping], gate: Mapping, settings: Mapping,
             duplicates: int, failed: int) -> dict:
    datasets = []
    for dataset in sorted({r["dataset"] for r in rows}):
        items = [r for r in rows if r["dataset"] == dataset]
        depth = [float(r["archive_depth"]) for r in items if r.get("archive_depth") is not None]
        datasets.append({
            "dataset": dataset, "tiles": len(items), "failed": sum(r["status"] != "ok" for r in items),
            **{layer: sum(int(r.get(f"has_{layer}") or 0) for r in items) for layer in G0_LAYERS},
            "native_valid": _mean(r.get("native_valid") for r in items),
            "unified_valid": _mean(r.get("unified_valid") for r in items),
            "coreg_flagged": sum(int(r.get("coreg_flag") or 0) for r in items),
            "coreg_median_px": float(np.median([r["coreg_shift"] for r in items if r.get("coreg_shift") is not None]))
            if any(r.get("coreg_shift") is not None for r in items) else None,
            "archive_<6": sum(d < 6 for d in depth), "archive_6-11": sum(6 <= d < 12 for d in depth),
            "archive_>=12": sum(d >= 12 for d in depth),
            "duplicates": sum(1 for r in items if r.get("duplicate_of")),
            "label_known": _mean(r.get("label_known") for r in items),
            "dprime_q50": _mean(r.get("dprime_q50") for r in items),
            "obs_visible": _mean(r.get("obs_visible") for r in items),
            "obs_hidden": _mean(r.get("obs_hidden") for r in items),
            "obs_excluded": _mean(r.get("obs_excluded") for r in items)})
    reader = []
    for dataset in sorted({r["dataset"] for r in reader_rows}):
        items = [r for r in reader_rows if r["dataset"] == dataset]
        status = Counter(r["status"] for r in items)
        reader.append({"dataset": dataset, "tiles": len(items), "ok": status.get("ok", 0),
                       "mismatch": status.get("mismatch", 0),
                       "other": len(items) - status.get("ok", 0) - status.get("mismatch", 0),
                       "max_abs_db": max((r["max_abs_db"] for r in items if r.get("max_abs_db") is not None),
                                         default=None),
                       "median_p99_db": float(np.median([r["p99_abs_db"] for r in items
                                                         if r.get("p99_abs_db") is not None]))
                       if any(r.get("p99_abs_db") is not None for r in items) else None})
    return {"tiles": len(rows), "failed": failed, "duplicates": duplicates, "datasets": datasets,
            "reader_check": reader, "g0_pass": gate["pass"], "settings": dict(settings)}
