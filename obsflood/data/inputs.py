"""Input groups -> channels, read from the tile store (layer contents in obsflood/store.py).

Groups and their channels (names as models.common spells them):
  post      [post_VV, post_VH]                 dB; unified.post (chain 'unified') or native.post (chain 'native')
  pre       [pre_VV, pre_VH]                   dB; unified.pre (latest archive frame) or native.pre[-1]
  archive   [archive_mean_VV, archive_mean_VH, archive_std_VV, archive_std_VH]
                                               dB; unified.stats [mean, std] on the archive grid, upsampled
  terrain   [terrain_dem, terrain_slope, terrain_hand, terrain_relief]
                                               metres minus the tile median, degrees, HAND clipped to [0, 50] m, m
  optical   [optical_B02, B03, B04, B08, B11, B12]   optical.s2 reflectance
  landcover [lc_tree, lc_shrub, lc_grass, lc_crop, lc_built, lc_bare]
                                               one-hot ESA WorldCover (landcover.worldcover, on the tile grid):
                                               10/95 tree, 20 shrub, 30/100 grass, 40 crop, 50 built, 60/70 bare;
                                               water (80), wetland (90) and nodata (0) take the class of the nearest
                                               land pixel, so no channel marks water (a tile without any land pixel:
                                               all zero); any other class value is refused
  Round 3 (R3.1; layer 'evidence', inputs/evidence.py, plus the derived and archive layers):
  prior     [prior_jrc, prior_wc80, prior_wc90, prior_s2pmndwi, prior_s2pclear]
                                               JRC occurrence / 100, WorldCover permanent water (80) and wetland (90)
                                               flags, pre-event clear-sky MNDWI (NaN unless clear), its clear flag
  sarev     [sarev_d_VV, sarev_d_VH, sarev_ratio, sarev_q10_VV, sarev_wshare, sarev_depth]
                                               d' VV and VH (derived), the VH - VV anomaly of the smoothed post
                                               against the archive means, archive q10 VV (dB), archive water share,
                                               archive depth (valid frames / 12)
  sarevv    [sarevv_d_VV, sarevv_q10_VV, sarevv_wshare, sarevv_depth]
                                               sarev without the VH evidence (the no-flood guard's comparison)
  s2event   [s2event_mndwi, s2event_ndwi, s2event_clear, s2event_avail, s2event_offset]
                                               event-time S2 indices (NaN unless clear), clear flag, availability
                                               (1 where an event-time S2 exists), S2 minus S1 offset in days
  lfdr      [lfdr_w]                           1 - local fdr of the pixel's (VV, VH) d' (R3.1 section 4.7)
  Round 4 (the AI branch, inputs/background.py):
  bgres     [bgres_r0_VV, r0_VH, r1_VV, r1_VH, r2_VV, r2_VH, spread_VV, spread_VH]
                                               standardised residuals of the post against the LEARNED archive
                                               background quantiles at three scales (layer 'bgq'), and the log
                                               10-90 % spread of the base scale
  arres     the same channels against the EMPIRICAL quantiles of the transformed frames (layer 'arq')
  diff      [diff_VV, diff_VH]                 post - pre (latest archive frame), dB: the single-date difference
Invalid values are NaN in every channel. `valid` is the post SAR validity of the chain (post_valid / valid and both
polarisations finite). The need 'evidence' adds the evidence layer's 'rung' (int, 255 outside the valid SAR), 'r3'
(the three-state reference water, labels.evidence.R3 index, 255 no data) and 'lfdr_w' arrays to the item (the
evidence-aware losses read the rung and lfdr_w; train/quick.py the rung and r3).

The archive grid (unified/placebo stats, stats_depth and frames) shares the tile origin with pixels
`archive_res_m / tile res` times larger (default 20 m / 10 m, h = ceil(H / 2)). upsample_to() maps it onto the tile
grid: statistics bilinear (normalised over finite neighbours, footprint of the nearest archive pixel), frames
nearest. Statistics where stats_depth is 0 are NaN.

Soft layers: 'terrain' and 'derived' feed the auxiliary arrays of the batch contract (dem, dem_abs, hand, slope,
geom, obs, cover, dprime, dprime_vh, refwater) for every model; a tile without them gets neutral values
(terrain_valid False, geom 0, obs excluded, cover unknown, refwater unknown, dprime and dprime_vh invalid). A layer
becomes required when a group or a model need reads it (required_layers: terrain for the terrain group and the need
'dem_abs', landcover for the landcover group, ...); available_tiles() keeps the tiles that have every required layer
and logs what is missing.
"""
from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

import numpy as np

from ..console import get_logger
from ..io import npz_keys
from ..schema import COVER_UNKNOWN, GEOM_LAYOVER, GEOM_SHADOW, OBS_EXCLUDED, dataset_of
from ..store import LAYERS, dequantise_db

GROUPS = ("post", "pre", "archive", "terrain", "optical", "landcover", "prior", "sarev", "sarevv", "s2event", "lfdr",
          "bgres", "arres", "diff")
CHAINS = ("unified", "native")
CHANNELS: dict[str, tuple[str, ...]] = {
    "post": ("post_VV", "post_VH"),
    "pre": ("pre_VV", "pre_VH"),
    "archive": ("archive_mean_VV", "archive_mean_VH", "archive_std_VV", "archive_std_VH"),
    "terrain": ("terrain_dem", "terrain_slope", "terrain_hand", "terrain_relief"),
    "optical": ("optical_B02", "optical_B03", "optical_B04", "optical_B08", "optical_B11", "optical_B12"),
    "landcover": ("lc_tree", "lc_shrub", "lc_grass", "lc_crop", "lc_built", "lc_bare"),
    "prior": ("prior_jrc", "prior_wc80", "prior_wc90", "prior_s2pmndwi", "prior_s2pclear"),
    "sarev": ("sarev_d_VV", "sarev_d_VH", "sarev_ratio", "sarev_q10_VV", "sarev_wshare", "sarev_depth"),
    "sarevv": ("sarevv_d_VV", "sarevv_q10_VV", "sarevv_wshare", "sarevv_depth"),
    "s2event": ("s2event_mndwi", "s2event_ndwi", "s2event_clear", "s2event_avail", "s2event_offset"),
    "lfdr": ("lfdr_w",),
    "bgres": tuple(f"bgres_{p}_{pol}" for p in ("r0", "r1", "r2", "spread") for pol in ("VV", "VH")),
    "arres": tuple(f"arres_{p}_{pol}" for p in ("r0", "r1", "r2", "spread") for pol in ("VV", "VH")),
    "diff": ("diff_VV", "diff_VH"),
}
BACKGROUND_LAYERS = {"bgres": "bgq", "arres": "arq"}                  # group -> store layer (inputs/background.py)
EVIDENCE_GROUPS = ("prior", "sarev", "sarevv", "s2event", "lfdr")      # read the 'evidence' layer
ARCHIVE_READERS = ("archive", "sarev", "sarevv")                       # read the archive statistics
EXCLUSIVE = (("sarev", "sarevv"),)                                    # never in one input set
RAW_NAMES = ("post_VV", "post_VH", "archive_mean_VV", "archive_mean_VH", "archive_std_VV", "archive_std_VH")
# Model needs (models.registry.needs mirrors them): the archive frames, the un-normalised dB inputs, the absolute DEM
# (TerraMind's DEM modality)
NEEDS = ("archive_frames", "raw", "dem_abs", "evidence")
# ESA WorldCover classes of each landcover channel (CHANNELS['landcover'] order); FILLED classes (nodata, permanent
# water, herbaceous wetland) take the class of the nearest land pixel
WORLDCOVER_CLASSES: tuple[tuple[int, ...], ...] = ((10, 95), (20,), (30, 100), (40,), (50,), (60, 70))
WORLDCOVER_FILLED = (0, 80, 90)
GEOM_BITS = GEOM_LAYOVER | GEOM_SHADOW
ARCHIVE_LAYERS = ("unified", "placebo")
SOFT_LAYERS = ("terrain", "derived")
HAND_MAX_M = 50.0                      # terrain channel: HAND clipped to [0, 50] m
DEM_MIN_M = -500.0                     # GLO-30 fill values are far below
ARCHIVE_RES_M = 20.0                   # inputs.s1.archive_resolution_m default (unified meta archive_res_m)
TILE_RES_M = 10.0


# ------------------------------------------------------------------ groups and channels
def check_groups(groups: Sequence[str] | str) -> list[str]:
    """The groups as a list; ValueError for unknown, repeated or no groups."""
    if isinstance(groups, str):
        groups = [g for g in groups.replace("+", ",").split(",") if g.strip()]
    out = [str(g).strip() for g in groups]
    unknown = [g for g in out if g not in CHANNELS]
    if unknown:
        raise ValueError(f"unknown input group(s) {unknown} (known: {list(GROUPS)})")
    if len(set(out)) != len(out) or not out:
        raise ValueError(f"input groups must be distinct and non-empty, got {out}")
    for pair in EXCLUSIVE:
        if set(pair) <= set(out):
            raise ValueError(f"input groups {list(pair)} exclude each other")
    return out


def check_chain(chain: str) -> str:
    chain = str(chain or "unified").strip().lower()
    if chain not in CHAINS:
        raise ValueError(f"unknown input chain {chain!r} (unified | native)")
    return chain


def check_needs(needs: Iterable[str] | None) -> set[str]:
    out = {str(n) for n in (needs or ())}
    unknown = sorted(out - set(NEEDS))
    if unknown:
        raise ValueError(f"unknown model needs {unknown} (known: {list(NEEDS)})")
    return out


def channel_names(groups: Sequence[str] | str) -> list[str]:
    """Channel names of the groups in order ('post_VV', 'post_VH', 'pre_VV', ...)."""
    return [name for group in check_groups(groups) for name in CHANNELS[group]]


def group_slices(groups: Sequence[str] | str) -> dict[str, slice]:
    """{group: slice of its channels in x}."""
    out, start = {}, 0
    for group in check_groups(groups):
        out[group] = slice(start, start + len(CHANNELS[group]))
        start += len(CHANNELS[group])
    return out


def required_layers(groups: Sequence[str] | str, chain: str, needs: Iterable[str] | None = (), *,
                    labels: bool = True, archive_layer: str = "unified") -> list[str]:
    """Store layers a tile must have for these groups, chain and model needs (and 'labels' when labels are read),
    in store.LAYERS order. Archive statistics and frames live in the unified (or placebo) layer for either chain;
    the terrain group and the need 'dem_abs' read 'terrain', the landcover group 'landcover'."""
    groups, chain, needs = check_groups(groups), check_chain(chain), check_needs(needs)
    if archive_layer not in ARCHIVE_LAYERS:
        raise ValueError(f"archive layer must be one of {ARCHIVE_LAYERS}, got {archive_layer!r}")
    layers = {chain}                                       # post and valid come from the chain layer
    if set(ARCHIVE_READERS) & set(groups) or needs & {"archive_frames", "raw"}:
        layers.add(archive_layer)
    if set(EVIDENCE_GROUPS) & set(groups) or "evidence" in needs:
        layers.add("evidence")
        layers.add("unified")                              # the smoothed post of the VH - VV anomaly
    if "terrain" in groups or "dem_abs" in needs:
        layers.add("terrain")
    if "optical" in groups:
        layers.add("optical")
    if "landcover" in groups:
        layers.add("landcover")
    for group, layer in BACKGROUND_LAYERS.items():
        if group in groups:
            layers.add(layer)
    if labels:
        layers.add("labels")
    return [layer for layer in LAYERS if layer in layers]


def missing_layers(store, tile: str, layers: Iterable[str]) -> list[str]:
    """The layers of `layers` the tile does not have (file existence only; no label is decoded)."""
    return [layer for layer in layers if not store.has(tile, layer)]


def available_tiles(store, tiles: Iterable[str], groups: Sequence[str] | str, chain: str,
                    needs: Iterable[str] | None = (), *, labels: bool = True, extra_layers: Iterable[str] = (),
                    archive_layer: str = "unified", name: str = "", report: dict | None = None) -> list[str]:
    """The tiles that have every required layer (required_layers + extra_layers), in input order. Logs one line
    with the kept count and, per missing layer, the dropped count by dataset; `report` (a dict) receives
    {'tiles', 'kept', 'dropped', 'missing': {layer: {dataset: n}}, 'without_soft': {layer: n}}."""
    tiles = list(tiles)
    layers = required_layers(groups, chain, needs, labels=labels, archive_layer=archive_layer)
    layers += [layer for layer in extra_layers if layer not in layers]
    unknown = [layer for layer in layers if layer not in LAYERS]
    if unknown:
        raise ValueError(f"unknown layer(s) {unknown}")
    kept: list[str] = []
    missing: dict[str, dict[str, int]] = {}
    soft: dict[str, int] = {}
    for tile in tiles:
        absent = missing_layers(store, tile, layers)
        if absent:
            for layer in absent:
                by_dataset = missing.setdefault(layer, {})
                by_dataset[dataset_of(tile)] = by_dataset.get(dataset_of(tile), 0) + 1
            continue
        kept.append(tile)
        for layer in SOFT_LAYERS:
            if layer not in layers and not store.has(tile, layer):
                soft[layer] = soft.get(layer, 0) + 1
    log = get_logger("data")
    label = f"{name}: " if name else ""
    log.info(f"{label}{len(kept)} of {len(tiles)} tiles have every required layer ({', '.join(layers)})")
    for layer, by_dataset in sorted(missing.items()):
        detail = ", ".join(f"{d} {n}" for d, n in sorted(by_dataset.items()))
        log.warning(f"{label}missing {layer}: {sum(by_dataset.values())} tile(s) dropped ({detail})")
    for layer, n in sorted(soft.items()):
        what = "terrain_valid False, geom 0" if layer == "terrain" else "obs excluded, cover/refwater unknown"
        log.info(f"{label}{n} kept tile(s) have no {layer} layer ({what})")
    if report is not None:
        report.update({"tiles": len(tiles), "kept": len(kept), "dropped": len(tiles) - len(kept),
                       "layers": layers, "missing": missing, "without_soft": soft})
    return kept


# ------------------------------------------------------------------ the archive grid
def _factor(coarse: int, fine: int, factor: float | None) -> float:
    if factor is not None:
        factor = float(factor)
        if not factor > 0:
            raise ValueError(f"upsampling factor must be positive, got {factor}")
        return factor
    if coarse == fine:
        return 1.0
    for f in range(2, 65):                                 # the integer that explains ceil(fine / f) == coarse
        if math.ceil(fine / f) == coarse:
            return float(f)
    return fine / float(coarse)


def _linear_index(coarse: int, fine: int, factor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(lower, upper, fraction) of the bilinear sampling along one axis: fine pixel centre (r + 0.5) sits at coarse
    coordinate (r + 0.5) / f - 0.5, clamped to the coarse grid (edge values replicated)."""
    coord = np.clip((np.arange(fine, dtype=np.float64) + 0.5) / factor - 0.5, 0.0, coarse - 1)
    lower = np.floor(coord).astype(np.int64)
    upper = np.minimum(lower + 1, coarse - 1)
    return lower, upper, (coord - lower).astype(np.float32)


def _interpolate(arr: np.ndarray, axis: int, index: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """Linear interpolation of float32 `arr` along `axis` (two gathers per output pixel)."""
    lower, upper, frac = index
    shape = [1] * arr.ndim
    shape[axis] = -1
    f = frac.reshape(shape)
    return np.take(arr, lower, axis=axis) * (1.0 - f) + np.take(arr, upper, axis=axis) * f


def _nearest_index(coarse: int, fine: int, factor: float) -> np.ndarray:
    return np.clip(np.floor((np.arange(fine, dtype=np.float64) + 0.5) / factor).astype(np.int64), 0, coarse - 1)


def upsample_to(arr: np.ndarray, shape: Sequence[int], nearest: bool = False, *,
                factor: float | Sequence[float] | None = None) -> np.ndarray:
    """(..., h, w) on the archive grid -> (..., H, W) on the tile grid (module docstring).

    nearest: pixel replication (frames, codes; dtype kept). Otherwise float32 bilinear normalised over the finite
    neighbours, NaN where the nearest archive pixel is not finite. `factor` (archive res / tile res, or (fy, fx))
    defaults to the integer f with ceil(H / f) == h, else H / h."""
    arr = np.asarray(arr)
    if arr.ndim < 2:
        raise ValueError(f"upsample_to needs (..., h, w), got shape {arr.shape}")
    height, width = int(shape[0]), int(shape[1])
    h, w = int(arr.shape[-2]), int(arr.shape[-1])
    if h < 1 or w < 1:
        raise ValueError(f"upsample_to: empty source grid {arr.shape}")
    fy, fx = (factor, factor) if factor is None or np.isscalar(factor) else (factor[0], factor[1])
    fy, fx = _factor(h, height, fy), _factor(w, width, fx)
    rows, cols = _nearest_index(h, height, fy), _nearest_index(w, width, fx)
    picked = arr[..., rows[:, None], cols[None, :]]
    if nearest:
        return picked
    values = arr.astype(np.float32, copy=False)
    finite = np.isfinite(values)
    iy, ix = _linear_index(h, height, fy), _linear_index(w, width, fx)
    # normalised (masked) bilinear: interpolate value * mask and mask separably, then divide
    num = _interpolate(_interpolate(np.where(finite, values, np.float32(0.0)), -2, iy), -1, ix)
    den = _interpolate(_interpolate(finite.astype(np.float32), -2, iy), -1, ix)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 1e-6, num / np.maximum(den, np.float32(1e-6)), np.float32(np.nan))
    out[~np.isfinite(picked.astype(np.float32, copy=False))] = np.nan
    return out.astype(np.float32, copy=False)


# ------------------------------------------------------------------ layer readers
def _read(store, tile: str, layer: str, wanted: Sequence[str], *, required: Sequence[str] = ()) -> dict:
    """The arrays of `wanted` the layer holds (plus 'meta'); KeyError naming the tile when a `required` key is
    missing, FileNotFoundError when the layer is."""
    path = store.path(tile, layer)
    if not path.is_file():
        raise FileNotFoundError(f"{tile}: layer {layer!r} not built ({path})")
    present = set(npz_keys(path))
    absent = [k for k in required if k not in present]
    if absent:
        raise KeyError(f"{tile}: layer {layer!r} has no {absent} (has {sorted(present)})")
    return store.read(tile, layer, [k for k in wanted if k in present])


def _check_shape(array: np.ndarray, shape: tuple[int, int], tile: str, what: str) -> np.ndarray:
    if tuple(array.shape[-2:]) != tuple(shape):
        raise ValueError(f"{tile}: {what} has grid {tuple(array.shape[-2:])}, the tile grid is {tuple(shape)}")
    return array


def _float(array: np.ndarray) -> np.ndarray:
    return np.asarray(array, np.float32)


def _grid_res(meta: Mapping) -> float | None:
    grid = meta.get("grid") if isinstance(meta, Mapping) else None
    try:
        return abs(float(grid["transform"][0])) if grid else None
    except (KeyError, TypeError, ValueError, IndexError):
        return None


def archive_factor(meta: Mapping, tile_res: float | None = None) -> float | None:
    """archive_res_m / tile res from a unified (placebo) layer meta; None when the meta does not say (the shapes
    decide then)."""
    res_archive = meta.get("archive_res_m") if isinstance(meta, Mapping) else None
    res_tile = tile_res or _grid_res(meta)
    if res_archive is None:
        return None
    try:
        value = float(res_archive) / float(res_tile or TILE_RES_M)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def read_sar(store, tile: str, chain: str) -> dict[str, np.ndarray]:
    """{'post' (2, H, W), 'pre' (2, H, W) float32 dB NaN invalid, 'valid' (H, W) bool, 'res' (tile res, m)} of a
    chain. A native layer whose SAR is not in dB (meta sar_units, e.g. GF-FloodNet's single-channel GF-3 DN) cannot
    feed the dB [VV, VH] inputs: ValueError naming the units (use the unified chain for such tiles)."""
    chain = check_chain(chain)
    if chain == "unified":
        data = _read(store, tile, "unified", ("post", "post_valid", "pre"), required=("post",))
        post = _float(data["post"])
        flag = data.get("post_valid")
        pre = _float(data["pre"]) if "pre" in data else np.full_like(post, np.nan)
    else:
        data = _read(store, tile, "native", ("post", "valid", "pre"), required=("post",))
        meta = data["meta"] or {}
        units = str(meta.get("sar_units") or "db").strip().lower()
        if units != "db":
            raise ValueError(f"{tile}: the native SAR is in {units} (filled channels {meta.get('valid_channels')}), "
                             "not dB [VV, VH]; the native chain cannot read it (use chain 'unified')")
        post = _float(data["post"])
        flag = data.get("valid")
        stack = np.asarray(data["pre"], np.float32) if "pre" in data else np.zeros((0,) + post.shape, np.float32)
        if stack.ndim == 3:                                 # a single pre image stored as (2, H, W)
            stack = stack[None]
        pre = stack[-1] if stack.shape[0] else np.full_like(post, np.nan)
    if post.ndim != 3 or post.shape[0] != 2:
        raise ValueError(f"{tile}: {chain}.post must be (2, H, W) [VV, VH], got {post.shape}")
    shape = post.shape[-2:]
    pre = _check_shape(pre, shape, tile, f"{chain}.pre")
    valid = np.isfinite(post).all(0)
    if flag is not None:
        valid &= _check_shape(np.asarray(flag), shape, tile, f"{chain} validity").astype(bool)
    post = np.where(valid[None], post, np.nan).astype(np.float32)
    pre = np.where(np.isfinite(pre), pre, np.nan).astype(np.float32)
    return {"post": post, "pre": pre, "valid": valid, "res": _grid_res(data["meta"]) or TILE_RES_M}


def read_archive_stats(store, tile: str, shape: tuple[int, int], *, layer: str = "unified",
                       tile_res: float | None = None) -> np.ndarray:
    """(4, H, W) float32 dB [mean VV, mean VH, std VV, std VH] upsampled bilinear; NaN where stats_depth is 0."""
    if layer not in ARCHIVE_LAYERS:
        raise ValueError(f"archive layer must be one of {ARCHIVE_LAYERS}, got {layer!r}")
    data = _read(store, tile, layer, ("stats", "stats_depth"), required=("stats",))
    stats = _float(data["stats"])
    if stats.ndim != 4 or stats.shape[0] < 2 or stats.shape[1] != 2:
        raise ValueError(f"{tile}: {layer}.stats must be (5, 2, h, w) [mean, std, q10, q50, q90], got {stats.shape}")
    pair = np.concatenate([stats[0], stats[1]], 0)                 # mean VV, mean VH, std VV, std VH
    if "stats_depth" in data:
        depth = np.asarray(data["stats_depth"])
        if depth.shape != stats.shape[-2:]:
            raise ValueError(f"{tile}: {layer}.stats_depth {depth.shape} differs from stats {stats.shape[-2:]}")
        pair = np.where(depth[None] > 0, pair, np.nan)
    return upsample_to(pair, shape, factor=archive_factor(data["meta"], tile_res))


def load_archive_frames(store, tile: str, layer: str = "unified", *, shape: tuple[int, int] | None = None,
                        tile_res: float | None = None, with_days: bool = False):
    """(K, 2, H, W) float32 dB archive frames (dequantised, nearest-upsampled; NaN nodata), K may be 0. `shape`
    defaults to the tile grid; with_days=True returns (frames, days before post (K,) int)."""
    if layer not in ARCHIVE_LAYERS:
        raise ValueError(f"archive layer must be one of {ARCHIVE_LAYERS}, got {layer!r}")
    data = _read(store, tile, layer, ("archive", "archive_days"), required=("archive",))
    quantised = np.asarray(data["archive"])
    if quantised.ndim != 4 or quantised.shape[1] != 2:
        raise ValueError(f"{tile}: {layer}.archive must be (K, 2, h, w), got {quantised.shape}")
    if shape is None:
        shape = tile_shape(store, tile, fallback=data["meta"], coarse=quantised.shape[-2:])
    k = quantised.shape[0]
    if k:
        codes = upsample_to(quantised, shape, nearest=True, factor=archive_factor(data["meta"], tile_res))
        frames = dequantise_db(codes)
    else:
        frames = np.zeros((0, 2, int(shape[0]), int(shape[1])), np.float32)
    days = np.asarray(data.get("archive_days", np.full(k, -1)), np.int64).reshape(-1)
    if days.size != k:
        days = np.full(k, -1, np.int64)
    return (frames, days) if with_days else frames


def tile_shape(store, tile: str, *, fallback: Mapping | None = None,
               coarse: Sequence[int] | None = None) -> tuple[int, int]:
    """The tile grid shape: native meta grid, else a layer meta grid, else twice the archive grid."""
    try:
        return tuple(store.grid(tile).shape)
    except (OSError, KeyError, ValueError):
        pass
    grid = (fallback or {}).get("grid") if isinstance(fallback, Mapping) else None
    if grid and "height" in grid and "width" in grid:
        return int(grid["height"]), int(grid["width"])
    if coarse is not None:
        return int(coarse[0]) * 2, int(coarse[1]) * 2
    raise ValueError(f"{tile}: no grid to size the archive frames")


def read_terrain(store, tile: str, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """{'dem' (m minus the tile median), 'dem_abs' (absolute m, the stored GLO-30 heights), 'dem_median' (scalar),
    'slope', 'hand', 'relief', 'terrain_valid', 'geom' (H, W) uint8 layover / shadow bits (0 when the layer has no
    geom)}; dem and dem_abs are NaN where the DEM is not finite or <= DEM_MIN_M. NaN everywhere, geom 0 and
    terrain_valid False without a terrain layer. A geom with bits other than layover / shadow is refused."""
    nan = np.full(shape, np.nan, np.float32)
    if not store.has(tile, "terrain"):
        return {"dem": nan, "dem_abs": nan.copy(), "dem_median": np.float32(np.nan), "slope": nan.copy(),
                "hand": nan.copy(), "relief": nan.copy(), "terrain_valid": np.zeros(shape, bool),
                "geom": np.zeros(shape, np.uint8), "present": False}
    data = _read(store, tile, "terrain", ("dem", "slope", "hand", "relief", "geom"))
    arrays = {}
    for key in ("dem", "slope", "hand", "relief"):
        arrays[key] = (_check_shape(_float(data[key]), shape, tile, f"terrain.{key}").copy() if key in data
                       else nan.copy())
    dem, hand = arrays["dem"], arrays["hand"]
    dem[~np.isfinite(dem) | (dem <= DEM_MIN_M)] = np.nan
    hand[~np.isfinite(hand) | (hand < 0)] = np.nan
    finite = np.isfinite(dem)
    median = np.float32(np.median(dem[finite])) if finite.any() else np.float32(np.nan)
    arrays["dem_abs"] = dem.astype(np.float32, copy=True)
    arrays["dem"] = (dem - median).astype(np.float32) if finite.any() else dem
    arrays["dem_median"] = median
    arrays["terrain_valid"] = np.isfinite(arrays["dem"]) & np.isfinite(arrays["slope"]) & np.isfinite(hand)
    if "geom" in data:
        geom = np.asarray(_check_shape(np.asarray(data["geom"]), shape, tile, "terrain.geom"))
        if not np.issubdtype(geom.dtype, np.integer):
            raise ValueError(f"{tile}: terrain.geom must hold integer bit flags, got dtype {geom.dtype}")
        geom = geom.astype(np.int64)
        outside = (geom < 0) | ((geom & ~GEOM_BITS) != 0)
        if outside.any():
            bad = np.unique(geom[outside])[:8].tolist()
            raise ValueError(f"{tile}: terrain.geom holds values {bad} outside the layover ({GEOM_LAYOVER}) / "
                             f"shadow ({GEOM_SHADOW}) bits")
        arrays["geom"] = geom.astype(np.uint8)
    else:
        arrays["geom"] = np.zeros(shape, np.uint8)
    arrays["present"] = True
    return arrays


def read_derived(store, tile: str, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """{'dprime' (VV d', NaN invalid), 'dprime_vh' (VH d', NaN invalid or when only VV is stored), 'obs', 'cover',
    'refwater'} with neutral values without a derived layer (obs excluded, cover unknown, refwater unknown).
    derived.dprime must be (2, H, W) [VV, VH] (or (H, W) / (1, H, W): VV only)."""
    if not store.has(tile, "derived"):
        nan = np.full(shape, np.nan, np.float32)
        return {"dprime": nan, "dprime_vh": nan.copy(), "obs": np.full(shape, OBS_EXCLUDED, np.uint8),
                "cover": np.full(shape, COVER_UNKNOWN, np.uint8), "refwater": np.full(shape, 255, np.uint8),
                "present": False}
    data = _read(store, tile, "derived", ("dprime", "obs", "cover", "refwater"))
    out: dict = {"present": True}
    if "dprime" in data:
        dprime = _check_shape(_float(data["dprime"]), shape, tile, "derived.dprime")
        if dprime.ndim == 2:
            dprime = dprime[None]
        if dprime.ndim != 3 or dprime.shape[0] not in (1, 2):
            raise ValueError(f"{tile}: derived.dprime must be (2, H, W) [VV, VH], got {dprime.shape}")
        out["dprime"] = np.where(np.isfinite(dprime[0]), dprime[0], np.nan).astype(np.float32)
        out["dprime_vh"] = (np.where(np.isfinite(dprime[1]), dprime[1], np.nan).astype(np.float32)
                            if dprime.shape[0] > 1 else np.full(shape, np.nan, np.float32))
    else:
        out["dprime"] = np.full(shape, np.nan, np.float32)
        out["dprime_vh"] = np.full(shape, np.nan, np.float32)
    for key, fill in (("obs", OBS_EXCLUDED), ("cover", COVER_UNKNOWN), ("refwater", 255)):
        out[key] = (_check_shape(np.asarray(data[key]), shape, tile, f"derived.{key}").astype(np.uint8)
                    if key in data else np.full(shape, fill, np.uint8))
    return out


def read_optical(store, tile: str, shape: tuple[int, int]) -> np.ndarray:
    """(6, H, W) float32 reflectance [B02, B03, B04, B08, B11, B12]; NaN where s2_valid is 0."""
    data = _read(store, tile, "optical", ("s2", "s2_valid"), required=("s2",))
    s2 = _check_shape(_float(data["s2"]), shape, tile, "optical.s2")
    if s2.ndim != 3 or s2.shape[0] != len(CHANNELS["optical"]):
        raise ValueError(f"{tile}: optical.s2 must be ({len(CHANNELS['optical'])}, H, W), got {s2.shape}")
    s2 = np.where(np.isfinite(s2), s2, np.nan)
    if "s2_valid" in data:
        s2 = np.where(_check_shape(np.asarray(data["s2_valid"]), shape, tile, "optical.s2_valid")[None] > 0, s2,
                      np.nan)
    return s2.astype(np.float32)


def landcover_onehot(worldcover: np.ndarray, *, tile: str = "") -> np.ndarray:
    """(6, H, W) float32 one-hot landcover channels (CHANNELS['landcover']) from ESA WorldCover classes (H, W)
    (module docstring): WORLDCOVER_FILLED pixels (nodata, water, wetland) take the class of the nearest land pixel
    (Euclidean distance on the pixel grid, scipy's deterministic tie order); a tile without any land pixel is all
    zero. A class value outside the ESA legend raises ValueError (naming `tile`)."""
    wc = np.asarray(worldcover)
    if wc.ndim != 2:
        raise ValueError(f"{tile}: landcover.worldcover must be (H, W), got {wc.shape}")
    if not np.issubdtype(wc.dtype, np.integer):
        raise ValueError(f"{tile}: landcover.worldcover must hold integer classes, got dtype {wc.dtype}")
    wc = wc.astype(np.int64)
    index = np.full(wc.shape, -1, np.int64)
    for channel, classes in enumerate(WORLDCOVER_CLASSES):
        index[np.isin(wc, classes)] = channel
    filled = np.isin(wc, WORLDCOVER_FILLED)
    unknown = (index < 0) & ~filled
    if unknown.any():
        raise ValueError(f"{tile}: landcover.worldcover holds classes {np.unique(wc[unknown])[:8].tolist()} outside "
                         "the ESA WorldCover legend (0, 10, 20, ..., 100)")
    out = np.zeros((len(WORLDCOVER_CLASSES),) + wc.shape, np.float32)
    land = index >= 0
    if not land.any():
        return out
    if filled.any():
        from scipy.ndimage import distance_transform_edt
        # indices of the nearest land pixel (zero of the input) for every pixel; land pixels map onto themselves
        nearest = distance_transform_edt(~land, return_distances=False, return_indices=True)
        index = index[nearest[0], nearest[1]]
    for channel in range(len(WORLDCOVER_CLASSES)):
        out[channel] = index == channel
    return out


def read_landcover(store, tile: str, shape: tuple[int, int]) -> np.ndarray:
    """(6, H, W) float32 one-hot landcover channels from landcover.worldcover (landcover_onehot); NaN channels
    without a landcover layer. The layer is stored on the tile grid (inputs/terrain.py resamples WorldCover nearest
    onto it); a layer on another grid is refused."""
    if not store.has(tile, "landcover"):
        return np.full((len(CHANNELS["landcover"]),) + tuple(shape), np.nan, np.float32)
    data = _read(store, tile, "landcover", ("worldcover",), required=("worldcover",))
    worldcover = _check_shape(np.asarray(data["worldcover"]), shape, tile, "landcover.worldcover")
    return landcover_onehot(worldcover, tile=tile)


ARCHIVE_DEPTH_FULL = 12.0              # sarev_depth = valid archive frames / 12 (the stored archive)
EVIDENCE_FLOAT = ("wshare", "s2_mndwi", "s2_ndwi", "s2_pre_mndwi", "lfdr_w")
EVIDENCE_CODES = ("jrc", "r3", "rung", "s2_clear", "s2_pre_clear")


def read_evidence(store, tile: str, shape: tuple[int, int]) -> dict:
    """The evidence layer's arrays (inputs/evidence.py) as float32 (NaN no data) / uint8 codes (255 no data), plus
    'meta' and 'present'; all no-data without the layer."""
    if not store.has(tile, "evidence"):
        out: dict = {k: np.full(shape, np.nan, np.float32) for k in EVIDENCE_FLOAT}
        out.update({k: np.full(shape, 255, np.uint8) for k in EVIDENCE_CODES})
        out.update({"meta": {}, "present": False})
        return out
    data = _read(store, tile, "evidence", EVIDENCE_FLOAT + EVIDENCE_CODES, required=("rung",))
    out = {"meta": data.get("meta") or {}, "present": True}
    for key in EVIDENCE_FLOAT:
        out[key] = (_check_shape(_float(data[key]), shape, tile, f"evidence.{key}").copy() if key in data
                    else np.full(shape, np.nan, np.float32))
    for key in EVIDENCE_CODES:
        out[key] = (_check_shape(np.asarray(data[key]).astype(np.uint8), shape, tile, f"evidence.{key}")
                    if key in data else np.full(shape, 255, np.uint8))
    return out


def read_archive_extra(store, tile: str, shape: tuple[int, int], *, layer: str = "unified",
                       tile_res: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(archive q10 VV dB, archive depth / ARCHIVE_DEPTH_FULL) on the tile grid; NaN where stats_depth is 0."""
    data = _read(store, tile, layer, ("stats", "stats_depth"), required=("stats",))
    stats = _float(data["stats"])
    if stats.ndim != 4 or stats.shape[0] < 3 or stats.shape[1] != 2:
        raise ValueError(f"{tile}: {layer}.stats must be (5, 2, h, w) [mean, std, q10, q50, q90], got {stats.shape}")
    factor = archive_factor(data["meta"], tile_res)
    depth = np.asarray(data["stats_depth"], np.float32) if "stats_depth" in data else \
        np.full(stats.shape[-2:], ARCHIVE_DEPTH_FULL, np.float32)
    q10 = np.where(depth > 0, stats[2, 0], np.nan)
    q10 = upsample_to(q10[None], shape, factor=factor)[0]
    depth_up = upsample_to(depth[None], shape, nearest=True, factor=factor)[0].astype(np.float32)
    return q10, depth_up / ARCHIVE_DEPTH_FULL


def read_post_smooth(store, tile: str, shape: tuple[int, int], post: np.ndarray, smooth_px: int = 5) -> np.ndarray:
    """(2, H, W) the unified layer's smoothed post (post_smooth), else a boxcar of `post` (labels.observability)."""
    if store.has(tile, "unified"):
        data = store.read(tile, "unified", ["post_smooth"])
        if "post_smooth" in data:
            return _check_shape(_float(data["post_smooth"]), shape, tile, "unified.post_smooth")
    from ..labels.observability import boxcar_db
    return boxcar_db(post, smooth_px)


def prior_group(ev: Mapping, worldcover: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    """(5, H, W) CHANNELS['prior'] (module docstring)."""
    jrc = np.where(ev["jrc"] == 255, np.nan, ev["jrc"].astype(np.float32) / 100.0)
    if worldcover is None:
        wc80 = wc90 = np.full(shape, np.nan, np.float32)
    else:
        wc80 = (worldcover == 80).astype(np.float32)
        wc90 = (worldcover == 90).astype(np.float32)
    clear = (ev["s2_pre_clear"] == 1).astype(np.float32)
    mndwi = np.where(ev["s2_pre_clear"] == 1, ev["s2_pre_mndwi"], np.nan)
    return np.stack([jrc, wc80, wc90, mndwi, clear]).astype(np.float32)


def sarev_group(derived: Mapping, post_smooth: np.ndarray, stats: np.ndarray, q10: np.ndarray, depth: np.ndarray,
                ev: Mapping, *, vh: bool = True) -> np.ndarray:
    """(6, H, W) CHANNELS['sarev'] or (4, H, W) CHANNELS['sarevv'] (vh False); stats = read_archive_stats."""
    with np.errstate(invalid="ignore"):
        ratio = (post_smooth[1] - post_smooth[0]) - (stats[1] - stats[0])
    parts = [derived["dprime"]] + ([derived["dprime_vh"], ratio] if vh else []) + [q10, ev["wshare"], depth]
    return np.stack(parts).astype(np.float32)


def s2event_group(ev: Mapping, shape: tuple[int, int]) -> np.ndarray:
    """(5, H, W) CHANNELS['s2event'] (module docstring)."""
    clear = ev["s2_clear"] == 1
    avail = (ev["s2_clear"] != 255).astype(np.float32)
    offset = (ev.get("meta") or {}).get("s2_offset_days")
    try:
        off = float(offset)
    except (TypeError, ValueError):
        off = np.nan
    off_map = np.where(avail > 0, np.float32(off), np.nan).astype(np.float32)
    return np.stack([np.where(clear, ev["s2_mndwi"], np.nan), np.where(clear, ev["s2_ndwi"], np.nan),
                     clear.astype(np.float32), avail, off_map]).astype(np.float32)


def terrain_group(terrain: Mapping[str, np.ndarray]) -> np.ndarray:
    """(4, H, W) [dem - median, slope, HAND clipped to [0, 50], relief] from read_terrain()."""
    hand = np.clip(terrain["hand"], 0.0, HAND_MAX_M)
    return np.stack([terrain["dem"], terrain["slope"], hand, terrain["relief"]]).astype(np.float32)


def read_tile(store, tile: str, groups: Sequence[str] | str, chain: str, *, needs: Iterable[str] | None = (),
              archive_layer: str = "unified", archive_tile: str | None = None) -> dict:
    """Everything the dataset needs from one tile except the labels (the batch contract before cropping):
    x (C, H, W) float32 un-normalised NaN invalid, valid, names, the terrain arrays (dem, dem_abs, dem_median, hand,
    slope, relief, terrain_valid, geom (H, W) uint8 bits), the derived arrays (dprime and dprime_vh (VV / VH d', NaN
    invalid), dprime_valid, dprime_vh_valid, obs, cover, refwater), and, by need, raw (6, H, W), frames
    (K, 2, H, W) with frame_days, and (need 'evidence') the evidence layer's rung and r3 (uint8, 255 no data) and
    lfdr_w (float32, NaN no data).

    The terrain group and the need 'dem_abs' refuse a tile without the terrain layer, the landcover group one without
    the landcover layer (FileNotFoundError; available_tiles drops such tiles first).
    archive_layer / archive_tile: the archive statistics and frames come from that layer ('placebo': the
    wrong-orbit archive) of that tile (a placebo donor; its archive grid is mapped onto this tile's grid)."""
    groups, chain, needs = check_groups(groups), check_chain(chain), check_needs(needs)
    if ("terrain" in groups or "dem_abs" in needs) and not store.has(tile, "terrain"):
        raise FileNotFoundError(f"{tile}: layer 'terrain' not built (needed by the terrain group / absolute DEM)")
    if "landcover" in groups and not store.has(tile, "landcover"):
        raise FileNotFoundError(f"{tile}: layer 'landcover' not built (needed by the landcover group)")
    wants_evidence = bool(set(EVIDENCE_GROUPS) & set(groups)) or "evidence" in needs
    if wants_evidence and not store.has(tile, "evidence"):
        raise FileNotFoundError(f"{tile}: layer 'evidence' not built (python -m obsflood prepare inputs evidence)")
    sar = read_sar(store, tile, chain)
    shape = tuple(sar["valid"].shape)
    source = archive_tile or tile
    stats = None
    if set(ARCHIVE_READERS) & set(groups) or "raw" in needs:
        stats = read_archive_stats(store, source, shape, layer=archive_layer, tile_res=sar["res"])
    terrain = read_terrain(store, tile, shape)
    derived = read_derived(store, tile, shape)
    ev = read_evidence(store, tile, shape) if wants_evidence else None
    parts = []
    for group in groups:
        if group == "post":
            parts.append(sar["post"])
        elif group == "pre":
            parts.append(sar["pre"])
        elif group == "archive":
            parts.append(stats)
        elif group == "terrain":
            parts.append(terrain_group(terrain))
        elif group == "optical":
            parts.append(read_optical(store, tile, shape))
        elif group == "landcover":
            parts.append(read_landcover(store, tile, shape))
        elif group == "prior":
            wc = None
            if store.has(tile, "landcover"):
                wc = np.asarray(_check_shape(np.asarray(_read(store, tile, "landcover", ("worldcover",),
                                                              required=("worldcover",))["worldcover"]),
                                             shape, tile, "landcover.worldcover"))
            parts.append(prior_group(ev, wc, shape))
        elif group in ("sarev", "sarevv"):
            q10, depth = read_archive_extra(store, source, shape, layer=archive_layer, tile_res=sar["res"])
            post_smooth = read_post_smooth(store, tile, shape, sar["post"])
            parts.append(sarev_group(derived, post_smooth, stats, q10, depth, ev, vh=group == "sarev"))
        elif group == "s2event":
            parts.append(s2event_group(ev, shape))
        elif group == "lfdr":
            parts.append(ev["lfdr_w"][None].astype(np.float32))
        elif group in BACKGROUND_LAYERS:
            from ..inputs.background import residual_group
            parts.append(residual_group(store, tile, shape, sar["post"], layer=BACKGROUND_LAYERS[group],
                                        tile_res=sar["res"]))
        elif group == "diff":
            parts.append((sar["post"] - sar["pre"]).astype(np.float32))
        else:                                               # check_groups admits only CHANNELS groups
            raise ValueError(f"input group {group!r} has no reader")
    out = {"x": np.concatenate(parts, 0).astype(np.float32), "valid": sar["valid"], "names": channel_names(groups),
           "post": sar["post"], **{k: terrain[k] for k in ("dem", "dem_abs", "dem_median", "hand", "slope", "relief",
                                                          "terrain_valid", "geom")}}
    out.update({k: derived[k] for k in ("dprime", "dprime_vh", "obs", "cover", "refwater")})
    out["dprime_valid"] = np.isfinite(derived["dprime"])
    out["dprime_vh_valid"] = np.isfinite(derived["dprime_vh"])
    out["layers"] = {"terrain": bool(terrain["present"]), "derived": bool(derived["present"])}
    if "evidence" in needs:
        out["rung"] = ev["rung"]
        out["r3"] = ev["r3"]
        out["lfdr_w"] = ev["lfdr_w"]
    if "raw" in needs:
        out["raw"] = np.concatenate([sar["post"], stats], 0).astype(np.float32)
    if "archive_frames" in needs:
        frames, days = load_archive_frames(store, source, archive_layer, shape=shape, tile_res=sar["res"],
                                           with_days=True)
        out["frames"], out["frame_days"] = frames, days
    return out


def load_inputs(store, tile: str, groups: Sequence[str] | str, chain: str, *, archive_layer: str = "unified",
                archive_tile: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(x (C, H, W) float32 NaN invalid, valid (H, W) bool) of the groups (channel order: channel_names(groups))."""
    data = read_tile(store, tile, groups, chain, archive_layer=archive_layer, archive_tile=archive_tile)
    return data["x"], data["valid"]
