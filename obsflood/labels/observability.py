"""Observability of each pixel from the SAR alone (label-free): d', the obs stratum, land cover and the declared
reference water R. Writes the 'derived' layer.

d' (per polarisation)  = (archive mean - post) / max(archive std, std_floor) in dB: how many archive standard
                         deviations the post acquisition is darker than the pixel's normal state. The archive
                         statistics live on the archive grid (20 m) and are upsampled bilinearly to the tile grid
                         (data.inputs.upsample_to); the post is the chain's smoothed post (unified.post_smooth,
                         a labels.dprime.smooth_px boxcar in linear power) or, when absent, smoothed here alike.
obs (schema.OBS_*)     excluded where the geometry mask flags layover or shadow (terrain.geom != 0), where the
                         archive is shorter than inputs.s1.min_archive_frames (stats_depth, nearest-upsampled), where
                         the post is invalid or d' is not finite; else visible (d' >= visible), ambiguous
                         (hidden <= d' < visible), hidden (d' < hidden). The stratum uses labels.dprime.polarisation.
cover (schema.COVER_*) canopy (WorldCover 10, 95), built (50), unknown (0 = nodata or no landcover layer), open (rest).
refwater R             from the stored archive frames (dequantised, 3 x 3 boxcar in linear power unless already
                         smoothed): a frame calls a pixel water when VV < vv_db and VH < vh_db; R = 1 when the water
                         share of the valid frames is >= fraction, 0 otherwise, 255 with fewer than min_frames valid
                         frames; computed on the archive grid and nearest-upsampled.
Provenance: the derived meta records what it was computed from (meta['inputs']: a content fingerprint of the
unified, terrain and landcover layers read from their zip directories, and a digest of the derivation parameters).
run_derive re-derives a tile whose record is missing or differs from its current inputs (a forced refetch, a terrain
rebuild, a new landcover layer, changed labels.dprime / reference_water settings), so the strata never silently
describe an older post acquisition.
No label is read: the store used here carries no label guard, so any label access would raise. Console messages
never name a tile of a sealed role (T1, T2, QUARANTINE) or of the measurement seal's scope record
(store.reporting_roles: role SEAL): its failures are logged as dataset, role, a counter and the exception type; the
full record stays in build/derive_errors.jsonl, except for a measurement-seal tile (an empty tile and the exception
type only).
"""
from __future__ import annotations

import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from ..config import ConfigError, get
from ..console import banner, get_logger, human_time, log_table, progress, quiet_worker, stage
from ..io import append_jsonl, dumps, now_iso, sha256_bytes
from ..native import failure_from_text, is_environment_error
from ..schema import (COVER_BUILT, COVER_CANOPY, COVER_OTHER, COVER_UNKNOWN, DPRIME_HIDDEN, DPRIME_VISIBLE,
                      LABEL_READABLE_ROLES, OBS_AMBIGUOUS, OBS_EXCLUDED, OBS_HIDDEN, OBS_NAMES, OBS_VISIBLE, ROLES,
                      WORLDCOVER_BUILT, WORLDCOVER_CANOPY, dataset_of)
from ..store import TileStore, dequantise_db

log = get_logger("labels")
POLARISATIONS = ("VV", "VH")
DERIVE_ROLES = LABEL_READABLE_ROLES                 # DEV, COMPARE, XSENSOR (T1 by the sealed stage, label-free)
SEALED_ROLES = ("T1", "T2", "QUARANTINE")          # never named on the console
PROVENANCE_LAYERS = ("unified", "terrain", "landcover")
TILE_RES_M = 10.0
DEFAULTS = {"polarisation": "VV", "smooth_px": 5, "visible": DPRIME_VISIBLE, "hidden": DPRIME_HIDDEN,
            "std_floor": 0.5, "min_archive_frames": 12, "vv_db": -16.0, "vh_db": -23.0, "min_frames": 6,
            "fraction": 0.5, "ref_smooth_px": 3, "require_terrain": True}
POLICY = ("d' = (archive mean - post) / max(archive std, std_floor) dB; archive stats bilinear to the tile grid; "
          "post boxcar in linear power; obs excluded where geom != 0, stats_depth < min_archive_frames, post "
          "invalid or d' not finite; visible d' >= visible, ambiguous >= hidden, hidden below")


# ------------------------------------------------------------------ parameters
def derive_params(cfg: Mapping | None) -> dict:
    """The derivation parameters from the config (labels.dprime, labels.reference_water, inputs.s1), validated."""
    cfg = cfg or {}
    p = {
        "polarisation": str(get(cfg, "labels.dprime.polarisation", DEFAULTS["polarisation"])).upper(),
        "smooth_px": int(get(cfg, "labels.dprime.smooth_px", DEFAULTS["smooth_px"]) or 1),
        "visible": float(get(cfg, "labels.dprime.visible", DEFAULTS["visible"])),
        "hidden": float(get(cfg, "labels.dprime.hidden", DEFAULTS["hidden"])),
        "std_floor": float(get(cfg, "labels.dprime.std_floor", DEFAULTS["std_floor"])),
        "min_archive_frames": int(get(cfg, "inputs.s1.min_archive_frames", DEFAULTS["min_archive_frames"])),
        "vv_db": float(get(cfg, "labels.reference_water.vv_db", DEFAULTS["vv_db"])),
        "vh_db": float(get(cfg, "labels.reference_water.vh_db", DEFAULTS["vh_db"])),
        "min_frames": int(get(cfg, "labels.reference_water.min_frames", DEFAULTS["min_frames"])),
        "fraction": float(get(cfg, "labels.reference_water.fraction", DEFAULTS["fraction"])),
        "ref_smooth_px": int(get(cfg, "labels.reference_water.smooth_px", DEFAULTS["ref_smooth_px"]) or 1),
        "require_terrain": bool(get(cfg, "labels.derive.require_terrain", DEFAULTS["require_terrain"])),
    }
    if p["polarisation"] not in POLARISATIONS:
        raise ConfigError(f"labels.dprime.polarisation must be VV or VH, got {p['polarisation']!r}")
    if p["smooth_px"] < 1 or p["ref_smooth_px"] < 1:
        raise ConfigError("labels.dprime.smooth_px and labels.reference_water.smooth_px must be >= 1")
    if not p["hidden"] <= p["visible"]:
        raise ConfigError(f"labels.dprime.hidden ({p['hidden']}) must not exceed visible ({p['visible']})")
    if not p["std_floor"] > 0:
        raise ConfigError("labels.dprime.std_floor must be positive")
    if p["min_frames"] < 1 or not 0.0 < p["fraction"] <= 1.0:
        raise ConfigError("labels.reference_water: min_frames >= 1 and 0 < fraction <= 1 required")
    if p["min_archive_frames"] < 0:
        raise ConfigError("inputs.s1.min_archive_frames must be >= 0")
    return p


# ------------------------------------------------------------------ array helpers
def boxcar_db(db: np.ndarray, size: int) -> np.ndarray:
    """A size x size mean of (..., H, W) dB values in linear power over the finite neighbours, back to dB. Invalid
    (NaN) pixels stay NaN; edges average what exists."""
    db = np.asarray(db, np.float32)
    if size <= 1:
        return db.copy()
    from scipy.ndimage import uniform_filter
    finite = np.isfinite(db)
    power = np.where(finite, np.power(10.0, np.where(finite, db, 0.0) / 10.0), 0.0).astype(np.float64)
    window = (1,) * (db.ndim - 2) + (int(size), int(size))
    num = uniform_filter(power, size=window, mode="constant", cval=0.0)
    den = uniform_filter(finite.astype(np.float64), size=window, mode="constant", cval=0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 10.0 * np.log10(np.where(den > 1e-9, num / np.maximum(den, 1e-12), np.nan))
    out[~finite] = np.nan
    return out.astype(np.float32)


def _upsample(arr: np.ndarray, shape: tuple[int, int], nearest: bool, factor: float | None) -> np.ndarray:
    from ..data.inputs import upsample_to
    return upsample_to(arr, shape, nearest, factor=factor)


def archive_smoothing(meta: Mapping) -> int:
    """The boxcar size the input chain already applied to the stored archive frames, as the unified meta records
    it (meta['smoothing']['archive_smooth_px'] or meta['archive_smooth_px']); 0 when not recorded (the derivation
    smooths them then)."""
    smoothing = meta.get("smoothing") if isinstance(meta.get("smoothing"), Mapping) else {}
    for value in (smoothing.get("archive_smooth_px"), meta.get("archive_smooth_px")):
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            return 0
    return 0


def cover_from_worldcover(worldcover: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    """schema.COVER_* codes from ESA WorldCover classes (None: every pixel unknown)."""
    if worldcover is None:
        return np.full(shape, COVER_UNKNOWN, np.uint8)
    wc = np.asarray(worldcover)
    if wc.shape != tuple(shape):
        raise ValueError(f"landcover worldcover has shape {wc.shape}, the tile grid is {tuple(shape)}")
    out = np.full(shape, COVER_OTHER, np.uint8)
    out[np.isin(wc, WORLDCOVER_CANOPY)] = COVER_CANOPY
    out[np.isin(wc, WORLDCOVER_BUILT)] = COVER_BUILT
    out[wc == 0] = COVER_UNKNOWN
    return out


def reference_water(archive_db: np.ndarray, params: Mapping) -> np.ndarray:
    """R (h, w) uint8 from archive frames (K, 2, h, w) dB (NaN nodata): 1 water, 0 not, 255 too few valid frames."""
    frames = np.asarray(archive_db, np.float32)
    if frames.ndim != 4 or frames.shape[1] != 2:
        raise ValueError(f"archive frames must be (K, 2, h, w), got {frames.shape}")
    shape = frames.shape[-2:]
    if frames.shape[0] == 0:
        return np.full(shape, 255, np.uint8)
    vv, vh = frames[:, 0], frames[:, 1]
    valid = np.isfinite(vv) & np.isfinite(vh)
    with np.errstate(invalid="ignore"):
        water = valid & (vv < params["vv_db"]) & (vh < params["vh_db"])
    n_valid = valid.sum(0)
    n_water = water.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(n_valid > 0, n_water / np.maximum(n_valid, 1), 0.0)
    out = (share >= params["fraction"]).astype(np.uint8)
    out[n_valid < params["min_frames"]] = 255
    return out


def derive_arrays(unified: Mapping, terrain: Mapping | None, landcover: Mapping | None,
                  params: Mapping, *, tile_res: float = TILE_RES_M) -> tuple[dict, dict]:
    """The 'derived' arrays and meta from layer contents (dicts as TileStore.read returns them).

    unified: post (2, H, W) dB, optional post_valid, stats (5, 2, h, w), stats_depth (h, w), optional archive
    (K, 2, h, w) quantised and meta; terrain: geom (H, W) (or None when not required); landcover: worldcover (H, W)."""
    post = np.asarray(unified["post"], np.float32)
    if post.ndim != 3 or post.shape[0] != 2:
        raise ValueError(f"unified.post must be (2, H, W) [VV, VH], got {post.shape}")
    shape = tuple(post.shape[-2:])
    meta_in = dict(unified.get("meta") or {})
    stats = np.asarray(unified["stats"], np.float32)
    if stats.ndim != 4 or stats.shape[:2] != (5, 2):
        raise ValueError(f"unified.stats must be (5, 2, h, w) [mean, std, q10, q50, q90], got {stats.shape}")
    coarse = tuple(stats.shape[-2:])
    depth = np.asarray(unified.get("stats_depth", np.zeros(coarse, np.uint8)))
    if depth.shape != coarse:
        raise ValueError(f"unified.stats_depth {depth.shape} differs from the stats grid {coarse}")
    factor = None
    if meta_in.get("archive_res_m"):
        factor = float(meta_in["archive_res_m"]) / float(tile_res or TILE_RES_M)
    valid = np.isfinite(post).all(0)
    if "post_valid" in unified and unified["post_valid"] is not None:
        flag = np.asarray(unified["post_valid"])
        if flag.shape != shape:
            raise ValueError(f"unified.post_valid {flag.shape} differs from post {shape}")
        valid &= flag.astype(bool)
    post = np.where(valid[None], post, np.nan)
    if unified.get("post_smooth") is not None:                  # the chain stores the smoothed post beside it
        smoothed = np.asarray(unified["post_smooth"], np.float32)
        if smoothed.shape != post.shape:
            raise ValueError(f"unified.post_smooth {smoothed.shape} differs from post {post.shape}")
        smoothed = np.where(valid[None], smoothed, np.nan)
        chain_px = (meta_in.get("smoothing") or {}).get("post_smooth_px") if isinstance(meta_in.get("smoothing"),
                                                                                        Mapping) else None
        post_note = f"unified.post_smooth ({chain_px or '?'} px)"
        if chain_px is not None and int(chain_px) != params["smooth_px"]:
            post_note += f"; differs from labels.dprime.smooth_px {params['smooth_px']}"
    else:
        smoothed = boxcar_db(post, params["smooth_px"])
        post_note = f"derive boxcar {params['smooth_px']} px"

    mean = np.where(depth[None] > 0, stats[0], np.nan)
    std = np.where(depth[None] > 0, stats[1], np.nan)
    mean_f = _upsample(mean, shape, False, factor)
    std_f = _upsample(std, shape, False, factor)
    depth_f = _upsample(depth, shape, True, factor)
    with np.errstate(invalid="ignore", divide="ignore"):
        dprime = (mean_f - smoothed) / np.maximum(std_f, params["std_floor"])
    dprime = np.where(np.isfinite(dprime), dprime, np.nan).astype(np.float32)

    if terrain is not None and terrain.get("geom") is not None:
        geom = np.asarray(terrain["geom"])
        if geom.shape != shape:
            raise ValueError(f"terrain.geom {geom.shape} differs from the tile grid {shape}")
        geom_note = "terrain.geom"
    else:
        if params.get("require_terrain", True):
            raise ValueError("terrain layer with 'geom' is required (labels.derive.require_terrain)")
        geom = np.zeros(shape, np.uint8)
        geom_note = "missing (not excluded)"
    pol = POLARISATIONS.index(params["polarisation"])
    d = dprime[pol]
    excl_geom = geom != 0
    excl_depth = depth_f < params["min_archive_frames"]
    excl_post = ~valid
    excl_nan = ~np.isfinite(d)
    excluded = excl_geom | excl_depth | excl_post | excl_nan
    obs = np.full(shape, OBS_HIDDEN, np.uint8)
    with np.errstate(invalid="ignore"):
        obs[d >= params["hidden"]] = OBS_AMBIGUOUS
        obs[d >= params["visible"]] = OBS_VISIBLE
    obs[excluded] = OBS_EXCLUDED

    worldcover = None if landcover is None else landcover.get("worldcover")
    cover = cover_from_worldcover(worldcover, shape)

    archive = unified.get("archive")
    if archive is not None and np.asarray(archive).ndim == 4 and np.asarray(archive).shape[0] > 0:
        quantised = np.asarray(archive)
        if tuple(quantised.shape[-2:]) != coarse or quantised.shape[1] != 2:
            raise ValueError(f"unified.archive {quantised.shape} does not match the archive grid (K, 2) + {coarse}")
        frames = dequantise_db(quantised)
        archive_px = archive_smoothing(meta_in)
        if archive_px <= 1:
            frames = boxcar_db(frames, params["ref_smooth_px"])
        ref_coarse = reference_water(frames, params)
        ref_note = (f"input chain ({archive_px} px)" if archive_px > 1
                    else f"derive boxcar {params['ref_smooth_px']} px")
        n_frames = int(quantised.shape[0])
    else:
        ref_coarse = np.full(coarse, 255, np.uint8)
        ref_note, n_frames = "no archive frames", 0
    refwater = _upsample(ref_coarse, shape, True, factor).astype(np.uint8)

    n = float(obs.size) or 1.0
    shares = {OBS_NAMES[k]: float((obs == k).sum() / n) for k in sorted(OBS_NAMES)}
    arrays = {"dprime": dprime.astype(np.float16), "obs": obs, "cover": cover.astype(np.uint8),
              "refwater": refwater}
    meta = {"policy": POLICY, "label_free": True, "polarisation": params["polarisation"],
            "thresholds": {"visible": params["visible"], "hidden": params["hidden"]},
            "std_floor": params["std_floor"], "post_smoothing": post_note,
            "min_archive_frames": params["min_archive_frames"], "geom_source": geom_note,
            "cover_source": "landcover.worldcover" if worldcover is not None else "missing (unknown)",
            "reference_water": {"vv_db": params["vv_db"], "vh_db": params["vh_db"],
                                "min_frames": params["min_frames"], "fraction": params["fraction"],
                                "smoothing": ref_note, "frames": n_frames},
            "archive_res_m": meta_in.get("archive_res_m"), "upsampling": "stats bilinear, depth and R nearest",
            "shares": shares,
            "excluded_by": {"geom": int(excl_geom.sum()), "short_archive": int(excl_depth.sum()),
                            "post_invalid": int(excl_post.sum()), "dprime_nan": int(excl_nan.sum())},
            "refwater_share": float((refwater == 1).sum() / n), "refwater_unknown": float((refwater == 255).sum() / n),
            "stats_depth_median": float(np.median(depth[depth > 0])) if (depth > 0).any() else 0.0,
            "built": now_iso()}
    return arrays, meta


# ------------------------------------------------------------------ provenance of a derived layer
def layer_fingerprint(path: Path) -> str:
    """A content fingerprint of a store layer from its zip directory only (name, CRC-32 and size of every member,
    meta included): no array is read, and a layer rewritten with other content gives another value."""
    import zipfile
    with zipfile.ZipFile(path) as archive:
        items = sorted(f"{i.filename}:{i.CRC:08x}:{i.file_size}" for i in archive.infolist())
    return sha256_bytes("\n".join(items).encode("utf-8"))[:16]


def params_digest(params: Mapping) -> str:
    """A short digest of the derivation parameters (derive_params)."""
    return sha256_bytes(dumps(dict(params), indent=None, sort_keys=True).encode("utf-8"))[:16]


def input_record(store: TileStore, tile: str, params: Mapping) -> dict:
    """What a 'derived' layer is computed from (its meta['inputs']): the fingerprints of the unified, terrain and
    landcover layers ('' when absent) and the parameter digest."""
    out = {layer: layer_fingerprint(store.path(tile, layer)) if store.has(tile, layer) else ""
           for layer in PROVENANCE_LAYERS}
    out["params"] = params_digest(params)
    return out


def staleness(store: TileStore, tile: str, params: Mapping) -> str:
    """'' when the tile's 'derived' layer was computed from its current inputs and parameters; else the reason:
    'no input record' (written before records existed), '<layer> changed', 'parameters changed' or 'unreadable'.
    Reads metas and zip directories only."""
    try:
        recorded = store.read(tile, "derived", keys=[])["meta"].get("inputs")
        current = input_record(store, tile, params)
    except Exception:  # noqa: BLE001 - an unreadable layer is derived again
        return "unreadable"
    if not isinstance(recorded, Mapping):
        return "no input record"
    for key in (*PROVENANCE_LAYERS, "params"):
        if str(recorded.get(key) or "") != current[key]:
            return "parameters changed" if key == "params" else f"{key} changed"
    return ""


# ------------------------------------------------------------------ one tile
def _read_optional(store: TileStore, tile: str, layer: str) -> dict | None:
    return store.read(tile, layer) if store.has(tile, layer) else None


def prerequisites(store: TileStore, tile: str, params: Mapping) -> list[str]:
    """The layers this tile lacks for the derivation (unified, and terrain when required)."""
    need = ["unified"] + (["terrain"] if params.get("require_terrain", True) else [])
    return [layer for layer in need if not store.has(tile, layer)]


def derive_tile(store: TileStore, tile: str, cfg: Mapping | None, *, write: bool = True) -> dict:
    """Compute (and write) the 'derived' layer of one tile; returns a summary (tile, shares, excluded_by, ...).
    Raises FileNotFoundError when a prerequisite layer is missing and ValueError for inconsistent layers."""
    params = derive_params(cfg)
    missing = prerequisites(store, tile, params)
    if missing:
        raise FileNotFoundError(f"{tile}: missing layer(s) {missing} (run 'inputs fetch' first)")
    inputs = input_record(store, tile, params)            # before reading: a later rewrite shows as a change
    keys = _present_keys(store, tile, "unified", ("post", "post_valid", "post_smooth", "stats", "stats_depth",
                                                  "archive"))
    absent = [k for k in ("post", "stats") if k not in keys]
    if absent:
        raise ValueError(f"{tile}: unified layer has no {absent}")
    unified = store.read(tile, "unified", keys)
    terrain = (store.read(tile, "terrain", _present_keys(store, tile, "terrain", ("geom",)))
               if store.has(tile, "terrain") else None)
    landcover = _read_optional(store, tile, "landcover")
    tile_res = TILE_RES_M
    if store.has(tile, "native"):
        grid = store.grid(tile)
        tile_res = grid.res[0]
        if tuple(np.asarray(unified["post"]).shape[-2:]) != grid.shape:
            raise ValueError(f"{tile}: unified.post grid {np.asarray(unified['post']).shape[-2:]} differs from the "
                             f"tile grid {grid.shape}")
    arrays, meta = derive_arrays(unified, terrain, landcover, params, tile_res=tile_res)
    unified_meta = unified.get("meta") or {}
    meta["inputs"] = inputs
    meta["inputs_built"] = {"unified": unified_meta.get("built"),
                            "post_pass": (unified_meta.get("post_pass") or {}).get("id"),
                            "terrain": (terrain or {}).get("meta", {}).get("built"),
                            "landcover": (landcover or {}).get("meta", {}).get("built")}
    if write:
        store.write(tile, "derived", arrays, meta)
    return {"tile": tile, "shares": meta["shares"], "excluded_by": meta["excluded_by"],
            "refwater_share": meta["refwater_share"], "stats_depth_median": meta["stats_depth_median"]}


def _present_keys(store: TileStore, tile: str, layer: str, wanted: Sequence[str]) -> list[str]:
    from ..io import npz_keys
    present = set(npz_keys(store.path(tile, layer)))
    return [k for k in wanted if k in present]


# ------------------------------------------------------------------ batch job
_WORKER: dict = {}


def _set_state(root: str, cfg: Mapping) -> None:
    _WORKER.clear()
    _WORKER.update({"store": TileStore(root, guard=None), "cfg": cfg})


def _init_worker(root: str, cfg: Mapping) -> None:
    quiet_worker()                                   # bars and setup lines belong to the main process only
    _set_state(root, cfg)


def _derive_unit(tile: str) -> dict:
    """One tile in a worker (or the main process); never raises."""
    started = time.monotonic()
    out = {"tile": tile, "dataset": dataset_of(tile), "status": "ok", "error": ""}
    try:
        out.update(derive_tile(_WORKER["store"], tile, _WORKER["cfg"]))
    except Exception as exc:  # noqa: BLE001 - one tile failing never stops the job
        out.update(status="error", error=f"{type(exc).__name__}: {exc}"[:2000], error_type=type(exc).__name__,
                   trace="".join(traceback.format_exception(exc))[-3000:], environment=is_environment_error(exc))
    out["seconds"] = round(time.monotonic() - started, 3)
    return out


def select_tiles(freeze, scope: str, roles: Sequence[str]) -> list[str]:
    """Tiles of `roles` within `scope` (pilot | dev), sorted."""
    bad = [r for r in roles if r not in ROLES]
    if bad:
        raise ConfigError(f"unknown role(s) {bad} (known: {ROLES})")
    if scope not in ("pilot", "dev"):
        raise ConfigError(f"unknown scope {scope!r} (pilot, dev)")
    return sorted({t for role in roles for t in freeze.tiles(role, scope)})


def role_of(freeze, tile: str) -> str:
    """The frozen role of a tile ('T2' for a T2 tile, '?' when the freeze does not list it)."""
    role = (getattr(freeze, "roles", None) or {}).get(tile) if freeze is not None else None
    return role or ("T2" if dataset_of(tile) == "t2" else "?")


def is_sealed_role(role: str) -> bool:
    """Roles whose tiles are never named on the console (an unknown role counts as sealed)."""
    return role in SEALED_ROLES or role not in ROLES


def run_derive(ctx, scope: str = "pilot", *, roles: Sequence[str] = DERIVE_ROLES, workers: int | None = None,
               force: bool = False, limit: int | None = None, tiles: Iterable[str] | None = None,
               sealed: Iterable[str] = ()) -> dict:
    """The 'derived' layer of every tile of `roles` in `scope` (resumable: a tile whose layer was derived from its
    current unified / terrain / landcover layers and parameters is skipped unless force; a stale one is derived again
    and counted). Tiles lacking unified/terrain are skipped and counted; failures go to build/derive_errors.jsonl.
    The tiles of the measurement seal (its record and the computed confirmation set; and `sealed`, the caller's own
    sealed set) are never named there or on the console. Returns {'derived', 'already', 'stale', 'skipped',
    'failed', 'errors'}."""
    params = derive_params(ctx.cfg)
    root = Path(ctx.corpus_root)
    freeze = ctx.freeze
    store = TileStore(root, guard=None)                       # label-free by construction
    selected = sorted(tiles) if tiles is not None else select_tiles(freeze, scope, tuple(roles))
    if limit is not None:
        selected = selected[: int(limit)]
    workers = int(workers if workers is not None else get(ctx.cfg, "labels.derive.workers",
                                                         get(ctx.cfg, "corpus.build.workers", 4)) or 1)
    errors_file = root / "build" / "derive_errors.jsonl"
    todo, already, stale, skipped = [], Counter(), Counter(), Counter()
    reasons: Counter = Counter()
    stale_reasons: Counter = Counter()
    for tile in progress(selected, desc="check derived", unit="tile", leave=False):
        why = ""
        if not force and store.has(tile, "derived"):
            why = staleness(store, tile, params)
            if not why:
                already[dataset_of(tile)] += 1
                continue
        missing = prerequisites(store, tile, params)
        if missing:
            skipped[dataset_of(tile)] += 1
            reasons[f"missing {'+'.join(missing)}" + (" (derived layer stale)" if why else "")] += 1
            continue
        if why:
            stale[dataset_of(tile)] += 1
            stale_reasons[why] += 1
        todo.append(tile)
    n_stale = sum(stale.values())
    banner("labels derive: d', observability strata, cover and reference water (label-free)", {
        "freeze": freeze.freeze_id, "scope": scope, "roles": ", ".join(roles),
        "tiles": f"{len(selected)} selected, {len(todo)} to derive" + (f" ({n_stale} stale)" if n_stale else "")
                 + f", {sum(already.values())} done, {sum(skipped.values())} lacking inputs",
        "d'": f"{params['polarisation']} visible >= {params['visible']}, hidden < {params['hidden']}, std floor "
              f"{params['std_floor']} dB, post boxcar {params['smooth_px']} px",
        "archive": f">= {params['min_archive_frames']} frames (else excluded)",
        "reference water": f"VV < {params['vv_db']} and VH < {params['vh_db']} dB in >= {params['fraction']:.0%} "
                           f"of >= {params['min_frames']} frames",
        "workers": workers, "force": force, "output": root / "tiles" / "<dataset>/<key>/derived.npz",
        "errors": errors_file}, log)
    if stale_reasons:
        log_table("stale derived layers (derived again)", [{"reason": k, "tiles": v}
                                                            for k, v in sorted(stale_reasons.items())], logger=log)
    run_id = now_iso()
    done, failed = Counter(), Counter()
    sealed_failed: Counter = Counter()
    shares: dict[str, list[dict]] = {}
    started = time.monotonic()
    from ..store import SEAL_ROLE, reporting_roles
    report_roles = reporting_roles(getattr(freeze, "roles", None) or {}, root, ctx,
                                   extra=sealed)          # measurement seal (record, else computed): never named

    def handle(result: Mapping) -> None:
        dataset = result["dataset"]
        if result["status"] == "ok":
            done[dataset] += 1
            shares.setdefault(dataset, []).append(result["shares"])
        else:
            failed[dataset] += 1
            role = report_roles.get(result["tile"]) or role_of(freeze, result["tile"])
            if role == SEAL_ROLE:                 # the measurement seal: no id, message or trace in the file either
                append_jsonl(errors_file, {"run": run_id, "time": now_iso(), "tile": "", "dataset": dataset,
                                           "role": role, "error": result.get("error_type")
                                           or result["error"].split(":", 1)[0], "trace": ""})
            else:
                append_jsonl(errors_file, {"run": run_id, "time": now_iso(), "tile": result["tile"],
                                           "error": result["error"], "trace": result.get("trace", "")})
            if result.get("environment"):         # a library that cannot load fails every tile: stop (native.py)
                raise failure_from_text((result.get("error_type") or "error") if is_sealed_role(role)
                                        else result["error"], f"labels derive {dataset}")
            if is_sealed_role(role):              # never the tile id nor the message (it may name the tile)
                sealed_failed[(dataset, role)] += 1
                message = (f"{dataset} {role} tile (failure {sealed_failed[(dataset, role)]} of this role): "
                           f"{result.get('error_type') or result['error'].split(':', 1)[0]}")
            else:
                message = f"{result['tile']}: {result['error']}"
            if sum(failed.values()) <= 20:
                log.warning(message)

    with stage(f"derive {len(todo)} tile(s)", log) as note:
        bar = progress(total=len(todo), desc="derive", unit="tile")
        try:
            if workers <= 1 or len(todo) <= 1:
                _set_state(str(root), ctx.cfg)
                for tile in todo:
                    handle(_derive_unit(tile))
                    bar.update(1)
                    bar.set_postfix(ok=sum(done.values()), failed=sum(failed.values()), refresh=False)
            else:
                from concurrent.futures import ProcessPoolExecutor, as_completed
                with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                         initargs=(str(root), ctx.cfg)) as pool:
                    futures = [pool.submit(_derive_unit, tile) for tile in todo]
                    for future in as_completed(futures):
                        handle(future.result())
                        bar.update(1)
                        bar.set_postfix(ok=sum(done.values()), failed=sum(failed.values()), refresh=False)
        finally:
            bar.close()
        note["summary"] = f"{sum(done.values())} derived, {sum(failed.values())} failed"
    rows = []
    for dataset in sorted(set(done) | set(failed) | set(already) | set(skipped) | set(stale)):
        row = {"dataset": dataset, "derived": done[dataset], "stale": stale[dataset], "already": already[dataset],
               "no_inputs": skipped[dataset], "failed": failed[dataset]}
        items = shares.get(dataset, [])
        for name in (OBS_NAMES[k] for k in sorted(OBS_NAMES)):
            row[name] = float(np.mean([s[name] for s in items])) if items else None
        rows.append(row)
    log_table("derived tiles per dataset (mean obs shares of this run)", rows, logger=log)
    if reasons:
        log_table("tiles lacking inputs", [{"reason": k, "tiles": v} for k, v in sorted(reasons.items())], logger=log)
    log.info(f"derive finished in {human_time(time.monotonic() - started)}; layers under {root / 'tiles'}"
             + (f"; failures in {errors_file}" if failed else ""))
    return {"derived": sum(done.values()), "already": sum(already.values()), "stale": n_stale,
            "skipped": sum(skipped.values()), "failed": sum(failed.values()), "errors": str(errors_file)}
