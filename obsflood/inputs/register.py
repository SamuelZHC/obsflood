"""Per-tile registration of the RTC layers to the tile's native SAR ('inputs register').

The native post SAR (the dataset's own product, the image its labels follow) and the unified post (Sentinel-1 RTC
of Planetary Computer, the same day for C2S-MS, GEOID and Sen1Floods11) differ by a geometric offset that depends on
the pass direction (first pilot qa: median 1.6-2.0 px on every dataset but ImpactMesh, whose native is the RTC
itself; VV and VH agree within 0.02 px). Labels follow the native SAR, so the RTC layers are moved onto it, tile by
tile, without reading a label:

estimate   phase correlation (qa.checks.phase_correlation) of the native and the unified post, in VV and in VH
           (dB; a native in DN or linear units as 10 log10) -> (dy, dx) of unified relative to native, per
           polarisation
accept     both finite, |VV - VH| <= inputs.register.max_disagreement_px and |shift| <= max_shift_px; the shift is
           their mean. Below min_shift_px nothing is resampled ('aligned'). A native without both polarisations
           ('single_channel'), a refused ('unreliable') or impossible ('unmeasured') estimate leaves the layer as it
           is for now.
scene      the offset is a property of the two processing chains over one acquisition, so a tile whose own VV
           and VH estimates disagree (or cannot be measured) takes the shift of its scene: the median accepted
           estimate of the tiles with the same dataset, event and RTC post pass, when at least scene_min_tiles
           were accepted and their median distance to that median is at most scene_max_spread_px
           ('scene_shift'). A tile whose two estimates agree on a shift over max_shift_px keeps its own offset
           out of the scene's and is left as it is (listed with its size). Refused and scene-shifted tiles are
           estimated again on every run against the layer as it now is, so a changed rule reaches them; an
           accepted further shift adds to what was applied ('previous' in the record).
apply      unified post, post_smooth, pre (10 m) and archive frames (20 m, half the shift) moved by -(dy, dx),
           bilinear on linear power; archive statistics bilinear in their own units; depths nearest. Pixels moved
           in from outside the tile are invalid; post_valid follows the moved post and the moved mask.
placebo    the wrong-orbit archive moves by the unified shift plus its own offset to the unified archive (archive
           means of the two orbits, VV and VH at 20 m, the same acceptance rule at 20 m); without an accepted
           offset by the unified shift alone ('unified_only').
record     meta['registration'] of each moved layer: status, shift, both estimates, rule; a registered layer is
           not estimated again unless --force, which estimates against the layer as it now is (a registered layer
           measures about 0 and is left as it is). 'labels derive' then re-derives every tile whose unified layer
           changed (content fingerprint). A unified layer rebuilt by 'inputs fetch' carries no registration: run
           this step again.
Roles: DEV, COMPARE, XSENSOR (the scope), and T1 inside 'seal predict-t1'; sealed tiles are counted on the console,
never named. Failures go to build/register_errors.jsonl.
"""
from __future__ import annotations

import math
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from ..config import ConfigError, get
from ..console import banner, get_logger, human_time, log_table, progress, quiet_worker, stage
from ..io import append_jsonl, now_iso
from ..native import is_environment_error, raise_if_environment
from ..store import TileStore, dequantise_db, quantise_db
from .batch import SCOPE_ROLES, errors_path, is_sealed_role, scope_tiles

log = get_logger("inputs")

DEFAULTS = {"max_disagreement_px": 0.5, "max_shift_px": 16.0, "min_shift_px": 0.1, "scene_min_tiles": 3,
            "scene_max_spread_px": 0.5}
POWER_10M = ("post", "post_smooth", "pre")           # dB arrays (2, H, W), moved as linear power
COPIED = ("archive_days",)
STATUSES = ("shifted", "aligned", "scene_shift", "unreliable", "single_channel", "unmeasured", "already", "error")
ACCEPTED = ("shifted", "aligned")
REFUSED = ("unreliable", "unmeasured")
RETRY = REFUSED + ("scene_shift",)                  # estimated again on every run (the rule may have changed)
_WORKER: dict = {}


def register_settings(cfg: Mapping | None) -> dict:
    """inputs.register with defaults, validated."""
    out = {k: float(get(cfg or {}, f"inputs.register.{k}", v)) for k, v in DEFAULTS.items()}
    out["scene_min_tiles"] = int(out["scene_min_tiles"])
    if out["max_disagreement_px"] <= 0 or out["max_shift_px"] <= 0 or out["min_shift_px"] < 0 \
            or out["scene_min_tiles"] < 1 or out["scene_max_spread_px"] <= 0:
        raise ConfigError("inputs.register: max_disagreement_px, max_shift_px and scene_max_spread_px must be > 0, "
                          "min_shift_px >= 0, scene_min_tiles >= 1")
    return out


# ------------------------------------------------------------------ moving arrays
def _shift2d(img: np.ndarray, dy: float, dx: float, order: int, cval: float) -> np.ndarray:
    from scipy import ndimage
    return ndimage.shift(np.asarray(img, np.float64), (-dy, -dx), order=order, mode="constant", cval=cval,
                         prefilter=False)


def _each_plane(arr: np.ndarray, fn) -> np.ndarray:
    a = np.asarray(arr)
    flat = a.reshape((-1,) + a.shape[-2:])
    return np.stack([fn(p) for p in flat]).reshape(a.shape) if flat.shape[0] else a.astype(np.float64)


def move_db(arr: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """dB planes (..., H, W) moved by -(dy, dx) px, bilinear on linear power; NaN where a source pixel is missing."""
    def one(plane):
        db = np.asarray(plane, np.float64)
        power = np.where(np.isfinite(db), 10.0 ** (db / 10.0), np.nan)
        moved = _shift2d(power, dy, dx, 1, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(np.isfinite(moved) & (moved > 0), 10.0 * np.log10(np.where(moved > 0, moved, 1.0)),
                            np.nan)
    return _each_plane(arr, one).astype(np.float32)


def move_values(arr: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Planes moved by -(dy, dx) px, bilinear in their own units (NaN outside)."""
    return _each_plane(arr, lambda p: _shift2d(p, dy, dx, 1, np.nan)).astype(np.float32)


def move_counts(arr: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Integer planes moved by -(dy, dx) px to the nearest pixel (0 outside)."""
    return _each_plane(arr, lambda p: _shift2d(p, dy, dx, 0, 0.0)).astype(np.asarray(arr).dtype)


def move_unified(arrays: Mapping[str, np.ndarray], dy: float, dx: float) -> tuple[dict, list[str]]:
    """(moved arrays, keys copied unchanged) of a unified layer: 10 m planes by (dy, dx), 20 m by half."""
    out, copied = {}, []
    hy, hx = dy / 2.0, dx / 2.0
    for key, value in arrays.items():
        value = np.asarray(value)
        if key in POWER_10M:
            out[key] = move_db(value.astype(np.float32), dy, dx).astype(value.dtype)
        elif key == "post_valid":
            continue
        elif key == "archive":
            out[key] = quantise_db(move_db(dequantise_db(value), hy, hx)) if value.size else value
        elif key == "stats":
            out[key] = move_values(value.astype(np.float32), hy, hx).astype(value.dtype)
        elif key == "stats_depth":
            out[key] = move_counts(value, hy, hx)
        else:
            out[key] = value
            if key not in COPIED:
                copied.append(key)
    if "post_valid" in arrays and "post" in out:
        mask = _shift2d(np.asarray(arrays["post_valid"], np.float64), dy, dx, 1, 0.0) >= 0.999
        out["post_valid"] = (mask & np.isfinite(np.asarray(out["post"], np.float32)).all(0)).astype(np.uint8)
    return out, copied


def move_placebo(arrays: Mapping[str, np.ndarray], hy: float, hx: float) -> tuple[dict, list[str]]:
    """A placebo layer (20 m arrays only) moved by -(hy, hx) archive px."""
    out, copied = {}, []
    for key, value in arrays.items():
        value = np.asarray(value)
        if key == "archive":
            out[key] = quantise_db(move_db(dequantise_db(value), hy, hx)) if value.size else value
        elif key == "stats":
            out[key] = move_values(value.astype(np.float32), hy, hx).astype(value.dtype)
        elif key == "stats_depth":
            out[key] = move_counts(value, hy, hx)
        else:
            out[key] = value
            if key not in COPIED:
                copied.append(key)
    return out, copied


# ------------------------------------------------------------------ estimating
def _finite(value) -> bool:
    """A finite number (stored NaN estimates come back from the JSON meta as None)."""
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _estimate(pairs: Sequence[tuple[np.ndarray, np.ndarray]], settings: Mapping, scale: float = 1.0) -> dict:
    """{'status', 'dy', 'dx', 'estimates'} from (reference, moving) pairs (VV, VH); limits divided by `scale`."""
    from ..qa.checks import phase_correlation
    found = []
    for ref, mov in pairs:
        r = phase_correlation(ref, mov)
        found.append([r["dy"], r["dx"]])
    if len(found) < 2:
        return {"status": "single_channel", "dy": 0.0, "dx": 0.0, "estimates": found}
    if not all(math.isfinite(v) for f in found for v in f):
        return {"status": "unmeasured", "dy": 0.0, "dx": 0.0, "estimates": found}
    (ay, ax), (by, bx) = found[0], found[1]
    dy, dx = (ay + by) / 2.0, (ax + bx) / 2.0
    gap = math.hypot(ay - by, ax - bx)
    seen = {"estimates": found, "gap": gap, "measured": [dy, dx]}
    reasons = ([f"VV and VH {gap:.2f} px apart"] if gap > settings["max_disagreement_px"] / scale else []) + \
        ([f"shift {math.hypot(dy, dx):.2f} px"] if math.hypot(dy, dx) > settings["max_shift_px"] / scale else [])
    if reasons:
        return {"status": "unreliable", "dy": 0.0, "dx": 0.0, "reason": "; ".join(reasons), **seen}
    if math.hypot(dy, dx) < settings["min_shift_px"] / scale:
        return {"status": "aligned", "dy": 0.0, "dx": 0.0, **seen}
    return {"status": "shifted", "dy": dy, "dx": dx, **seen}


def native_db(native: Mapping) -> tuple[np.ndarray, list[int]]:
    """(native post (C, H, W) in dB with invalid pixels NaN, the channels its reader filled)."""
    from ..qa.checks import native_sar
    post = np.asarray(native["post"], np.float32)
    units, channels = native_sar(native.get("meta") or {}, post.shape[0])
    valid = np.asarray(native["valid"]).astype(bool)
    out = np.where(valid[None], post, np.nan)
    if units != "db":
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(out > 0, 10.0 * np.log10(np.where(out > 0, out, 1.0)), np.nan)
    return out.astype(np.float32), channels


def register_tile(store: TileStore, tile: str, settings: Mapping, *, force: bool = False) -> dict:
    """Register one tile's unified (and placebo) layer to its native SAR; returns a summary record."""
    out = {"tile": tile, "status": "already", "dy": 0.0, "dx": 0.0, "placebo": ""}
    unified = store.read(tile, "unified")
    meta = dict(unified.pop("meta", {}) or {})
    prior = meta.get("registration") if isinstance(meta.get("registration"), Mapping) else None
    if prior is not None and not force and prior.get("status") not in RETRY:
        out.update(dy=prior.get("dy", 0.0), dx=prior.get("dx", 0.0))
        return out
    nat, channels = native_db(store.read(tile, "native", ["post", "valid"]))
    upost = np.asarray(unified["post"], np.float32)
    if nat.shape[1:] != upost.shape[1:]:
        raise ValueError(f"native {nat.shape[1:]} and unified {upost.shape[1:]} grids differ")
    uvalid = np.isfinite(upost).all(0)
    if "post_valid" in unified:
        uvalid &= np.asarray(unified["post_valid"]).astype(bool)
    pairs = [(nat[c], np.where(uvalid, upost[c], np.nan)) for c in (0, 1) if c in channels]
    est = _estimate(pairs, settings)
    record = {"status": est["status"], "to": "native post SAR", "dy": round(est["dy"], 4),
              "dx": round(est["dx"], 4), "estimates_vv_vh": [[round(v, 4) for v in e] for e in est["estimates"]],
              **({"reason": est["reason"]} if est.get("reason") else {}),
              "rule": {**dict(settings), "method": "phase correlation of the native and unified post, VV and VH; "
                                                  "mean of the two; bilinear on linear power"},
              "applied": now_iso()}
    if prior is not None:                    # estimated against a layer that may have moved already
        if est["status"] != "shifted":
            out.update(dy=prior.get("dy", 0.0), dx=prior.get("dx", 0.0))
            return out                       # nothing to add: the layer and its record stay as they are
        base = (float(prior.get("dy", 0.0)), float(prior.get("dx", 0.0))) \
            if prior.get("status") in ("shifted", "scene_shift") else (0.0, 0.0)
        record.update(dy=round(base[0] + est["dy"], 4), dx=round(base[1] + est["dx"], 4),
                      previous={k: prior[k] for k in ("status", "dy", "dx", "estimates_vv_vh", "reason")
                                if k in prior})
        moved, copied = move_unified(unified, est["dy"], est["dx"])
        record["copied_unchanged"] = copied
        store.write(tile, "unified", moved, {**meta, "registration": record}, purpose="inputs")
        if store.has(tile, "placebo"):
            out["placebo"] = move_placebo_further(store, tile, est["dy"], est["dx"])
        out.update(status="shifted", dy=record["dy"], dx=record["dx"], retried=prior.get("status"))
        return out
    out.update(status=est["status"], dy=est["dy"], dx=est["dx"], reason=est.get("reason", ""))
    if est["status"] == "shifted":
        moved, copied = move_unified(unified, est["dy"], est["dx"])
        record["copied_unchanged"] = copied
        store.write(tile, "unified", moved, {**meta, "registration": record}, purpose="inputs")
    else:
        store.write(tile, "unified", unified, {**meta, "registration": record}, purpose="inputs")
    base_stats = np.asarray(unified.get("stats")) if "stats" in unified else None
    if store.has(tile, "placebo"):
        out["placebo"] = register_placebo(store, tile, base_stats, est["dy"], est["dx"], settings, force=force)
    return out


def move_placebo_further(store: TileStore, tile: str, dy: float, dx: float) -> str:
    """Move an already registered placebo archive by a further unified shift (dy, dx) px (half in archive px)."""
    placebo = store.read(tile, "placebo")
    pmeta = dict(placebo.pop("meta", {}) or {})
    prec = dict(pmeta.get("registration") or {})
    prec.update(archive_dy=round(float(prec.get("archive_dy", 0.0)) + dy / 2.0, 4),
                archive_dx=round(float(prec.get("archive_dx", 0.0)) + dx / 2.0, 4),
                further=list(prec.get("further") or []) + [[round(dy / 2.0, 4), round(dx / 2.0, 4)]])
    store.write(tile, "placebo", move_placebo(placebo, dy / 2.0, dx / 2.0)[0], {**pmeta, "registration": prec},
                purpose="inputs")
    return "moved_further"


def refusal(record: Mapping, settings: Mapping) -> str:
    """Why a registration record's own estimate was refused, from its estimates: 'unmeasured', 'disagree' (VV and
    VH apart) or 'large' (they agree on a shift over max_shift_px); '' when it was not refused."""
    if record.get("status") not in RETRY and record.get("status") != "unreliable":
        return ""
    est = (record.get("own") or record).get("estimates_vv_vh") or []
    if len(est) < 2 or not all(_finite(v) for e in est[:2] for v in e[:2]):
        return "unmeasured"
    gap = math.hypot(float(est[0][0]) - float(est[1][0]), float(est[0][1]) - float(est[1][1]))
    return "disagree" if gap > settings["max_disagreement_px"] else "large"


def register_placebo(store: TileStore, tile: str, unified_stats: np.ndarray | None, dy: float, dx: float,
                     settings: Mapping, *, force: bool = False) -> str:
    """Move the wrong-orbit archive by the unified shift plus its own offset to the unified archive (both in the
    unified layer's frame before it moved); returns the placebo status."""
    placebo = store.read(tile, "placebo")
    meta = dict(placebo.pop("meta", {}) or {})
    if isinstance(meta.get("registration"), Mapping) and not force:
        return "already"
    py = px = 0.0
    status = "unified_only"
    if unified_stats is not None and "stats" in placebo:
        u, p = np.asarray(unified_stats, np.float32), np.asarray(placebo["stats"], np.float32)
        if u.shape == p.shape:
            est = _estimate([(u[0, 0], p[0, 0]), (u[0, 1], p[0, 1])], settings, scale=2.0)
            if est["status"] in ("shifted", "aligned"):
                py, px, status = est["dy"], est["dx"], "own_offset"
    hy, hx = dy / 2.0 + py, dx / 2.0 + px
    record = {"status": status, "to": "native post SAR (through the unified archive)", "archive_dy": round(hy, 4),
              "archive_dx": round(hx, 4), "own_offset": [round(py, 4), round(px, 4)], "applied": now_iso()}
    if math.hypot(hy, hx) >= settings["min_shift_px"] / 2.0:
        moved, copied = move_placebo(placebo, hy, hx)
        record["copied_unchanged"] = copied
    else:
        moved = placebo
    store.write(tile, "placebo", moved, {**meta, "registration": record}, purpose="inputs")
    return status


# ------------------------------------------------------------------ the batch job
def _set_state(root: str, cfg: Mapping) -> None:
    _WORKER.clear()
    _WORKER.update({"store": TileStore(root, guard=None), "settings": register_settings(cfg)})


def _init_worker(root: str, cfg: Mapping) -> None:
    quiet_worker()
    _set_state(root, cfg)


def _register_unit(tile: str, force: bool) -> dict:
    started = time.monotonic()
    try:
        out = register_tile(_WORKER["store"], tile, _WORKER["settings"], force=force)
    except Exception as exc:  # noqa: BLE001 - one tile failing never stops the job
        out = {"tile": tile, "status": "error", "error": f"{type(exc).__name__}: {exc}"[:2000],
               "error_type": type(exc).__name__, "trace": "".join(traceback.format_exception(exc))[-3000:],
               "environment": is_environment_error(exc)}
    out["seconds"] = round(time.monotonic() - started, 3)
    return out


# ------------------------------------------------------------------ scenes
def measured(record: Mapping) -> tuple[float, float] | None:
    """The mean of the VV and VH estimates a registration record keeps (None unless both are finite)."""
    est = record.get("estimates_vv_vh") or []
    if len(est) < 2 or not all(_finite(v) for e in est[:2] for v in e[:2]):
        return None
    return (float(est[0][0]) + float(est[1][0])) / 2.0, (float(est[0][1]) + float(est[1][1])) / 2.0


def scene_key(tile: str, row: Mapping, meta: Mapping) -> str:
    """dataset | event | RTC post pass: the tiles one acquisition of both chains covers."""
    return f"{tile.split('/', 1)[0]}|{row.get('event_id', '')}|{(meta.get('post_pass') or {}).get('id', '')}"


def scene_shifts(records: Mapping[str, tuple[str, Mapping]], settings: Mapping) -> dict[str, dict]:
    """{scene: {'dy', 'dx', 'tiles', 'spread'}} of the scenes whose accepted estimates agree (module docstring)."""
    groups: dict[str, list] = {}
    for key, record in records.values():
        if record.get("status") in ACCEPTED:
            m = measured(record)
            if m is not None:
                groups.setdefault(key, []).append(m)
    out = {}
    for key, values in groups.items():
        if len(values) < settings["scene_min_tiles"]:
            continue
        arr = np.asarray(values, np.float64)
        med = np.median(arr, axis=0)
        spread = float(np.median(np.hypot(arr[:, 0] - med[0], arr[:, 1] - med[1])))
        if spread <= settings["scene_max_spread_px"] and math.hypot(*med) <= settings["max_shift_px"]:
            out[key] = {"dy": float(med[0]), "dx": float(med[1]), "tiles": len(values), "spread": round(spread, 4)}
    return out


def apply_scene_shift(store: TileStore, tile: str, scene: Mapping, settings: Mapping) -> None:
    """Move a tile whose own estimate was refused by its scene's shift (and its placebo by the same amount: the
    placebo was registered against the unmoved unified layer)."""
    unified = store.read(tile, "unified")
    meta = dict(unified.pop("meta", {}) or {})
    own = dict(meta.get("registration") or {})
    dy, dx = scene["dy"], scene["dx"]
    moved = move_unified(unified, dy, dx)[0] if math.hypot(dy, dx) >= settings["min_shift_px"] else unified
    record = {"status": "scene_shift", "to": "native post SAR", "dy": round(dy, 4), "dx": round(dx, 4),
              "scene_tiles": scene["tiles"], "scene_spread": scene["spread"],
              "own": {k: own[k] for k in ("status", "estimates_vv_vh", "reason") if k in own},
              "rule": {**dict(settings), "method": "median accepted estimate of the tiles of one dataset, event and "
                                                  "RTC post pass"}, "applied": now_iso()}
    store.write(tile, "unified", moved, {**meta, "registration": record}, purpose="inputs")
    if store.has(tile, "placebo") and moved is not unified:
        placebo = store.read(tile, "placebo")
        pmeta = dict(placebo.pop("meta", {}) or {})
        prec = dict(pmeta.get("registration") or {})
        prec.update(scene_shift=[round(dy / 2.0, 4), round(dx / 2.0, 4)],
                    archive_dy=round(float(prec.get("archive_dy", 0.0)) + dy / 2.0, 4),
                    archive_dx=round(float(prec.get("archive_dx", 0.0)) + dx / 2.0, 4))
        store.write(tile, "placebo", move_placebo(placebo, dy / 2.0, dx / 2.0)[0], {**pmeta, "registration": prec},
                    purpose="inputs")


def run_register(ctx, scope: str = "pilot", *, roles: Sequence[str] = SCOPE_ROLES, workers: int | None = None,
                 force: bool = False, limit: int | None = None, only: Iterable[str] | None = None) -> dict:
    """Register every tile of `roles` in `scope` with a native and a unified layer (module docstring). Returns
    {'tiles', 'counts', 'failed'}."""
    settings = register_settings(ctx.cfg)
    root = Path(ctx.corpus_root)
    store = TileStore(root, guard=None)                    # native and unified layers only: never a label
    tiles, _ = scope_tiles(ctx.freeze, store, scope, roles=tuple(roles), limit=limit, only=only)
    tiles = [t for t in tiles if store.has(t, "unified")]
    from ..store import reporting_roles
    role_of = reporting_roles({t: role for role in roles for t in ctx.freeze.tiles(role, scope)},
                              ctx.corpus_root, ctx)          # measurement-seal tiles (record and the computed
                                                             # confirmation set): counted, never named
    workers = int(workers if workers is not None else get(ctx.cfg, "inputs.fetch.workers", 4) or 1)
    errors_file = errors_path(root, "register")
    banner("inputs register: unified (and placebo) layers onto the native SAR, label-free", {
        "freeze": ctx.freeze.freeze_id, "scope": scope, "roles": ", ".join(roles), "tiles": len(tiles),
        "estimate": "phase correlation native vs unified post, VV and VH; mean of the two",
        "accept": f"|VV - VH| <= {settings['max_disagreement_px']} px, |shift| <= {settings['max_shift_px']} px; "
                  f"below {settings['min_shift_px']} px nothing is resampled",
        "workers": workers, "force": force, "errors": errors_file}, log)
    run_id = now_iso()
    counts: dict[str, Counter] = {}
    placebo: Counter = Counter()
    applied: dict[str, list[float]] = {}
    failed = 0
    started = time.monotonic()

    def report_error(result: Mapping) -> None:
        nonlocal failed
        tile = result["tile"]
        dataset = tile.split("/", 1)[0]
        if result.get("environment"):
            raise_if_environment(RuntimeError(result["error"]), "inputs register")
        failed += 1
        role = role_of.get(tile, "")
        sealed = is_sealed_role(role)                  # a sealed tile is counted, never named
        append_jsonl(errors_file, {"run": run_id, "time": now_iso(), "tile": "" if sealed else tile,
                                   "dataset": dataset, "role": role,
                                   "error": result.get("error_type") if sealed else result["error"],
                                   "trace": "" if sealed else result.get("trace", "")})
        if failed <= 20:
            log.warning(f"{dataset} {role} tile: {result.get('error_type')}" if sealed
                        else f"{tile}: {result['error']}")

    def handle(result: Mapping) -> None:
        dataset = result["tile"].split("/", 1)[0]
        counts.setdefault(dataset, Counter())[result["status"]] += 1
        if result.get("placebo"):
            placebo[result["placebo"]] += 1
        if result["status"] == "error":
            report_error(result)

    with stage(f"register {len(tiles)} tile(s)", log) as note:
        bar = progress(total=len(tiles), desc="register", unit="tile")
        try:
            if workers <= 1 or len(tiles) <= 1:
                _set_state(str(root), ctx.cfg)
                for tile in tiles:
                    handle(_register_unit(tile, force))
                    bar.update(1)
            else:
                from concurrent.futures import ProcessPoolExecutor, as_completed
                with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                         initargs=(str(root), ctx.cfg)) as pool:
                    for future in as_completed([pool.submit(_register_unit, t, force) for t in tiles]):
                        handle(future.result())
                        bar.update(1)
        finally:
            bar.close()
        total = Counter()
        for c in counts.values():
            total.update(c)
        note["summary"] = ", ".join(f"{total[s]} {s}" for s in STATUSES if total[s])
    with stage("scene shifts for refused estimates", log) as note:
        records: dict[str, tuple[str, dict]] = {}
        for tile in tiles:
            meta = store.read(tile, "unified", keys=[]).get("meta") or {}
            if isinstance(meta.get("registration"), Mapping):
                records[tile] = (scene_key(tile, ctx.freeze.manifest_by_id.get(tile, {}), meta),
                                 dict(meta["registration"]))
        scenes = scene_shifts(records, settings)
        accepted = Counter(key for key, rec in records.values() if rec.get("status") in ACCEPTED)
        left: Counter = Counter()
        large: dict[str, list[float]] = {}
        for tile, (key, rec) in sorted(records.items()):
            if rec.get("status") not in REFUSED:
                continue
            why = refusal(rec, settings)
            if why == "large":                      # both polarisations agree: the tile's own offset, not noise
                m = measured(rec)
                large.setdefault(tile.split("/", 1)[0], []).append(math.hypot(*m) if m else math.nan)
                left[(tile.split("/", 1)[0], "VV and VH agree, shift > max_shift_px", "-")] += 1
                continue
            if key in scenes:
                try:
                    apply_scene_shift(store, tile, scenes[key], settings)
                except Exception as exc:  # noqa: BLE001 - one tile failing never stops the job
                    report_error({"tile": tile, "error": f"{type(exc).__name__}: {exc}"[:2000],
                                  "error_type": type(exc).__name__, "environment": is_environment_error(exc),
                                  "trace": "".join(traceback.format_exception(exc))[-3000:]})
                    continue
                records[tile] = (key, {**rec, "status": "scene_shift", "dy": scenes[key]["dy"],
                                       "dx": scenes[key]["dx"]})
            else:
                scene = "too few accepted tiles" if accepted[key] < settings["scene_min_tiles"] else \
                    "accepted tiles disagree"
                left[(tile.split("/", 1)[0], "VV and VH apart" if why == "disagree" else why, scene)] += 1
        moved = sum(1 for _, rec in records.values() if rec.get("status") == "scene_shift")
        note["summary"] = f"{len(scenes)} scene(s) with an agreed shift; {moved} tile(s) at their scene's shift, " \
                          f"{sum(left.values())} left as they are"
    final: dict[str, Counter] = {}
    for tile, (_, rec) in records.items():
        dataset = tile.split("/", 1)[0]
        final.setdefault(dataset, Counter())[str(rec.get("status"))] += 1
        if rec.get("status") in ("shifted", "scene_shift"):
            applied.setdefault(dataset, []).append(math.hypot(float(rec.get("dy", 0.0)), float(rec.get("dx", 0.0))))
    shown = [s for s in STATUSES if s not in ("already", "error")]
    log_table("registration of the scope per dataset (tiles, after this run)", [
        {"dataset": ds, **{s: c[s] for s in shown}, "moved_med_px":
         round(float(np.median(applied[ds])), 3) if applied.get(ds) else None}
        for ds, c in sorted(final.items())], logger=log)
    if left:
        log_table("left as they are (own estimate refused, no agreed scene shift)",
                  [{"dataset": d, "own estimate": w, "scene": sc, "tiles": n}
                   for (d, w, sc), n in sorted(left.items())], logger=log)
    if large:
        log_table(f"own shift over max_shift_px ({settings['max_shift_px']:g}) with VV and VH agreeing (px)", [
            {"dataset": ds, "tiles": len(v), "q10": round(float(np.nanpercentile(v, 10)), 2),
             "median": round(float(np.nanmedian(v)), 2), "q90": round(float(np.nanpercentile(v, 90)), 2),
             "max": round(float(np.nanmax(v)), 2)} for ds, v in sorted(large.items())], logger=log)
    if placebo:
        log_table("placebo archives (this run)", [{"status": k, "tiles": v} for k, v in sorted(placebo.items())],
                  logger=log)
    log.info(f"register finished in {human_time(time.monotonic() - started)}; next: labels derive (re-derives the "
             f"moved tiles), qa run" + (f"; failures in {errors_file}" if failed else ""))
    total = Counter()
    for c in counts.values():
        total.update(c)
    final_total = Counter()
    for c in final.values():
        final_total.update(c)
    return {"tiles": len(tiles), "counts": dict(total), "final": dict(final_total), "failed": failed}
