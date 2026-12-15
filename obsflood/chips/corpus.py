"""`chips corpus`: chips from the round-5 corpus tile store (legacy/round6_8/docs/dev/R6_SPEC.md section 3).

Tiles of the label-readable roles (DEV, COMPARE, XSENSOR) of the frozen manifest are read layer by layer: unified
(post, pre, archive statistics), terrain, landcover, optical (when built), the JRC occurrence of the inputs cache
(when fetched) and the labels through the store's LabelGuard, which keeps its checks and refusals. d' is computed with
the round-5 derivation (labels/observability.derive_arrays: archive statistics bilinearly upsampled to the tile grid,
the chain's smoothed post, std floor), so the evidence of a chip equals the 'derived' layer of round 5.

Each tile is cut into windows of `size` pixels (stride `size`); windows whose valid share is below `min_valid` are
dropped. Labels become water2 (dry 0; old, new and age-unknown water 1; unknown 255); a C2S-MS S2-side label becomes
label_alt. DEV clusters are assigned to the splits train / val / target by a seeded hash of the cluster id (shares
`splits`), so the events of line B and the scored events of line A never trained the network that is evaluated
on them; COMPARE tiles get the split 'compare' and XSENSOR tiles 'xsensor'.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..console import get_logger
from ..io import npz_keys
from ..schema import DRY, LABEL_READABLE_ROLES, UNKNOWN
from ..store import SealedAccessError
from . import format as fmt

log = get_logger("chips.corpus")
DEFAULTS = {"roles": ["DEV"], "datasets": [], "size": 256, "min_valid": 0.2, "max_tiles": 0,
            "splits": {"train": 0.7, "val": 0.1, "target": 0.2}, "seed": 0}
BAND_ALIASES = {"B2": "B02", "B3": "B03", "B4": "B04", "B8": "B08"}


def settings(raw: Mapping | None) -> dict:
    out = {**DEFAULTS, **dict(raw or {})}
    unknown = sorted(set(out) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"chips.corpus: unknown keys {unknown} (known {sorted(DEFAULTS)})")
    bad = sorted(set(out["roles"]) - set(LABEL_READABLE_ROLES))
    if bad:
        raise ValueError(f"chips.corpus.roles {bad}: only label-readable roles {LABEL_READABLE_ROLES} may be read")
    shares = dict(out["splits"])
    if set(shares) != {"train", "val", "target"} or abs(sum(shares.values()) - 1.0) > 1e-6:
        raise ValueError("chips.corpus.splits needs train, val and target shares summing to 1")
    if int(out["size"]) < 32:
        raise ValueError("chips.corpus.size must be at least 32")
    return out


def split_of(cluster: str, role: str, shares: Mapping[str, float], seed: int) -> str:
    if role == "COMPARE":
        return "compare"
    if role == "XSENSOR":
        return "xsensor"
    h = int(hashlib.sha256(f"{seed}|{cluster}".encode()).hexdigest()[:12], 16) / 16 ** 12
    if h < shares["train"]:
        return "train"
    return "val" if h < shares["train"] + shares["val"] else "target"


def water2(label: np.ndarray) -> np.ndarray:
    """Schema codes (D/O/N/W/U) -> water2 (0 dry, 1 water, 255 unknown)."""
    label = np.asarray(label)
    out = np.where(label == DRY, 0, 1).astype(np.uint8)
    out[label == UNKNOWN] = fmt.IGNORE
    return out


def _read(store, tile: str, layer: str, purpose: str = "r6_chips") -> dict | None:
    if not store.has(tile, layer):
        return None
    return store.read(tile, layer, purpose=purpose)


def _optical(layer: Mapping) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    bands = [BAND_ALIASES.get(str(b), str(b)) for b in (layer.get("meta") or {}).get("bands") or []]
    if "s2" not in layer or not bands:
        return None
    want = [b for b in fmt.OPTICAL_BANDS if b in bands]
    if len(want) < 2:
        return None
    s2 = np.asarray(layer["s2"], np.float32)
    data = np.stack([s2[bands.index(b)] for b in want])
    if np.nanmax(data) > 5.0:                               # stored as reflectance x 10000
        data = data / 10000.0
    valid = np.asarray(layer.get("s2_valid", np.isfinite(data).all(0))).astype(np.uint8)
    return data, valid, want


def tile_arrays(store, tile: str, cfg: Mapping, cache_root: str | Path | None, purpose: str = "r6_chips") -> dict:
    """Full-tile chip arrays (format keys) of one tile, labels included. The guard decides first, before any layer is
    opened (a refused tile raises SealedAccessError). `purpose` is what the access log records."""
    if store.guard is None:
        raise SealedAccessError("chips corpus needs the store's LabelGuard (a frozen corpus)")
    store.guard.check(tile, purpose)
    from ..data.inputs import upsample_to
    from ..labels.observability import TILE_RES_M, derive_arrays, derive_params
    unified = _read(store, tile, "unified", purpose)
    if unified is None:
        raise FileNotFoundError(f"{tile}: no unified layer")
    terrain = _read(store, tile, "terrain", purpose)
    landcover = _read(store, tile, "landcover", purpose)
    params = dict(derive_params(cfg))
    if terrain is None:
        params["require_terrain"] = False
    derived, _ = derive_arrays(unified, terrain, landcover, params)
    post = np.asarray(unified["post"], np.float32)
    shape = post.shape[-2:]
    valid = np.isfinite(post).all(0)
    if unified.get("post_valid") is not None:
        valid &= np.asarray(unified["post_valid"]).astype(bool)
    sar = [post[0], post[1]]
    names = ["post_vv", "post_vh"]
    if unified.get("pre") is not None and np.asarray(unified["pre"]).shape == post.shape:
        pre = np.asarray(unified["pre"], np.float32)
        sar += [pre[0], pre[1]]
        names += ["pre_vv", "pre_vh"]
    stats = np.asarray(unified["stats"], np.float32)
    depth = np.asarray(unified.get("stats_depth", np.zeros(stats.shape[-2:], np.uint8)))
    meta_u = dict(unified.get("meta") or {})
    factor = float(meta_u["archive_res_m"]) / TILE_RES_M if meta_u.get("archive_res_m") else None
    mean = np.where(depth[None] > 0, stats[0], np.nan)
    arrays: dict[str, Any] = {
        "sar": np.stack(sar), "valid": valid.astype(np.uint8), "dprime": np.asarray(derived["dprime"]),
        "arch_mean": upsample_to(mean, shape, False, factor=factor),
        "archive_depth": np.clip(upsample_to(depth, shape, True, factor=factor), 0, 255).astype(np.uint8)}
    if terrain is not None:
        for key in ("hand", "slope", "geom"):
            if terrain.get(key) is not None:
                arrays[key] = np.asarray(terrain[key])
    if landcover is not None and landcover.get("worldcover") is not None:
        arrays["worldcover"] = np.asarray(landcover["worldcover"])
    optical = _read(store, tile, "optical", purpose)
    bands: list[str] = []
    if optical is not None:
        got = _optical(optical)
        if got is not None:
            arrays["optical"], arrays["optical_valid"], bands = got
    if cache_root is not None:
        from ..inputs.jrc import explore_cache_path
        path = explore_cache_path(cache_root, "jrc", tile)
        if path.is_file():
            from ..io import load_npz
            jrc = load_npz(path)
            if "occurrence" in jrc and tuple(jrc["occurrence"].shape) == tuple(shape):
                arrays["jrc"] = np.asarray(jrc["occurrence"]).astype(np.uint8)
    keys = set(npz_keys(store.path(tile, "labels"))) if store.has(tile, "labels") else set()
    if "label" in keys:
        lab = store.read(tile, "labels", ["label"] + (["label_alt"] if "label_alt" in keys else []),
                         purpose=purpose)
        arrays["label"] = water2(lab["label"])
        if "label_alt" in lab:
            arrays["label_alt"] = water2(lab["label_alt"])
    return {"arrays": arrays, "sar_channels": names, "optical_bands": bands,
            "post_offset_days": meta_u.get("post_offset_days")}


def windows(shape: Sequence[int], size: int) -> list[tuple[int, int, int, int]]:
    h, w = int(shape[0]), int(shape[1])
    if h <= size or w <= size:
        return [(0, 0, h, w)] if min(h, w) >= 32 else []
    out = []
    for i in range(0, h - size + 1, size):
        for j in range(0, w - size + 1, size):
            out.append((i, j, size, size))
    return out


def build(store, freeze, cfg: Mapping, root: str | Path, name: str, *, cache_root=None, force: bool = False,
          tiles: Sequence[str] | None = None, sealed: bool = False, purpose: str = "r6_chips") -> fmt.ChipSet:
    """Write (or resume) the chip set `name`. `tiles`: these tiles instead of every tile of the roles. `sealed`:
    tiles of the measurement seal are not left out beforehand; the guard still decides each of them, so they are
    read only inside a measurement session of a verified registration that covers them (the confirmation read of
    docs/dev/R14_SPEC.md section 5) and are counted as withheld otherwise. `purpose`: what the access log records."""
    s = settings((cfg.get("chips") or {}).get("corpus"))
    roles = freeze.roles
    cluster_of = freeze.cluster_of
    manifest = freeze.manifest_by_id
    if tiles is None:                                   # freeze.tiles leaves out an active round-3 reserve
        tiles = sorted(t for role in s["roles"] for t in freeze.tiles(role, "dev")
                       if not s["datasets"] or t.split("/")[0] in s["datasets"])
    else:
        bad = sorted(t for t in tiles if roles.get(t) not in s["roles"])
        if bad:
            raise ValueError(f"chips corpus: {len(bad)} requested tile(s) are not of the roles {s['roles']}")
    guard = store.guard
    if guard is None:
        raise ValueError("chips corpus needs the store's LabelGuard (a frozen corpus)")
    # measurement-sealed tiles, confirmation candidates and the reserve are left out before anything is read; they
    # are counted, never named
    readable = [t for t in tiles if guard.allowed(t) and (sealed or not guard.is_measure_sealed(t))]
    withheld = len(tiles) - len(readable)
    tiles = readable
    no_inputs = [t for t in tiles if not store.has(t, "unified")]     # no Sentinel-1 chain output: nothing to cut
    tiles = [t for t in tiles if store.has(t, "unified")]
    if int(s["max_tiles"]):
        tiles = sorted(tiles, key=lambda t: hashlib.sha256(f"{s['seed']}|{t}".encode()).hexdigest())
        tiles = sorted(tiles[: int(s["max_tiles"])])
    path = Path(root) / name
    if force or fmt.is_done(path):
        w = fmt.open_writer(root, name, "corpus", {"corpus": s}, force=force)
    else:                                                # an interrupted build resumes with its finished chips
        w = fmt.resume_writer(root, name, "corpus", {"corpus": s})
    fmt.configure(w, cfg)
    failures: dict[str, int] = {}
    if withheld:
        failures["withheld_by_guard"] = withheld
    if no_inputs:
        failures["no_unified_layer"] = len(no_inputs)
        log.info(f"chips corpus: {len(no_inputs)} label-readable tiles have no unified layer (no Sentinel-1 input "
                 "from round 5) and are left out")
    from ..console import progress
    for tile in progress(tiles, desc="corpus chips", unit="tile"):
        role = roles[tile]
        row = manifest.get(tile, {})
        grid = store.grid(tile)
        planned = [fmt.safe_id(tile.replace("/", "__"), f"r{i}c{j}") for (i, j, _h, _w) in windows(grid.shape,
                                                                                                    int(s["size"]))]
        if planned and all(w.has(c) for c in planned):
            continue                                     # finished before an interruption
        try:
            got = tile_arrays(store, tile, cfg, cache_root, purpose)
        except SealedAccessError:
            # a tile the guard refuses (measurement seal, reserve): counted, never named
            failures["refused_by_guard"] = failures.get("refused_by_guard", 0) + 1
            continue
        except Exception as exc:  # noqa: BLE001 - a broken tile is counted, the set continues
            failures[type(exc).__name__] = failures.get(type(exc).__name__, 0) + 1
            log.warning(f"chips corpus: {tile} skipped ({type(exc).__name__}: {exc})"[:300])
            continue
        arrays = got["arrays"]
        dataset = tile.split("/")[0]
        cluster = cluster_of.get(tile) or row.get("event_id") or tile
        split = split_of(cluster, role, s["splits"], int(s["seed"]))
        for (i, j, h, ww) in windows(arrays["sar"].shape[-2:], int(s["size"])):
            chip_id = fmt.safe_id(tile.replace("/", "__"), f"r{i}c{j}")
            if w.has(chip_id):
                continue
            sl = (slice(i, i + h), slice(j, j + ww))
            cut = {k: (v[(slice(None),) + sl] if np.asarray(v).ndim == 3 else v[sl]) for k, v in arrays.items()}
            if cut["valid"].mean() < float(s["min_valid"]):
                continue
            t = list(grid.transform)
            transform = [t[0], t[1], t[2] + j * t[0] + i * t[1], t[3], t[4], t[5] + j * t[3] + i * t[4]]
            meta = {"dataset": dataset, "chip_id": chip_id,
                    "event": row.get("event_id") or tile, "cluster": cluster, "split": split,
                    "sar_channels": got["sar_channels"], "label_scheme": "water2",
                    "label_source": row.get("label_source", ""), "post_time": row.get("post_date", ""),
                    "ref_time": "", "lag_hours": None if got["post_offset_days"] is None
                    else 24.0 * float(got["post_offset_days"]), "independent": False, "source": f"corpus:{tile}",
                    "role": role, "grid": {"crs": grid.crs, "transform": transform, "width": ww, "height": h}}
            if "optical" in cut:
                meta["optical_bands"] = got["optical_bands"]
            w.add(cut, meta)
    w.notes.append(f"left out by type: {failures}" if failures else "no tile left out")
    return w.close({"failures": failures, "tiles": len(tiles)})
