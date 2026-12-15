"""Tile builds: reader inputs warped onto each tile's canonical grid ('native' layer) and its labels ('labels' layer).

Per tile: reader.load_inputs(row) -> geo.canonical_grid(native grid) -> post / pre / post2 warped as linear power with
bilinear resampling, then back to dB (NaN outside the source), dem bilinear -> 'native' layer; then, for label-readable
roles only (DEV, COMPARE, XSENSOR), reader.load_labels(row, guard) -> nearest-neighbour warp -> 'labels' layer.
SAR that a reader marks as not dB (meta notes sar_units, e.g. GF-3 DN) is resampled as plain values (average when
the source is finer, else bilinear) and its validity counts only the channels the reader filled.
T1 tiles never get labels here (their inputs are built later by the sealed stage with labels=False and
sealed_inputs=True, which lets the ImpactMesh reader open S1RTC / DEM of name-only tiles); QUARANTINE and EXCLUDED
tiles are never built. A worker process builds its readers once and reuses them for every tile it handles.
A tile is done when its layers exist (atomic writes), so a rerun resumes; --force rebuilds. Failures are recorded per
tile in corpus_root/build/build_errors.jsonl (with the run's start time) and the run continues; on the console a
failure of a sealed-role tile (T1, T2, QUARANTINE) is reported by its index and error type only (its id can carry a
sealed code).
"""
from __future__ import annotations

import re
import time
import traceback
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..config import ConfigError, get
from ..console import banner, collect_warnings, get_logger, human_time, log_table, progress, quiet_worker, stage
from ..geo import Grid, canonical_grid
from ..io import append_jsonl, dumps, now_iso, read_jsonl_lenient
from ..native import failure_from_text, is_environment_error, raise_if_environment
from ..schema import ASSERTS, DRY, LABEL_READABLE_ROLES, NEW, OLD, ROLES, UNKNOWN, WATER
from ..store import MEASURE_SEAL_FILE, SEAL_ROLE, LabelGuard, SealedAccessError, TileStore
from .exposure import ExposureRules, is_heldout_part
from .ingest import errors_path, make_reader

log = get_logger("corpus")
LABEL_CODES = (DRY, OLD, NEW, WATER, UNKNOWN)
BUILD_ROLES = ("DEV", "COMPARE", "XSENSOR")
NEVER_BUILT = ("QUARANTINE", "EXCLUDED")
SEALED_ROLES = ("T1", "T2", "QUARANTINE")              # console reports of these tiles carry no tile id


_CODE = re.compile(r"EMSR\d+[\w\-]*", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![A-Za-z_])\d+(?:\.\d+)?(?![A-Za-z_])")


def redacted_cause(error: str, datasets: Iterable[str]) -> str:
    """A failure message with every tile id ('<dataset>/...'), EMSR code or AOI name and standalone number replaced,
    so the causes of measurement-seal tiles can be counted without naming a tile or code (the message type and the
    paths of the roots stay)."""
    text = str(error)
    names = sorted({str(d) for d in datasets if d}, key=len, reverse=True)
    if names:
        text = re.sub(r"\b(?:" + "|".join(re.escape(n) for n in names) + r")/[^\s:,;()'\"]+", "<tile>", text)
    text = _CODE.sub("EMSR<n>", text)
    return _NUMBER.sub("#", text)[:200]
MAX_LOGGED_ERRORS = 20


# ------------------------------------------------------------------ warping
def same_grid(a: Grid, b: Grid) -> bool:
    """Same size, CRS and transform (to 1e-6 of a pixel)."""
    if (a.width, a.height) != (b.width, b.height):
        return False
    tol = 1e-6 * max(a.res[0], a.res[1], 1e-12)
    if not np.allclose(np.asarray(a.transform[:6], float), np.asarray(b.transform[:6], float), rtol=0.0, atol=tol):
        return False
    if a.crs == b.crs:
        return True
    from pyproj import CRS
    return CRS.from_user_input(a.crs) == CRS.from_user_input(b.crs)


def _reproject(stack: np.ndarray, src: Grid, dst: Grid, resampling: str, nodata, dtype) -> np.ndarray:
    from rasterio.warp import Resampling, reproject
    out = np.full((stack.shape[0], dst.height, dst.width), nodata, dtype)
    reproject(source=np.ascontiguousarray(stack, dtype), destination=out, src_transform=src.affine(),
              src_crs=src.crs, dst_transform=dst.affine(), dst_crs=dst.crs,
              resampling=getattr(Resampling, resampling), src_nodata=nodata, dst_nodata=nodata,
              init_dest_nodata=True)
    return out


def _check_shape(array: np.ndarray, grid: Grid, what: str) -> None:
    if array.ndim < 2 or tuple(array.shape[-2:]) != grid.shape:
        raise ValueError(f"{what}: shape {array.shape} does not end with the native grid shape {grid.shape}")


def warp_db(db: np.ndarray, src: Grid, dst: Grid) -> np.ndarray:
    """(..., H, W) dB (NaN invalid) onto `dst`: bilinear on linear power, back to dB; NaN outside the source."""
    arr = np.asarray(db, np.float32)
    _check_shape(arr, src, "SAR")
    lead = arr.shape[:-2]
    if same_grid(src, dst):
        return arr.copy()
    flat = arr.reshape((-1,) + src.shape)
    if flat.shape[0] == 0:
        return np.zeros(lead + dst.shape, np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        power = np.where(np.isfinite(flat), np.power(10.0, flat / 10.0), np.nan).astype(np.float32)
    out = _reproject(power, src, dst, "bilinear", np.nan, np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(np.isfinite(out), 10.0 * np.log10(np.maximum(out, 1e-6)), np.nan).astype(np.float32)
    return out.reshape(lead + dst.shape)


def warp_values(values: np.ndarray, src: Grid, dst: Grid, resampling: str = "bilinear") -> np.ndarray:
    """(..., H, W) float (NaN invalid, e.g. a DEM in metres) onto `dst` (bilinear by default)."""
    arr = np.asarray(values, np.float32)
    _check_shape(arr, src, "values")
    lead = arr.shape[:-2]
    if same_grid(src, dst):
        return arr.copy()
    flat = arr.reshape((-1,) + src.shape)
    if flat.shape[0] == 0:
        return np.zeros(lead + dst.shape, np.float32)
    out = _reproject(flat, src, dst, resampling, np.nan, np.float32)
    return out.reshape(lead + dst.shape)


def sar_units(native) -> str:
    """The units of a reader's SAR arrays: meta notes sar_units ('db' when absent)."""
    notes = (native.meta or {}).get("notes") or {}
    return str((notes.get("sar_units") if isinstance(notes, Mapping) else None) or "db").strip().lower()


def _value_resampling(src: Grid, dst: Grid) -> str:
    """'average' when the source pixels are clearly finer than the destination's (e.g. GF-3 4 m -> 10 m), else
    'bilinear'."""
    return "average" if max(abs(r) for r in src.res) < 0.75 * min(abs(r) for r in dst.res) else "bilinear"


def warp_codes(codes: np.ndarray, src: Grid, dst: Grid) -> np.ndarray:
    """(H, W) uint8 label codes onto `dst` with nearest-neighbour resampling; UNKNOWN (255) outside the source."""
    arr = np.asarray(codes)
    _check_shape(arr, src, "labels")
    if arr.ndim != 2:
        raise ValueError(f"labels must be (H, W), got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        if not np.all(np.isfinite(arr)) or not np.all(arr == np.round(arr)):
            raise ValueError("labels must hold integer codes")
    arr = arr.astype(np.int64)
    found = set(np.unique(arr).tolist())
    unexpected = sorted(found - set(LABEL_CODES))
    if unexpected:
        raise ValueError(f"label codes {unexpected[:10]} are not schema codes {LABEL_CODES}")
    arr = arr.astype(np.uint8)
    if same_grid(src, dst):
        return arr.copy()
    return _reproject(arr[None], src, dst, "nearest", UNKNOWN, np.uint8)[0]


def _jsonable(value: Any) -> Any:
    """Reader metadata made JSON-safe (unknown objects become strings)."""
    try:
        dumps(value, indent=None)
        return value
    except (TypeError, ValueError):
        pass
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, Grid):
        return value.to_dict()
    return str(value)


def native_layer(native, canon: Grid, row: Mapping) -> tuple[dict, dict]:
    """Arrays and meta of the 'native' layer from a reader's NativeInputs."""
    grid = native.grid
    post = np.asarray(native.post, np.float32)
    if post.shape != (2,) + grid.shape:
        raise ValueError(f"post has shape {post.shape}, expected (2, {grid.height}, {grid.width})")
    pre = np.asarray(native.pre if native.pre is not None else np.zeros((0, 2) + grid.shape), np.float32)
    if pre.ndim != 4 or pre.shape[1:] != (2,) + grid.shape:
        raise ValueError(f"pre has shape {pre.shape}, expected (P, 2, {grid.height}, {grid.width})")
    units = sar_units(native)
    if units == "db":
        resampling = "bilinear on linear power (SAR)"

        def warp(values: np.ndarray) -> np.ndarray:
            return warp_db(values, grid, canon)
        channels = list(range(post.shape[0]))           # dB SAR: both polarisations must be valid
    else:                                                # e.g. GF-3 DN: values, never a dB power average
        method = _value_resampling(grid, canon)
        resampling = f"{method} on values (SAR in {units})"

        def warp(values: np.ndarray) -> np.ndarray:
            return warp_values(values, grid, canon, method)
        channels = [c for c in range(post.shape[0]) if np.isfinite(post[c]).any()] or [0]
    post_c = warp(post)
    arrays = {"post": post_c.astype(np.float16), "pre": warp(pre).astype(np.float16),
              "valid": np.isfinite(post_c[channels]).all(0).astype(np.uint8)}
    extra = dict(native.extra or {})
    unknown = sorted(set(extra) - {"post2", "dem"})
    if "post2" in extra and extra["post2"] is not None:
        post2 = np.asarray(extra["post2"], np.float32)
        if post2.shape != (2,) + grid.shape:
            raise ValueError(f"post2 has shape {post2.shape}, expected (2, {grid.height}, {grid.width})")
        arrays["post2"] = warp(post2).astype(np.float16)
    if "dem" in extra and extra["dem"] is not None:
        dem = np.asarray(extra["dem"], np.float32)
        if dem.shape != grid.shape:
            raise ValueError(f"dem has shape {dem.shape}, expected {grid.shape}")
        arrays["dem"] = warp_values(dem, grid, canon)
    meta_in = dict(native.meta or {})
    meta = {"tile": row["tile_id"], "dataset": row["dataset"], "grid": canon.to_dict(),
            "native_grid": grid.to_dict(), "post_date": str(native.post_date or ""),
            "pre_dates": [str(d) for d in (native.pre_dates or [])],
            "files": _jsonable(meta_in.pop("files", {})), "checks": _jsonable(meta_in.pop("checks", {})),
            "notes": _jsonable(meta_in.pop("notes", [])), "reader_meta": _jsonable(meta_in),
            "warp": "identity" if same_grid(grid, canon) else f"{resampling}, bilinear (dem)",
            "sar_units": units, "valid_channels": channels,
            "extra_ignored": unknown, "valid_fraction": float(arrays["valid"].mean()) if arrays["valid"].size else 0.0,
            "built": now_iso()}
    return arrays, meta


def labels_layer(labels, native_grid: Grid, canon: Grid) -> tuple[dict, dict]:
    """Arrays and meta of the 'labels' layer from a reader's NativeLabels (nearest-neighbour warp)."""
    if labels.asserts not in ASSERTS:
        raise ValueError(f"asserts {labels.asserts!r} not in {ASSERTS}")
    label = warp_codes(labels.label, native_grid, canon)
    arrays = {"label": label}
    if labels.label_alt is not None:
        arrays["label_alt"] = warp_codes(labels.label_alt, native_grid, canon)
    values, counts = np.unique(label, return_counts=True)
    meta = {"asserts": labels.asserts, "label_source": str(labels.label_source),
            "counts": {int(v): int(c) for v, c in zip(values, counts)}, "reader_meta": _jsonable(labels.meta or {}),
            "warp": "identity" if same_grid(native_grid, canon) else "nearest", "built": now_iso()}
    return arrays, meta


def check_geoid_recovery_sources(reader, row: Mapping, store: TileStore) -> dict:
    """Before a recovered GEOID build, refuse incompatible existing layers using metadata only.

    Passing original locations and other readers keep their existing resume behaviour. An old layer without
    sufficient source/grid provenance is not proof of compatibility and is left untouched for inspection.
    """
    from .readers.geoid import GeoidReader, window_grid
    if not isinstance(reader, GeoidReader):
        return {"status": "not_applicable", "existing_layers": []}
    tile_id = str(row["tile_id"])
    existing = [layer for layer in ("native", "labels") if store.has(tile_id, layer)]
    if not existing:
        return {"status": "no_existing_layers", "existing_layers": []}
    source, window, checks = reader.locate(row)
    if "catalogue_recovery" not in checks:
        return {"status": "not_applicable", "existing_layers": existing}
    expected_native = window_grid(source.grid, window).to_grid()
    expected_canon = canonical_grid(expected_native)

    def refuse(layer, detail):
        raise ValueError(f"{tile_id}: GEOID source recovery conflicts with existing {layer} "
                         f"provenance ({detail}); existing layers left unchanged")

    def require_grids(layer, meta):
        for field, expected in (("native_grid", expected_native), ("grid", expected_canon)):
            try:
                value = Grid.from_dict(meta[field])
                equal = same_grid(value, expected)
            except (KeyError, TypeError, ValueError, AttributeError):
                refuse(layer, f"missing or invalid {field}")
            if not equal:
                refuse(layer, f"{field} differs from recovered source")

    def same_path(saved, expected):
        return isinstance(saved, str) and bool(saved) and Path(saved).resolve() == Path(expected).resolve()

    for layer in existing:
        # Label metadata is guarded too. In particular do not even look up a raw label path before this check.
        if layer == "labels" and (store.guard is None or not store.guard.allowed(tile_id)):
            raise SealedAccessError(f"{tile_id}: source recovery cannot inspect protected label metadata")
        meta = store.read(tile_id, layer, keys=[])["meta"]
        require_grids(layer, meta)
        if layer == "native":
            notes, files = meta.get("notes") or {}, meta.get("files") or {}
            if not isinstance(notes, Mapping) or notes.get("tile") != source.tile or \
                    notes.get("window") != list(window):
                refuse(layer, "source tile or ordinal window missing/different")
            for field, expected in (("post", source.post), ("pre", [p for _, paths in source.pre for p in paths])):
                saved = files.get(field) if isinstance(files, Mapping) else None
                if not isinstance(saved, list) or len(saved) != len(expected) or not all(
                        same_path(a, b) for a, b in zip(saved, expected)):
                    refuse(layer, f"{field} source files missing/different")
            if meta.get("post_date") != source.post_date or meta.get("pre_dates") != [d for d, _ in source.pre]:
                refuse(layer, "acquisition dates missing/different")
        else:
            if store.guard is None or not store.guard.allowed(tile_id):
                raise SealedAccessError(f"{tile_id}: source recovery cannot inspect protected label metadata")
            path = reader.label_path(source, access_checked=True)
            reader_meta = meta.get("reader_meta") or {}
            files = reader_meta.get("files") if isinstance(reader_meta, Mapping) else None
            saved = files.get("label") if isinstance(files, Mapping) else None
            if path is None or not same_path(saved, path):
                refuse(layer, "label source file missing/different")
            if meta.get("source_window") != list(window):
                refuse(layer, "ordinal window missing/different")
    return {"status": "matched", "existing_layers": existing, "source_tile": source.tile,
            "window": list(window)}


# ------------------------------------------------------------------ worker side
_WORKER: dict = {}


def _set_state(state: Mapping) -> None:
    _WORKER.clear()
    _WORKER.update(state)
    root = Path(state["root"])
    guard = LabelGuard(state["roles"], access_log=Path(state["access_log"]),
                       reserved=frozenset(state.get("reserved") or ()),
                       measure_sealed=frozenset(state.get("measure_sealed") or ()),   # the measurement seal and
                       measure_records=[root / "access" / MEASURE_SEAL_FILE],         # its record as it changes
                       measure_protected=frozenset(state.get("measure_protected") or ()),   # candidates, left out
                       corpus_root=root)
    _WORKER["store"] = TileStore(state["root"], guard=guard)
    _WORKER["readers"] = {}


def _init_worker(state: Mapping) -> None:
    quiet_worker(state.get("said", ()))              # bars and setup lines belong to the main process only
    _set_state(state)


def _reader_for(dataset: str):
    readers = _WORKER["readers"]
    if dataset not in readers:
        reader = make_reader(dataset, _WORKER["local"], _WORKER["cfg"], _WORKER["sealed"])
        if _WORKER.get("sealed_inputs") and hasattr(reader, "sealed_inputs"):
            reader.sealed_inputs = True               # the sealed stage's label-free T1 build (run_build)
        readers[dataset] = reader
    return readers[dataset]


def build_tile(task: Mapping) -> dict:
    """Build one tile's layers (task: row, role, native, labels); never raises, returns a result record."""
    row = task["row"]
    tile = row["tile_id"]
    out = {"tile": tile, "dataset": row["dataset"], "role": task.get("role", ""), "status": "ok", "stage": "",
           "layers": [], "error": "", "load_labels": 0}
    started = time.monotonic()
    step = "reader"
    try:
        store: TileStore = _WORKER["store"]
        reader = _reader_for(row["dataset"])
        step = "source provenance"
        check_geoid_recovery_sources(reader, row, store)
        if task["native"]:
            step = "inputs"
            native = reader.load_inputs(row)
            step = "warp"
            canon = canonical_grid(native.grid)
            arrays, meta = native_layer(native, canon, row)
            step = "write native"
            store.write(tile, "native", arrays, meta)
            out["layers"].append("native")
            native_grid = native.grid
        else:
            meta = store.read(tile, "native", keys=[])["meta"]
            canon, native_grid = Grid.from_dict(meta["grid"]), Grid.from_dict(meta["native_grid"])
        if task["labels"]:
            step = "labels"
            guard = store.guard
            if guard is None or not guard.allowed(tile):
                raise SealedAccessError(f"{tile}: role {task.get('role')}; labels stay sealed")
            labels = reader.load_labels(row, guard)
            out["load_labels"] = 1
            arrays, meta = labels_layer(labels, native_grid, canon)
            if "catalogue_recovery" in ((labels.meta or {}).get("checks") or {}):
                # New recovery layers retain enough geometry to validate a later missing-layer resume.
                from .readers.geoid import KEY, GeoidReader
                if isinstance(reader, GeoidReader):
                    key = KEY.fullmatch(str(row["native_id"]))
                    meta.update(native_grid=native_grid.to_dict(), grid=canon.to_dict(),
                                source_window=[int(key.group("r")) * reader.sub, int(key.group("c")) * reader.sub,
                                               reader.sub, reader.sub])
            step = "write labels"
            store.write(tile, "labels", arrays, meta, purpose="build")
            out["layers"].append("labels")
    except Exception as exc:  # noqa: BLE001 - one tile failing never stops the build
        out.update(status="error", stage=step, error=f"{type(exc).__name__}: {exc}"[:2000],
                   trace="".join(traceback.format_exception(exc))[-4000:], environment=is_environment_error(exc))
    out["seconds"] = round(time.monotonic() - started, 3)
    return out


# ------------------------------------------------------------------ main side
def select_tiles(freeze, scope: str, datasets: Iterable[str] | None, roles: Sequence[str],
                 limit: int | None = None, only: Iterable[str] | None = None) -> list[tuple[str, str]]:
    """(tile, role) of the given roles within the scope ('pilot' or 'dev'), restricted to datasets (and to the tile
    ids of `only` when given)."""
    wanted = set(datasets) if datasets else None
    listed = set(only) if only is not None else None
    out = []
    for role in roles:
        for tile in freeze.tiles(role, scope):
            if (wanted is None or tile.split("/", 1)[0] in wanted) and (listed is None or tile in listed):
                out.append((tile, role))
    out.sort()
    return out[:limit] if limit else out


def run_build(ctx, scope: str = "pilot", datasets: Iterable[str] | None = None,
              roles: Sequence[str] = BUILD_ROLES, workers: int | None = None, force: bool = False, *,
              labels: bool = True, limit: int | None = None, sealed_inputs: bool = False,
              only: Iterable[str] | None = None) -> dict:
    """Build the native (and labels) layers of the frozen tiles of `roles` in `scope` (`only`: just these tile ids,
    e.g. the new events' tiles of --tiles-from). The tiles the measurement seal protects (the computed confirmation
    candidates, the scope record's tiles and those its exclusion rule left out: the guard) get their native layer
    only: their labels are never decoded here ('labels_skipped_seal' counts them; not a failure). Returns a summary
    with 'failed' (number of tiles that failed in this run). sealed_inputs (the sealed stage only: roles T1,
    labels=False) lets readers open the label-free inputs of rows they otherwise keep closed (ImpactMesh name-only
    tiles)."""
    roles = tuple(roles)
    bad = [r for r in roles if r not in ROLES]
    if bad:
        raise ConfigError(f"unknown role(s) {bad} (known: {ROLES})")
    never = [r for r in roles if r in NEVER_BUILT]
    if never:
        raise ConfigError(f"{never} tiles are never built")
    sealed_roles = [r for r in roles if r not in LABEL_READABLE_ROLES]
    if sealed_roles and labels:
        raise ConfigError(f"{sealed_roles} tiles are built with labels=False only (their labels stay sealed)")
    if sealed_inputs and (labels or set(roles) != {"T1"}):
        raise ConfigError("sealed_inputs is for the sealed stage's T1 input build only (roles T1, labels=False)")
    if scope not in ("pilot", "dev"):
        raise ConfigError(f"unknown scope {scope!r} (pilot, dev)")
    cfg = ctx.cfg
    root = Path(ctx.corpus_root)
    freeze = ctx.freeze
    wanted = None
    if datasets:
        from .ingest import parse_datasets
        wanted = parse_datasets(datasets, cfg)
    tiles = select_tiles(freeze, scope, wanted, roles, limit, only)
    workers = int(workers if workers is not None else get(cfg, "corpus.build.workers", 8))
    guard = LabelGuard.from_freeze(root, freeze, cfg=cfg)
    store = TileStore(root, guard=guard)
    tasks, already = [], Counter()
    labels_skipped_seal = 0                 # protected confirmation tiles: native only, labels never decoded here
    for tile, role in tiles:
        need_native = force or not store.has(tile, "native")
        sealed_tile = role in LABEL_READABLE_ROLES and guard.is_measure_sealed(tile)
        need_labels = labels and role in LABEL_READABLE_ROLES and guard.allowed(tile) and \
            (force or not store.has(tile, "labels"))       # the round-3 reserve keeps its tiles unlabelled
        if sealed_tile:                              # decoded only by the one-time read (obsflood.measure.seal)
            labels_skipped_seal += 1
        if not need_native and not need_labels:
            already[tile.split("/", 1)[0]] += 1
            continue
        tasks.append({"row": dict(freeze.manifest_by_id[tile]), "role": role, "native": need_native,
                      "labels": need_labels})
    errors_file = errors_path(root, "build")
    banner("corpus build: native inputs and labels on each tile's canonical grid", {
        "freeze": freeze.freeze_id, "scope": scope, "roles": ", ".join(roles), "labels": labels,
        "datasets": ", ".join(wanted) if wanted else "all", "tiles": f"{len(tiles)} selected, {len(tasks)} to build, "
                                                                     f"{sum(already.values())} already built",
        "workers": workers, "force": force, "store": root / "tiles", "errors": errors_file,
        **({"round-3 reserve": f"{len(freeze.reserved)} tile(s) kept out of every scope (reserve "
                                f"{len(freeze.reserve.tiles)}, buffer {dict(freeze.reserve_buffer[1])})"}
           if getattr(freeze, "reserved", None) else {}),
        **({"sealed inputs": "label-free inputs of name-only rows opened (sealed stage)"} if sealed_inputs else {})},
        log)
    needs_geoidx = any(t["row"]["dataset"] == "geoid" and not is_heldout_part(t["row"]["part"]) for t in tasks)
    rules = ExposureRules.load(freeze.directory / "exposure.yaml", ctx.local, geoid_main=needs_geoidx, cfg=cfg,
                               freeze=freeze)
    state = {"local": ctx.local, "cfg": cfg, "sealed": rules.sealed_codes, "root": str(root),
             "roles": dict(freeze.roles), "access_log": str(root / "access" / "label_reads.jsonl"),
             "reserved": sorted(guard.reserved), "measure_sealed": sorted(guard.measure_record),
             "measure_protected": sorted(guard.measure_always),
             "sealed_inputs": bool(sealed_inputs)}
    pooled = workers > 1 and len(tasks) > 1
    if pooled:                                       # once here; the workers neither redo nor reprint it
        with collect_warnings() as said:
            prepare_readers(tasks, ctx.local, cfg, rules.sealed_codes, sealed_inputs=sealed_inputs)
        state["said"] = list(said)
    run_id = now_iso()
    built, failed, label_calls, seconds = Counter(), Counter(), Counter(), Counter()
    reasons: Counter = Counter()
    causes: Counter = Counter()
    names = {t.split("/", 1)[0] for t, _ in tiles}
    logged = [0]
    position = {tile: i for i, (tile, _) in enumerate(tiles, 1)}

    from ..store import measure_sealed_tiles
    # the measurement seal: counted, never named; the computed confirmation set, whose labels this build decodes for
    # the one-time read (RUN 1.3), is hidden the same way, also while a record of other tiles exists
    measure_sealed = guard.measure_sealed | measure_sealed_tiles(root, ctx)

    def handle(result: Mapping) -> None:
        dataset = result["dataset"]
        label_calls[dataset] += result.get("load_labels", 0)
        seconds[dataset] += result.get("seconds", 0.0)
        if result["status"] == "ok":
            built[dataset] += 1
            return
        failed[dataset] += 1
        kind = result["error"].split(":", 1)[0]
        reasons[(result["stage"], kind)] += 1
        cause = redacted_cause(result["error"], names)
        causes[(dataset, result["stage"], cause)] += 1
        role = result.get("role") or freeze.roles.get(result["tile"], "")
        if result["tile"] in measure_sealed:
            role = SEAL_ROLE                     # no id, raw message or trace, in the file and on the console
            append_jsonl(errors_file, {"run": run_id, "time": now_iso(), "tile": "", "dataset": dataset,
                                       "role": role, "stage": result["stage"], "error": kind, "cause": cause,
                                       "trace": ""})
        else:
            append_jsonl(errors_file, {"run": run_id, "time": now_iso(), "tile": result["tile"], "dataset": dataset,
                                       "stage": result["stage"], "error": result["error"],
                                       "trace": result.get("trace", "")})
        if result.get("environment"):            # a library that cannot load fails every tile: stop (native.py)
            raise failure_from_text(kind if role in SEALED_ROLES or role == SEAL_ROLE else result["error"],
                                    f"build {dataset}")
        if logged[0] < MAX_LOGGED_ERRORS:
            if role in SEALED_ROLES or role == SEAL_ROLE:   # the id and the message may name a sealed code
                log.warning(f"{dataset} {role} tile {position.get(result['tile'], '?')}/{len(tiles)}: "
                            f"{result['stage']} failed ({kind})")
            else:
                log.warning(f"{result['tile']}: {result['stage']} failed: {result['error']}")
            logged[0] += 1
            if logged[0] == MAX_LOGGED_ERRORS:
                log.warning(f"further failures are only recorded in {errors_file}")

    started = time.monotonic()
    with stage(f"build {len(tasks)} tiles", log) as note:
        bar = progress(total=len(tasks), desc="build", unit="tile")
        try:
            if not pooled:
                _set_state(state)
                try:
                    for task in tasks:
                        handle(build_tile(task))
                        bar.update(1)
                        bar.set_postfix(ok=sum(built.values()), err=sum(failed.values()), refresh=False)
                finally:
                    _WORKER.clear()
            else:
                _run_pool(tasks, state, workers, handle, bar, built, failed)
        finally:
            bar.close()
        note["summary"] = f"{sum(built.values())} built, {sum(failed.values())} failed"
    rows = []
    for dataset in sorted({t.split("/", 1)[0] for t, _ in tiles}):
        n = sum(1 for t, _ in tiles if t.startswith(dataset + "/"))
        done = built[dataset] + failed[dataset]
        rows.append({"dataset": dataset, "selected": n, "already built": already[dataset], "built": built[dataset],
                     "failed": failed[dataset], "labels read": label_calls[dataset],
                     "s/tile": seconds[dataset] / done if done else float("nan")})
    if rows:
        log_table("build summary", rows, logger=log, floatfmt=".2f")
    if reasons:
        log_table("failures by stage and error type", [{"stage": k[0], "error": k[1], "tiles": n}
                                                       for k, n in reasons.most_common()], logger=log)
        log_table("failures by cause (tile ids, codes and numbers redacted)",
                  [{"dataset": k[0], "stage": k[1], "cause": k[2], "tiles": n} for k, n in causes.most_common(12)],
                  logger=log)
    log.info(f"tiles in {root / 'tiles'}; {human_time(time.monotonic() - started)}"
             + (f"; failures in {errors_file}" if failed else ""))
    if labels_skipped_seal:
        log.info(f"labels skipped: {labels_skipped_seal} confirmation tile(s) of the measurement seal (native only; "
                 "their labels are decoded only by the one-time registered read, measure seal confirm; not a "
                 "failure)")
    return {"selected": len(tiles), "already": sum(already.values()), "built": sum(built.values()),
            "failed": sum(failed.values()), "labels_read": dict(label_calls), "run": run_id,
            "labels_skipped_seal": labels_skipped_seal}


def prepare_readers(tasks: Sequence[Mapping], local, cfg: Mapping, sealed, *, sealed_inputs: bool = False) -> None:
    """Once in the main process, before the workers start: each reader's prepare_workers() fills its on-disk caches
    (e.g. the ImpactMesh tar member indexes) and checks its records, so N workers do not each repeat the work (and
    its log line). A failure here is only logged: every worker then prepares itself as before."""
    by_dataset: dict[str, list[Mapping]] = {}
    for task in tasks:
        by_dataset.setdefault(task["row"]["dataset"], []).append(task)
    for dataset, mine in sorted(by_dataset.items()):
        try:
            reader = make_reader(dataset, local, cfg, sealed)
            prepare = getattr(reader, "prepare_workers", None)
            if callable(prepare):
                prepare([t["row"] for t in mine], inputs=any(t["native"] for t in mine),
                        labels=any(t["labels"] for t in mine), sealed_inputs=sealed_inputs)
        except SealedAccessError:
            raise
        except Exception as exc:  # noqa: BLE001 - the workers prepare themselves
            raise_if_environment(exc, f"build {dataset}")
            log.warning(f"{dataset}: preparing the readers once failed ({type(exc).__name__}); each worker "
                        "prepares its own")


def _run_pool(tasks, state, workers, handle, bar, built, failed) -> None:
    """A process pool with a bounded number of tasks in flight; results handled in the main process."""
    max_inflight = max(2, 4 * workers)
    pending = iter(tasks)
    running: dict = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(dict(state),)) as pool:
        try:
            def fill() -> None:
                while len(running) < max_inflight:
                    task = next(pending, None)
                    if task is None:
                        return
                    running[pool.submit(build_tile, task)] = task

            fill()
            while running:
                finished, _ = wait(list(running), return_when=FIRST_COMPLETED)
                broken = False
                for future in finished:
                    task = running.pop(future)
                    try:
                        result = future.result()
                    except BrokenProcessPool as exc:
                        broken = True
                        result = {"tile": task["row"]["tile_id"], "dataset": task["row"]["dataset"],
                                  "role": task.get("role", ""), "status": "error", "stage": "worker",
                                  "error": f"BrokenProcessPool: {exc}"}
                    except Exception as exc:  # noqa: BLE001 - e.g. a result that does not unpickle
                        result = {"tile": task["row"]["tile_id"], "dataset": task["row"]["dataset"],
                                  "role": task.get("role", ""), "status": "error", "stage": "worker",
                                  "error": f"{type(exc).__name__}: {exc}"}
                    handle(result)
                    bar.update(1)
                bar.set_postfix(ok=sum(built.values()), err=sum(failed.values()), refresh=False)
                if broken:
                    for future, task in list(running.items()):
                        running.pop(future)
                        handle({"tile": task["row"]["tile_id"], "dataset": task["row"]["dataset"],
                                "role": task.get("role", ""), "status": "error", "stage": "worker",
                                "error": "BrokenProcessPool: pool stopped"})
                        bar.update(1)
                    log.error("a worker process died (out of memory?); rerun the same command to resume")
                    return
                fill()
        except BaseException:
            for future in running:
                future.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            raise


# ------------------------------------------------------------------ status
def run_status(ctx) -> int:
    """Where the corpus stands: ingest files, manifest, split, freeze, built layers and the last build's failures."""
    from ..freeze import FreezeError, current_id, load_freeze
    from ..io import read_json_or
    from .ingest import manifest_dir
    from .split import split_created, split_paths
    root = Path(ctx.corpus_root)
    folder = manifest_dir(root)
    banner("corpus status", {"corpus_root": root}, log)
    rows = []
    for path in sorted(folder.glob("ingest_*.csv")):
        record = read_json_or(path.with_suffix(".json"), {}) or {}
        rows.append({"dataset": path.stem[len("ingest_"):], "tiles": (record.get("summary") or {}).get("tiles", "?"),
                     "ingested": record.get("finished", "?"), "limit": record.get("limit") or ""})
    if rows:
        log_table("ingest files", rows, logger=log)
    else:
        log.info("no ingest file yet: python -m obsflood prepare corpus ingest")
    paths = split_paths(root)
    info = read_json_or(folder / "manifest.json", {}) or {}
    log.info(f"manifest.csv: {info.get('rows', 'absent')} rows" if paths["manifest.csv"].is_file()
             else "manifest.csv: absent")
    split = read_json_or(paths["split.json"], None)
    if split:
        created = split_created(root) or split.get("params", {}).get("created")       # older split.json: params
        log.info(f"split.json: {split.get('counts', {}).get('roles')} (created {created})")
    else:
        log.info("split.json: absent (python -m obsflood prepare corpus split)")
    code = 0
    fid = current_id(root)
    if not fid:
        log.info("freeze: none (python -m obsflood prepare corpus freeze)")
        return code
    try:
        freeze = load_freeze(root, get(ctx.cfg, "corpus.freeze_id"), verify=True)
    except FreezeError as exc:
        log.error(f"freeze: {exc}")
        return 1
    log.info(f"freeze {freeze.freeze_id}: verified")
    table = []
    store = TileStore(root)                         # existence checks only; no label is opened
    for scope in ("pilot", "dev"):
        for role in BUILD_ROLES:
            for dataset, tiles in _by_dataset(freeze.tiles(role, scope)).items():
                table.append({"scope": scope, "role": role, "dataset": dataset, "tiles": len(tiles),
                              "native": sum(store.has(t, "native") for t in tiles),
                              "labels": sum(store.has(t, "labels") for t in tiles)})
    if table:
        log_table("built layers (native / labels)", table, logger=log)
    errors, _ = read_jsonl_lenient(errors_path(root, "build"))
    if errors:
        last = max(e.get("run", "") for e in errors)
        recent = [e for e in errors if e.get("run", "") == last]
        log.info(f"last build run {last}: {len(recent)} failed tile(s) ({errors_path(root, 'build')})")
    return code


def _by_dataset(tiles: Iterable[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for tile in tiles:
        out.setdefault(tile.split("/", 1)[0], []).append(tile)
    return out
