"""The round-3 'evidence' layer (R3.1 section 4): per tile, label-free, on the tile grid.

  jrc           uint8 (H, W)   JRC Global Surface Water occurrence 1984-2020 in percent, 255 = no data
  wshare        float16        share of the valid archive frames below both reference-water thresholds
                               (labels.reference_water vv_db / vh_db), NaN with fewer than min_frames valid frames
  r3            uint8          three-state reference water, index into labels.evidence.R3 (perm, unc, no, na)
  rung          uint8          evidence ladder, index into labels.evidence.RUNGS (registered edges (1, 2));
                               255 outside the valid post SAR
  s2_mndwi, s2_ndwi            float16 event-time Sentinel-2 indices (ImpactMesh's 'event' step), NaN without
  s2_clear      uint8          1 clear sky (SCL 4-7), 0 not clear, 255 no event-time S2
  s2_pre_mndwi  float16        pre-event clear-sky MNDWI ('pre_event' step), NaN without
  s2_pre_clear  uint8          as s2_clear for the pre-event step
  lfdr_w        float16        1 - local fdr of the pixel's (VV, VH) d' from the table of
                               legacy/round4/tools/stage1_lfdr.py (inputs.evidence.lfdr_table, default
                               <corpus_root>/round3/lfdr_table.json; R3.1 section 4.7) for the tile's dataset; NaN
                               without a table, a dataset entry or a finite d'
meta: the sources found (jrc, s2, post2, landcover), the S2 offsets in days from the post pass, the parameters.

Sources: the store's derived (d', obs, R), unified (post, post_smooth, archive frames), landcover (WorldCover) and
native (post2) layers, and the explore caches of 'inputs fetch --layers jrc,s2im' (inputs/jrc.py, inputs/s2im.py;
the same files the archived exploratory fetch tool wrote): <cache_root>/explore/jrc/<dataset>/<key>.npz
(occurrence) and <cache_root>/explore/s2im/<dataset>/<key>.npz (ImpactMesh S2 indices per step). A source that is
absent leaves its arrays at their no-data value (the ladder and R3 then use what remains, as in stage 0). Built by
'python -m obsflood prepare inputs evidence --scope pilot|dev'; rebuild (--force) after 'labels derive' or new caches.
"""
from __future__ import annotations

import time
import traceback
from collections import Counter
from concurrent.futures import as_completed
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from ..config import get
from ..console import banner, get_logger, log_table, progress
from ..io import append_jsonl, load_npz, now_iso
from ..labels import evidence as E
from ..schema import OBS_EXCLUDED
from .jrc import EXPLORE_DIR, explore_cache_path  # noqa: F401 - the cache paths of inputs/jrc.py and inputs/s2im.py
from .jrc import thread_pool

log = get_logger("inputs")
LAYER = "evidence"
KEYS = ("jrc", "wshare", "r3", "rung", "s2_mndwi", "s2_ndwi", "s2_clear", "s2_pre_mndwi", "s2_pre_clear", "lfdr_w")
LFDR_SCHEMA = "obsflood.lfdr_table"


def load_lfdr_table(path: str | Path | None) -> dict | None:
    """The table of legacy/round4/tools/stage1_lfdr.py ({'edges', 'datasets': {dataset: {'w': NB x NB}},
    'sha256'}); None when the file does not exist; ValueError for another schema or a changed body."""
    if path is None:
        return None
    path = Path(path).expanduser()
    if not path.is_file():
        return None
    import hashlib
    import json
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema") != LFDR_SCHEMA:
        raise ValueError(f"{path}: schema {record.get('schema')!r}, expected {LFDR_SCHEMA!r}")
    body = hashlib.sha256(json.dumps(record["datasets"], sort_keys=True).encode("utf-8")).hexdigest()
    if body != record.get("sha256"):
        raise ValueError(f"{path}: sha256 does not match its tables (edited by hand?)")
    record["edges_array"] = np.asarray(record["edges"], np.float64)
    record["w_arrays"] = {d: np.asarray(t["w"], np.float64) for d, t in record["datasets"].items()}
    return record


def lfdr_weights(table: Mapping | None, dataset: str, dvv: np.ndarray, dvh: np.ndarray) -> np.ndarray:
    """w = 1 - lfdr of every pixel from the dataset's table (end bins open); NaN where a d' is not finite or the
    table has no entry for the dataset."""
    out = np.full(np.shape(dvv), np.nan, np.float32)
    if table is None or dataset not in table["w_arrays"]:
        return out
    edges, w = table["edges_array"], table["w_arrays"][dataset]
    nb = len(edges) - 1
    ok = np.isfinite(dvv) & np.isfinite(dvh)
    iv = np.clip(np.searchsorted(edges, np.asarray(dvv)[ok], side="right") - 1, 0, nb - 1)
    ih = np.clip(np.searchsorted(edges, np.asarray(dvh)[ok], side="right") - 1, 0, nb - 1)
    out[ok] = w[iv, ih]
    return out


def _cache(cache_root: str | Path, kind: str, tile: str, shape: tuple[int, int]) -> dict | None:
    path = explore_cache_path(cache_root, kind, tile)
    if not path.is_file():
        return None
    data = load_npz(path)
    for key, value in data.items():
        if key != "meta" and hasattr(value, "shape") and tuple(value.shape[-2:]) != tuple(shape):
            raise ValueError(f"{tile}: explore cache {kind}.{key} has grid {tuple(value.shape[-2:])}, the tile grid "
                             f"is {tuple(shape)}")
    return data


def _step(s2: Mapping, name: str) -> int | None:
    steps = list((s2.get("meta") or {}).get("steps") or [])
    return steps.index(name) if name in steps else None


def _offset(s2: Mapping, index: int | None):
    offsets = list((s2.get("meta") or {}).get("offset_days") or [])
    return offsets[index] if index is not None and index < len(offsets) else None


def evidence_arrays(store, tile: str, cache_root: str | Path, params: Mapping,
                    lfdr_table: Mapping | None = None) -> tuple[dict, dict]:
    """(arrays, meta) of one tile's evidence layer (module docstring); params = labels.observability.derive_params."""
    from ..data.inputs import load_archive_frames, read_derived, read_sar
    from ..labels.observability import boxcar_db
    sar = read_sar(store, tile, "unified")
    valid = sar["valid"]
    shape = tuple(valid.shape)
    unified = store.read(tile, "unified", ["post_smooth"])
    post_s = (np.asarray(unified["post_smooth"], np.float32) if "post_smooth" in unified
              else boxcar_db(sar["post"], int(params["smooth_px"])))
    derived = read_derived(store, tile, shape)
    excluded = valid & (np.asarray(derived["obs"]) == OBS_EXCLUDED)
    sources = {"derived": bool(derived["present"])}

    s2 = _cache(cache_root, "s2im", tile, shape)
    sources["s2"] = s2 is not None
    nan = np.full(shape, np.nan, np.float32)
    out = {"s2_mndwi": nan, "s2_ndwi": nan.copy(), "s2_clear": np.full(shape, E.NODATA, np.uint8),
           "s2_pre_mndwi": nan.copy(), "s2_pre_clear": np.full(shape, E.NODATA, np.uint8)}
    meta: dict = {}
    opt = np.full(shape, E.OPT_NA, np.int64)
    if s2 is not None:
        t_event, t_pre = _step(s2, "event"), _step(s2, "pre_event")
        if t_event is not None:
            out["s2_mndwi"] = np.asarray(s2["mndwi"][t_event], np.float32)
            out["s2_ndwi"] = np.asarray(s2["ndwi"][t_event], np.float32)
            out["s2_clear"] = np.asarray(s2["clear"][t_event]).astype(np.uint8)
            opt = E.opt_codes(out["s2_mndwi"], out["s2_clear"], shape)
            meta["s2_offset_days"] = _offset(s2, t_event)
        if t_pre is not None:
            pre_clear = np.asarray(s2["clear"][t_pre]).astype(np.uint8)
            out["s2_pre_clear"] = pre_clear
            out["s2_pre_mndwi"] = np.where(pre_clear == 1, np.asarray(s2["mndwi"][t_pre], np.float32), np.nan)
            meta["s2_pre_offset_days"] = _offset(s2, t_pre)

    post2 = None
    try:
        from ..io import npz_keys
        if store.has(tile, "native") and "post2" in npz_keys(store.path(tile, "native")):
            raw = np.asarray(store.read(tile, "native", ["post2"])["post2"], np.float32)
            if raw.shape == (2,) + shape and np.isfinite(raw).any():
                post2 = boxcar_db(raw, int(params["smooth_px"]))
    except (OSError, KeyError, ValueError):
        post2 = None
    sources["post2"] = post2 is not None
    post2_codes = E.post2_codes(post2, post_s, float(params["vv_db"]), float(params["vh_db"]), shape)

    jrc = _cache(cache_root, "jrc", tile, shape)
    sources["jrc"] = jrc is not None and "occurrence" in jrc
    occ_raw = np.asarray(jrc["occurrence"]).astype(np.uint8) if sources["jrc"] else np.full(shape, E.NODATA,
                                                                                               np.uint8)
    occ = np.where(occ_raw == E.NODATA, np.nan, occ_raw.astype(np.float32))
    wc = None
    if store.has(tile, "landcover"):
        wc = np.asarray(store.read(tile, "landcover", ["worldcover"])["worldcover"])
        if wc.shape != shape:
            wc = None
    sources["landcover"] = wc is not None

    frames = load_archive_frames(store, tile, "unified", shape=shape, tile_res=sar["res"])
    share = E.water_share(frames, float(params["vv_db"]), float(params["vh_db"]), int(params["min_frames"]), shape)
    rungs = E.rung_codes(derived["dprime"], np.isfinite(derived["dprime"]), derived["dprime_vh"],
                         np.isfinite(derived["dprime_vh"]), opt, post2_codes, excluded)
    rungs = np.where(valid, rungs, E.NODATA)
    r3 = E.r3_codes(derived["refwater"], occ, wc, share)
    arrays = {"jrc": occ_raw, "wshare": share.astype(np.float16), "r3": r3.astype(np.uint8),
              "rung": rungs.astype(np.uint8),
              "s2_mndwi": out["s2_mndwi"].astype(np.float16), "s2_ndwi": out["s2_ndwi"].astype(np.float16),
              "s2_clear": out["s2_clear"], "s2_pre_mndwi": out["s2_pre_mndwi"].astype(np.float16),
              "s2_pre_clear": out["s2_pre_clear"],
              "lfdr_w": lfdr_weights(lfdr_table, tile.split("/", 1)[0], derived["dprime"],
                                     derived["dprime_vh"]).astype(np.float16)}
    sources["lfdr_table"] = (lfdr_table or {}).get("sha256") if lfdr_table and \
        tile.split("/", 1)[0] in lfdr_table["w_arrays"] else None
    meta.update({"sources": sources, "edges": list(E.BASE_EDGES), "definition": "R3.0 section 2",
                 "params": {k: params[k] for k in ("vv_db", "vh_db", "min_frames", "smooth_px")},
                 "built": now_iso()})
    return arrays, meta


def build_tile(store, tile: str, cache_root: str | Path, params: Mapping, force: bool,
               lfdr_table: Mapping | None = None) -> dict:
    if store.has(tile, LAYER) and not force:
        return {"tile": tile, "status": "kept"}
    arrays, meta = evidence_arrays(store, tile, cache_root, params, lfdr_table)
    store.write(tile, LAYER, arrays, meta)
    return {"tile": tile, "status": "built", "jrc": meta["sources"]["jrc"], "s2": meta["sources"]["s2"]}


def run_evidence(ctx, scope: str = "pilot", *, roles: Sequence[str] | None = None, workers: int | None = None,
                 force: bool = False, limit: int | None = None, only: Iterable[str] | None = None) -> dict:
    """Build the evidence layer of every tile of `roles` (default DEV, COMPARE) in `scope` with native, unified and
    derived layers. Returns {'tiles', 'counts', 'failed'}."""
    from ..labels.observability import derive_params
    from ..store import TileStore
    from .batch import SCOPE_ROLES, errors_path, is_sealed_role, scope_tiles
    roles = tuple(roles or SCOPE_ROLES)
    root = Path(ctx.corpus_root)
    cache_root = Path(ctx.local.cache_root)
    store = TileStore(root, guard=None)                    # label-free layers only
    tiles, _ = scope_tiles(ctx.freeze, store, scope, roles=roles, limit=limit, only=only)
    tiles = [t for t in tiles if store.has(t, "unified") and store.has(t, "derived")]
    from ..store import reporting_roles
    role_of = reporting_roles({t: role for role in roles for t in ctx.freeze.tiles(role, scope)},
                              ctx.corpus_root, ctx)          # measurement-seal tiles (record and the computed
                                                             # confirmation set): counted, never named
    params = derive_params(ctx.cfg)
    table_path = get(ctx.cfg, "inputs.evidence.lfdr_table", None) or root / "round3" / "lfdr_table.json"
    table = load_lfdr_table(table_path)
    workers = int(workers if workers is not None else get(ctx.cfg, "inputs.fetch.workers", 4) or 1)
    errors_file = errors_path(root, "evidence")
    banner("inputs evidence: JRC, archive water share, three-state R, evidence ladder, event-time S2 (label-free)", {
        "freeze": ctx.freeze.freeze_id, "scope": scope, "roles": ", ".join(roles), "tiles": len(tiles),
        "caches": cache_root / EXPLORE_DIR, "lfdr table": f"{table_path} (sha256 {table['sha256'][:12]})" if table
        else f"{table_path} absent: lfdr_w stays NaN", "workers": workers, "force": force, "errors": errors_file}, log)
    counts: dict[str, Counter] = {}
    failed = 0
    run_id = now_iso()
    started = time.monotonic()

    def work(tile: str) -> dict:
        try:
            return build_tile(store, tile, cache_root, params, force, table)
        except Exception as error:  # noqa: BLE001 - a tile's failure is recorded, the run goes on
            return {"tile": tile, "status": "error", "error": f"{type(error).__name__}: {error}",
                    "trace": traceback.format_exc(limit=4)}

    with thread_pool(workers) as pool:                   # Ctrl+C cancels the queued tiles
        futures = [pool.submit(work, t) for t in tiles]
        for future in progress(as_completed(futures), total=len(futures), desc="evidence", unit="tile"):
            result = future.result()
            tile = result["tile"]
            dataset = tile.split("/", 1)[0]
            row = counts.setdefault(dataset, Counter())
            row[result["status"]] += 1
            if result.get("jrc"):
                row["with_jrc"] += 1
            if result.get("s2"):
                row["with_s2"] += 1
            if result["status"] == "error":
                failed += 1
                role = role_of.get(tile, "")
                sealed = is_sealed_role(role)
                kind = str(result["error"]).split(":", 1)[0]
                append_jsonl(errors_file, {"run": run_id, "time": now_iso(), "tile": "" if sealed else tile,
                                           "dataset": dataset, "role": role,
                                           "error": kind if sealed else result["error"],
                                           "trace": "" if sealed else result["trace"]})
                if failed <= 10:
                    log.warning(f"a sealed {dataset} tile: {kind}" if sealed else f"{tile}: {result['error']}")
    rows = [{"dataset": d, **{k: c.get(k, 0) for k in ("built", "kept", "error", "with_jrc", "with_s2")}}
            for d, c in sorted(counts.items())]
    log_table("evidence layer", rows, logger=log)
    log.info(f"{len(tiles)} tile(s) in {time.monotonic() - started:.0f} s; {failed} failed")
    return {"tiles": len(tiles), "counts": {d: dict(c) for d, c in counts.items()}, "failed": failed}
