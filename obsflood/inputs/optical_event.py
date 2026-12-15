"""Event-time optical context of a short list of example tiles (figures): the clearest Sentinel-2 L2A scene within
+- inputs.optical_event.days of the unified post date, on the tile grid.

Per tile (a DEV tile with a native layer; others are refused and only counted):
  post date   the unified post pass date (post_pass.date, else post_date + post_offset_days of the unified meta), else
              the manifest post date (meta post_source says which);
  ImpactMesh  the 'event' step of the tile's local S2L2A store first (a member downloaded by 'inputs fetch --layers
              s2im --remote' or the split's local tar, read with the s2im reader; a name-only activation is refused
              by the reader), when its date lies within the window (or is unknown) and it has a clear pixel; else, and
              for every other dataset, Planetary Computer:
  PC          one STAC search (inputs.stac_url, collection inputs.optical_event.collection, the tile box, the window,
              eo:cloud_cover < inputs.optical_event.max_cloud; cached under cache_root/stac like the S1 chain), items
              touching the tile with an s2:processing_baseline (the reflectance offset is never guessed), least cloudy
              first, at most inputs.optical_event.max_candidates (default 6): the SCL of each is read onto the tile
              grid (nearest; assets signed like the S1 chain) and the candidate with the largest clear share (SCL 4,
              5, 6, 7 over all tile pixels) wins (ties: the smaller |offset|, then the lower cloud cover, then the
              id); its B02, B03, B04, B08, B11 are read (bilinear) and converted to reflectance ((DN - 1000) / 10000
              from baseline 04.00, DN / 10000 before; DN 0 = no data).
Cache <cache_root>/mainline/optical/<dataset>/<key>.npz: rgb (3, H, W) float16 reflectance (B04, B03, B02), nir (B08)
and swir1 (B11) float16 (NaN = no data), scl uint8 (0 = no data); meta: source (impactmesh_event | planetary_computer),
date, datetime, offset_days (scene date minus post date), cloud_share (SCL 3, 8, 9, 10 among the pixels with data),
clear_share, nodata_share, post_date, post_source, the item or member, the candidates tried, the window, units.
A tile without any scene with data in the window is reported 'no_scene' (nothing written: a rerun tries it again,
from the cached STAC answer; --refresh-stac (refresh=True) asks the STAC API again).
ImpactMesh store values are divided by 10000 without an offset (the store records no processing baseline; meta
radiometry says so). Label-free: the store is opened without a label guard.

    python -m obsflood --config configs/mainline.yaml inputs fetch --layers optical_event --scope dev
        --tiles-from example_tiles.txt [--refresh-stac] [--force]
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import as_completed
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..config import get
from ..console import banner, progress
from ..io import load_npz, now_iso, save_npz
from ..schema import dataset_of
from .jrc import LOG, keyed_path, label_free_store, post_pass_date, record_error, route, thread_pool, unified_meta

KIND = "optical_event"
BANDS = ("B02", "B03", "B04", "B08", "B11")
RGB = ("B04", "B03", "B02")
SCL_CLEAR = (4, 5, 6, 7)
SCL_CLOUD = (3, 8, 9, 10)                 # cloud shadow, cloud medium / high probability, thin cirrus
ALIASES = {"blue": ("B02", "B2", "BLUE"), "green": ("B03", "B3", "GREEN"), "red": ("B04", "B4", "RED"),
           "nir": ("B08", "B8", "NIR"), "swir1": ("B11", "SWIR1", "SWIR16"), "scl": ("SCL",)}
ROLE_OF_BAND = {"B02": "blue", "B03": "green", "B04": "red", "B08": "nir", "B11": "swir1"}
SOURCES = ("impactmesh_event", "planetary_computer")


def optical_root(cache_root: str | Path) -> Path:
    return Path(cache_root) / "mainline" / "optical"


def optical_path(cache_root: str | Path, tile: str) -> Path:
    """<cache_root>/mainline/optical/<dataset>/<key>.npz."""
    return keyed_path(optical_root(cache_root), tile)


def settings_of(cfg: Mapping) -> dict:
    from .stac import PC_STAC
    return {"stac_url": str(get(cfg, "inputs.stac_url", PC_STAC)),
            "collection": str(get(cfg, "inputs.optical_event.collection", "sentinel-2-l2a")),
            "days": int(get(cfg, "inputs.optical_event.days", 10)),
            "max_cloud": float(get(cfg, "inputs.optical_event.max_cloud", 80)),
            "max_candidates": int(get(cfg, "inputs.optical_event.max_candidates", 6)),
            "read_attempts": int(get(cfg, "inputs.fetch.retries", 4)),
            "workers": int(get(cfg, "inputs.fetch.workers", 4) or 1)}


# ------------------------------------------------------------------ shares and arrays
def scl_shares(scl: np.ndarray) -> dict:
    """clear_share (SCL 4-7 over every pixel), cloud_share (SCL 3, 8, 9, 10 over the pixels with data, NaN without
    data) and nodata_share (SCL 0 or not finite) of a scene classification on the tile grid."""
    s = np.nan_to_num(np.asarray(scl, np.float64), nan=0.0).astype(np.int64)
    data = s > 0
    n = max(s.size, 1)
    return {"clear_share": round(float(np.isin(s, SCL_CLEAR).sum()) / n, 4),
            "cloud_share": round(float(np.isin(s[data], SCL_CLOUD).mean()), 4) if data.any() else None,
            "nodata_share": round(float((~data).sum()) / n, 4)}


def _arrays(bands: Mapping[str, np.ndarray], scl: np.ndarray) -> dict:
    """The cache arrays from reflectance bands (float, NaN = no data) and the SCL (NaN or 0 = no data)."""
    rgb = np.stack([np.asarray(bands[b], np.float32) for b in RGB])
    return {"rgb": rgb.astype(np.float16), "nir": np.asarray(bands["B08"], np.float32).astype(np.float16),
            "swir1": np.asarray(bands["B11"], np.float32).astype(np.float16),
            "scl": np.clip(np.nan_to_num(np.asarray(scl, np.float64), nan=0.0), 0, 255).astype(np.uint8)}


def post_of(store, freeze, tile: str) -> tuple[date | None, str]:
    """(post date, its source): the unified post pass date, else the manifest post date."""
    day = post_pass_date(unified_meta(store, tile))
    if day is not None:
        return day, "unified post pass"
    from .s1rtc import post_anchor
    anchor = post_anchor(freeze.manifest_by_id.get(tile) or {})
    return (anchor.day, "manifest post date") if anchor is not None else (None, "")


# ------------------------------------------------------------------ ImpactMesh: the local event step
def impactmesh_event(reader, row: Mapping, grid, explore: Path, post: date, days: int) -> tuple[dict | None, dict]:
    """(arrays or None, record) of the 'event' step of a tile's local S2L2A store (module docstring); the record
    says why the step is not used."""
    from .s2im import S2_STEPS, band_index, member_file, onto_grid, open_s2_store, s2_tars, same_grid, store_grid
    pid = str(row.get("native_id"))
    membership = reader.membership()
    if pid not in membership:
        return None, {"reason": "not in the ImpactMesh split lists"}
    member = member_file(explore, pid)
    if not member.is_file() and not s2_tars(reader)[membership[pid][0]].is_file():
        return None, {"reason": "no local S2L2A member or tar"}
    store, source = open_s2_store(reader, row, member if member.is_file() else None)
    times = list(store["times"])
    if len(times) != len(S2_STEPS):
        return None, {"reason": f"{len(times)} timesteps (expected {len(S2_STEPS)})", "member": source}
    t = S2_STEPS.index("event")
    try:
        day = date.fromisoformat(str(times[t])[:10]) if times[t] else None
    except ValueError:
        day = None
    offset = (day - post).days if day is not None else None
    if offset is not None and abs(offset) > days:
        return None, {"reason": f"event step {offset:+d} days from the post date", "member": source}
    cube = np.asarray(store["cube"][t], np.float64)
    idx = {b: band_index(store["bands"], ROLE_OF_BAND[b], ALIASES) for b in BANDS}
    lacking = [b for b, i in idx.items() if i is None]
    if lacking:
        return None, {"reason": f"bands {lacking} missing", "member": source}
    values = {b: cube[i] for b, i in idx.items()}
    valid = np.ones(cube.shape[-2:], bool)
    for v in values.values():
        valid &= np.isfinite(v) & (v > 0)
        if store["fill"] is not None:
            valid &= v != store["fill"]
    scale = 10000.0 if valid.any() and float(np.nanmax(values["B02"][valid])) > 2.0 else 1.0
    if store["scl"] is not None:
        scl = np.asarray(store["scl"][t], np.float64)
        scl_rule = "SCL array"
    else:
        scl_index = band_index(store["bands"], "scl", ALIASES)
        scl = cube[scl_index] if scl_index is not None else None
        scl_rule = "SCL band" if scl is not None else "no SCL: blue reflectance < 0.2 marked clear (4)"
    if scl is None:
        scl = np.where(valid, np.where(values["B02"] / scale < 0.2, 4.0, 9.0), 0.0)
    scl = np.where(valid, np.nan_to_num(scl, nan=0.0), 0.0)
    layers = {b: np.where(valid, values[b] / scale, np.nan).astype(np.float32)[None] for b in BANDS}
    layers["scl"] = scl.astype(np.float32)[None]
    src = store_grid(store, grid)
    warped = onto_grid(layers, src, grid)
    scl_tile = np.nan_to_num(warped["scl"][0], nan=0.0)
    arrays = _arrays({b: warped[b][0] for b in BANDS}, scl_tile)
    shares = scl_shares(arrays["scl"])
    record = {"member": source, "date": day.isoformat() if day else None, "datetime": str(times[t]) or None,
              "offset_days": offset, "scl_rule": scl_rule,
              "warp": "identity" if same_grid(src, grid) else "nearest onto the tile grid",
              "radiometry": f"store values / {scale:g} (no processing-baseline offset removed)", **shares}
    if shares["clear_share"] <= 0:
        return None, {**record, "reason": "event step without a clear pixel"}
    return arrays, record


# ------------------------------------------------------------------ Planetary Computer: the clearest scene
def _offset(feature: Mapping, post: date) -> int | None:
    from .s1rtc import parse_time
    when = parse_time((feature.get("properties") or {}).get("datetime"))
    return (when.date() - post).days if when is not None else None


def _cloud(feature: Mapping) -> float:
    value = (feature.get("properties") or {}).get("eo:cloud_cover")
    try:
        return float(value)
    except (TypeError, ValueError):
        return 100.0


def candidates(features: Iterable[Mapping], box: Sequence[float], post: date, days: int, max_cloud: float,
               max_candidates: int) -> tuple[list[Mapping], Counter]:
    """(items touching the box within +-days of post with a processing baseline and cloud cover below max_cloud,
    least cloudy first, then the smaller |offset|, then the id, at most max_candidates; Counter of the others)."""
    from .s2 import footprint_items
    skipped: Counter = Counter()
    kept = []
    for feature in footprint_items(features, box):
        offset = _offset(feature, post)
        props = feature.get("properties") or {}
        if offset is None or abs(offset) > days:
            skipped["outside_window"] += 1
        elif props.get("s2:processing_baseline") is None:
            skipped["no_processing_baseline"] += 1
        elif _cloud(feature) >= max_cloud:
            skipped["too_cloudy"] += 1
        else:
            kept.append(feature)
    kept.sort(key=lambda f: (_cloud(f), abs(_offset(f, post)), str(f.get("id"))))
    if len(kept) > max_candidates:
        skipped["beyond_max_candidates"] += len(kept) - max_candidates
    return kept[:max_candidates], skipped


def search_body(settings: Mapping, box: Sequence[float], post: date) -> dict:
    from .stac import box_polygon, datetime_range
    days = int(settings["days"])
    return {"collections": [settings["collection"]], "intersects": box_polygon(box),
            "datetime": datetime_range(post - timedelta(days=days), post + timedelta(days=days)), "limit": 250,
            "query": {"eo:cloud_cover": {"lt": float(settings["max_cloud"])}}}


def clearest_scene(grid, box: Sequence[float], post: date, network, settings: Mapping) -> tuple[dict | None, dict]:
    """(arrays or None, record) of the clearest Planetary Computer scene of the window (module docstring)."""
    from .read import HandleCache, SourceMissing, read_onto_grid
    from .s2 import _href, dn_to_reflectance, item_record
    features = network.search(settings["stac_url"], search_body(settings, box, post))
    chosen, skipped = candidates(features, box, post, int(settings["days"]), float(settings["max_cloud"]),
                                 int(settings["max_candidates"]))
    resign = network.signer.resign if network.signer is not None else None
    tried = []
    best = None
    with HandleCache(network.opener) as handles:
        def read(feature, band, resampling):
            return read_onto_grid(_href(feature, band), grid, resampling=resampling,
                                  attempts=int(settings["read_attempts"]), resign=resign, handles=handles,
                                  sleep=network.sleep, env=network.env)

        for feature in chosen:
            rec = {**item_record(feature), "offset_days": _offset(feature, post)}
            try:
                scl = read(feature, "SCL", "nearest")
            except (SourceMissing, KeyError) as exc:
                rec["status"] = f"missing SCL ({type(exc).__name__})"
                tried.append(rec)
                continue
            rec.update(scl_shares(scl))
            tried.append(rec)
            key = (-rec["clear_share"], abs(rec["offset_days"]), _cloud(feature), str(feature.get("id")))
            if rec["nodata_share"] < 1.0 and (best is None or key < best[0]):
                best = (key, feature, scl, rec)
        record = {"found": len(features), "skipped": dict(skipped), "candidates": tried}
        if best is None:
            return None, {**record, "reason": "no scene with data in the window"}
        _, feature, scl, rec = best
        baseline = (feature.get("properties") or {}).get("s2:processing_baseline")
        bands = {b: dn_to_reflectance(read(feature, b, "bilinear"), baseline) for b in BANDS}
    arrays = _arrays(bands, scl)
    when = str((feature.get("properties") or {}).get("datetime") or "")
    record.update({"item": item_record(feature), "date": when[:10] or None, "datetime": when or None,
                   "offset_days": rec["offset_days"], "clear_share": rec["clear_share"],
                   "cloud_share": rec["cloud_share"], "nodata_share": rec["nodata_share"],
                   "radiometry": "L2A reflectance, offset removed from baseline 04.00"})
    return arrays, record


# ------------------------------------------------------------------ the fetch
def build_optical(tile: str, *, store, freeze, network, settings: Mapping, reader=None,
                  explore: Path | None = None) -> tuple[dict | None, dict]:
    """(arrays or None, meta) of one tile (module docstring)."""
    grid = store.grid(tile)
    box = grid.lonlat_bounds()
    post, post_source = post_of(store, freeze, tile)
    if post is None:
        return None, {"tile": tile, "status": "no_post_date"}
    days = int(settings["days"])
    meta = {"tile": tile, "post_date": post.isoformat(), "post_source": post_source,
            "window": [(post - timedelta(days=days)).isoformat(), (post + timedelta(days=days)).isoformat()],
            "bands": {"rgb": list(RGB), "nir": "B08", "swir1": "B11"}, "units": "surface reflectance",
            "collection": settings["collection"], "grid": grid.to_dict()}
    if dataset_of(tile) == "impactmesh":
        if reader is None:
            meta["local"] = {"reason": "no ImpactMesh reader (raw paths not configured)"}
        else:
            try:
                arrays, record = impactmesh_event(reader, freeze.manifest_by_id.get(tile) or {}, grid,
                                                  Path(explore), post, days)
            except Exception as exc:  # noqa: BLE001 - the local store is a first choice only; PC follows
                arrays, record = None, {"reason": f"{type(exc).__name__}: {str(exc)[:200]}"}
            if arrays is not None:
                meta.update({"source": "impactmesh_event", **record, "built": now_iso()})
                return arrays, meta
            meta["local"] = record
    arrays, record = clearest_scene(grid, box, post, network, settings)
    meta.update(record)
    if arrays is None:
        meta["status"] = "no_scene"
        return None, meta
    meta.update({"source": "planetary_computer", "built": now_iso()})
    return arrays, meta


def fetch_optical(ctx, tiles: Sequence[str], *, force: bool = False, log=None, workers: int | None = None,
                  network=None, reader: Any = "auto", refresh: bool = False) -> dict:
    """The event-time optical cache of `tiles` (a short list of example DEV tiles; module docstring). network: an
    s1rtc.Network (default: STAC search cached under cache_root/stac, asked again with `refresh`, Planetary Computer
    signing); reader: the ImpactMesh reader ('auto' builds it when the list holds ImpactMesh tiles; None skips the
    local store).
    Returns {'status', 'reason', 'tiles', 'ok', 'skipped', 'failed', 'counts', 'by_source', 'outputs'}."""
    log = log or LOG
    cfg = ctx.cfg
    settings = settings_of(cfg)
    store = label_free_store(ctx)
    freeze = ctx.freeze
    cache_root = Path(ctx.local.cache_root)
    errors = optical_root(cache_root) / "errors.jsonl"
    roles = freeze.roles
    counts: Counter = Counter()
    wanted = []
    for tile in dict.fromkeys(str(t) for t in tiles):
        if roles.get(tile) != "DEV":
            counts["refused_not_dev"] += 1                 # counted, never named
        elif not store.has(tile, "native"):
            counts["no_native"] += 1
        else:
            wanted.append(tile)
    todo = [t for t in wanted if force or not optical_path(cache_root, t).is_file()]
    counts["cached"] = len(wanted) - len(todo)
    workers = max(1, min(int(workers if workers is not None else settings["workers"]), max(1, len(todo))))
    banner("inputs optical_event: the clearest Sentinel-2 L2A scene around the post date (label-free)", {
        "freeze": freeze.freeze_id, "tiles": f"{len(wanted)} of {len(list(tiles))} listed",
        "to build": len(todo), "left out": {k: v for k, v in counts.items() if k != "cached"} or "-",
        "source": f"ImpactMesh event step first, then {settings['collection']} at {settings['stac_url']}",
        "proxy": route(settings["stac_url"]),
        "window": f"post date +- {settings['days']} d, cloud < {settings['max_cloud']:g} %, at most "
                  f"{settings['max_candidates']} candidates", "cache": optical_root(cache_root),
        "workers": workers, "force": force, "STAC": "asked again" if refresh else "search cache", "errors": errors},
        log)
    if not todo:
        return _result(counts, wanted, {}, cache_root, "no tile to build" if not wanted else "every tile cached")
    if network is None:
        from .s1rtc import default_network
        network = default_network(cfg, cache_root, refresh=refresh)
    if isinstance(reader, str) and reader == "auto":
        reader = None
        if any(dataset_of(t) == "impactmesh" for t in todo):
            try:
                from .s2im import impactmesh_reader
                reader = impactmesh_reader(ctx)
            except Exception as exc:  # noqa: BLE001 - the local store is optional: Planetary Computer follows
                log.warning(f"optical_event: no ImpactMesh reader ({type(exc).__name__}: {exc}); Planetary "
                            "Computer only")
    explore = cache_root / "explore"
    by_source: Counter = Counter()

    def work(tile: str) -> str:
        arrays, meta = build_optical(tile, store=store, freeze=freeze, network=network, settings=settings,
                                     reader=reader, explore=explore)
        if arrays is None:
            return meta.get("status", "no_scene")
        save_npz(optical_path(cache_root, tile), arrays, meta=meta)
        log.info(f"optical_event {tile}: {meta['source']} {meta.get('date')} ({meta.get('offset_days')} d), clear "
                 f"{meta.get('clear_share')}, cloud {meta.get('cloud_share')}")
        return meta["source"]

    with thread_pool(workers) as pool:                   # Ctrl+C cancels the queued tiles
        futures = {pool.submit(work, t): t for t in todo}
        for future in progress(as_completed(futures), total=len(futures), desc="optical_event", unit="tile"):
            tile = futures[future]
            try:
                outcome = future.result()
            except Exception as error:  # noqa: BLE001 - recorded, the other tiles go on
                counts["failed"] += 1
                record_error(errors, tile, error)
                log.warning(f"optical_event {tile}: {type(error).__name__}: {str(error)[:300]}")
                continue
            if outcome in SOURCES:
                counts["done"] += 1
                by_source[outcome] += 1
            else:
                counts[outcome] += 1
    if counts.get("no_scene") and not refresh:
        log.info(f"optical_event: {counts['no_scene']} tile(s) without a scene in the window (nothing written); the "
                 "STAC answers are cached: --refresh-stac asks the API again (or widen inputs.optical_event.days / "
                 "max_cloud)")
    return _result(counts, wanted, by_source, cache_root, "")


def _result(counts: Counter, wanted: Sequence[str], by_source: Mapping, cache_root: Path, reason: str) -> dict:
    failed = int(counts.get("failed", 0))
    done = int(counts.get("done", 0))
    if not wanted:
        status = "skipped"
    elif failed and not done and not counts.get("cached"):
        status = "failed"
    elif failed or counts.get("no_scene") or counts.get("no_post_date"):
        status = "partial"
    else:
        status = "done"
    outputs = [str(optical_path(cache_root, t).relative_to(cache_root)) for t in wanted
               if optical_path(cache_root, t).is_file()]
    return {"layer": KIND, "status": status, "reason": reason or ", ".join(
        f"{k} {v}" for k, v in sorted(counts.items()) if v and k not in ("done", "cached")),
        "tiles": len(wanted), "ok": done, "skipped": int(counts.get("cached", 0)), "failed": failed,
        "counts": {k: int(v) for k, v in counts.items() if v}, "by_source": dict(by_source), "outputs": outputs}


def read_optical_event(ctx, tile: str) -> dict | None:
    """The cached event-time optical scene of a tile: {'rgb' (3, H, W) float32 reflectance (B04, B03, B02), 'nir',
    'swir1' float32, 'scl' uint8, 'date', 'offset_days', 'cloud_share', 'clear_share', 'source', 'meta'}; None
    without a cache."""
    path = optical_path(ctx.local.cache_root, tile)
    if not path.is_file():
        return None
    data = load_npz(path)
    meta = data.get("meta") or {}
    return {"rgb": np.asarray(data["rgb"], np.float32), "nir": np.asarray(data["nir"], np.float32),
            "swir1": np.asarray(data["swir1"], np.float32), "scl": np.asarray(data["scl"], np.uint8),
            "date": meta.get("date"), "offset_days": meta.get("offset_days"), "cloud_share": meta.get("cloud_share"),
            "clear_share": meta.get("clear_share"), "source": meta.get("source"), "meta": meta}


def optical_status(cache_root: str | Path, tiles: Iterable[str]) -> int:
    return sum(optical_path(cache_root, t).is_file() for t in tiles)
