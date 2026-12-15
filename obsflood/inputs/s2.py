"""Optional Sentinel-2 L2A pre-event median composite on each tile grid -> 'optical' (input group 'optical').

Per fetch group one STAC search of sentinel-2-l2a over the union footprint in [post - days_before, post - 1 d] with
eo:cloud_cover < max_cloud. Per tile, items covering it are taken least cloudy first; an item without
s2:processing_baseline is skipped (the reflectance offset is never guessed); its SCL is read first (nearest) and the
item is skipped when no pixel of the tile is clear; then B02, B03, B04, B08, B11, B12 are read (bilinear onto the 10 m
grid) and converted to reflectance ((DN - 1000) / 10000 from baseline 04.00, DN / 10000 before; DN 0 = no data). At
most max_items accepted items; the composite is the per-pixel median over clear observations (SCL classes 0, 1, 2, 3,
8, 9, 10, 11 are not clear). Ported from TRACE-Flood priors/stac.py and priors/composite.py.
"""
from __future__ import annotations

import threading
import time
from collections import Counter
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from ..config import ConfigError, get
from ..console import banner, get_logger, human_time, log_table, stage
from ..io import now_iso, write_json
from ..schema import dataset_of
from .batch import (SCOPE_ROLES, FetchGroup, Outcome, TileInfo, errors_path, make_groups, run_groups, scope_tiles,
                    summarise, tile_infos, union_box)
from .read import HandleCache, SourceMissing, read_onto_grid
from .s1rtc import Network, default_network, footprint_coverage, parse_time, post_anchor
from .stac import PC_STAC, box_polygon, datetime_range

log = get_logger("inputs")

BANDS = ("B02", "B03", "B04", "B08", "B11", "B12")
SCL_INVALID = (0, 1, 2, 3, 8, 9, 10, 11)
BOA_OFFSET_BASELINE = 4.0


@dataclass(frozen=True)
class S2Settings:
    stac_url: str = PC_STAC
    collection: str = "sentinel-2-l2a"
    days_before: int = 60
    max_cloud: float = 60.0
    max_items: int = 12
    scl_invalid: tuple = SCL_INVALID
    block_km: float = 50.0
    read_attempts: int = 4
    workers: int = 8

    @classmethod
    def from_config(cls, cfg: Mapping) -> "S2Settings":
        s = "inputs.s2."
        settings = cls(stac_url=str(get(cfg, "inputs.stac_url", PC_STAC)),
                       collection=str(get(cfg, s + "collection", "sentinel-2-l2a")),
                       days_before=int(get(cfg, s + "days_before", 60)),
                       max_cloud=float(get(cfg, s + "max_cloud", 60)),
                       max_items=int(get(cfg, s + "max_items", 12)),
                       scl_invalid=tuple(int(v) for v in get(cfg, s + "scl_invalid", list(SCL_INVALID))),
                       block_km=float(get(cfg, "inputs.s1.group_block_km", 50)),
                       read_attempts=int(get(cfg, "inputs.fetch.retries", 4)),
                       workers=int(get(cfg, "inputs.fetch.workers", 8)))
        if settings.days_before < 2 or settings.max_items < 1:
            raise ConfigError("inputs.s2.days_before must be >= 2 and max_items >= 1")
        return settings


# ------------------------------------------------------------------ radiometry
def parse_baseline(value) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        raise ValueError(f"unreadable s2:processing_baseline {value!r}") from None


def dn_to_reflectance(dn: np.ndarray, baseline) -> np.ndarray:
    """L2A digital numbers to surface reflectance; baseline >= 04.00 removes the 1000 offset. DN 0 / NaN -> NaN."""
    dn = np.asarray(dn, np.float32)
    offset = 1000.0 if parse_baseline(baseline) >= BOA_OFFSET_BASELINE else 0.0
    with np.errstate(invalid="ignore"):
        out = (dn - offset) / 10000.0
        out[~np.isfinite(dn) | (dn <= 0)] = np.nan
    return out.astype(np.float32)


def scl_clear(scl: np.ndarray, invalid: Sequence[int] = SCL_INVALID) -> np.ndarray:
    scl = np.asarray(scl, np.float32)
    return np.isfinite(scl) & ~np.isin(np.nan_to_num(scl, nan=0).astype(np.int64), list(invalid))


def composite(stack: np.ndarray, clear: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(median (B,H,W) over clear finite observations, clear count (H,W) uint16) of stack (T,B,H,W)."""
    stack = np.asarray(stack, np.float32)
    t, b, h, w = stack.shape
    if t == 0:
        return np.full((b, h, w), np.nan, np.float32), np.zeros((h, w), np.uint16)
    usable = np.asarray(clear, bool) & np.isfinite(stack).all(axis=1)
    count = usable.sum(axis=0)
    masked = np.where(usable[:, None], stack, np.nan)
    masked = np.where((count == 0)[None, None], 0.0, masked)         # no all-NaN slices
    median = np.nanmedian(masked, axis=0).astype(np.float32)
    median[:, count == 0] = np.nan
    return median, count.astype(np.uint16)


def item_record(feature: Mapping) -> dict:
    props = feature.get("properties") or {}
    return {"id": feature.get("id"), "datetime": props.get("datetime"), "cloud_cover": props.get("eo:cloud_cover"),
            "processing_baseline": props.get("s2:processing_baseline"), "platform": props.get("platform"),
            "mgrs_tile": props.get("s2:mgrs_tile")}


def _cloud(feature: Mapping) -> float:
    value = (feature.get("properties") or {}).get("eo:cloud_cover")
    try:
        return float(value)
    except (TypeError, ValueError):
        return 100.0


def footprint_items(features: Iterable[Mapping], box) -> list[Mapping]:
    """Items whose footprint touches the tile box, least cloudy first (then datetime, id)."""
    out = []
    for feature in features:
        bbox = feature.get("bbox")
        bbox = bbox if isinstance(bbox, (list, tuple)) and len(bbox) >= 4 else None
        if footprint_coverage(box, [(feature.get("geometry"), bbox)]) > 0:
            out.append(feature)
    return sorted(out, key=lambda f: (_cloud(f), str((f.get("properties") or {}).get("datetime", "")),
                                      str(f.get("id"))))


def _href(feature: Mapping, band: str) -> str:
    assets = feature.get("assets") or {}
    asset = assets.get(band)
    if asset is None:
        for key, value in assets.items():
            if key.upper().startswith(band.upper()):
                asset = value
                break
    if not isinstance(asset, Mapping) or not asset.get("href"):
        raise KeyError(f"{feature.get('id')}: no asset {band}")
    return str(asset["href"])


def build_tile(info: TileInfo, features: Sequence[Mapping], network: Network, settings: S2Settings,
               handles: HandleCache, *, group_id: str = "") -> tuple[dict, dict]:
    """'optical' arrays and meta of one tile (an empty composite when no item is usable)."""
    anchor = post_anchor(info.row)
    if anchor is None:
        raise ValueError("no post date")
    first, last = anchor.day - timedelta(days=settings.days_before), anchor.day - timedelta(days=1)
    resign = network.signer.resign if network.signer is not None else None
    stacks, clears, records, skipped = [], [], [], Counter()

    def read(feature, band, resampling):
        return read_onto_grid(_href(feature, band), info.grid, resampling=resampling, attempts=settings.read_attempts,
                              resign=resign, handles=handles, sleep=network.sleep, env=network.env)

    for feature in footprint_items(features, info.box):
        if len(records) >= settings.max_items:
            break
        when = parse_time((feature.get("properties") or {}).get("datetime"))
        if when is None or not first <= when.date() <= last:
            skipped["outside_window"] += 1
            continue
        baseline = (feature.get("properties") or {}).get("s2:processing_baseline")
        if baseline is None:
            skipped["no_processing_baseline"] += 1
            continue
        try:
            scl = read(feature, "SCL", "nearest")
            clear = scl_clear(scl, settings.scl_invalid)
            if not clear.any():
                skipped["no_clear_pixel"] += 1
                continue
            bands = [dn_to_reflectance(read(feature, band, "bilinear"), baseline) for band in BANDS]
        except (SourceMissing, KeyError) as exc:
            skipped["missing_asset"] += 1
            log.debug(f"{info.tile}: skip {feature.get('id')}: {exc}")
            continue
        stacks.append(np.stack(bands))
        clears.append(clear)
        records.append(item_record(feature))
    shape = (len(BANDS),) + info.grid.shape
    stack = np.stack(stacks) if stacks else np.zeros((0,) + shape, np.float32)
    clear = np.stack(clears) if clears else np.zeros((0,) + info.grid.shape, bool)
    median, count = composite(stack, clear)
    valid = np.isfinite(median).all(axis=0)
    arrays = {"s2": median.astype(np.float16), "s2_valid": valid.astype(np.uint8)}
    meta = {"tile": info.tile, "group": group_id, "grid": info.grid.to_dict(), "bands": list(BANDS),
            "dates": [r["datetime"] for r in records], "items": records,
            "window": [first.isoformat(), last.isoformat()],
            "max_items": settings.max_items, "scl_invalid": list(settings.scl_invalid), "skipped": dict(skipped),
            "clear_count_median": float(np.median(count)) if count.size else 0.0,
            "valid_fraction": float(valid.mean()) if valid.size else 0.0,
            "units": "surface reflectance (L2A, offset removed from baseline 04.00)", "composite": "median",
            "collection": settings.collection, "built": now_iso()}
    return arrays, meta


def process_group(group: FetchGroup, emit: Callable[[Outcome], None], stop: threading.Event, *,
                  infos: Mapping[str, TileInfo], store, settings: S2Settings, network: Network, force: bool) -> None:
    gid = group.group_id
    work = []
    for tile in group.tiles:
        if not force and store.has(tile, "optical"):
            emit(Outcome(tile, gid, "skipped", "exists"))
            continue
        anchor = post_anchor(infos[tile].row)
        if anchor is None:
            emit(Outcome(tile, gid, "final", "no_post_date", "the manifest row has no post date"))
            continue
        work.append((infos[tile], anchor))
    if not work:
        return
    try:
        box = union_box([i.box for i, _ in work], margin_deg=0.005)
        first = min(a.day for _, a in work) - timedelta(days=settings.days_before)
        last = max(a.day for _, a in work) - timedelta(days=1)
        body = {"collections": [settings.collection], "intersects": box_polygon(box),
                "datetime": datetime_range(first, last), "limit": 250,
                "query": {"eo:cloud_cover": {"lt": settings.max_cloud}}}
        features = network.search(settings.stac_url, body)
    except Exception as exc:  # noqa: BLE001
        for info, _ in work:
            emit(Outcome(info.tile, gid, "error", "search", f"{type(exc).__name__}: {exc}"))
        return
    with HandleCache(network.opener) as handles:
        for info, _anchor in work:
            if stop.is_set():
                return
            try:
                arrays, meta = build_tile(info, features, network, settings, handles, group_id=gid)
                store.write(info.tile, "optical", arrays, meta, purpose="inputs")
                emit(Outcome(info.tile, gid, "ok", "", "", {"items": len(meta["items"]),
                                                            "valid": meta["valid_fraction"]}))
            except Exception as exc:  # noqa: BLE001
                emit(Outcome(info.tile, gid, "error", "read", f"{type(exc).__name__}: {exc}"))


def _caches(cfg: Mapping, workers: int) -> str:
    from .gdal_env import cache_note
    block = get(cfg, "inputs.fetch.gdal_block_cache_mb", None)
    return cache_note(workers, None if block is None else int(block), get(cfg, "inputs.fetch.gdal_cache_mb", 512))


def run_s2(ctx, scope: str = "pilot", *, datasets: Iterable[str] | None = None,
           roles: Sequence[str] = SCOPE_ROLES, workers: int | None = None, force: bool = False,
           limit: int | None = None, network: Network | None = None, refresh_stac: bool = False,
           only: Iterable[str] | None = None) -> dict:
    """Build the 'optical' layer of the scope's tiles. Returns a summary with 'failed'."""
    cfg = ctx.cfg
    settings = S2Settings.from_config(cfg)
    freeze, store = ctx.freeze, ctx.store
    root, cache_root = Path(ctx.corpus_root), Path(ctx.local.cache_root)
    tiles, missing = scope_tiles(freeze, store, scope, roles=roles, datasets=datasets, limit=limit, only=only)
    workers = int(workers if workers is not None else settings.workers)
    banner("inputs s2: Sentinel-2 L2A pre-event median composite -> 'optical'", {
        "freeze": freeze.freeze_id, "scope": scope, "tiles": f"{len(tiles)} with a native layer",
        "collection": f"{settings.collection} at {settings.stac_url}",
        "window": f"[post - {settings.days_before} d, post - 1 d], cloud < {settings.max_cloud:g} %, at most "
                  f"{settings.max_items} items", "bands": ", ".join(BANDS), "workers": workers,
        "caches": _caches(cfg, workers), "force": force, "errors": errors_path(root, "inputs_s2")}, log)
    started = time.monotonic()
    with stage("tile grids and groups", log) as note:
        infos = tile_infos(freeze, store, tiles)
        groups = make_groups(infos, settings.block_km)
        note["summary"] = f"{len(tiles)} tiles in {len(groups)} groups"
    if network is None:
        network = default_network(cfg, cache_root, refresh=refresh_stac)

    def process(group: FetchGroup, emit, stop) -> None:
        process_group(group, emit, stop, infos=infos, store=store, settings=settings, network=network, force=force)

    def done_valid(group: FetchGroup, record: dict) -> bool:
        return set(group.tiles) <= set(record.get("tiles_ok") or []) | set(record.get("tiles_final") or {}) and \
            all(store.has(t, "optical") for t in record.get("tiles_ok") or [] if t in infos)

    with stage(f"optical composites of {len(tiles)} tiles", log) as note:
        outcomes = run_groups("inputs_s2", "s2", groups, process, workers=workers, cache_root=cache_root,
                              corpus_root=root, force=force, done_valid=done_valid, roles=freeze.roles, ctx=ctx)
        counts = Counter(o.status for o in outcomes)
        note["summary"] = ", ".join(f"{counts[s]} {s}" for s in ("ok", "skipped", "final", "error"))
    by = summarise(outcomes)
    rows = [{"dataset": d, "tiles": sum(1 for t in tiles if dataset_of(t) == d), "ok": by.get(d, Counter())["ok"],
             "already": by.get(d, Counter())["skipped"], "final": by.get(d, Counter())["final"],
             "errors": by.get(d, Counter())["error"]} for d in sorted({dataset_of(t) for t in tiles})]
    if rows:
        log_table("inputs s2 summary", rows, logger=log)
    failed = sum(1 for o in outcomes if o.status in ("final", "error"))
    summary = {"finished": now_iso(), "tiles": len(tiles), "ok": counts["ok"], "skipped": counts["skipped"],
               "failed": failed, "errors": counts["error"], "by_dataset": rows}
    write_json(root / "build" / "inputs_s2_summary.json", summary)
    log.info(f"layers in {root / 'tiles'}; {human_time(time.monotonic() - started)}")
    return summary
