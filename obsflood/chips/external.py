"""`chips external`: independent 3 m reference chips (FloodPlanet, UFO) on 10 m grids with the round-5 inputs (K2).

Discovery (labels only by file name and catalogue; nothing is decoded before the ledger record; macOS '__MACOSX'
and '._*' artefacts are skipped):
    floodplanet  <root>/**/<event>/labels/<chip>.tif (event = the folder that holds 'labels'); the acquisition date
                 from the bundled STAC item <root>/**/stac_catalog/<event>/labels/<chip>/<chip>.json (day precision)
    ufo          <root>/**/data/labels/<LOC>_<YYYYMMDD>_<HHMMSS>_*.tif (event = LOC); the time from the name (UTC)
Label codes (chips.external.codes): FloodPlanet 1 not water, 2 water (3 water, older releases), 0 no data;
UFO 0 other, 1 water. Every other value and the raster nodata are unknown.

Per chip: a 10 m grid in the UTM zone of the chip centre covering the label raster; the label is resampled to the
water fraction of each 10 m cell (average of the 3 m pixels; cells less than min_cover labelled are unknown); Sentinel-1 RTC post, pre and archive
statistics with the round-5 chain (inputs.s1rtc.build_tile, post window `post_window_days` around the PlanetScope
time, the nearest pass wins), GLO-30 DEM, HAND and geometry, WorldCover (inputs.terrain.build_tile), JRC occurrence
(inputs.jrc.build_jrc_tile), and d' with the round-5 derivation. The lag is |S1 post start - PlanetScope time| in
hours, or 24 x the calendar-day difference when only the reference date is known (FloodPlanet). A chip is `independent` unless a training event of the corpus (a DEV manifest row) lies within `distance_km`
and `days` of it (the corpus cluster rule).

The build resumes: finished chips stay, final failures (no post pass, no coverage) are recorded in failures.jsonl and
not retried; `workers` threads fetch chips in parallel (each with its own readers).
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .. import ledger
from ..console import get_logger
from ..geo import Grid, box_distance_km, transform_bounds, utm_epsg
from ..io import append_jsonl, now_iso, read_jsonl
from . import format as fmt

log = get_logger("chips.external")
DATASETS = ("floodplanet", "ufo")
CODES = {"floodplanet": {"water": [2, 3], "dry": [1]}, "ufo": {"water": [1], "dry": [0]}}
DEFAULTS = {"codes": CODES, "min_cover": 0.9, "post_window_days": [-3, 3], "max_chips": 0, "workers": 4,
            "seed": 0, "distance_km": 50.0, "days": 30, "res_m": 10.0, "require_corpus": True}
_STAMP = re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})[_T]?(\d{2})(\d{2})(\d{2})(?!\d)")
_DAY = re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)")


def settings(raw: Mapping | None) -> dict:
    out = {**DEFAULTS, **dict(raw or {})}
    unknown = sorted(set(out) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"chips.external: unknown keys {unknown} (known {sorted(DEFAULTS)})")
    lo, hi = out["post_window_days"]
    if not lo <= 0 <= hi:
        raise ValueError("chips.external.post_window_days must bracket 0")
    codes = {**CODES, **dict(out["codes"] or {})}
    for ds, c in codes.items():
        water, dry = {int(v) for v in c.get("water", [])}, {int(v) for v in c.get("dry", [])}
        if not water or not dry or water & dry:
            raise ValueError(f"chips.external.codes.{ds}: needs disjoint, non-empty water and dry codes")
    out["codes"] = codes
    return out


def acquisition_time(name: str) -> tuple[datetime | None, bool]:
    """(time, exact) from a file name: a YYYYMMDD_HHMMSS stamp (exact) or a YYYYMMDD day (approximate)."""
    m = _STAMP.search(name)
    if m:
        y, mo, d, h, mi, s = (int(x) for x in m.groups())
        try:
            return datetime(y, mo, d, h, mi, s, tzinfo=timezone.utc), True
        except ValueError:
            pass
    m = _DAY.search(name)
    if m:
        try:
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), 12, tzinfo=timezone.utc), False
        except ValueError:
            pass
    return None, False


def _stac_time(path: Path, catalogs: Sequence[Path], event: str) -> datetime | None:
    """The datetime of a FloodPlanet label's STAC item (stac_catalog/<event>/labels/<chip>/<chip>.json), or None."""
    for cat in catalogs:
        item = cat / event / "labels" / path.stem / f"{path.stem}.json"
        if item.is_file():
            try:
                value = json.loads(item.read_text(encoding="utf-8"))["properties"]["datetime"]
                d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
                return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
            except (KeyError, ValueError, json.JSONDecodeError):
                return None
    return None


def discover(dataset: str, root: str | Path) -> list[dict]:
    """Reference label files of a dataset: {key, event, path, time, exact} (sorted by key)."""
    root = Path(root)
    if dataset not in DATASETS:
        raise ValueError(f"chips external: unknown dataset {dataset!r} (known {DATASETS})")
    out = []
    catalogs = sorted(c for c in root.rglob("stac_catalog") if c.is_dir() and "__MACOSX" not in c.parts)
    files = {p.resolve(): p for p in list(root.rglob("*.tif")) + list(root.rglob("*.TIF"))}
    for path in sorted(files.values()):
        rel = path.relative_to(root).parts
        if "__MACOSX" in rel or path.name.startswith("._") or "stac_catalog" in rel:
            continue
        parts = [p.lower() for p in rel]
        if dataset == "floodplanet":
            if "labels" not in parts[:-1] and "label" not in parts[:-1]:
                continue
            i = max(i for i, p in enumerate(parts[:-1]) if p in ("labels", "label"))
            if i == 0:
                continue
            event = rel[i - 1]
            t = _stac_time(path, catalogs, event)
            exact = False                          # FloodPlanet dates carry no time of day
            if t is None:
                t, exact = acquisition_time(path.stem)
        else:
            if len(parts) < 3 or parts[-2] != "labels" or parts[-3] != "data":
                continue
            event = path.stem.split("_")[0]
            t, exact = acquisition_time(path.stem)
        out.append({"key": fmt.safe_id(dataset, event, path.stem), "event": f"{dataset}:{event}",
                    "path": str(path), "time": t, "exact": exact})
    seen, unique = set(), []
    for r in out:
        if r["key"] not in seen:
            seen.add(r["key"])
            unique.append(r)
    return sorted(unique, key=lambda r: r["key"])


class LabelGeoreferenceError(ValueError):
    """A label raster without a usable georeference (and no same-size sibling image to take it from)."""


def label_georef(path: str | Path) -> tuple[str, Any, tuple[float, float, float, float]]:
    """(crs, affine transform, bounds) of a label raster. A label stored without a CRS borrows the georeference of the
    same-named image of its chip (FloodPlanet <event>/{PS,S2,L8}/<chip>.tif) when that image has the same size."""
    import rasterio
    from rasterio.transform import array_bounds
    path = Path(path)
    with rasterio.open(path) as src:
        crs, transform, shape = src.crs, src.transform, (src.height, src.width)
    if crs is not None and not transform.is_identity:
        return crs.to_string(), transform, tuple(array_bounds(shape[0], shape[1], transform))   # (w, s, e, n)
    event_dir = path.parent.parent
    for sensor in ("PS", "S2", "L8", "S1"):
        sibling = event_dir / sensor / path.name
        if not sibling.is_file():
            continue
        with rasterio.open(sibling) as src:
            if src.crs is None or src.transform.is_identity or (src.height, src.width) != shape:
                continue
            return src.crs.to_string(), src.transform, tuple(array_bounds(src.height, src.width, src.transform))
    raise LabelGeoreferenceError(f"{path.name}: no CRS / transform, and no same-size georeferenced image of the chip")


def utm_grid(path: str | Path, res: float = 10.0) -> Grid:
    """A north-up UTM grid of `res` metres covering the label raster at `path`."""
    crs, _transform, bounds = label_georef(path)
    lon0, lat0, lon1, lat1 = transform_bounds(crs, "EPSG:4326", bounds)
    epsg = utm_epsg(0.5 * (lon0 + lon1), 0.5 * (lat0 + lat1))
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", f"EPSG:{epsg}", (lon0, lat0, lon1, lat1))
    x0, y0 = np.floor(x0 / res) * res, np.floor(y0 / res) * res
    x1, y1 = np.ceil(x1 / res) * res, np.ceil(y1 / res) * res
    return Grid(f"EPSG:{epsg}", (res, 0.0, float(x0), 0.0, -res, float(y1)), int(round((x1 - x0) / res)),
                int(round((y1 - y0) / res)))


def label_fraction(path: str | Path, grid: Grid, water: Sequence[int] = (1,), dry: Sequence[int] = (0,),
                   min_cover: float = 0.9) -> np.ndarray:
    """(H, W) float32 water fraction of the 3 m label in each grid cell (NaN where less than min_cover is labelled);
    `water` and `dry` are the label codes of the two classes, every other code (and the raster nodata) unknown."""
    import rasterio
    from rasterio.warp import Resampling, reproject
    with rasterio.open(path) as src:
        raw = src.read(1)
        nodata = src.nodata
    crs, transform, _bounds = label_georef(path)
    is_water = np.isin(raw, list(water))
    known = is_water | np.isin(raw, list(dry))
    if nodata is not None:
        known &= raw != nodata
    wet = np.where(known & is_water, 1.0, 0.0).astype(np.float32)
    cover = known.astype(np.float32)
    out_w = np.zeros(grid.shape, np.float32)
    out_c = np.zeros(grid.shape, np.float32)
    import warnings
    from rasterio.errors import NotGeoreferencedWarning
    for src_arr, dst in ((wet, out_w), (cover, out_c)):
        with warnings.catch_warnings():               # in-memory arrays with explicit transforms: not a missing one
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            reproject(src_arr, dst, src_transform=transform, src_crs=crs, dst_transform=grid.affine(),
                      dst_crs=grid.crs, resampling=Resampling.average, src_nodata=None, dst_nodata=0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(out_c >= min_cover, out_w / np.maximum(out_c, 1e-6), np.nan)
    return np.clip(frac, 0.0, 1.0).astype(np.float32)


def training_events(freeze) -> list[tuple[tuple[float, float, float, float], date | None]]:
    """(box, post date) of every DEV manifest row (the events a network may have trained on)."""
    out = []
    if freeze is None:
        return out
    roles = freeze.roles
    for r in freeze.manifest:
        if roles.get(r["tile_id"]) != "DEV":
            continue
        try:
            box = tuple(float(r[k]) for k in ("minlon", "minlat", "maxlon", "maxlat"))
        except (KeyError, TypeError, ValueError):
            continue
        day = None
        if r.get("post_date"):
            try:
                day = date.fromisoformat(str(r["post_date"])[:10])
            except ValueError:
                day = None
        out.append((box, day))
    return out


def is_independent(box: Sequence[float], when: datetime | None, events: Sequence, km: float, days: int) -> bool:
    for ebox, eday in events:
        if box_distance_km(box, ebox) > km:
            continue
        if when is None or eday is None or abs((when.date() - eday).days) <= days:
            return False
    return True


class _Fetcher:
    """Per-thread readers of the round-5 chains."""

    def __init__(self, cfg: Mapping, cache_root: Path, s: Mapping):
        from ..inputs.gdal_env import gdal_env
        from ..inputs.jrc import JrcSources
        from ..inputs.read import HandleCache
        from ..inputs.s1rtc import PassReader, S1Settings, default_network
        from ..inputs.terrain import KINDS, SourceSet, TerrainNetwork
        from ..config import get
        self.settings = replace(S1Settings.from_config(cfg), post_window_days=tuple(int(v) for v in
                                                                                  s["post_window_days"]))
        self.network = default_network(cfg, cache_root)
        self.handles = HandleCache(self.network.opener)
        self.reader = PassReader(self.network, self.settings, self.handles)
        from ..inputs.terrain import _source_dirs
        tnet = TerrainNetwork(env=gdal_env(get(cfg, "inputs.fetch.gdal_cache_mb", 512)))
        dirs = _source_dirs(cfg)                              # inputs.terrain.source_dirs, as the corpus fetch
        self.terrain = {k: SourceSet(k, tnet, source_dirs=dirs.get(k, ()),
                                     cache_dir=cache_root / "inputs" / "terrain" / "sources" / k) for k in KINDS}
        self.jrc = JrcSources(str(get(cfg, "inputs.jrc.source", "pc") or "pc"), cache_root, kinds=("occurrence",),
                              local_dir=get(cfg, "inputs.jrc.local_dir", None))
        self.cfg = cfg

    def close(self) -> None:
        for s in self.terrain.values():
            s.close()
        self.handles.close()

    def fetch(self, ref: Mapping, grid: Grid, chip_id: str) -> tuple[dict, dict]:
        from ..inputs.batch import TileInfo
        from ..inputs.jrc import build_jrc_tile
        from ..inputs.s1rtc import build_tile, group_passes, normalise_items, post_anchor, search_body
        from ..inputs.terrain import build_tile as terrain_tile
        from ..labels.observability import derive_arrays, derive_params
        t: datetime = ref["time"]
        note = ("post_date_source=reference_time;post_time=" + t.strftime("%Y-%m-%dT%H:%M:%SZ") if ref["exact"]
                else "post_date_source=reference_date")
        row = {"post_date": t.date().isoformat(), "note": note}
        box = tuple(float(v) for v in grid.lonlat_bounds())
        info = TileInfo(chip_id, "external", ref["event"], grid, box, row, "")
        anchor = post_anchor(row)
        body = search_body(self.settings, [info], [anchor])
        items, _ = normalise_items(self.network.search(self.settings.stac_url, body))
        passes = group_passes(items, self.settings.pass_gap_minutes)
        product = build_tile(info, passes, self.reader, self.settings, unified=True)
        u_arrays, u_meta = product.unified
        terrain = terrain_tile(info, self.terrain, orbit_state=u_meta.get("orbit_state"))
        t_arrays, _ = terrain.terrain
        lc_arrays, _ = terrain.landcover
        jrc, _ = build_jrc_tile(grid, self.jrc, ["occurrence"])
        derived, _ = derive_arrays({**u_arrays, "meta": u_meta}, t_arrays, lc_arrays, dict(derive_params(self.cfg)))
        return {"unified": u_arrays, "unified_meta": u_meta, "terrain": t_arrays, "landcover": lc_arrays,
                "jrc": jrc["occurrence"], "dprime": derived["dprime"]}, u_meta


def chip_arrays(got: Mapping, frac: np.ndarray, grid: Grid) -> dict:
    from ..data.inputs import upsample_to
    from ..labels.observability import TILE_RES_M
    u = got["unified"]
    post = np.asarray(u["post"], np.float32)
    pre = np.asarray(u["pre"], np.float32)
    valid = np.isfinite(post).all(0) & np.asarray(u["post_valid"]).astype(bool)
    stats = np.asarray(u["stats"], np.float32)
    depth = np.asarray(u["stats_depth"])
    meta = got["unified_meta"]
    factor = float(meta["archive_res_m"]) / TILE_RES_M if meta.get("archive_res_m") else None
    mean = np.where(depth[None] > 0, stats[0], np.nan)
    t = got["terrain"]
    return {"sar": np.stack([post[0], post[1], pre[0], pre[1]]), "valid": valid.astype(np.uint8),
            "dprime": np.asarray(got["dprime"]), "arch_mean": upsample_to(mean, grid.shape, False, factor=factor),
            "archive_depth": np.clip(upsample_to(depth, grid.shape, True, factor=factor), 0, 255).astype(np.uint8),
            "hand": np.asarray(t["hand"]), "slope": np.asarray(t["slope"]),
            "geom": np.asarray(t["geom"]), "worldcover": np.asarray(got["landcover"]["worldcover"]),
            "jrc": np.asarray(got["jrc"]), "label": np.where(np.isfinite(frac), (frac >= 0.5).astype(np.uint8),
                                                             fmt.IGNORE).astype(np.uint8),
            "label_frac": frac}


def build(dataset: str, root: str | Path, out_root: str | Path, name: str, cfg: Mapping, *, cache_root: str | Path,
          runs_root: str | Path, freeze=None, config_digest: str = "", fetcher_factory=None) -> fmt.ChipSet:
    """Build (or resume) the reference chip set `name` of `dataset` under out_root."""
    s = settings((cfg.get("chips") or {}).get("external"))
    if freeze is None and bool(s["require_corpus"]):
        raise ValueError("chips external: the independence rule needs the frozen corpus (pass freeze, or set "
                         "chips.external.require_corpus: false to mark every reference independent unchecked)")
    refs = [r for r in discover(dataset, root) if r["time"] is not None]
    if int(s["max_chips"]) and len(refs) > int(s["max_chips"]):
        refs = sorted(refs, key=lambda r: hashlib.sha256(f"{s['seed']}|{r['key']}".encode()).hexdigest())
        refs = sorted(refs[: int(s["max_chips"])], key=lambda r: r["key"])
    if not refs:
        raise FileNotFoundError(f"chips external: no {dataset} label files with an acquisition date under {root}")
    path = Path(out_root) / name
    if fmt.is_done(path):
        return fmt.ChipSet(path)
    w = fmt.configure(fmt.resume_writer(out_root, name, f"external:{dataset}", {"external": s, "root": str(root)}),
                      cfg)
    failures_file = path / "failures.jsonl"
    failed = {r["chip_id"] for r in read_jsonl(failures_file)} if failures_file.is_file() else set()
    covered_file = path / "ledger_keys.json"            # reference keys already recorded (local, never the ledger)
    covered = set(json.loads(covered_file.read_text(encoding="utf-8"))) if covered_file.is_file() else set()
    new_keys = sorted(r["key"] for r in refs if r["key"] not in covered)
    if new_keys:                                           # recorded before the first decode of these labels
        rec = ledger.append(ledger.ledger_path(runs_root), dataset=dataset, split="reference", purpose="k2_build",
                            ids=new_keys, config_digest=config_digest, note=f"chips external {name}")
        records = json.loads((path / "LEDGER").read_text(encoding="utf-8")) if (path / "LEDGER").is_file() else []
        records = records if isinstance(records, list) else [records]
        (path / "LEDGER").write_text(json.dumps(records + [rec]), encoding="utf-8")
        covered_file.write_text(json.dumps(sorted(covered | set(new_keys))), encoding="utf-8")
    recs = json.loads((path / "LEDGER").read_text(encoding="utf-8"))
    w.exposure.extend(recs if isinstance(recs, list) else [recs])
    if freeze is None:
        w.notes.append("independence unchecked: no frozen corpus (require_corpus: false)")
    events = training_events(freeze)
    todo = [r for r in refs if r["key"] not in w.ids and r["key"] not in failed]
    lock = threading.Lock()
    local = threading.local()
    fetchers: list = []
    make = fetcher_factory or (lambda: _Fetcher(cfg, Path(cache_root), s))

    def work(ref: Mapping) -> str:
        if not hasattr(local, "f"):
            local.f = make()
            with lock:
                fetchers.append(local.f)
        try:                                   # a problem of the local label file is final: a rerun cannot fix it
            grid = utm_grid(ref["path"], float(s["res_m"]))
            codes = s["codes"][dataset]
            frac = label_fraction(ref["path"], grid, codes["water"], codes["dry"], float(s["min_cover"]))
        except Exception as exc:  # noqa: BLE001
            raise _Final(f"label_file:{type(exc).__name__}: {exc}"[:200]) from exc
        if not np.isfinite(frac).any():
            raise _Final("empty_label")
        try:
            got, u_meta = local.f.fetch(ref, grid, ref["key"])
        except Exception as exc:  # noqa: BLE001 - a final failure of the chain is recorded, others retried later
            reason = getattr(exc, "reason", None)
            if reason:
                raise _Final(str(reason)) from exc
            raise
        arrays = chip_arrays(got, frac, grid)
        start = (u_meta.get("post_pass") or {}).get("datetime")
        lag = None
        if start:
            s1 = datetime.fromisoformat(start.replace("Z", "+00:00"))
            lag = (abs((s1 - ref["time"]).total_seconds()) / 3600.0 if ref["exact"]
                   else 24.0 * abs((s1.date() - ref["time"].date()).days))
        box = tuple(float(v) for v in grid.lonlat_bounds())
        meta = {"dataset": dataset, "chip_id": ref["key"], "event": ref["event"], "cluster": ref["event"],
                "split": "reference", "sar_channels": ["post_vv", "post_vh", "pre_vv", "pre_vh"],
                "label_scheme": "water2", "label_source": f"{dataset}_3m_planetscope", "post_time": start,
                "ref_time": ref["time"].isoformat(), "ref_time_exact": ref["exact"], "lag_hours": lag,
                "independent": is_independent(box, ref["time"], events, float(s["distance_km"]), int(s["days"])),
                "source": Path(ref["path"]).name, "grid": grid.to_dict(),
                "s1": {k: u_meta.get(k) for k in ("post_match", "post_offset_days", "relative_orbit", "orbit_state")}}
        with lock:
            w.add(arrays, meta)
        return "ok"

    counts: dict[str, int] = {}
    try:
        with ThreadPoolExecutor(max_workers=max(1, int(s["workers"]))) as pool:
            futures = {pool.submit(work, r): r for r in todo}
            for fut in as_completed(futures):
                ref = futures[fut]
                try:
                    status = fut.result()
                except _Final as exc:
                    status = f"final:{exc}"
                    append_jsonl(failures_file, {"chip_id": ref["key"], "reason": str(exc), "time": now_iso()})
                except Exception as exc:  # noqa: BLE001 - transient: retried by the next run
                    status = f"error:{type(exc).__name__}"
                    log.warning(f"chips external {dataset}: {ref['key']} failed ({type(exc).__name__}: {exc})"[:300])
                counts[status] = counts.get(status, 0) + 1
    finally:
        for f in fetchers:
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass
    retry = sum(v for k, v in counts.items() if k.startswith("error"))
    log.info(f"chips external {dataset}: {counts}; {len(w.ids)} chips written")
    if retry:
        raise RuntimeError(f"chips external {dataset}: {retry} chips failed transiently; rerun the same command to "
                           f"resume ({len(w.ids)} chips kept)")
    w.notes.append(f"final failures: {len(failed) + sum(v for k, v in counts.items() if k.startswith('final'))}")
    return w.close({"dataset": dataset, "references": len(refs), "counts": counts})


class _Final(Exception):
    """A chip that cannot be built (recorded, not retried)."""
