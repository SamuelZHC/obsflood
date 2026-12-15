"""Shared definitions of the mainline measurement (docs/MAINLINE_ZH.md): datasets, the codes and axes of the per-tile
count cubes, the pilot scope, guarded label reads, events and dependence clusters, stage folders, writers and a
parallel map with a progress bar and per-tile failure capture.

Every module of obsflood.measure, obsflood.diag and obsflood.viz takes its codes from here; none defines its own.

Label rules (enforced by the store's LabelGuard, repeated here as a policy check):
  * labels and CEMS reference layers are read only for pilot DEV tiles of the frozen split (scope 'pilot');
  * tiles of the measurement seal (obsflood.measure.seal) are never read before a verified registration;
  * label-free layers (unified, terrain, landcover, derived, evidence, observe) may be read for any DEV tile.
"""
from __future__ import annotations

import hashlib
import math
import threading
import time
from collections import Counter, OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from ..config import ConfigError, get
from ..io import write_csv, write_json
from ..schema import AUX_DATASETS, DRY, MAIN_DATASETS, NEW, OLD, UNKNOWN, WATER, dataset_of

# ------------------------------------------------------------------ datasets
DON = tuple(MAIN_DATASETS)                     # kurosiwo, impactmesh, geoid: labels assert dry / old / new water
DW = tuple(AUX_DATASETS) + ("gf_floodnet",)    # labels assert dry / water only
SCOPES = ("pilot", "dev")

# ------------------------------------------------------------------ cube axes (the order is the array order)
# Label axis: the schema codes D 0, O 1, N 2, W 3, U 255 mapped to 0..4.
LABELS = ("D", "O", "N", "W", "U")
LABEL_INDEX = {DRY: 0, OLD: 1, NEW: 2, WATER: 3, UNKNOWN: 4}
# Reference axis: the CEMS raster codes as stored (labels/cems.py: 0 outside the AOI, 1 observed flood,
# 2 reference / hydrography water, 3 AOI not flood).
REFS = ("outside", "flood", "hydro", "aoi")
REF_OUTSIDE, REF_FLOOD, REF_HYDRO, REF_AOI = 0, 1, 2, 3
# Evidence tier axis (observe layer 'tier'): the registered three-tier ladder (visible, weak, none) with 'none' split
# into a flat part and two brightening sub-tiers, plus the excluded pixels. Codes 2 + 3 + 4 are the registered
# 'none' tier (no SAR darkening). Pixels outside the valid post are TIER_INVALID and never counted.
TIERS = ("visible", "weak", "none_flat", "bright_weak", "bright_strong", "excluded")
TIER_VISIBLE, TIER_WEAK, TIER_FLAT, TIER_BRIGHT_WEAK, TIER_BRIGHT_STRONG, TIER_EXCLUDED = range(6)
TIER_INVALID = 255
TIER_GROUPS = {"visible": (0,), "weak": (1,), "none": (2, 3, 4), "flat": (2,), "bright": (3, 4),
               "bright_strong": (4,), "excluded": (5,)}
TIER3 = ("visible", "weak", "none")            # the registered ladder of the protocol cards
# WorldCover 2021 groups (the mainline grouping; the round-4 tables used the same one)
LC = ("tree", "shrub_grass", "crop", "built", "bare", "water_wet", "other", "unknown")
LC_OF = {10: 0, 20: 1, 30: 1, 40: 2, 50: 3, 60: 4, 80: 5, 90: 5, 95: 5, 70: 6, 100: 6}
LC_UNKNOWN = len(LC) - 1
SAR_BLIND = ("tree", "built")                   # H-D3: land cover where C-band SAR rarely sees water
OPEN_LAND = ("crop", "shrub_grass", "bare")
# Distance band of a pixel to the edge of the reference flood (pixels)
EDGES = ("<=1px", "1-3px", "3-10px", ">10px")
EDGE_BREAKS = (1.0, 3.0, 10.0)
# Potential measurability (label-free, before the event): covariates of P0f, never merged into the tier
HAND = ("<1m", "1-5m", "5-15m", ">=15m", "unknown")               # schema.HAND_BINS_M
GEOM = ("clear", "layover", "shadow", "both", "unknown")          # terrain.geom bits 1 layover, 2 shadow
STAB = ("<1dB", "1-2dB", ">=2dB", "unknown")                      # archive std of VV (dB)
CONTRAST = ("<1", "1-2", ">=2", "unknown")                        # (archive mean VV - water level) / std
R3 = ("perm", "unc", "no", "na")                                  # labels.evidence.R3 (permanent water mask)
R3_NO = 2
TIMING = ("same_pass", "near", "far", "unknown")                  # evaluate.timing label timing classes
SENSORS = ("s1", "optical", "sar_other", "unknown", "na")
PRODUCT_KINDS = ("delineation", "grading", "first_estimate", "monitoring", "other", "na")
# Exclusion causes (observe layer 'excl' bits; independent fields, several can hold)
EXCL_LAYOVER, EXCL_SHADOW, EXCL_SHORT_ARCHIVE, EXCL_POST_INVALID, EXCL_DPRIME_NAN = 1, 2, 4, 8, 16
EXCL_NAMES = {EXCL_LAYOVER: "layover", EXCL_SHADOW: "shadow", EXCL_SHORT_ARCHIVE: "short_archive",
              EXCL_POST_INVALID: "post_invalid", EXCL_DPRIME_NAN: "dprime_nan"}

# ------------------------------------------------------------------ registered constants
PI_STD = 0.3                 # fixed flood share of the composition-standardised divergence
PI_FIXED = (0.1, 0.3)
MIN_EFFECT = 0.05            # interpretation line (not a test threshold)
CW_MIN_PX = 50               # cluster-weighted gradient: denominator pixels needed in each tier
MIN_CLUSTERS = 10            # fewer clusters: the estimate is reported, not judged
MIN_GROUP_CLUSTERS = 5       # two-group / land-cover items: fewer informative clusters in either group: not judged
                             # (the one-sided cluster bootstrap's size with 15 control clusters and 1 / 2 / 3 / 5
                             # treated ones under a true null: 0.34 / 0.16 / 0.08 / 0.03 at nominal 0.025)
LABEL_PURPOSE = "measure:"   # every guarded label read of the mainline starts with this purpose prefix


def timing_display(value: str) -> str:
    """Display the legacy class without implying the same satellite acquisition; stored codes stay compatible."""
    return str(value).replace("same_pass", "within_1_day")


def setting(cfg: Mapping, key: str, default: Any = None) -> Any:
    """measure.<key> of the config (dotted below 'measure')."""
    return get(cfg, f"measure.{key}", default)


# ------------------------------------------------------------------ scope, events, clusters
def resolve_scope(cfg: Mapping, scope: str | None = None) -> str:
    scope = str(scope or setting(cfg, "scope", "pilot") or "pilot")
    if scope not in SCOPES:
        raise ConfigError(f"unknown scope {scope!r} ({', '.join(SCOPES)})")
    return scope


def pilot_tiles(freeze, datasets: Sequence[str] = DON, roles: Sequence[str] = ("DEV",)) -> list[str]:
    """The pilot tiles of `roles` (DEV by default) and `datasets`, sorted: the only tiles whose labels and CEMS
    reference layers the mainline reads before the confirmation."""
    bad = [r for r in roles if r not in ("DEV", "COMPARE")]
    if bad:
        raise ConfigError(f"the mainline reads labels of pilot DEV / COMPARE tiles only, not {bad}")
    wanted = set(datasets)
    return sorted({t for role in roles for t in freeze.tiles(role, "pilot") if dataset_of(t) in wanted})


def event_of(freeze, tile: str) -> str:
    row = freeze.manifest_by_id.get(tile) or {}
    return str(row.get("event_id") or "") or f"{dataset_of(tile)}:{tile}"


def cluster_of(freeze, tile: str) -> str:
    return str(freeze.cluster_of.get(tile) or "") or f"tile:{tile}"


def default_asserts(tile: str) -> str:
    return "DW" if dataset_of(tile) in DW else "DON"


# ------------------------------------------------------------------ labels (through the store's guard only)
def check_purpose(purpose: str) -> str:
    purpose = str(purpose or "")
    if not purpose.startswith(LABEL_PURPOSE):
        raise ValueError(f"a mainline label read needs a purpose starting with {LABEL_PURPOSE!r}, got {purpose!r}")
    return purpose


def read_label(store, tile: str, purpose: str) -> dict:
    """{'label' (H, W) uint8 schema codes, 'asserts' DON | DW, 'source'}. The store's LabelGuard checks the tile
    (role, reserve, measurement seal) before anything is decoded; DW datasets keep D / W / U (O or N become W)."""
    if getattr(store, "guard", None) is None:
        from ..store import SealedAccessError
        raise SealedAccessError("label access needs a LabelGuard built from the frozen manifest")
    data = store.read(tile, "labels", ["label"], purpose=check_purpose(purpose))
    return label_from(tile, data["label"], data.get("meta") or {})


def label_from(tile: str, label, meta: Mapping | None) -> dict:
    """read_label's record of labels already in memory (the arrays and meta of a labels layer; the measurement read
    decodes them inside its session): schema codes checked, DW datasets keep D / W / U."""
    meta = meta or {}
    asserts = str(meta.get("asserts") or default_asserts(tile)).upper()
    if asserts not in ("DON", "DW"):
        raise ValueError(f"{tile}: labels assert {asserts!r} (DON | DW)")
    lab = np.asarray(label).astype(np.uint8)
    known = np.isin(lab, (DRY, OLD, NEW, WATER, UNKNOWN))
    if not known.all():
        raise ValueError(f"{tile}: label codes outside the schema: {np.unique(lab[~known])[:8].tolist()}")
    if asserts == "DW":
        lab = np.where(np.isin(lab, (OLD, NEW)), np.uint8(WATER), lab)
    return {"label": lab, "asserts": asserts, "source": str(meta.get("label_source") or "")}


def label_index(label: np.ndarray) -> np.ndarray:
    """Schema codes -> label axis indices 0..4 (D, O, N, W, U); int64."""
    lab = np.asarray(label)
    out = np.full(lab.shape, LABEL_INDEX[UNKNOWN], np.int64)
    for code, idx in LABEL_INDEX.items():
        out[lab == code] = idx
    return out


class LabelCache:
    """A small thread-safe cache of guarded label reads."""

    def __init__(self, store, purpose: str, size: int = 64):
        self.store, self.purpose, self.size = store, check_purpose(purpose), int(size)
        self.items: OrderedDict[str, dict] = OrderedDict()
        self.lock = threading.Lock()

    def get(self, tile: str) -> dict:
        with self.lock:
            if tile in self.items:
                self.items.move_to_end(tile)
                return self.items[tile]
        value = read_label(self.store, tile, self.purpose)
        with self.lock:
            self.items[tile] = value
            while len(self.items) > self.size:
                self.items.popitem(last=False)
        return value


# ------------------------------------------------------------------ land cover, edges, grids
def landcover_groups(store, tile: str, shape: Sequence[int]) -> np.ndarray:
    """WorldCover groups (LC indices, int64) on the tile grid; LC_UNKNOWN without a landcover layer."""
    out = np.full(tuple(shape), LC_UNKNOWN, np.int64)
    if not store.has(tile, "landcover"):
        return out
    wc = np.asarray(store.read(tile, "landcover", ["worldcover"])["worldcover"])
    if wc.shape != tuple(shape):
        return out
    for code, idx in LC_OF.items():
        out[wc == code] = idx
    return out


def edge_bands(flood: np.ndarray) -> np.ndarray:
    """Distance band (EDGES index) of every pixel to the edge of `flood` (flood pixels: to the nearest non-flood
    pixel; others: to the nearest flood pixel; no flood or all flood: the farthest band)."""
    from scipy.ndimage import distance_transform_edt
    flood = np.asarray(flood, bool)
    if not flood.any() or flood.all():
        return np.full(flood.shape, len(EDGES) - 1, np.int64)
    dist = np.where(flood, distance_transform_edt(flood), distance_transform_edt(~flood))
    return np.searchsorted(np.asarray(EDGE_BREAKS), dist, side="left").astype(np.int64)


def _north_up(grid) -> bool:
    return grid.transform[0] > 0 and grid.transform[4] < 0 and not grid.transform[1] and not grid.transform[3]


def warp_onto(array: np.ndarray, src, dst, nodata: int = 255) -> np.ndarray:
    """`array` (on grid src) on grid dst, nearest neighbour, `nodata` outside src: an exact window copy for
    pixel-aligned north-up grids, rasterio.warp.reproject otherwise."""
    from ..labels.twins import aligned
    array = np.asarray(array)
    if array.shape != src.shape:
        raise ValueError(f"array shape {array.shape} differs from its grid {src.shape}")
    out = np.full(dst.shape, nodata, dtype=array.dtype)
    if _north_up(src) and _north_up(dst) and aligned(dst, src):
        col = int(round((src.transform[2] - dst.transform[2]) / dst.res[0]))
        row = int(round((dst.transform[5] - src.transform[5]) / dst.res[1]))
        r0, c0 = max(0, row), max(0, col)
        r1, c1 = min(dst.height, row + src.height), min(dst.width, col + src.width)
        if r0 < r1 and c0 < c1:
            out[r0:r1, c0:c1] = array[r0 - row:r1 - row, c0 - col:c1 - col]
        return out
    from rasterio.warp import Resampling, reproject
    reproject(source=np.ascontiguousarray(array), destination=out, src_transform=src.affine(), src_crs=src.crs,
              dst_transform=dst.affine(), dst_crs=dst.crs, src_nodata=nodata, dst_nodata=nodata,
              resampling=Resampling.nearest)
    return out


# ------------------------------------------------------------------ folders and writers
def stage_dir(ctx, name: str, *, create: bool = True) -> Path:
    """<runs_root>/<run.name>/stages/<name>: the folder of one mainline stage."""
    path = ctx.run_dir() / "stages" / str(name)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def stage_output(ctx, name: str) -> Path:
    """The folder of another stage's outputs (not created; callers check that the files they need exist)."""
    return ctx.run_dir() / "stages" / str(name)


def write_rows(path: str | Path, rows: Sequence[Mapping], columns: Sequence[str] | None = None) -> Path:
    """A CSV of rows (floats rounded to 6 significant decimals by io.write_csv's cell rule); returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        seen: list[str] = []
        for r in rows:
            for k in r:
                if k not in seen:
                    seen.append(k)
        columns = seen
    return write_csv(path, rows, columns)


def write_summary(path: str | Path, value: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_json(path, value)


def r4(value: Any) -> Any:
    """A float rounded to 4 decimals (None / NaN -> None); other values unchanged."""
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return round(v, 4) if math.isfinite(v) else None
    return value


def finite(value: Any) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


# ------------------------------------------------------------------ provenance
REPO_ROOT = Path(__file__).resolve().parents[2]


def code_id(extra: Iterable[str | Path] = ()) -> str:
    """sha256[:16] over the package sources (obsflood/**/*.py) and configs/data.yaml (and `extra` files)."""
    h = hashlib.sha256()
    files = sorted((REPO_ROOT / "obsflood").rglob("*.py")) + [REPO_ROOT / "configs" / "data.yaml"]
    files += [Path(p) for p in extra]
    for path in files:
        if path.is_file():
            h.update(str(path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path).encode())
            h.update(path.read_bytes())
    return h.hexdigest()[:16]


def git_commit() -> str | None:
    import subprocess
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                             check=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                               capture_output=True, text=True, check=True, timeout=10).stdout.strip()
        return out + ("+dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return None


def digest(value: Any) -> str:
    """sha256[:16] of a JSON-serialisable value (sorted keys)."""
    from ..io import dumps
    return hashlib.sha256(dumps(value, indent=None, sort_keys=True).encode()).hexdigest()[:16]


# ------------------------------------------------------------------ failures and the parallel map
class Failures:
    """Thread-safe per-item failure record: counts by exception type and the first `keep` messages. `name` maps an
    item to the text logged for it (use an index, never a tile id, for sealed tiles)."""

    def __init__(self, keep: int = 20, name: Callable[[Any], str] = str):
        self.lock = threading.Lock()
        self.counts: Counter = Counter()
        self.lines: list[str] = []
        self.keep, self.name = int(keep), name

    def add(self, item: Any, error: BaseException) -> None:
        with self.lock:
            self.counts[type(error).__name__] += 1
            if len(self.lines) < self.keep:
                self.lines.append(f"{self.name(item)}: {type(error).__name__}: {str(error)[:200]}")

    @property
    def total(self) -> int:
        return int(sum(self.counts.values()))

    def summary(self) -> dict:
        return {"failed": self.total, "by_type": dict(self.counts), "first": list(self.lines)}


def parallel_map(fn: Callable[[Any], Any], items: Sequence[Any], *, workers: int = 1, desc: str = "",
                 unit: str = "tile", failures: Failures | None = None, log=None) -> list[tuple[Any, Any]]:
    """[(item, fn(item))] in the order of `items`, run on a thread pool with a progress bar; an item whose call
    raises is recorded in `failures` (if given, else re-raised) and left out of the result. At most 2 x workers items
    are submitted at a time, so a KeyboardInterrupt (Ctrl-C) or a re-raised failure cancels every item not yet
    started and returns once the running ones (at most `workers`) are left to finish: the queue is never drained."""
    from ..console import progress
    items = list(items)
    results: dict[int, Any] = {}
    started = time.monotonic()

    def call(i):
        return i, fn(items[i])
    workers = max(1, int(workers or 1))
    bar = progress(total=len(items), desc=desc, unit=unit)
    try:
        if workers == 1:
            for i in range(len(items)):
                try:
                    results[i] = call(i)[1]
                except Exception as error:  # noqa: BLE001 - recorded per item
                    if failures is None:
                        raise
                    failures.add(items[i], error)
                bar.update(1)
        else:
            pool = ThreadPoolExecutor(max_workers=workers)
            pending: dict = {}
            following = iter(range(len(items)))

            def submit_next() -> None:
                i = next(following, None)
                if i is not None:
                    pending[pool.submit(call, i)] = i
            try:
                for _ in range(2 * workers):
                    submit_next()
                while pending:
                    done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
                    for future in done:
                        i = pending.pop(future)
                        try:
                            results[i] = future.result()[1]
                        except Exception as error:  # noqa: BLE001 - recorded per item
                            if failures is None:
                                raise
                            failures.add(items[i], error)
                        bar.update(1)
                        submit_next()
            except BaseException:
                for future in pending:
                    future.cancel()
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            pool.shutdown(wait=True)
    finally:
        bar.close()
    if log is not None and desc:
        failed = failures.total if failures is not None else 0
        log.info(f"{desc}: {len(results)} of {len(items)} done in {time.monotonic() - started:.1f}s"
                 + (f", {failed} failed" if failed else ""))
    return [(items[i], results[i]) for i in sorted(results)]
