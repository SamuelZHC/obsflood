"""Twins: tiles of different datasets that label the same ground at the same event (same dependency cluster,
intersecting canonical grids), and C2S-MS self-twins (its S1-side labels against its S2-side labels). Mainline A
compared the labels of each pair on their co-registered overlap, per observability stratum (round 2:
legacy/round4/obsflood/protocol/twins.py; the mainline reads the table in measure/consequence.py).

Overlap: same CRS and pixel-aligned grids (equal resolution, origins on a common pixel lattice) -> the intersecting
pixel windows (window_a, window_b: row0;col0;row1;col1, equal sizes); otherwise tile b's outline is reprojected into
tile a's CRS and burnt onto a's grid (pixel centres inside), and the windows are the bounding windows of the overlap.
overlap_px counts pixels of tile a. Pairs below protocol.min_twin_pixels are dropped. Grids come from the native
layer when it is built, else from the manifest row (geo.canonical_grid of the native grid), so the table is
label-free; the self-twin check only lists the keys of a C2S-MS labels layer after the label guard allowed it.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from ..config import ConfigError, get
from ..console import banner, get_logger, human_time, log_table, progress
from ..geo import Grid, canonical_grid, grid_window, transform_bounds, transform_points
from ..io import npz_keys, write_csv
from ..schema import LABEL_READABLE_ROLES, dataset_of
from ..store import SealedAccessError, TileStore

log = get_logger("labels")
TWIN_COLUMNS = ("tile_a", "tile_b", "dataset_a", "dataset_b", "emsr", "cluster", "overlap_px", "dates", "kind",
                "crs_relation", "aligned", "window_a", "window_b", "date_a", "date_b", "days_apart")
SELF_TWIN_DATASETS = ("c2sms",)
DEFAULT_MIN_PIXELS = 2000


# ------------------------------------------------------------------ grids and overlaps
def manifest_grid(row: Mapping) -> Grid:
    """The canonical grid of a manifest row (geo.canonical_grid of its native grid)."""
    values = [float(v) for v in str(row["transform"]).split(";") if v.strip()] \
        if not isinstance(row["transform"], (list, tuple)) else [float(v) for v in row["transform"]]
    if len(values) != 6:
        raise ValueError(f"{row.get('tile_id')}: transform {row['transform']!r} is not six numbers")
    native = Grid(str(row["crs"]), tuple(values), int(float(row["width"])), int(float(row["height"])))
    return canonical_grid(native)


def tile_grid(store: TileStore | None, tile: str, row: Mapping) -> Grid:
    """The tile's canonical grid: the native layer's when built, else from the manifest row."""
    if store is not None and store.has(tile, "native"):
        return store.grid(tile)
    return manifest_grid(row)


def _same_crs(a: str, b: str) -> bool:
    if a == b:
        return True
    from pyproj import CRS
    return CRS.from_user_input(a) == CRS.from_user_input(b)


def aligned(a: Grid, b: Grid, tol: float = 1e-6) -> bool:
    """Same CRS, same pixel size, no rotation, and origins on a common pixel lattice."""
    if a.transform[1] or a.transform[3] or b.transform[1] or b.transform[3]:
        return False
    if not _same_crs(a.crs, b.crs):
        return False
    ra, rb = a.res, b.res
    if abs(ra[0] - rb[0]) > tol * ra[0] or abs(ra[1] - rb[1]) > tol * ra[1]:
        return False
    dx = (b.transform[2] - a.transform[2]) / ra[0]
    dy = (b.transform[5] - a.transform[5]) / ra[1]
    return abs(dx - round(dx)) < 1e-6 and abs(dy - round(dy)) < 1e-6


def _window_text(window: Sequence[int]) -> str:
    return ";".join(str(int(v)) for v in window)


def _box_meet(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float, float] | None:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


def _outline(grid: Grid, dst: str, n: int = 16) -> dict:
    """The grid's outline (densified) reprojected into `dst` as a GeoJSON polygon."""
    x0, y0, x1, y1 = grid.bounds
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    xs = np.concatenate([x0 + (x1 - x0) * t, np.full(n, x1), x1 - (x1 - x0) * t, np.full(n, x0)])
    ys = np.concatenate([np.full(n, y1), y1 - (y1 - y0) * t, np.full(n, y0), y0 + (y1 - y0) * t])
    px, py = transform_points(grid.crs, dst, xs, ys)
    ring = [[float(x), float(y)] for x, y in zip(px, py)]
    return {"type": "Polygon", "coordinates": [ring + [ring[0]]]}


def grid_overlap(a: Grid, b: Grid) -> dict | None:
    """{'overlap_px' (pixels of a), 'window_a', 'window_b', 'aligned', 'crs_relation'} or None when the grids do not
    meet (module docstring)."""
    same = _same_crs(a.crs, b.crs)
    if aligned(a, b):
        inter = _box_meet(a.bounds, b.bounds)
        if inter is None:
            return None
        wa, wb = grid_window(a, inter), grid_window(b, inter)
        n = (wa[2] - wa[0]) * (wa[3] - wa[1])
        if n <= 0 or (wb[2] - wb[0], wb[3] - wb[1]) != (wa[2] - wa[0], wa[3] - wa[1]):
            return None
        return {"overlap_px": int(n), "window_a": wa, "window_b": wb, "aligned": True, "crs_relation": "same"}
    try:
        b_in_a = b.bounds if same else transform_bounds(b.crs, a.crs, b.bounds)
    except ValueError:
        return None
    if _box_meet(a.bounds, b_in_a) is None:
        return None
    from rasterio.features import rasterize
    outline = _outline(b, a.crs) if not same else {
        "type": "Polygon", "coordinates": [[[b.bounds[0], b.bounds[1]], [b.bounds[2], b.bounds[1]],
                                            [b.bounds[2], b.bounds[3]], [b.bounds[0], b.bounds[3]],
                                            [b.bounds[0], b.bounds[1]]]]}
    mask = rasterize([(outline, 1)], out_shape=a.shape, transform=a.affine(), fill=0, all_touched=False,
                     dtype="uint8").astype(bool)
    n = int(mask.sum())
    if n == 0:
        return None
    rows, cols = np.nonzero(mask)
    wa = (int(rows.min()), int(cols.min()), int(rows.max()) + 1, int(cols.max()) + 1)
    a0, b0, a1, b1 = a.transform[2], a.transform[5], a.transform[0], a.transform[4]
    box_a = (a0 + wa[1] * a1, b0 + wa[2] * b1, a0 + wa[3] * a1, b0 + wa[0] * b1)
    try:
        box_b = box_a if same else transform_bounds(a.crs, b.crs, box_a)
    except ValueError:
        return None
    wb = grid_window(b, box_b)
    return {"overlap_px": n, "window_a": wa, "window_b": wb, "aligned": False,
            "crs_relation": "same" if same else "different"}


# ------------------------------------------------------------------ the table
def _days_apart(a: str, b: str) -> int | None:
    try:
        return abs((date.fromisoformat(str(a)[:10]) - date.fromisoformat(str(b)[:10])).days)
    except ValueError:
        return None


def _emsr(a: Mapping, b: Mapping) -> str:
    ea, eb = str(a.get("emsr") or ""), str(b.get("emsr") or "")
    return ea if ea == eb or not eb else eb if not ea else f"{ea};{eb}"


def _lonlat_box(row: Mapping) -> tuple[float, float, float, float]:
    """The manifest footprint box (NaN when unusable: such a tile is decided on its grid)."""
    try:
        box = tuple(float(row[k]) for k in ("minlon", "minlat", "maxlon", "maxlat"))
    except (KeyError, TypeError, ValueError):
        return (math.nan,) * 4
    return box if all(math.isfinite(v) for v in box) else (math.nan,) * 4


def _boxes_meet(box: np.ndarray, others: np.ndarray, pad: float = 1e-4) -> np.ndarray:
    """Which lon/lat boxes of `others` (N, 4) meet `box` (padded; NaN boxes always 'meet')."""
    if not np.isfinite(box).all():
        return np.ones(len(others), bool)
    with np.errstate(invalid="ignore"):
        meet = ((box[0] - pad <= others[:, 2]) & (others[:, 0] - pad <= box[2]) &
                (box[1] - pad <= others[:, 3]) & (others[:, 1] - pad <= box[3]))
    return meet | ~np.isfinite(others).all(1)


def self_twin(store: TileStore | None, tile: str) -> bool:
    """Whether a C2S-MS tile's labels layer holds both sides (label and label_alt). The guard decides first; only
    the keys are listed (no label array is decoded)."""
    if store is None or store.guard is None or not store.has(tile, "labels"):
        return False
    store.guard.check(tile, "twins:keys")
    return {"label", "label_alt"} <= set(npz_keys(store.path(tile, "labels")))


def build_twins(freeze, store: TileStore | None = None, *, scope: str = "dev",
                roles: Sequence[str] = LABEL_READABLE_ROLES, min_pixels: int | None = None,
                cfg: Mapping | None = None, tiles: Iterable[str] | None = None) -> list[dict]:
    """Twin pairs (TWIN_COLUMNS) of the freeze's tiles of `roles` in `scope`: pairs of different datasets in the same
    cluster whose canonical grids overlap by >= min_pixels (protocol.min_twin_pixels), plus C2S-MS self-twins."""
    minimum = int(min_pixels if min_pixels is not None else get(cfg or {}, "protocol.min_twin_pixels",
                                                                DEFAULT_MIN_PIXELS))
    if minimum < 1:
        raise ConfigError("protocol.min_twin_pixels must be >= 1")
    wanted = sorted(set(tiles)) if tiles is not None else sorted({t for r in roles for t in freeze.tiles(r, scope)})
    by_cluster: dict[str, list[str]] = {}
    for tile in wanted:
        by_cluster.setdefault(freeze.cluster_of[tile], []).append(tile)
    grids: dict[str, Grid] = {}

    def grid_of(tile: str) -> Grid:
        if tile not in grids:
            grids[tile] = tile_grid(store, tile, freeze.manifest_by_id[tile])
        return grids[tile]

    rows: list[dict] = []
    bar = progress(sorted(by_cluster), desc="twins", unit="cluster")
    for cluster in bar:
        members = by_cluster[cluster]
        if len({dataset_of(t) for t in members}) < 2:
            continue
        datasets = np.array([dataset_of(t) for t in members])
        boxes = np.array([_lonlat_box(freeze.manifest_by_id[t]) for t in members], float)
        for i, ta in enumerate(members):
            ra = freeze.manifest_by_id[ta]
            others = np.arange(i + 1, len(members))
            others = others[datasets[others] != datasets[i]]
            if not len(others):
                continue
            meet = _boxes_meet(boxes[i], boxes[others])
            for j in others[meet]:
                tb = members[int(j)]
                rb = freeze.manifest_by_id[tb]
                overlap = grid_overlap(grid_of(ta), grid_of(tb))
                if overlap is None or overlap["overlap_px"] < minimum:
                    continue
                rows.append(_row(ta, tb, ra, rb, cluster, overlap, "cross"))
    bar.close()
    for tile in wanted:
        if dataset_of(tile) not in SELF_TWIN_DATASETS:
            continue
        try:
            if not self_twin(store, tile):
                continue
        except SealedAccessError:
            continue
        grid = grid_of(tile)
        whole = (0, 0, grid.height, grid.width)
        row = freeze.manifest_by_id[tile]
        rows.append(_row(tile, tile, row, row, freeze.cluster_of[tile],
                         {"overlap_px": grid.height * grid.width, "window_a": whole, "window_b": whole,
                          "aligned": True, "crs_relation": "same"}, "self"))
    rows.sort(key=lambda r: (r["cluster"], r["tile_a"], r["tile_b"]))
    return rows


def _row(ta: str, tb: str, ra: Mapping, rb: Mapping, cluster: str, overlap: Mapping, kind: str) -> dict:
    da, db = str(ra.get("post_date") or ""), str(rb.get("post_date") or "")
    return {"tile_a": ta, "tile_b": tb, "dataset_a": dataset_of(ta), "dataset_b": dataset_of(tb),
            "emsr": _emsr(ra, rb), "cluster": cluster, "overlap_px": int(overlap["overlap_px"]),
            "dates": f"{da};{db}", "kind": kind, "crs_relation": overlap["crs_relation"],
            "aligned": int(bool(overlap["aligned"])), "window_a": _window_text(overlap["window_a"]),
            "window_b": _window_text(overlap["window_b"]), "date_a": da, "date_b": db,
            "days_apart": _days_apart(da, db)}


def run_twins(ctx, scope: str = "pilot", *, roles: Sequence[str] = LABEL_READABLE_ROLES) -> dict:
    """Write corpus_root/tables/twins.csv for the tiles of `roles` in `scope`; returns {'pairs', 'path'}."""
    if scope not in ("pilot", "dev"):
        raise ConfigError(f"unknown scope {scope!r} (pilot, dev)")
    root = Path(ctx.corpus_root)
    freeze = ctx.freeze
    store = ctx.store
    minimum = int(get(ctx.cfg, "protocol.min_twin_pixels", DEFAULT_MIN_PIXELS))
    path = root / "tables" / "twins.csv"
    tiles = sorted({t for r in roles for t in freeze.tiles(r, scope)})
    banner("labels twins: co-registered tile pairs of different datasets in one cluster (label-free)", {
        "freeze": freeze.freeze_id, "scope": scope, "roles": ", ".join(roles), "tiles": len(tiles),
        "clusters": len({freeze.cluster_of[t] for t in tiles}), "min overlap": f"{minimum} px",
        "self-twins": ", ".join(SELF_TWIN_DATASETS) + " (label vs label_alt)", "output": path}, log)
    started = time.monotonic()
    rows = build_twins(freeze, store, scope=scope, roles=roles, min_pixels=minimum, tiles=tiles)
    write_csv(path, rows, TWIN_COLUMNS)
    pairs = Counter((r["dataset_a"], r["dataset_b"], r["kind"]) for r in rows)
    table = []
    for (da, db, kind), n in sorted(pairs.items()):
        sizes = [r["overlap_px"] for r in rows if (r["dataset_a"], r["dataset_b"], r["kind"]) == (da, db, kind)]
        table.append({"dataset_a": da, "dataset_b": db, "kind": kind, "pairs": n,
                      "median_overlap_px": int(np.median(sizes)),
                      "clusters": len({r["cluster"] for r in rows if (r["dataset_a"], r["dataset_b"]) == (da, db)})})
    log_table("twin pairs", table, logger=log)
    log.info(f"twins: {len(rows)} pair(s) in {human_time(time.monotonic() - started)} -> {path}")
    return {"pairs": len(rows), "path": str(path)}
