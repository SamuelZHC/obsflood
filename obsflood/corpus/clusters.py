"""Dependency clusters: tiles that may share information end up in one cluster; roles and folds are drawn per cluster.

Edges (union-find over tiles):
  event     same event_id                                  (corpus.clusters.link_same_event)
  emsr      same non-empty CEMS activation code            (link_same_emsr)
  product   same non-empty Sentinel-1 product identifier   (link_same_product)
  distance  footprint boxes at most distance_km apart AND post dates at most `days` apart; an unknown date counts as
            near (conservative)
  native    the dataset's own dependency cluster (GEOID-Flood catalogue cluster_id, note key geoid_cluster) within one
            dataset (link_native_cluster); a native cluster spanning more than native_cluster_max_events events is not
            used and is counted in stats (a catch-all cluster id would merge unrelated floods)
  link      the exposure record's explicit links (event pairs that must share a cluster)
For speed the distance test runs on representative boxes: the tiles of one (event, aoi, post date) group are joined
into components of touching boxes, and a component whose boxes cover at least merge_min_coverage of their union box is
represented by that union box (a superset: it can only add links, never lose one); other tiles keep their own box.
Pairs come from `pairs_within`, a vectorised form of geo.boxes_within (same grid hash, same distance; identical pairs,
tested) because the scalar distance loop takes tens of seconds on ~60k tiles.
Cluster ids c00001, c00002, ... follow the sorted smallest tile id of each cluster.
"""
from __future__ import annotations

import datetime
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np

from ..config import get
from ..geo import EARTH_KM, lonlat_area_km2, union_box
from .exposure import normalise_code

EDGE_TYPES = ("event", "emsr", "product", "distance", "link")
DEFAULTS = {"link_same_event": True, "link_same_emsr": True, "link_same_product": True, "distance_km": 10.0,
            "days": 30, "merge_touch_km": 0.5, "merge_min_coverage": 0.5, "link_native_cluster": True,
            "native_cluster_max_events": 10}
NATIVE_KEYS = ("geoid_cluster",)


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, i: int) -> int:
        parent = self.parent
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True


@dataclass
class Clusters:
    of: dict[str, str]                                    # tile_id -> cluster id
    members: dict[str, list[str]]                         # cluster id -> sorted tile ids
    edges: dict[str, dict[str, int]]                      # cluster id -> {edge type: unions it made}
    links: dict[str, list[str]] = field(default_factory=dict)   # cluster id -> exposure links applied ('a|b')
    stats: dict = field(default_factory=dict)


def box_distances_km(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """geo.box_distance_km over the rows of two (N, 4) lon/lat box arrays."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    gaps = [np.maximum(0.0, np.maximum(b[:, 0] + s - a[:, 2], a[:, 0] - (b[:, 2] + s))) for s in (-360.0, 0.0, 360.0)]
    dlon = np.minimum.reduce(gaps)
    dlat = np.maximum(0.0, np.maximum(b[:, 1] - a[:, 3], a[:, 1] - b[:, 3]))
    lat = np.where(dlat == 0, (np.maximum(a[:, 1], b[:, 1]) + np.minimum(a[:, 3], b[:, 3])) / 2.0,
                   (a[:, 1] + a[:, 3] + b[:, 1] + b[:, 3]) / 4.0)
    x = np.radians(dlon) * np.cos(np.radians(lat)) * EARTH_KM
    y = np.radians(dlat) * EARTH_KM
    return np.hypot(x, y)


def _candidates(boxes: np.ndarray, km: float) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs (i < j) sharing a cell of the geo.boxes_within grid hash (padded boxes)."""
    n = len(boxes)
    if n <= 1024:                                       # all pairs: at most ~0.5 M
        i, j = np.triu_indices(n, 1)
        return i, j
    x0, y0, x1, y1 = boxes.T
    cell = max(km / 111.0, 0.05) * 2.0
    pad_lat = km / 111.0
    pad_lon = km / (111.0 * np.maximum(np.cos(np.radians(np.maximum(np.abs(y0), np.abs(y1)))), 0.05))
    gx0, gx1 = np.floor((x0 - pad_lon) / cell).astype(np.int64), np.floor((x1 + pad_lon) / cell).astype(np.int64)
    gy0, gy1 = np.floor((y0 - pad_lat) / cell).astype(np.int64), np.floor((y1 + pad_lat) / cell).astype(np.int64)
    ny = gy1 - gy0 + 1
    count = (gx1 - gx0 + 1) * ny
    owner = np.repeat(np.arange(n), count)
    offset = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
    gx = (np.repeat(gx0, count) + offset // np.repeat(ny, count)) % int(round(360 / cell))
    gy = np.repeat(gy0, count) + offset % np.repeat(ny, count)
    key = gx * (int(gy.max() - gy.min()) + 1) + (gy - gy.min())
    order = np.lexsort((owner, key))
    key, owner = key[order], owner[order]
    edges = np.flatnonzero(np.diff(key)) + 1
    starts, stops = np.concatenate([[0], edges]), np.concatenate([edges, [len(key)]])
    left, right = [], []
    for s, e in zip(starts, stops):
        if e - s < 2:
            continue
        members = owner[s:e]
        p, q = np.triu_indices(e - s, 1)
        left.append(members[p])
        right.append(members[q])
    if not left:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    i, j = np.concatenate(left), np.concatenate(right)
    i, j = np.minimum(i, j), np.maximum(i, j)
    code = np.unique(i * n + j)
    return code // n, code % n


def pairs_within(boxes, km: float) -> list[tuple[int, int]]:
    """Sorted index pairs (i < j) of lon/lat boxes at most `km` apart (the pairs of geo.boxes_within)."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    if len(boxes) < 2:
        return []
    i, j = _candidates(boxes, float(km))
    if not len(i):
        return []
    keep = box_distances_km(boxes[i], boxes[j]) <= km
    return sorted(zip(i[keep].tolist(), j[keep].tolist()))


def cluster_params(cfg: Mapping | None) -> dict:
    """corpus.clusters of a study config (or the section itself) over the defaults."""
    section = get(cfg or {}, "corpus.clusters", None)
    if section is None:
        section = cfg if isinstance(cfg, Mapping) and "distance_km" in cfg else {}
    out = dict(DEFAULTS)
    out.update({k: section[k] for k in DEFAULTS if k in section})
    for key in ("link_same_event", "link_same_emsr", "link_same_product", "link_native_cluster"):
        out[key] = bool(out[key])
    out["native_cluster_max_events"] = int(out["native_cluster_max_events"])
    for key in ("distance_km", "merge_touch_km", "merge_min_coverage"):
        out[key] = float(out[key])
    out["days"] = int(out["days"])
    if out["distance_km"] < 0 or out["days"] < 0:
        raise ValueError("corpus.clusters.distance_km and days must be >= 0")
    return out


def _ordinal(text: str) -> int | None:
    text = str(text or "").strip()[:10]
    if not text:
        return None
    try:
        return datetime.date.fromisoformat(text).toordinal()
    except ValueError:
        return None


def _box(row: Mapping) -> tuple[float, float, float, float] | None:
    try:
        box = tuple(float(row[k]) for k in ("minlon", "minlat", "maxlon", "maxlat"))
    except (KeyError, TypeError, ValueError):
        return None
    if not all(np.isfinite(box)) or box[0] > box[2] or box[1] > box[3]:
        return None
    return box


def _native_cluster(row: Mapping) -> str:
    """The dataset's own dependency cluster from the note ('geoid_cluster=17'), namespaced by dataset; '' if none."""
    for token in str(row.get("note", "") or "").replace(",", ";").split(";"):
        key, _, value = token.strip().partition("=")
        if key in NATIVE_KEYS and value.strip():
            return f"{row.get('dataset', '')}:{key}:{value.strip()}"
    return ""


def _products(row: Mapping) -> list[str]:
    return [p.strip() for p in str(row.get("s1_products", "") or "").split(";") if p.strip()]


def representative_boxes(groups: Mapping[tuple, list[int]], boxes: Mapping[int, tuple], *, touch_km: float,
                         min_coverage: float) -> tuple[list[tuple], list[list[int]]]:
    """(rep boxes, member index lists): touching components of each group, merged when they cover their union box."""
    reps: list[tuple] = []
    members: list[list[int]] = []
    for key in sorted(groups):
        idx = groups[key]
        if len(idx) == 1:
            reps.append(boxes[idx[0]])
            members.append([idx[0]])
            continue
        local = np.asarray([boxes[i] for i in idx], float)
        uf = UnionFind(len(idx))
        for a, b in pairs_within(local, touch_km):
            uf.union(a, b)
        comps: dict[int, list[int]] = defaultdict(list)
        for p in range(len(idx)):
            comps[uf.find(p)].append(p)
        for comp in comps.values():
            if len(comp) == 1:
                reps.append(tuple(local[comp[0]]))
                members.append([idx[comp[0]]])
                continue
            ub = union_box(local[comp])
            area = lonlat_area_km2(ub)
            covered = sum(lonlat_area_km2(local[p]) for p in comp)
            if area <= 0 or covered / area >= min_coverage:
                reps.append(ub)
                members.append([idx[p] for p in comp])
            else:
                for p in comp:
                    reps.append(tuple(local[p]))
                    members.append([idx[p]])
    return reps, members


def cluster_rows(rows: Sequence[Mapping], cfg: Mapping | None = None,
                 links: Iterable[tuple[str, str]] = ()) -> Clusters:
    """Union-find clustering of manifest rows (see the module doc). Rows need tile_id, event_id, emsr, aoi,
    s1_products, the lon/lat box and post_date; rows without a usable box skip only the distance edges."""
    params = cluster_params(cfg)
    tiles = [str(r["tile_id"]) for r in rows]
    if len(set(tiles)) != len(tiles):
        raise ValueError("cluster_rows: tile ids are not unique")
    n = len(rows)
    uf = UnionFind(n)
    unions: list[tuple[str, int]] = []

    def join(kind: str, idx: Sequence[int]) -> None:
        first = idx[0]
        for j in idx[1:]:
            if uf.union(first, j):
                unions.append((kind, first))

    def group_by(key_of) -> dict[str, list[int]]:
        groups: dict[str, list[int]] = defaultdict(list)
        for i, row in enumerate(rows):
            for key in key_of(row):
                groups[key].append(i)
        return groups

    events = group_by(lambda r: [str(r.get("event_id", "") or "")] if r.get("event_id") else [])
    if params["link_same_event"]:
        for key in sorted(events):
            join("event", events[key])
    if params["link_same_emsr"]:
        codes = group_by(lambda r: [normalise_code(r.get("emsr", ""))] if normalise_code(r.get("emsr", "")) else [])
        for key in sorted(codes):
            join("emsr", codes[key])
    if params["link_same_product"]:
        products = group_by(_products)
        for key in sorted(products):
            join("product", products[key])
    native_skipped = 0
    if params["link_native_cluster"]:
        native = group_by(lambda r: [_native_cluster(r)] if _native_cluster(r) else [])
        for key in sorted(native):
            idx = native[key]
            if len({str(rows[i].get("event_id", "")) for i in idx}) > params["native_cluster_max_events"]:
                native_skipped += 1
                continue
            join("native", idx)

    # distance AND date
    boxes: dict[int, tuple] = {}
    dates: list[int | None] = []
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        dates.append(_ordinal(row.get("post_date", "")))
        box = _box(row)
        if box is None:
            continue
        boxes[i] = box
        event = str(row.get("event_id", "") or "") or f"#{i}"
        groups[(event, str(row.get("aoi", "") or ""), str(row.get("post_date", "") or ""))].append(i)
    reps, rep_members = representative_boxes(groups, boxes, touch_km=min(params["merge_touch_km"],
                                                                         params["distance_km"]),
                                             min_coverage=params["merge_min_coverage"])
    for idx in rep_members:
        if len(idx) > 1:
            join("distance", idx)
    pairs = pairs_within(np.asarray(reps, float), params["distance_km"]) if len(reps) > 1 else []
    days = params["days"]
    for a, b in pairs:
        ia, ib = rep_members[a][0], rep_members[b][0]
        da, db = dates[ia], dates[ib]
        if da is not None and db is not None and abs(da - db) > days:
            continue
        if uf.union(ia, ib):
            unions.append(("distance", ia))

    # explicit exposure links
    applied: list[tuple[str, str, int]] = []
    inert = one_sided = 0
    for a, b in links:
        ia, ib = events.get(a, []), events.get(b, [])
        if not ia or not ib:
            inert += 1
            one_sided += bool(ia or ib)          # one event present without its registered partner
            continue
        join("link", list(ia) + list(ib))
        applied.append((a, b, ia[0]))

    # cluster ids by the sorted smallest tile id
    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comps[uf.find(i)].append(i)
    ordered = sorted(comps.values(), key=lambda idx: min(tiles[i] for i in idx))
    width = max(5, len(str(len(ordered))))
    cid_of_root: dict[int, str] = {}
    of: dict[str, str] = {}
    members: dict[str, list[str]] = {}
    for k, idx in enumerate(ordered, 1):
        cid = f"c{k:0{width}d}"
        cid_of_root[uf.find(idx[0])] = cid
        members[cid] = sorted(tiles[i] for i in idx)
        for i in idx:
            of[tiles[i]] = cid
    edges: dict[str, Counter] = defaultdict(Counter)
    for kind, i in unions:
        edges[cid_of_root[uf.find(i)]][kind] += 1
    link_map: dict[str, list[str]] = defaultdict(list)
    for a, b, i in applied:
        link_map[cid_of_root[uf.find(i)]].append(f"{a}|{b}")
    sizes = sorted((len(m) for m in members.values()), reverse=True)
    stats = {"tiles": n, "clusters": len(members), "largest": sizes[0] if sizes else 0,
             "singletons": sum(1 for s in sizes if s == 1), "representative_boxes": len(reps),
             "located_tiles": len(boxes), "distance_pairs": len(pairs), "links_applied": len(applied),
             "links_inert": inert, "links_one_sided": one_sided, "native_clusters_skipped": native_skipped,
             "unions": dict(Counter(kind for kind, _ in unions)), "params": params}
    return Clusters(of=of, members=members, edges={k: dict(v) for k, v in edges.items()},
                    links={k: sorted(v) for k, v in link_map.items()}, stats=stats)


def build_clusters(rows: Sequence[Mapping], cfg: Mapping | None, links: Iterable[tuple[str, str]] = ()) -> dict:
    """tile_id -> cluster id (see cluster_rows for the edge record)."""
    return cluster_rows(rows, cfg, links).of
