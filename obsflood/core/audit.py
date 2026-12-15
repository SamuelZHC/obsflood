"""Chip footprints, overlaps across clusters and the linked groups that cross-validation folds must keep whole.

Footprints: every chip's grid (metadata) as a longitude-latitude box; time: the date of its post image. Two chips of
different clusters overlap when their boxes intersect over at least `min_overlap` of the smaller box. An
overlapping pair within `link_days` is a duplicate candidate (the same flood entered twice, e.g. one EMSR activation
in two datasets that the clustering did not link); a pair further apart is the same place at another time.

`linked_groups` links the corpus clusters through duplicate candidates, and through undated overlaps (no date to
tell them apart): `groups`, the units of folds over the corpus (core.design); and the reference events whose chips
overlap within `link_days` or undated (one flood in two reference sets): `reference_groups`, the units of folds over
the references. It also counts the pairs by kind and lists the reference chips that overlap a corpus chip within
`link_days` (a check of their `independent` flag).
"""
from __future__ import annotations

from datetime import date
from typing import Mapping, Sequence

import numpy as np

from ..console import get_logger
from . import folds

log = get_logger("audit")
DEFAULTS = {"link_days": 30, "min_overlap": 0.1, "cell_deg": 0.05}
ROLES = ("corpus", "references", "audit_extra")      # keys of `settings` naming the sets, not the thresholds


def settings(raw: Mapping | None) -> dict:
    """The thresholds (DEFAULTS laid under `raw`); the role keys (ROLES) are left out, any other key is an error."""
    out = dict(DEFAULTS)
    for k, v in (raw or {}).items():
        if k in ROLES:
            continue
        if k not in DEFAULTS:
            raise ValueError(f"audit: unknown key {k!r} (known {sorted(DEFAULTS) + list(ROLES)})")
        out[k] = v
    return out


def parse_day(text) -> date | None:
    t = str(text or "").strip()
    if len(t) < 10:
        return None
    try:
        return date.fromisoformat(t[:10])
    except ValueError:
        return None


def chip_index(chipset, set_name: str) -> list[dict]:
    """One entry per chip: set, chip id, dataset, event, cluster, split, lon-lat box, day, grid."""
    from ..geo import Grid
    out = []
    for row in chipset.rows:
        meta = chipset.load(row, [])["meta"]
        g = meta.get("grid")
        box = None
        if g:
            try:
                box = Grid.from_dict(g).lonlat_bounds()
            except Exception:  # noqa: BLE001 - a chip without a usable grid has no footprint
                box = None
        out.append({"set": set_name, "chip_id": str(row["chip_id"]), "dataset": str(row["dataset"]),
                    "event": str(row["event"]), "cluster": str(row["cluster"]), "split": str(row["split"]),
                    "box": box, "day": parse_day(meta.get("post_time")), "grid": g,
                    "independent": int(row.get("independent", 0) or 0)})
    return out


def overlap_fraction(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return float(w * h / area) if area > 0 else 0.0


def overlapping_pairs(index: Sequence[Mapping], cell: float, min_overlap: float) -> list[tuple[int, int, float]]:
    """(i, j, overlap) of chips of different clusters whose boxes overlap by at least min_overlap (i < j)."""
    cells: dict[tuple[int, int], list[int]] = {}
    for i, c in enumerate(index):
        if not c["box"]:
            continue
        x0, y0, x1, y1 = c["box"]
        for gx in range(int(np.floor(x0 / cell)), int(np.floor(x1 / cell)) + 1):
            for gy in range(int(np.floor(y0 / cell)), int(np.floor(y1 / cell)) + 1):
                cells.setdefault((gx, gy), []).append(i)
    seen: set[tuple[int, int]] = set()
    out = []
    for members in cells.values():
        for a in range(len(members)):
            i = members[a]
            for b in range(a + 1, len(members)):
                j = members[b]
                key = (min(i, j), max(i, j))
                same_cluster = index[i]["set"] == index[j]["set"] and index[i]["cluster"] == index[j]["cluster"]
                if key in seen or same_cluster:
                    continue
                seen.add(key)
                f = overlap_fraction(index[i]["box"], index[j]["box"])
                if f >= min_overlap:
                    out.append((key[0], key[1], f))
    return sorted(out)


def gap_days(a: Mapping, b: Mapping) -> float | None:
    if a["day"] is None or b["day"] is None:
        return None
    return float(abs((a["day"] - b["day"]).days))


def linked_groups(sets, settings_: Mapping | None = None) -> dict:
    """The linked groups of a corpus chip set and of its reference sets.

    `sets`: one chip set (the corpus), or {name: chip set}. `settings_`: the thresholds (link_days, min_overlap,
    cell_deg) and, for several sets, their roles: `corpus` (a name; default: the first set), `references` (names;
    their events are linked into `reference_groups`) and `audit_extra` (names; pairs with these sets are only
    counted). Names without a set are ignored.

    Returns {'groups': {corpus cluster: group}, 'reference_groups': {reference event: group}, 'group_sizes': {group:
    corpus chips}, 'clusters': n, 'reference_events': n, 'pairs': n, 'kinds': {kind: pairs}, 'reference_hits': {set:
    {event: [chip ids overlapping a corpus chip within link_days]}}, 'label_pairs': [[set, chip id, set, chip id]]
    (cross-dataset duplicate candidates of the corpus), 'located': {set: chips with a footprint}, 'settings'}."""
    raw = dict(settings_ or {})
    s = settings(raw)
    if not isinstance(sets, Mapping):
        sets = {str(sets.name): sets}
    sets = {str(n): c for n, c in sets.items() if c is not None}
    if not sets:
        raise ValueError("audit: no chip set given")
    corpus_name = str(raw.get("corpus") or next(iter(sets)))
    if corpus_name not in sets:
        raise ValueError(f"audit: the corpus set {corpus_name!r} is not among the sets {sorted(sets)}")
    ref_names = [str(n) for n in (raw.get("references") or []) if str(n) in sets]
    extra_names = {str(n) for n in (raw.get("audit_extra") or [])}
    cs = sets[corpus_name]
    index: list[dict] = []
    for n, c in sets.items():
        log.info(f"footprints of {len(c)} chips of {n}")
        index += chip_index(c, n)
    pairs = overlapping_pairs(index, float(s["cell_deg"]), float(s["min_overlap"]))
    link = float(s["link_days"])
    kinds = {"corpus_duplicate": 0, "corpus_duplicate_cross_dataset": 0, "corpus_same_place_other_time": 0,
             "corpus_undated": 0, "split_leaks": 0, "reference_vs_corpus_duplicate": 0, "reference_duplicate": 0,
             "pairs_with_extra_sets": 0}
    links, label_pairs, ref_links = [], [], []
    ref_hits: dict[str, dict[str, set]] = {}
    for i, j, _f in pairs:
        a, b = index[i], index[j]
        g = gap_days(a, b)
        if a["set"] in extra_names or b["set"] in extra_names:
            kinds["pairs_with_extra_sets"] += 1            # benchmark sets hold tiles of the corpus datasets
            continue
        if a["set"] in ref_names and b["set"] in ref_names:
            if a["event"] != b["event"] and (g is None or g <= link):
                kinds["reference_duplicate"] += 1          # one flood in two reference events: one unit
                ref_links.append((a["event"], b["event"]))
            continue
        if a["set"] == corpus_name and b["set"] == corpus_name:
            if g is None:
                kinds["corpus_undated"] += 1               # no date to tell them apart: linked, to be safe
                links.append((a["cluster"], b["cluster"]))
            elif g <= link:
                kinds["corpus_duplicate"] += 1
                links.append((a["cluster"], b["cluster"]))
                if a["split"] != b["split"]:
                    kinds["split_leaks"] += 1
                if a["dataset"] != b["dataset"]:
                    kinds["corpus_duplicate_cross_dataset"] += 1
                    label_pairs.append([a["set"], a["chip_id"], b["set"], b["chip_id"]])
            else:
                kinds["corpus_same_place_other_time"] += 1
        elif corpus_name in (a["set"], b["set"]) and a["set"] != b["set"] and g is not None and g <= link:
            refc = a if a["set"] != corpus_name else b
            if refc["set"] in ref_names:
                kinds["reference_vs_corpus_duplicate"] += 1
                ref_hits.setdefault(refc["set"], {}).setdefault(refc["event"], set()).add(refc["chip_id"])
    clusters = sorted({str(x["cluster"]) for x in cs.rows})
    groups = folds.link_groups(clusters, links)
    sizes: dict[str, int] = {}
    for x in cs.rows:
        sizes[groups[str(x["cluster"])]] = sizes.get(groups[str(x["cluster"])], 0) + 1
    ref_events = sorted({str(x["event"]) for n in ref_names for x in sets[n].rows})
    ref_groups = folds.link_groups(ref_events, ref_links)
    return {"groups": groups, "reference_groups": ref_groups, "group_sizes": sizes, "clusters": len(clusters),
            "reference_events": len(ref_events), "pairs": len(pairs), "kinds": kinds,
            "reference_hits": {n: {e: sorted(v) for e, v in sorted(hit.items())}
                               for n, hit in sorted(ref_hits.items())}, "label_pairs": label_pairs,
            "located": {n: sum(1 for x in index if x["set"] == n and x["box"]) for n in sets}, "settings": s}


def run_groups(r) -> dict:
    """`linked_groups` of the chip sets the run names (`sets`: corpus, references, audit_extra) with the thresholds
    of `audit`; sets that are not built are left out, a missing corpus set raises MissingInput."""
    names = dict(r.setting("sets", {}) or {})
    corpus_name = str(names.get("corpus", "corpus_dev"))
    sets = {corpus_name: r.require_set(corpus_name)}
    for n in list(names.get("references") or []) + list(names.get("audit_extra") or []):
        c = r.chipset(str(n))
        if c is not None:
            sets.setdefault(str(n), c)
    return linked_groups(sets, {**dict(r.setting("audit", {}) or {}), **names, "corpus": corpus_name})
