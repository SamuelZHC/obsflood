"""Stage `preflight` (check C0, reported; docs/dev/R14_SPEC.md sections 1 and 4): a label-free inventory of what a
confirmation read of the sealed flood events and of the unseen burned-area events would touch.

The stage opens no protected label. It builds no session, calls no guard check, reads none of the guarded layers
(`labels`, `cems`, `cems_eo`, `cemsref`) of any tile and opens no member of the burned-area archives. What it reads,
part by part:

    seal     the frozen split and manifest (roles, clusters, events, label source, footprint, post date), the scope
             record of the measurement seal (`freeze.measure_seal`: a JSON list checked against its digest) and, for
             the tiles protected outside the record, the size of the set the label guard of the run already holds
             (`guard.measure_always`: computed from the split and manifest when the store was built; nothing is run
             here; `protected_counts: false` reports "not counted" instead)
    layers   file existence of the unguarded layers (a path is built and tested, as r12/sealed.py does); for the
             labels layer the existence count of `measure.seal.labels_coverage` (a file test without a guard call:
             nothing is opened); of the `unified` layer, an unguarded radar layer, the names in its zip directory and
             its metadata record (never an array)
    links    the manifest of the development chip set (columns `cluster` and `event`), the footprint and date in the
             metadata of its chips, `<run>/pilot/groups/groups.json` and each flood scope's `<base>/design.json`
    read     the markers of an earlier registered read (file existence), the access log `label_reads.jsonl` (which
             lists accesses, not labels; only lines are counted)
    sources  the manifest column `label_source` and each flood scope's `<calib>/folds.json`
    fire     the split lists of the burned-area download (text files of patch names), the size of the two archives
             of the test part (a stat call), `set.json` and the manifest of the burned-area chip set, the ledger
    models   each scope's `design.json` and the existence of its outer and inner model files

How a sealed cluster is tied to the outer folds. Two routes are counted, per flood scope:

    by cluster   a development chip carries the dependency cluster of its tile (the same frozen ids as the sealed
                 tiles), so a sealed cluster that also has development chips is tied to the linked group of that
                 cluster (groups.json) and through it to the fold of the group's events in the design
    by place     the footprint of every sealed tile is compared with the footprint of every development chip, with
                 the thresholds of the audit (`audit`: min_overlap, link_days, cell_deg). This APPROXIMATES the audit
                 that will run on the confirmation chips, which do not exist yet: the box of a whole tile stands in
                 for the boxes of its future chips (the overlap share is taken of the smaller box, here the
                 development chip), so a tile can be counted as linked although none of its chips would reach the
                 overlap share, and the chips a later validity filter drops are still counted. It errs on the side of
                 more links. A pair without a date on either side is counted as linked, as the audit does inside the
                 corpus (the audit itself leaves undated pairs of a reference and a corpus chip out)

A cluster is then: not linked (any outer model is clean for it), tied to one fold, tied to several folds (no outer
model is clean), or linked only to groups that the design does not hold.

The chips of an event are estimated from the tile grids with the windows of the corpus chip builder (256 px, no
validity filter): an upper bound.

Label sources. The cuts of the calibration are keyed by the source of an event in the design, which is its dataset;
the stage therefore reports, per sealed dataset, in how many folds it has a cut of its own (a cut that differs from
the global cut of the fold), and separately the mix of the manifest column `label_source`.

Not done, on purpose: nothing lists the confirmation candidates outside the record (only the guard's own count is
read); the footprints of the unseen burned-area patches are in the archive of the test part and are not read, so
their geometric links to the development events are not counted; no mask is opened.

Identifiers. Every output holds counts only. As a second line of defence the tile, event and cluster ids of the
protected tiles and the activation names of the test part are given to `measure.seal.redacted`, which filters every
log line while the stage runs, and the same filter is applied to every text cell before it is written. A part that
fails reports the type of the error only (a message could name a tile).

A part whose inputs are absent (synthetic mode, no frozen corpus, no scope record, no download) is reported as
"not available" with the reason; the stage never fails for it.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from ..console import get_logger, log_table, progress
from ..io import npz_keys, read_json_or, write_csv
from .core import R12, fire_scope, flood_scope

log = get_logger("r12")
DEFAULTS = {"layers": ["native", "unified", "terrain", "landcover", "derived"],   # existence only; unguarded layers
            "chip_size": 0,               # windows of the chip estimate (0: chips.corpus.size of the configuration)
            "protected_counts": True,     # read the size of the guard's always-protected set (nothing is computed)
            "geometry": True,             # compare tile footprints with the development chips (reads chip metadata)
            "access_log": True}           # count the lines of the access log for the record's tiles
QUICK: dict = {}
SYNTHETIC: dict = {}
COLUMNS = ("part", "item", "group", "count")
PARTS = ("seal", "layers", "links", "read", "sources", "fire", "models", "confirmation")
NOT_AVAILABLE = "not available"
NOT_COUNTED = "not counted"
SEALED_ROLES = ("T1", "T2")
OUTCOMES = ("not linked", "one fold", "several folds", "linked, group absent from the design")
DECISIONS = (
    "the access route to the sealed tiles: the label guard passes them only inside a session of a verified "
    "registration; no stage of this round can open them",
    "the rule for a sealed cluster tied to several outer folds (no outer model is clean for it)",
    "the rule for a sealed cluster linked only to groups the design does not hold, and the fold of a cluster that "
    "is not linked at all",
    "the cut of a sealed dataset without a cut of its own in a fold (the global cut of the fold)",
    "whether a labels layer already on disk may be used, or the labels are decoded again from the raw files",
    "the geometric links of the unseen burned-area events (their footprints are in the test archive, not read here)",
)


class NotAvailable(RuntimeError):
    """A part whose inputs are absent; the reason is written as it is, so it must name no identifier."""


def _guarded() -> tuple:
    from ..store import MEASURE_LAYERS
    return tuple(MEASURE_LAYERS)


def layer_exists(store, tile: str, layer: str) -> bool:
    """Whether the file of an unguarded layer of a tile exists: a path is built and tested, nothing is opened. A
    guarded layer name is refused here (the labels layer is counted by measure.seal.labels_coverage only)."""
    if layer in _guarded():
        raise ValueError(f"the preflight never asks about the guarded layer {layer!r}")
    dataset, key = tile.split("/", 1)
    return (Path(store.tiles_root) / dataset / key / f"{layer}.npz").is_file()


def unified_facts(store, tile: str) -> dict:
    """{'pre', 'offset', 'grid'} of the unified layer of a tile (an unguarded radar layer): the array names of its
    zip directory and its metadata record. No array is decompressed."""
    path = Path(store.tiles_root) / tile.split("/", 1)[0] / tile.split("/", 1)[1] / "unified.npz"
    keys = set(npz_keys(path))
    meta = dict(store.read(tile, "unified", [], purpose="preflight:metadata").get("meta") or {})
    return {"pre": "pre" in keys, "offset": meta.get("post_offset_days") is not None, "grid": meta.get("grid")}


class Inventory:
    """The rows of inventory.csv (part, item, group, count) and the state of every part."""

    def __init__(self):
        self.rows: list[dict] = []
        self.state: dict[str, str] = {}
        self.clean = str

    def add(self, part: str, item: str, count, group: str = "") -> None:
        if isinstance(count, (bool, np.bool_)):
            count = int(count)
        elif isinstance(count, (np.integer,)):
            count = int(count)
        elif isinstance(count, (float, np.floating)):
            count = round(float(count), 3)
        self.rows.append({"part": part, "item": self.clean(str(item)), "group": self.clean(str(group)),
                          "count": count if isinstance(count, (int, float)) else self.clean(str(count))})
        self.state.setdefault(part, "reported")

    def absent(self, part: str, reason: str) -> None:
        reason = self.clean(str(reason))[:300]
        self.rows.append({"part": part, "item": NOT_AVAILABLE, "group": reason, "count": ""})
        self.state[part] = f"{NOT_AVAILABLE}: {reason}"

    def of(self, part: str) -> list[dict]:
        return [x for x in self.rows if x["part"] == part]


def _number(text) -> str | None:
    m = re.search(r"(\d+)\s*$", str(text or ""))
    return str(int(m.group(1))) if m else None


def secrets(freeze, tiles: Iterable[str]) -> tuple[set, set]:
    """(ids, activation numbers) of tiles for the log filter: tile ids and keys, event ids, cluster ids, and the
    numbers of their activation codes. From the manifest and the split only."""
    ids: set = set()
    numbers: set = set()
    by_id = freeze.manifest_by_id
    for tile in tiles:
        tile = str(tile)
        ids.add(tile)
        key = tile.split("/", 1)[-1]
        if len(key) >= 4:
            ids.add(key)
        row = by_id.get(tile) or {}
        for col in ("event_id", "native_id", "aoi"):
            if len(str(row.get(col) or "")) >= 4:
                ids.add(str(row[col]))
        cluster = str(freeze.cluster_of.get(tile) or "")
        if len(cluster) >= 3:
            ids.add(cluster)
        n = _number(row.get("emsr"))
        if n:
            numbers.add(n)
    return ids, numbers


# ------------------------------------------------------------------------------------------- the sealed flood tiles
def seal_context(r: R12) -> dict:
    """The store, the freeze and the scope record; NotAvailable with the reason when one of them is absent."""
    if r.synthetic:
        raise NotAvailable("synthetic mode has no sealed corpus")
    if r.corpus is None:
        kind = str(r.extra.get("corpus_error", "unknown reason")).split(":", 1)[0][:60]
        raise NotAvailable(f"no frozen corpus (configs/local_paths.yaml corpus_root with a freeze; {kind})")
    store, freeze = r.corpus
    try:
        record = freeze.measure_seal                      # the JSON scope record; a malformed one raises
    except Exception as exc:  # noqa: BLE001 - reported by type only
        raise NotAvailable(f"the scope record of the measurement seal cannot be read ({type(exc).__name__})") from None
    if record is None:
        raise NotAvailable("no scope record of the measurement seal (access/measurement_seal.json)")
    from ..measure import common as C
    tiles = sorted(record.tiles)
    known = [t for t in tiles if t in freeze.roles]
    return {"store": store, "freeze": freeze, "record": record, "tiles": tiles, "known": known,
            "event": {t: C.event_of(freeze, t) for t in tiles}, "cluster": {t: C.cluster_of(freeze, t) for t in tiles}}


def part_seal(r: R12, s: Mapping, inv: Inventory, ctx: dict) -> None:
    from ..measure.scope import populations
    from ..schema import dataset_of
    freeze, record, tiles = ctx["freeze"], ctx["record"], ctx["tiles"]
    datasets = sorted({dataset_of(t) for t in tiles} | {str(d) for d in record.datasets})
    pops = populations(freeze, tiles, datasets)
    for d in datasets + ["total"]:
        group = "all datasets" if d == "total" else d
        inv.add("seal", "tiles of the scope record", pops[d]["tiles"], group)
        inv.add("seal", "dataset-events", pops[d]["events"], group)
        inv.add("seal", "dependency clusters", pops[d]["clusters"], group)
    inv.add("seal", "activation codes", pops["total"]["codes"], "all datasets")
    inv.add("seal", "record: unit", 1, str(record.unit or "none"))
    inv.add("seal", "record: folds", len(record.folds), " ".join(str(f) for f in record.folds) or "none")
    inv.add("seal", "record: datasets", len(record.datasets), " ".join(sorted(str(d) for d in record.datasets)))
    inv.add("seal", "record of the current freeze", record.freeze_id == freeze.freeze_id)
    inv.add("seal", "record tiles in the frozen manifest", len(ctx["known"]))
    roles = Counter(freeze.roles.get(t, "not in the split") for t in tiles)
    for role in sorted(roles):
        inv.add("seal", "record tiles by frozen role", roles[role], role)
    inv.add("seal", "record tiles in the pilot scope", len(set(tiles) & set(freeze.pilot)))
    inv.add("seal", "record has an exclusion rule", record.excluded is not None)
    if record.excluded is not None:
        inv.add("seal", "tiles its exclusion rule left out", int(record.excluded.get("tiles", 0)))
    inv.add("seal", "record freezes the raw label identities", record.label_sources is not None)
    if record.label_sources is not None:
        inv.add("seal", "tiles with a frozen raw label identity", int(record.label_sources.get("tiles", 0)))
    inv.add("seal", "record names a registration", record.registration is not None)
    split_sealed = Counter(dataset_of(t) for t, role in freeze.roles.items() if role in SEALED_ROLES)
    inv.add("seal", "tiles of the sealed roles of the frozen split (not part of this read)",
            sum(split_sealed.values()), "roles " + " ".join(SEALED_ROLES))
    guard = getattr(ctx["store"], "guard", None)
    if bool(s["protected_counts"]) and guard is not None and hasattr(guard, "measure_always"):
        inv.add("seal", "protected tiles outside the record (refused always; the guard's own count)",
                len(guard.measure_always))
    else:
        inv.add("seal", "protected tiles outside the record", NOT_COUNTED,
                "listing them runs the confirmation rules over the manifest")


def part_layers(r: R12, s: Mapping, inv: Inventory, ctx: dict) -> dict:
    """Layer existence, the two facts of the unified layer, and the chip estimate; returns {tile: lon-lat box} and
    {tile: windows}."""
    from types import SimpleNamespace

    from ..chips.corpus import windows
    from ..config import get
    from ..geo import Grid
    from ..measure.seal import labels_coverage
    from ..schema import dataset_of
    store, freeze, tiles = ctx["store"], ctx["freeze"], ctx["tiles"]
    layers = [str(x) for x in s["layers"]]
    bad = sorted(set(layers) & set(_guarded()))
    if bad:
        raise ValueError(f"r12.preflight.layers names guarded layers {bad}")
    size = int(s["chip_size"]) or int(get(r.cfg, "chips.corpus.size", 256))
    have = {layer: Counter() for layer in layers}
    both, pre, offset, unreadable, no_grid = Counter(), Counter(), Counter(), Counter(), Counter()
    boxes: dict[str, tuple] = {}
    chips: dict[str, int] = {}
    for tile in progress(tiles, desc="preflight: layers of the sealed tiles", unit="tile", leave=False):
        d = dataset_of(tile)
        there = {layer: layer_exists(store, tile, layer) for layer in layers}
        for layer, ok in there.items():
            have[layer][d] += int(ok)
        both[d] += int(there.get("native", False) and there.get("unified", False))
        grid = None
        if there.get("unified", layer_exists(store, tile, "unified")):
            try:
                facts = unified_facts(store, tile)
                pre[d] += int(facts["pre"])
                offset[d] += int(facts["offset"])
                grid = Grid.from_dict(facts["grid"]) if facts["grid"] else None
                if grid is None and layer_exists(store, tile, "native"):
                    grid = store.grid(tile)                  # the metadata record of the native layer
            except Exception:  # noqa: BLE001 - counted, never named
                unreadable[d] += 1
        if grid is not None:
            try:
                boxes[tile] = tuple(float(x) for x in grid.lonlat_bounds())
                chips[tile] = len(windows(grid.shape, size))
            except Exception:  # noqa: BLE001
                grid = None
        if grid is None:
            no_grid[d] += 1
            row = freeze.manifest_by_id.get(tile) or {}
            try:
                boxes[tile] = tuple(float(row[k]) for k in ("minlon", "minlat", "maxlon", "maxlat"))
            except (KeyError, TypeError, ValueError):
                pass
    datasets = sorted({dataset_of(t) for t in tiles})
    for d in datasets:
        for layer in layers:
            inv.add("layers", f"tiles with the layer {layer}", have[layer][d], d)
        inv.add("layers", "tiles with native and unified", both[d], d)
        inv.add("layers", "unified with a pre image", pre[d], d)
        inv.add("layers", "unified with post_offset_days", offset[d], d)
        inv.add("layers", "unified metadata unreadable", unreadable[d], d)
        inv.add("layers", "tiles without a tile grid (manifest footprint used, no chip estimate)", no_grid[d], d)
    cover = labels_coverage(SimpleNamespace(corpus_root=store.root), tiles)     # file existence, no guard call
    for d, node in cover["by_dataset"].items():
        inv.add("layers", "tiles with a labels layer on disk (existence only; never opened)", node["labels"], d)
    inv.add("layers", "tiles with a labels layer on disk (existence only; never opened)", cover["labels"], "all datasets")
    # chips per event, from the tile grids (an upper bound: no validity filter)
    cap = int((r.setting("scoring", {}) or {}).get("max_chips_per_event", 0) or 0)
    per_event: Counter = Counter()
    for tile in tiles:
        per_event[ctx["event"][tile]] += chips.get(tile, 0)
    counts = np.array([per_event[e] for e in sorted(per_event)], np.float64)
    inv.add("layers", "chip estimate: window size (px)", size)
    inv.add("layers", "chip estimate: chips of all sealed tiles", int(counts.sum()))
    inv.add("layers", "chip estimate: events with a chip", int((counts > 0).sum()))
    inv.add("layers", "chip estimate: median chips per event", float(np.median(counts)) if counts.size else 0.0)
    inv.add("layers", "chip estimate: events above the scoring cap", int((counts > cap).sum()) if cap else 0,
            f"scoring.max_chips_per_event {cap}")
    scored = int(np.minimum(counts, cap).sum()) if cap else int(counts.sum())
    inv.add("layers", "chip estimate: chips scored under the cap", scored)
    inv.add("layers", "events with a chip against min_events", int((counts > 0).sum()), f"min_events {r.min_events}")
    ctx.update(boxes=boxes, chips=chips, scored=scored, events_with_chips=int((counts > 0).sum()),
               chips_total=int(counts.sum()), with_both=int(sum(both.values())))
    return ctx


# ------------------------------------------------------------------------------------------- links to the folds
def dev_cells(index: Sequence[Mapping], cell: float) -> dict:
    cells: dict[tuple, list] = {}
    for i, c in enumerate(index):
        if not c["box"]:
            continue
        x0, y0, x1, y1 = c["box"]
        for gx in range(int(np.floor(x0 / cell)), int(np.floor(x1 / cell)) + 1):
            for gy in range(int(np.floor(y0 / cell)), int(np.floor(y1 / cell)) + 1):
                cells.setdefault((gx, gy), []).append(i)
    return cells


def tile_links(box, day, index: Sequence[Mapping], cells: Mapping, a: Mapping) -> tuple[set, bool, bool, bool]:
    """(development clusters linked to a tile footprint, linked within link_days, linked without a date, overlap at
    another time only). The thresholds are those of core.audit."""
    from ..core import audit
    cell, link = float(a["cell_deg"]), float(a["link_days"])
    seen: set = set()
    linked: set = set()
    dated = undated = other = False
    x0, y0, x1, y1 = box
    for gx in range(int(np.floor(x0 / cell)), int(np.floor(x1 / cell)) + 1):
        for gy in range(int(np.floor(y0 / cell)), int(np.floor(y1 / cell)) + 1):
            for i in cells.get((gx, gy), ()):
                if i in seen:
                    continue
                seen.add(i)
                c = index[i]
                if audit.overlap_fraction(box, c["box"]) < float(a["min_overlap"]):
                    continue
                gap = audit.gap_days({"day": day}, c)
                if gap is None:
                    undated = True
                    linked.add(c["cluster"])
                elif gap <= link:
                    dated = True
                    linked.add(c["cluster"])
                else:
                    other = True
    return linked, dated, undated, other and not linked


def outcome(linked: Iterable[str], groups: Mapping[str, str], group_folds: Mapping[str, set]) -> tuple[str, set, set]:
    """(outcome, folds, linked groups) of a sealed cluster linked to the development clusters `linked`."""
    gs = {str(groups.get(c, c)) for c in linked}
    folds: set = set()
    for g in gs:
        folds |= set(group_folds.get(g, ()))
    if not gs:
        return OUTCOMES[0], folds, gs
    if not folds:
        return OUTCOMES[3], folds, gs
    return (OUTCOMES[1] if len(folds) == 1 else OUTCOMES[2]), folds, gs


def design_folds(design: Mapping) -> dict[str, set]:
    """{linked group: outer folds of its events} of a design file (reference events, fold -1, left out)."""
    out: dict[str, set] = {}
    for ev in (design.get("events") or {}).values():
        if int(ev.get("fold", -1)) >= 0:
            out.setdefault(str(ev.get("group")), set()).add(int(ev["fold"]))
    return out


def part_links(r: R12, s: Mapping, inv: Inventory, ctx: dict) -> None:
    from ..core import audit
    scope0 = flood_scope(r)
    cs = r.chipset(scope0.corpus)
    if cs is None:
        raise NotAvailable(f"the development chip set {scope0.corpus} is not built")
    tiles = ctx["tiles"]
    dev_clusters = {str(x["cluster"]) for x in cs.rows}
    dev_events = {str(x["event"]) for x in cs.rows}
    seal_clusters = sorted(set(ctx["cluster"].values()))
    seal_events = sorted(set(ctx["event"].values()))
    members: dict[str, list] = {}
    for t in tiles:
        members.setdefault(ctx["cluster"][t], []).append(t)
    shared = [c for c in seal_clusters if c in dev_clusters]
    inv.add("links", "sealed clusters", len(seal_clusters))
    inv.add("links", "sealed clusters that also have development chips", len(shared), cs.name)
    inv.add("links", "sealed tiles in those clusters", sum(len(members[c]) for c in shared), cs.name)
    inv.add("links", "sealed dataset-events", len(seal_events))
    inv.add("links", "sealed events that also have development chips", len(set(seal_events) & dev_events), cs.name)
    # by place: tile footprints against the development chips
    by_place: dict[str, set] = {c: set() for c in seal_clusters}
    geometry = bool(s["geometry"])
    if geometry:
        a = audit.settings(dict(r.setting("audit", {}) or {}))
        index = audit.chip_index(cs, cs.name)                 # chip metadata only (footprint and date)
        cells = dev_cells(index, float(a["cell_deg"]))
        by_id = ctx["freeze"].manifest_by_id
        n_box = n_dated = n_undated = n_other = 0
        for t in progress(tiles, desc="preflight: footprints of the sealed tiles", unit="tile", leave=False):
            box = ctx.get("boxes", {}).get(t)
            if box is None:
                continue
            n_box += 1
            day = audit.parse_day((by_id.get(t) or {}).get("post_date"))
            linked, dated, undated, other = tile_links(box, day, index, cells, a)
            by_place[ctx["cluster"][t]] |= linked
            n_dated += int(dated)
            n_undated += int(undated and not dated)
            n_other += int(other)
        note = f"min_overlap {a['min_overlap']}, link_days {a['link_days']}"
        inv.add("links", "sealed tiles with a footprint", n_box)
        inv.add("links", "development chips with a footprint", sum(1 for c in index if c["box"]), cs.name)
        inv.add("links", "sealed tiles overlapping a development chip within link_days", n_dated, note)
        inv.add("links", "sealed tiles overlapping a development chip, no date on a side (counted as linked)",
                n_undated, note)
        inv.add("links", "sealed tiles overlapping a development chip at another time only (not linked)", n_other,
                note)
        inv.add("links", "sealed clusters with a tile linked by place",
                sum(1 for c in seal_clusters if by_place[c]), note)
    else:
        inv.add("links", "sealed tiles overlapping a development chip", NOT_COUNTED, "r12.preflight.geometry is off")
    # through the linked groups to the outer folds, per flood scope
    raw = read_json_or(r.stage_dir(scope0.groups) / "groups.json", None)
    if not isinstance(raw, Mapping):
        inv.add("links", "fold assignment", NOT_COUNTED, f"the stage {scope0.groups} has no groups.json")
        return
    groups = {str(k): str(v) for k, v in (raw.get("groups") or {}).items()}
    n_events = {c: len({ctx["event"][t] for t in members[c]}) for c in seal_clusters}
    for scope in [sc for sc in r.variants() if sc.hazard == "flood"]:
        design = read_json_or(r.stage_dir(scope.base) / "design.json", None)
        if not isinstance(design, Mapping):
            inv.add("links", "fold assignment", NOT_COUNTED, f"{scope.name}: no design.json")
            continue
        gf = design_folds(design)
        for route in ("by cluster", "by place", "either route"):
            if route == "by place" and not geometry:
                continue
            tally, group_count, per_fold, per_fold_events = Counter(), Counter(), Counter(), Counter()
            for c in seal_clusters:
                linked = set()
                if route != "by place" and c in dev_clusters:
                    linked.add(c)
                if route != "by cluster":
                    linked |= by_place[c]
                what, folds, gs = outcome(linked, groups, gf)
                tally[what] += 1
                group_count["no group" if not gs else "one group" if len(gs) == 1 else "several groups"] += 1
                if what == OUTCOMES[1]:
                    per_fold[next(iter(folds))] += 1
                    per_fold_events[next(iter(folds))] += n_events[c]
            for what in OUTCOMES:
                inv.add("links", f"sealed clusters, {route}: {what}", tally[what], scope.name)
            if route == "either route":
                for g in ("no group", "one group", "several groups"):
                    inv.add("links", f"sealed clusters linked to {g}", group_count[g], scope.name)
                for f in range(int(design.get("k", 0) or 0)):
                    inv.add("links", f"sealed clusters tied to fold {f} alone", per_fold[f], scope.name)
                    inv.add("links", f"their dataset-events, fold {f}", per_fold_events[f], scope.name)
                if scope.name == scope0.name:
                    ctx["assignment"] = {"tally": dict(tally), "per_fold": dict(per_fold),
                                         "per_fold_events": dict(per_fold_events), "k": int(design.get("k", 0) or 0),
                                         "events_unlinked": sum(n_events[c] for c in seal_clusters
                                                                if outcome(({c} if c in dev_clusters else set())
                                                                           | by_place[c], groups, gf)[0] == OUTCOMES[0])}


# ------------------------------------------------------------------------------------------- the earlier read
def part_read(r: R12, s: Mapping, inv: Inventory, ctx: dict) -> None:
    from ..measure.seal import read_state
    root = Path(ctx["store"].root)
    state = read_state(root)                                  # file existence only
    inv.add("read", "marker READ_STARTED of an earlier registered read", state["started"])
    inv.add("read", "marker READ_DONE of an earlier registered read", state["done"])
    inv.add("read", "its final report on disk", state["report"])
    access = root / "access"
    files = [p for folder in (access, access / "measurement_read") if folder.is_dir()
             for p in folder.iterdir() if p.is_file() and "registration" in p.name.lower()]
    inv.add("read", "registration files in the access folder", len(files))
    inv.add("read", "scope record names a registration", ctx["record"].registration is not None)
    path = access / "label_reads.jsonl"
    if not bool(s["access_log"]):
        inv.add("read", "access log lines for the record's tiles", NOT_COUNTED, "r12.preflight.access_log is off")
        return
    if not path.is_file():
        inv.add("read", "access log label_reads.jsonl on disk", False)
        return
    wanted = set(ctx["tiles"])
    lines = hits = labels = bad = 0
    touched: set = set()
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            lines += 1
            try:
                rec = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if isinstance(rec, Mapping) and rec.get("tile") in wanted:
                hits += 1
                touched.add(rec["tile"])
                labels += int(rec.get("layer", "labels") == "labels")
    inv.add("read", "access log label_reads.jsonl on disk", True)
    inv.add("read", "access log: lines", lines)
    inv.add("read", "access log: lines that are not JSON", bad)
    inv.add("read", "access log: lines for the record's tiles", hits)
    inv.add("read", "access log: of those, the labels layer", labels)
    inv.add("read", "access log: record tiles with a line", len(touched))


# ------------------------------------------------------------------------------------------- label sources
def part_sources(r: R12, s: Mapping, inv: Inventory, ctx: dict) -> None:
    from ..schema import dataset_of
    by_id = ctx["freeze"].manifest_by_id
    mix = Counter((dataset_of(t), str((by_id.get(t) or {}).get("label_source") or "(empty)")) for t in ctx["tiles"])
    for (d, source), n in sorted(mix.items()):
        inv.add("sources", "sealed tiles by manifest label_source", n, f"{d}: {source}")
    datasets = sorted({dataset_of(t) for t in ctx["tiles"]})
    for scope in [sc for sc in r.variants() if sc.hazard == "flood"]:
        raw = read_json_or(r.stage_dir(scope.calib) / "folds.json", None)
        if not isinstance(raw, Mapping) or not isinstance(raw.get("folds"), Mapping):
            inv.add("sources", "cuts of the calibration", NOT_COUNTED, f"{scope.name}: no folds.json")
            continue
        folds = raw["folds"]
        inv.add("sources", "outer folds of the calibration", len(folds), scope.name)
        for d in datasets:
            own = named = 0
            for fc in folds.values():
                cuts = dict(fc.get("cuts") or {})
                if d in cuts:
                    named += 1
                    own += int(abs(float(cuts[d]) - float(fc.get("cut_global", cuts[d]))) > 1e-12)
            inv.add("sources", "folds that name the sealed dataset as a source", named, f"{scope.name}: {d}")
            inv.add("sources", "folds with a cut of its own for it (differs from the global cut)", own,
                    f"{scope.name}: {d}")


# ------------------------------------------------------------------------------------------- burned area
def fire_arithmetic(lists: Mapping[str, Sequence[str]]) -> dict:
    """The unseen part of the test list: unseen events = events of test minus events of train and val. Returns the
    sets (for the log filter and the checks) and nothing else; only their sizes are written."""
    from ..chips.fire import event_of
    ev = {k: {event_of(p) for p in v} for k, v in lists.items()}
    seen = ev["train"] | ev["val"]
    unseen = ev["test"] - seen
    patches = [p for p in lists["test"] if event_of(p) in unseen]
    per_event = Counter(event_of(p) for p in patches)
    return {"events": ev, "seen": seen, "unseen": unseen, "patches": patches, "per_event": per_event,
            "holdout_events": ev["test_holdout"], "holdout_patches": set(lists["test_holdout"])}


def part_fire(r: R12, s: Mapping, inv: Inventory, extra_ids: set, extra_numbers: set) -> dict:
    from .. import ledger
    from ..chips import fire as FC
    if r.synthetic:                                       # a synthetic run never reads a real download, even when
        raise NotAvailable("synthetic mode reads no download (the synthetic burned-area world has no split lists)")
    root = r.path("impactmesh_fire") if r.local is not None else None   # the machine paths name one
    if root is None:
        raise NotAvailable("paths.obsflood.impactmesh_fire is not set")
    if not Path(root).is_dir():
        raise NotAvailable("the folder of paths.obsflood.impactmesh_fire does not exist")
    try:
        lists = FC.read_lists(Path(root))                     # text files of patch names; no archive is opened
    except Exception as exc:  # noqa: BLE001 - the message may hold a patch name
        raise NotAvailable(f"the split lists cannot be read ({type(exc).__name__})") from None
    f = fire_arithmetic(lists)
    for e in f["events"]["test"]:                             # the activations of the test part: never logged
        extra_ids.add(e)
        extra_ids.add(e.split(":", 1)[-1])
        n = _number(e)
        if n:
            extra_numbers.add(n)
    for name in ("train", "val", "test", "test_holdout"):
        inv.add("fire", "patches listed", len(lists[name]), name)
        inv.add("fire", "activations listed", len(f["events"][name]), name)
    for mod in ("S1RTC", "MASK"):
        path = Path(root) / "test" / f"{mod}.tar"
        inv.add("fire", "archive of the test part on disk", path.is_file(), f"test/{mod}.tar")
        inv.add("fire", "its size (bytes; not opened)", int(path.stat().st_size) if path.is_file() else 0,
                f"test/{mod}.tar")
    unseen, patches, per = f["unseen"], f["patches"], f["per_event"]
    inv.add("fire", "test activations in neither train nor val (unseen)", len(unseen))
    inv.add("fire", "their patches", len(patches))
    inv.add("fire", "test activations also in train or val", len(f["events"]["test"] & f["seen"]))
    inv.add("fire", "test patches of those", len(lists["test"]) - len(patches))
    inv.add("fire", "unseen activations equal the activations of the hold-out list", unseen == f["holdout_events"])
    inv.add("fire", "unseen activations outside the hold-out list", len(unseen - f["holdout_events"]))
    inv.add("fire", "hold-out activations that are not unseen", len(f["holdout_events"] - unseen))
    inv.add("fire", "unseen patches equal the patches of the hold-out list", set(patches) == f["holdout_patches"])
    counts = np.array(sorted(per.values()), np.float64)
    cap = int((r.setting("scoring", {}) or {}).get("max_chips_per_event", 0) or 0)
    build_cap = int((dict(r.setting("hazards", {}) or {})).get("max_chips_per_event", FC.DEFAULTS["max_chips_per_event"]))
    inv.add("fire", "median patches per unseen activation", float(np.median(counts)) if counts.size else 0.0)
    inv.add("fire", "unseen activations with at least 4 patches", int((counts >= 4).sum()))
    inv.add("fire", "patches read under the cap of the chip builder",
            int(np.minimum(counts, build_cap).sum()) if build_cap > 0 else int(counts.sum()),
            f"max_chips_per_event {build_cap}")
    scored = int(np.minimum(counts, cap).sum()) if cap else int(counts.sum())
    inv.add("fire", "patches scored under the scoring cap", scored, f"scoring.max_chips_per_event {cap}")
    inv.add("fire", "unseen activations against min_events", len(unseen), f"min_events {r.min_events}")
    scope = fire_scope(r)
    cs = r.chipset(scope.corpus)
    if cs is None:
        inv.add("fire", "development chip set", NOT_COUNTED, f"{scope.corpus} is not built")
    else:
        built = [str(x) for x in (cs.info.get("splits") if isinstance(cs.info.get("splits"), list)
                                  else (cs.info.get("settings") or {}).get("splits") or [])]
        inv.add("fire", "development chip set built from the test part", "test" in built,
                f"{cs.name}: parts {' '.join(built) or 'unknown'}")
        split_counts = Counter(str(x["split"]) for x in cs.rows)
        for name in sorted(split_counts):
            inv.add("fire", "chips of the development chip set by official part", split_counts[name],
                    f"{cs.name}: {name}")
        events = {str(x["event"]) for x in cs.rows}
        inv.add("fire", "events of the development chip set", len(events), cs.name)
        inv.add("fire", "unseen activations among its events (must be 0)", len(events & unseen), cs.name)
    inv.add("fire", "geometric links of the unseen activations to the development events", NOT_COUNTED,
            "their footprints are in the archive of the test part, which is not opened")
    try:
        recs = ledger.entries(r.ledger, dataset=FC.DATASET, split="test") if r.ledger.is_file() else []
        inv.add("fire", "ledger records of the test part", len(recs))
        inv.add("fire", "ids those records count", sum(int(x.get("chips", 0)) for x in recs))
        inv.add("fire", "ledger records of the test part by this run's stage hazards",
                sum(1 for x in recs if x.get("purpose") == "r12 hazards"))
    except Exception as exc:  # noqa: BLE001 - a ledger that does not verify is reported, never repaired here
        inv.add("fire", "ledger records of the test part", NOT_COUNTED, f"the ledger cannot be read ({type(exc).__name__})")
    return {"unseen": len(unseen), "patches": len(patches), "scored": scored,
            "on_disk": all((Path(root) / "test" / f"{m}.tar").is_file() for m in ("S1RTC", "MASK")),
            "agrees": unseen == f["holdout_events"]}


# ------------------------------------------------------------------------------------------- models
def part_models(r: R12, inv: Inventory) -> dict:
    from .base import model_name
    ready = total = 0
    for scope in r.variants():
        total += 1
        folder = r.stage_dir(scope.base)
        design = read_json_or(folder / "design.json", None)
        if not isinstance(design, Mapping):
            inv.add("models", "design.json on disk", False, scope.name)
            continue
        k = int(design.get("k", 0) or 0)
        outer = sum(1 for f in range(k) if (folder / "models" / model_name((f,)) / "model.pt").is_file())
        pairs = [(f, g) for f in range(k) for g in range(f + 1, k)]
        inner = sum(1 for p in pairs if (folder / "models" / model_name(p) / "model.pt").is_file())
        inv.add("models", "design.json on disk", True, scope.name)
        inv.add("models", "architecture recorded in the design", 1, f"{scope.name}: {design.get('arch')}")
        inv.add("models", "outer folds", k, scope.name)
        inv.add("models", "outer fold models on disk", outer, scope.name)
        inv.add("models", "inner models on disk", inner, f"{scope.name}: of {len(pairs)}")
        inv.add("models", "calibration folds.json on disk", (r.stage_dir(scope.calib) / "folds.json").is_file(),
                scope.name)
        ready += int(k > 0 and outer == k)
    inv.add("models", "scopes with every outer fold model on disk", ready, f"of {total} scopes")
    return {"ready": ready, "total": total}


# ------------------------------------------------------------------------------------------- the stage
def part_confirmation(r: R12, inv: Inventory, ctx: dict | None, fire: dict | None, models: dict) -> None:
    """What a confirmation read would look like, from the parts above."""
    if ctx is not None:
        tiles = ctx["tiles"]
        inv.add("confirmation", "floods: sealed tiles", len(tiles))
        inv.add("confirmation", "floods: dataset-events", len(set(ctx["event"].values())))
        inv.add("confirmation", "floods: dependency clusters", len(set(ctx["cluster"].values())))
        if "chips_total" in ctx:
            inv.add("confirmation", "floods: tiles with native and unified", ctx["with_both"])
            inv.add("confirmation", "floods: chips (upper bound)", ctx["chips_total"])
            inv.add("confirmation", "floods: chips scored under the cap (upper bound)", ctx["scored"])
            inv.add("confirmation", "floods: events with a chip", ctx["events_with_chips"], f"min_events {r.min_events}")
        a = ctx.get("assignment")
        if a:
            for what in OUTCOMES:
                inv.add("confirmation", f"floods: clusters {what}", a["tally"].get(what, 0), "primary scope")
            for f in range(a["k"]):
                inv.add("confirmation", f"floods: clusters tied to fold {f} alone", a["per_fold"].get(f, 0),
                        "primary scope")
                inv.add("confirmation", f"floods: their dataset-events, fold {f}", a["per_fold_events"].get(f, 0),
                        "primary scope")
            inv.add("confirmation", "floods: dataset-events of the clusters not linked", a["events_unlinked"],
                    "primary scope")
        else:
            inv.add("confirmation", "floods: fold assignment", NOT_COUNTED, "see the part links")
    else:
        inv.add("confirmation", "floods", NOT_AVAILABLE, inv.state.get("seal", ""))
    if fire is not None:
        inv.add("confirmation", "burned area: unseen activations", fire["unseen"], f"min_events {r.min_events}")
        inv.add("confirmation", "burned area: their patches", fire["patches"])
        inv.add("confirmation", "burned area: patches scored under the cap", fire["scored"])
        inv.add("confirmation", "burned area: both archives of the test part on disk", fire["on_disk"])
        inv.add("confirmation", "burned area: unseen activations agree with the hold-out list", fire["agrees"])
    else:
        inv.add("confirmation", "burned area", NOT_AVAILABLE, inv.state.get("fire", ""))
    inv.add("confirmation", "scopes with every outer fold model on disk", models["ready"], f"of {models['total']} scopes")
    for i, text in enumerate(DECISIONS, 1):
        inv.add("confirmation", f"open decision {i}", "", text)


def _run_part(inv: Inventory, part: str, fn, *args):
    """Run one part; an absent input or any error is reported for the part (the error by its type only)."""
    try:
        return fn(*args)
    except NotAvailable as exc:
        inv.absent(part, str(exc))
    except Exception as exc:  # noqa: BLE001 - a message could name a tile: the type only
        inv.absent(part, f"the part failed ({type(exc).__name__})")
        log.warning(f"preflight: the part {part} failed ({type(exc).__name__}); the other parts are kept")
    return None


def run(r: R12, out: Path) -> dict:
    s = r.stage_settings("preflight", DEFAULTS)
    from ..measure.seal import redacted
    inv = Inventory()
    ctx = _run_part(inv, "seal", seal_context, r)
    ids, numbers = set(), set()
    if ctx is not None:
        protected = set(ctx["tiles"])
        guard = getattr(ctx["store"], "guard", None)
        with contextlib.suppress(Exception):                 # the guard's own sets, for the log filter only
            protected |= set(guard.measure_sealed)
        ids, numbers = secrets(ctx["freeze"], protected)
    else:
        for part in ("layers", "links", "read", "sources"):
            inv.absent(part, inv.state["seal"].split(": ", 1)[-1])
    fire_ids, fire_numbers = set(), set()
    with redacted(ids, numbers) as filt:
        inv.clean = filt.sub
        if ctx is not None:
            _run_part(inv, "seal", part_seal, r, s, inv, ctx)
            _run_part(inv, "layers", part_layers, r, s, inv, ctx)
            _run_part(inv, "links", part_links, r, s, inv, ctx)
            _run_part(inv, "read", part_read, r, s, inv, ctx)
            _run_part(inv, "sources", part_sources, r, s, inv, ctx)
        # the activations of the test part are known only once the lists are read: the part logs nothing, collects
        # them for the filter, and every row is passed through the complete filter below before it is written
        fire = _run_part(inv, "fire", part_fire, r, s, inv, fire_ids, fire_numbers)
    with redacted(ids | fire_ids, numbers | fire_numbers) as filt:
        inv.clean = filt.sub
        models = _run_part(inv, "models", part_models, r, inv) or {"ready": 0, "total": 0}
        part_confirmation(r, inv, ctx if ctx is not None and inv.state.get("seal") == "reported" else None, fire,
                          models)
        rows = [{"part": x["part"], "item": filt.sub(str(x["item"])), "group": filt.sub(str(x["group"])),
                 "count": x["count"] if isinstance(x["count"], (int, float)) else filt.sub(str(x["count"]))}
                for x in inv.rows]
        write_csv(out / "inventory.csv", rows, COLUMNS)
        for part in PARTS:
            part_rows = [{"item": x["item"], "group": x["group"], "count": x["count"]}
                         for x in rows if x["part"] == part]
            if part_rows:
                log_table(f"preflight: {part} (counts only; no label layer is opened)", part_rows, max_width=110)
        state = {p: filt.sub(inv.state.get(p, NOT_AVAILABLE)) for p in PARTS}
        first = lambda part, item: next((x["count"] for x in rows if x["part"] == part and x["item"] == item), None)
        key = []
        if state["seal"] == "reported":
            key.append(f"floods: {first('confirmation', 'floods: sealed tiles')} sealed tiles, "
                       f"{first('confirmation', 'floods: dataset-events')} dataset-events, "
                       f"{first('confirmation', 'floods: dependency clusters')} clusters")
            a = ctx.get("assignment") if ctx else None
            if a:
                key.append("clusters by fold assignment: " + ", ".join(f"{a['tally'].get(w, 0)} {w}" for w in OUTCOMES))
            on_disk = [x["count"] for x in rows if x["part"] == "layers" and x["group"] == "all datasets"
                       and x["item"].startswith("tiles with a labels layer")]
            if on_disk:
                key.append(f"{on_disk[0]} sealed tiles with a labels layer on disk")
        else:
            key.append(f"floods: {state['seal']}")
        if fire is not None:
            key.append(f"burned area: {fire['unseen']} unseen activations with {fire['patches']} patches, test part "
                       f"{'on disk' if fire['on_disk'] else 'not on disk'}, hold-out list "
                       f"{'agrees' if fire['agrees'] else 'differs'}")
        else:
            key.append(f"burned area: {state['fire']}")
        key.append(f"{models['ready']} of {models['total']} scopes with every outer fold model")
        why = filt.sub("; ".join(key) + "; nothing protected was read")
        for line in DECISIONS:
            log.info(f"preflight: open decision: {line}")
    stamp = hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    # the report reads a check as {verdict, why} (r12/report.py)
    return {"verdict": r.reported(), "checks": {"C0": {"verdict": r.reported(), "why": why}}, "why": why, "parts": state, "inventory": rows,
            "open_decisions": list(DECISIONS), "stamp": stamp}
