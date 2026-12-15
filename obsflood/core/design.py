"""The cross-validation design of a chip set and the input sets a round compares.

`design` puts the events of a chip set into folds that hold whole linked groups (core.folds, core.audit): every
labelled event is scored once, by the model of the fold that held it out, on at most `cap` chips. `input_rows` keeps
the input sets that enough chips carry and the chips that carry all of them, so every input is trained and scored on
the same chips.
"""
from __future__ import annotations

from typing import Mapping, Sequence

from ..learn import channels as ch
from . import folds

# the input sets: post; post + pre + d'; post + pre + d' + HAND + slope
INPUTS = {"post": ["post"], "change": ["post", "pre", "dprime"], "terrain": ["post", "pre", "dprime", "terrain"]}


def design(chipset, groups: Mapping[str, str] | None, k: int, seed: int, cap: int,
           rows: Sequence[Mapping] | None = None, *, balance: str = "chips",
           assign: Mapping[str, int] | None = None) -> dict:
    """Folds over the events of `rows` (default: every labelled chip of `chipset`): {'rows', 'event_fold',
    'event_group', 'event_dataset', 'train', 'test', 'k'} (train / test: rows per fold; test capped per event).

    `balance`: 'chips' (folds of equal chip counts) or 'events' (equal event counts first, chips second). `assign`
    ({linked group: fold}, covering every group of the rows, folds numbered 0..k'-1 without a gap) replaces the
    greedy assignment: the caller then decides what a fold is (a label source, a block of time)."""
    rows = chipset.select(labelled=True) if rows is None else list(rows)
    groups = dict(groups or {})
    cluster_group = {str(r["cluster"]): groups.get(str(r["cluster"]), str(r["cluster"])) for r in rows}
    sizes: dict[str, int] = {}
    members: dict[str, set] = {}
    for r in rows:
        g = cluster_group[str(r["cluster"])]
        sizes[g] = sizes.get(g, 0) + 1
        members.setdefault(g, set()).add(str(r["event"]))
    if balance not in ("chips", "events"):
        raise ValueError(f"design: balance must be 'chips' or 'events', got {balance!r}")
    if assign is not None:
        fold_of = {g: int(assign[g]) for g in sizes} if set(sizes) <= set(assign) else None
        if fold_of is None:
            raise ValueError(f"design: the fold assignment misses {len(set(sizes) - set(assign))} linked groups")
        if sorted(set(fold_of.values())) != list(range(len(set(fold_of.values())))):
            raise ValueError(f"design: the assigned folds {sorted(set(fold_of.values()))} are not 0..k-1")
    else:
        fold_of = folds.assign_folds(sizes, k, seed, {g: len(m) for g, m in members.items()}
                                     if balance == "events" else None)
    kk = max(fold_of.values()) + 1 if fold_of else 0
    row_fold = [fold_of[cluster_group[str(r["cluster"])]] for r in rows]
    event_fold: dict[str, set] = {}
    event_group: dict[str, str] = {}
    datasets: dict[str, list[str]] = {}
    for r, f in zip(rows, row_fold):
        e = str(r["event"])
        event_fold.setdefault(e, set()).add(f)
        event_group[e] = cluster_group[str(r["cluster"])]
        datasets.setdefault(e, []).append(str(r["dataset"]))
    train = [[r for r, f in zip(rows, row_fold) if f != i] for i in range(kk)]
    test = [folds.cap_rows([r for r, f in zip(rows, row_fold) if f == i], cap, seed) for i in range(kk)]
    return {"rows": rows, "k": kk, "train": train, "test": test, "event_group": event_group,
            "event_fold": {e: sorted(v) for e, v in event_fold.items()},
            "event_dataset": {e: folds.majority(v) for e, v in datasets.items()},
            "groups": len(sizes), "group_sizes": sizes}


def run_design(r, chipset, groups: Mapping[str, str] | None = None, rows: Sequence[Mapping] | None = None) -> dict:
    """`design` with the settings of the run: `folds` (k, seed) and `scoring.max_chips_per_event`."""
    f = dict(r.setting("folds", {}) or {})
    cap = int((r.setting("scoring", {}) or {}).get("max_chips_per_event", 0) or 0)
    return design(chipset, groups, int(f.get("k", 5)), int(f.get("seed", 0)), cap, rows)


def input_rows(chipset, rows: Sequence[Mapping], inputs: Sequence[str], min_coverage: float
               ) -> tuple[list[str], list[dict], dict]:
    """(inputs kept, rows carrying every kept input, coverage per input). An input is kept when at least
    `min_coverage` of the rows carry its arrays (read from each file's directory, nothing decompressed) and its
    channels exist on a chip of their dataset; the rows are then those carrying all kept inputs, so every input is
    trained and scored on the same chips."""
    from ..io import npz_keys
    keys = {str(x["chip_id"]): set(npz_keys(chipset.path / x["file"])) for x in rows}
    first: dict[str, Mapping] = {}
    for x in rows:
        first.setdefault(str(x["dataset"]), x)
    names_ok = {}
    for ds, x in first.items():                      # channel names (SAR polarisations, optical bands) per dataset
        meta = chipset.load(x, [])["meta"]
        names_ok[ds] = {i: channel_names_ok(meta, ch.expand(INPUTS[i])) for i in inputs}
    has = {i: {str(x["chip_id"]) for x in rows if names_ok[str(x["dataset"])][i]
               and (ch.arrays_needed(ch.expand(INPUTS[i])) | {"label"}) <= keys[str(x["chip_id"])]} for i in inputs}
    coverage = {i: len(has[i]) / max(1, len(rows)) for i in inputs}
    kept = [i for i in inputs if coverage[i] >= float(min_coverage)]
    usable = [dict(x) for x in rows if all(str(x["chip_id"]) in has[i] for i in kept)]
    return kept, usable, coverage


def channel_names_ok(meta: Mapping, names: Sequence[str]) -> bool:
    """True when the chip's metadata names every SAR channel and optical band of `names` (arrays are checked apart)."""
    sar = set(meta.get("sar_channels") or [])
    bands = set(meta.get("optical_bands") or [])
    for n in names:
        if n in ch.SAR_NAMES and n not in sar:
            return False
        if n in ch.OPT_STATS and n not in bands:
            return False
        if n == "mndwi" and not {"B03", "B11"} <= bands:
            return False
    return True
