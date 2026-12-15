"""Fold protocols of the variant scopes (docs/dev/R12_SPEC.md section 2): what a fold is when it is not a balanced
draw of linked groups.

    source   one fold per label source. A linked group goes to the source most of its events carry; the sources with
             the most events get a fold each (at most `max_folds`, at least `min_events` events), the others share one
             fold. For an event whose label source lies wholly in its fold, the outer model, the inner models
             behind its calibration events, the cuts and the temperatures have all been fitted without a single
             event of that source. A linked group that mixes sources breaks this for the minority events (they are
             counted, and the stress test of the stage `intervals` reads the wholly held-out sources apart).
    time     folds are consecutive blocks of time holding about the same number of events. A linked group is dated
             by the median of the days of its events (an event: the median day of its chips); groups without a dated chip are left out. For the last block every
             model and every calibration event is earlier in time: that block is the forward test.

Both return {'assign': {group: fold}, 'labels': [name of fold 0, ...], ...}; a fold always holds whole linked groups.
"""
from __future__ import annotations

from datetime import date
from typing import Mapping, Sequence

import numpy as np

from .core import DataProblem

SHARED = "other sources"


def majority(values: Sequence[str]) -> str:
    vals = sorted(str(v) for v in values)
    return max(sorted(set(vals)), key=vals.count) if vals else ""


def by_source(group_sources: Mapping[str, Sequence[str]], max_folds: int, min_events: int) -> dict:
    """`group_sources`: {linked group: the label source of each of its events}."""
    source_of = {g: majority(v) for g, v in group_sources.items()}
    events: dict[str, int] = {}
    for g, v in group_sources.items():
        events[source_of[g]] = events.get(source_of[g], 0) + len(v)
    ranked = sorted(events, key=lambda s: (-events[s], s))
    own = [s for s in ranked if events[s] >= int(min_events)][: max(int(max_folds), 0)]
    rest = [s for s in ranked if s not in own]
    labels = own + ([SHARED] if rest else [])
    if len(labels) < 3:
        raise DataProblem(f"folds by label source need at least three folds: {len(own)} sources hold {min_events} "
                          f"events or more ({ {s: events[s] for s in ranked} })")
    fold = {s: (labels.index(s) if s in own else len(labels) - 1) for s in ranked}
    mixed = sum(1 for g, v in group_sources.items() for x in v if str(x) != source_of[g])
    return {"assign": {g: fold[source_of[g]] for g in group_sources}, "labels": labels,
            "events": {lab: sum(events[s] for s in ranked if labels[fold[s]] == lab) for lab in labels},
            "shared": rest, "events_of_another_source": mixed}


def by_time(group_days: Mapping[str, int | None], group_events: Mapping[str, int], k: int) -> dict:
    """`group_days`: {linked group: ordinal day, or None when no chip of the group is dated}; `group_events`:
    {group: number of events}."""
    dated = sorted((g for g, d in group_days.items() if d is not None), key=lambda g: (int(group_days[g]), g))
    total = sum(int(group_events[g]) for g in dated)
    k = int(k)
    if k < 3 or total < 2 * k:
        raise DataProblem(f"folds by time need at least three folds and two events per fold: {total} dated events, "
                          f"{k} folds")
    assign, seen = {}, 0
    for g in dated:
        assign[g] = min(k - 1, (seen * k) // total)
        seen += int(group_events[g])
    used = sorted(set(assign.values()))
    if used != list(range(len(used))):                     # a very large group can skip a block: close the gap
        assign = {g: used.index(f) for g, f in assign.items()}
    k = len(used)
    if k < 3:
        raise DataProblem(f"folds by time: the dated events fill only {k} blocks")
    labels, counts = [], []
    for f in range(k):
        days = [int(group_days[g]) for g in dated if assign[g] == f]
        labels.append(f"{date.fromordinal(min(days)).isoformat()} to {date.fromordinal(max(days)).isoformat()}")
        counts.append(sum(int(group_events[g]) for g in dated if assign[g] == f))
    return {"assign": assign, "labels": labels, "events": dict(zip(labels, counts)),
            "undated_groups": sorted(g for g, d in group_days.items() if d is None)}


def median_day(days: Sequence[date | None]) -> int | None:
    """The median ordinal day of the dated entries, or None."""
    d = [x.toordinal() for x in days if x is not None]
    return int(np.median(d)) if d else None
