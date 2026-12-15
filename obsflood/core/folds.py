"""Event-grouped cross-validation folds and deterministic chip subsets.

Units: chips belong to events, events to dependency clusters (the round-5 corpus clusters link the same EMSR code,
the same event and products within 10 km and 30 days), and clusters to linked groups (core.audit adds links between
clusters whose chips overlap in space within `link_days`: duplicates the clustering missed). A fold holds whole
groups, so no event, cluster or duplicate is split between training and test.

Groups are assigned greedily, largest first (ties by a seeded hash), to the fold with the fewest chips; the
assignment depends only on the group sizes and the seed.
"""
from __future__ import annotations

import hashlib
from typing import Hashable, Iterable, Mapping, Sequence


def _h(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}|{key}".encode("utf-8")).hexdigest()


def link_groups(nodes: Iterable[Hashable], links: Iterable[tuple[Hashable, Hashable]]) -> dict:
    """{node: group id} of the connected components of `links` over `nodes` (group id: the smallest member as text).
    Links to nodes outside `nodes` are ignored."""
    nodes = list(dict.fromkeys(nodes))
    known = set(nodes)
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in links:
        if a in known and b in known:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb, key=str)] = min(ra, rb, key=str)
    members: dict = {}
    for n in nodes:
        members.setdefault(find(n), []).append(n)
    out = {}
    for root, ms in members.items():
        gid = str(min(ms, key=str))
        for m in ms:
            out[m] = gid
    return out


def assign_folds(sizes: Mapping[str, int], k: int, seed: int = 0, events: Mapping[str, int] | None = None
                 ) -> dict[str, int]:
    """{group: fold in 0..k'-1} with k' = min(k, number of groups); greedy, largest group first, each group to the
    lightest fold. Without `events` the weight of a group is its size (chips). With `events` ({group: number of
    events}) the folds are balanced by events first and by chips second, so that one very large event cannot fill a
    fold on its own."""
    if events is None:
        weight = {g: (int(sizes[g]),) for g in sizes}
    else:
        weight = {g: (int(events[g]), int(sizes[g])) for g in sizes}
    groups = sorted(sizes, key=lambda g: (tuple(-w for w in weight[g]), _h(seed, str(g))))
    k = max(1, min(int(k), len(groups)))
    load = [[0] * len(next(iter(weight.values()), (0,))) for _ in range(k)]
    count = [0] * k
    out: dict[str, int] = {}
    for g in groups:
        f = min(range(k), key=lambda i: (tuple(load[i]), count[i], i))
        out[g] = f
        for j, w in enumerate(weight[g]):
            load[f][j] += w
        count[f] += 1
    return out


def cap_rows(rows: Sequence[Mapping], cap: int, seed: int = 0) -> list[dict]:
    """At most `cap` chips per event (cap <= 0: all), chosen by a seeded hash of the chip id; the order of the input
    is kept. The same rows and seed always give the same subset."""
    if int(cap) <= 0:
        return [dict(r) for r in rows]
    by_event: dict[str, list[Mapping]] = {}
    for r in rows:
        by_event.setdefault(str(r["event"]), []).append(r)
    keep: set[str] = set()
    for ev_rows in by_event.values():
        ranked = sorted(ev_rows, key=lambda r: _h(seed, str(r["chip_id"])))
        keep |= {str(r["chip_id"]) for r in ranked[: int(cap)]}
    return [dict(r) for r in rows if str(r["chip_id"]) in keep]


def majority(values: Iterable[str]) -> str:
    """The commonest value (ties: the first in sorted order); '' for no values."""
    vals = [str(v) for v in values]
    if not vals:
        return ""
    return max(sorted(set(vals)), key=vals.count)
