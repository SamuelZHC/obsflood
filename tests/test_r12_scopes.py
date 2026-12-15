"""Round 12, the scopes: folds balanced by events, the fold protocols (label source, time), the variant scopes and
their stages, and one synthetic run of every scope stage with the stages `tables` and `intervals`."""
from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from obsflood.config import load_config
from obsflood.core import design as DS
from obsflood.core import folds
from obsflood.r12 import base as B
from obsflood.r12 import intervals as IV
from obsflood.r12 import protocols as PR
from obsflood.r12 import tables as TB
from obsflood.r12.core import (VARIANT_DEFAULTS, VARIANTS, DataProblem, MissingInput, R12, Scope, fire_scope,
                               flood_scope, stage_names, variant_scope)
from obsflood.r12.stages import ENGINE, NEEDS, ORDER, SCOPE_STAGES, SOFT, STAGES


def run_context(tmp_path, *overrides) -> R12:
    r = R12.build(load_config("configs/r12.yaml", []), profile="full", synthetic=True, runs_root=tmp_path,
                  overrides=list(overrides))
    r.out.mkdir(parents=True, exist_ok=True)
    return r


# ------------------------------------------------------------------------------------------- folds
def _one_large_group():
    """One linked group of a single event with 600 chips, and 29 groups of one to three events with 5 to 14 chips."""
    sizes = {"big": 600, **{f"g{i:02d}": 5 + i % 10 for i in range(29)}}
    events = {"big": 1, **{f"g{i:02d}": 1 + i % 3 for i in range(29)}}
    return sizes, events


def test_folds_balanced_by_events_differ_by_at_most_one_group():
    sizes, events = _one_large_group()
    k = 5
    by_events = folds.assign_folds(sizes, k, seed=0, events=events)
    count = [sum(events[g] for g, f in by_events.items() if f == i) for i in range(k)]
    assert set(by_events) == set(sizes) and set(by_events.values()) == set(range(k))
    assert max(count) - min(count) <= max(events.values())                # at most one (the largest) group apart
    assert max(count) - min(count) <= 1                                   # here: 59 events in folds of 11 or 12
    by_chips = folds.assign_folds(sizes, k, seed=0)
    alone = [g for g, f in by_chips.items() if f == by_chips["big"]]
    assert alone == ["big"]                                               # round 11: the large event fills a fold
    count = [sum(events[g] for g, f in by_chips.items() if f == i) for i in range(k)]
    assert min(count) == 1 and max(count) - min(count) > 10
    assert len([g for g, f in by_events.items() if f == by_events["big"]]) > 5
    # chips second: with equal event counts everywhere the folds are balanced by chips
    even = folds.assign_folds(sizes, k, seed=0, events={g: 1 for g in sizes})
    n = [sum(1 for f in even.values() if f == i) for i in range(k)]
    assert max(n) - min(n) == 0
    load = [sum(sizes[g] for g, f in even.items() if f == i) for i in range(k)]
    rest = sorted(load)[:-1]                                              # the folds without the 600-chip group
    assert max(rest) - min(rest) <= 14


def test_folds_without_events_are_unchanged_and_deterministic():
    sizes, events = _one_large_group()
    assert folds.assign_folds(sizes, 5, seed=3) == folds.assign_folds(sizes, 5, seed=3, events=None)
    # the rule of round 11, written out: largest group first (ties by the seeded hash), to the lightest fold
    order = sorted(sizes, key=lambda g: (-sizes[g], folds._h(3, g)))
    load, count, want = [0] * 5, [0] * 5, {}
    for g in order:
        f = min(range(5), key=lambda i: (load[i], count[i], i))
        want[g] = f
        load[f] += sizes[g]
        count[f] += 1
    assert folds.assign_folds(sizes, 5, seed=3) == want
    a = folds.assign_folds(sizes, 5, seed=1, events=events)
    assert a == folds.assign_folds(dict(reversed(list(sizes.items()))), 5, seed=1, events=events)
    ties, one = {f"g{i}": 10 for i in range(12)}, {f"g{i}": 2 for i in range(12)}
    assert folds.assign_folds(ties, 3, seed=0, events=one) != folds.assign_folds(ties, 3, seed=1, events=one)
    assert sorted(list(folds.assign_folds(ties, 3, seed=5, events=one).values()).count(i) for i in range(3)) == [4, 4, 4]
    assert folds.assign_folds({}, 3, events={}) == {}
    assert set(folds.assign_folds({"a": 4, "b": 1}, 5, events={"a": 1, "b": 2}).values()) == {0, 1}


def _rows(spec):
    """Chip rows from {cluster: {event: chips}}."""
    rows = []
    for cluster, events in spec.items():
        for event, chips in events.items():
            rows += [{"chip_id": f"{event}_{i}", "event": event, "cluster": cluster, "dataset": "ds"} for i in range(chips)]
    return rows


def test_design_balances_by_events_or_chips_and_keeps_linked_groups_whole():
    spec = {"big": {"e_big": 300}, **{f"c{i:02d}": {f"e{i:02d}": 4 + i % 5} for i in range(20)}}
    spec["c00"]["e_twin"] = 3                                             # a cluster of two events
    rows = _rows(spec)
    links = {"c01": "c02", "c02": "c02"}                                  # c01 and c02 are one linked group
    by_events = DS.design(None, links, 3, 0, 0, rows, balance="events")
    by_chips = DS.design(None, links, 3, 0, 0, rows, balance="chips")
    per_fold = lambda d: [sum(1 for f in d["event_fold"].values() if f == [i]) for i in range(d["k"])]
    assert by_events["k"] == 3 and sorted(per_fold(by_events)) == [7, 7, 8]            # 22 events
    assert sorted(per_fold(by_chips))[0] == 1                             # the 300-chip event alone in its fold
    for d in (by_events, by_chips):
        assert all(len(f) == 1 for f in d["event_fold"].values())
        assert d["event_fold"]["e01"] == d["event_fold"]["e02"] and d["event_group"]["e01"] == "c02"
        assert d["event_fold"]["e00"] == d["event_fold"]["e_twin"]
        assert sum(len(t) for t in d["test"]) == len(rows) and d["groups"] == 20
        for i in range(3):
            assert not {x["event"] for x in d["train"][i]} & {x["event"] for x in d["test"][i]}
    assert DS.design(None, links, 3, 0, 0, rows) == by_chips              # the default is the old behaviour
    with pytest.raises(ValueError, match="balance"):
        DS.design(None, links, 3, 0, 0, rows, balance="pixels")


def test_design_honours_and_validates_an_assignment():
    rows = _rows({f"c{i}": {f"e{i}": 2 + i} for i in range(6)})
    links = {"c4": "c5", "c5": "c5"}
    assign = {"c0": 2, "c1": 2, "c2": 0, "c3": 1, "c5": 1, "unused": 7}   # an extra group is ignored
    d = DS.design(None, links, 99, 0, 0, rows, assign=assign)
    assert d["k"] == 3 and {e: f[0] for e, f in d["event_fold"].items()} == {
        "e0": 2, "e1": 2, "e2": 0, "e3": 1, "e4": 1, "e5": 1}
    assert [len(t) for t in d["test"]] == [4, 5 + 6 + 7, 2 + 3]
    capped = DS.design(None, links, 99, 0, 3, rows, assign=assign)        # the cap applies to the scored chips only
    assert [len(t) for t in capped["test"]] == [3, 9, 5] and len(capped["train"][0]) == len(rows) - 4
    with pytest.raises(ValueError, match="misses 1 linked groups"):
        DS.design(None, links, 3, 0, 0, rows, assign={g: f for g, f in assign.items() if g != "c3"})
    with pytest.raises(ValueError, match="misses"):                       # c4 is not a group: its group is c5
        DS.design(None, links, 3, 0, 0, rows, assign={"c0": 0, "c1": 1, "c2": 2, "c3": 0, "c4": 1})
    with pytest.raises(ValueError, match="not 0..k-1"):
        DS.design(None, links, 3, 0, 0, rows, assign={**assign, "c2": 3})  # folds 1, 2, 3: fold 0 is missing
    with pytest.raises(ValueError, match="not 0..k-1"):
        DS.design(None, links, 3, 0, 0, rows, assign={**assign, "c2": 4, "c3": 0})    # a gap at 3


# ------------------------------------------------------------------------------------------- protocols
def test_folds_by_source():
    groups = {**{f"a{i}": ["A"] for i in range(12)}, **{f"b{i}": ["B", "B"] for i in range(5)},
              **{f"c{i}": ["C"] for i in range(8)}, "d0": ["D"] * 3, "e0": ["E"] * 2,
              "mixed": ["A", "B", "B"],                                   # a linked group: to its majority source
              "tie": ["A", "C"]}                                          # a tie: the first in sorted order
    got = PR.by_source(groups, max_folds=5, min_events=8)
    assert got["labels"] == ["A", "B", "C", PR.SHARED]                    # by events: A 12 + 2, B 10 + 3, C 8
    assert got["labels"][:3] == sorted(["A", "B", "C"], key=lambda s: -got["events"][s])
    assert got["events"] == {"A": 14, "B": 13, "C": 8, PR.SHARED: 5} and got["shared"] == ["D", "E"]
    fold = {name: i for i, name in enumerate(got["labels"])}
    assert all(got["assign"][f"a{i}"] == fold["A"] for i in range(12))
    assert all(got["assign"][f"c{i}"] == fold["C"] for i in range(8))
    assert got["assign"]["mixed"] == fold["B"] and got["assign"]["tie"] == fold["A"]
    assert got["assign"]["d0"] == got["assign"]["e0"] == fold[PR.SHARED] == 3
    assert got["events_of_another_source"] == 2                           # the A event of `mixed`, the C event of `tie`
    assert set(got["assign"]) == set(groups) and sorted(set(got["assign"].values())) == [0, 1, 2, 3]
    two = PR.by_source(groups, max_folds=2, min_events=8)                 # at most two own folds: C joins the others
    assert two["labels"] == ["A", "B", PR.SHARED] and two["events"][PR.SHARED] == 13 and two["shared"] == ["C", "D", "E"]
    low = PR.by_source(groups, max_folds=5, min_events=2)                 # every source large enough: no shared fold
    assert low["labels"] == ["A", "B", "C", "D", "E"] and low["shared"] == []
    with pytest.raises(DataProblem, match="at least three folds"):
        PR.by_source(groups, max_folds=5, min_events=14)                  # one source and the shared fold
    with pytest.raises(DataProblem):
        PR.by_source({"x": ["A"] * 20, "y": ["B"] * 20}, 5, 8)            # two sources, nothing to share
    with pytest.raises(DataProblem):
        PR.by_source(groups, max_folds=1, min_events=8)
    assert PR.majority(["b", "a", "b", "a"]) == "a" and PR.majority([]) == "" and PR.majority(["x", "y", "y"]) == "y"


def test_folds_by_time():
    rng = np.random.default_rng(0)
    start = date(2019, 1, 1).toordinal()
    days = {f"g{i:02d}": start + int(d) for i, d in enumerate(rng.permutation(40) * 20)}
    events = {g: 1 + i % 3 for i, g in enumerate(days)}
    days["undated_b"], days["undated_a"] = None, None
    events["undated_b"], events["undated_a"] = 4, 1
    got = PR.by_time(days, events, 4)
    assert got["undated_groups"] == ["undated_a", "undated_b"] and not set(got["undated_groups"]) & set(got["assign"])
    assert set(got["assign"]) == {g for g, d in days.items() if d is not None}         # a group is never split
    ordered = sorted(got["assign"], key=lambda g: days[g])
    blocks = [got["assign"][g] for g in ordered]
    assert blocks == sorted(blocks) and sorted(set(blocks)) == [0, 1, 2, 3]            # contiguous, in time order
    count = [sum(events[g] for g in ordered if got["assign"][g] == f) for f in range(4)]
    total = sum(count)
    assert total == sum(events[g] for g in ordered) and max(count) - min(count) <= max(events.values())
    assert list(got["events"].values()) == count and list(got["events"]) == got["labels"]
    for f, label in enumerate(got["labels"]):
        first, last = (date.fromisoformat(x) for x in label.split(" to "))
        mine = [days[g] for g in ordered if got["assign"][g] == f]
        assert (first.toordinal(), last.toordinal()) == (min(mine), max(mine))
    bounds = [tuple(date.fromisoformat(x) for x in label.split(" to ")) for label in got["labels"]]
    assert all(a[1] < b[0] for a, b in zip(bounds, bounds[1:]))                        # the last block is the latest
    assert PR.by_time(days, events, 4) == got                                          # deterministic


def test_folds_by_time_close_gaps_and_refuse_too_few():
    start = date(2020, 1, 1).toordinal()
    days = {"a": start, "b": start + 10, "huge": start + 20, "c": start + 30, "d": start + 40}
    events = {"a": 1, "b": 1, "huge": 10, "c": 3, "d": 3}                 # the huge group fills blocks 0 and 1
    got = PR.by_time(days, events, 4)
    assert sorted(set(got["assign"].values())) == [0, 1, 2]               # block numbers without a gap
    assert got["assign"]["a"] == got["assign"]["b"] == 0 and got["assign"]["huge"] == 0
    assert got["assign"]["c"] == 1 and got["assign"]["d"] == 2 and len(got["labels"]) == 3
    with pytest.raises(DataProblem, match="two events per fold"):
        PR.by_time({"a": start, "b": start + 1, "c": start + 2}, {"a": 2, "b": 2, "c": 3}, 4)     # 7 < 8 events
    with pytest.raises(DataProblem):
        PR.by_time(days, events, 2)                                        # inner views need three folds
    with pytest.raises(DataProblem, match="only 2 blocks"):
        PR.by_time({"x": start, "y": start + 5}, {"x": 30, "y": 30}, 3)
    with pytest.raises(DataProblem):
        PR.by_time({"x": None, "y": None}, {"x": 30, "y": 30}, 3)         # nothing dated
    same = PR.by_time({f"g{i}": start for i in range(9)}, {f"g{i}": 1 for i in range(9)}, 3)   # ties: by name
    assert [same["assign"][f"g{i}"] for i in range(9)] == [0, 0, 0, 1, 1, 1, 2, 2, 2]


def test_median_day():
    assert PR.median_day([date(2020, 1, 1), None, date(2020, 1, 3), date(2020, 1, 11)]) == date(2020, 1, 3).toordinal()
    assert PR.median_day([None, None]) is None and PR.median_day([]) is None
    assert PR.median_day([date(2020, 1, 1), date(2020, 1, 4)]) == date(2020, 1, 2).toordinal()    # rounded down


# ------------------------------------------------------------------------------------------- scopes and stages
def _r(**variants) -> R12:
    return R12(cfg={"r12": {"variants": variants, "folds": {"k": 5}, "hazards": {"folds": 3}}}, runs_root=None)


def test_variant_scopes_are_distinct_and_carry_what_changes():
    r = _r()
    assert r.variant_settings() == VARIANT_DEFAULTS and VARIANT_DEFAULTS["seeds"] == 3
    scopes = {}
    for hz, suffix in VARIANTS:
        sc, why = variant_scope(r, hz, suffix)
        assert sc is not None and why == "", (hz, suffix)
        scopes[(hz, suffix)] = sc
    assert [s.name for s in r.variants()] == [s.name for s in scopes.values()] and len(scopes) == 10
    assert [s.name for s in r.variants()[:2]] == ["flood", "fire"] == [s.name for s in r.scopes()]
    for attr in ("name", "base", "calib", "label"):                       # no two scopes share a folder or a name
        assert len({getattr(s, attr) for s in scopes.values()}) == len(scopes), attr
    for (hz, suffix), sc in scopes.items():
        assert (sc.base, sc.calib) == stage_names(hz, suffix) and sc.hazard == hz and sc.name == f"{hz}{suffix}"
        assert sc.corpus == (flood_scope(r) if hz == "flood" else fire_scope(r)).corpus
        assert sc.groups == ("groups" if hz == "flood" else "hazards")
    assert stage_names("flood", "") == ("base", "calib") and stage_names("fire", "") == ("fbase", "fcalib")
    assert stage_names("flood", "_s1") == ("base_s1", "calib_s1") and stage_names("fire", "_arch") == ("fbase_arch", "fcalib_arch")
    s1, s2 = scopes[("flood", "_s1")], scopes[("fire", "_s2")]
    assert (s1.variant, s1.seed, s1.k, s1.protocol, s1.arch) == ("seed", 1, 5, "groups", "")
    assert (s2.variant, s2.seed, s2.k, s2.protocol) == ("seed", 2, 3, "groups")
    arch = scopes[("flood", "_arch")]
    assert (arch.variant, arch.arch, arch.seed, arch.k, arch.protocol) == ("arch", "vit", 0, 5, "groups")
    src, tim = scopes[("flood", "_source")], scopes[("flood", "_time")]
    assert (src.variant, src.protocol, src.k, src.seed) == ("source", "source", 6, 0)   # five sources and the rest
    assert (tim.variant, tim.protocol, tim.k, tim.seed) == ("time", "time", 4, 0)
    assert scopes[("flood", "")].variant == "main" and scopes[("fire", "")].seed == 0
    assert ("fire", "_source") not in scopes and ("fire", "_time") not in scopes       # floods only


def test_disabled_variants_give_none_with_a_reason():
    r = _r(seeds=1, arch="", source=False, time=False)
    for hz, suffix, word in (("flood", "_s1", "seeds"), ("fire", "_s2", "seeds"), ("flood", "_arch", "arch"),
                             ("fire", "_arch", "arch"), ("flood", "_source", "source"), ("flood", "_time", "time")):
        sc, why = variant_scope(r, hz, suffix)
        assert sc is None and f"r12.variants.{word}" in why, (hz, suffix, why)
    assert [s.name for s in r.variants()] == ["flood", "fire"]
    two = _r(seeds=2)
    assert variant_scope(two, "flood", "_s1")[0].seed == 1 and variant_scope(two, "flood", "_s2")[0] is None
    assert "seed 2 is not trained" in variant_scope(two, "fire", "_s2")[1]
    assert [s.name for s in _r(seeds=2, arch="local", time=False).variants()] == [
        "flood", "fire", "flood_s1", "fire_s1", "flood_arch", "fire_arch", "flood_source"]
    with pytest.raises(ValueError, match="unknown settings"):
        _r(sources=True).variant_settings()
    with pytest.raises(ValueError):
        _r(nope=1).variants()


def test_the_engine_holds_every_scope_stage_in_order():
    assert len(SCOPE_STAGES) == 20 and len(set(SCOPE_STAGES)) == 20
    assert set(SCOPE_STAGES) == {n for hz, suffix in VARIANTS for n in stage_names(hz, suffix)}
    order = list(ENGINE.order)
    assert order == list(ORDER) and set(SCOPE_STAGES) <= set(order) and set(SCOPE_STAGES) <= set(STAGES)
    for hz, suffix in VARIANTS:
        b, c = stage_names(hz, suffix)
        assert order.index(b) < order.index(c) < order.index("tables") < order.index("intervals")
        assert NEEDS[c] == (b,) and NEEDS[b] == (("groups",) if hz == "flood" else ("hazards",))
        assert order.index(NEEDS[b][0]) < order.index(b)
    assert order.index("base") < order.index("base_s1") and order.index("fcalib") < order.index("scale")
    # the table of a variant scope is built when its calibration is there, and never required
    assert set(SOFT["tables"]) == {c for hz, suffix in VARIANTS if suffix for _, c in [stage_names(hz, suffix)]} | {"fcalib"}
    assert NEEDS["tables"] == ("calib",) and NEEDS["intervals"] == ("tables",)
    assert ENGINE.plan(["base_time", "intervals", "base"]) == ["base", "base_time", "intervals"]


def test_a_disabled_variant_stage_reports_skipped(tmp_path):
    r = run_context(tmp_path, "r12.variants.seeds=1")
    assert "flood_s1" not in [s.name for s in r.variants()]
    with pytest.raises(MissingInput, match="seeds is 1"):
        STAGES["base_s1"](r, tmp_path / "direct")
    results = ENGINE.run(r, only=["base_s1", "calib_s1", "fbase_s2"])
    assert results["base_s1"]["status"] == "skipped" and "r12.variants.seeds is 1" in results["base_s1"]["why"]
    assert results["fbase_s2"]["status"] == "skipped" and "seed 2 is not trained" in results["fbase_s2"]["why"]
    assert results["calib_s1"]["status"] == "skipped" and "base_s1" in results["calib_s1"]["why"]
    assert not (r.stage_dir("base_s1") / "DONE").exists() and not (r.stage_dir("base_s1") / "design.json").exists()


# ------------------------------------------------------------------------------------------- the base stage's helpers
def _chip_rows():
    rows, index = [], {}
    spec = [("e1", "c1", ["s2", "s2", "s1"], [date(2020, 1, 1), date(2020, 1, 3), None]),
            ("e2", "c2", ["s1", "s1"], [date(2021, 5, 5), date(2021, 5, 9)]),
            ("e3", "c3", ["s3"], [None]),
            ("e12", "c3", ["s3", "s1"], [date(2019, 7, 1), date(2019, 7, 2)])]
    for event, cluster, datasets, days in spec:
        for i, (ds, day) in enumerate(zip(datasets, days)):
            cid = f"{event}_{i}"
            rows.append({"chip_id": cid, "event": event, "cluster": cluster, "dataset": ds})
            index[cid] = {"chip_id": cid, "day": day}
    return rows, index


def test_tags_are_read_from_the_chips_or_derived_on_a_synthetic_world():
    rows, index = _chip_rows()
    r = R12(cfg={"r12": {}}, runs_root=None)
    source, day = B.tags(r, rows, index)
    assert source == {"e1": "s2", "e2": "s1", "e3": "s3", "e12": "s1"}    # the commonest; a tie: sorted order
    assert day == {"e1": date(2020, 1, 2).toordinal(), "e2": date(2021, 5, 7).toordinal(), "e3": None,
                   "e12": date(2019, 7, 1).toordinal()}
    off = R12(cfg={"r12": {"variants": {"synthetic_tags": True}}}, runs_root=None)       # not synthetic: no effect
    assert B.tags(off, rows, index) == (source, day)
    syn = R12(cfg={"r12": {"variants": {"synthetic_tags": True}}}, runs_root=None, synthetic=True)
    source, day = B.tags(syn, rows, index)
    assert source == {"e1": "source_1", "e2": "source_2", "e3": "source_0", "e12": "source_0"}
    assert day == {"e1": 730030, "e2": 730060, "e3": 730090, "e12": 730360}
    plain = R12(cfg={"r12": {}}, runs_root=None, synthetic=True)          # synthetic without the switch: the chips
    assert B.tags(plain, rows, index)[0]["e1"] == "s2"
    assert B.event_number("syn_dev_e07") == 7 and B.event_number("none") == 0
    assert B.group_of({"cluster": "c1"}, {"c1": "g9"}) == "g9" and B.group_of({"cluster": 5}, {}) == "5"


def test_protocol_of_a_scope():
    rows, index = _chip_rows()
    rows += [{"chip_id": f"x{i}_{j}", "event": f"x{i}", "cluster": f"k{i}",
              "dataset": "s1" if i < 6 else "s2" if i < 10 else "s4"}
             for i in range(12) for j in range(2)]
    index.update({f"x{i}_{j}": {"day": date(2018, 1, 1 + i)} for i in range(12) for j in range(2)})
    groups = {"c1": "c1", "c2": "c1"}                                     # e1 and e2 are linked
    r = R12(cfg={"r12": {"variants": {"source_max_folds": 2, "source_min_events": 4, "time_folds": 3}}}, runs_root=None)
    plain = B.protocol(r, Scope(), rows, groups, index)
    assert plain["name"] == "groups" and "assign" not in plain and plain["event_source"]["x7"] == "s2"
    assert plain["event_day"]["e3"] is None
    src = B.protocol(r, variant_scope(r, "flood", "_source")[0], rows, groups, index)
    assert src["labels"] == ["s1", "s2", PR.SHARED] and src["events"] == {"s1": 10, "s2": 4, PR.SHARED: 2}
    assert src["assign"]["c1"] == 0 and src["assign"]["c3"] == 0 and src["assign"]["k9"] == 1 and src["assign"]["k11"] == 2
    assert src["events_of_another_source"] == 2 and "drop" not in src      # e1 (s2) and e3 (s3) sit in s1 groups
    tim = B.protocol(r, variant_scope(r, "flood", "_time")[0], rows, groups, index)
    assert tim["drop"] == set() and len(tim["labels"]) == 3
    assert tim["assign"]["c3"] == 2 and tim["assign"]["c1"] == 2           # the latest groups: the last block
    assert tim["assign"]["k0"] == 0 and sum(tim["events"].values()) == 16
    index["e12_0"]["day"] = index["e12_1"]["day"] = None                  # the group c3 has no dated chip left
    tim = B.protocol(r, variant_scope(r, "flood", "_time")[0], rows, groups, index)
    assert tim["drop"] == {"c3"} and "c3" not in tim["assign"] and sum(tim["events"].values()) == 14
    with pytest.raises(DataProblem, match="unknown fold protocol"):
        B.protocol(r, Scope(protocol="space"), rows, groups, index)


def test_the_training_seed_of_a_scope_is_the_round_seed_plus_the_scope_seed(tmp_path, monkeypatch):
    r = run_context(tmp_path, "r12.seed=10")
    seen = []

    class Data:
        def __init__(self, cs, rows, channels, target, crop=None, train=False, seed=None):
            seen.append(("data", seed))

    monkeypatch.setattr(B.archs, "build", lambda arch, channels, classes, local: ("net", {"arch": arch}))
    monkeypatch.setattr(B.LD, "ChipDataset", Data)
    monkeypatch.setattr(B, "set_stamp", lambda cs: "stamp")
    monkeypatch.setattr(B.T, "fit", lambda net, ds, val, rec, out, **kw: seen.append(("fit", rec.seed)) or {})
    for sc in (variant_scope(r, "flood", ""), variant_scope(r, "flood", "_s1"), variant_scope(r, "fire", "_s1"),
               variant_scope(r, "flood", "_arch"), variant_scope(r, "flood", "_time")):
        B._train(r, None, [], ["c"], "unet_r18", tmp_path / "model", sc[0])
    assert [s for what, s in seen if what == "fit"] == [10, 11, 11, 10, 10]
    assert [s for what, s in seen if what == "data"] == [10, 11, 11, 10, 10]          # sampling and augmentation too


# ------------------------------------------------------------------------------------------- the stages, end to end
def events_rows(out):
    from obsflood.io import read_csv
    return read_csv(out / "events.csv")


def test_scope_stages_tables_and_intervals_run_on_the_synthetic_world(tmp_path):
    import torch
    from obsflood.io import read_csv, read_json
    torch.set_num_threads(1)
    r = run_context(tmp_path, "r12.bootstrap=100", "learn.recipe.epochs=1")
    enabled = r.variants()
    assert [s.name for s in enabled] == ["flood", "fire", "flood_s1", "fire_s1", "flood_arch", "fire_arch",
                                         "flood_source", "flood_time"]
    results = ENGINE.run(r, only=list(SCOPE_STAGES) + ["tables", "intervals"])
    on = {n for s in enabled for n in (s.base, s.calib)}
    for stage in SCOPE_STAGES:
        res = results[stage]
        if stage in on:
            assert res["status"] == "done" and (r.stage_dir(stage) / "DONE").is_file(), (stage, res.get("why"))
        else:
            assert res["status"] == "skipped", (stage, res)
    assert {n for n in SCOPE_STAGES if n not in on} == {"base_s2", "calib_s2", "fbase_s2", "fcalib_s2"}

    # ---- the designs: one set of folds per hazard whatever the seed and the architecture
    design = {s.name: read_json(r.stage_dir(s.base) / "design.json") for s in enabled}
    folds_of = lambda name: {e: v["fold"] for e, v in design[name]["events"].items() if v["fold"] >= 0}
    assert folds_of("flood") == folds_of("flood_s1") == folds_of("flood_arch")
    assert folds_of("fire") == folds_of("fire_s1") == folds_of("fire_arch")
    assert [design[n]["seed"] for n in ("flood", "flood_s1", "fire_s1", "flood_arch", "flood_time")] == [0, 1, 1, 0, 0]
    assert design["flood_arch"]["arch"] == "local" != design["flood"]["arch"] == design["flood_s1"]["arch"]
    assert design["flood"]["tta"] and design["fire"]["tta"] and not design["flood_s1"]["tta"]
    per_fold = np.bincount(list(folds_of("flood").values()))
    assert per_fold.max() - per_fold.min() <= 1                           # balanced by events
    assert any(v["fold"] < 0 for v in design["flood"]["events"].values())  # reference events, primary scope only
    assert all(v["fold"] >= 0 for v in design["flood_s1"]["events"].values())

    # ---- every enabled scope has a table
    assert results["tables"]["status"] == "done" and set(results["tables"]["scopes"]) == {s.name for s in enabled}
    assert not results["tables"]["failed"] and not results["tables"]["not_ready"]
    assert [s.name for s in TB.available(r)] == [s.name for s in enabled]
    tabs = {s.name: TB.Table.load(r.stage_dir("tables") / s.name) for s in enabled}
    for s in enabled:
        t = tabs[s.name]
        assert (t.scope, t.hazard, t.variant, t.protocol, t.k) == (s.name, s.hazard, s.variant, s.protocol, 3)
        c = t.corpus
        assert c.sum() == results["tables"]["scopes"][s.name]["events"] and (t.pixels > 0).all()
        assert np.isfinite(t.pred[c]).all() and (t.pred[c] >= 0).all() and (t.true <= t.pixels).all()
        assert np.isnan(t.pred[~c, 1:]).all() and np.isfinite(t.pred[~c, 0]).all()
        assert np.allclose(t.members[:, 0], t.pred[:, 0])                 # the first member is the target reading
        assert np.isfinite(t.members[c]).all() and (t.views_sd[c] > 0).all()
        assert t.chip_ptr[-1] == t.chip_n.size == t.chip_sp.shape[1] and t.chip_sp.shape[0] == 3
        for i in np.flatnonzero(c):                                      # chips add up to the event, in each reading
            a, b = t.chip_ptr[i], t.chip_ptr[i + 1]
            assert t.chip_n[a:b].sum() == t.pixels[i] and t.chip_n1[a:b].sum() == t.true[i]
            assert np.allclose(t.chip_sp[:, a:b].sum(1), t.pred[i])
        assert {n: int(f) for n, f in zip(t.names, t.fold) if f >= 0} == {
            e: f for e, f in folds_of(s.name).items() if e in t.names}
    main = tabs["flood"]
    assert (~main.corpus).sum() > 0 and tabs["flood_s1"].corpus.all()
    cm = main.corpus
    assert np.isfinite(main.flips[cm]).all() and np.isnan(tabs["flood_s1"].flips).all()
    # the first flip member is the outer model as it is: its area is the predicted area up to the binning
    assert np.abs(main.flips[cm, 0] - main.pred[cm, 0]).max() <= 0.01 * main.pixels[cm].max()
    assert np.abs(main.flips[cm, 1:] - main.pred[cm, :1]).max() > 1.0     # the other members are other maps

    # ---- folds by time: date ranges in increasing order, and every event inside the range of its block
    tt = tabs["flood_time"]
    spans = [tuple(date.fromisoformat(x).toordinal() for x in label.split(" to ")) for label in tt.fold_labels]
    assert len(spans) == 3 and all(a <= b for a, b in spans) and all(x[1] < y[0] for x, y in zip(spans, spans[1:]))
    assert np.isfinite(tt.day).all()
    for d, f in zip(tt.day, tt.fold):
        assert spans[f][0] <= d <= spans[f][1]
    assert design["flood_time"]["fold_labels"] == tt.fold_labels and results["base_time"]["fold_labels"] == tt.fold_labels
    # ---- folds by source: the fold of an event is the fold of its label source
    ts = tabs["flood_source"]
    assert sorted(ts.fold_labels) == ["source_0", "source_1", "source_2"]
    assert all(ts.fold_labels[f] == src for f, src in zip(ts.fold, ts.source))
    assert tabs["flood"].fold_labels == [] and tabs["flood_arch"].fold_labels == []

    # ---- intervals
    res = results["intervals"]
    assert set(res["checks"]) == {"M1", "M2", "M3", "M4", "M5"} and res["scopes"] == sorted(s.name for s in enabled)
    assert all(v["verdict"].startswith("indicative_") and v["why"] for v in res["checks"].values())
    assert res["checks"]["M5"]["verdict"] == "indicative_reported" and res["variants"] == ["arch", "source", "time"]
    assert res["checks"]["M4"]["verdict"] in ("indicative_pass", "indicative_fail")    # two seeds: determined
    assert res["selected"] in IV.CANDIDATES and not res["failed"] and not res["not_ready"] and res["stamp"]
    out = r.stage_dir("intervals")
    for name in ("events.csv", "ladder.csv", "selection.json", "shift.csv", "summary.csv", "conditional.csv",
                 "ablation.csv", "seeds.csv", "starts.csv", "ladder_coverage.png", "coverage_by_level.png"):
        assert (out / name).is_file() and (out / name).stat().st_size > 0, name
    for png in out.glob("*.png"):                                         # no figure without its numbers
        assert png.with_suffix(".csv").is_file() and png.with_suffix(".pdf").is_file(), png
    starts = read_csv(out / "starts.csv")                                 # per scope and fold, with the two medians
    assert len(starts) == 3 * len(enabled) and all(
        np.isfinite(float(x["median score, calibration readings"])) and np.isfinite(float(x["median score, tested events"]))
        for x in starts)
    assert all(x["unbounded"] in ("True", "False") for x in events_rows(out))
    for x in read_csv(out / "summary.csv"):
        assert int(x["no_interval"]) >= 0 and 0 <= int(x["unbounded"]) <= int(x["events"])
    sel = read_json(out / "selection.json")
    assert sel["selected"] == res["selected"] and sel["gate"] == IV.GATE and sel["level"] == res["level"] == 0.8
    events = read_csv(out / "events.csv")
    assert {x["scope"] for x in events} == {s.name for s in enabled}
    primary = [x for x in events if x["scope"] == "flood"]
    assert set(IV.LADDER) <= {x["method"] for x in primary}               # the whole ladder, the seed ensemble too
    assert {x["method"] for x in events if x["scope"] == "flood_time"} == {
        IV.SYM, IV.TWO, IV.T, IV.TM, IV.LOC, IV.AD, IV.PIX, IV.VIEWS}
    t_rows = [x for x in primary if x["method"] == IV.T and x["set"] == "corpus"]
    assert len(t_rows) == int(cm.sum()) and all(float(x["lo"]) <= float(x["hi"]) for x in t_rows)
    assert res["means"]["flood"][IV.T]["seeds"] == 2
    assert res["means"]["flood"][IV.T]["per_seed"][0]["coverage"] == pytest.approx(
        np.mean([x["covered"] == "True" for x in t_rows]))
    assert {x["set"] for x in primary} == {"corpus", "reference"}
    ladder = read_csv(out / "ladder.csv")
    assert {x["hazard"] for x in ladder} == {"flood", "fire"} and {x["method"] for x in ladder} == set(IV.LADDER)
    shift = read_csv(out / "shift.csv")
    assert {x["scope"] for x in shift} == {"flood_arch", "fire_arch", "flood_source", "flood_time"}
    assert {x["method"] for x in shift} == {IV.SYM, IV.T, IV.TM, IV.AD}
    forward = [x for x in shift if x["group"].startswith("forward test")]
    assert len(forward) == 4 and all(x["scope"] == "flood_time" and int(x["events"]) == int((tt.fold == 2).sum())
                                     for x in forward)
    own = [x for x in shift if x["group"].startswith("events of a label source held wholly in their fold")]
    assert len(own) == 4 and all(x["scope"] == "flood_source" and int(x["events"]) == int(ts.corpus.sum()) for x in own)
    blocks = [x["group"] for x in shift if x["scope"] == "flood_time" and x["method"] == IV.T and x["group"].startswith("fold ")]
    assert blocks == [f"fold {f}: {label}" for f, label in enumerate(tt.fold_labels)]

    # ---- a second call reuses everything
    again = ENGINE.run(r, only=["base_time", "tables", "intervals"])
    assert again["intervals"]["stamp"] == res["stamp"] and again["tables"]["stamp"] == results["tables"]["stamp"]
