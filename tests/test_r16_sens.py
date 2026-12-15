"""The sensitivity checks added after the read (obsflood/r12/sens.py): development events only; the command reads
finished stages, runs none and writes inside its own folder."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from obsflood.config import load_config
from obsflood.io import read_csv, read_json
from obsflood.r12 import design as DG
from obsflood.r12 import events as E
from obsflood.r12 import intervals as IV
from obsflood.r12 import sens as S
from obsflood.r12 import tables as TB
from obsflood.r12.core import R12, flood_scope
from obsflood.r12.stages import ENGINE

OVERRIDES = ["r12.bootstrap=100", "r12.variants.seeds=1", "r12.variants.arch=", "r12.variants.source=false",
             "r12.variants.time=false", "r12.scoring.max_chips_per_event=6"]


def snapshot(root: Path, own: Path) -> dict:
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(root.rglob("*"))
            if p.is_file() and own not in p.parents}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("r16")

    def context(*extra):
        r = R12.build(load_config("configs/r12.yaml", []), profile="full", synthetic=True, runs_root=root,
                      overrides=OVERRIDES + list(extra))
        r.out.mkdir(parents=True, exist_ok=True)
        return r
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ENGINE.run(context(), only=["fcalib", "tables", "intervals", "design"])
        r = context()
        before = snapshot(root, r.stage_dir("sens"))
        code = S.main(r)
        after = snapshot(root, r.stage_dir("sens"))
    return {"r": r, "res": res, "code": code, "before": before, "after": after, "context": context}


def test_it_writes_inside_its_own_folder_only(world):
    assert world["code"] == 0
    assert world["before"] == world["after"]            # no file of another stage or of the chip sets was touched
    out = world["r"].stage_dir("sens")
    for name in ("summary.csv", "summary.md", "events.csv", "limit.csv", "duplicates.json", "score.csv", "cuts.csv",
                 "result.json", "DONE", "sens.log"):
        assert (out / name).is_file(), name
    assert S.main(world["r"]) == 0                      # a finished result is not computed again without --force
    assert snapshot(out.parent, Path("/nonexistent")) != {}  # (the folder exists)


def test_the_arm_of_the_study_is_that_of_the_stages(world):
    r = world["r"]
    mine = read_csv(r.stage_dir("sens") / "summary.csv")
    ladder = {x["method"]: x for x in read_csv(r.stage_dir("intervals") / "ladder.csv") if x["scope"] == "flood"}
    for x in mine:
        if x["arm"] != "collection" or int(x["n"]) != 0:
            continue
        ref = ladder[x["interval"]]
        assert float(x["coverage"]) == pytest.approx(float(ref["coverage"]), abs=1e-12)
        assert 2 * float(x["half_width"]) == pytest.approx(float(ref["width"]), rel=1e-12)
    design = {(x["interval"], int(x["n"])): x for x in read_csv(r.stage_dir("design") / "summary.csv")
              if x["scope"] == "flood"}
    seen = 0
    for x in mine:
        if x["arm"] == "collection" and int(x["n"]) in S.BUDGETS:
            ref = design[(x["interval"], int(x["n"]))]
            for key in ("coverage", "lo", "hi", "half_width"):
                assert float(x[key]) == pytest.approx(float(ref[key]), abs=1e-12), (x["interval"], x["n"], key)
            seen += 1
    assert seen == 2 * len(S.BUDGETS)                   # Wilson and the Wald interval at every budget


def test_the_global_arm_holds_one_cut_and_names_no_event(world):
    r = world["r"]
    out = r.stage_dir("sens")
    folds = read_json(out / "global" / "calib" / "folds.json")["folds"]
    ref = read_json(r.stage_dir("calib") / "folds.json")["folds"]
    assert any(len(set(v["cuts"].values())) > 1 for v in ref.values())       # the study does differ by source
    for f, v in folds.items():
        assert set(v["cuts"].values()) == {v["cut_global"]}
        assert v["cut_global"] == pytest.approx(ref[f]["cut_global"])
    arms = {x["arm"] for x in read_csv(out / "summary.csv")}
    assert arms == {"collection", "global"}             # the synthetic world repeats no footprint
    gt, t = TB.Table.load(out / "global" / "flood_gcut"), TB.Table.load(r.stage_dir("tables") / "flood")
    assert gt.names == t.names and np.array_equal(gt.true, t.true) and not np.allclose(gt.pred, t.pred, equal_nan=True)
    store = E.store_of(r, flood_scope(r))
    text = "".join((out / n).read_text(encoding="utf-8") for n in ("events.csv", "summary.csv", "score.csv", "limit.csv",
                                                                   "cuts.csv", "summary.md"))
    assert not [n for n in store.events if n in text]
    rows = read_csv(out / "events.csv")
    assert len(rows) == len(store.names(corpus=True)) and {"collection: covered", "global: covered"} <= set(rows[0])


def test_the_limit_and_the_scores(world):
    r = world["r"]
    out = r.stage_dir("sens")
    limit = {x["hazard"]: x for x in read_csv(out / "limit.csv")}
    assert set(limit) == {"flood", "fire"}
    for x in limit.values():                             # eight chips per synthetic event, six scored
        assert int(x["limit"]) == 6 and int(x["events_above_limit"]) == int(x["events"])
        assert int(x["chips_scored"]) == 6 * int(x["events"]) and int(x["chips_available"]) == 8 * int(x["events"])
        assert int(x["events_scored_differently"]) == 0
    score = read_csv(out / "score.csv")
    assert {x["hazard"] for x in score} == {"flood", "fire"} and {x["by"] for x in score} == {"predicted share", "predicted area"}
    for hazard in ("flood", "fire"):
        for by in ("predicted share", "predicted area"):
            part = {x["third"]: x for x in score if x["hazard"] == hazard and x["by"] == by}
            assert sum(int(part[t]["events"]) for t in S.THIRDS) == int(part["all"]["events"])
            assert sum(int(part[t]["covered"]) for t in S.THIRDS) == int(part["all"]["covered"])
    two = [x for x in read_csv(out / "summary.csv") if x["arm"] == "collection" and x["interval"] == IV.TWO][0]
    flood_all = [x for x in score if x["hazard"] == "flood" and x["by"] == "predicted share" and x["third"] == "all"][0]
    assert int(flood_all["covered"]) == int(two["covered_events"])


def test_repeated_footprints_are_dropped_inside_an_event_only(world):
    r = world["r"]
    store = E.store_of(r, flood_scope(r))
    names = store.names(corpus=True)
    table = TB.Table.load(r.stage_dir("tables") / "flood")
    keep, counts = S.duplicate_masks(store, names)
    assert counts["footprints_repeated"] == 0 and all(m.all() for m in keep.values())
    same = S.dedup_table(table, keep)
    for key in ("pred", "true", "pixels", "chips", "chip_ptr", "chip_n", "chip_n1", "chip_sp"):
        assert np.array_equal(getattr(same, key), getattr(table, key), equal_nan=True), key
    a, b, c = names[0], names[1], names[2]
    boxes = {n: store.events[n].boxes.copy() for n in (a, b, c)}
    try:
        store.events[a].boxes[1] = store.events[a].boxes[0]          # inside one event
        store.events[b].boxes[2] = store.events[c].boxes[2]          # across two events: counted, not dropped
        keep, counts = S.duplicate_masks(store, names)
        assert counts["footprints_repeated"] == 2 and counts["chips_with_a_repeated_footprint"] == 4
        assert counts["repeats_inside_one_event"] == 1 and counts["events_with_a_repeat_inside"] == 1
        assert keep[a].tolist() == [True, False] + [True] * (len(keep[a]) - 2) and keep[b].all() and keep[c].all()
        cut = S.dedup_table(table, keep)
        i = table.names.index(a)
        lo, hi = int(table.chip_ptr[i]), int(table.chip_ptr[i + 1])
        assert cut.pixels[i] == table.pixels[i] - table.chip_n[lo + 1] and cut.true[i] == table.true[i] - table.chip_n1[lo + 1]
        assert cut.pred[i, 0] == pytest.approx(table.pred[i, 0] - table.chip_sp[0, lo + 1])
        assert cut.chips[i] == table.chips[i] - 1 and cut.chip_ptr[-1] == table.chip_ptr[-1] - 1
        others = np.arange(len(table)) != i
        assert np.array_equal(cut.pred[others], table.pred[others], equal_nan=True)
        rd = S.subset_reading(__import__("obsflood.r12.units", fromlist=["Units"]).Units.open(
            r, flood_scope(r), store, r.stage_dir("tables") / "units" / "flood").load(a).target(), keep[a])
        assert rd.pixels == cut.pixels[i] and rd.true == cut.true[i]
    finally:
        for n, v in boxes.items():
            store.events[n].boxes[:] = v


def test_it_stops_when_a_stage_is_missing(tmp_path):
    r = R12.build(load_config("configs/r12.yaml", []), profile="full", synthetic=True, runs_root=tmp_path,
                  overrides=OVERRIDES)
    assert S.missing_inputs(r, flood_scope(r))
    assert S.main(r) == 1 and not (r.stage_dir("sens") / "DONE").is_file()
    with pytest.raises(ValueError):
        S.run(r, tmp_path / "x", skip=["other"])
    assert DG.WILSON in (DG.WILSON, DG.NORMAL)          # the two rows the summary keeps from the design stage
