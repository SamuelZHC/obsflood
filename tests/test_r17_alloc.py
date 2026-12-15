"""Two more checks added after the read (obsflood/r12/alloc.py): the allocation of the reference points and the
probability mass of the map by reference label. Development events only; the command reads finished stages, runs none
and writes inside its own folder."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from obsflood.config import load_config
from obsflood.io import read_csv, read_json
from obsflood.r12 import alloc as AL
from obsflood.r12 import design as DG
from obsflood.r12.core import R12
from obsflood.r12.stages import ENGINE

OVERRIDES = ["r12.bootstrap=100", "r12.variants.seeds=1", "r12.variants.arch=", "r12.variants.source=false",
             "r12.variants.time=false", "r12.scoring.max_chips_per_event=6"]


def snapshot(root: Path, own: Path) -> dict:
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(root.rglob("*"))
            if p.is_file() and own not in p.parents}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("r17")
    r = R12.build(load_config("configs/r12.yaml", []), profile="full", synthetic=True, runs_root=root, overrides=OVERRIDES)
    r.out.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ENGINE.run(r, only=["fcalib", "tables", "intervals", "design"])
        before = snapshot(root, r.stage_dir("alloc"))
        code = AL.main(r)
        after = snapshot(root, r.stage_dir("alloc"))
    return {"r": r, "code": code, "before": before, "after": after}


def test_it_writes_inside_its_own_folder_only(world):
    assert world["code"] == 0
    assert world["before"] == world["after"]            # no file of a stage or of the chip sets was touched
    out = world["r"].stage_dir("alloc")
    for name in ("allocation.csv", "allocation_events.csv", "mass.csv", "mass_events.csv", "summary.md", "result.json",
                 "DONE", "alloc.log"):
        assert (out / name).is_file(), name
    assert AL.main(world["r"]) == 0                     # a finished result is not computed again without --force
    assert "event" not in read_csv(out / "mass_events.csv")[0]      # no name of an event leaves the folder
    assert "event" not in read_csv(out / "allocation_events.csv")[0]


def test_the_equal_arm_is_that_of_the_stage_design(world):
    r = world["r"]
    mine = read_csv(r.stage_dir("alloc") / "allocation.csv")
    design = {(x["hazard"], x["interval"], int(x["n"])): x for x in read_csv(r.stage_dir("design") / "summary.csv")
              if x["scope"] in ("flood", "fire")}
    seen = 0
    for x in mine:
        if x["allocation"] != AL.EQUAL:
            continue
        ref = design[(x["hazard"], x["interval"], int(x["n"]))]
        for key in ("coverage", "lo", "hi", "half_width"):
            assert float(x[key]) == pytest.approx(float(ref[key]), abs=1e-12), (x["hazard"], x["interval"], x["n"], key)
        assert float(x["median half-width relative to equal"]) == pytest.approx(1.0)
        seen += 1
    hazards = {x["hazard"] for x in mine}
    assert seen == 2 * len(AL.BUDGETS) * len(hazards)   # Wilson and the Wald interval at every budget, per hazard
    assert {x["allocation"] for x in mine} == {a for a, _ in AL.ALLOCATIONS}
    assert {x["interval"] for x in mine} == {DG.WILSON, DG.NORMAL}


def test_the_points_of_an_allocation():
    for sizes in ((1000, 9000), (3, 9000), (0, 500), (500, 0), (9000, 1), (40, 30)):
        for n in (25, 50, 100):
            for _, share in AL.ALLOCATIONS:
                a, b = AL.take_for(n, sizes, share)
                assert a + b == min(n, sum(sizes)) and 0 <= a <= sizes[0] and 0 <= b <= sizes[1], (sizes, n, share, a, b)
                if sizes[0] >= AL.MIN_POINTS and sizes[1] >= AL.MIN_POINTS and n >= 2 * AL.MIN_POINTS:
                    assert a >= AL.MIN_POINTS and b >= AL.MIN_POINTS, (sizes, n, share, a, b)
    assert AL.take_for(100, (1000, 9000), 0.30) == (30, 70)
    assert AL.take_for(100, (1000, 9000), None) == (10, 90)          # proportional
    assert AL.take_for(100, (10, 99990), None) == (2, 98)            # the minimum of the small stratum
    assert AL.take_for(50, (4, 99996), 0.5) == (4, 46)               # a stratum smaller than its share is taken whole


def test_the_mass_adds_up_to_the_predicted_area(world):
    out = world["r"].stage_dir("alloc")
    rows = read_csv(out / "mass_events.csv")
    assert rows
    for x in rows:
        n, a = float(x["pixels"]), float(x["true"])
        parts = (float(x["hit"]) * a if a > 0 else 0.0) + (float(x["phi"]) * (n - a) if n > a else 0.0)
        assert parts == pytest.approx(float(x["pred_binned"]), rel=1e-9, abs=1e-6)
        assert 0.0 <= float(x["background_part"]) <= 1.0
        assert float(x["pred_binned"]) == pytest.approx(float(x["pred"]), rel=0.05, abs=5.0)   # bin centres against exact
    table = read_csv(out / "mass.csv")
    whole = [x for x in table if x["third of the predicted share"] == "all"]
    assert {x["hazard"] for x in whole} == {x["hazard"] for x in rows}
    for x in whole:
        assert int(x["events"]) == sum(1 for y in rows if y["hazard"] == x["hazard"])
        assert int(x["missed below"]) + int(x["missed above"]) == sum(
            1 for y in rows if y["hazard"] == x["hazard"] and not int(y["covered"]))
    res = read_json(out / "result.json")
    assert res["status"] == "done" and res["parts"] == list(AL.PARTS)
