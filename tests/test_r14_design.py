"""Stage `design` (check R7 of docs/dev/R14_SPEC.md): the stratified Wilson interval against hand computations and a
brute-force root, its behaviour on a fabricated rare class, the table assembly and one synthetic run of the stage."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy import stats as st

from obsflood.io import write_csv, write_json
from obsflood.r12 import assisted as A
from obsflood.r12 import calib as CB
from obsflood.r12 import decide as D
from obsflood.r12 import design as DG
from obsflood.r12 import events as E
from obsflood.r12 import units as U

LEVEL = 0.9
Z = float(st.norm.ppf(0.95))


@pytest.fixture(autouse=True)
def _no_numpy_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _wilson(k: float, n: float, z: float) -> tuple[float, float]:
    """The ordinary Wilson interval, written out."""
    p = k / n
    centre, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


def test_one_stratum_is_the_ordinary_wilson_interval():
    for k, n in ((0, 12), (1, 12), (5, 12), (12, 12), (3, 50), (1, 1), (0, 1)):
        est, lo, hi = DG.stratified_wilson([np.array([k])], [n], [10_000], LEVEL)
        want = _wilson(k, n, Z)
        assert est[0] == pytest.approx(k / n)
        assert lo[0] == pytest.approx(max(want[0], 0.0), abs=1e-10) and hi[0] == pytest.approx(min(want[1], 1.0), abs=1e-10)
    # by hand: 2 hazard points of 10 at 90 %: z = 1.6449, centre 0.33528, half 0.24817, scale 1.27055
    est, lo, hi = DG.stratified_wilson([np.array([2])], [10], [5000], LEVEL)
    assert (round(float(lo[0]), 4), round(float(hi[0]), 4)) == (0.0686, 0.4592)
    # an empty second stratum changes nothing; a second stratum taken whole is known and shifts and scales the first
    assert np.allclose(DG.stratified_wilson([np.array([2]), np.array([0])], [10, 0], [5000, 0], LEVEL), (est, lo, hi))
    e2, l2, h2 = DG.stratified_wilson([np.array([2]), np.array([3])], [10, 4], [96, 4], LEVEL)
    assert np.allclose([e2, l2, h2], [0.96 * est + 0.03, 0.96 * lo + 0.03, 0.96 * hi + 0.03])


def _brute(k, n, sizes, z, side):
    """The bound from a dense scan of the score equation phat - L(g) = z sqrt(sum W^2 L_h (1 - L_h) / n_h) in g."""
    w = np.array(sizes, float) / sum(sizes)
    p, n = np.array(k, float) / np.array(n, float), np.array(n, float)
    g = np.linspace(z / math.sqrt(2) * 0.999, z, 100_001)[:, None]
    half = g * np.sqrt(p * (1 - p) / n + g ** 2 / (4 * n ** 2))
    limit = np.clip((p + g ** 2 / (2 * n) + (half if side else -half)) / (1 + g ** 2 / n), 0, 1)
    bound = limit @ w
    gap = np.abs(bound - p @ w) - z * np.sqrt((w ** 2 * limit * (1 - limit) / n).sum(1))
    return float(bound[int(np.argmin(np.abs(gap)))]), float(np.abs(gap).min())


@pytest.mark.parametrize("k,n,sizes", [((3, 1), (12, 13), (400, 9600)), ((0, 0), (12, 13), (400, 9600)),
                                       ((12, 0), (12, 13), (400, 9600)), ((6, 2), (50, 50), (5000, 5000)),
                                       ((1, 0), (1, 24), (30, 3000)), ((0, 5), (100, 100), (20_000, 300))])
def test_two_strata_solve_the_score_equation(k, n, sizes):
    est, lo, hi = DG.stratified_wilson([np.array([v]) for v in k], n, sizes, LEVEL)
    w = np.array(sizes) / sum(sizes)
    assert est[0] == pytest.approx(float(w @ (np.array(k) / np.array(n))))
    assert 0.0 <= lo[0] <= est[0] <= hi[0] <= 1.0
    for side, got in ((0, lo[0]), (1, hi[0])):
        want, gap = _brute(k, n, sizes, Z, side)
        assert gap < 1e-5 and got == pytest.approx(want, abs=1e-5), (side, got, want)
    # the stratified interval is no wider than the weighted sum of the two Wilson intervals at z, no narrower than at z / sqrt(2)
    outer = [sum(wi * _wilson(ki, ni, Z)[s] for wi, ki, ni in zip(w, k, n)) for s in (0, 1)]
    inner = [sum(wi * _wilson(ki, ni, Z / math.sqrt(2))[s] for wi, ki, ni in zip(w, k, n)) for s in (0, 1)]
    assert max(outer[0], 0) - 1e-9 <= lo[0] <= max(inner[0], 0) + 1e-9 and inner[1] - 1e-9 <= hi[0] <= outer[1] + 1e-9


def test_bounds_stay_in_the_unit_interval_and_no_hazard_point_still_gives_a_width():
    rng = np.random.default_rng(0)
    n = (12, 13)
    hits = [rng.integers(0, n[0] + 1, 2000), rng.integers(0, n[1] + 1, 2000)]
    for fpc in (False, True):
        est, lo, hi = DG.stratified_wilson(hits, n, (300, 9700), LEVEL, fpc=fpc)
        assert (lo >= 0).all() and (hi <= 1).all() and (lo <= est + 1e-12).all() and (est <= hi + 1e-12).all()
        assert (hi - lo > 0).all()
    zero = [np.zeros(3), np.zeros(3)]                                   # every sampled label is 0
    est, lo, hi = DG.stratified_wilson(zero, n, (300, 9700), LEVEL)
    assert (est == 0).all() and (lo == 0).all() and (hi > 0.05).all() and (hi < 0.2).all()
    from obsflood.r12 import labels as L
    _, n_lo, n_hi = L.stratified([np.zeros((3, 12)), np.zeros((3, 13))], (300, 9700), LEVEL)
    assert (n_hi - n_lo == 0).all()                                     # where the Normal interval collapses
    one = [np.full(3, 12.0), np.full(3, 13.0)]                          # and every label 1
    est, lo, hi = DG.stratified_wilson(one, n, (300, 9700), LEVEL)
    assert (est == 1).all() and (hi == 1).all() and (lo < 0.95).all()
    # the finite-population correction narrows the interval, most where a stratum is nearly exhausted
    plain = DG.stratified_wilson([np.array([3]), np.array([1])], n, (14, 9700), LEVEL)
    fpc = DG.stratified_wilson([np.array([3]), np.array([1])], n, (14, 9700), LEVEL, fpc=True)
    assert plain[1][0] <= fpc[1][0] and fpc[2][0] <= plain[2][0] and fpc[2][0] - fpc[1][0] < plain[2][0] - plain[1][0]
    # a stratum with pixels and no point is unknown; both taken whole: the population itself
    est, lo, hi = DG.stratified_wilson([np.array([0]), np.array([2])], (0, 20), (100, 900), LEVEL)
    assert np.isnan(est[0]) and hi[0] - lo[0] > 0.1 and lo[0] < 0.09 < hi[0] <= 1.0
    est, lo, hi = DG.stratified_wilson([np.array([3]), np.array([2])], (10, 20), (10, 20), LEVEL)
    assert est[0] == lo[0] == hi[0] == pytest.approx(5 / 30)
    for bad in (([np.array([3])], [2], [10]), ([np.array([1])], [20], [10]), ([np.array([0])], [0], [0])):
        with pytest.raises(ValueError):
            DG.stratified_wilson(*bad, LEVEL)


def _reading(rng, chips, size, shifts, name, base):
    labs, zs = [], []
    for c in range(chips):
        u = rng.normal(base, 2.0, (size, size)).astype(np.float32)
        labs.append((rng.random((size, size)) < D.sigmoid(u + shifts[c])).astype(np.uint8))
        zs.append(u[None])
    ev = E.Event(name, "s", 0, name, "set", [str(c) for c in range(chips)], np.full((chips, 4), np.nan))
    return U.EventUnits(ev, 3, U.summarise(E.Arrays(ev, labs, zs), [CB.View(0, 0.0, 1.0, 0)], 20.0)).target()


def test_the_wilson_interval_covers_a_rare_class_where_the_normal_interval_does_not():
    rng = np.random.default_rng(1)
    rows = []
    for i in range(120):                                                # about 4 % hazard, planted map errors
        rd = _reading(rng, 6, 24, rng.normal(0.2, 0.6) + rng.normal(0, 0.4, 6), f"e{i}", -4.0)
        rows += [{**x, "scope": "t", "hazard": "t", "variant": "main"}
                 for x in DG.event_rows(A.frame(rd), [25, 50, 100], 100, LEVEL, False, 0, ("t",))]
    assert len(rows) == 120 * 3 * 3 and all(x["points"] == x["n"] and x["no_interval"] == 0 for x in rows)
    s = {(x["estimator"], x["n"]): x for x in A.summarise(rows, {"n_boot": 200, "seed": 0})}
    for n in (25, 50, 100):
        wilson, normal, exact = (s[(name, n)] for name in DG.INTERVALS)
        assert 0.88 < wilson["coverage"] < 0.985, (n, wilson["coverage"])
        assert exact["coverage"] >= wilson["coverage"] - 0.01 and exact["half_width"] > wilson["half_width"]
        assert wilson["coverage, lowest tercile"] > 0.85 and wilson["events_below"] < 0.05
    assert s[(DG.NORMAL, 25)]["coverage"] < 0.75 < 0.88 < s[(DG.WILSON, 25)]["coverage"]
    assert s[(DG.NORMAL, 25)]["events_below"] > 0.3
    assert s[(DG.WILSON, 25)]["half_width"] > s[(DG.WILSON, 50)]["half_width"] > s[(DG.WILSON, 100)]["half_width"]
    again = DG.event_rows(A.frame(rd), [25], 100, LEVEL, False, 0, ("t",))
    strip = lambda part: repr([{k: v for k, v in x.items() if k not in ("scope", "hazard", "variant")} for x in part])
    assert strip(again) == strip(rows[-9:-6])                           # deterministic
    assert DG.event_rows(A.frame(rd), [25], 100, LEVEL, False, 1, ("t",))[0]["estimate"] != again[0]["estimate"]


def _own_means():
    cell = lambda cov, hw: {"coverage": cov, "half_width": hw, "lowest": cov - 0.02, "events_below": 0.1, "seeds": 3,
                            "events": 140}
    return {"flood": {name: {25: cell(0.9 - 0.1 * i, 0.5 + i), 50: cell(0.91 - 0.1 * i, 0.4 + i)}
                      for i, name in enumerate(DG.INTERVALS)},
            "fire": {DG.WILSON: {25: cell(0.92, 0.3)}}}


def _assisted_folder(tmp_path, level=LEVEL):
    rows = [{"hazard": h, "estimator": name, "n": n, "seeds": 3, "events": 140, "mean coverage": 0.9,
             "mean median half-width": 0.2 + 0.001 * n, "coverage, lowest tercile of the predicted share": 0.88,
             "events below 75 % of their draws": 0.05, "mean IoU": ""}
            for h in ("flood", "fire") for name in (A.MAP, A.DIFF, A.SHR, A.NET, A.NORMAL, A.TFLOOR) for n in (0, 25, 50, 400)
            if (n == 0) == (name == A.MAP)]
    write_csv(tmp_path / "seed_means.csv", rows)
    write_json(tmp_path / "selection.json", {"selected": A.SHR, "level": level})
    return tmp_path


def test_the_table_with_and_without_the_rows_of_round_13(tmp_path):
    means = _own_means()
    alone = DG.assemble(means, [])
    assert [(x["hazard"], x["interval"], x["n"]) for x in alone] == [
        ("flood", name, n) for n in (25, 50) for name in DG.INTERVALS] + [("fire", DG.WILSON, 25)]
    assert alone[0] == {"hazard": "flood", "interval": DG.WILSON, "n": 25, "seeds": 3, "events": 140, "source": "design",
                        "coverage": 0.9, "half_width": 0.5, "lowest": 0.88, "events_below": 0.1}
    rows, note = DG.round13_rows(tmp_path / "nowhere", LEVEL)
    assert rows == [] and "has not run" in note
    folder = _assisted_folder(tmp_path)
    rows, note = DG.round13_rows(folder, LEVEL)
    assert note == "" and len(rows) == 2 * 3 * 3 and {x["interval"] for x in rows} == set(DG.ROUND13.values())
    assert all(x["source"] == "assisted" and isinstance(x["n"], int) for x in rows)
    one = next(x for x in rows if x["hazard"] == "fire" and x["n"] == 50 and x["interval"] == DG.ROUND13[A.DIFF])
    assert (one["coverage"], one["half_width"], one["lowest"], one["events_below"], one["seeds"]) == (0.9, 0.25, 0.88, 0.05, 3)
    table = DG.assemble(means, rows)
    assert len(table) == len(alone) + 3 * 3                             # only budgets this stage ran: no n = 400
    assert [x["interval"] for x in table[:6]] == list(DG.INTERVALS) + list(DG.ROUND13.values())
    assert [x["interval"] for x in table if x["hazard"] == "fire"] == [DG.WILSON] + list(DG.ROUND13.values())
    rows, note = DG.round13_rows(_assisted_folder(tmp_path, 0.8), LEVEL)       # made at another level: not comparable
    assert rows == [] and "level" in note


def test_the_stage_runs_on_the_synthetic_world(tmp_path):
    import torch
    from obsflood.config import load_config
    from obsflood.io import read_csv
    from obsflood.r12.core import R12
    from obsflood.r12.stages import ENGINE
    torch.set_num_threads(1)
    r = R12.build(load_config("configs/r12.yaml", []), profile="full", synthetic=True, runs_root=tmp_path,
                  overrides=["r12.bootstrap=100", "learn.recipe.epochs=1", "r12.variants.seeds=2", "r12.variants.arch=",
                             "r12.variants.source=false", "r12.variants.time=false"])
    r.out.mkdir(parents=True, exist_ok=True)
    res = ENGINE.run(r, only=["design"])["design"]
    out = r.stage_dir("design")
    assert res["scopes"] == ["fire", "fire_s1", "flood", "flood_s1"] and not res["failed"] and res["round13"] is False
    assert res["verdict"] == "indicative_reported" == res["checks"]["R7"]["verdict"]
    assert "Wilson" in res["why"] and "the stage assisted has not run" in res["why"]
    budgets = DG.SYNTHETIC["budgets"]
    events = read_csv(out / "events.csv")
    names = {(x["scope"], x["event"]) for x in events}
    assert len(events) == len(names) * len(budgets) * 3 and {x["interval"] for x in events} == set(DG.INTERVALS)
    assert all(0.0 <= float(x["covered"]) <= 1.0 and int(x["draws"]) == DG.SYNTHETIC["draws"] for x in events)
    assert len(read_csv(out / "summary.csv")) == 4 * len(budgets) * 3
    table = read_csv(out / "seed_means.csv")
    assert len(table) == 2 * len(budgets) * 3 and {int(x["seeds"]) for x in table} == {2}
    for name in ("half_width_flood", "half_width_fire", "coverage_flood", "coverage_fire"):
        assert (out / f"{name}.png").is_file() and (out / f"{name}.csv").is_file()
    # with the outputs of the stage assisted at the same level the rows of round 13 stand next to them
    level = res["level"]
    rows = [{"hazard": h, "estimator": name, "n": n, "seeds": 2, "events": 9, "mean coverage": 0.8,
             "mean median half-width": 0.3, "coverage, lowest tercile of the predicted share": 0.8,
             "events below 75 % of their draws": 0.1} for h in ("flood", "fire") for name in DG.ROUND13 for n in budgets]
    r.stage_dir("assisted").mkdir(parents=True, exist_ok=True)
    write_csv(r.stage_dir("assisted") / "seed_means.csv", rows)
    write_json(r.stage_dir("assisted") / "selection.json", {"level": level})
    again = DG.run(r, out)
    assert again["round13"] is True and "calibrated difference 80.0% / 0.300" in again["why"]
    assert len(read_csv(out / "seed_means.csv")) == 2 * len(budgets) * 6
    assert repr(again["means"]) == repr(res["means"])                         # the draws are deterministic
