"""Round 13, the stages `extent` (gate R4), `levels` (R5) and `explain` (R6) on fabricated histograms, readings and
tables with planted effects. Every test runs with numpy warnings as errors: an empty selection must be guarded."""
from __future__ import annotations

import datetime
import math
import warnings

import numpy as np
import pytest

from obsflood.config import load_config
from obsflood.r12 import budget as BG
from obsflood.r12 import calib as CB
from obsflood.r12 import decide as D
from obsflood.r12 import events as E
from obsflood.r12 import explain as XP
from obsflood.r12 import extent as XT
from obsflood.r12 import intervals as IV
from obsflood.r12 import levels as LV
from obsflood.r12 import methods as M
from obsflood.r12 import units as U
from obsflood.r12.core import MissingInput, R12

ALPHA = XT.GATE["alpha"]


@pytest.fixture(autouse=True)
def _warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def run_context(tmp_path, *overrides) -> R12:
    r = R12.build(load_config("configs/r12.yaml", []), profile="full", synthetic=True, runs_root=tmp_path,
                  overrides=list(overrides))
    r.out.mkdir(parents=True, exist_ok=True)
    return r


def event_hist(rng, pixels: int, sharp: float, shift: float = -1.0) -> np.ndarray:
    """(2, bins) histogram of an event whose logits are Normal(shift, 2) and whose labels follow
    sigmoid(sharp x u): a small `sharp` is a map that separates badly."""
    u = rng.normal(shift, 2.0, pixels)
    y = rng.random(pixels) < D.sigmoid(sharp * u)
    h = np.zeros((2, U.FINE.n))
    np.add.at(h, (y.astype(int), U.FINE.index(u)), 1.0)
    return h


# ------------------------------------------------------------------------------------------- extent
def test_the_grid_runs_over_the_bin_edges_from_zero_to_the_limit():
    grid = XT.steps(1)
    lam = XT.thresholds(grid)
    assert len(grid) == 241 and lam[0] == 0.0 and lam[1] == pytest.approx(0.05) and lam[-1] == 12.0
    assert XT.thresholds(XT.steps(4))[1] == pytest.approx(0.2) and XT.steps(4)[-1] == U.FINE.zero
    with pytest.raises(ValueError, match="divisor"):
        XT.steps(7)
    with pytest.raises(ValueError, match="divisor"):
        XT.steps(0)


def test_losses_of_a_hand_made_histogram():
    bins = U.Bins(2, 1)                                     # four bins: [-2,-1) [-1,0) [0,1) [1,2); u = 0 at index 2
    hist = np.array([[40.0, 30.0, 20.0, 10.0],              # background
                     [2.0, 8.0, 30.0, 60.0]])               # hazard: 100 pixels
    grid = np.array([0, 1, 2])
    outer, inner = XT.losses(hist, grid, bins)
    assert outer.tolist() == [0.10, 0.02, 0.0]              # hazard below -lambda: 10, 2, 0 of 100
    assert inner == pytest.approx([30 / 120, 10 / 70, 0.0])   # background in {u >= lambda}; empty map at the limit
    c = XT.map_counts(hist, grid, bins)
    assert c["outer_pixels"].tolist() == [120.0, 158.0, 200.0] and c["inner_pixels"].tolist() == [120.0, 70.0, 0.0]
    assert c["hazard"] == 100.0
    none = np.array([[5.0, 5.0, 5.0, 5.0], [0.0, 0.0, 0.0, 0.0]])
    outer, inner = XT.losses(none, grid, bins)              # an event without hazard: outer loss 0 by the contract
    assert outer.tolist() == [0.0, 0.0, 0.0] and inner.tolist() == [1.0, 1.0, 0.0]
    both = XT.losses(np.stack([hist, none]), grid, bins)    # leading axes are events
    assert both[0].shape == (2, 3) and both[0][0].tolist() == [0.10, 0.02, 0.0]


def test_conformal_risk_control_chooses_the_threshold_of_a_hand_computation():
    m = 19
    loss = np.tile(np.array([0.20, 0.06, 0.05, 0.0]), (m, 1))
    j, found, bound = XT.crc_choice(loss, ALPHA)
    # (19 x 0.20 + 1) / 20 = 0.24, (19 x 0.06 + 1) / 20 = 0.107, (19 x 0.05 + 1) / 20 = 0.0975, 1 / 20 = 0.05
    assert bound == pytest.approx([0.24, 0.107, 0.0975, 0.05]) and (j, found) == (2, True)
    assert XT.crc_choice(loss, 0.05)[:2] == (3, True) and XT.crc_choice(loss, 0.25)[:2] == (0, True)
    j, found, bound = XT.crc_choice(np.zeros((8, 4)), ALPHA)          # 1 / 9 > 0.10: eight events are too few
    assert (j, found) == (3, False) and bound == pytest.approx([1 / 9] * 4)
    assert XT.crc_choice(np.zeros((9, 4)), ALPHA)[:2] == (0, True)    # 1 / 10 <= 0.10
    mixed = np.array([[0.5, 0.3, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0]] * 5)      # the mean decides, not an event
    assert XT.crc_choice(mixed, 0.17)[:2] == (1, True)                # (15 x 0.1 + 1) / 16 = 0.156
    with pytest.raises(ValueError, match="at least one"):
        XT.crc_choice(np.zeros((0, 4)), ALPHA)
    assert XT.first_below(np.array([0.5, 0.1, 0.1, 0.0]), 0.1) == (1, True)


def test_losses_are_monotone_and_the_inner_loss_is_calibrated_on_its_envelope():
    rng = np.random.default_rng(0)
    grid = XT.steps(1)
    hists = np.stack([event_hist(rng, 3000, s) for s in (0.3, 1.0, 3.0)])
    outer, inner = XT.losses(hists, grid)
    XT.assert_monotone(outer, "outer")                      # by construction
    assert (np.diff(outer, axis=1) <= 0).all() and outer[:, -1].tolist() == [0.0] * 3 and inner[:, -1].tolist() == [0.0] * 3
    # an event whose highest logits are background: the share of false pixels RISES with the threshold
    bad = np.zeros((2, U.FINE.n))
    bad[1, U.FINE.zero: U.FINE.zero + 40] = 100.0           # hazard at 0 <= u < 2
    bad[0, U.FINE.zero + 40: U.FINE.zero + 60] = 30.0       # background at 2 <= u < 3
    _, raw = XT.losses(bad, grid)
    assert raw[0] == pytest.approx(600 / 4600) and raw[40] == 1.0 and raw[60] == 0.0
    with pytest.raises(AssertionError, match="not non-increasing"):
        XT.assert_monotone(raw, "inner")
    with pytest.raises(AssertionError, match="not non-increasing"):
        XT.crc_choice(np.tile(raw, (20, 1)), ALPHA)
    env = XT.envelope(raw)
    XT.assert_monotone(env, "envelope")
    assert (env >= raw).all() and env[0] == 1.0 and env[59] == 1.0 and env[60] == 0.0
    fit = XT.calibrate(np.tile(bad, (20, 1, 1)), grid, ALPHA)
    assert fit[XT.EVENT_RULE]["inner"] == 60 and fit[XT.PIXEL_RULE]["inner"] == 60     # past every false pixel
    assert fit[XT.EVENT_RULE]["outer"] == 0 and fit["found"][XT.EVENT_RULE] == {"outer": True, "inner": True}
    ev = XT.evaluate(bad, grid, 0, 40)
    assert ev["loss_inner"] == 1.0 and ev["inner_area"] == 600.0 and ev["outer_area"] == 4600.0
    assert ev["ratio"] == pytest.approx(4600 / 600) and ev["between"] is True       # 600 <= 4000 <= 4600
    assert math.isnan(XT.evaluate(bad, grid, 0, 60)["ratio"])                       # an empty inner map has no ratio


def _population(rng, n):
    """Exchangeable events: three in four are small and badly separated, one in four large and well separated."""
    small = rng.random(n) < 0.75
    return np.stack([event_hist(rng, 150, 0.4) if s else event_hist(rng, 6000, 4.0) for s in small])


def test_event_level_calibration_keeps_the_mean_loss_and_pixel_pooling_does_not():
    rng = np.random.default_rng(1)
    grid = XT.steps(2)
    got = {(rule, name): [] for rule in XT.RULES for name in XT.MAPS}
    env = []
    for _ in range(12):
        fit = XT.calibrate(_population(rng, 60), grid, ALPHA)
        assert all(fit["found"][XT.EVENT_RULE].values())
        for h in _population(rng, 60):
            for rule in XT.RULES:
                ev = XT.evaluate(h, grid, fit[rule]["outer"], fit[rule]["inner"])
                got[(rule, "outer")].append(ev["loss_outer"])
                got[(rule, "inner")].append(ev["loss_inner"])
                if rule == XT.EVENT_RULE:
                    env.append(ev["loss_inner_envelope"])
        assert fit[XT.PIXEL_RULE]["outer"] < fit[XT.EVENT_RULE]["outer"]     # the large events set the pooled threshold
        assert fit[XT.PIXEL_RULE]["inner"] < fit[XT.EVENT_RULE]["inner"]
    mean = {k: float(np.mean(v)) for k, v in got.items()}
    assert mean[(XT.EVENT_RULE, "outer")] <= ALPHA + 0.015, mean
    assert mean[(XT.EVENT_RULE, "inner")] <= float(np.mean(env)) <= ALPHA + 0.015, mean      # the envelope is controlled
    assert mean[(XT.PIXEL_RULE, "outer")] > 0.2 and mean[(XT.PIXEL_RULE, "inner")] > 0.2, mean
    assert XT.judge(mean[(XT.EVENT_RULE, "outer")], mean[(XT.EVENT_RULE, "inner")]) is True
    assert XT.judge(mean[(XT.PIXEL_RULE, "outer")], mean[(XT.PIXEL_RULE, "inner")]) is False


def test_cross_fit_calibrates_on_the_training_readings_of_the_other_folds():
    rng = np.random.default_rng(2)
    grid = XT.steps(4)
    n, k = 36, 3
    fold = np.arange(n) % k
    target = np.stack([event_hist(rng, 800, 2.0) for _ in range(n)])
    training = np.stack([[event_hist(rng, 800, 2.0) for _ in range(k)] for _ in range(n)])
    seen = []
    rows, records = XT.cross_fit(target, training, fold, grid, ALPHA,
                                 check=lambda cal, f, test: seen.append((f, sorted(cal), sorted(test))))
    assert [x[0] for x in seen] == [0, 1, 2] and len(rows) == n and len(records) == k
    for f, cal, test in seen:
        assert not set(cal) & set(test) and all(fold[i] == f for i in test) and all(fold[i] != f for i in cal)
    for rec in records:
        f = rec["fold"]
        want = XT.calibrate(training[fold != f, f], grid, ALPHA)
        assert rec[XT.EVENT_RULE] == want[XT.EVENT_RULE] and rec[XT.PIXEL_RULE] == want[XT.PIXEL_RULE]
        assert rec["calibration_events"] == 24 and rec["tested_events"] == 12
    lam = XT.thresholds(grid)
    for x in rows:
        rec = records[x["fold"]]
        ev = XT.evaluate(target[x["index"]], grid, rec[XT.EVENT_RULE]["outer"], rec[XT.EVENT_RULE]["inner"])
        assert x[XT.EVENT_RULE]["loss_outer"] == ev["loss_outer"] and x[XT.EVENT_RULE]["outer_area"] == ev["outer_area"]
        assert x[XT.EVENT_RULE]["lambda_outer"] == lam[rec[XT.EVENT_RULE]["outer"]]
    # the target reading of a calibration event and the readings for another fold take no part
    changed = training.copy()
    changed[fold != 0, 1:] = 0.0
    again, _ = XT.cross_fit(np.where((fold == 0)[:, None, None], target, 0.0), changed, fold, grid, ALPHA)
    assert [x for x in again if x["fold"] == 0] == [x for x in rows if x["fold"] == 0]


def test_summaries_bootstrap_and_terciles():
    rng = np.random.default_rng(3)
    rows = []
    for i in range(60):
        hazard = i % 5 != 0
        cell = {"loss_outer": 0.3 if i < 20 else 0.0, "loss_inner": 0.05, "loss_inner_envelope": 0.06,
                "outer_area": 100.0, "inner_area": 0.0 if i == 7 else 20.0, "ratio": float("nan") if i == 7 else 5.0,
                "between": i % 2 == 0, "lambda_outer": 1.0, "lambda_inner": 2.0}
        rows.append({"group": f"g{i // 2}", "true": 10.0 if hazard else 0.0, "pred_share": i / 60.0,
                     XT.EVENT_RULE: cell})
    m = XT.summarise(rows, XT.EVENT_RULE, ALPHA, 3, lambda what: np.random.default_rng(len(what)), 300)
    assert m["events"] == 60 and m["events_without_hazard"] == 12 and m["inner_map_empty"] == 1
    assert m["outer"]["estimate"] == pytest.approx(0.1) and m["outer"]["lo"] < 0.1 < m["outer"]["hi"]
    assert m["outer"]["groups"] == 30 and m["inner"]["estimate"] == pytest.approx(0.05)
    assert m["inner"]["lo"] == pytest.approx(0.05) and m["inner_envelope"]["estimate"] == pytest.approx(0.06)
    assert m["outer_terciles"] == pytest.approx([0.3, 0.0, 0.0]) and m["between"]["estimate"] == 0.5
    assert m["outer_within_alpha"]["estimate"] == pytest.approx(40 / 60) and m["median_ratio"] == 5.0
    assert m["outer_with_hazard"]["estimate"] == pytest.approx(0.3 * 16 / 48)
    empty = XT.summarise([], XT.EVENT_RULE, ALPHA, 3, lambda what: rng, 50)
    assert empty["events"] == 0 and math.isnan(empty["outer"]["estimate"]) and math.isnan(empty["median_ratio"])
    # whole groups are drawn: two events of one group that mirror each other leave the mean without spread
    paired = XT.boot_mean([0.0, 1.0] * 20, [f"g{i // 2}" for i in range(40)], rng, 200)
    assert paired["estimate"] == 0.5 and paired["lo"] == paired["hi"] == 0.5
    alone = XT.boot_mean([0.0, 1.0] * 20, list(range(40)), rng, 200)
    assert alone["lo"] < 0.45 and alone["hi"] > 0.55
    assert math.isnan(XT.boot_mean([1.0, 2.0], ["g", "g"], rng, 50)["lo"])           # one group: no interval
    assert XT.boot_mean([1.0, float("nan"), 3.0], ["a", "b", "c"], rng, 50)["n"] == 2


def test_gate_r4_on_plain_numbers(tmp_path):
    assert XT.judge(0.13, 0.13) is True and XT.judge(0.0, 0.0) is True
    assert XT.judge(0.131, 0.05) is False and XT.judge(0.05, 0.2) is False
    assert XT.judge(float("nan"), 0.05) is None and XT.judge(0.05, float("inf")) is None
    assert XT.judge(0.2, 0.2, limit=0.25) is True
    assert XT.judge(0.0, 0.0, without_threshold=1) is None             # trivial maps do not pass the gate
    assert XT.judge(0.2, 0.0, without_threshold=1) is False            # but a loss above the limit fails with them
    assert XT.judge(0.0, 0.131, without_threshold=3) is False
    # empty inner maps: more than a tenth of the tested events fails the inner clause
    assert XT.judge(0.05, 0.05, empty_share=0.10) is True and XT.judge(0.05, 0.05, empty_share=0.11) is False
    assert XT.judge(0.05, 0.05, empty_share=float("nan")) is False
    assert XT.judge(0.05, 0.05, empty_share=0.3, empty_limit=0.5) is True
    assert XT.judge(0.0, 0.0, without_threshold=1, empty_share=1.0) is None     # the fallback empties every inner map
    row = lambda scope, hazard, variant, rule, outer, inner: {
        "scope": scope, "hazard": hazard, "variant": variant, "rule": rule, "events": 80, "mean outer loss": outer,
        "mean inner loss": inner, "folds without a threshold (outer)": int(scope == "fire"),
        "folds without a threshold (inner)": 0, "inner map empty": 8 if scope == "flood" else 16}
    summary = [row("flood", "flood", "main", XT.EVENT_RULE, 0.10, 0.12), row("flood_s1", "flood", "seed", XT.EVENT_RULE, 0.14, 0.12),
               row("flood", "flood", "main", XT.PIXEL_RULE, 0.30, 0.30), row("flood_arch", "flood", "arch", XT.EVENT_RULE, 0.9, 0.9),
               row("fire", "fire", "main", XT.EVENT_RULE, 0.20, 0.05)]
    flood, fire = XT.seed_means(summary, "flood"), XT.seed_means(summary, "fire")
    assert flood["outer"] == pytest.approx(0.12) and flood["inner"] == pytest.approx(0.12) and flood["seeds"] == 2
    assert [x["scope"] for x in flood["per_seed"]] == ["flood", "flood_s1"] and flood["events"] == 80
    assert XT.seed_means(summary, "flood", XT.PIXEL_RULE)["outer"] == 0.30 and fire["seeds"] == 1
    assert flood["without_threshold"] == 0 and fire["without_threshold"] == 1
    assert flood["empty"] == pytest.approx(0.15) and math.isnan(XT.seed_means(summary, "none")["empty"])     # 8 and 16 of 80
    assert XT.judge(flood["outer"], flood["inner"], empty_share=flood["empty"]) is False
    assert XT.judge(0.0, 0.0, without_threshold=fire["without_threshold"]) is None
    assert XT.seed_means(summary, "none")["seeds"] == 0 and math.isnan(XT.seed_means(summary, "none")["outer"])
    states = {"flood": XT.judge(flood["outer"], flood["inner"]), "fire": XT.judge(fire["outer"], fire["inner"])}
    assert states == {"flood": True, "fire": False}
    r = run_context(tmp_path)
    assert IV.gate(r, states, ["flood", "fire"]) is False                # a hazard that fails decides
    assert IV.gate(r, {"flood": True}, ["flood", "fire"]) is None        # the gate needs both hazards
    assert IV.gate(r, {"flood": True, "fire": True}, ["flood", "fire"]) is True
    assert r.verdict(True, 80) == "indicative_pass" and r.verdict(None, 80) == "indicative_undetermined"


# ------------------------------------------------------------------------------------------- levels
def _reading(rng, chips, size, shifts, name="e", empty=(), unlabelled=()):
    """An event of `chips` chips whose labels follow sigmoid(u + shift of the chip); the chips in `empty` carry no
    hazard, those in `unlabelled` no labelled pixel."""
    labs, zs = [], []
    for c in range(chips):
        u = rng.normal(-0.5, 2.0, (size, size)).astype(np.float32)
        lab = (rng.random((size, size)) < D.sigmoid(u + shifts[c])).astype(np.uint8)
        if c in empty:
            lab[:] = 0
        if c in unlabelled:
            lab[:] = 255
        labs.append(lab)
        zs.append(u[None])
    ev = E.Event(name, "s", 0, name, "set", [str(c) for c in range(chips)], np.full((chips, 4), np.nan))
    return U.EventUnits(ev, 3, U.summarise(E.Arrays(ev, labs, zs), [CB.View(0, 0.0, 1.0, 0)], 20.0)).target()


def test_pooled_bounds_take_the_ranks_of_the_events_on_the_pooled_scores():
    scores = [np.array([float(4 * i + j) for j in range(4)]) for i in range(20)]         # 0 .. 79, four per event
    lower, upper, m, n = LV.pooled_bounds(scores, 0.9)
    # m = 20: ranks 1 and 20 of the events, i.e. the quantiles 1 / 20 and 20 / 20 of 80 scores: the 4th and 80th
    assert (m, n) == (20, 80) and (lower, upper) == (3.0, 79.0)
    lower, upper, m, n = LV.pooled_bounds(scores + [np.zeros(0)] * 5, 0.8)               # events without a unit
    assert m == 20 and (lower, upper) == (7.0, 75.0)        # ranks floor(2.1) = 2 and ceil(18.9) = 19: 8th and 76th
    one = [np.array([float(i)]) for i in range(1, 20)]      # one unit per event: the two-sided interval of round 12
    lower, upper, m, n = LV.pooled_bounds(one, 0.9)
    assert (lower, upper) == tuple(float(x[0]) for x in M.tails(np.arange(1.0, 20.0)[None, :], 0.9)) == (1.0, 19.0)
    lower, upper, m, n = LV.pooled_bounds(scores[:18], 0.9)                              # 18 events: no finite rank
    assert math.isinf(lower) and math.isinf(upper) and m == 18
    assert LV.pooled_bounds([], 0.9) == (float("-inf"), float("inf"), 0, 0)
    with pytest.raises(ValueError, match="finite"):
        LV.pooled_bounds([np.array([0.0, float("nan")])], 0.9)


def test_unit_calibration_covers_at_the_nominal_level_on_exchangeable_units():
    rng = np.random.default_rng(4)
    level, hits, total = 0.9, 0, 0
    for _ in range(200):
        cal = [rng.normal(0.2, 0.7, 3) for _ in range(99)]
        lower, upper, m, n = LV.pooled_bounds(cal, level)
        test = rng.normal(0.2, 0.7, 300)
        hits += int(((lower <= test) & (test <= upper)).sum())
        total += test.size
    # the ranks 5 and 95 of 99 events on 297 pooled scores: the 15th and 285th of 297, i.e. 270 / 298 = 90.6 %
    assert hits / total == pytest.approx(270 / 298, abs=0.006)


def test_units_without_hazard_are_kept_and_units_without_labels_are_counted():
    rng = np.random.default_rng(5)
    rd = _reading(rng, 8, 16, np.zeros(8), empty=(0, 1, 2, 3), unlabelled=(7,))
    groups = BG.unit_index(rd.event, 8, [1, 4, 16])
    assert set(groups) == {1, 4, BG.EVENT}                  # eight chips: no unit of 16 chips
    st = LV.unit_stats(rd, groups)
    assert st[1]["unlabelled"] == 1 and st[1]["unit"].tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert (st[1]["true"][:4] == 0).all() and (st[1]["true"][4:] > 0).all() and len(st[1]["score"]) == 7
    assert st[1]["score"][0] == pytest.approx(math.log(1.0 / (rd.sp[0] + 1.0)))          # a finite score without hazard
    assert st[4]["unlabelled"] == 0 and st[4]["true"][0] == 0 and st[4]["pixels"].tolist() == [4 * 256.0, 3 * 256.0]
    assert st[BG.EVENT]["true"][0] == rd.true and st[BG.EVENT]["pred"][0] == pytest.approx(rd.pred)
    res = LV.apply_bounds(st[1], -3.0, 0.5)
    assert res["covered"].shape == (7,) and (res["lo"] >= 0).all() and (res["hi"] <= st[1]["pixels"]).all()
    assert res["lo"] == pytest.approx(np.clip((st[1]["pred"] + 1) * math.exp(-3.0) - 1, 0, None))
    wide = LV.apply_bounds(st[1], float("-inf"), float("inf"))
    assert wide["covered"].all() and wide["lo"].tolist() == [0.0] * 7 and wide["hi"].tolist() == [256.0] * 7
    rows = [{"event": "e", "group": "g", "true": float(t), "covered": bool(c), "rel_width": float(w), "unbounded": False}
            for t, c, w in zip(st[1]["true"], res["covered"], res["rel_width"])]
    rows += [{"event": "f", "group": "h", "true": 5.0, "covered": False, "rel_width": 2.0, "unbounded": True}]
    m = LV.summarise(rows, lambda what: np.random.default_rng(0), 100)
    assert m["units"] == 8 and m["events"] == 2 and m["without_hazard"] == 0.5 and m["unbounded"] == 1
    cov = res["covered"]
    assert m["coverage"] == pytest.approx(cov.sum() / 8) and m["event_coverage"] == pytest.approx(cov.mean() / 2)
    assert m["coverage_without_hazard"] == pytest.approx(cov[:4].mean())
    assert m["coverage_with_hazard"] == pytest.approx(cov[4:].sum() / 4)
    none = LV.summarise([], lambda what: np.random.default_rng(0), 100)                  # "n = 0", no warning
    assert none["units"] == 0 and none["events"] == 0 and all(
        math.isnan(none[k]) for k in ("coverage", "event_coverage", "width", "without_hazard", "coverage_with_hazard"))
    assert LV.unit_label(1) == "1 chip" and LV.unit_label(16) == "16 chips" and LV.unit_label(BG.EVENT) == "whole event"


def test_unit_intervals_on_fabricated_readings_cover_and_narrow_with_the_unit():
    rng = np.random.default_rng(6)
    make = lambda tag, n: [_reading(rng, 4, 12, rng.normal(0, 0.5) + rng.normal(0, 0.5, 4), name=f"{tag}{i}")
                           for i in range(n)]
    cal, test = make("a", 60), make("b", 60)
    groups = lambda rd: BG.unit_index(rd.event, 4, [1, 4])
    stats = [LV.unit_stats(rd, groups(rd)) for rd in cal]
    out = {}
    for lab in (1, 4):
        lower, upper, m, n = LV.pooled_bounds([st[lab]["score"] for st in stats], 0.9)
        assert m == 60 and n == (240 if lab == 1 else 60)
        res = [LV.apply_bounds(LV.unit_stats(rd, groups(rd))[lab], lower, upper) for rd in test]
        out[lab] = (float(np.mean(np.concatenate([x["covered"] for x in res]))),
                    float(np.median(np.concatenate([x["rel_width"] for x in res]))))
    assert 0.8 < out[1][0] <= 1.0 and 0.8 < out[4][0] <= 1.0
    assert out[4][1] < out[1][1]                            # the chip effects average out over four chips


# ------------------------------------------------------------------------------------------- explain: interval score
def test_interval_score_equals_a_hand_computation():
    # [10, 30], truth 40, level 0.9: width 20 and a miss of 10 above, weighted 2 / 0.1 = 20
    assert XP.winkler(10.0, 30.0, 40.0, 0.1) == pytest.approx(220.0)
    assert XP.winkler(10.0, 30.0, 4.0, 0.1) == pytest.approx(20.0 + 20.0 * 6.0)
    assert XP.winkler(10.0, 30.0, 10.0, 0.1) == pytest.approx(20.0) and XP.winkler(10.0, 30.0, 20.0, 0.5) == 20.0
    sc = XP.interval_scores([10.0, 0.0, float("nan")], [30.0, 50.0, 5.0], [40.0, 0.0, 1.0], [19.0, 9.0, 1.0], 0.9)
    assert sc[XP.AREA_SCALE][:2] == pytest.approx([220.0 / 20.0, 50.0 / 10.0])
    assert sc[XP.LOG_SCALE][0] == pytest.approx(math.log(31 / 11) + 20.0 * math.log(41 / 31))
    assert sc[XP.LOG_SCALE][1] == pytest.approx(math.log(51.0))            # a lower end of zero is log(1) = 0
    assert math.isnan(sc[XP.LOG_SCALE][2]) and math.isnan(sc[XP.AREA_SCALE][2])


def _csv_row(scope, method, event, lo, hi, true, pred, *, hazard="flood", variant="main", part="corpus", level=0.9):
    text = lambda v: "" if isinstance(v, float) and math.isnan(v) else repr(float(v))
    return {"scope": scope, "hazard": hazard, "variant": variant, "method": method, "event": event, "group": event,
            "set": part, "level": repr(level), "lo": text(lo), "hi": text(hi), "true": text(true), "pred": text(pred)}


def test_score_tables_rank_the_methods_and_average_the_seeds():
    rows = []
    for i in range(30):
        truth = 100.0 + i
        rows += [_csv_row("flood", "narrow and right", f"e{i}", truth - 5, truth + 5, truth, truth),
                 _csv_row("flood", "wide", f"e{i}", truth - 50, truth + 50, truth, truth),
                 _csv_row("flood", "narrow and wrong", f"e{i}", truth + 10, truth + 20, truth, truth),
                 _csv_row("flood", "members", f"e{i}", float("nan"), float("nan"), truth, truth),
                 _csv_row("flood_s1", "wide", f"e{i}", truth - 30, truth + 30, truth, truth, variant="seed"),
                 _csv_row("flood_arch", "wide", f"e{i}", truth - 1, truth + 1, truth, truth, variant="arch"),
                 _csv_row("flood", "wide", f"r{i}", 0.0, 1.0, 500.0, 1.0, part="reference")]
    per, ranking, level = XP.score_tables(rows, lambda *what: np.random.default_rng(0), 100)
    assert level == 0.9 and len(per) == 6
    assert [x["method"] for x in ranking] == ["narrow and right", "wide", "narrow and wrong"]   # no row without events
    assert [x["rank"] for x in ranking] == [1, 2, 3] and all(x["events"] == 30 for x in ranking)
    wide = ranking[1]
    assert wide["score, area / prediction"] == pytest.approx(np.mean([100.0 / (101.0 + i) for i in range(30)]))
    assert wide["seeds"] == 2 and wide["seed mean, area / prediction"] == pytest.approx(
        np.mean([80.0 / (101.0 + i) for i in range(30)]))                 # the arch scope is not a seed
    assert wide["area lo"] < wide["score, area / prediction"] < wide["area hi"]
    wrong = ranking[2]
    assert wrong["score, area / prediction"] == pytest.approx(np.mean([(10 + 200) / (101.0 + i) for i in range(30)]))
    members = next(x for x in per if x["method"] == "members")
    assert members["events"] == 0 and members["no interval"] == 30 and math.isnan(members["score, log area"])
    with pytest.raises(Exception, match="one nominal level"):
        XP.score_tables(rows + [_csv_row("flood", "wide", "x", 0, 1, 1, 1, level=0.8)], lambda *w: None, 10)


# ------------------------------------------------------------------------------------------- explain: variance share
def _offsets(rng, events, between, within, noise):
    """Chip offsets of `events` events with 3 to 12 chips: event effect + chip effect + sampling noise of known
    variance."""
    off, var, event = [], [], []
    for i in range(events):
        n = int(rng.integers(3, 13))
        v = noise * rng.uniform(0.5, 1.5, n)
        off.append(0.3 + rng.normal(0, math.sqrt(between)) + rng.normal(0, math.sqrt(within), n)
                   + rng.normal(0, np.sqrt(v)))
        var.append(v)
        event.append(np.full(n, i))
    return np.concatenate(off), np.concatenate(var), np.concatenate(event)


def test_the_variance_share_recovers_a_planted_share_and_its_interval_holds_it():
    rng = np.random.default_rng(7)
    between, within, noise = 0.36, 0.16, 0.10
    planted = between / (between + within)
    off, var, event = _offsets(rng, 400, between, within, noise)
    groups = {i: f"g{i // 2}" for i in range(400)}
    m = XP.variance_share(off, var, event, groups, np.random.default_rng(0), 400)
    assert m["events"] == 400 and m["groups"] == 200 and m["chips"] == off.size
    assert m["between"] == pytest.approx(between, abs=0.07) and m["within"] == pytest.approx(within, abs=0.03)
    assert m["share"] == pytest.approx(planted, abs=0.05) and m["lo"] < planted < m["hi"] and m["hi"] - m["lo"] < 0.2
    assert m["mean"] == pytest.approx(0.3, abs=0.1)
    # without the sampling variance removed the share would be too small
    raw = XP.share_of(m["between"], m["within"] + noise)
    assert raw < planted - 0.05
    # the sums reproduce units.event_chip_components exactly
    s = XP.event_stats(off, var, event)
    b, w = XP.components_from_sums(s["n"].size, s["mean"].sum(), (s["mean"] ** 2).sum(), (1 / s["n"]).sum(),
                                   s["ssw"].sum(), (s["n"] - 1).sum(), s["sv"].sum(), s["n"].sum())
    want = U.event_chip_components(off, var, event)
    assert float(b) == pytest.approx(want[0], rel=1e-9) and float(w) == pytest.approx(want[1], rel=1e-9)


def test_the_variance_share_at_its_ends_and_without_degrees_of_freedom():
    rng = np.random.default_rng(8)
    off, var, event = _offsets(rng, 300, 0.0, 0.3, 0.05)
    groups = {i: str(i) for i in range(300)}
    m = XP.variance_share(off, var, event, groups, np.random.default_rng(0), 200)
    assert m["share"] < 0.08 and m["lo"] == 0.0                         # negative estimates count as zero
    off, var, event = _offsets(rng, 300, 0.4, 0.0, 0.05)
    m = XP.variance_share(off, var, event, groups, np.random.default_rng(0), 200)
    assert m["share"] > 0.92
    one = XP.variance_share(np.array([0.1, 0.2]), np.array([0.01, 0.01]), np.array([0, 0]), {0: "g"},
                            np.random.default_rng(0), 50)
    assert math.isnan(one["share"]) and one["events"] == 1
    none = XP.variance_share(np.zeros(0), np.zeros(0), np.zeros(0, np.int64), {}, np.random.default_rng(0), 50)
    assert math.isnan(none["share"]) and none["events"] == 0 and none["chips"] == 0
    assert XP.share_of(-0.1, 0.2) == 0.0 and XP.share_of(0.2, -0.1) == 1.0 and math.isnan(float(XP.share_of(-1.0, -1.0)))
    assert math.isnan(float(XP.share_of(float("nan"), 0.2)))
    b, w = XP.components_from_sums(1.0, 0.2, 0.04, 0.5, 0.0, 1.0, 0.02, 2.0)           # a single event: no between
    assert math.isnan(float(b)) and math.isnan(float(w))
    rows = XP.budget_rows([{"hazard": "flood", "fold": "1", "training events": "10", "chips": "80",
                            "event (raw)": "0.3", "chip (raw)": "0.1", "mean (raw)": "0.05"},
                           {"hazard": "flood", "fold": "2", "training events": "10", "chips": "80",
                            "event (raw)": "", "chip (raw)": "0.1", "mean (raw)": "0.0"}])
    assert rows[0]["share between events"] == pytest.approx(0.75) and math.isnan(rows[1]["share between events"])


# ------------------------------------------------------------------------------------------- explain: metadata
def _metadata(rng, n, effect, *, undated=0, unlocated=0):
    source = [("b" if rng.random() < 0.4 else "a") for _ in range(n)]
    day = np.array([float(datetime.date(2020, 1, 1).toordinal() + int(rng.integers(0, 1400))) for _ in range(n)])
    lat = rng.uniform(-40, 60, n)
    day[:undated] = np.nan
    lat[undated: undated + unlocated] = np.nan
    pixels = np.exp(rng.uniform(8, 13, n))
    pred = pixels * np.exp(rng.uniform(-6, -1, n))
    cov = XP.covariates(source, day, lat, pixels, rng.integers(4, 64, n), pred)
    y = effect * np.array([s == "b" for s in source], float) + rng.normal(0, 0.3, n)
    return cov, y, [f"g{i // 2}" for i in range(n)]


def test_the_metadata_regression_recovers_a_planted_source_effect():
    rng = np.random.default_rng(9)
    cov, y, groups = _metadata(rng, 240, 0.8)
    fits, coefs, counts = XP.metadata_fits(cov, y, groups, 5, 12, lambda *w: np.random.default_rng(0), 300, 0, "t")
    assert counts == {"events": 240, "without a box": 0,
                      "without a season (no date, or no box to assign a hemisphere)": 0}
    assert [(x["subset"], x["covariates"]) for x in fits] == [
        ("all events", XP.BASE), ("located events", XP.BASE + ", latitude"),
        ("dated, located events", XP.BASE + ", latitude, season")]
    share = np.mean(cov["source: b"])
    planted = 0.64 * share * (1 - share) / (0.64 * share * (1 - share) + 0.09)
    for x in fits:
        assert x["fitted"] and x["events"] == 240 and x["folds"] == 5
        assert x["cross-validated R2"] == pytest.approx(planted, abs=0.08) and x["lo"] < planted < x["hi"]
    full = {x["covariate"]: x["standardised coefficient"] for x in coefs if x["columns"] == 8}
    assert set(full) == {"source: a", "source: b", "log scored pixels", "log chips", "log predicted share",
                         "absolute latitude", "season (sine)", "season (cosine)"}
    assert full["source: b"] > 0.3 and full["source: a"] < -0.3
    assert all(abs(v) < 0.15 for k, v in full.items() if not k.startswith("source"))


def test_the_metadata_regression_gives_no_r2_on_noise_and_never_imputes():
    rng = np.random.default_rng(10)
    cov, y, groups = _metadata(rng, 240, 0.0, undated=60, unlocated=30)
    fits, coefs, counts = XP.metadata_fits(cov, y, groups, 5, 12, lambda *w: np.random.default_rng(0), 300, 0, "t")
    assert counts["without a box"] == 30 and counts["without a season (no date, or no box to assign a hemisphere)"] == 90
    got = [(x["subset"], x["covariates"], x["events"]) for x in fits]
    assert got == [("all events", XP.BASE, 240), ("located events", XP.BASE, 210),
                   ("located events", XP.BASE + ", latitude", 210), ("dated, located events", XP.BASE, 150),
                   ("dated, located events", XP.BASE + ", latitude", 150),
                   ("dated, located events", XP.BASE + ", latitude, season", 150)]
    for x in fits:
        assert -0.12 < x["cross-validated R2"] < 0.05 and x["lo"] < 0.06, x
    assert np.isnan(cov["season (sine)"]).sum() == 90 and np.isnan(cov["absolute latitude"]).sum() == 30
    # too few events: the fit is reported as not made
    small = {k: v[:8] for k, v in cov.items()}
    fits, coefs, _ = XP.metadata_fits(small, y[:8], groups[:8], 5, 12, lambda *w: np.random.default_rng(0), 50, 0)
    assert fits and not any(x["fitted"] for x in fits) and not coefs and all(math.isnan(x["cross-validated R2"]) for x in fits)
    one = XP.cv_r2(np.zeros((6, 1)), np.arange(6.0), ["g"] * 6, 5, np.random.default_rng(0), 20)      # one linked group
    assert math.isnan(one["r2"]) and one["folds"] == 0


def test_season_latitude_and_the_covariate_columns():
    june = float(datetime.date(2021, 6, 21).toordinal())
    sin, cos = XP.season(np.array([june, june, june, float("nan")]), np.array([45.0, -30.0, float("nan"), 10.0]))
    phase = 2 * math.pi * 172 / 365.25
    assert (sin[0], cos[0]) == pytest.approx((math.sin(phase), math.cos(phase)))
    assert (sin[1], cos[1]) == pytest.approx((-sin[0], -cos[0]))          # the south is half a year away
    assert math.isnan(sin[2]) and math.isnan(cos[3])                      # no hemisphere, no date: no season
    boxes = np.array([[10.0, -21.0, 10.1, -20.0], [np.nan] * 4, [10.0, -23.0, 10.1, -22.0]])
    assert XP.centre_latitude(boxes) == pytest.approx(-21.5)
    assert math.isnan(XP.centre_latitude(np.full((3, 4), np.nan))) and math.isnan(XP.centre_latitude(np.zeros((0, 4))))
    cov = XP.covariates(["x", "y", "x"], [june] * 3, [-21.5, 5.0, float("nan")], [1000.0, 100.0, 10.0], [4, 1, 1],
                        [99.0, 0.0, 9.0])
    assert cov["source: x"].tolist() == [1.0, 0.0, 1.0] and cov["absolute latitude"][:2].tolist() == [21.5, 5.0]
    assert cov["log predicted share"] == pytest.approx(np.log([0.1, 0.01, 1.0])) and cov["log chips"][0] == math.log(4)
    assert "terrain" in XP.MISSING_COVARIATES and "incidence angle" in XP.MISSING_COVARIATES


# ------------------------------------------------------------------------------------------- the stages
def test_settings_and_missing_inputs(tmp_path):
    r = run_context(tmp_path)
    assert r.stage_settings("extent", XT.DEFAULTS) == XT.DEFAULTS
    assert r.stage_settings("levels", LV.DEFAULTS) == {"unit_sizes": [1, 4, 16]}
    assert r.stage_settings("explain", XP.DEFAULTS)["cv_folds"] == 3      # the synthetic layer
    for stage, module in (("extent", XT), ("levels", LV), ("explain", XP)):
        bad = run_context(tmp_path / stage, f"r12.{stage}.unknown=1")
        with pytest.raises(ValueError, match="unknown settings"):
            module.run(bad, tmp_path / stage)
    with pytest.raises(MissingInput, match="intervals first"):
        XP.run(r, tmp_path)
    (r.stage_dir("intervals")).mkdir(parents=True)
    (r.stage_dir("intervals") / "events.csv").write_text("scope\n")
    with pytest.raises(MissingInput, match="budget first"):
        XP.run(r, tmp_path)
    with pytest.raises(MissingInput, match="tables"):
        XT.run(r, tmp_path)
    with pytest.raises(MissingInput, match="tables"):
        LV.run(r, tmp_path)
