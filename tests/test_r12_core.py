"""Round 12, shared layer: views, the calibration numerics, the run context and the stage wiring."""
from __future__ import annotations

import numpy as np
import pytest

from obsflood.r12 import calib as CB
from obsflood.r12 import decide as D
from obsflood.r12 import events as E
from obsflood.r12.core import R12, Scope, passed, rng_for
from obsflood.r12.stages import ANALYSIS, CHECKS, DATA, ENGINE, NEEDS, ORDER, SCOPE_STAGES, SECTIONS, SOFT, STAGES


def test_inner_index_is_a_bijection_onto_the_other_folds():
    k = 5
    for f in range(k):
        seen = sorted(E.inner_index(f, g, k) for g in range(k) if g != f)
        assert seen == list(range(1, k))
    with pytest.raises(ValueError):
        E.inner_index(2, 2, k)


def test_fit_offset_recovers_a_planted_offset_and_returns_the_prior_without_data():
    rng = np.random.default_rng(0)
    u = rng.normal(0, 2, 20000)
    y = rng.random(u.size) < D.sigmoid(u + 0.8)
    a, var = CB.fit_offset(u, y, 0.0, 5.0)
    assert abs(a - 0.8) < 0.08 and 0 < var < 0.01
    assert CB.fit_offset(np.zeros(0), np.zeros(0), 0.3, 2.0) == (0.3, 4.0)


def test_fit_offset_is_shrunk_by_a_tight_prior_and_weights_count_as_repeats():
    rng = np.random.default_rng(1)
    u = rng.normal(0, 1, 50)
    y = rng.random(50) < D.sigmoid(u + 2.0)
    wide, _ = CB.fit_offset(u, y, 0.0, 10.0)
    tight, _ = CB.fit_offset(u, y, 0.0, 0.1)
    assert abs(tight) < abs(wide)
    doubled, _ = CB.fit_offset(np.r_[u, u], np.r_[y, y], 0.0, 10.0)
    weighted, _ = CB.fit_offset(u, y, 0.0, 10.0, weight=np.full(50, 2.0))
    assert abs(doubled - weighted) < 1e-6


def test_nested_sd_separates_between_and_within():
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(200), 10)
    values = rng.normal(0, 1.5, 200)[groups] + rng.normal(0, 0.5, groups.size)
    between, within = CB.nested_sd(values, groups.astype(str))
    assert abs(within - 0.5) < 0.05 and abs(between - np.hypot(1.5, 0.5 / np.sqrt(10))) < 0.15


def test_views_of_a_target_and_of_a_training_event():
    fc = lambda cut: CB.FoldCal({"a": cut}, cut + 1, 2.0, 0.1, 0.0, 1.0, 0.5, 0.5, 10)
    cal = CB.Calib(3, {0: fc(0.0), 1: fc(1.0), 2: fc(2.0)})
    ev = E.Event("e", "a", 1, "g", "s", ["c"], np.full((1, 4), np.nan))
    t = cal.target(ev)
    assert (t.view, t.cut, t.fold) == (0, 1.0, 1)
    tr = cal.training(ev, 2)
    assert (tr.view, tr.cut, tr.fold) == (E.inner_index(1, 2, 3), 2.0, 2)
    other = E.Event("e", "unknown", 1, "g", "s", ["c"], np.full((1, 4), np.nan))
    assert cal.target(other).cut == 2.0                      # the global cut of its fold
    ref = E.Event("r", "a", -1, "g", "s", ["c"], np.full((1, 4), np.nan))
    assert (cal.target(ref).view, cal.target(ref).cut) == (0, 1.0)
    z = np.stack([np.full((2, 2), 3.0), np.zeros((2, 2)), np.zeros((2, 2))]).astype(np.float32)
    assert np.allclose(t.u(z), 1.0)
    with pytest.raises(Exception):
        CB.View(5, 0.0, 1.0, 0).u(z)


def test_wiring_is_consistent():
    assert set(STAGES) == set(ORDER) and len(set(ORDER)) == len(ORDER)
    assert ORDER == DATA + ANALYSIS and set(SCOPE_STAGES) < set(DATA)
    assert ANALYSIS == ("scale", "headroom", "naive", "conformal", "mixed", "tables", "intervals", "budget", "labels",
                        "sealed", "assisted", "extent", "levels", "explain", "design", "physics", "preflight", "confirm",
                        "noise", "dropout", "posthoc", "wilson", "figures")
    for wiring in (NEEDS, SOFT):                                  # hard and soft dependencies run before their stage
        for stage, deps in wiring.items():
            assert stage in STAGES and set(deps) <= set(STAGES), stage
            assert ORDER.index(stage) > max(ORDER.index(d) for d in deps), stage
    assert {"base", "calib", "fbase", "fcalib", "base_s1", "fcalib_arch", "base_source", "calib_time"} <= set(SCOPE_STAGES)
    assert all(NEEDS[s] for s in SCOPE_STAGES) and set(NEEDS) == set(ORDER) - {"env"}
    assert set(R12.STAGE_MODULES) <= set(STAGES) | {"calib", "hazards"}
    assert set(SECTIONS) >= set(STAGES) - {"env"}
    assert set(CHECKS) <= set(ANALYSIS)
    assert sorted(" ".join(CHECKS.values()).replace("(intervals)", "").split()) == sorted(
        ["B0", "D1", "B1", "B1", "B2", "B3", "B4", "B5", "M1", "M2", "M3", "M4", "M5", "M6", "P0", "R1", "R2", "R3",
         "R4", "R5", "R6", "R7", "R8", "C0", "C1", "C2", "C3", "R9", "R10", "E1", "R11"])
    assert ENGINE.plan(["labels"]) == ["labels"] and ENGINE.plan(None) == list(ORDER)
    for removed in ("zero", "refine", "prompt", "human", "certify"):         # the stages round 12 does not have
        assert removed not in STAGES
        with pytest.raises(ValueError):
            ENGINE.plan([removed])


def test_verdict_words_and_seeded_generators():
    assert passed({"verdict": "indicative_pass"}) is True and passed({"verdict": "fail"}) is False
    assert passed({"status": "done"}) is None
    a, b = rng_for(0, "x", 1).random(3), rng_for(0, "x", 1).random(3)
    assert np.array_equal(a, b) and not np.array_equal(a, rng_for(0, "x", 2).random(3))
    assert Scope().name == "flood"


def test_stage_settings_read_the_round_section_only():
    """`labels` is also a top-level section of the shared configuration; a stage must not inherit it."""
    r = R12(cfg={"labels": {"cems": {}, "dprime": {}}, "r12": {"labels": {"draws": 7}}}, runs_root=None)
    assert r.stage_settings("labels", {"draws": 200, "budgets": [0]}) == {"draws": 7, "budgets": [0]}
    r = R12(cfg={"labels": {"cems": {}}, "r12": {}}, runs_root=None)
    assert r.stage_settings("labels", {"draws": 200}) == {"draws": 200}
    with pytest.raises(ValueError):
        R12(cfg={"r12": {"labels": {"nope": 1}}}, runs_root=None).stage_settings("labels", {"draws": 200})
