"""Stage `budget` (gate M6) on small synthetic readings with planted effects."""
from __future__ import annotations

import numpy as np
import pytest

from obsflood.r12 import budget as BG
from obsflood.r12 import calib as CB
from obsflood.r12 import decide as D
from obsflood.r12 import events as E
from obsflood.r12 import mixed as MX
from obsflood.r12 import units as U


def _reading(rng, chips, size, shifts, name="e"):
    """An event of `chips` chips of size x size pixels whose labels follow sigmoid(u + shift of the chip)."""
    labs, zs = [], []
    for c in range(chips):
        u = rng.normal(-0.5, 2.0, (size, size)).astype(np.float32)
        labs.append((rng.random((size, size)) < D.sigmoid(u + shifts[c])).astype(np.uint8))
        zs.append(u[None])
    ev = E.Event(name, "s", 0, name, "set", [str(c) for c in range(chips)], np.full((chips, 4), np.nan))
    arrays = U.summarise(E.Arrays(ev, labs, zs), [CB.View(0, 0.0, 1.0, 0)], 20.0)
    return U.EventUnits(ev, 3, arrays).target()


def _planted(rng, n, chips, size, event_sd, chip_sd, mean, tag):
    return [_reading(rng, chips, size, rng.normal(mean, event_sd) + rng.normal(0, chip_sd, chips), name=f"{tag}{i}")
            for i in range(n)]


def _fold(train, test, comp, sizes, draws=300):
    """The held-out units of one fabricated fold, per unit label: what budget._scope collects."""
    groups = lambda rd: BG.unit_index(rd.event, len(rd.n), sizes)
    stats = lambda rd, i: BG.reading_budget(rd, comp, groups(rd), np.random.default_rng(i), draws)
    centre = BG.centres([stats(rd, i) for i, rd in enumerate(train)])
    held: dict = {}
    for i, rd in enumerate(test):
        for lab, st in stats(rd, 10_000 + i).items():
            held.setdefault(lab, []).append(BG.centred(st, centre[lab]))
    return held, centre


def _spread(part):
    pool = lambda key, mod=None: np.concatenate([e[key] if mod is None else e[key][mod] for e in part])
    return BG.spread(pool("resid"), {m: pool("square", m) for m in BG.LADDER}, {m: pool("var", m) for m in BG.LADDER})


def test_planted_components_are_predicted_and_independent_pixels_are_far_too_narrow():
    rng = np.random.default_rng(3)
    train = _planted(rng, 90, 6, 24, 0.6, 0.4, 0.3, "a")
    test = _planted(rng, 90, 6, 24, 0.6, 0.4, 0.3, "b")
    comp, info = MX.fit_components(train, 0.25, 1.0)
    held, centre = _fold(train, test, comp, [1, 2])
    whole = _spread(held[BG.EVENT])
    assert whole["units"] == 90 and abs(centre[BG.EVENT]["score"]) > 0.05          # the planted mean offset shows
    ratio = {m: v["ratio"] for m, v in whole["models"].items()}
    assert 0.8 < ratio[BG.FULL] < 1.25, ratio
    assert ratio[BG.PIXELS] < 0.2 and ratio[BG.BLOCK] < ratio[BG.CHIP] < ratio[BG.FULL], ratio
    assert 0.7 < whole["models"][BG.FULL]["ratio_robust"] < 1.4
    assert BG.judge(whole["models"][BG.FULL]["predicted"], whole["observed"]) is True
    assert BG.judge(whole["models"][BG.PIXELS]["predicted"], whole["observed"]) is False
    # without the centre the observed root mean square would hold the mean offset, which no variance predicts
    raw = np.concatenate([e["score"] for e in held[BG.EVENT]])
    assert np.sqrt(np.mean(raw ** 2)) > whole["observed"]
    lo, hi = BG.ratio_interval(np.concatenate([e["square"][BG.FULL] for e in held[BG.EVENT]]),
                               np.concatenate([e["resid"] for e in held[BG.EVENT]]), list(range(90)),
                               np.random.default_rng(0), 300)
    assert lo < ratio[BG.FULL] < hi and hi - lo < 0.6


def test_the_event_component_is_a_floor_of_the_scaling_law():
    rng = np.random.default_rng(4)
    train = _planted(rng, 12, 16, 16, 0.6, 0.4, 0.0, "a")
    test = _planted(rng, 12, 16, 16, 0.6, 0.4, 0.0, "b")
    sizes = [1, 4, 16]
    pred = {}
    for key, comp in (("event", U.Components(0.36, 0.16, 0.0)), ("none", U.Components(0.0, 0.16, 0.0)),
                      ("only", U.Components(0.36, 0.0, 0.0))):
        held, _ = _fold(train, test, comp, sizes)
        assert [len(held[m][0]["index"]) for m in sizes] == [16, 4, 1]              # full groups only
        pred[key] = {m: _spread(held[m])["models"][BG.FULL]["variance_only"] for m in sizes + [BG.EVENT]}
    with_event, none, only = pred["event"], pred["none"], pred["only"]
    assert with_event[16] > 0.95 * only[16] and with_event[16] > 0.6 * with_event[1]   # the floor: the event part
    assert none[1] > 1.6 * none[4] > 1.6 * 1.6 * none[16]                               # no floor: keeps falling
    assert none[16] < 0.4 * with_event[16]
    assert with_event[BG.EVENT] == pytest.approx(with_event[16])                         # 16 chips are the event


def test_gate_rule_on_hand_made_numbers():
    assert BG.judge(1.0, 1.0) is True and BG.judge(1.2, 1.0) is True and BG.judge(0.8, 1.0) is True
    assert BG.judge(1.21, 1.0) is False and BG.judge(0.79, 1.0) is False and BG.judge(0.05, 1.0) is False
    assert BG.judge(float("nan"), 1.0) is None and BG.judge(1.0, 0.0) is None and BG.judge(1.0, float("inf")) is None
    assert BG.judge(1.3, 1.0, tolerance=0.5) is True
    assert BG.robust_sd(np.random.default_rng(0).normal(0, 2.0, 20000)) == pytest.approx(2.0, rel=0.03)
    assert np.isnan(BG.robust_sd([])) and np.isnan(BG.spread(np.zeros(0), {"m": np.zeros(0)}, {"m": np.zeros(0)})["observed"])


def test_the_full_model_is_the_simulation_of_the_stage_mixed_and_the_shares_add_up():
    rng = np.random.default_rng(5)
    rd = _reading(rng, 6, 32, rng.normal(0, 0.4, 6))
    f = BG.block_factors(rd)
    assert f.shape == (6,) and ((f > 0) & (f <= 1)).all() and np.allclose(1 / f, np.isfinite(rd.bvar).sum(1), rtol=0.3)
    comp = U.Components(0.3, 0.2, 0.5, 0.1)
    groups = BG.unit_index(rd.event, 6, [2, 4])
    assert groups[2].shape == (3, 2) and groups[4].shape == (1, 4) and groups[BG.EVENT].shape == (1, 6)
    models = BG.NESTED + (BG.NO_BLOCK, BG.NO_CHIP)
    st = BG.reading_budget(rd, comp, groups, np.random.default_rng(1), 4000, models=models)
    sim = U.simulate_chip_areas(rd.tables(), comp, np.random.default_rng(1), 4000)
    assert np.sqrt(st[BG.EVENT]["var"][BG.FULL][0]) == pytest.approx(U.log_area_sd(sim), rel=1e-9)
    assert st[2]["var"][BG.FULL] == pytest.approx(U.log_area_sd(sim, list(groups[2])) ** 2, rel=1e-9)
    assert st[BG.EVENT]["var_pixels"][0] == pytest.approx(rd.spq.sum() / (rd.pred + 1) ** 2)
    sh = BG.shares({m: st[BG.EVENT]["var"][m] for m in models})
    parts = [sh[c]["share"] for c in BG.REMOVED]
    assert all(0 < p < 1 for p in parts) and sh["event"]["share"] > 0.7 and abs(sh["not attributed"]["share"]) < 0.1
    assert sum(parts) + sh["not attributed"]["share"] == pytest.approx(1.0)
