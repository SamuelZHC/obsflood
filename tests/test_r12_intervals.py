"""Round 12, the event-level intervals: planted-effect tests of the methods (methods.py), of the event table and its
readings (tables.py), of `run_table` on a fabricated table and of the gate rules (intervals.py).

Coverage is tested against the binomial error of the simulation, not against a loose guess: with R repetitions of n
calibration and m tested events the mean coverage of a conformal interval has variance
p (1 - p) / (R m) + p (1 - p) / (R (n + 2)) (the second term: the coverage of one calibration set is a Beta
variable); `tolerance` is four standard deviations of that."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as st

from obsflood.io import save_npz
from obsflood.r12 import base as B
from obsflood.r12 import calib as CB
from obsflood.r12 import events as E
from obsflood.r12 import intervals as IV
from obsflood.r12 import methods as M
from obsflood.r12 import tables as TB
from obsflood.r12 import units as U
from obsflood.r12.core import DataProblem, MissingInput

LEVEL = 0.9
SETTINGS = {**IV.DEFAULTS, "inner_folds": 3,
            "boosting": {"n_estimators": 20, "max_depth": 2, "learning_rate": 0.1, "min_samples_leaf": 2}}


def tolerance(reps: int, n_cal: int, n_test: int, level: float = LEVEL, sds: float = 4.0) -> float:
    p = level
    return sds * math.sqrt(p * (1 - p) / (reps * n_test) + p * (1 - p) / (reps * (n_cal + 2)))


def covered(s, lo, hi) -> np.ndarray:
    return (lo <= s) & (s <= hi)


# ------------------------------------------------------------------------------------------- ranks and scores
def test_tail_ranks_are_the_finite_sample_conformal_ranks():
    assert M.tail_ranks(19, 0.9) == (1, 19)                 # the smallest n with two finite bounds at 90 %
    assert M.tail_ranks(18, 0.9) == (0, 19)                 # 19 > 18: no finite bound on either side
    assert M.tail_ranks(99, 0.9) == (5, 95)
    assert M.tail_ranks(100, 0.9) == (5, 96)                # floor(5.05), ceil(95.95)
    assert M.tail_ranks(9, 0.8) == (1, 9) and M.tail_ranks(3, 0.5) == (1, 3)
    for n in range(1, 200):                                 # the guarantee: (hi - lo) / (n + 1) >= level
        for level in (0.5, 0.8, 0.9, 0.95):
            lo, hi = M.tail_ranks(n, level)
            assert 0 <= lo < hi <= n + 1 and (hi - lo) / (n + 1) >= level - 1e-12
            assert lo == sum(1 for r in range(1, n + 1) if r / (n + 1) <= (1 - level) / 2 + 1e-12)


def test_tails_take_the_exact_order_statistics_and_are_infinite_when_n_is_too_small():
    values = np.array([[7.0, 1.0, 5.0, 3.0, 9.0, 2.0, 8.0, 4.0, 6.0], [70.0, 10, 50, 30, 90, 20, 80, 40, 60]])
    lo, hi = M.tails(values, 0.8)                           # ranks 1 and 9 of 9
    assert lo.tolist() == [1.0, 10.0] and hi.tolist() == [9.0, 90.0]
    lo, hi = M.tails(values, 0.5)                           # floor(10 * 0.25) = 2, ceil(10 * 0.75) = 8
    assert lo.tolist() == [2.0, 20.0] and hi.tolist() == [8.0, 80.0]
    lo, hi = M.tails(values, 0.9)                           # floor(0.5) = 0 and ceil(9.5) = 10 > 9
    assert np.isneginf(lo).all() and np.isposinf(hi).all() and lo.shape == (2,)
    lo, hi = M.tails(np.arange(1.0, 20.0)[None, :], 0.9)
    assert (lo[0], hi[0]) == (1.0, 19.0)
    lo, hi = M.tails(np.arange(1.0, 19.0)[None, :], 0.9)
    assert np.isneginf(lo[0]) and np.isposinf(hi[0])


def test_symmetric_takes_the_ceil_rank_of_the_absolute_score():
    s = np.array([-5.0, 1.0, -2.0, 3.0, 4.0, -6.0, 7.0, -8.0, 9.0])
    lo, hi = M.symmetric(s, 3, 0.8)                         # ceil(10 * 0.8) = 8: the 8th smallest |s|
    assert lo.tolist() == [-8.0] * 3 and hi.tolist() == [8.0] * 3
    lo, hi = M.symmetric(s, 2, 0.9)                         # ceil(9) = 9
    assert hi.tolist() == [9.0, 9.0]
    lo, hi = M.symmetric(s, 1, 0.95)                        # ceil(9.5) = 10 > 9
    assert np.isinf(hi[0]) and np.isinf(lo[0])


def test_score_start_and_the_round_trip_to_area():
    n = np.array([1e6, 1e6, 50.0])
    assert M.start(n, 0.0).tolist() == [1.0, 1.0, 1.0]
    assert M.start(n, 1e-4).tolist() == [100.0, 100.0, 1.0]            # never below one pixel
    pred, true = np.array([200.0, 0.0, 10.0]), np.array([50.0, 30.0, 10.0])
    for kappa in (0.0, 1e-4, 1e-2):
        c = M.start(n, kappa)
        s = M.score(true, pred, c)
        assert np.allclose(s, np.log((true + c) / (pred + c)))
        lo, hi = M.to_area(pred, c, s, s, n)
        assert np.allclose(lo, true) and np.allclose(hi, true)          # the score bound of an event is its area
    c = np.ones(3)
    lo, hi = M.to_area(pred, c, np.full(3, -np.inf), np.full(3, np.inf), n)
    assert lo.tolist() == [0.0, 0.0, 0.0] and hi.tolist() == n.tolist()  # an unbounded score interval is [0, N]
    lo, hi = M.to_area(pred, c, np.full(3, -20.0), np.full(3, 20.0), n)
    assert lo.tolist() == [0.0, 0.0, 0.0] and hi.tolist() == n.tolist()  # clipped, not negative, not beyond N
    lo, hi = M.to_area(np.array([100.0]), np.array([1.0]), np.array([-0.5]), np.array([0.5]), np.array([1e6]))
    assert lo[0] == pytest.approx(101 * math.exp(-0.5) - 1) and hi[0] == pytest.approx(101 * math.exp(0.5) - 1)


def test_inner_folds_hold_whole_groups_are_balanced_and_depend_on_the_key():
    groups = [f"g{i // 3}" for i in range(60)]              # 20 groups of 3 events
    f = M.inner_folds(groups, 5, 0, "flood", 1)
    assert all(len({f[i] for i in range(60) if groups[i] == g}) == 1 for g in set(groups))
    assert sorted(np.bincount(f).tolist()) == [12] * 5
    assert np.array_equal(f, M.inner_folds(groups, 5, 0, "flood", 1))
    assert not np.array_equal(f, M.inner_folds(groups, 5, 0, "flood", 2))
    assert set(M.inner_folds(["a", "a", "b", "c"], 5).tolist()) == {0, 1, 2}        # capped at the groups
    assert set(M.inner_folds(["a", "b", "c", "d"], 1).tolist()) == {0, 1}           # never fewer than two


# ------------------------------------------------------------------------------------------- models
def test_ridge_recovers_planted_coefficients_and_predicts_the_mean_without_columns():
    rng = np.random.default_rng(0)
    x = rng.normal(0, [1.0, 5.0, 0.2], (800, 3))
    y = 2.0 + 3.0 * x[:, 0] - 0.4 * x[:, 1] + 0.01 * rng.normal(size=800)
    m = M.Ridge(x, y)
    assert m.alpha == 0.1                                   # a strong signal: the weakest penalty
    assert np.allclose(m.coef / m.sd, [3.0, -0.4, 0.0], atol=0.02)      # back on the scale of the columns
    new = rng.normal(0, [1.0, 5.0, 0.2], (50, 3))
    assert np.allclose(m.predict(new), 2.0 + 3.0 * new[:, 0] - 0.4 * new[:, 1], atol=0.03)
    none = M.Ridge(np.zeros((40, 0)), y[:40])
    assert np.allclose(none.predict(np.zeros((7, 0))), y[:40].mean()) and math.isnan(none.alpha)
    two = M.Ridge(x[:2], y[:2])                             # fewer than three rows: the mean
    assert np.allclose(two.predict(new), y[:2].mean())
    flat = M.Ridge(np.c_[x[:, 0], np.full(800, 4.0)], y)    # a constant column is dropped, not divided by zero
    assert flat.coef[1] == 0.0 and np.isfinite(flat.predict(np.c_[new[:, 0], np.full(50, 9.0)])).all()


def test_ridge_predictions_do_not_extrapolate_beyond_the_fitting_range():
    rng = np.random.default_rng(20)
    n = 200
    x = np.c_[rng.normal(size=n), 0.105 + 1e-5 * rng.normal(size=n)]     # the second column hardly varies
    y = 2.0 * x[:, 0] + 3e4 * (x[:, 1] - 0.105) + 0.01 * rng.normal(size=n)
    m = M.Ridge(x, y)
    assert m.keep.all() and abs(m.coef[1]) > 0.2                         # it is used: 0.3 score units per sd
    assert np.array_equal(m.lo, x.min(0)) and np.array_equal(m.hi, x.max(0))
    assert np.allclose(m.predict(x), m.mean + ((x - m.mu) / m.sd) @ m.coef)          # inside the range: unchanged
    at = np.array([[0.0, 0.105]])
    shifted = at + [[0.0, 0.01]]                                         # a small shift: a thousand of its sd
    top = np.array([[0.0, x[:, 1].max()]])
    assert abs(((shifted - m.mu) / m.sd) @ m.coef)[0] > 100.0            # what an unclipped model would say
    assert m.predict(shifted)[0] == pytest.approx(m.predict(top)[0])     # what the range allows, and no more
    assert abs(m.predict(shifted)[0] - m.predict(at)[0]) < 1.5
    assert m.predict(at - [[0.0, 5.0]])[0] == pytest.approx(m.predict(np.array([[0.0, x[:, 1].min()]]))[0])
    far = m.predict(np.array([[1e6, 0.105], [-1e6, 0.105]]))             # the same for an ordinary column
    assert far[0] == pytest.approx(m.predict(np.array([[x[:, 0].max(), 0.105]]))[0])
    assert y.min() - 1.0 < far[1] < far[0] < y.max() + 1.0
    ls = M.LocationScale.fit(x, y)                                       # the scale model inherits it
    assert ls.location(shifted)[0] == pytest.approx(ls.location(top)[0])
    assert ls.bounds[0] <= ls.sigma(shifted)[0] <= ls.bounds[1]


def test_ridge_leave_one_out_error_is_exact_and_picks_a_strong_penalty_for_noise():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(25, 4)), rng.normal(size=25)
    z = (x - x.mean(0)) / x.std(0)
    direct = {}
    for alpha in M.RIDGE_ALPHAS:                            # brute force: refit without each row (fixed scaling)
        err = []
        for i in range(25):
            keep = np.arange(25) != i
            zc = z[keep] - z[keep].mean(0)
            beta = np.linalg.solve(zc.T @ zc + alpha * np.eye(4), zc.T @ (y[keep] - y[keep].mean()))
            err.append(y[i] - y[keep].mean() - (z[i] - z[keep].mean(0)) @ beta)
        direct[alpha] = float(np.mean(np.square(err)))
    assert M.Ridge(x, y).alpha == min(direct, key=direct.get)
    noise, signal = [], []
    for seed in range(40):
        g = np.random.default_rng(100 + seed)
        x = g.normal(size=(30, 8))
        noise.append(M.Ridge(x, g.normal(size=30)).alpha)
        signal.append(M.Ridge(x, x @ np.arange(1.0, 9.0) + 0.1 * g.normal(size=30)).alpha)
    assert np.mean(np.array(noise) == 100.0) > 0.7 and set(signal) == {0.1}


def test_location_scale_recovers_a_planted_scale_and_does_not_extrapolate_it():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(3000, 1))
    s = 0.5 * x[:, 0] + 0.2 * np.exp(0.7 * x[:, 0]) * rng.normal(size=3000)
    m = M.LocationScale.fit(x, s)
    ratio = m.sigma(np.array([[1.0]])) / m.sigma(np.array([[-1.0]]))
    # planted exp(1.4) = 4.1; the floor under the log residual and the ridge penalty pull the fit towards 1
    assert 2.8 < ratio[0] < 4.4
    assert m.location(np.array([[1.0], [-1.0]])) == pytest.approx([0.5, -0.5], abs=0.05)
    far = m.sigma(np.array([[50.0], [-50.0]]))
    assert far[0] == pytest.approx(m.bounds[1]) and far[1] == pytest.approx(m.bounds[0])
    fitted = np.exp(m.log_sigma.predict(x))
    assert m.bounds == pytest.approx((np.quantile(fitted, 0.05), np.quantile(fitted, 0.95)))
    plain = M.LocationScale.fit(x, s, location=False, scale=False)
    assert np.array_equal(plain.location(x[:5]), np.zeros(5)) and np.array_equal(plain.sigma(x[:5]), np.ones(5))


def test_descriptors_are_what_the_contract_lists():
    d = M.descriptors(pred=[99.0], spq=[9.0], hard=[49.0], margin=[100.0], chip_sd=[0.3], chips=[8],
                      pixels=[1000.0], c=np.array([1.0]))
    assert set(d) == set(M.FEATURES)
    assert d["log_share"][0] == pytest.approx(math.log(100 / 1000)) and d["log_pixels"][0] == pytest.approx(math.log(1000))
    assert d["log_chips"][0] == pytest.approx(math.log(8)) and d["ambiguity"][0] == pytest.approx(math.log(10 / 100))
    assert d["soft_hard"][0] == pytest.approx(math.log(100 / 50)) and d["margin"][0] == pytest.approx(0.1)
    assert d["patchiness"][0] == 0.3
    x = M.matrix(d, ["margin", "patchiness"])
    assert x.shape == (1, 2) and x[0].tolist() == [pytest.approx(0.1), 0.3] and M.matrix(d, []).shape == (1, 0)
    assert set(M.FEATURES.values()) == {"area", "pixel uncertainty", "spatial"}
    # the spread over the cross-fitted views is not a descriptor (contract, section 9, change 1)
    import inspect
    assert "views" not in M.FEATURES and "views" not in d and len(M.FEATURES) == 7
    assert not [n for n in inspect.signature(M.descriptors).parameters if "view" in n or "member" in n]


# ------------------------------------------------------------------------------------------- cross-validation+
def test_two_sided_is_cv_plus_without_a_model():
    rng = np.random.default_rng(3)
    s, x, xt = rng.normal(size=57), rng.normal(size=(57, 3)), rng.normal(size=(11, 3))
    fold = M.inner_folds([f"g{i}" for i in range(57)], 5)
    for level in (0.5, 0.8, 0.9):
        lo, hi = M.two_sided(s, 11, level)
        lo2, hi2, models = M.cv_plus(x, s, fold, xt, level, location=False, scale=False)
        assert np.array_equal(lo, lo2) and np.array_equal(hi, hi2) and len(models) == 5
        ranks = M.tail_ranks(57, level)
        assert lo[0] == np.sort(s)[ranks[0] - 1] and hi[0] == np.sort(s)[ranks[1] - 1]


def test_cv_plus_uses_for_every_candidate_the_model_that_did_not_see_its_event():
    """A direct reconstruction: candidate i is m_{-j(i)}(x) + sigma_{-j(i)}(x) e_i with the model fitted without
    the inner fold j(i) of calibration event i. An event with an absurd score must not move its own residual
    model: its residual stays absurd (a model that had seen it would have absorbed part of it)."""
    rng = np.random.default_rng(4)
    n = 40
    x, xt = rng.normal(size=(n, 2)), rng.normal(size=(6, 2))
    s = x[:, 0] + 0.1 * rng.normal(size=n)
    s[7] += 50.0
    fold = np.arange(n) % 4
    cand = np.zeros((6, n))
    for i in range(n):
        keep = fold != fold[i]
        m = M.LocationScale.fit(x[keep], s[keep])
        e = (s[i] - m.location(x[i:i + 1])[0]) / m.sigma(x[i:i + 1])[0]
        cand[:, i] = m.location(xt) + m.sigma(xt) * e
    lo, hi, _ = M.cv_plus(x, s, fold, xt, 0.8)
    want_lo, want_hi = M.tails(cand, 0.8)
    assert np.allclose(lo, want_lo) and np.allclose(hi, want_hi)
    keep = fold != fold[7]
    own = M.Ridge(x[keep], s[keep])
    assert abs(s[7] - own.predict(x[7:8])[0]) > 45.0         # the left-out residual keeps the planted 50


def _simulate(reps, n_cal, n_test, draw, seed=0):
    """Mean coverage and median width (score units) of the model-free and the model-based intervals over `reps`
    exchangeable draws; `draw(rng, n)` returns (descriptors, scores)."""
    out: dict[str, list] = {}
    for rep in range(reps):
        rng = np.random.default_rng([seed, rep])
        x, s = draw(rng, n_cal + n_test)
        xc, sc, xt, stest = x[:n_cal], s[:n_cal], x[n_cal:], s[n_cal:]
        fold = M.inner_folds([f"g{i}" for i in range(n_cal)], 5, rep)
        res = {"symmetric": M.symmetric(sc, n_test, LEVEL), "two-sided": M.two_sided(sc, n_test, LEVEL),
               "location": M.cv_plus(xc, sc, fold, xt, LEVEL, scale=False)[:2],
               "location-scale": M.cv_plus(xc, sc, fold, xt, LEVEL)[:2]}
        for name, (lo, hi) in res.items():
            out.setdefault(name, []).append((covered(stest, lo, hi).mean(), np.median(hi - lo)))
    return {k: np.mean(np.array(v), axis=0) for k, v in out.items()}


def test_marginal_coverage_is_nominal_under_exchangeability():
    """n = 99 calibration events: the two-sided ranks are 5 and 95 of 100, so the expected coverage is exactly
    90 %; the symmetric rank is 90 of 100. The model-based intervals are cross-validation+ and may over-cover by
    the price of fitting on four fifths of the events (allowed: two points)."""
    reps, n_cal, n_test = 150, 99, 60
    tol = tolerance(reps, n_cal, n_test)
    assert tol < 0.02

    def draw(rng, n):
        x = rng.normal(size=(n, 3))
        return x, 0.3 * x[:, 0] + 0.3 * np.exp(0.4 * x[:, 1]) * rng.standard_t(5, n) - 0.2
    got = _simulate(reps, n_cal, n_test, draw)
    for name in ("symmetric", "two-sided"):
        assert abs(got[name][0] - LEVEL) < tol, (name, got[name], tol)
    for name in ("location", "location-scale"):
        assert LEVEL - tol < got[name][0] < LEVEL + tol + 0.02, (name, got[name], tol)


def test_started_log_and_by_predicted_share_cover_on_areas():
    """The whole chain on areas (score, bounds, back to area, clipping) for T and TM, with a third of the events
    holding almost no hazard: coverage of the labelled area within the binomial tolerance."""
    reps, n_cal, n_test = 150, 99, 60
    tol = tolerance(reps, n_cal, n_test)
    cov = {"T": [], "TM": []}
    for rep in range(reps):
        rng = np.random.default_rng([5, rep])
        n = n_cal + n_test
        pixels = rng.integers(2e5, 4e6, n).astype(float)
        share = np.exp(rng.normal(-5, 2, n)).clip(1e-7, 0.5)
        pred = pixels * share
        true = np.round(pred * np.exp(0.4 * rng.normal(size=n)) + 30 * rng.exponential(size=n) * (rng.random(n) < 0.3))
        a, p, nn = true[:n_cal], pred[:n_cal], pixels[:n_cal]
        fold = M.inner_folds([f"g{i}" for i in range(n_cal)], 5, rep)
        kappa, _ = M.choose_start(a, p, nn, fold, LEVEL)
        c, ct = M.start(nn, kappa), M.start(pixels[n_cal:], kappa)
        s = M.score(a, p, c)
        lo, hi = M.to_area(pred[n_cal:], ct, *M.two_sided(s, n_test, LEVEL), pixels[n_cal:])
        cov["T"].append(covered(true[n_cal:], lo, hi).mean())
        lo, hi, _ = M.mondrian(s, p / nn, pred[n_cal:] / pixels[n_cal:], LEVEL)
        lo, hi = M.to_area(pred[n_cal:], ct, lo, hi, pixels[n_cal:])
        cov["TM"].append(covered(true[n_cal:], lo, hi).mean())
    assert abs(np.mean(cov["T"]) - LEVEL) < tol + 0.01, (np.mean(cov["T"]), tol)    # the start is chosen on the data
    # 33 calibration events per tercile: ranks 1 and 33 of 34, expected coverage 32 / 34
    assert abs(np.mean(cov["TM"]) - 32 / 34) < tolerance(reps, 33, n_test) + 0.01, np.mean(cov["TM"])


def test_quantile_regressions_cover():
    reps, n_cal, n_test = 24, 119, 200
    cov = {"linear": [], "boosting": []}
    for rep in range(reps):
        rng = np.random.default_rng([6, rep])
        n = n_cal + n_test
        x = rng.normal(size=(n, 2))
        s = 0.4 * x[:, 0] + 0.3 * np.exp(0.5 * x[:, 1]) * rng.normal(size=n)
        fold = M.inner_folds([f"g{i}" for i in range(n_cal)], 5, rep)
        for kind in cov:
            lo, hi = M.quantile_cv_plus(x[:n_cal], s[:n_cal], fold, x[n_cal:], LEVEL, kind, SETTINGS["boosting"], 0)
            cov[kind].append(covered(s[n_cal:], lo, hi).mean())
    tol = tolerance(reps, n_cal, n_test)
    for kind, v in cov.items():                              # CV+ of a conformalised band: at least nominal, a
        assert LEVEL - tol < np.mean(v) < LEVEL + tol + 0.04, (kind, np.mean(v), tol)   # few points above


def test_quantile_cv_plus_ranks_on_a_hand_made_case():
    """Constant descriptors: both fitted quantiles are constants, and the bounds are order statistics of
    q_lo - E_i and q_hi + E_i at the ranks floor((n + 1)(1 - level)) and ceil((n + 1) level)."""
    rng = np.random.default_rng(7)
    n = 39
    s = rng.normal(size=n)
    x, xt = np.zeros((n, 1)), np.zeros((3, 1))
    fold = np.arange(n) % 3
    lo, hi = M.quantile_cv_plus(x, s, fold, xt, 0.8, "linear", {}, 0)
    lo_c, hi_c = np.zeros(n), np.zeros(n)
    for j in range(3):
        out = fold == j
        a, b = sorted(_pinball_constant(s[~out], q) for q in (0.1, 0.9))
        e = np.maximum(a - s[out], s[out] - b)
        lo_c[out], hi_c[out] = a - e, b + e
    assert math.floor(40 * 0.2 + 1e-12) == 8 and math.ceil(40 * 0.8 - 1e-12) == 32
    assert lo == pytest.approx(np.full(3, np.sort(lo_c)[8 - 1]), abs=1e-6)
    assert hi == pytest.approx(np.full(3, np.sort(hi_c)[32 - 1]), abs=1e-6)
    lo, hi = M.quantile_cv_plus(x[:8], s[:8], fold[:8], xt, 0.9, "linear", {}, 0)      # floor(0.9) = 0, ceil(8.1) = 9
    assert np.isneginf(lo).all() and np.isposinf(hi).all()


def _pinball_constant(values: np.ndarray, q: float) -> float:
    """The constant the linear quantile regression fits without a slope (a minimiser of the pinball loss; the
    solver returns a data point)."""
    from sklearn.linear_model import QuantileRegressor
    return float(QuantileRegressor(quantile=q, alpha=0.0, solver="highs").fit(np.zeros((len(values), 1)), values)
                 .predict(np.zeros((1, 1)))[0])


def test_a_planted_bias_narrows_the_location_interval():
    def draw(rng, n):
        x = rng.normal(size=(n, 2))
        return x, 0.8 * x[:, 0] + 0.2 * rng.normal(size=n)
    reps, n_cal, n_test = 60, 99, 60
    got = _simulate(reps, n_cal, n_test, draw, seed=8)
    tol = tolerance(reps, n_cal, n_test)
    assert abs(got["two-sided"][0] - LEVEL) < tol and LEVEL - tol < got["location"][0] < LEVEL + tol + 0.02
    # the spread drops from sqrt(0.8^2 + 0.2^2) = 0.82 to 0.2: a factor four, less the cost of the fit
    assert got["location"][1] < 0.35 * got["two-sided"][1], got


def test_a_planted_scale_makes_location_scale_narrower_than_location_at_equal_coverage():
    def draw(rng, n):
        x = rng.normal(size=(n, 2))
        return x, 0.3 * x[:, 0] + 0.2 * np.exp(0.9 * x[:, 1]) * rng.normal(size=n)
    reps, n_cal, n_test = 60, 99, 60
    got = _simulate(reps, n_cal, n_test, draw, seed=9)
    tol = tolerance(reps, n_cal, n_test)
    for name in ("location", "location-scale"):
        assert LEVEL - tol < got[name][0] < LEVEL + tol + 0.02, (name, got[name])
    assert got["location-scale"][1] < 0.75 * got["location"][1], got


def test_noise_descriptors_buy_nothing_and_cost_no_coverage():
    def draw(rng, n):
        return rng.normal(size=(n, 8)), 0.4 * rng.normal(size=n)
    reps, n_cal, n_test = 60, 99, 60
    got = _simulate(reps, n_cal, n_test, draw, seed=10)
    tol = tolerance(reps, n_cal, n_test)
    for name in ("location", "location-scale"):
        assert LEVEL - tol < got[name][0] < LEVEL + tol + 0.03, (name, got[name])
        assert got[name][1] > 0.95 * got["two-sided"][1], (name, got)                # no spurious gain


def test_pixel_and_member_intervals_undercover_a_planted_event_level_error():
    rng = np.random.default_rng(11)
    n = 2000
    pixels = np.full(n, 1e6)
    pred = pixels * np.exp(rng.normal(-3, 1, n)).clip(1e-4, 0.5)
    true = pred * np.exp(0.4 * rng.normal(size=n))                       # an error shared by the whole event
    spq = 0.2 * pred
    lo, hi = M.bernoulli(pred, spq, pixels, LEVEL)
    assert covered(true, lo, hi).mean() < 0.1
    members = pred[:, None] * np.exp(0.02 * rng.normal(size=(n, 5)))     # members that agree with each other
    lo, hi = M.member_interval(members, pixels, LEVEL)
    assert covered(true, lo, hi).mean() < 0.25
    s = M.score(true[:999], pred[:999], 1.0)                             # the event as the unit covers
    lo, hi = M.to_area(pred[999:], 1.0, *M.two_sided(s, n - 999, LEVEL), pixels[999:])
    assert abs(covered(true[999:], lo, hi).mean() - LEVEL) < tolerance(1, 999, n - 999)


# ------------------------------------------------------------------------------------------- by predicted share
def _by_tercile(rng, n):
    key = rng.random(n)
    sd = np.select([key < 1 / 3, key < 2 / 3], [0.1, 0.3], 1.0)
    return key, sd * rng.normal(size=n)


def test_mondrian_is_valid_within_terciles_where_the_pooled_interval_is_not():
    reps, n_cal, n_test = 80, 297, 300                      # about 99 calibration events per tercile
    mon, pooled = np.zeros((reps, 3)), np.zeros((reps, 3))
    for rep in range(reps):
        rng = np.random.default_rng([12, rep])
        kc, sc = _by_tercile(rng, n_cal)
        kt, stest = _by_tercile(rng, n_test)
        lo, hi, g = M.mondrian(sc, kc, kt, LEVEL)
        assert np.array_equal(g, np.searchsorted(np.quantile(kc, [1 / 3, 2 / 3]), kt, side="right"))
        plo, phi = M.two_sided(sc, n_test, LEVEL)
        for t in range(3):
            mon[rep, t] = covered(stest, lo, hi)[g == t].mean()
            pooled[rep, t] = covered(stest, plo, phi)[g == t].mean()
    tol = tolerance(reps, 99, 100) + 0.01                   # one point for the cut points being estimates
    assert (np.abs(mon.mean(0) - LEVEL) < tol).all(), mon.mean(0)
    assert pooled[:, 2].mean() < 0.80 and pooled[:, 0].mean() > 0.99, pooled.mean(0)
    assert abs((pooled.mean(0)).mean() - LEVEL) < tol       # the pooled interval is valid only on average


def test_mondrian_falls_back_to_all_calibration_events_when_a_group_is_too_small():
    rng = np.random.default_rng(13)
    key, s = _by_tercile(rng, 30)                           # 10 per tercile: too few for 90 % (needs 19)
    kt = np.array([0.05, 0.5, 0.95])
    lo, hi, g = M.mondrian(s, key, kt, 0.9)
    all_lo, all_hi = M.two_sided(s, 3, 0.9)
    assert g.tolist() == [0, 1, 2] and np.array_equal(lo, all_lo) and np.array_equal(hi, all_hi)
    lo, hi, _ = M.mondrian(s, key, kt, 0.5)                 # ranks 2 and 9 of 10: every group calibrates itself
    cuts = np.quantile(key, [1 / 3, 2 / 3])
    for t in range(3):
        own = np.sort(s[np.searchsorted(cuts, key, side="right") == t])
        assert own.size == 10 and (lo[t], hi[t]) == (own[1], own[8])
    key2 = np.r_[np.linspace(0.0, 0.3, 25), np.linspace(0.4, 0.5, 25), [0.9] * 7, np.linspace(0.91, 1.0, 3)]
    s2 = np.r_[rng.normal(0, 0.1, 50), rng.normal(0, 5.0, 10)]
    lo, hi, g = M.mondrian(s2, key2, np.array([0.1, 0.45, 0.95]), 0.9, parts=3)
    sizes = np.bincount(np.searchsorted(np.quantile(key2, [1 / 3, 2 / 3]), key2, side="right"), minlength=3)
    assert sizes.tolist() == [20, 20, 20]                   # equal-count groups by construction of the cut points
    lo, hi, g = M.mondrian(s2[:45], key2[:45], np.array([0.1, 0.25, 0.45]), 0.9)     # 15 per group: all fall back
    assert np.array_equal(lo, M.two_sided(s2[:45], 3, 0.9)[0])


# ------------------------------------------------------------------------------------------- the start share
def test_choose_start_picks_a_positive_share_when_tiny_events_dominate_the_spread():
    for seed in range(4):
        rng = np.random.default_rng([14, seed])
        n = 120
        pixels = np.full(n, 1e6)
        tiny = np.arange(n) % 5 < 2                          # 40 % of the events hold a handful of hazard pixels
        pred = np.where(tiny, rng.uniform(0, 6, n), rng.uniform(5e4, 3e5, n))
        true = np.where(tiny, rng.poisson(3, n) * rng.integers(0, 2, n) * 3.0,
                        np.round(pred * np.exp(0.1 * rng.normal(size=n))))
        kappa, widths = M.choose_start(true, pred, pixels, np.arange(n) % 5, LEVEL)
        assert kappa > 0 and widths[kappa] < 0.25 * widths[0.0], (kappa, widths)
        assert set(widths) == set(M.KAPPAS) and kappa == min(widths, key=lambda k: (round(widths[k], 9), k))


def test_choose_start_stays_at_zero_for_clean_multiplicative_errors():
    """Events of one hazard share with a purely multiplicative error: the started score is one monotone function of
    the error for every event, a conformal interval does not change under such a map, so every start gives the
    same area interval and the tie goes to the smallest start."""
    rng = np.random.default_rng(15)
    n = 100
    pixels = rng.integers(2e5, 4e6, n).astype(float)
    pred = 0.05 * pixels
    true = pred * np.exp(0.3 * rng.normal(size=n))
    kappa, widths = M.choose_start(true, pred, pixels, np.arange(n) % 5, LEVEL)
    assert kappa == 0.0
    assert max(widths.values()) - min(widths.values()) < 1e-3 * widths[0.0]
    kappa, _ = M.choose_start(true, pred, pixels, np.arange(n) % 5, LEVEL, kappas=(1e-3, 0.0, 1e-5))
    assert kappa == 0.0                                      # the smallest, whatever the order given


def test_no_event_calibrates_its_own_width_in_choose_start():
    """Inner fold 0 holds 60 of 100 events, all large. With the start at one pixel the relative width of each of
    them is exp(upper) - exp(lower) of the scores of the *other* folds, the same number for all 60, so it is the
    median over the 100 events whatever the other 40 widths are. The labels of fold 0 can then be anything: the
    reported width must not move (it would if an event took part in its own calibration)."""
    rng = np.random.default_rng(16)
    n = 100
    fold = np.where(np.arange(n) < 60, 0, 1 + np.arange(n) % 2)
    pixels = np.full(n, 1e7)
    pred = rng.uniform(1e5, 5e5, n)
    true = pred * np.exp(0.2 * rng.normal(size=n))
    lo, hi = M.two_sided(M.score(true[fold != 0], pred[fold != 0], 1.0), 1, LEVEL)
    want = float(np.median((M.to_area(pred[fold == 0], 1.0, lo, hi, pixels[fold == 0])[1]
                            - M.to_area(pred[fold == 0], 1.0, lo, hi, pixels[fold == 0])[0]) / (pred[fold == 0] + 1)))
    assert want == pytest.approx(math.exp(hi[0]) - math.exp(lo[0]), rel=1e-4)
    _, widths = M.choose_start(true, pred, pixels, fold, LEVEL, kappas=(0.0,))
    assert widths[0.0] == pytest.approx(want, rel=1e-9)
    wild = true.copy()
    wild[fold == 0] = pred[fold == 0] * np.exp(3.0 * rng.normal(size=60))           # absurd labels in fold 0
    _, again = M.choose_start(wild, pred, pixels, fold, LEVEL, kappas=(0.0,))
    assert again[0.0] == pytest.approx(want, rel=1e-9)
    pooled = M.two_sided(M.score(wild, pred, 1.0), 1, LEVEL)                         # what a leak would report
    assert math.exp(pooled[1][0]) - math.exp(pooled[0][0]) > 5 * want
    moved = true.copy()
    moved[fold != 0] = pred[fold != 0] * np.exp(1.0 * rng.normal(size=40))          # the others do set it
    assert M.choose_start(moved, pred, pixels, fold, LEVEL, kappas=(0.0,))[1][0.0] > 2 * want


def test_choose_start_matches_a_direct_leave_fold_out_computation():
    rng = np.random.default_rng(17)
    n = 75
    pixels = rng.integers(2e5, 4e6, n).astype(float)
    pred = pixels * np.exp(rng.normal(-6, 2.5, n)).clip(1e-7, 0.5)
    true = np.round(pred * np.exp(0.5 * rng.normal(size=n)) + 20 * rng.random(n))
    fold = M.inner_folds([f"g{i // 2}" for i in range(n)], 5, 3)
    kappa, widths = M.choose_start(true, pred, pixels, fold, 0.8)
    for k in M.KAPPAS:
        c = np.maximum(1.0, k * pixels)
        s = np.log(true + c) - np.log(pred + c)
        w = np.zeros(n)
        for i in range(n):
            others = np.sort(s[fold != fold[i]])
            a, b = M.tail_ranks(others.size, 0.8)
            lo = max((pred[i] + c[i]) * math.exp(others[a - 1]) - c[i], 0.0)
            hi = min((pred[i] + c[i]) * math.exp(others[b - 1]) - c[i], pixels[i])
            w[i] = (hi - lo) / (pred[i] + 1.0)
        assert widths[k] == pytest.approx(float(np.median(w)), rel=1e-9)
    assert kappa == min(widths, key=lambda k: (round(widths[k], 9), k))


# ------------------------------------------------------------------------------------------- other units
def test_bernoulli_member_and_chip_intervals_on_hand_made_inputs():
    z = float(st.norm.ppf(0.95))
    lo, hi = M.bernoulli(np.array([100.0, 2.0, 95.0]), np.array([16.0, 25.0, 100.0]), np.array([1000.0, 1000.0, 100.0]), 0.9)
    assert lo == pytest.approx([100 - 4 * z, 0.0, 95 - 10 * z]) and hi == pytest.approx([100 + 4 * z, 2 + 5 * z, 100.0])

    members = np.array([[8.0, 10.0, 12.0, np.nan], [5.0, np.nan, np.nan, np.nan], [1.0, 1.0, 1.0, 1.0],
                        [0.0, 100.0, np.nan, np.nan]])
    lo, hi = M.member_interval(members, np.array([1e3, 1e3, 1e3, 120.0]), 0.9)
    half = float(st.t.ppf(0.95, 2)) * 2.0 * math.sqrt(1 + 1 / 3)
    assert (lo[0], hi[0]) == pytest.approx((10 - half, 10 + half))
    assert math.isnan(lo[1]) and math.isnan(hi[1])                       # one member: no interval
    assert (lo[2], hi[2]) == (1.0, 1.0)                                  # members that agree: no width
    assert lo[3] == 0.0 and hi[3] == 120.0                               # clipped to [0, N]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                   # rows without a finite member: no warning
        none = np.array([[np.nan, np.nan, np.nan], [np.inf, np.nan, 4.0], [2.0, 4.0, np.nan]])
        lo, hi = M.member_interval(none, np.full(3, 100.0), 0.9)
        assert np.isnan(lo[:2]).all() and np.isnan(hi[:2]).all() and lo[2] < 3.0 < hi[2]
        lo, hi = M.member_interval(np.full((2, 4), np.nan), np.full(2, 100.0), 0.9)
        assert np.isnan(lo).all() and np.isnan(hi).all()
        assert M.member_interval(np.zeros((0, 3)), np.zeros(0), 0.9)[0].shape == (0,)

    # 19 calibration chips with p = 9 and scores log(k / 10): ranks 1 and 19 at 90 %
    cal_pred = np.full(19, 9.0)
    cal_true = np.arange(1.0, 20.0) - 1.0                                # (a + 1) / (p + 1) = k / 10, k = 1 .. 19
    test_pred = np.array([9.0, 19.0, 0.0, 99.0])
    lo, hi = M.chip_conformal(cal_true, cal_pred, test_pred, np.array([0, 2, 2, 4]), 0.9)
    # chip bounds (p + 1) k / 10 - 1 with k = 1 and k = 19, never below zero; the middle event has no chip
    assert lo == pytest.approx([0.0 + 1.0, 0.0, 0.0 + 9.0]) and hi == pytest.approx([18.0 + 37.0, 0.0, 0.9 + 189.0])
    lo, hi = M.chip_conformal(cal_true[:5], cal_pred[:5], test_pred, np.array([0, 4]), 0.9)
    assert lo[0] == 0.0 and np.isposinf(hi[0])                           # too few chips for the level


def test_summarise_counts_the_rows_with_a_finite_interval():
    got = M.summarise([True, False, True, True, False], [1.0, np.nan, 3.0, 5.0, 7.0])
    assert got["events"] == 4 and got["coverage"] == 0.75 and got["width"] == 4.0
    assert got["no_interval"] == 1 and got["unbounded"] == 0
    flagged = M.summarise([True, False, True, True, False], [1.0, np.nan, 3.0, 5.0, 7.0], [True, False, False, True, False])
    assert flagged["unbounded"] == 2 and flagged["no_interval"] == 1 and flagged["events"] == 4
    assert {k: v for k, v in flagged.items() if k != "unbounded"} == {k: v for k, v in got.items() if k != "unbounded"}
    lo, hi = M.wilson(3, 4)
    assert (got["lo"], got["hi"]) == (lo, hi) and 0.0 < lo < 0.75 < hi < 1.0
    empty = M.summarise([], [])
    assert empty["events"] == 0 and math.isnan(empty["coverage"]) and math.isnan(empty["width"])
    assert empty["no_interval"] == 0 and empty["unbounded"] == 0
    assert M.wilson(0, 10)[0] == 0.0 and M.wilson(10, 10)[1] == pytest.approx(1.0)
    assert M.wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-3) and math.isnan(M.wilson(0, 0)[0])


# ------------------------------------------------------------------------------------------- the event table
def fake_table(n=60, k=3, seed=0, *, references=3, scope="flood", hazard="flood", variant="main", pair=2,
               fold_labels=(), shift=0.0) -> TB.Table:
    """An exchangeable event table with a planted descriptor effect. Linked groups hold `pair` events; reading r of
    an event is its base area times exp(0.3 r) (so a wrong column gives a different number); `references` events
    carry fold -1 and only reading 0."""
    rng = np.random.default_rng(seed)
    total = n + references
    fold = np.r_[(np.arange(n) // pair) % k, np.full(references, -1)]
    group = [f"g{i // pair}" for i in range(n)] + [f"ref{i}" for i in range(references)]
    pixels = rng.integers(2e5, 4e6, total).astype(float)
    base = pixels * np.exp(rng.normal(-4, 1.5, total)).clip(1e-5, 0.3)
    amb = rng.normal(size=total)
    pred = base[:, None] * np.exp(0.3 * np.arange(k))[None, :] * np.exp(shift)
    true = np.round(base * np.exp(0.3 * amb + 0.25 * np.exp(0.5 * amb) * rng.normal(size=total)))
    spq = pred * np.exp(-1 + 0.5 * amb)[:, None]
    pred[n:, 1:] = np.nan
    spq[n:, 1:] = np.nan
    chips = 4
    members = pred[:, :1] * np.exp(0.02 * rng.normal(size=(total, k)))
    members[n:, 1:] = np.nan
    flips = pred[:, :1] * np.exp(0.01 * rng.normal(size=(total, 4)))
    flips[n:] = np.nan
    chip_sp = np.repeat(np.nan_to_num(pred) / chips, chips, axis=0).T.copy()
    return TB.Table(scope, hazard, variant, "groups", k, list(fold_labels), [f"e{i:03d}" for i in range(total)], fold,
                    group, [f"src{i % 3}" for i in range(total)], np.full(total, np.nan), np.full(total, float(chips)),
                    pixels, true, pred, spq, 0.9 * pred, 0.1 * pred, np.tile(0.1 * rng.random(total)[:, None], (1, k)),
                    members, 0.02 + 0.01 * rng.random(total), flips, np.arange(total + 1) * chips,
                    np.repeat(pixels / chips, chips), np.repeat(true / chips, chips), chip_sp)


def test_reading_gives_the_inner_view_for_other_folds_and_the_target_for_the_own_fold_and_references():
    t = fake_table(n=8, k=4, pair=1, references=2)
    assert t.fold.tolist() == [0, 1, 2, 3, 0, 1, 2, 3, -1, -1] and t.corpus.tolist() == [True] * 8 + [False] * 2
    for f in range(4):
        cols = t.reading(f)
        for i, own in enumerate(t.fold):
            assert cols[i] == (0 if own in (f, -1) else E.inner_index(int(own), f, 4))
    assert t.reading(2).tolist() == [2, 2, 0, 3, 2, 2, 0, 3, 0, 0]
    assert t.take("pred", np.array([0, 3]), np.array([2, 3])).tolist() == [t.pred[0, 2], t.pred[3, 3]]


def test_table_round_trip(tmp_path):
    t = fake_table(n=12, k=3, fold_labels=["a", "b", "c"], variant="source", scope="flood_source")
    t.day[:5] = [730000.0, 730030.0, np.nan, 730090.0, 730001.0]
    t.save(tmp_path / "flood_source")
    back = TB.Table.load(tmp_path / "flood_source")
    for key in TB.Table.META:
        assert getattr(back, key) == getattr(t, key), key
    for key in TB.Table.ARRAYS:
        a, b = getattr(back, key), getattr(t, key)
        assert a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True), key
    assert len(back) == 15 and back.fold.dtype == np.int64
    with pytest.raises(MissingInput):
        TB.Table.load(tmp_path / "absent")


def test_tta_histogram_bins():
    centres = B.tta_centres()
    assert centres.size == 1200 and centres[0] == pytest.approx(-29.975) and centres[-1] == pytest.approx(29.975)
    assert np.allclose(np.diff(centres), 0.05)
    z = np.array([-100.0, -30.0, -29.96, -0.01, 0.0, 0.049, 0.051, 29.96, 30.0, 100.0, 5.0, 5.0])
    keep = np.array([True] * 10 + [False, True])
    h = B.tta_hist(z, keep)
    assert h.dtype == np.uint32 and h.size == 1200 and int(h.sum()) == int(keep.sum())    # every kept pixel once
    assert h[0] == 3 and h[-1] == 3                          # values beyond the limits fall in the end bins
    assert h[599] == 1 and h[600] == 2 and h[601] == 1       # zero is an exact edge: [0, 0.05) is bin 600
    assert h[700] == 1 and h.sum() - h[[0, 599, 600, 601, 700, 1199]].sum() == 0
    grid = np.random.default_rng(0).normal(0, 4, (3, 5, 7))
    mask = grid > -3
    h = B.tta_hist(grid, mask)
    assert int(h.sum()) == int(mask.sum())
    assert np.abs(centres[np.repeat(np.arange(1200), h)].sum() - grid[mask].sum()) <= 0.025 * mask.sum()


def test_flip_areas_equal_the_sum_of_sigmoids_to_within_the_binning_error(tmp_path):
    rng = np.random.default_rng(1)
    cut, temperature = 0.7, 1.6
    view = CB.View(0, cut, temperature, 0)
    ev = E.Event("e", "s", 0, "g", "set", ["c0", "c1"], np.full((2, 4), np.nan))
    (tmp_path / "tta").mkdir()
    direct, pixels = np.zeros(4), 0
    for cid in ev.chips:
        z = rng.normal(-1.0, 3.0, (4, 30, 30))               # the logits of the four flip members
        keep = rng.random((30, 30)) < 0.8
        save_npz(tmp_path / "tta" / f"{cid}.npz", {"h": np.stack([B.tta_hist(z[m], keep) for m in range(4)])})
        direct += (1.0 / (1.0 + np.exp(-(z[:, keep] - cut) / temperature))).sum(1)
        pixels += int(keep.sum())
    got = TB.flip_areas(tmp_path, ev, view)
    bound = pixels * 0.025 / (4 * temperature)               # half a bin times the steepest slope of the sigmoid
    assert got.shape == (4,) and (np.abs(got - direct) <= bound).all() and np.abs(got - direct).max() < 0.5
    assert len(set(np.round(got, 3))) == 4                   # the members differ
    absent = E.Event("e", "s", 0, "g", "set", ["c0", "nope"], np.full((2, 4), np.nan))
    assert np.isnan(TB.flip_areas(tmp_path, absent, view)).all()
    save_npz(tmp_path / "tta" / "bad.npz", {"h": np.zeros((4, 10), np.uint32)})
    with pytest.raises(DataProblem):
        TB.flip_areas(tmp_path, E.Event("e", "s", 0, "g", "set", ["bad"], np.full((1, 4), np.nan)), view)


def test_flipped_applies_the_network_to_the_flipped_input_and_flips_back():
    import torch

    class Ramp(torch.nn.Module):                             # not symmetric: the logit depends on the position
        def forward(self, batch):
            x = batch["x"]
            h, w = x.shape[-2:]
            ramp = torch.arange(h, dtype=x.dtype)[:, None] * 10 + torch.arange(w, dtype=x.dtype)[None, :]
            return {"logits": x.sum(1, keepdim=True) * ramp, "other": 1}

    x = torch.rand(2, 3, 4, 5)
    net = Ramp()
    plain = net({"x": x})["logits"]
    assert torch.equal(B.Flipped(net, ())({"x": x})["logits"], plain)
    for dims in B.FLIPS[1:]:
        out = B.Flipped(net, dims)({"x": x})
        assert out["other"] == 1
        assert torch.equal(out["logits"], torch.flip(net({"x": torch.flip(x, dims)})["logits"], dims))
        assert not torch.equal(out["logits"], plain)
    point = lambda batch: {"logits": batch["x"].sum(1, keepdim=True) * 2}           # a pointwise net: no change
    assert all(torch.equal(B.Flipped(point, d)({"x": x})["logits"], point({"x": x})["logits"]) for d in B.FLIPS)
    assert B.FLIPS == ((), (-1,), (-2,), (-2, -1))


def test_describe_reads_the_descriptors_of_a_reading_from_its_histograms():
    fine = U.FINE
    hist = np.zeros((3, 2, fine.n), np.uint32)
    put = lambda chip, label, u, count: hist.__setitem__((chip, label, int(fine.index(np.array([u]))[0])),
                                                         hist[chip, label, int(fine.index(np.array([u]))[0])] + count)
    put(0, 0, -5.0, 100); put(0, 1, 0.5, 20); put(0, 1, 3.0, 30)          # 150 pixels, 50 at u >= 0, 20 with |u| < 1
    put(1, 0, -0.5, 40); put(1, 0, 0.0, 10)                                # 50 pixels, 10 at u >= 0, 50 with |u| < 1
    ev = E.Event("e", "s", 0, "g", "set", ["a", "b", "c"], np.full((3, 4), np.nan))
    rd = U.Reading(ev, 0, "target", hist, n=np.array([150.0, 50.0, 0.0]), n1=np.array([50.0, 0.0, 0.0]),
                   sp=np.array([60.0, 5.0, 0.0]), spq=np.array([6.0, 2.0, 0.0]), boff=np.zeros((3, 1)), bvar=np.zeros((3, 1)))
    d = TB.describe(rd)
    assert d["pred"] == 65.0 and d["spq"] == 8.0 and d["hard"] == 60.0 and d["margin"] == 70.0
    assert d["chip_sd"] == pytest.approx(np.std([60 / 150, 5 / 50]))       # over the chips with a scored pixel
    one = U.Reading(ev, 0, "target", hist[:1], n=np.array([150.0]), n1=np.array([50.0]), sp=np.array([60.0]),
                    spq=np.array([6.0]), boff=np.zeros((1, 1)), bvar=np.zeros((1, 1)))
    assert TB.describe(one)["chip_sd"] == 0.0


# ------------------------------------------------------------------------------------------- run_table
@pytest.fixture(scope="module")
def table_run():
    table = fake_table(n=60, k=3, seed=1)
    return table, IV.run_table(table, SETTINGS, 0.9, [0.5, 0.9], 0)


def test_run_table_refuses_a_linked_group_on_both_sides():
    t = fake_table(n=30, k=3)
    i, j = int(np.flatnonzero(t.fold == 0)[0]), int(np.flatnonzero(t.fold == 1)[0])
    t.group[j] = t.group[i]
    with pytest.raises(DataProblem, match="linked groups on both sides"):
        IV.run_table(t, SETTINGS, 0.9, [0.9], 0, extras=False)
    t = fake_table(n=30, k=3)
    t.pred[int(np.flatnonzero(t.fold == 1)[0]), E.inner_index(1, 0, 3)] = np.nan       # a missing training reading
    with pytest.raises(DataProblem, match="without the training reading"):
        IV.run_table(t, SETTINGS, 0.9, [0.9], 0, extras=False)


def test_run_table_has_every_method_and_tests_reference_events_with_fold_zero(table_run):
    table, res = table_run
    rows = res["rows"]
    main = [x for x in rows if x["level"] == 0.9]
    methods = set(x["method"] for x in main)
    assert set(IV.LADDER) - {IV.SEEDS} <= methods                        # the seed ensemble needs a second table
    groups = sorted(set(M.FEATURES.values()))
    assert {f"AD without {g}" for g in groups} | {f"AD with {g} only" for g in groups} <= methods
    assert len(methods) == len(IV.LADDER) - 1 + 2 * len(groups)
    for m in methods:                                                    # one row per event, method and level
        part = [x for x in main if x["method"] == m]
        assert sorted(x["event"] for x in part) == sorted(table.names), m
    other = [x for x in rows if x["level"] == 0.5]
    assert set(x["method"] for x in other) == set(IV.CURVE_METHODS)      # the other levels: the curve methods only
    ref = [x for x in main if x["set"] == "reference"]
    assert {x["event"] for x in ref} == set(table.names[60:]) and all(x["fold"] == -1 for x in ref)
    assert all(x["set"] == "corpus" and x["fold"] >= 0 for x in main if x["event"] in table.names[:60])
    # the two-sided bound is one score quantile per tested fold: (lo + 1) / (P + 1) is a constant of the fold
    ratio = lambda x: (x["lo"] + 1.0) / (x["pred"] + 1.0)
    two = [x for x in main if x["method"] == IV.TWO]
    by_fold = {f: {round(ratio(x), 9) for x in two if x["fold"] == f} for f in (-1, 0, 1, 2)}
    assert all(len(v) == 1 for v in by_fold.values()) and by_fold[-1] == by_fold[0]
    assert by_fold[0] != by_fold[1] and by_fold[1] != by_fold[2]
    for x in main:
        if np.isfinite(x["lo"]) and np.isfinite(x["hi"]):
            assert 0.0 <= x["lo"] <= x["hi"] <= x["pixels"] + 1e-6, x
            assert x["covered"] == (x["lo"] <= x["true"] + 1e-6 and x["true"] <= x["hi"] + 1e-6)
            assert x["rel_width"] == pytest.approx((x["hi"] - x["lo"]) / (x["pred"] + 1.0))
        else:
            assert x["covered"] is False and math.isnan(x["rel_width"])
    assert all(x["start_share"] == 0.0 for x in main if x["method"] in (IV.SYM, IV.TWO, IV.PIX, IV.VIEWS, IV.CHIPS))
    assert len(res["starts"]) == 3 and all(x["start_share"] in M.KAPPAS and x["calibration_events"] == 40 for x in res["starts"])
    assert {(x["model"], x["descriptor"]) for x in res["coefficients"]} == {
        (m, d) for m in ("location", "log scale") for d in M.FEATURES}
    assert len(res["coefficients"]) == 3 * 3 * 2 * len(M.FEATURES)       # outer folds x inner folds x models
    # reference events have a single view: no member interval, and the row says so instead of claiming coverage
    assert all(math.isnan(x["lo"]) and not x["covered"] for x in ref if x["method"] == IV.VIEWS)


def test_run_table_reads_calibration_events_through_the_inner_view_and_tested_events_through_the_target(table_run):
    """Reading r of the fabricated table is the base area times exp(0.3 r): the two-sided and symmetric bounds
    computed here by hand from the inner readings match the rows, and those from column 0 would not."""
    table, res = table_run
    k = table.k
    for f in range(k):
        cal = np.flatnonzero((table.fold >= 0) & (table.fold != f))
        col = np.array([E.inner_index(int(table.fold[i]), f, k) for i in cal])
        assert (col >= 1).all()
        s = np.log(table.true[cal] + 1.0) - np.log(table.pred[cal, col] + 1.0)
        order = np.sort(s)
        lo_rank, hi_rank = M.tail_ranks(len(cal), 0.9)
        q = np.sort(np.abs(s))[math.ceil((len(cal) + 1) * 0.9 - 1e-12) - 1]
        wrong = np.sort(np.log(table.true[cal] + 1.0) - np.log(table.pred[cal, 0] + 1.0))
        assert abs(wrong[lo_rank - 1] - order[lo_rank - 1]) > 0.2        # the columns are told apart
        for x in res["rows"]:
            if x["level"] != 0.9 or not (x["fold"] == f or (f == 0 and x["fold"] == -1)):
                continue
            i = table.names.index(x["event"])
            p, n = table.pred[i, 0], table.pixels[i]
            assert x["pred"] == p and x["true"] == table.true[i]
            if x["method"] == IV.TWO:
                assert x["lo"] == pytest.approx(np.clip((p + 1) * math.exp(order[lo_rank - 1]) - 1, 0, n))
                assert x["hi"] == pytest.approx(np.clip((p + 1) * math.exp(order[hi_rank - 1]) - 1, 0, n))
            if x["method"] == IV.SYM:
                assert x["lo"] == pytest.approx(np.clip((p + 1) * math.exp(-q) - 1, 0, n))
                assert x["hi"] == pytest.approx(np.clip((p + 1) * math.exp(q) - 1, 0, n))
            if x["method"] == IV.PIX:
                half = float(st.norm.ppf(0.95)) * math.sqrt(table.spq[i, 0])
                assert x["lo"] == pytest.approx(max(p - half, 0.0)) and x["hi"] == pytest.approx(min(p + half, n))


def test_run_table_does_not_let_a_tested_event_touch_its_own_interval():
    """Change the labels of every event of fold 1, and their descriptors read through the target column: no
    interval of a fold-1 event may move (they are calibrated on folds 0 and 2), every start share and coefficient
    of fold 1 stays, and the folds calibrated on fold 1 do change."""
    a = fake_table(n=60, k=3, seed=2, references=0)
    b = fake_table(n=60, k=3, seed=2, references=0)
    own = b.fold == 1
    b.true[own] = np.round(b.true[own] * 7.0 + 1000.0)
    ra, rb = (IV.run_table(t, SETTINGS, 0.9, [0.9], 0, extras=True) for t in (a, b))
    key = lambda x: (x["event"], x["method"])
    ia, ib = ({key(x): x for x in r["rows"]} for r in (ra, rb))
    assert set(ia) == set(ib)
    same = [k for k in ia if ia[k]["fold"] == 1]
    assert same and all(ia[k]["lo"] == ib[k]["lo"] and ia[k]["hi"] == ib[k]["hi"] for k in same)
    tested = "median score, tested events"                   # a diagnostic read from the tested labels, used by nothing
    drop = lambda rows_: [{k: v for k, v in x.items() if k != tested} for x in rows_ if x["fold"] == 1]
    assert drop(ra["starts"]) == drop(rb["starts"])
    assert [x[tested] for x in ra["starts"] if x["fold"] == 1] != [x[tested] for x in rb["starts"] if x["fold"] == 1]
    assert [x for x in ra["coefficients"] if x["fold"] == 1] == [x for x in rb["coefficients"] if x["fold"] == 1]
    moved = [k for k in ia if ia[k]["fold"] != 1 and k[1] in (IV.T, IV.AD, IV.TM, IV.SYM)
             and (ia[k]["lo"] != ib[k]["lo"] or ia[k]["hi"] != ib[k]["hi"])]
    assert len(moved) > 100
    # the target reading of a calibration event (column 0) is not used for the tested fold either
    c = fake_table(n=60, k=3, seed=2, references=0)
    for name in ("pred", "spq", "hard", "margin", "chip_sd"):
        getattr(c, name)[c.fold != 1, 0] *= 3.0
    c.chip_sp[0] = c.chip_sp[0] * np.repeat(np.where(c.fold != 1, 3.0, 1.0), 4)
    rc = IV.run_table(c, SETTINGS, 0.9, [0.9], 0, extras=True)
    ic = {key(x): x for x in rc["rows"]}
    views_free = [k for k in ia if ia[k]["fold"] == 1 and k[1] not in (IV.VIEWS, IV.FLIPS)]
    assert views_free and all(ia[k]["lo"] == ic[k]["lo"] and ia[k]["hi"] == ic[k]["hi"] for k in views_free)
    # nor does one tested event set anything for another: change the map of half the events of fold 1
    d = fake_table(n=60, k=3, seed=2, references=0)
    half = np.flatnonzero(d.fold == 1)[::2]
    for name in ("pred", "spq", "hard", "margin", "chip_sd"):
        getattr(d, name)[half, 0] *= 5.0
    d.views_sd[half] *= 5.0
    d.members[half] *= 5.0
    d.flips[half] *= 5.0
    for i in half:
        d.chip_sp[0, d.chip_ptr[i]:d.chip_ptr[i + 1]] *= 5.0
    rd = {key(x): x for x in IV.run_table(d, SETTINGS, 0.9, [0.9], 0, extras=True)["rows"]}
    changed = {a.names[i] for i in half}
    rest = [k for k in ia if ia[k]["fold"] == 1 and k[0] not in changed]
    assert len(rest) == 10 * len({k[1] for k in ia})
    assert all(ia[k]["lo"] == rd[k]["lo"] and ia[k]["hi"] == rd[k]["hi"] for k in rest)
    assert any(ia[k]["hi"] != rd[k]["hi"] for k in ia if k[0] in changed)


def test_no_interval_but_the_view_ensemble_depends_on_the_view_members():
    """The spread over the cross-fitted views of a calibration event comes from models trained on the tested fold:
    it is no longer a descriptor. Changing the members and their spread for every event moves the view ensemble
    and nothing else: no row, no start share, no coefficient."""
    a = fake_table(n=60, k=3, seed=4)
    b = fake_table(n=60, k=3, seed=4)
    rng = np.random.default_rng(0)
    b.members = b.members * np.exp(rng.normal(0, 1.0, b.members.shape))
    b.views_sd = b.views_sd * 50.0 + rng.random(len(b))
    ra, rb = (IV.run_table(t, SETTINGS, 0.9, [0.5, 0.9], 0, extras=True) for t in (a, b))
    assert ra["starts"] == rb["starts"] and ra["coefficients"] == rb["coefficients"]
    assert {x["descriptor"] for x in ra["coefficients"]} == set(M.FEATURES)
    same = lambda x, y: all(x[k] == y[k] or (isinstance(x[k], float) and math.isnan(x[k]) and math.isnan(y[k])) for k in x)
    assert len(ra["rows"]) == len(rb["rows"])
    moved = {x["method"] for x, y in zip(ra["rows"], rb["rows"]) if not same(x, y)}
    assert moved == {IV.VIEWS}
    cal = np.flatnonzero(a.fold != 0)
    cols = a.reading(0)[cal]
    da, db = (IV._desc(t, cal, cols, np.ones(len(cal))) for t in (a, b))
    assert set(da) == set(M.FEATURES) and all(np.array_equal(da[k], db[k]) for k in da)


def test_the_scopes_of_a_hazard_share_their_inner_folds(monkeypatch):
    """Two tables of one hazard that differ in their scope name only (a seed scope with the same numbers): the same
    inner folds, and with them the same rows. The key holds the seed, the hazard, the protocol and the outer fold."""
    keys, folds_seen = [], []
    plain = M.inner_folds

    def spy(groups, j, *key):
        out = plain(groups, j, *key)
        keys.append(key)
        folds_seen.append(out.tolist())
        return out

    monkeypatch.setattr(M, "inner_folds", spy)
    a = fake_table(n=45, k=3, seed=5, references=0)
    b = fake_table(n=45, k=3, seed=5, references=0, scope="flood_s1", variant="seed")
    c = fake_table(n=45, k=3, seed=5, references=0, scope="flood_arch", variant="arch")
    ra, rb, rc = (IV.run_table(t, SETTINGS, 0.9, [0.9], 7, extras=False) for t in (a, b, c))
    assert keys[:3] == [(7, "flood", "groups", f) for f in range(3)] and keys[:3] == keys[3:6] == keys[6:9]
    assert folds_seen[:3] == folds_seen[3:6] == folds_seen[6:9] and folds_seen[0] != folds_seen[1]
    strip = lambda rows_: [{k: v for k, v in x.items() if k not in ("scope", "variant")} for x in rows_]
    assert strip(ra["rows"]) == strip(rb["rows"]) == strip(rc["rows"]) and len(ra["rows"]) == 45 * 8
    assert strip(ra["starts"]) == strip(rb["starts"]) and strip(ra["coefficients"]) == strip(rb["coefficients"])
    assert {x["scope"] for x in rb["rows"]} == {"flood_s1"} and {x["variant"] for x in rb["rows"]} == {"seed"}
    del keys[:], folds_seen[:]
    d = fake_table(n=45, k=3, seed=5, references=0, scope="fire", hazard="fire")
    e = fake_table(n=45, k=3, seed=5, references=0, scope="flood_time", variant="time")
    e.protocol = "time"
    IV.run_table(d, SETTINGS, 0.9, [0.9], 7, extras=False)
    IV.run_table(e, SETTINGS, 0.9, [0.9], 8, extras=False)
    assert keys == [(7, "fire", "groups", f) for f in range(3)] + [(8, "flood", "time", f) for f in range(3)]
    groups = [f"g{i}" for i in range(30)]                    # and each part of the key changes the draw
    base = plain(groups, 5, 7, "flood", "groups", 0).tolist()
    assert all(plain(groups, 5, *key).tolist() != base for key in (
        (8, "flood", "groups", 0), (7, "fire", "groups", 0), (7, "flood", "time", 0), (7, "flood", "groups", 1)))


def test_rows_say_when_a_score_bound_was_infinite_and_summaries_count_them():
    """24 events in 3 folds: 16 calibration events. At 90 % the two tails need 19 (ranks 0 and 17 of 16), the
    symmetric interval needs 9 (rank 16 of 16): the two-sided family is unbounded, the symmetric one is not."""
    t = fake_table(n=24, k=3, seed=6, references=2, pair=1)
    assert M.tail_ranks(16, 0.9) == (0, 17) and math.ceil(17 * 0.9 - 1e-12) == 16
    rows = IV.run_table(t, SETTINGS, 0.9, [0.5, 0.9], 0, extras=True)["rows"]
    assert all(isinstance(x["unbounded"], bool) for x in rows)
    main = [x for x in rows if x["level"] == 0.9]
    by = lambda m, part=main: [x for x in part if x["method"] == m]
    for m in (IV.TWO, IV.T, IV.TM, IV.LOC, IV.AD):
        part = by(m)
        assert len(part) == 26 and all(x["unbounded"] for x in part), m
        # the interval reaches 0 and the scored area, covers by construction and has a finite width
        assert all(x["lo"] == 0.0 and x["hi"] == x["pixels"] and x["covered"] for x in part)
        cell_ = IV.cells([x for x in part if x["set"] == "corpus"])
        assert cell_["unbounded"] == 24 == cell_["events"] and cell_["no_interval"] == 0 and cell_["coverage"] == 1.0
    assert not any(x["unbounded"] for x in by(IV.SYM)) and IV.cells(by(IV.SYM))["unbounded"] == 0
    for m in (IV.PIX, IV.VIEWS, IV.FLIPS, IV.CHIPS):         # not conformal on event scores: never flagged
        assert not any(x["unbounded"] for x in by(m)), m
    assert not any(x["unbounded"] for x in rows if x["level"] == 0.5)    # ranks 4 and 13 of 16
    views = IV.cells(by(IV.VIEWS))                           # the two reference events have one view: no interval
    assert views["no_interval"] == 2 and views["events"] == 24 and views["unbounded"] == 0
    summary, cond = IV.summarise_scope(rows, 0.9)
    got = {x["method"]: x for x in summary}
    assert got[IV.T]["unbounded"] == 24 and got[IV.SYM]["unbounded"] == 0 and got[IV.T]["no_interval"] == 0
    ref = next(x for x in cond if x["by"].startswith("reference events") and x["method"] == IV.VIEWS)
    assert ref["no_interval"] == 2 and ref["events"] == 0 and math.isnan(ref["coverage"])
    # one side only: 19 scores at 90 % are bounded, and a lower tail alone can be missing in a tercile group
    lo, hi = M.two_sided(np.arange(19.0), 1, 0.9)
    assert np.isfinite(lo).all() and np.isfinite(hi).all()
    part = IV._rows(t, np.array([0, 1]), "m", 0.9, np.array([0.0, 5.0]), np.array([10.0, 20.0]), None,
                    unbounded=np.array([True, False]))
    assert [x["unbounded"] for x in part] == [True, False]
    assert [x["unbounded"] for x in IV._rows(t, np.array([0]), "m", 0.9, np.array([0.0]), np.array([1.0]))] == [False]


def test_starts_carry_the_median_score_of_the_calibration_readings_and_of_the_tested_events(table_run):
    """The two medians side by side show whether the inner readings of the calibration events and the target
    readings of the tested events predict the same area (reading r of the fabricated table is exp(0.3 r) times the
    target reading, so they do not)."""
    table, res = table_run
    assert [x["fold"] for x in res["starts"]] == [0, 1, 2]
    for x in res["starts"]:
        f = x["fold"]
        cal = np.flatnonzero((table.fold >= 0) & (table.fold != f))
        col = np.array([E.inner_index(int(table.fold[i]), f, table.k) for i in cal])
        test = np.flatnonzero(table.fold == f)              # the tested corpus events (reference events apart)
        want_cal = np.median(np.log(table.true[cal] + 1.0) - np.log(table.pred[cal, col] + 1.0))
        want_test = np.median(np.log(table.true[test] + 1.0) - np.log(table.pred[test, 0] + 1.0))
        assert x["median score, calibration readings"] == pytest.approx(want_cal)
        assert x["median score, tested events"] == pytest.approx(want_test)
        assert x["median score, calibration readings"] < x["median score, tested events"] - 0.1
        assert {f"width at {k:g}" for k in M.KAPPAS} <= set(x) and x["scope"] == "flood"


def test_run_table_without_extras_computes_the_candidates_and_the_references_only(table_run):
    table, _ = table_run
    res = IV.run_table(table, SETTINGS, 0.9, [0.9], 0, extras=False)
    assert set(x["method"] for x in res["rows"]) == {IV.SYM, IV.TWO, IV.T, IV.TM, IV.LOC, IV.AD, IV.PIX, IV.VIEWS}
    assert set(IV.CANDIDATES) == {IV.T, IV.TM, IV.AD}
    few = IV.run_table(table, SETTINGS, 0.9, [0.9], 0, features=["log_share", "ambiguity"], extras=False)
    assert {x["descriptor"] for x in few["coefficients"]} == {"log_share", "ambiguity"}


def test_run_table_covers_and_finds_the_planted_descriptor_effect():
    """Twelve fabricated tables with a bias and a scale that follow the ambiguity descriptor: the event-level
    intervals cover within the binomial tolerance, the adaptive one is the narrowest, pixels and views fail."""
    reps, n, k = 12, 150, 3
    got: dict[str, list] = {}
    for rep in range(reps):
        t = fake_table(n=n, k=k, seed=100 + rep, references=0, pair=1, shift=0.7)   # predictions 2 x too large
        for name in ("pred", "spq", "hard", "margin"):       # exchangeable readings: every column like the target
            getattr(t, name)[:, 1:] = getattr(t, name)[:, :1]
        rows = IV.run_table(t, {**SETTINGS, "inner_folds": 5}, 0.9, [0.9], rep, extras=False)["rows"]
        for m in dict.fromkeys(x["method"] for x in rows):
            c = IV.cells([x for x in rows if x["method"] == m])
            got.setdefault(m, []).append((c["coverage"], c["width"]))
    mean = {m: np.mean(np.array(v), axis=0) for m, v in got.items()}
    tol = tolerance(reps * k, 100, 50)                       # per fold: 100 calibration and 50 tested events
    for m in (IV.SYM, IV.TWO, IV.T, IV.TM, IV.LOC, IV.AD):
        assert LEVEL - tol - 0.005 < mean[m][0] < LEVEL + tol + 0.035, (m, mean[m], tol)
    assert mean[IV.AD][1] < 0.8 * mean[IV.T][1] and mean[IV.LOC][1] < 0.9 * mean[IV.T][1]
    assert mean[IV.TWO][1] < 0.8 * mean[IV.SYM][1], mean     # the planted bias makes the symmetric interval wasteful
    assert mean[IV.PIX][0] < 0.2 and mean[IV.VIEWS][0] < 0.3


def test_seed_ensemble_is_the_t_interval_over_the_seeds_of_the_same_event():
    a = fake_table(n=12, k=3, seed=3, references=2)
    b = fake_table(n=12, k=3, seed=3, references=2, scope="flood_s1", variant="seed", shift=0.2)
    b.names = list(reversed(b.names))                       # matched by name, not by position
    for name in ("pred", "pixels", "true", "fold"):
        setattr(b, name, getattr(b, name)[::-1].copy())
    assert IV.seed_ensemble([a], 0.9) == []
    rows = IV.seed_ensemble([a, b], 0.9)
    assert [x["event"] for x in rows] == a.names[:12] and all(x["method"] == IV.SEEDS and x["scope"] == "flood" for x in rows)
    for x in rows:
        i = a.names.index(x["event"])
        p = np.array([a.pred[i, 0], a.pred[i, 0] * math.exp(0.2)])
        half = float(st.t.ppf(0.95, 1)) * p.std(ddof=1) * math.sqrt(1.5)
        assert x["lo"] == pytest.approx(max(p.mean() - half, 0.0)) and x["hi"] == pytest.approx(min(p.mean() + half, a.pixels[i]))
        assert x["pred"] == a.pred[i, 0]
    b.names = [f"x{i}" for i in range(len(b.names))]
    assert IV.seed_ensemble([a, b], 0.9) == []


# ------------------------------------------------------------------------------------------- summaries
def _row(scope, method, fold, covered, width, share, *, hazard="flood", variant="main", source="a", true=1.0,
         kind="corpus", level=0.9):
    return {"scope": scope, "hazard": hazard, "variant": variant, "event": f"e{share}", "set": kind, "fold": fold,
            "source": source, "method": method, "level": level, "covered": covered, "rel_width": width,
            "pred_share": share, "true_share": share, "true": true}


def test_summarise_scope_reads_held_out_corpus_events_at_the_main_level():
    rows = [_row("flood", "m", i % 3, i < 6, 1.0 + i, i / 9.0, source="a" if i % 2 else "b", true=float(i > 2))
            for i in range(9)]
    rows += [_row("flood", "m", -1, False, 50.0, 0.5, kind="reference"),
             _row("flood", "m", 0, False, 99.0, 0.5, level=0.5)]             # another level: ignored
    summary, cond = IV.summarise_scope(rows, 0.9)
    assert len(summary) == 1 and summary[0]["events"] == 9 and summary[0]["coverage"] == pytest.approx(6 / 9)
    assert summary[0]["width"] == 5.0 and summary[0]["scope"] == "flood" and summary[0]["variant"] == "main"
    pick = lambda by, group: next(x for x in cond if x["by"] == by and x["group"] == group)
    assert [pick("predicted share", t)["coverage"] for t in IV.TERCILES] == [1.0, 1.0, 0.0]
    assert [pick("predicted share", t)["events"] for t in IV.TERCILES] == [3, 3, 3]
    assert pick("label source", "a")["events"] == 4 and pick("label source", "b")["events"] == 5
    assert pick("hazard in the labels", "without hazard")["events"] == 3
    ref = next(x for x in cond if x["by"].startswith("reference events"))
    assert ref["events"] == 1 and ref["coverage"] == 0.0
    assert IV.tercile_of(np.arange(9.0)).tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]


def test_seed_means_average_the_main_and_seed_scopes_of_a_hazard_only():
    summary = [{"scope": "flood", "hazard": "flood", "variant": "main", "method": IV.T, "events": 50, "coverage": 0.90, "width": 1.0},
               {"scope": "flood_s1", "hazard": "flood", "variant": "seed", "method": IV.T, "events": 50, "coverage": 0.80, "width": 2.0},
               {"scope": "flood_arch", "hazard": "flood", "variant": "arch", "method": IV.T, "events": 50, "coverage": 0.10, "width": 9.0},
               {"scope": "fire", "hazard": "fire", "variant": "main", "method": IV.T, "events": 30, "coverage": 0.50, "width": 5.0},
               {"scope": "flood", "hazard": "flood", "variant": "main", "method": IV.SEEDS, "events": 50, "coverage": 0.2, "width": 0.1}]
    cond = [{"scope": sc, "hazard": hz, "method": IV.T, "by": by, "group": g, "coverage": c}
            for sc, hz, cs in (("flood", "flood", (0.8, 0.9, 1.0)), ("flood_s1", "flood", (0.6, 0.9, 0.8)),
                               ("flood_arch", "flood", (0.0, 0.0, 0.0)), ("fire", "fire", (0.1, 0.1, 0.1)))
            for g, c in zip(IV.TERCILES, cs) for by in ("predicted share",)]
    cond += [{"scope": "flood", "hazard": "flood", "method": IV.T, "by": "labelled share", "group": g, "coverage": 0.0}
             for g in IV.TERCILES]
    got = IV.seed_means(summary, cond, "flood")
    assert got[IV.T]["coverage"] == pytest.approx(0.85) and got[IV.T]["width"] == pytest.approx(1.5)
    assert got[IV.T]["seeds"] == 2 and got[IV.T]["events"] == 50
    assert got[IV.T]["terciles"] == pytest.approx([0.7, 0.9, 0.9])
    assert [x["scope"] for x in got[IV.T]["per_seed"]] == ["flood", "flood_s1"]
    assert got[IV.SEEDS]["seeds"] == 1 and all(math.isnan(c) for c in got[IV.SEEDS]["terciles"])
    fire = IV.seed_means(summary, cond, "fire")
    assert set(fire) == {IV.T} and fire[IV.T]["coverage"] == 0.5 and fire[IV.T]["terciles"] == pytest.approx([0.1] * 3)


def test_shift_rows_select_the_forward_test_and_the_own_source_events():
    def rows(scope, variant, sources):
        out = []
        for f in range(3):
            for i in range(4):
                out.append(_row(scope, IV.T, f, (f, i) != (2, 0), 1.0 + f, 0.1 * i + f, variant=variant,
                                source=sources[f][i]))
        return out + [_row(scope, IV.T, -1, False, 9.0, 0.5, variant=variant, kind="reference"),
                      _row(scope, IV.LOC, 0, True, 1.0, 0.5, variant=variant)]

    labels = ["2001-01-01 to 2001-06-30", "2001-07-01 to 2001-12-31", "2002-01-01 to 2002-06-30"]
    t = fake_table(n=12, k=3, scope="flood_time", variant="time", fold_labels=labels)
    got = IV.shift_rows(t, rows("flood_time", "time", [["a"] * 4] * 3), 0.9, (IV.SYM, IV.T, IV.TM, IV.AD))
    assert {x["method"] for x in got} == {IV.T}              # only the methods asked for that have rows
    pick = lambda start: next(x for x in got if x["group"].startswith(start))
    assert pick("all held-out")["events"] == 12 and pick("all held-out")["coverage"] == pytest.approx(11 / 12)
    last = pick("forward test")
    assert last["events"] == 4 and last["coverage"] == 0.75 and last["width"] == 3.0   # the last block alone
    assert [x["group"] for x in got if x["group"].startswith("fold ")] == [f"fold {f}: {lab}" for f, lab in enumerate(labels)]
    assert not [x for x in got if "own label source" in x["group"]]

    labels = ["cems", "sen1", "other sources"]
    t = fake_table(n=12, k=3, scope="flood_source", variant="source", fold_labels=labels, references=0)
    # sen1 is split over folds 0 and 1 (a linked group pulled one of its events into the fold of cems): left out;
    # cems lies wholly in fold 0 and x, y, z wholly in the shared fold 2: no model behind them saw their source
    sources = [["cems", "cems", "cems", "sen1"], ["sen1"] * 4, ["x", "y", "z", "x"]]
    t.fold = np.repeat(np.arange(3), 4)
    t.source = [s for part in sources for s in part]
    got = IV.shift_rows(t, rows("flood_source", "source", sources), 0.9, (IV.T,))
    own = [x for x in got if x["group"].startswith("events of a label source held wholly in their fold")]
    assert len(own) == 1 and own[0]["events"] == 7           # 3 of cems and the 4 of the shared fold
    assert own[0]["coverage"] == pytest.approx(6 / 7)        # the miss is an event of the shared fold
    assert not [x for x in got if x["group"].startswith("forward")]
    t.source = [s for part in [["cems"] * 4, ["sen1"] * 4, ["x", "y", "z", "x"]] for s in part]
    whole = IV.shift_rows(t, rows("flood_source", "source", [["cems"] * 4, ["sen1"] * 4, ["x", "y", "z", "x"]]), 0.9, (IV.T,))
    assert next(x for x in whole if x["group"].startswith("events of a label source"))["events"] == 12
    t = fake_table(n=12, k=3, scope="flood_arch", variant="arch")
    got = IV.shift_rows(t, rows("flood_arch", "arch", [["a"] * 4] * 3), 0.9, (IV.T,))
    assert [x["group"] for x in got] == ["all held-out events"]


# ------------------------------------------------------------------------------------------- the gates
def cell(coverage, width, terciles=(0.9, 0.9, 0.9), per_seed=None):
    per_seed = per_seed if per_seed is not None else [(coverage, width)]
    return {"coverage": coverage, "width": width, "terciles": list(terciles), "seeds": len(per_seed), "events": 80,
            "per_seed": [{"scope": f"s{i}", "coverage": c, "width": w} for i, (c, w) in enumerate(per_seed)]}


def hazard(**over):
    base = {IV.SYM: cell(0.90, 3.0), IV.T: cell(0.90, 1.5), IV.TM: cell(0.90, 1.6), IV.AD: cell(0.90, 1.2),
            IV.TWO: cell(0.90, 1.6), IV.LOC: cell(0.90, 1.3)}
    base.update(over)
    return base


def test_gate_m1_width_and_coverage():
    j = IV.judge({"flood": hazard(), "fire": hazard()}, 0.9)
    assert j["M1"] == {"flood": True, "fire": True}
    assert IV.judge({"flood": hazard(**{IV.T: cell(0.90, 1.8)})}, 0.9)["M1"]["flood"] is True       # exactly 0.60
    assert IV.judge({"flood": hazard(**{IV.T: cell(0.90, 1.81)})}, 0.9)["M1"]["flood"] is False     # too wide
    assert IV.judge({"flood": hazard(**{IV.T: cell(0.849, 1.0)})}, 0.9)["M1"]["flood"] is False     # under the band
    assert IV.judge({"flood": hazard(**{IV.T: cell(0.951, 1.0)})}, 0.9)["M1"]["flood"] is False     # over the band
    assert IV.judge({"flood": hazard(**{IV.T: cell(0.85, 1.0)})}, 0.9)["M1"]["flood"] is True       # the band's edges
    assert IV.judge({"flood": hazard(**{IV.T: cell(0.95, 1.0)})}, 0.9)["M1"]["flood"] is True
    assert IV.judge({"flood": hazard(**{IV.T: cell(0.87, 1.0)})}, 0.9)["M1"]["flood"] is True       # inside 85 to 95 %
    assert IV.judge({"flood": hazard(**{IV.T: cell(0.76, 1.0)})}, 0.8)["M1"]["flood"] is True       # the band follows
    assert IV.judge({"flood": hazard(**{IV.T: cell(0.86, 1.0)})}, 0.8)["M1"]["flood"] is False      # the level
    j = IV.judge({"flood": hazard(), "fire": hazard(**{IV.T: cell(0.90, 2.5)})}, 0.9)
    assert j["M1"] == {"flood": True, "fire": False}
    lone = hazard()
    del lone[IV.SYM]
    assert IV.judge({"flood": lone}, 0.9)["M1"]["flood"] is None
    assert IV.judge({"flood": hazard(**{IV.T: cell(float("nan"), float("nan"))})}, 0.9)["M1"]["flood"] is None


def test_gate_m2_width_and_coverage():
    assert IV.judge({"flood": hazard()}, 0.9)["M2"]["flood"] is True                                 # 1.2 / 1.5 = 0.80
    assert IV.judge({"flood": hazard(**{IV.AD: cell(0.90, 1.275)})}, 0.9)["M2"]["flood"] is True     # exactly 0.85
    assert IV.judge({"flood": hazard(**{IV.AD: cell(0.90, 1.29)})}, 0.9)["M2"]["flood"] is False
    assert IV.judge({"flood": hazard(**{IV.AD: cell(0.84, 0.5)})}, 0.9)["M2"]["flood"] is False
    assert IV.judge({"flood": hazard(**{IV.AD: cell(0.96, 0.5)})}, 0.9)["M2"]["flood"] is False
    assert IV.judge({"flood": hazard(**{IV.AD: cell(0.86, 0.5)})}, 0.9)["M2"]["flood"] is True
    lone = hazard()
    del lone[IV.AD]
    assert IV.judge({"flood": lone}, 0.9)["M2"]["flood"] is None


def test_gate_m3_admissibility_and_selection():
    both = lambda **over: {"flood": hazard(**over), "fire": hazard()}
    j = IV.judge(both(), 0.9)                                # all admissible: the narrowest relative to T
    assert j["M3"] == {"flood": True, "fire": True} and j["admissible"] == [IV.T, IV.TM, IV.AD] and j["selected"] == IV.AD
    assert j["width_ratio"][IV.T] == 1.0 and j["width_ratio"][IV.AD] == pytest.approx(0.8)
    # a tercile of AD under the floor on one hazard: AD is out, and the narrower of T and TM is selected
    j = IV.judge(both(**{IV.AD: cell(0.90, 1.2, (0.79, 0.95, 0.95))}), 0.9)
    assert j["admissible"] == [IV.T, IV.TM] and j["selected"] == IV.T and j["M3"]["flood"] is True
    assert j["by_candidate"][IV.AD]["in_band"]["flood"] is True and j["by_candidate"][IV.AD]["admissible"]["flood"] is False
    j = IV.judge(both(**{IV.AD: cell(0.90, 1.2, (0.80, 0.95, 0.95))}), 0.9)             # exactly the floor passes
    assert j["selected"] == IV.AD
    j = IV.judge(both(**{IV.AD: cell(0.90, 1.2, (float("nan"), 0.95, 0.95))}), 0.9)     # an empty tercile is not a pass
    assert IV.AD not in j["admissible"]
    # TM the only admissible candidate although it is the widest
    j = IV.judge(both(**{IV.AD: cell(0.90, 1.2, (0.5, 1.0, 1.0)), IV.T: cell(0.90, 1.5, (0.7, 1.0, 1.0))}), 0.9)
    assert j["admissible"] == [IV.TM] and j["selected"] == IV.TM and j["M3"] == {"flood": True, "fire": True}
    # a candidate must be admissible on both hazards; the width ratio is the mean over the hazards
    j = IV.judge({"flood": hazard(**{IV.AD: cell(0.90, 0.3)}), "fire": hazard(**{IV.AD: cell(0.96, 0.3)})}, 0.9)
    assert IV.AD not in j["admissible"] and j["selected"] == IV.T
    j = IV.judge({"flood": hazard(**{IV.AD: cell(0.90, 0.75), IV.TM: cell(0.90, 1.2)}),
                  "fire": hazard(**{IV.AD: cell(0.90, 1.8), IV.TM: cell(0.90, 1.2)})}, 0.9)
    assert j["width_ratio"][IV.AD] == pytest.approx(0.85) and j["width_ratio"][IV.TM] == pytest.approx(0.8)
    assert j["selected"] == IV.TM
    # none admissible: the gate fails and the fallback is the narrowest candidate inside the coverage band
    bad = (0.5, 1.0, 1.0)
    j = IV.judge(both(**{IV.T: cell(0.90, 1.5, bad), IV.TM: cell(0.90, 1.6, bad), IV.AD: cell(0.90, 1.2, bad)}), 0.9)
    assert j["M3"] == {"flood": False, "fire": False} and j["admissible"] == [] and j["selected"] == IV.AD
    j = IV.judge(both(**{IV.T: cell(0.90, 1.5, bad), IV.TM: cell(0.90, 1.6, bad), IV.AD: cell(0.80, 1.2, bad)}), 0.9)
    assert j["admissible"] == [] and j["selected"] == IV.T                             # AD is outside the band
    j = IV.judge(both(**{IV.T: cell(0.80, 1.5), IV.TM: cell(0.80, 1.6), IV.AD: cell(0.80, 1.2)}), 0.9)
    assert j["admissible"] == [] and j["selected"] == IV.T and j["M3"]["fire"] is False   # T when none is in the band


def test_the_tercile_floor_follows_the_level():
    low = lambda worst: {"flood": hazard(**{m: cell(0.80, w, (worst, 0.85, 0.85)) for m, w in
                                            ((IV.T, 1.5), (IV.TM, 1.6), (IV.AD, 1.2))})}
    assert IV.judge(low(0.71), 0.8)["admissible"] == [IV.T, IV.TM, IV.AD]            # the floor is 70 % at 80 %
    assert IV.judge(low(0.70), 0.8)["M3"]["flood"] is True
    assert IV.judge(low(0.69), 0.8)["admissible"] == [] and IV.judge(low(0.69), 0.8)["M3"]["flood"] is False
    high = lambda worst: {"flood": hazard(**{IV.AD: cell(0.90, 1.2, (worst, 0.95, 0.95))})}
    assert IV.AD not in IV.judge(high(0.71), 0.9)["admissible"]                      # and 80 % at 90 %
    assert IV.AD not in IV.judge(high(0.795), 0.9)["admissible"] and IV.AD in IV.judge(high(0.80), 0.9)["admissible"]


def test_gate_m4_needs_two_seeds_and_fails_on_a_deviating_seed():
    seeds = lambda per: {IV.AD: cell(0.90, 1.2, per_seed=per)}
    j = IV.judge({"flood": hazard()}, 0.9)                   # one seed: undetermined
    assert j["selected"] == IV.AD and j["M4"]["flood"] is None
    ok = [(0.90, 1.2), (0.86, 1.3), (0.94, 1.1)]
    assert IV.judge({"flood": hazard(**seeds(ok))}, 0.9)["M4"]["flood"] is True
    assert IV.judge({"flood": hazard(**seeds([(0.90, 1.2), (0.82, 1.2), (0.90, 1.2)]))}, 0.9)["M4"]["flood"] is False
    assert IV.judge({"flood": hazard(**seeds([(0.90, 1.2), (0.90, 1.2), (0.98, 1.2)]))}, 0.9)["M4"]["flood"] is False
    assert IV.judge({"flood": hazard(**seeds([(0.83, 1.0), (0.97, 1.2)]))}, 0.9)["M4"]["flood"] is True   # the edges
    assert IV.judge({"flood": hazard(**seeds([(0.84, 1.2), (0.96, 1.2)]))}, 0.9)["M4"]["flood"] is True   # 83 to 97 %
    assert IV.judge({"flood": hazard(**seeds([(0.90, 1.0), (0.90, 1.21)]))}, 0.9)["M4"]["flood"] is False  # widths apart
    # the gate reads the selected interval, not T: T deviates here and M4 still passes on AD
    j = IV.judge({"flood": hazard(**{**seeds(ok), IV.T: cell(0.90, 1.5, per_seed=[(0.5, 1.0), (0.99, 9.0)])})}, 0.9)
    assert j["selected"] == IV.AD and j["M4"]["flood"] is True
    j = IV.judge({"flood": hazard(**seeds(ok)), "fire": hazard(**seeds([(0.90, 1.2), (0.70, 1.2)]))}, 0.9)
    assert j["M4"] == {"flood": True, "fire": False}


def test_gate_constants_are_those_of_the_contract():
    assert IV.GATE == {"band": 0.05, "sharper_than_symmetric": 0.60, "adaptive_gain": 0.85, "tercile_drop": 0.10,
                       "seed_band": 0.07, "seed_width_ratio": 1.2}
    assert IV.CANDIDATES == (IV.T, IV.TM, IV.AD) and M.KAPPAS == (0.0, 1e-5, 1e-4, 1e-3, 1e-2)
    assert M.RIDGE_ALPHAS == (0.1, 1.0, 10.0, 100.0) and IV.DEFAULTS["inner_folds"] == 5 and IV.DEFAULTS["parts"] == 3
    assert M.EPS == 1.0


def test_a_gate_needs_every_hazard_unless_the_present_one_fails():
    hazards = ["flood", "fire"]
    assert IV.gate(None, {"flood": True, "fire": True}, hazards) is True
    assert IV.gate(None, {"flood": True}, hazards) is None                # burned area missing: undetermined
    assert IV.gate(None, {"flood": False}, hazards) is False              # ... unless the present hazard fails
    assert IV.gate(None, {"flood": True, "fire": False}, hazards) is False
    assert IV.gate(None, {"flood": True, "fire": None}, hazards) is None
    assert IV.gate(None, {"flood": None, "fire": False}, hazards) is False
    assert IV.gate(None, {}, hazards) is None
