"""Round 12, the analysis stages: planted-effect tests of the area intervals, the scale measurement, the error model
and the estimators from reference points, and one synthetic run of the stages through the engine."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from obsflood.config import load_config
from obsflood.r12 import calib as CB
from obsflood.r12 import conformal as CO
from obsflood.r12 import decide as D
from obsflood.r12 import events as E
from obsflood.r12 import headroom as HR
from obsflood.r12 import labels as LB
from obsflood.r12 import mixed as MX
from obsflood.r12 import naive as NV
from obsflood.r12 import scale as SC
from obsflood.r12 import sealed as SE
from obsflood.r12 import units as U
from obsflood.r12.core import MissingInput, R12

# the analysis stages run by the whole-round test (obsflood/r12/stages.py: ANALYSIS)
STAGES_RUN = ["scale", "headroom", "naive", "conformal", "mixed", "tables", "intervals", "budget", "labels", "sealed"]


# ------------------------------------------------------------------------------------------- units
def test_bins_put_the_base_map_on_an_edge_and_histograms_keep_every_labelled_pixel():
    assert U.FINE.index(np.array([0.0]))[0] == U.FINE.zero and U.FINE.index(np.array([-1e-9]))[0] == U.FINE.zero - 1
    assert U.FINE.index(np.array([-99.0, 99.0])).tolist() == [0, U.FINE.n - 1]
    rng = np.random.default_rng(0)
    u = rng.normal(0, 3, (48, 48)).astype(np.float32)
    lab = rng.integers(0, 2, (48, 48)).astype(np.uint8)
    lab[:5] = 255
    h = U.block_hist(u, lab, U.FINE, 16)
    assert h.shape == (3, 3, 2, U.FINE.n) and h.sum() == (lab != 255).sum()
    assert h[..., 1, U.FINE.zero:].sum() == ((u >= 0) & (lab == 1)).sum()
    assert U.coarsen(h, 2).shape[:2] == (2, 2) and U.coarsen(h, 2).sum() == h.sum()


def test_offset_fitted_on_a_histogram_matches_the_pixel_fit_and_matches_the_area():
    rng = np.random.default_rng(1)
    u = rng.normal(-1, 2, (64, 64)).astype(np.float32)
    lab = (rng.random((64, 64)) < D.sigmoid(u + 0.7)).astype(np.uint8)
    h = U.block_hist(u, lab, U.FINE, 64).reshape(2, U.FINE.n)
    a, var = U.fit_offset_hist(h, U.FINE.centres)
    exact, exact_var = CB.fit_offset(u, lab, 0.0, 5.0)
    assert abs(float(a) - exact) < 0.02 and abs(float(var) - exact_var) / exact_var < 0.05
    area = (h.sum(0) * D.sigmoid(U.FINE.centres + float(a))).sum()
    assert abs(area - lab.sum()) < 2.0                       # the maximum-likelihood offset reproduces the area
    empty, prior = U.fit_offset_hist(np.zeros((2, U.FINE.n)), U.FINE.centres, sd=3.0)
    assert float(empty) == 0.0 and float(prior) == 9.0


def test_unit_groups_are_a_deterministic_partition_into_neighbours():
    boxes = np.array([[i % 8 * 0.01, i // 8 * 0.01, i % 8 * 0.01 + 0.01, i // 8 * 0.01 + 0.01] for i in range(64)])
    groups = U.unit_groups(boxes, 64, 4)
    assert sorted(np.concatenate(groups).tolist()) == list(range(64)) and all(g.size == 4 for g in groups)
    xy = E.centres_km(boxes)
    assert max(np.ptp(xy[g], axis=0).max() for g in groups) < 4.0          # compact: 2 x 2 or 1 x 4 chips of ~1 km
    assert [g.tolist() for g in groups] == [g.tolist() for g in U.unit_groups(boxes, 64, 4)]
    plain = U.unit_groups(np.full((7, 4), np.nan), 7, 3)
    assert [g.tolist() for g in plain] == [[0, 1, 2], [3, 4, 5], [6]]
    assert len(U.kept_units(plain, 2)) == 2


def test_conformal_quantile_has_the_finite_sample_rank_and_covers_exchangeable_scores():
    assert U.conformal_quantile(np.arange(10), 0.8) == 8.0              # rank ceil(11 * 0.8) = 9
    assert U.conformal_quantile(np.arange(3), 0.8) == float("inf")      # rank 4 of 3: too few scores
    assert U.two_tailed_quantiles(np.arange(19), 0.9) == (0.0, 18.0)
    rng = np.random.default_rng(2)
    hits, two = [], []
    for _ in range(4000):
        s = rng.standard_t(3, size=20)                                   # 19 calibration scores and one test score
        hits.append(abs(s[-1]) <= U.conformal_quantile(np.abs(s[:-1]), 0.9))
        lo, hi = U.two_tailed_quantiles(s[:-1], 0.9)
        two.append(lo <= s[-1] <= hi)
    assert abs(np.mean(hits) - 0.90) < 0.015 and abs(np.mean(two) - 0.90) < 0.015      # exactly 18 / 20 in expectation
    lo, hi = U.log_interval(100.0, -0.5, 0.5, 1000.0)
    assert lo < 100.0 < hi and U.covers(lo, hi, 100.0)
    assert U.log_interval(100.0, -np.inf, np.inf, 1000.0) == (0.0, 1000.0)
    w = U.wilson(9, 10)
    assert 0.55 < w[0] < 0.9 < w[1] <= 1.0


def test_the_cross_fitting_check_refuses_a_held_out_event_in_its_own_calibration_set():
    class Store:
        events = {n: E.Event(n, "s", f, g, "set", [], np.zeros((0, 4))) for n, f, g in
                  (("a", 0, "g1"), ("b", 1, "g2"), ("c", 1, "g1"), ("r", -1, "g3"))}
    U.assert_cross_fitted(Store, ["b"], 0, ["a"])
    for calibration, tested in ((["a"], ["a"]), (["r"], ["a"]), (["b"], ["b"]), (["c"], ["a"])):
        with pytest.raises(AssertionError):
            U.assert_cross_fitted(Store, calibration, 0, tested)


# ------------------------------------------------------------------------------------------- B0: the planted scale
def test_checkerboard_transfer_recovers_a_planted_range():
    blocks = [4, 8, 16, 32, 64]
    curves = {}
    for rng_px in (32, 64, 0):
        chips = SC.planted_chips(np.random.default_rng(3), 16, 128, rng_px, 1.0)
        curves[rng_px] = SC.transfer_curve(chips, blocks)
    short, long_, none = (SC.planted_check(curves[k], k if k else 32) for k in (32, 64, 0))
    assert short["recovered"] and long_["recovered"], (short, long_)
    assert short["half_length"] < long_["half_length"]                    # a longer range is seen as longer
    assert curves[32][8] > 0.6 and curves[32][32] < 0.5 * curves[32][8]    # the share falls across the planted range
    assert not none["recovered"] and max(curves[0].values()) < 0.2         # nothing planted, nothing found
    assert not SC.planted_check(curves[64], 8)["recovered"]                # and a wrong range is not accepted


def test_semivariogram_grows_with_the_lag_up_to_the_planted_range():
    rng = np.random.default_rng(4)
    u, y = SC.planted_chips(rng, 1, 128, 32, 1.5, base_sd=0.5, base_mean=0.0)[0]
    ss, cnt = SC.semivariogram(y - D.sigmoid(u), [1, 4, 16, 64])
    g = 0.5 * ss / cnt
    assert g[0] < g[1] < g[2] and abs(g[3] - g[2]) < 0.2 * g[2]


# ------------------------------------------------------------------------------------------- D1: pooled scores
def test_thresholds_on_histograms_are_exact_and_the_per_chip_ceiling_is_the_pooled_optimum():
    rng = np.random.default_rng(5)
    chips = []
    for shift in (-1.5, 0.0, 2.0, 0.5):
        u = np.round(rng.normal(0, 2, 4000), 1) + 0.05                    # values on bin centres: no binning error
        chips.append((u, rng.random(4000) < D.sigmoid(u + shift)))
    h = np.stack([U.block_hist(u[None].astype(np.float32), y[None].astype(np.uint8), HR.BINS, 10 ** 6)[0, 0]
                  for u, y in chips])
    for (u, y), hist in zip(chips, h):
        j = int(HR.best_cut(hist[None])[0])
        assert abs(HR.iou_points(HR.counts_at(hist[None], np.array([j]))) - 100 * D.best_iou_cut(u, y)[1]) < 1e-9
    own = HR.iou_points(HR.counts_at(h, HR.best_cut(h)))                  # each chip at its own optimum, pooled
    joint = HR.iou_points(HR.counts_at(h, HR.joint_cuts(h)))              # the optimum of the pooled score
    single = HR.iou_points(HR.counts_at(h.sum(0)[None], HR.best_cut(h.sum(0)[None])))
    assert joint >= own - 1e-9 and joint >= single - 1e-9
    grid = range(60, 141, 4)
    brute = max(HR.iou_points(HR.counts_at(h, np.array([a, b, c, d]))) for a in grid for b in grid for c in grid
                for d in grid)
    assert joint >= brute - 1e-9


# ------------------------------------------------------------------------------------------- B1, B2: the premise
def _planted_events(rng, n_events, chips, pixels, event_sd, chip_sd):
    """Events as lists of readings-like tuples (sum p, sum p (1 - p), true area, total) with planted effects."""
    out = []
    for _ in range(n_events):
        a = rng.normal(0, event_sd)
        sp = spq = true = 0.0
        for _ in range(chips):
            u = rng.normal(-1.0, 2.0, pixels)
            p = D.sigmoid(u)
            sp, spq = sp + p.sum(), spq + (p * (1 - p)).sum()
            true += float((rng.random(pixels) < D.sigmoid(u + a + rng.normal(0, chip_sd))).sum())
        out.append((sp, spq, true, float(chips * pixels)))
    return out


def test_independent_pixel_intervals_undercover_a_planted_common_effect_and_event_level_intervals_cover():
    rng = np.random.default_rng(6)
    level = 0.9
    events = _planted_events(rng, 240, 6, 600, 0.4, 0.4)
    bern = [U.covers(*NV.bernoulli_interval(sp, spq, total, level), true) for sp, spq, true, total in events]
    assert np.mean(bern) < 0.35                                           # calibrated pixels, uncalibrated area
    scores = np.array([float(U.log_score(true, sp)) for sp, _, true, _ in events])
    hits, widths = [], []
    for _ in range(40):
        order = rng.permutation(len(events))
        cal, test = order[:120], order[120:]
        for i in test:
            sp, _, true, total = events[i]
            lo, hi, _ = CO.area_interval(sp, total, scores[cal], level)
            hits.append(U.covers(lo, hi, true))
            widths.append(float(U.relative_width(lo, hi, sp)))
    assert 0.86 < np.mean(hits) < 0.94
    narrow = np.median([float(U.relative_width(*NV.bernoulli_interval(sp, spq, total, level), sp)) for sp, spq, _, total in events])
    premise = CO.judge_premise({"bernoulli": {"coverage": float(np.mean(bern)), "width": narrow}}, float(np.median(widths)), level)
    assert premise[0] is True
    without_effect = _planted_events(rng, 200, 6, 600, 0.0, 0.0)
    assert np.mean([U.covers(*NV.bernoulli_interval(sp, spq, total, level), true)
                    for sp, spq, true, total in without_effect]) > 0.84   # and they are right when pixels are independent


def test_premise_rule_as_written():
    level, w = 0.9, 1.0
    row = lambda c, width: {"coverage": c, "width": width}
    assert CO.judge_premise({"a": row(0.5, 0.1), "b": row(0.9, 1.6)}, w, level)[0] is True      # far, or wide
    assert CO.judge_premise({"a": row(0.5, 0.1), "b": row(0.88, 1.05)}, w, level)[0] is False   # calibrated and narrow
    assert CO.judge_premise({"a": row(0.82, 0.5)}, w, level)[0] is None                         # neither far nor in the band
    assert CO.judge_premise({"a": row(0.9, 1.3)}, w, level)[0] is None                          # in the band, 1.1 < width < 1.5
    assert CO.judge_premise({"a": row(1.0, 9.0)}, w, level)[0] is True                          # a trivially wide interval is no rival
    assert CO.judge_premise({}, w, level)[0] is None


def test_pixel_conformal_sets_and_refolding():
    hist = np.zeros((2, U.FINE.n))
    hist[1, U.FINE.zero + 40] = 90          # hazard pixels at p = sigmoid(2.025)
    hist[0, U.FINE.zero + 40] = 10          # background pixels with the same probability: score 0.88
    q = NV.pixel_quantile(hist, 0.8)
    assert abs(q - (1 - D.sigmoid(2.025))) < 1e-9 and abs(NV.pixel_quantile(hist, 0.95) - D.sigmoid(2.025)) < 1e-9
    lo, hi = NV.pixel_interval(hist.sum(0), q)
    assert (lo, hi) == (100.0, 100.0)                                     # confident pixels: the interval collapses
    assert NV.pixel_interval(hist.sum(0), D.sigmoid(2.025) + 1e-9) == (0.0, 100.0)    # both classes in every set
    rng = np.random.default_rng(7)
    scores = {f"e{i}": float(x) for i, x in enumerate(rng.normal(0, 1, 100))}
    cov = CO.refold_coverage(scores, {k: k for k in scores}, 5, 0.9, 100, rng)
    assert abs(cov.mean() - 0.9) < 0.03 and cov.std() < 0.05


# ------------------------------------------------------------------------------------------- B3: the error model
def test_nested_components_are_recovered_and_the_sampling_variance_is_removed():
    rng = np.random.default_rng(8)
    n_e, n_c, n_b = 150, 20, 9
    ev = np.repeat(np.arange(n_e), n_c * n_b)
    ch = np.tile(np.repeat(np.arange(n_c), n_b), n_e)
    v = rng.uniform(0.02, 0.3, ev.size)
    off = (rng.normal(0.2, 0.6, n_e)[ev] + rng.normal(0, 0.4, n_e * n_c)[ev * n_c + ch] + rng.normal(0, 0.5, ev.size)
           + rng.normal(0, 1, ev.size) * np.sqrt(v))
    c = U.nested_components(U.nested_stats(off, v, ch, ev))
    assert abs(c.event - 0.36) < 0.10 and abs(c.chip - 0.16) < 0.03 and abs(c.block - 0.25) < 0.03
    assert abs(c.mean - 0.2) < 0.15
    uncorrected = U.nested_components(U.nested_stats(off, np.zeros_like(v), ch, ev))
    assert uncorrected.block > c.block + 0.1                              # the fit noise would be counted as field
    e2, c2, m2 = U.event_chip_components(off[::n_b], v[::n_b], ev[::n_b])
    assert abs(e2 - 0.36) < 0.10 and abs(c2 - (0.16 + 0.25)) < 0.05 and abs(m2 - 0.2) < 0.15


def _reading(rng, chips, size, shifts, name="e", fold=0):
    labs, zs = [], []
    for c in range(chips):
        u = rng.normal(-0.5, 2.0, (size, size)).astype(np.float32)
        labs.append((rng.random((size, size)) < D.sigmoid(u + shifts[c])).astype(np.uint8))
        zs.append(u[None])
    ev = E.Event(name, "s", fold, name, "set", [str(c) for c in range(chips)], np.full((chips, 4), np.nan))
    arrays = U.summarise(E.Arrays(ev, labs, zs), [CB.View(0, 0.0, 1.0, fold)], 20.0)
    return U.EventUnits(ev, 3, arrays).target()


def test_error_model_recovers_planted_event_and_chip_effects_from_pixels():
    rng = np.random.default_rng(9)
    readings = []
    for i in range(60):
        a = rng.normal(0.3, 0.6)
        readings.append(_reading(rng, 8, 32, a + rng.normal(0, 0.4, 8), name=f"e{i}"))
    rd = readings[0]
    off, var = rd.offsets()
    assert np.allclose(U.interp_tables(rd.tables(), off[None])[0], rd.n1, rtol=0.03, atol=3.0)   # area-matching offsets
    comp, info = MX.fit_components(readings, 0.25, 1.0)
    assert abs(comp.event - 0.36) < 0.15 and abs(comp.chip - 0.16) < 0.05 and abs(comp.mean - 0.3) < 0.2, comp
    assert comp.block < 0.05 and info["events"] == 60                     # no field was planted within chips
    sd, unit_sd = MX.predictive_sd(rd, comp, [np.arange(4), np.arange(4, 8)], np.random.default_rng(0), 400)
    truth = np.std([np.log(r.true + 1.0) - np.log(r.pred + 1.0) for r in readings])
    assert 0.6 * truth < sd < 1.6 * truth and (unit_sd > sd * 0.9).all()  # the sd is on the scale of the real errors
    fit, cal = MX.split_halves([f"e{i}" for i in range(10)], {f"e{i}": f"g{i // 2}" for i in range(10)}, 0.5, 0, "x")
    assert len(fit) + len(cal) == 10 and not {int(n[1:]) // 2 for n in fit} & {int(n[1:]) // 2 for n in cal}


def test_gate_b3_conditions_and_matched_width():
    curve = [{"coverage": 0.8, "median_rel_width": 0.5}, {"coverage": 0.9, "median_rel_width": 0.8},
             {"coverage": 1.0, "median_rel_width": 2.0}]
    assert MX.matched_width(curve, 0.9) == 0.8 and MX.matched_width(curve, 0.95) == 2.0
    assert MX.matched_width(curve[:2], 0.95) == float("inf")
    assert MX.judge(0.8, 0.8, 1.0, 0.8, 0.9, 0.9)["pass"]
    assert not MX.judge(0.8, 0.9, 1.0, 0.8, 0.9, 0.9)["sharper_than_b2"]     # narrower only by covering less
    assert not MX.judge(0.86, 0.8, 1.0, 0.9, 0.9, 0.9)["sharper_than_b2"]
    assert not MX.judge(0.8, 0.8, 1.0, 0.7, 0.9, 0.9)["not_worse_than_cqr"]
    assert not MX.judge(0.8, 0.8, 1.0, 0.8, 0.99, 0.9)["units_cover"]


def test_conformalised_quantile_regression_covers():
    rng = np.random.default_rng(10)
    hits = []
    for _ in range(30):
        x = rng.normal(size=(150, 2))
        y = 0.5 * x[:, 0] + rng.normal(0, 0.3 + 0.3 * (x[:, 1] > 0), 150)
        models = MX.quantile_models("linear", x[:60], y[:60], 0.9, {}, 0)
        lo, hi = MX.cqr_bounds(models, x[60:110], y[60:110], x[110:], 0.9)
        hits.append(np.mean((lo <= y[110:]) & (y[110:] <= hi)))
    assert 0.86 < np.mean(hits) < 0.95


# ------------------------------------------------------------------------------------------- B4: reference points
def _population(rng, n_map, n_rest, p_map, p_rest):
    u = np.r_[rng.uniform(0.2, 4, n_map), rng.uniform(-6, -0.2, n_rest)]
    y = np.r_[rng.random(n_map) < p_map, rng.random(n_rest) < p_rest].astype(float)
    return u, y


def test_design_based_estimators_are_unbiased_and_cover_on_a_finite_population():
    rng = np.random.default_rng(11)
    u, y = _population(rng, 3000, 20000, 0.7, 0.1)
    p = D.sigmoid(u)
    sizes, level, reps = [3000, 20000], 0.9, 3000
    take = LB.allocate(100, *sizes)
    assert take == (50, 50) and LB.allocate(100, 20, 500) == (20, 80) and LB.allocate(100, 500, 10) == (90, 10)
    idx = [np.stack([rng.choice(sizes[0], take[0], replace=False) for _ in range(reps)]),
           3000 + np.stack([rng.choice(sizes[1], take[1], replace=False) for _ in range(reps)])]
    truth = y.sum()
    est, lo, hi = LB.stratified([y[i] for i in idx], sizes, level)
    spread = est.std() / math.sqrt(reps)
    assert abs(est.mean() - truth) < 4 * spread and 0.86 < U.covers(lo, hi, truth).mean() < 0.94
    d_est, d_lo, d_hi = LB.stratified([y[i] - p[i] for i in idx], sizes, level, base=p.sum())
    assert abs(d_est.mean() - truth) < 4 * d_est.std() / math.sqrt(reps) and 0.86 < U.covers(d_lo, d_hi, truth).mean() < 0.94
    e_est, e_lo, e_hi = LB.stratified_exact([y[i].sum(1) for i in idx], list(take), sizes, level)
    assert np.allclose(e_est, est) and U.covers(e_lo, e_hi, truth).mean() >= 0.9
    assert np.median(e_hi - e_lo) > np.median(hi - lo)
    # hazard hidden in the background stratum at a low rate: most samples of that stratum hold no hazard point, the
    # Normal interval of the stratified estimator then has no width there, and only the exact variant covers
    u2, y2 = _population(rng, 300, 20000, 0.98, 0.01)
    sizes2 = [300, 20000]
    idx2 = [np.stack([rng.choice(300, 50, replace=False) for _ in range(reps)]),
            300 + np.stack([rng.choice(20000, 50, replace=False) for _ in range(reps)])]
    truth2 = y2.sum()
    est2, lo2, hi2 = LB.stratified([y2[i] for i in idx2], sizes2, level)
    x_est, x_lo, x_hi = LB.stratified_exact([y2[i].sum(1) for i in idx2], [50, 50], sizes2, level)
    assert abs(est2.mean() - truth2) < 4 * est2.std() / math.sqrt(reps)
    assert U.covers(lo2, hi2, truth2).mean() < 0.7 and U.covers(x_lo, x_hi, truth2).mean() >= 0.9
    census = LB.stratified([y[:3000][None], y[3000:][None]], sizes, level)
    assert census[0][0] == truth and census[1][0] == truth == census[2][0]       # a census has no width


def test_model_based_update_recovers_planted_offsets_and_tightens_with_points():
    rng = np.random.default_rng(12)
    chips, n, reps = 6, 240, 400
    a_true = rng.normal(0.3, 1.0, reps)                                   # effects drawn from the model's own prior
    b_true = rng.normal(0, 0.5, (reps, chips))
    u = rng.normal(-0.5, 2.0, (reps, n))
    chip = rng.integers(0, chips, (reps, n))
    y = (rng.random((reps, n)) < D.sigmoid(u + a_true[:, None] + np.take_along_axis(b_true, chip, 1))).astype(float)
    post = LB.posterior(u, y, chip, chips, 1.0, np.full(chips, 0.5), mean=0.3)
    truth = a_true[:, None] + b_true
    error = post["a"][:, None] + post["b"] - truth
    assert abs(error.mean()) < 0.03 and error.std() < 0.45 < truth.std()  # unbiased, and far better than the prior
    shifts = LB.posterior_shifts(post, rng, 300)
    covered = (np.quantile(shifts, 0.05, axis=1) <= truth) & (truth <= np.quantile(shifts, 0.95, axis=1))
    assert 0.86 < covered.mean() < 0.94                                   # the Laplace posterior is calibrated
    few = LB.posterior(u[:, :40], y[:, :40], chip[:, :40], chips, 1.0, np.full(chips, 0.5))
    assert (post["schur"] > few["schur"]).mean() > 0.95
    none = LB.posterior(u[:, :0], y[:, :0], chip[:, :0], chips, 1.0, np.full(chips, 0.5), mean=0.3)
    assert np.allclose(none["a"], 0.3) and np.allclose(none["schur"], 1.0)   # without points: the prior
    w = LB.design_weights((50, 50), (1000, 9000))
    assert abs(w.sum() - w.sum() ** 2 / (w ** 2).sum()) < 1e-9 and w[0] * 9 == pytest.approx(w[-1])
    tp, fp = LB.chip_tails(np.ones((2, 2, U.FINE.n)))
    assert LB.corrected_iou(tp, fp, np.zeros((1, 2)))[0] == pytest.approx(100 * 240 / (480 + 240))


# ------------------------------------------------------------------------------------------- B4: the variance floor
def test_variance_floor_gives_a_stratum_without_spread_a_positive_width():
    level = 0.9
    flat = np.full((3, 10), -0.1)                                         # ten sampled residuals, all identical
    lower, upper = -0.3, 0.95                                             # p in [0.05, 0.3]: y - p in [-0.3, 0.95]
    f = LB.floored_variance(flat, lower, upper)
    by_hand = np.var(np.r_[np.full(10, -0.1), lower, upper], ddof=1)
    assert np.allclose(f, by_hand) and by_hand >= (upper - lower) ** 2 / (2 * 11) > 0
    assert np.allclose(LB.floored_variance(flat[:, :1], lower, upper), np.var([-0.1, lower, upper], ddof=1))
    with pytest.raises(ValueError):
        LB.floored_variance(flat[:, :0], lower, upper)
    spread = np.tile(np.r_[np.full(5, lower), np.full(5, upper)], (3, 1))   # a sample already at both ends
    assert np.allclose(LB.floored_variance(spread, lower, upper), spread.var(axis=1, ddof=1))   # the plain variance
    # one stratum of 1000 pixels: the Normal interval of the difference estimator has no width, the floored one has
    plain = LB.stratified([flat], [1000], level, base=50.0)
    est, lo, hi, dof = LB.difference_floor([flat], [1000], [(lower, upper)], level, base=50.0)
    assert np.allclose(plain[2] - plain[1], 0.0) and np.allclose(est, plain[0]) and np.allclose(est, -50.0)
    half = st_t(level, 9) * math.sqrt(1000 ** 2 * (1 - 10 / 1000) * by_hand / 10)
    assert np.allclose(dof, 9.0) and np.allclose(hi - est, half) and np.allclose(est - lo, half) and half > 0
    # two strata: Satterthwaite between the smallest stratum's n - 1 and the sum; a census adds neither width nor freedom
    rng = np.random.default_rng(20)
    a, b = rng.uniform(-0.9, 0.4, (200, 12)), rng.uniform(-0.4, 0.9, (200, 30))
    est2, lo2, hi2, dof2 = LB.difference_floor([a, b], [500, 9000], [(-1.0, 0.5), (-0.5, 1.0)], level)
    n_est, n_lo, n_hi = LB.stratified([a, b], [500, 9000], level)
    assert np.allclose(est2, n_est) and ((hi2 - lo2) > (n_hi - n_lo)).all()      # never shorter than the Normal one
    assert (dof2 >= 11 - 1e-9).all() and (dof2 <= 11 + 29 + 1e-9).all()
    census = LB.difference_floor([a, b[:, :20]], [500, 20], [(-1.0, 0.5), (-0.5, 1.0)], level)
    assert np.allclose(census[3], 11.0)
    whole = LB.difference_floor([a[:, :5], b[:, :20]], [5, 20], [(-1.0, 0.5), (-0.5, 1.0)], level)
    assert np.allclose(whole[2] - whole[1], 0.0) and np.isfinite(whole[0]).all()
    assert np.isnan(LB.difference_floor([a[:, :0], b], [500, 9000], [(-1.0, 0.5), (-0.5, 1.0)], level)[0]).all()
    assert np.isfinite(LB.difference_floor([a[:, :0], b], [0, 9000], [(0.0, 0.0), (-0.5, 1.0)], level)[0]).all()
    single = LB.difference_floor([a[:, :1], b], [500, 9000], [(-1.0, 0.5), (-0.5, 1.0)], level)
    assert np.isfinite(single[1]).all() and (single[3] >= 1.0).all()             # one point: the floor alone, 1 d.o.f.


def st_t(level: float, dof: float) -> float:
    from scipy import stats
    return float(stats.t.ppf(0.5 + level / 2.0, dof))


def test_variance_floor_interval_covers_a_rare_class_better_than_the_normal_one():
    """Measured on one planted population, not a guarantee: a confident map (probabilities near 0 and 1) with hazard
    hidden in the background stratum at 1 %, so that most samples of that stratum show identical residuals."""
    rng = np.random.default_rng(21)
    u = np.r_[rng.uniform(4, 8, 300), rng.uniform(-9, -5, 20000)]
    y = np.r_[rng.random(300) < 0.98, rng.random(20000) < 0.01].astype(float)
    p = D.sigmoid(u)
    sizes, level, reps = [300, 20000], 0.9, 3000
    idx = [np.stack([rng.choice(300, 50, replace=False) for _ in range(reps)]),
           300 + np.stack([rng.choice(20000, 50, replace=False) for _ in range(reps)])]
    resid = [y[i] - p[i] for i in idx]
    ranges = [(-p[:300].max(), 1 - p[:300].min()), (-p[300:].max(), 1 - p[300:].min())]
    truth = y.sum()
    d_est, d_lo, d_hi = LB.stratified(resid, sizes, level, base=p.sum())
    f_est, f_lo, f_hi, _ = LB.difference_floor(resid, sizes, ranges, level, base=p.sum())
    plain, floored = U.covers(d_lo, d_hi, truth).mean(), U.covers(f_lo, f_hi, truth).mean()
    assert np.allclose(d_est, f_est) and plain < 0.6 and floored >= 0.9
    x_est, x_lo, x_hi = LB.stratified_exact([y[i].sum(1) for i in idx], [50, 50], sizes, level)
    assert np.median(f_hi - f_lo) < np.median(x_hi - x_lo)                 # and it is shorter than the exact interval


def test_budgets_are_a_checked_setting():
    assert LB.budgets_of(LB.DEFAULTS) == [0, 25, 50, 100, 200, 400]
    assert max(LB.budgets_of(LB.QUICK)) < 400 and max(LB.budgets_of(LB.SYNTHETIC)) < 400
    assert LB.budgets_of({"budgets": [100, 0, 25]}) == [0, 25, 100]
    for bad in ([], [0, -5], [10, 10], [2.5], [True]):
        with pytest.raises(ValueError):
            LB.budgets_of({"budgets": bad})


# ------------------------------------------------------------------------------------------- B4: the continuum
def _estimator_rows(hazard="flood"):
    rows = [{"hazard": hazard, "points": 0, "estimator": LB.MODEL, "events": 4, "coverage_events": 4, "coverage": 0.75,
             "coverage_lo": 0.5, "coverage_hi": 1.0, "half_width": 0.9}]
    for n in (25, 100):
        for k, est in enumerate(LB.ESTIMATORS):
            rows.append({"hazard": hazard, "points": n, "estimator": est, "events": 4, "coverage_events": 4,
                         "coverage": 0.7 + 0.05 * k, "coverage_lo": 0.5, "coverage_hi": 1.0,
                         "half_width": (0.0 if est == "stratified" and n == 25 else 2.0 / (k + 1)) * 25 / n})
    rows.append({"hazard": hazard, "points": 400, "estimator": "stratified", "events": 4, "coverage_events": 0})
    return rows


def test_continuum_without_the_outputs_of_the_stage_intervals(tmp_path):
    boot = {"n_boot": 50, "seed": 0}
    first, note = LB.selected_interval(tmp_path / "intervals", "flood", 0.9, boot)
    assert first is None and "has not run" in note and "selection.json" in note and "events.csv" in note
    rows = LB.continuum_rows(_estimator_rows(), first)
    assert [x["points"] for x in rows] == [0] + [25] * 5 + [100] * 5 + [400]
    assert [x["kind"] for x in rows[:6]] == ["model-based"] + ["design-based"] * 4 + ["model-based"]
    assert not any(x["kind"].startswith("event-level") for x in rows)
    assert "half_width" not in rows[-1] and rows[-1]["width_events"] == 0     # an empty cell keeps its count, no nan
    paths = LB.continuum_figure(rows, tmp_path / "continuum_flood", 0.9, "floods")
    assert all((tmp_path / f"continuum_flood{ext}").stat().st_size > 0 for ext in (".png", ".pdf", ".csv")) and len(paths) == 2


def test_continuum_with_the_outputs_of_the_stage_intervals(tmp_path):
    from obsflood.io import read_csv, write_csv, write_json
    boot = {"n_boot": 50, "seed": 0}
    folder = tmp_path / "intervals"
    folder.mkdir()
    row = lambda event, method, width, covered, scope="flood", kind="corpus": {
        "scope": scope, "hazard": scope.split("_")[0], "event": event, "set": kind, "method": method, "level": 0.9,
        "covered": covered, "rel_width": width}
    write_csv(folder / "events.csv", [
        row("a", "chosen", 1.0, True), row("b", "chosen", 3.0, True), row("c", "chosen", 2.0, False),
        row("d", "chosen", float("nan"), False),                           # no finite interval: counted, not covered
        row("a", "other", 9.0, True), row("r", "chosen", 9.0, True, kind="reference"),
        row("a", "chosen", 9.0, True, scope="flood_s1"), row("f", "chosen", 0.4, True, scope="fire")])
    write_json(folder / "selection.json", {"selected": "chosen", "level": 0.9})
    first, note = LB.selected_interval(folder, "flood", 0.9, boot)
    assert note == "" and first["points"] == 0 and "chosen" in first["estimator"]
    assert (first["events"], first["width_events"], first["without_finite_interval"]) == (4, 3, 1)
    assert first["half_width"] == pytest.approx(1.0) and first["coverage"] == pytest.approx(0.5)   # median 2.0, halved
    assert LB.selected_interval(folder, "fire", 0.9, boot)[0]["half_width"] == pytest.approx(0.2)
    assert LB.selected_interval(folder, "flood", 0.8, boot)[0] is None                 # made at another level
    missing, why = LB.selected_interval(folder, "flood_time", 0.9, boot)
    assert missing is None and "flood_time" in why
    rows = LB.continuum_rows(_estimator_rows(), first)
    assert rows[0] is not first and rows[0]["kind"].startswith("event-level") and len(rows) == 13
    LB.continuum_figure(rows, tmp_path / "continuum_flood", 0.9, "floods")
    drawn = read_csv(tmp_path / "continuum_flood.csv")
    assert len(drawn) == 13 and drawn[0]["points"] == "0" and float(drawn[0]["half_width"]) == pytest.approx(1.0)
    assert (tmp_path / "continuum_flood.png").is_file() and (tmp_path / "continuum_flood.pdf").is_file()


def test_an_event_without_hazard_anywhere_gives_counts_and_no_numpy_warning():
    rng = np.random.default_rng(22)
    labs, zs = [], []
    for _ in range(3):
        u = rng.normal(-8.0, 0.5, (16, 16)).astype(np.float32)             # no mapped hazard, none in the labels
        labs.append(np.zeros((16, 16), np.uint8))
        zs.append(np.stack([u, u, u]))
    ev = E.Event("dry", "s", 0, "dry", "set", ["a", "b", "c"], np.full((3, 4), np.nan))
    a = E.Arrays(ev, labs, zs)
    views = [CB.View(v, 0.0, 1.0, 0) for v in range(3)]
    rd = U.EventUnits(ev, 3, U.summarise(a, views, 10.0)).target()
    s = dict(LB.DEFAULTS, budgets=[0, 25, 50], replications=8, draws=20)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                     # the IoU of this event is undefined
        study = LB.event_study(a, views[0], rd, U.Components(0.2, 0.05, 0.0), U.units_of(ev, 2, 1), s, 0.9, rng)
        rows = {use: LB._aggregate({"dry": study}, ("use", 50, use), {"n_boot": 20, "seed": 0}) for use in LB.USES}
        none = LB._aggregate({"dry": study}, ("unit", 400, "design-based"), {"n_boot": 20, "seed": 0})
    assert math.isnan(study["iou_source"])
    for use in LB.USES:
        assert study[("use", 50, use)]["iou_replications"] == 0 and "iou_gain" not in study[("use", 50, use)]
        assert rows[use]["events"] == 1 and rows[use]["iou_events"] == 0 and "iou_gain" not in rows[use]
        assert LB._ci(rows[use], "iou_gain", "iou_lo", "iou_hi", "iou_events") == "n = 0"
    assert study[("event", 25, LB.DIFF_T)]["with_interval"] == 8 and study[("event", 25, LB.DIFF_T)]["coverage"] == 1.0
    assert rows["split"]["coverage_events"] == 1 and rows["all for the correction"]["coverage_events"] == 0
    assert none == {"events": 0, "coverage_events": 0} and LB._cell(none, "half_width") == "n = 0"


# ------------------------------------------------------------------------------------------- chips of two sizes
def test_an_event_with_two_chip_sizes_runs_through_every_per_event_function():
    rng = np.random.default_rng(15)
    shapes = [(64, 64), (64, 64), (48, 40), (24, 24), (64, 64), (48, 40)]
    labs, zs = [], []
    for shape in shapes:
        u = rng.normal(-0.5, 2.0, shape).astype(np.float32)
        lab = (rng.random(shape) < D.sigmoid(u + 0.4)).astype(np.uint8)
        lab[:2, :3] = 255
        labs.append(lab)
        zs.append(np.stack([u, u + 0.1, u - 0.1]))
    boxes = np.array([[i * 0.01, 0.0, i * 0.01 + 0.006, 0.006] for i in range(len(shapes))])
    ev = E.Event("mixed", "s", 0, "mixed", "set", [str(i) for i in range(len(shapes))], boxes)
    a = E.Arrays(ev, labs, zs)
    views = [CB.View(v, 0.0, 1.0, 0) for v in range(3)]
    pixels = sum(int((lab != 255).sum()) for lab in labs)
    eu = U.EventUnits(ev, 3, U.summarise(a, views, 10.0))
    rd = eu.target()
    assert rd.pixels == pixels and rd.hist.sum() == pixels and rd.true == sum(int((lab == 1).sum()) for lab in labs)
    blocks = np.isfinite(rd.boff).sum(1)
    assert blocks.tolist() == [16, 16, 30, 9, 16, 30]                    # each chip on its own block grid
    assert eu.training(1).pixels == pixels and len(U.units_of(ev, 2, 1)) == 3
    comp, _ = MX.fit_components([rd, eu.training(1)], 0.25, 1.0)
    sd, unit_sd = MX.predictive_sd(rd, comp, U.units_of(ev, 2, 1), rng, 50)
    assert sd > 0 and unit_sd.shape == (3,)
    s = dict(SC.DEFAULTS, chips_per_event=6, blocks_m=[40.0, 80.0, 160.0, 320.0], lags_m=[10.0, 40.0, 160.0, 320.0])
    m = SC.event_measure(a, views[0], {"weak": 5.0, "calib": 0.5}, s, 10.0, rng)
    assert sorted(m["blocks"]["weak"]) == [4, 8, 16, 32] and m["located"] and sorted(m["gamma"]) == [1, 4, 16, 32]
    assert m["blocks"]["weak"][4]["pixels"] == pixels                     # every chip is measured at the smallest block
    assert m["blocks"]["weak"][32]["pixels"] == pixels - int((labs[3] != 255).sum())   # the 24-px chip cannot hold 32 px twice
    assert m["blocks"]["weak"][32]["local_den"] == 0 and m["blocks"]["weak"][8]["local_den"] > 0
    assert m["component_px"] == {16, 8} and m["chipwise"]["weak"]["pixels"] == pixels
    designs = HR.event_designs(a, views[0], [4, 8, 16, 32, 64], 5.0, rng, 2)
    assert designs["pixels"] == pixels and "checkerboard 32" in designs and "checkerboard 64" not in designs
    assert {"same pixels", "random pixels", "half chips", "random chips", "nearest chip", "one end / the other"} <= set(designs)
    assert designs["same pixels"][0] >= designs["source cut"][0]
    study = LB.event_study(a, views[0], rd, comp, U.units_of(ev, 2, 1), dict(LB.DEFAULTS, replications=20, draws=40),
                           0.9, rng)
    assert study["pixels"] == pixels and ("event", 200, "difference") in study and ("use", 100, "split") in study
    assert all(("event", n, LB.DIFF_T) in study for n in (25, 50, 100, 200, 400)) and ("event", 0, LB.MODEL) in study
    floored, plain = study[("event", 400, LB.DIFF_T)], study[("event", 400, "difference")]
    assert floored["with_interval"] == floored["replications"] == 20 and floored["half_width"] >= plain["half_width"]


# ------------------------------------------------------------------------------------------- hazards, gates, loading
class _Run:
    """The two attributes of the run context the hazard helpers read."""

    def __init__(self, ready):
        self.ready = ready

    def scopes(self):
        from obsflood.r12.core import Scope
        return [Scope("flood", "floods"), Scope("fire", "burned area")]


def test_burned_area_cannot_discard_flood_results(monkeypatch):
    r = _Run(["flood", "fire"])
    monkeypatch.setattr(E, "ready_scopes", lambda run: [sc for sc in run.scopes() if sc.name in run.ready])
    written = []

    def work(scope):
        if scope.name == "fire":
            raise RuntimeError("burned area broke")
        return {"rows": [scope.name]}
    done, failed, missing = U.over_hazards(r, "stage", work, lambda d: written.append(sorted(d)))
    assert list(done) == ["flood"] and "RuntimeError: burned area broke" in failed["fire"] and missing == []
    assert written == [["flood"], ["flood"]]                               # written before burned area, and again after
    written.clear()

    def write(d):
        written.append(sorted(d))
        if "fire" in d:
            raise ValueError("a figure of burned area broke")
    done, failed, _ = U.over_hazards(r, "stage", lambda scope: {"rows": [scope.name]}, write)
    assert list(done) == ["flood"] and "fire" in failed and written[-1] == ["flood"]
    with pytest.raises(RuntimeError):                                      # an error of the flood scope is never caught
        U.over_hazards(r, "stage", lambda scope: (_ for _ in ()).throw(RuntimeError("floods broke")), lambda d: None)
    done, failed, missing = U.over_hazards(_Run(["flood"]), "stage", lambda scope: 1, lambda d: None)
    assert done == {"flood": 1} and not failed and missing == ["burned area"]
    from obsflood.r12.core import DataProblem
    with pytest.raises(DataProblem):
        U.over_hazards(_Run([]), "stage", lambda scope: 1, lambda d: None)


def test_a_gate_cannot_pass_on_floods_alone():
    r = _Run(["flood", "fire"])
    assert U.gate_state(r, {"flood": True, "fire": True}, {}, [])[0] is True
    assert U.gate_state(r, {"flood": True, "fire": False}, {}, [])[0] is False
    assert U.gate_state(r, {"flood": True, "fire": None}, {}, [])[0] is None
    passed, note = U.gate_state(r, {"flood": True}, {}, ["burned area"])
    assert passed is None and "burned area" in note                        # not ready: undetermined, with the reason
    passed, note = U.gate_state(r, {"flood": True}, {"fire": "RuntimeError: x"}, [])
    assert passed is None and "failed" in note                             # failed: undetermined as well
    assert U.gate_state(r, {"flood": False}, {}, ["burned area"])[0] is False     # a gate that fails on floods fails
    assert U.gate_state(r, {"flood": False}, {"fire": "x"}, [])[0] is False


class _Summaries:
    def __init__(self, units):
        self.units = units

    def load(self, name):
        return self.units[name]


def _tiny_event(rng, name, fold, labelled=True, hazard=True):
    shape = (16, 16)
    labs, zs = [], []
    for _ in range(2):
        u = rng.normal(0.0, 2.0, shape).astype(np.float32)
        lab = (rng.random(shape) < D.sigmoid(u)).astype(np.uint8) if hazard else np.zeros(shape, np.uint8)
        labs.append(lab if labelled else np.full(shape, 255, np.uint8))
        zs.append(np.stack([u, u, u]))
    ev = E.Event(name, "s", fold, name, "set", ["a", "b"], np.full((2, 4), np.nan))
    a = E.Arrays(ev, labs, zs)
    views = [CB.View(v, 0.0, 1.0, 0) for v in range(3)]
    return a, views, U.EventUnits(ev, 3, U.summarise(a, views, 10.0))


def test_events_without_a_labelled_pixel_are_skipped_and_counted():
    rng = np.random.default_rng(16)
    made = {n: _tiny_event(rng, n, f, labelled=lab, hazard=haz) for n, f, lab, haz in
            (("e0", 0, True, True), ("e1", 1, True, False), ("e2", 2, True, True), ("blank", 1, False, True))}

    class Store:
        k = 3
        events = {n: m[2].event for n, m in made.items()}

        @staticmethod
        def names():
            return sorted(made)
    target, train, unlabelled = CO.event_scores(Store, _Summaries({n: m[2] for n, m in made.items()}))
    assert unlabelled == ["blank"] and sorted(target) == ["e0", "e1", "e2"]
    assert sorted(train) == [("e0", 1), ("e0", 2), ("e1", 0), ("e1", 2), ("e2", 0), ("e2", 1)]
    zero = CO.hazard_free(Store, ["e0", "e1", "e2"], target, 0, "calibration")
    assert zero["without_hazard"] == 1 and zero["share"] == pytest.approx(1 / 3) and zero["events"] == 3
    assert train[("e1", 0)] < -3.0                                          # log(0 + eps) - log(prediction + eps)
    a, views, eu = made["blank"]
    comp = U.Components(0.2, 0.05, 0.0)
    assert LB.event_study(a, views[0], eu.target(), comp, [], dict(LB.DEFAULTS, replications=5, draws=10), 0.9, rng) is None
    a, views, eu = made["e0"]
    study = LB.event_study(a, views[0], eu.target(), comp, [], dict(LB.DEFAULTS, replications=5, draws=10), 0.9, rng)
    assert study is not None and study["pixels"] == 512


def test_events_are_loaded_with_only_the_arrays_the_stages_need(tmp_path):
    from obsflood.io import save_npz
    asked = []

    class Chips:
        def load(self, cid, keys=None):
            asked.append((cid, tuple(keys)))
            return {"label": np.ones((4, 4), np.uint8), "valid": np.ones((4, 4), np.uint8), "meta": {"chip_id": cid, "label_scheme": "water2"}}

    class Store:
        base = tmp_path
        sets = {"set": Chips()}
        events = {"e": E.Event("e", "s", 0, "e", "set", ["c0", "c1"], np.full((2, 4), np.nan))}
    (tmp_path / "views").mkdir()
    for cid in ("c0", "c1"):
        save_npz(tmp_path / "views" / f"{cid}.npz", {"z": np.zeros((3, 4, 4), np.float16), "other": np.zeros(5)})
    a = U.load_event(Store, "e")
    assert asked == [("c0", ("label", "valid")), ("c1", ("label", "valid"))]
    assert len(a) == 2 and a.z[0].shape == (3, 4, 4) and a.labels[0].shape == (4, 4) and not a.inputs and not a.sar


# ------------------------------------------------------------------------------------------- B5: the inventory
def test_sealed_inventory_counts_files_and_never_asks_for_a_label_layer(tmp_path):
    class Store:
        tiles_root = tmp_path / "tiles"
    for tile, layers in (("ds1/a", ("native", "unified", "labels")), ("ds1/b", ("native",)), ("ds2/c", ())):
        folder = Store.tiles_root / tile
        folder.mkdir(parents=True)
        for layer in layers:
            (folder / f"{layer}.npz").write_bytes(b"not an archive: the inventory must not open it")
    rows = SE.inventory(Store, ["ds1/a", "ds1/b", "ds2/c"])
    assert rows == [{"dataset": "ds1", "sealed_tiles": 2, "with_native": 2, "with_unified": 1, "with_both": 1},
                    {"dataset": "ds2", "sealed_tiles": 1, "with_native": 0, "with_unified": 0, "with_both": 0}]
    for layer in ("labels", "cems", "cemsref", "derived"):
        with pytest.raises(ValueError):
            SE.layer_exists(Store, "ds1/a", layer)


# ------------------------------------------------------------------------------------------- the stages, end to end
def test_analysis_stages_run_through_the_engine_on_the_synthetic_world(tmp_path):
    from obsflood.io import read_csv, read_json
    from obsflood.r12.stages import ANALYSIS, CHECKS, ENGINE
    assert tuple(STAGES_RUN) == ANALYSIS[:len(STAGES_RUN)]      # the stages of round 13 have their own tests
    overrides = ["r12.bootstrap=100", "r12.labels.replications=20", "r12.labels.draws=50", "r12.conformal.refolds=50",
                 "r12.mixed.unit_repeats=20", "r12.mixed.draws=100"]
    r = R12.build(load_config("configs/r12.yaml", []), profile="full", synthetic=True, runs_root=tmp_path,
                  overrides=overrides)
    r.out.mkdir(parents=True, exist_ok=True)
    results = ENGINE.run(r, only=STAGES_RUN)
    for stage in STAGES_RUN:
        res = results[stage]
        if stage == "sealed":
            assert res["status"] == "skipped" and "synthetic" in res["why"]
            continue
        if stage == "tables":                                              # a data product: no check, no figure
            assert res["status"] == "done" and res["why"] and res["stamp"]
            continue
        assert res.get("verdict", "").startswith("indicative_"), (stage, res.get("status"), res.get("why"))
        assert res["why"] and res["stamp"] and list(r.stage_dir(stage).glob("*.png"))
        for png in r.stage_dir(stage).glob("*.png"):                       # no figure without its numbers
            assert png.with_suffix(".pdf").is_file()
            assert png.with_suffix(".csv").is_file(), png
    # every check of the round is reported by its stage (which verdict an indicative run gives is not asserted)
    reported = {stage: set(results[stage].get("checks") or results[stage]["check"].replace("(intervals)", "").split())
                for stage in STAGES_RUN if stage in CHECKS}
    assert reported == {"scale": {"B0"}, "headroom": {"D1"}, "naive": {"B1"}, "conformal": {"B1", "B2"},
                        "mixed": {"B3"}, "intervals": {"M1", "M2", "M3", "M4", "M5"}, "budget": {"M6"},
                        "labels": {"B4"}, "sealed": {"B5"}}
    assert results["scale"]["planted"]["recovered"]
    assert results["naive"]["verdict"] == "indicative_reported" and results["labels"]["verdict"] == "indicative_reported"
    level = results["conformal"]["level"]
    rows = [x for x in read_csv(r.stage_dir("conformal") / "events.csv")
            if x["kind"] == "symmetric" and x["set"] == "corpus" and abs(float(x["level"]) - level) < 1e-9]
    flood = [x for x in rows if x["hazard"] == "flood"]
    assert len(flood) == 15 and all(float(x["lo"]) <= float(x["hi"]) for x in flood)
    assert results["conformal"]["hazards"]["flood"]["gate"]["coverage"] == pytest.approx(
        np.mean([x["covered"] == "True" for x in flood]))
    comps = read_json(r.stage_dir("mixed") / "components.json")["hazards"]["flood"]
    assert sorted(comps) == ["0", "1", "2"] and all(c["used"]["event"] >= 0 for c in comps.values())
    # labels (B4): the budgets of the synthetic profile, the new interval next to the old rows, and the continuum with
    # the interval selected by the stage intervals as its point without reference points
    labels = results["labels"]
    budgets = LB.budgets_of(LB.SYNTHETIC)
    assert labels["budgets"] == budgets and "flood" in labels["hazards"]
    flood = [x for x in labels["estimators"] if x["hazard"] == "flood"]
    assert {(x["points"], x["estimator"]) for x in flood} == (
        {(n, est) for n in budgets if n > 0 for est in LB.ESTIMATORS} | {(0, LB.MODEL)})
    assert all(x["events"] == labels["hazards"]["flood"]["events"] for x in flood)
    assert all(x["coverage_events"] > 0 and x["half_width"] > 0 for x in flood if x["estimator"] == LB.DIFF_T)
    selected = results["intervals"]["selected"]
    first = [x for x in read_csv(r.stage_dir("labels") / "continuum.csv")
             if x["hazard"] == "flood" and x["kind"].startswith("event-level")]
    assert len(first) == 1 and first[0]["points"] == "0" and selected in first[0]["estimator"]
    held = [x for x in read_csv(r.stage_dir("intervals") / "events.csv")
            if x["scope"] == "flood" and x["method"] == selected and x["set"] == "corpus"]
    assert int(first[0]["events"]) == len(held) and float(first[0]["coverage"]) == pytest.approx(
        np.mean([x["covered"] == "True" for x in held]))
    assert (r.stage_dir("labels") / "continuum_flood.png").is_file()


def test_sealed_stage_is_skipped_without_a_corpus(tmp_path):
    r = R12.build(load_config("configs/r12.yaml", []), profile="full", synthetic=True, runs_root=tmp_path)
    with pytest.raises(MissingInput):
        SE.run(r, tmp_path)
