"""Stage `assisted` (gates P0, R1, R2, R3 of docs/dev/R13_SPEC.md) on fabricated readings with planted effects, the
gate functions on hand-made numbers, and one synthetic run of the stage."""
from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pytest
import torch

from obsflood.r12 import assisted as A
from obsflood.r12 import calib as CB
from obsflood.r12 import decide as D
from obsflood.r12 import events as E
from obsflood.r12 import labels as L
from obsflood.r12 import methods as M
from obsflood.r12 import units as U

LEVEL = 0.9
PRIOR = A.Prior(0.0, 0.6, 0.4)


@pytest.fixture(autouse=True)
def _no_numpy_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _reading(rng, chips, size, shifts, name="e", base=-1.5, spread=2.0):
    """An event of `chips` chips of size x size pixels whose labels follow sigmoid(u + shift of the chip); `base`
    (a number or one per chip) is the mean logit of a chip."""
    labs, zs = [], []
    base = np.broadcast_to(np.asarray(base, np.float64), (chips,))
    for c in range(chips):
        u = rng.normal(base[c], spread, (size, size)).astype(np.float32)
        labs.append((rng.random((size, size)) < D.sigmoid(u + shifts[c])).astype(np.uint8))
        zs.append(u[None])
    ev = E.Event(name, "s", 0, name, "set", [str(c) for c in range(chips)], np.full((chips, 4), np.nan))
    return U.EventUnits(ev, 3, U.summarise(E.Arrays(ev, labs, zs), [CB.View(0, 0.0, 1.0, 0)], 20.0)).target()


def _planted(rng, n, tag, chips=6, size=24, mean=0.0, event_sd=0.6, chip_sd=0.4, **kw):
    return [_reading(rng, chips, size, rng.normal(mean, event_sd) + rng.normal(0, chip_sd, chips), f"{tag}{i}", **kw)
            for i in range(n)]


def _settings(**kw) -> dict:
    return {**A.DEFAULTS, "budgets": [0, 25, 50, 100], "calibration_draws": 10, "test_draws": 40, **kw}


def _cells(fr: A.Frame, pts: A.Points, h: int) -> np.ndarray:
    """(draws, cells of stratum h) how often each occupied cell (chip, label, bin) of the stratum was drawn."""
    cols = slice(0, pts.take[0]) if h == 0 else slice(pts.take[0], None)
    key = lambda chip, y, u: (chip * 2 + y.astype(np.int64)) * U.FINE.n + U.FINE.index(u)
    cells = key(fr.cell_chip[h], fr.cell_y[h], fr.cell_u[h])
    drawn = np.searchsorted(cells, key(pts.chip[:, cols], pts.y[:, cols], pts.u[:, cols]))
    out = np.zeros((pts.u.shape[0], cells.size), np.int64)
    np.add.at(out, (np.arange(out.shape[0])[:, None], drawn), 1)
    return out


# ------------------------------------------------------------------------------------------- the draw
@pytest.mark.parametrize("size,n", [(40, 20), (300, 100), (600, 200), (5000, 200), (10 ** 7, 400), (7, 7), (9, 0)])
def test_distinct_ranks_are_distinct_and_in_range(size, n):
    x = A.distinct(np.random.default_rng(size + n), size, n, 50)
    assert x.shape == (50, n) and x.dtype == np.int64
    if n:
        assert x.min() >= 0 and x.max() < size
        assert all(np.unique(row).size == n for row in x)
    with pytest.raises(ValueError):
        A.distinct(np.random.default_rng(0), 5, 6, 1)


@pytest.mark.parametrize("size,n", [(40, 20), (600, 100)])           # the keyed branch and the first-distinct branch
def test_distinct_ranks_are_uniform_subsets(size, n):
    draws = 6000
    x = A.distinct(np.random.default_rng(1), size, n, draws)
    freq = np.bincount(x.ravel(), minlength=size) / draws           # every rank is in a subset with probability n / size
    se = np.sqrt(n / size * (1 - n / size) / draws)
    assert np.abs(freq - n / size).max() < 5 * se
    pair = ((x == 0).any(1) & (x == 1).any(1)).mean()               # and two ranks together as in a subset
    want = n * (n - 1) / (size * (size - 1))
    assert abs(pair - want) < 5 * np.sqrt(want * (1 - want) / draws)


def test_the_draw_follows_the_stratified_design():
    rng = np.random.default_rng(0)
    rd = _reading(rng, 5, 24, np.zeros(5), base=-2.5)
    fr = A.frame(rd)
    assert sum(fr.sizes) == rd.pixels == 5 * 24 * 24 and fr.true == rd.true and fr.pred == pytest.approx(rd.pred)
    assert fr.sizes[0] == int(rd.total[:, U.FINE.zero:].sum())            # stratum 0 is the hard map
    assert abs(fr.binned - fr.pred) < 1e-3 * fr.pixels
    for n in (25, 50, 100, 400):
        pts = A.draw(fr, n, 300, np.random.default_rng(n))
        assert pts.take == L.allocate(n, *fr.sizes) and sum(pts.take) == n and pts.u.shape == (300, n)
        assert (pts.u[:, : pts.take[0]] >= 0).all() and (pts.u[:, pts.take[0]:] < 0).all()
        for h in (0, 1):                                            # without replacement: never more than a cell holds
            counts = _cells(fr, pts, h)
            size = np.diff(fr.cum[h], prepend=0)
            assert (counts.sum(1) == pts.take[h]).all() and (counts <= size).all()
    # the counts over the cells are hypergeometric: mean n K / N, variance below the binomial one
    n, draws = 100, 4000
    pts = A.draw(fr, n, draws, np.random.default_rng(5))
    for h in (0, 1):
        counts, size, big, take = _cells(fr, pts, h), np.diff(fr.cum[h], prepend=0), fr.sizes[h], pts.take[h]
        mean = take * size / big
        var = mean * (1 - size / big) * (big - take) / (big - 1)
        assert np.abs(counts.mean(0) - mean).max() < 5 * np.sqrt(var.max() / draws) + 1e-9
        top = int(np.argmax(size))
        assert abs(counts[:, top].var() - var[top]) < 0.15 * var[top]
    # per chip the points follow the chips' shares of the stratum
    share = np.bincount(pts.chip[:, pts.take[0]:].ravel(), minlength=5) / (draws * pts.take[1])
    want = rd.total[:, : U.FINE.zero].sum(1) / fr.sizes[1]
    assert np.abs(share - want).max() < 0.01


def test_a_stratum_smaller_than_its_share_is_taken_whole_and_a_census_is_exact():
    rng = np.random.default_rng(1)
    rd = _reading(rng, 3, 12, np.zeros(3), base=-3.2, spread=1.5)       # a handful of mapped pixels
    fr = A.frame(rd)
    assert 0 < fr.sizes[0] < 12
    pts = A.draw(fr, 50, 20, rng)
    assert pts.take == (fr.sizes[0], 50 - fr.sizes[0])
    assert (_cells(fr, pts, 0) == np.diff(fr.cum[0], prepend=0)).all()  # the small stratum is a census in every draw
    whole = A.draw(fr, 10_000, 3, rng)                                 # more points than pixels: the event itself
    assert whole.take == fr.sizes and whole.y.sum(1).tolist() == [fr.true] * 3
    for h in (0, 1):
        assert (_cells(fr, whole, h) == np.diff(fr.cum[h], prepend=0)).all()
    e = A.estimate(fr, whole, PRIOR, None, LEVEL, design=True)
    assert np.allclose(e["areas"][A.DIFF], fr.true)                     # a census: the difference estimator is the truth
    assert np.allclose(e["design"][A.NORMAL], fr.true) and np.allclose(e["raw"], fr.true)
    assert (e["se"] == 1.0).all()                                       # nothing is left to estimate: one pixel
    assert np.abs(np.array(e["design"][A.TFLOOR]) - fr.true).max() < 7  # +- t x one pixel
    with pytest.raises(ValueError):
        A.budgets_of({"budgets": [0, 2, 25]})
    empty = A.frame(_reading(rng, 2, 12, np.full(2, 3.0), base=-9.0, spread=1.0))      # nothing mapped, hazard in the labels
    pts = A.draw(empty, 25, 10, rng)
    assert empty.sizes[0] == 0 and empty.true > 0 and pts.take == (0, 25)
    e = A.estimate(empty, pts, PRIOR, A.SetNetwork(8), LEVEL, design=True)
    assert all(np.isfinite(v).all() for v in e["areas"].values())
    assert all(np.isfinite(lo).all() and np.isfinite(hi).all() for lo, hi in e["design"].values())


def test_the_difference_estimator_is_unbiased_over_the_draws():
    rng = np.random.default_rng(2)
    rd = _reading(rng, 6, 24, rng.normal(0.8, 0.5, 6))                  # the map is off by a planted offset
    fr = A.frame(rd)
    assert abs(fr.pred - fr.true) > 0.1 * fr.true
    for n in (25, 100):
        est = A.estimate(fr, A.draw(fr, n, 20_000, rng), PRIOR, None, LEVEL)["areas"][A.DIFF]
        assert 0 < est.min() and est.max() < fr.pixels                 # the clipping does not act here
        assert abs(est.mean() - fr.true) < 4 * est.std() / np.sqrt(est.size)
        assert abs(est.mean() - fr.true) < 0.02 * fr.true


# ------------------------------------------------------------------------------------------- offsets
def test_shrinkage_is_the_posterior_of_the_stage_labels_and_moves_to_a_planted_offset():
    rng = np.random.default_rng(3)
    rd = _reading(rng, 6, 32, np.full(6, 1.0))                          # an event offset of one logit, prior mean 0
    fr = A.frame(rd)
    err = {}
    for n in (25, 100, 400):
        pts = A.draw(fr, n, 300, rng)
        e = A.estimate(fr, pts, PRIOR, None, LEVEL)
        post = L.posterior(pts.u, pts.y, pts.chip, fr.chips, PRIOR.event_sd, np.full(fr.chips, PRIOR.chip_sd),
                           PRIOR.mean, L.design_weights(pts.take, fr.sizes))
        both = post["a"][:, None] + post["b"]
        assert np.array_equal(e["shifts"][A.SHR], both - PRIOR.mean)
        assert np.allclose(e["areas"][A.SHR], np.clip(U.interp_tables(fr.tables, both).sum(1) - fr.binned + fr.pred,
                                                      0, fr.pixels))
        err[n] = float(np.abs(both.mean(1) - 1.0).mean())
        err["area", n] = float(np.abs(e["areas"][A.SHR] - fr.true).mean())
    assert err[25] > err[100] > err[400] and err[400] < 0.25
    assert err["area", 25] > err["area", 100] > err["area", 400]
    assert abs(A.area_of(fr, np.zeros((1, fr.chips)))[0] - fr.pred) < 1e-9      # no offset is the map
    with pytest.raises(ValueError):
        A.point_weights((1, 1), fr.sizes, "other")


def test_chip_offsets_are_the_modes_of_the_chip_likelihoods():
    rng = np.random.default_rng(4)
    rd = _reading(rng, 4, 24, np.array([1.0, -1.0, 0.0, 0.5]))
    fr = A.frame(rd)
    pts = A.draw(fr, 200, 3, rng)
    got = A.chip_modes(pts.u, pts.y, pts.chip, fr.chips + 1, A.CHIP_PRIOR_SD, np.ones(200))
    hist = np.zeros((3, fr.chips + 1, 2, U.FINE.n))
    np.add.at(hist, (np.arange(3)[:, None], pts.chip, pts.y.astype(int), U.FINE.index(pts.u)), 1)
    want, _ = U.fit_offset_hist(hist, U.FINE.centres, sd=A.CHIP_PRIOR_SD)
    assert np.allclose(got, want, atol=1e-5) and (got[:, -1] == 0).all()    # a chip without points keeps the map
    e = A.estimate(fr, pts, PRIOR, None, LEVEL, weights="equal")
    assert np.allclose(e["shifts"][A.CHIP], got[:, :-1])
    assert np.sign(got[:, :2].mean(0)).tolist() == [1.0, -1.0]


# ------------------------------------------------------------------------------------------- the set network
def test_the_untrained_network_is_the_shrinkage_estimator_and_its_weights_follow_the_seed():
    rng = np.random.default_rng(5)
    fr = A.frame(_reading(rng, 5, 24, rng.normal(0.5, 0.5, 5)))
    net = A.SetNetwork(32, 2, seed=3)
    state = torch.get_rng_state()
    same, other = A.SetNetwork(32, 2, seed=3), A.SetNetwork(32, 2, seed=4)
    assert torch.equal(state, torch.get_rng_state())                    # the global generator is not touched
    key = "encoder.0.weight"
    assert torch.equal(net.state_dict()[key], same.state_dict()[key])
    assert not torch.equal(net.state_dict()[key], other.state_dict()[key])
    assert sum(len(b) for b in (net.encoder, net.code, net.decoder)) == 12        # two layers per block, with GELU
    pts = A.draw(fr, 100, 30, rng)
    e = A.estimate(fr, pts, PRIOR, net, LEVEL)
    assert np.array_equal(e["areas"][A.NET], e["areas"][A.SHR])
    assert np.array_equal(e["shifts"][A.NET], e["shifts"][A.SHR])
    batch = A.batch_of(fr, pts, A.point_weights(pts.take, fr.sizes, "design"))
    chip_x, event_x = A.features(batch, A.shrink(batch, PRIOR), PRIOR)
    assert chip_x.shape == (30, 5, A.CHIP_IN) and event_x.shape == (30, A.EVENT_IN)
    assert np.isfinite(chip_x).all() and np.isfinite(event_x).all()
    assert np.allclose(np.expm1(chip_x[..., :4]).sum((1, 2)), 100)      # the counts of the points by stratum and label


def _patterned(rng, n, tag):
    """Events whose chips are of two kinds a user can tell apart without a label (little or much predicted hazard)
    and whose error depends on the kind: the offsets average zero over an event, so an event offset learns nothing,
    and a chip offset has to be learned from the few points of each chip."""
    base = np.array([-3.0, -3.0, -3.0, 0.0, 0.0, 0.0])
    return [_reading(rng, 6, 24, np.where(base < -1, 1.5, -1.5), f"{tag}{i}", base=base) for i in range(n)]


def test_training_lowers_the_loss_on_new_events_when_the_error_follows_a_descriptor():
    rng = np.random.default_rng(6)
    s = {**A.NETWORK, "width": 32, "steps": 150, "batch": 8, "log_every": 25, "loss_chips": 4}
    train = [A.frame(rd, loss_factor=4) for rd in _patterned(rng, 24, "a")]
    held = [A.frame(rd, loss_factor=4) for rd in _patterned(rng, 12, "b")]
    net, history = A.train_network(train, PRIOR, s, [0, 25, 50], "design", 0, np.random.default_rng(1))
    assert [h["step"] for h in history] == [25, 50, 75, 100, 125, 150]
    assert history[-1]["loss"] < history[0]["loss"] - 0.02 and history[-1]["gain"] > 0.02
    with torch.no_grad():
        loss, plain = A.step_loss(net, held, 25, PRIOR, np.random.default_rng(2), weights="design", factor=4)
        fresh, same = A.step_loss(A.SetNetwork(32), held, 25, PRIOR, np.random.default_rng(2), weights="design", factor=4)
    assert float(fresh) == pytest.approx(same) and same == pytest.approx(plain)     # untrained: the shrinkage loss
    assert float(loss) < plain - 0.02                                 # trained: better on events it has not seen
    again, _ = A.train_network(train, PRIOR, s, [0, 25, 50], "design", 0, np.random.default_rng(1))
    assert all(torch.equal(v, again.state_dict()[k]) for k, v in net.state_dict().items())      # deterministic
    with pytest.raises(A.DataProblem):
        A.train_network(train, PRIOR, s, [0], "design", 0, rng)


def test_a_saved_network_is_reused_only_under_the_same_stamp(tmp_path):
    s = {**A.NETWORK, "width": 16}
    calls = []

    def train():
        calls.append(1)
        net = A.SetNetwork(16, 2, 0)
        with torch.no_grad():
            net.head.bias.fill_(0.25)
        return net, [{"step": 1, "loss": 1.0, "shrinkage_loss": 1.0, "gain": 0.0}]

    stamp = A.network_stamp({"calib": "x"}, 0, ["b", "a"], PRIOR, s, [25], "design", 0, 0)
    assert stamp == A.network_stamp({"calib": "x"}, 0, ["a", "b"], PRIOR, s, [25], "design", 0, 0)
    others = [A.network_stamp({"calib": "y"}, 0, ["a", "b"], PRIOR, s, [25], "design", 0, 0),
              A.network_stamp({"calib": "x"}, 1, ["a", "b"], PRIOR, s, [25], "design", 0, 0),
              A.network_stamp({"calib": "x"}, 0, ["a"], PRIOR, s, [25], "design", 0, 0),
              A.network_stamp({"calib": "x"}, 0, ["a", "b"], replace(PRIOR, mean=0.1), s, [25], "design", 0, 0),
              A.network_stamp({"calib": "x"}, 0, ["a", "b"], PRIOR, {**s, "steps": 5}, [25], "design", 0, 0),
              A.network_stamp({"calib": "x"}, 0, ["a", "b"], PRIOR, s, [25, 50], "design", 0, 0),
              A.network_stamp({"calib": "x"}, 0, ["a", "b"], PRIOR, s, [25], "equal", 0, 0),
              A.network_stamp({"calib": "x"}, 0, ["a", "b"], PRIOR, s, [25], "design", 1, 0)]
    assert len({stamp, *others}) == 9
    first, history, reused = A.fold_network(tmp_path, "x_fold0", stamp, train, s, 0)
    second, again, reused2 = A.fold_network(tmp_path, "x_fold0", stamp, train, s, 0)
    assert (reused, reused2, len(calls)) == (False, True, 1) and again == history
    assert float(second.head.bias.detach()) == 0.25 and (tmp_path / "net_x_fold0.pt").is_file()
    A.fold_network(tmp_path, "x_fold0", others[0], train, s, 0)
    assert len(calls) == 2
    assert A.network_settings({"network": {"steps": 7}}) == {**A.NETWORK, "steps": 7}
    with pytest.raises(ValueError):
        A.network_settings({"network": {"depth": 3}})


# ------------------------------------------------------------------------------------------- calibration across events
def test_pooled_bounds_are_the_conformal_tails_of_the_events():
    rng = np.random.default_rng(7)
    for m in (9, 19, 40, 150):
        s = rng.normal(size=m)
        lo, hi = M.tails(s, LEVEL)
        assert A.pooled_bounds(s[:, None], LEVEL) == (float(lo), float(hi))
        assert A.pooled_bounds(np.repeat(s[:, None], 7, 1), LEVEL) == (float(lo), float(hi))     # n = 0: equal draws
    assert A.pooled_bounds(rng.normal(size=(9, 5)), LEVEL) == (float("-inf"), float("inf"))         # too few events
    scores = rng.normal(size=(40, 20))
    lo, hi = A.pooled_bounds(scores, LEVEL)
    r_lo, r_hi = M.tail_ranks(40, LEVEL)
    assert (scores < lo).sum() == (r_lo - 1) * 20 and (scores <= hi).sum() == r_hi * 20
    assert (scores < lo).mean() <= (1 - LEVEL) / 2 and (scores > hi).mean() <= (1 - LEVEL) / 2
    with pytest.raises(ValueError):
        A.pooled_bounds(np.array([[0.0, np.nan]]), LEVEL)


@pytest.fixture(scope="module")
def rare():
    """Exchangeable events with a rare hazard class (about 4 % of the pixels) and planted event and chip offsets."""
    rng = np.random.default_rng(8)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        cal = _planted(rng, 150, "a", base=-4.0, mean=0.2)
        test = _planted(rng, 150, "b", base=-4.0, mean=0.2)
        net = A.SetNetwork(16)
        res = A.fold_study(cal, test, A.Prior(0.2, 0.6, 0.4), net, _settings(), LEVEL, 0, key=("t", 0),
                           cal_nets=[net] * len(cal))
    return cal, test, res


def test_calibration_across_events_covers_at_every_budget_where_the_design_based_interval_does_not(rare):
    cal, test, res = rare
    rows = [{**x, "scope": "t", "hazard": "t", "variant": "main"} for x in res["rows"]]
    summary = {(x["estimator"], x["n"]): x for x in A.summarise(rows, {"n_boot": 200, "seed": 0})}
    assert set(summary) == {(A.MAP, 0)} | {(name, n) for n in (25, 50, 100)
                                           for name in (A.DIFF, A.CHIP, A.SHR, A.NET) + A.COMPARATORS}
    # 150 calibration events: the ranks leave 6 / 150 below and 6 / 150 above, so about 92 % is expected; the
    # tolerance is three binomial standard errors of 150 tested events on each side of the 90 to 92 % range
    tol = 3 * np.sqrt(0.9 * 0.1 / 150)
    for (name, n), x in summary.items():
        assert x["events"] == 150 and x["no_interval"] == 0 and x["unbounded"] == 0
        if name not in A.COMPARATORS:
            assert LEVEL - tol < x["coverage"] < 0.92 + tol, (name, n, x["coverage"])
            assert x["lo"] <= x["coverage"] <= x["hi"] and x["hi"] - x["lo"] < 0.12
    # the planted rare class: a stratum sample without a hazard point shows no variance
    assert summary[(A.NORMAL, 25)]["coverage"] < 0.80 < summary[(A.DIFF, 25)]["coverage"]
    # the studentised score: the same estimate and standard error as the t interval, with calibrated quantiles; the
    # t interval over-covers on this population, the calibrated one is at the level and narrower
    for n in (25, 50):
        t_cov, d_cov = summary[(A.TFLOOR, n)]["coverage"], summary[(A.DIFF, n)]["coverage"]
        assert t_cov > 0.95 and t_cov > d_cov + 0.02, (n, t_cov, d_cov)
        assert summary[(A.DIFF, n)]["half_width"] < 0.9 * summary[(A.TFLOOR, n)]["half_width"]
    assert all(np.isfinite(res["bounds"][(A.DIFF, n)]).all() and res["bounds"][(A.DIFF, n)][0] < 0 < res["bounds"][(A.DIFF, n)][1]
               for n in (25, 50, 100))
    assert summary[(A.NORMAL, 25)]["coverage"] < summary[(A.NORMAL, 100)]["coverage"]
    assert summary[(A.TFLOOR, 25)]["coverage"] > summary[(A.NORMAL, 25)]["coverage"]
    assert summary[(A.NORMAL, 25)]["events_below"] > 0.25 > summary[(A.DIFF, 25)]["events_below"]
    # points help the shrinkage estimator: its interval narrows with the budget and is the map's without points
    width = lambda name, n: summary[(name, n)]["half_width"]
    assert width(A.MAP, 0) > width(A.SHR, 25) > width(A.SHR, 50) > width(A.SHR, 100)
    assert width(A.DIFF, 25) > width(A.DIFF, 100)
    assert np.isnan(summary[(A.DIFF, 25)]["iou"]) and summary[(A.SHR, 100)]["iou_events"] == 150
    # the untrained network is shrinkage, bound for bound
    assert all(res["bounds"][(A.NET, n)] == res["bounds"][(A.SHR, n)] for n in (25, 50, 100))
    # the map without points is the two-sided interval of round 12
    s = U.log_score([rd.true for rd in cal], [rd.pred for rd in cal])
    assert res["bounds"][(A.MAP, 0)] == tuple(float(v) for v in M.tails(s, LEVEL))
    means = A.seed_means(A.summarise(rows, {"n_boot": 50, "seed": 0}), "t")
    assert means[A.SHR][25]["seeds"] == 1 and means[A.SHR][25]["coverage"] == summary[(A.SHR, 25)]["coverage"]
    assert means[A.SHR][25]["lowest"] == summary[(A.SHR, 25)]["coverage, lowest tercile"]


def _relabelled(rd: U.Reading, rng) -> U.Reading:
    """The same map with other labels: every pixel keeps its logit bin, the labels are drawn afresh."""
    total = rd.hist.sum(1).astype(np.int64)
    ones = rng.binomial(total, 0.5).astype(rd.hist.dtype)
    hist = np.stack([total - ones, ones], 1)
    return replace(rd, hist=hist, n1=hist[:, 1].sum(1).astype(np.float64))


def test_the_labels_of_a_tested_event_reach_none_of_the_bounds_applied_to_it():
    rng = np.random.default_rng(9)
    cal, test = _planted(rng, 30, "a"), _planted(rng, 4, "b")
    net = A.SetNetwork(16, 2, 1)
    with torch.no_grad():
        net.head.bias.fill_(0.2)                                       # a network that does change the estimates
    s = _settings(budgets=[0, 25, 50], calibration_draws=5, test_draws=10)
    run = lambda c, t: A.fold_study(c, t, PRIOR, net, s, LEVEL, 0, key=("t", 1), cal_nets=[net] * len(c))
    base = run(cal, test)
    other = [_relabelled(test[0], rng)] + test[1:]
    assert other[0].true != test[0].true
    moved = run(cal, other)
    assert moved["bounds"] == base["bounds"]                           # nothing of the tested event is in a bound
    mine = lambda res, name: repr([x for x in res["rows"] if x["event"] == name])       # repr: nan equals nan
    assert mine(moved, "b0") != mine(base, "b0")                       # its own records do change
    assert all(mine(moved, f"b{i}") == mine(base, f"b{i}") for i in (1, 2, 3))     # the other tested events do not
    assert repr(run(cal, test[:1])["rows"]) == mine(base, "b0")        # nor does a tested event depend on the others
    again = run([_relabelled(cal[0], rng)] + cal[1:], test)            # the calibration events are what the bounds read
    assert again["bounds"] != base["bounds"]
    assert repr(run(cal, test)) == repr(base)                          # and the whole fold is deterministic
    assert A.fold_study(cal, test, PRIOR, net, s, LEVEL, 1, key=("t", 1), cal_nets=[net] * 30)["bounds"] != base["bounds"]
    with pytest.raises(ValueError):
        A.fold_study([], test, PRIOR, None, s, LEVEL, 0)
    with pytest.raises(ValueError):                                    # a network without the ones that score the calibration
        A.fold_study(cal, test, PRIOR, net, s, LEVEL, 0)
    with pytest.raises(ValueError):
        A.fold_study(cal, test, PRIOR, net, s, LEVEL, 0, cal_nets=[net] * 29)


# ------------------------------------------------------------------------------------------- the studentised score
def test_the_standard_error_of_the_difference_estimator_is_never_zero():
    rng = np.random.default_rng(10)
    ranges = [(-0.9, 0.4), (-0.3, 0.99)]
    same = [np.full((5, 12), -0.6), np.full((5, 13), 0.0)]             # every sampled residual of a stratum is the same
    se, dof = A.design_error(same, (500, 9000), ranges)
    assert (se > 0).all() and (dof >= 1).all()
    est, lo, hi = L.stratified(same, (500, 9000), LEVEL)
    assert np.abs(hi - lo).max() < 1e-9                                 # the plain design variance sees nothing
    one = [rng.normal(size=(5, 1)) * 0.1, rng.normal(size=(5, 24)) * 0.1]      # a stratum with a single point
    se, dof = A.design_error(one, (50, 9000), ranges)
    assert np.isfinite(se).all() and (se > 0).all() and (dof >= 1).all()
    census = [rng.normal(size=(5, 7)) * 0.1, rng.normal(size=(5, 18)) * 0.1]   # one stratum taken whole
    se, _ = A.design_error(census, (7, 9000), ranges)
    assert (se > 0).all()
    se, dof = A.design_error(census, (7, 18), ranges)                  # both taken whole: one pixel
    assert (se == 1.0).all() and (dof == 1.0).all()
    with pytest.raises(ValueError):
        A.design_error([np.zeros((5, 0)), census[1]], (7, 9000), ranges)
    # on draws of events: positive in every draw, and the t interval is the one of the stage labels
    for base in (-1.5, -4.0, -7.0):
        fr = A.frame(_reading(rng, 4, 24, rng.normal(0.3, 0.5, 4), base=base))
        for n in (4, 25, 100):
            pts = A.draw(fr, n, 500, rng)
            e = A.estimate(fr, pts, PRIOR, None, LEVEL, design=True)
            assert np.isfinite(e["se"]).all() and (e["se"] > 0).all(), (base, n)
            resid = pts.y - D.sigmoid(pts.u)
            est, lo, hi, dof = L.difference_floor([resid[:, : pts.take[0]], resid[:, pts.take[0]:]], fr.sizes, fr.ranges,
                                                  LEVEL, base=fr.binned)
            assert np.allclose(e["raw"], est) and np.allclose(e["dof"], dof)
            assert np.allclose(e["design"][A.TFLOOR][0], np.clip(lo, 0, fr.pixels))
            assert np.allclose(e["design"][A.TFLOOR][1], np.clip(hi, 0, fr.pixels))


def test_the_calibrated_interval_of_the_difference_estimator_is_the_t_interval_with_other_quantiles():
    from scipy import stats as st
    rng = np.random.default_rng(11)
    fr = A.frame(_reading(rng, 4, 24, rng.normal(0.3, 0.5, 4), base=-3.0))
    e = A.estimate(fr, A.draw(fr, 25, 300, rng), PRIOR, None, LEVEL, design=True)
    t = st.t.ppf(0.95, e["dof"])
    lo, hi = A.interval_of(A.DIFF, e, (-t, t), fr.pixels)             # the calibrated bounds replaced by -+ t
    assert np.array_equal(lo, e["design"][A.TFLOOR][0]) and np.array_equal(hi, e["design"][A.TFLOOR][1])
    lo, hi = A.interval_of(A.DIFF, e, (-1.0, 2.0), fr.pixels)
    assert np.allclose(lo, np.clip(e["raw"] - e["se"], 0, fr.pixels)) and np.allclose(hi, np.clip(e["raw"] + 2 * e["se"], 0, fr.pixels))
    lo, hi = A.interval_of(A.DIFF, e, (float("-inf"), float("inf")), fr.pixels)
    assert (lo == 0).all() and (hi == fr.pixels).all()
    score = A.score_of(A.DIFF, fr.true, e)
    assert np.allclose(score, (fr.true - e["raw"]) / e["se"])
    inside = (score >= -1.0) & (score <= 2.0)                         # a draw is covered exactly when its score is inside
    lo, hi = A.interval_of(A.DIFF, e, (-1.0, 2.0), fr.pixels)
    assert np.array_equal(U.covers(lo, hi, fr.true), inside)
    assert np.allclose(A.score_of(A.SHR, fr.true, e), U.log_score(fr.true, e["areas"][A.SHR]))
    lo, hi = A.interval_of(A.SHR, e, (-0.5, 0.5), fr.pixels)
    assert np.allclose(lo, np.clip((e["areas"][A.SHR] + 1) * np.exp(-0.5) - 1, 0, fr.pixels))


# ------------------------------------------------------------------------------------------- cross-fitted networks
def test_no_calibration_event_is_scored_by_a_network_trained_on_it():
    rng = np.random.default_rng(12)
    cal = _planted(rng, 12, "a", chips=3, size=16)
    groups = [f"g{i // 2}" for i in range(12)]                          # linked groups of two events
    inner = M.inner_folds(groups, A.GATE["inner_folds"], 0, "flood", "assisted", 1)
    assert sorted(set(inner.tolist())) == [0, 1, 2] and all(inner[i] == inner[i + 1] for i in range(0, 12, 2))
    assert np.array_equal(inner, M.inner_folds(groups, 3, 0, "flood", "assisted", 1))      # no scope in the key
    s = {**A.NETWORK, "width": 16, "steps": 12, "batch": 4, "log_every": 6}

    def fit(readings):
        frames = [A.frame(rd, loss_factor=4) for rd in readings]
        seen = {}

        def train(idx, label):
            seen[label] = set(int(i) for i in idx)
            return A.train_network([frames[i] for i in idx], PRIOR, s, [25], "design", 0,
                                   np.random.default_rng([3, len(label)]) if label == "all" else
                                   np.random.default_rng([4, int(label[-1])]))[0]
        return (*A.cross_fit(inner, train), seen)

    cal_nets, net, sets, seen = fit(cal)
    assert len(cal_nets) == 12 and set(sets) == {"all", *(f"without inner fold {j}" for j in range(3))}
    assert seen["all"] == set(range(12)) and all(i not in seen[f"inner{inner[i]}"] for i in range(12))
    assert all(seen[f"inner{j}"] == {i for i in range(12) if inner[i] != j} for j in range(3))
    assert len({id(n) for n in cal_nets}) == 3 and all(n is not net for n in cal_nets)
    # other labels for one calibration event: the network that scores it is the same, so is its score; the networks
    # that were trained on it, and the one for the tested events, are not
    k = 5
    changed = list(cal)
    changed[k] = _relabelled(cal[k], rng)
    cal_nets2, net2, _, _ = fit(changed)
    same = lambda a, b: all(torch.equal(v, b.state_dict()[key]) for key, v in a.state_dict().items())
    assert same(cal_nets[k], cal_nets2[k]) and not same(net, net2)
    assert all(same(cal_nets[i], cal_nets2[i]) == (inner[i] == inner[k]) for i in range(12))
    fr = A.frame(cal[k])
    pts = A.draw(fr, 25, 8, np.random.default_rng(0))
    score = lambda n: A.score_of(A.NET, fr.true, A.estimate(fr, pts, PRIOR, n, LEVEL))
    assert np.array_equal(score(cal_nets[k]), score(cal_nets2[k])) and not np.array_equal(score(net), score(net2))
    with pytest.raises(A.DataProblem):
        A.cross_fit(np.zeros(4, int), lambda idx, label: None)


def test_a_network_that_memorises_its_training_events_gets_no_tighter_bounds_from_them():
    """Memorisable noise: nine kinds of event a network can tell apart from the map alone (the predicted shares of
    their two chips), each event with an offset of its own that nothing predicts. A network trained on nine events
    learns their offsets; they say nothing about another event, of the same kind or not."""
    rng = np.random.default_rng(14)
    grid = [(a, b) for a in (-3.0, -1.5, 0.0) for b in (-3.0, -1.5, 0.0)]
    make = lambda tag: [_reading(rng, 2, 20, np.full(2, rng.normal(0, 1.5)), f"{tag}{i}", base=np.array(g))
                        for i, g in enumerate(grid)]
    cal, test = make("a"), make("b") + make("c")
    prior = A.Prior(0.0, 1.5, 0.1)
    s = {**A.NETWORK, "width": 64, "steps": 600, "batch": 9, "lr": 5e-3, "weight_decay": 0.0, "log_every": 100}
    frames = [A.frame(rd, loss_factor=4) for rd in cal]
    inner = np.arange(9) % 3
    train = lambda idx, label: A.train_network([frames[i] for i in idx], prior, s, [4], "design", 0,
                                               np.random.default_rng([5, len(idx), int(idx[0])]))[0]
    cal_nets, net, _ = A.cross_fit(inner, train)
    st = _settings(budgets=[4], calibration_draws=10, test_draws=20)
    run = lambda nets: A.fold_study(cal, test, prior, net, st, 0.8, 0, key=("t", 2), cal_nets=nets)     # 9 events: 80 %
    own, crossed = run([net] * 9), run(cal_nets)
    width = lambda res, name: float(np.diff(res["bounds"][(name, 4)])[0])
    cover = lambda res, name: float(np.mean([x["covered"] for x in res["rows"] if x["estimator"] == name]))
    # calibrated on its own training events the network looks sharp and does not cover new events
    assert width(own, A.NET) < 0.7 * width(own, A.SHR) and cover(own, A.NET) < 0.6
    # cross-fitted, its bounds are as wide as its error on events it has not seen, and it covers
    assert width(crossed, A.NET) > 1.5 * width(own, A.NET) and width(crossed, A.NET) > 0.8 * width(crossed, A.SHR)
    assert cover(crossed, A.NET) > 0.75 and cover(crossed, A.NET) > cover(own, A.NET) + 0.3
    assert crossed["bounds"][(A.SHR, 4)] == own["bounds"][(A.SHR, 4)]          # the other estimators are untouched


# ------------------------------------------------------------------------------------------- the gates
def _means(coverage=0.9, lowest=0.85, widths=None, base=1.0, t=None, normal=None, net=None, budgets=(25, 50, 100, 200, 400)):
    """Seed means of one hazard: `widths` {estimator: half-width at every budget, or {n: half-width}}."""
    widths = {A.DIFF: 0.55, A.SHR: 0.5, **(widths or {})}
    at = lambda v, n: v[n] if isinstance(v, dict) else v
    cell = lambda cov, low, hw: {"coverage": cov, "lowest": low, "half_width": hw}
    out = {A.MAP: {0: cell(0.9, 0.85, base)}}
    for name in A.CANDIDATES:
        out[name] = {n: cell(at(coverage, name) if isinstance(coverage, dict) else coverage,
                             at(lowest, name) if isinstance(lowest, dict) else lowest, at(widths[name], n))
                     for n in budgets}
    out[A.TFLOOR] = {n: cell(0.9, 0.9, at(t if t is not None else 1.0, n)) for n in budgets}
    out[A.NORMAL] = {n: cell(0.8, 0.8, at(normal if normal is not None else 0.5, n)) for n in budgets}
    out[A.NET] = {n: cell(0.9, 0.85, at(net if net is not None else 0.4, n)) for n in budgets}
    return out


HAZARDS = ["flood", "fire"]


def test_gate_r1():
    both = {h: _means() for h in HAZARDS}
    r1 = A.judge_r1(both, LEVEL, HAZARDS)
    assert r1["passed"] is True and r1["admitted"] == [A.DIFF, A.SHR]
    assert A.select(r1, both) == A.SHR                                  # the sharper one over n = 25 to 100
    wide = {h: _means(widths={A.SHR: {25: 0.9, 50: 0.9, 100: 0.9, 200: 0.1, 400: 0.1}}) for h in HAZARDS}
    assert A.select(A.judge_r1(wide, LEVEL, HAZARDS), wide) == A.DIFF   # only n = 25 to 100 count
    # one estimator outside the band on one hazard: the other one carries the gate
    one = {"flood": _means(), "fire": _means(coverage={A.DIFF: 0.97, A.SHR: 0.9})}
    r1 = A.judge_r1(one, LEVEL, HAZARDS)
    assert r1["passed"] is True and r1["admitted"] == [A.SHR] and r1["by_estimator"][A.DIFF] == {"flood": True, "fire": False}
    assert A.select(r1, one) == A.SHR
    # each estimator fails on another hazard: no estimator meets it on both
    split = {"flood": _means(coverage={A.DIFF: 0.84, A.SHR: 0.9}), "fire": _means(coverage={A.DIFF: 0.9, A.SHR: 0.96})}
    r1 = A.judge_r1(split, LEVEL, HAZARDS)
    assert r1["passed"] is False and r1["admitted"] == [] and A.select(r1, split) is None
    # the lowest tercile
    low = {h: _means(lowest={A.DIFF: 0.79, A.SHR: 0.79}) for h in HAZARDS}
    assert A.judge_r1(low, LEVEL, HAZARDS)["passed"] is False
    assert A.judge_r1({h: _means(lowest=0.80) for h in HAZARDS}, LEVEL, HAZARDS)["passed"] is True
    # a single budget out of the band is enough
    bad = _means()
    bad[A.DIFF][200]["coverage"] = bad[A.SHR][25]["coverage"] = 0.96
    assert A.judge_r1({"flood": bad, "fire": _means()}, LEVEL, HAZARDS)["passed"] is False
    # one hazard missing: undetermined unless the hazard that is present fails
    assert A.judge_r1({"flood": _means()}, LEVEL, HAZARDS)["passed"] is None
    assert A.judge_r1({"flood": _means(coverage=0.5)}, LEVEL, HAZARDS)["passed"] is False
    nan = _means()
    nan[A.SHR][50]["coverage"] = nan[A.DIFF][50]["coverage"] = float("nan")
    assert A.judge_r1({"flood": nan, "fire": _means()}, LEVEL, HAZARDS)["passed"] is None
    assert A.judge_r1({h: {} for h in HAZARDS}, LEVEL, HAZARDS)["passed"] is None


def test_gate_r2():
    r1 = lambda means: A.judge_r1(means, LEVEL, HAZARDS)
    good = {h: _means() for h in HAZARDS}                               # 0.5 against 1.0, 1.0 (t) and 0.5 (Normal)
    r2 = A.judge_r2(good, r1(good), HAZARDS)
    assert r2["passed"] is True and r2["holding"] == [A.DIFF, A.SHR]
    assert all(v is True for v in r2["parts"][A.SHR]["flood"].values()) and len(r2["parts"][A.SHR]["flood"]) == 3
    # each part on its own, for both estimators
    wider = {h: _means(base=0.45) for h in HAZARDS}                     # wider than without points
    r2 = A.judge_r2(wider, r1(wider), HAZARDS)
    assert r2["passed"] is False and list(r2["parts"][A.SHR]["fire"].values()) == [False, True, True]
    floor = {h: _means(t={25: 1.0, 50: 0.7, 100: 1, 200: 1, 400: 1}) for h in HAZARDS}       # 0.5 > 0.7 x 0.7 at n = 50
    r2 = A.judge_r2(floor, r1(floor), HAZARDS)
    assert r2["passed"] is False and list(r2["parts"][A.SHR]["flood"].values()) == [True, False, True]
    design = {h: _means(normal=0.4) for h in HAZARDS}                   # 0.5 > 1.15 x 0.4 at n = 400
    r2 = A.judge_r2(design, r1(design), HAZARDS)
    assert r2["passed"] is False and list(r2["parts"][A.SHR]["flood"].values()) == [True, True, False]
    assert A.judge_r2({h: _means(normal=0.44) for h in HAZARDS}, r1(good), HAZARDS)["passed"] is True
    # only one estimator holds all three: enough when R1 admits it, not when R1 admits the other one only
    mixed = {h: _means(widths={A.DIFF: 0.9}) for h in HAZARDS}          # difference: not 30 % below the t interval
    r2 = A.judge_r2(mixed, r1(mixed), HAZARDS)
    assert r2["passed"] is True and r2["holding"] == [A.SHR]
    # the named interval: among the estimators that pass R1 and all of R2 when there is one, else among those of R1
    late = {h: _means(widths={A.DIFF: {25: 0.3, 50: 0.3, 100: 0.3, 200: 0.3, 400: 0.7}}) for h in HAZARDS}
    r2 = A.judge_r2(late, r1(late), HAZARDS)                             # the difference: 0.7 > 1.15 x 0.5 at n = 400
    assert r1(late)["admitted"] == [A.DIFF, A.SHR] and r2["holding"] == [A.SHR]
    assert A.select(r1(late), late) == A.DIFF and A.select(r1(late), late, r2) == A.SHR
    assert "R1 and all three parts of R2" in A.selection_basis(r1(late), r2)
    r2 = A.judge_r2(wider, r1(wider), HAZARDS)                           # nobody holds R2: the sharper one of R1
    assert r2["holding"] == [] and A.select(r1(wider), wider, r2) == A.SHR
    assert "none of them holds" in A.selection_basis(r1(wider), r2)
    only = {h: _means(widths={A.DIFF: 0.9}, coverage={A.DIFF: 0.9, A.SHR: 0.5}) for h in HAZARDS}
    assert r1(only)["admitted"] == [A.DIFF] and A.judge_r2(only, r1(only), HAZARDS)["passed"] is False
    # a part fails on one hazard only
    half = {"flood": _means(), "fire": _means(base=0.45)}
    assert A.judge_r2(half, r1(half), HAZARDS)["passed"] is False
    # no estimator from R1: fail when R1 failed, undetermined when R1 is
    none = {h: _means(coverage=0.5) for h in HAZARDS}
    assert A.judge_r2(none, r1(none), HAZARDS)["passed"] is False
    assert A.select(r1(none), none, A.judge_r2(none, r1(none), HAZARDS)) is None
    assert A.selection_basis(r1(none), A.judge_r2(none, r1(none), HAZARDS)) is None
    # a hazard whose scopes did not all finish: undetermined, unless it fails on what finished
    part = A.judge_r1(good, LEVEL, HAZARDS, ["fire"])
    assert part["passed"] is None and part["admitted"] == []
    assert A.judge_r2(good, part, HAZARDS, ["fire"])["passed"] is None
    assert A.judge_r1(none, LEVEL, HAZARDS, ["fire"])["passed"] is False
    assert A.judge_r2({"flood": _means()}, r1({"flood": _means()}), HAZARDS)["passed"] is None
    # the budget of 400 points was not run: that part and the gate are undetermined, unless another part fails
    short = {h: _means(budgets=(25, 50, 100)) for h in HAZARDS}
    r2 = A.judge_r2(short, r1(short), HAZARDS)
    assert r2["passed"] is None and list(r2["parts"][A.SHR]["flood"].values()) == [True, True, None]
    short = {h: _means(budgets=(25, 50, 100), base=0.45) for h in HAZARDS}
    assert A.judge_r2(short, r1(short), HAZARDS)["passed"] is False


def P0(means, contrasts, hazards):
    return A.judge_p0(means, contrasts, hazards, LEVEL)


def test_gate_p0():
    c = lambda est, lo: {"estimate": est, "lo": lo, "hi": est + 1}
    flat = {h: {n: c(0.5, -0.2) for n in (25, 50, 100)} for h in HAZARDS}
    sharp = {h: _means(net=0.42) for h in HAZARDS}                       # 16 % below shrinkage's 0.5 at every budget
    p0 = P0(sharp, flat, HAZARDS)
    assert p0["passed"] is True and p0["clauses"]["fire"] == {"n = 50 and 100": True, "n = 25": True, "coverage": True}
    assert p0["routes"]["fire"] == {"half-width": True, "IoU": False}
    # the coverage of the network's interval at n = 25, 50 and 100
    for n, cov, want in ((25, 0.84, False), (50, 0.96, False), (100, 0.849, False), (100, 0.95, True), (200, 0.5, True),
                         (50, float("nan"), None)):
        off = {h: _means(net=0.42) for h in HAZARDS}
        off["fire"][A.NET][n]["coverage"] = cov
        p0 = P0(off, flat, HAZARDS)
        assert p0["passed"] is want and p0["clauses"]["fire"]["coverage"] is want, (n, cov)
        assert p0["clauses"]["flood"]["coverage"] is True
    assert P0({h: _means(net=0.43) for h in HAZARDS}, flat, HAZARDS)["passed"] is False      # 14 %: not enough
    # the corrected map instead of the half-width
    same = {h: _means(net=0.5) for h in HAZARDS}
    better = {h: {n: c(2.4, 0.3) for n in (25, 50, 100)} for h in HAZARDS}
    assert P0(same, better, HAZARDS)["passed"] is True
    assert P0(same, {h: {n: c(1.9, 0.3) for n in (50, 100)} for h in HAZARDS}, HAZARDS)["passed"] is False
    assert P0(same, {h: {n: c(2.4, -0.1) for n in (50, 100)} for h in HAZARDS}, HAZARDS)["passed"] is False
    # one route at both budgets: the half-width at n = 50 and the corrected map at n = 100 is not enough
    mix = {h: _means(net={25: 0.5, 50: 0.4, 100: 0.5, 200: 0.5, 400: 0.5}) for h in HAZARDS}
    crossed = {h: {50: c(0.5, -0.2), 100: c(3.0, 1.0)} for h in HAZARDS}
    p0 = P0(mix, crossed, HAZARDS)
    assert p0["passed"] is False and p0["routes"]["flood"] == {"half-width": False, "IoU": False}
    assert P0(mix, {h: {50: c(2.1, 0.1), 100: c(3.0, 1.0)} for h in HAZARDS}, HAZARDS)["passed"] is True
    assert P0(mix, {h: {100: c(3.0, 1.0)} for h in HAZARDS}, HAZARDS)["passed"] is None      # no IoU at n = 50
    p0 = P0(mix, flat, HAZARDS)
    assert p0["passed"] is False and p0["clauses"]["flood"]["n = 50 and 100"] is False
    # a hazard whose scopes did not all finish cannot pass, and still fails
    assert A.judge_p0(sharp, flat, HAZARDS, LEVEL, ["fire"])["passed"] is None
    assert A.judge_p0(mix, flat, HAZARDS, LEVEL, ["fire"])["passed"] is False
    # at n = 25 at most 5 % wider
    small = {h: _means(net={25: 0.53, 50: 0.4, 100: 0.4, 200: 0.4, 400: 0.4}) for h in HAZARDS}
    assert P0(small, flat, HAZARDS)["clauses"]["flood"]["n = 25"] is False
    assert P0(small, better, HAZARDS)["passed"] is False
    small = {h: _means(net={25: 0.52, 50: 0.4, 100: 0.4, 200: 0.4, 400: 0.4}) for h in HAZARDS}
    assert P0(small, flat, HAZARDS)["passed"] is True
    # one hazard fails, one hazard missing, a budget missing
    assert P0({"flood": _means(net=0.42), "fire": _means(net=0.5)}, flat, HAZARDS)["passed"] is False
    assert P0({"flood": _means(net=0.42)}, flat, HAZARDS)["passed"] is None
    assert P0({"flood": _means(net=0.5)}, flat, HAZARDS)["passed"] is False
    short = {h: _means(net=0.42, budgets=(25, 50)) for h in HAZARDS}
    p0 = P0(short, flat, HAZARDS)
    assert p0["passed"] is None and p0["clauses"]["flood"]["n = 50 and 100"] is None
    assert p0["clauses"]["flood"]["coverage"] is None
    assert P0({h: _means(net=0.6, budgets=(25, 50)) for h in HAZARDS}, flat, HAZARDS)["passed"] is False
    assert P0(same, {}, HAZARDS)["passed"] is None             # no IoU and no gain in width: not judged


def test_r3_and_the_combination_over_hazards():
    assert A.combine({"flood": True, "fire": True}, HAZARDS) is True
    assert A.combine({"flood": True}, HAZARDS) is None and A.combine({"flood": True, "fire": None}, HAZARDS) is None
    assert A.combine({"flood": False}, HAZARDS) is False and A.combine({}, HAZARDS) is None
    assert A.combine({"flood": True, "fire": True}, HAZARDS, ["fire"]) is None           # a seed scope is missing
    assert A.combine({"flood": True, "fire": False}, HAZARDS, ["fire"]) is False         # it fails all the same
    assert A.combine({"flood": False, "fire": True}, HAZARDS, ["fire"]) is False
    good = [1.0] * 9 + [0.5]                                           # one event in ten below 75 %
    bad = [1.0] * 8 + [0.5, 0.74]
    r3 = A.summarise_r3({"flood": {"flood": {25: good, 50: good}, "flood_s1": {25: good, 50: bad}},
                         "fire": {"fire": {25: good, 50: good}}}, HAZARDS)
    assert r3["allowed"] is True and r3["by_hazard"]["flood"][50]["below"] == pytest.approx(0.15)
    assert r3["by_hazard"]["flood"][25] == {"below": pytest.approx(0.1), "p10": pytest.approx(0.95), "p25": 1.0,
                                            "median": 1.0, "min": 0.5, "events": 10, "seeds": 2}
    r3 = A.summarise_r3({"flood": {"flood": {25: good, 50: bad}}, "fire": {"fire": {25: good}}}, HAZARDS)
    assert r3["allowed"] is False and r3["states"] == {"flood": False, "fire": True}
    assert A.summarise_r3({"flood": {"flood": {25: good}}}, HAZARDS)["allowed"] is None
    assert A.summarise_r3({"flood": {"flood": {}}, "fire": {"fire": {25: good}}}, HAZARDS)["allowed"] is None
    assert A.summarise_r3({"flood": {"flood": {25: bad}}}, HAZARDS)["allowed"] is False


def test_summaries_and_the_iou_contrast_over_seeds():
    row = lambda scope, event, name, n, covered, hw, iou, share: {
        "scope": scope, "hazard": "flood", "variant": "main", "event": event, "estimator": name, "n": n,
        "covered": covered, "half_width": hw, "iou": iou, "pred_share": share, "points": n, "no_interval": 0,
        "unbounded": False}
    rows = [row(sc, f"e{i}", name, 50, 1.0 if i else 0.5, 0.1 * (i + 1), 50.0 + i + (3.0 if name == A.NET else 0.0)
                + (1.0 if sc == "flood_s1" and name == A.NET else 0.0), 0.01 * (i + 1))
            for sc in ("flood", "flood_s1") for name in (A.SHR, A.NET) for i in range(6)]
    summary = [x for sc in ("flood", "flood_s1")
               for x in A.summarise([y for y in rows if y["scope"] == sc], {"n_boot": 100, "seed": 0})]
    one = summary[0]
    assert (one["estimator"], one["n"], one["events"]) == (A.SHR, 50, 6)
    assert one["coverage"] == pytest.approx(5.5 / 6) and one["half_width"] == pytest.approx(0.35)
    assert one["coverage, lowest tercile"] == 0.75 and one["coverage, highest tercile"] == 1.0
    assert one["events_below"] == pytest.approx(1 / 6) and one["iou"] == pytest.approx(52.5)
    means = A.seed_means(summary, "flood")
    assert means[A.NET][50]["seeds"] == 2 and means[A.NET][50]["iou"] == pytest.approx(56.0)
    assert A.seed_means(summary, "fire") == {}
    c = A.iou_contrasts(rows, "flood", {"n_boot": 100, "seed": 0})[50]
    assert c["estimate"] == pytest.approx(3.5) and c["n"] == 6 and c["lo"] == pytest.approx(3.5)


# ------------------------------------------------------------------------------------------- the stage
def test_the_stage_runs_on_the_synthetic_world(tmp_path):
    from obsflood.config import load_config
    from obsflood.io import read_csv, read_json
    from obsflood.r12.core import R12
    from obsflood.r12.stages import ENGINE
    torch.set_num_threads(1)
    r = R12.build(load_config("configs/r12.yaml", []), profile="full", synthetic=True, runs_root=tmp_path,
                  overrides=["r12.bootstrap=100", "learn.recipe.epochs=1", "r12.variants.seeds=2", "r12.variants.arch=",
                             "r12.variants.source=false", "r12.variants.time=false"])
    r.out.mkdir(parents=True, exist_ok=True)
    results = ENGINE.run(r, only=["assisted"])
    res = results["assisted"]
    out = r.stage_dir("assisted")
    assert res["scopes"] == ["fire", "fire_s1", "flood", "flood_s1"] and not res["failed"] and not res["not_ready"]
    assert set(res["checks"]) == {"P0", "R1", "R2", "R3"}
    for key, check in res["checks"].items():
        assert check["verdict"].startswith("indicative_") and len(check["why"]) > 40, key
    assert res["checks"]["R3"]["verdict"] == "indicative_reported"
    assert res["checks"]["R2"]["verdict"] != "indicative_pass"          # the synthetic budgets stop at 100 points
    assert ("label-assisted interval" in res["why"]) and all(k in res["why"] for k in ("P0", "R1", "R2", "R3"))
    assert res["selected"] is None or res["selected"] in A.CANDIDATES
    events = read_csv(out / "events.csv")
    budgets = A.SYNTHETIC["budgets"]
    per_event = 1 + (len(budgets) - 1) * 6                              # the map, then 4 estimators and 2 comparators
    for scope in res["scopes"]:
        part = [x for x in events if x["scope"] == scope]
        names = {x["event"] for x in part}
        assert len(part) == per_event * len(names) and len(names) >= 6
        assert {x["estimator"] for x in part} == set(A.ESTIMATORS + A.COMPARATORS)
        assert all(0.0 <= float(x["covered"]) <= 1.0 and float(x["pixels"]) == 8 * 48 * 48 for x in part)
        assert all(int(x["points"]) == int(x["n"]) for x in part)       # no event is smaller than a budget here
        for f in range(3):                                              # four networks per fold
            for tag in ("", "_inner0", "_inner1", "_inner2"):
                assert (out / f"net_{scope}_fold{f}{tag}.pt").is_file() and (out / f"net_{scope}_fold{f}{tag}.json").is_file()
        assert (out / f"training_{scope}.png").is_file()
    assert len(read_csv(out / "bounds.csv")) == 4 * 3 * (1 + (len(budgets) - 1) * 4)
    assert len(read_csv(out / "components.csv")) == 12 and len(read_csv(out / "training.csv")) == 12 * 4 * 12
    summary = read_csv(out / "summary.csv")
    assert len(summary) == 4 * per_event
    means = read_csv(out / "seed_means.csv")
    assert len(means) == 2 * per_event and {int(x["seeds"]) for x in means} == {2}
    assert len(list(out.glob("net_*.pt"))) == 48 and "coverage" in res["checks"]["P0"]["clauses"]["flood"]
    assert len(read_csv(out / "p0.csv")) == 2 * (len(budgets) - 1) and read_csv(out / "r3.csv")
    assert read_json(out / "selection.json")["selected"] == res["selected"]
    for name in ("continuum_flood", "continuum_fire", "coverage_flood", "coverage_fire", "event_coverage_flood",
                 "p0_half_width", "p0_iou"):
        assert (out / f"{name}.png").is_file() and (out / f"{name}.csv").is_file(), name
    # a second run reuses the saved networks and gives the same numbers
    saved = (out / "net_flood_fold0.pt").stat().st_mtime_ns
    same = A.run(r, out)
    assert (out / "net_flood_fold0.pt").stat().st_mtime_ns == saved and same["stamp"] == res["stamp"]
