"""Independent review of the round-13 stages (docs/dev/R13_SPEC.md): what the existing tests do not pin down.

    the pooled bounds        a finite-sample property of both order statistics, for any scores, at the sizes of the run
    events of real size      hundreds of chips of 256 x 256 pixels, built as histograms; the ends of the hazard share
    the set network          the same event alone and in a padded batch; training twice
    the stage `assisted`     a primary scope that fails next to a seed scope of its hazard that does not
    extent, explain          the envelope rule on large noisy events; the bootstrap of the variance share by brute
                             force; a regression that could only succeed by reading the left-out linked groups
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from scipy import stats as st

from obsflood.config import load_config
from obsflood.r12 import assisted as A
from obsflood.r12 import decide as D
from obsflood.r12 import events as E
from obsflood.r12 import explain as XP
from obsflood.r12 import extent as XT
from obsflood.r12 import methods as M
from obsflood.r12 import units as U
from obsflood.r12.core import R12, rng_for, variant_scope

LEVEL = 0.9
PRIOR = A.Prior(0.2, 0.7, 0.5)
EDGES = -float(U.FINE.limit) + np.arange(U.FINE.n + 1) / U.FINE.per_unit
CHIP = 256 * 256


@pytest.fixture(autouse=True)
def _warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def reading(rng, chips, shifts, base, *, spread=2.0, pixels=CHIP, name="e", unlabelled=(), hazard=True) -> U.Reading:
    """An event of `chips` chips of `pixels` pixels as histograms: the logits of chip c are Normal(base_c, spread),
    its labels follow sigmoid(u + shift_c) (`hazard` False: no hazard in the labels); the chips in `unlabelled` hold
    no labelled pixel."""
    base = np.broadcast_to(np.asarray(base, np.float64), (chips,))
    shifts = np.broadcast_to(np.asarray(shifts, np.float64), (chips,))
    hist = np.zeros((chips, 2, U.FINE.n), np.uint32)
    for c in range(chips):
        if c in unlabelled:
            continue
        cdf = st.norm.cdf(EDGES, base[c], spread)
        cdf[0], cdf[-1] = 0.0, 1.0
        total = rng.multinomial(pixels, np.diff(cdf))
        ones = rng.binomial(total, D.sigmoid(U.FINE.centres + shifts[c])) if hazard else np.zeros_like(total)
        hist[c, 1], hist[c, 0] = ones, total - ones
    total = hist.sum(1).astype(np.float64)
    p = D.sigmoid(U.FINE.centres)
    ev = E.Event(name, "s", 0, name, "set", [str(c) for c in range(chips)], np.full((chips, 4), np.nan))
    none = np.full((chips, 1), np.nan, np.float32)
    return U.Reading(ev, 0, "target", hist, total.sum(1), hist[:, 1].sum(1).astype(np.float64), total @ p,
                     total @ (p * (1.0 - p)), none, none)


def world(rng, n, tag, chips=(3, 30)) -> list:
    """n events with an offset of their own and offsets of their chips, at hazard shares from rare to common."""
    out = []
    for i in range(n):
        c = int(rng.integers(*chips))
        out.append(reading(rng, c, rng.normal(0.2, 0.7) + rng.normal(0, 0.5, c), rng.uniform(-6.0, 1.0) + rng.normal(0, 1.0, c),
                           name=f"{tag}{i}"))
    return out


def active_network(seed: int = 1) -> A.SetNetwork:
    """A network whose last layer is not zero, so that it does change the offsets."""
    net = A.SetNetwork(16, 2, seed)
    with torch.no_grad():
        net.head.weight.normal_(0.0, 0.05, generator=torch.Generator().manual_seed(seed))
        net.head.bias.fill_(0.05)
    return net


# ------------------------------------------------------------------------------------------- the pooled bounds
@pytest.mark.parametrize("m,k", [(30, 1), (30, 20), (110, 1), (110, 20)])
def test_each_pooled_bound_misses_at_most_its_tail_whatever_the_scores(m, k):
    """Leave every one of m + 1 events out in turn and bound its K draws by the other m events: the draws beyond
    the upper bound number at most K (m + 1 - r_up) and those below the lower bound at most K r_lo, for any array
    of scores. Under exchangeable events (and draws within an event) each tail therefore misses at most
    (1 - level) / 2 on average over events and draws: this is the guarantee of the contract's section 3 with the
    lower rank of its section 7, item 5."""
    rng = np.random.default_rng(m + k)
    r_lo, r_up = M.tail_ranks(m, LEVEL)
    kinds = {"draw noise": lambda: rng.normal(size=(m + 1, k)),
             "event effect": lambda: 3.0 * rng.normal(size=(m + 1, 1)) + 0.3 * rng.normal(size=(m + 1, k)),
             "a few wild events": lambda: np.where(rng.random((m + 1, 1)) < 0.08, 50.0 * rng.standard_cauchy((m + 1, k)),
                                                   0.01 * rng.normal(size=(m + 1, k))),
             "ties": lambda: np.round(rng.normal(size=(m + 1, 1)) + rng.normal(size=(m + 1, k)))}
    for name, make in kinds.items():
        above = below = 0.0
        for _ in range(40):
            s = make()
            for i in range(m + 1):
                lower, upper = A.pooled_bounds(np.delete(s, i, 0), LEVEL)
                above, below = above + int((s[i] > upper).sum()), below + int((s[i] < lower).sum())
        assert above <= 40 * k * (m + 1 - r_up) and below <= 40 * k * r_lo, name       # it holds for every array
        share = (m + 1) * k * 40
        assert above / share <= (1 - LEVEL) / 2 + 1e-12 and below / share <= (1 - LEVEL) / 2 + 1e-12, name


def test_the_pooled_bounds_are_conservative_by_a_known_amount_when_the_score_is_draw_noise():
    """With K = 20 draws and a score that is all draw noise (the studentised score of the difference estimator is
    close to it) the expected coverage is 1 - K (m - r_up + r_lo - 1) / (m K + 1) - 1 / (m K + 1): above the level,
    and at the upper end of the band of gate R1 when a hazard has few calibration events."""
    rng = np.random.default_rng(3)
    k = 20
    for m, low, high in ((112, 0.915, 0.94), (40, 0.935, 0.96)):
        r_lo, r_up = M.tail_ranks(m, LEVEL)
        expected = 1.0 - (k * (m - r_up) + k * (r_lo - 1) + 1) / (m * k + 1)
        cover = []
        for _ in range(600):
            lower, upper = A.pooled_bounds(rng.normal(size=(m, k)), LEVEL)
            t = rng.normal(size=200)
            cover.append(float(((t >= lower) & (t <= upper)).mean()))
        assert abs(float(np.mean(cover)) - expected) < 0.004 and low < expected < high, (m, expected)


# ------------------------------------------------------------------------------------------- events of real size
@pytest.fixture(scope="module")
def extremes():
    rng = np.random.default_rng(21)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        cal = world(rng, 24, "a")
        test = {"large": reading(rng, 300, 0.3 + rng.normal(0, 0.5, 300), -3.0 + rng.normal(0, 1.0, 300), name="large"),
                "no hazard": reading(rng, 40, 0.0, -5.0, name="no hazard", hazard=False),
                "nothing mapped": reading(rng, 20, 3.0, -10.0, spread=0.8, name="nothing mapped"),
                "beyond the bins": reading(rng, 60, 0.3, -14.0, spread=0.5, name="beyond the bins"),
                "all mapped": reading(rng, 2, 0.0, 14.0, spread=0.5, pixels=5000, name="all mapped"),
                "share 0.9": reading(rng, 50, 0.0, 4.0, name="share 0.9"),
                "holes": reading(rng, 5, 0.0, -2.0, name="holes", unlabelled=(1, 3)),
                "tiny": reading(rng, 1, 0.0, -2.0, pixels=30, name="tiny")}
    return cal, test


def test_events_of_real_size_and_at_the_ends_of_the_hazard_share_give_finite_records(extremes):
    cal, test = extremes
    assert test["large"].pixels == 300 * CHIP and test["no hazard"].true == 0 and test["nothing mapped"].true > 0
    assert 0.85 < test["share 0.9"].true / test["share 0.9"].pixels < 0.95
    frames = {name: A.frame(rd) for name, rd in test.items()}
    assert frames["nothing mapped"].sizes[0] < 25 and frames["beyond the bins"].sizes[0] == 0
    assert frames["all mapped"].sizes[1] == 0 and frames["holes"].has.tolist() == [True, False, True, False, True]
    net = active_network()
    s = {**A.DEFAULTS, "budgets": [0, 25, 400], "calibration_draws": 4, "test_draws": 20}
    res = A.fold_study(cal, list(test.values()), PRIOR, net, s, LEVEL, 0, key=("review", 0), cal_nets=[net] * len(cal))
    assert all(np.isfinite(b).all() for b in res["bounds"].values())            # 24 calibration events: finite ranks
    rows = res["rows"]
    assert len(rows) == len(test) * (1 + 2 * 6)
    for x in rows:
        assert all(np.isfinite(x[key]) for key in ("estimate", "covered", "half_width")), x
        assert x["no_interval"] == 0 and 0.0 <= x["estimate"] <= x["pixels"] and 0.0 <= x["covered"] <= 1.0
        assert x["points"] == min(x["n"], int(x["pixels"]))                     # an event smaller than the budget
    tiny = [x for x in rows if x["event"] == "tiny" and x["n"] == 400]
    assert {x["points"] for x in tiny} == {30}
    assert all(abs(x["estimate"] - x["true"]) < 1e-6 for x in tiny if x["estimator"] == A.DIFF)     # a census


def test_the_draw_and_the_difference_estimator_are_exact_at_real_size(extremes):
    """A stratum of 10^7 pixels goes through the branch of `distinct` that keeps the first distinct ranks: the points
    carry the stratum's label rate and chip shares, and the difference estimator is unbiased for the labelled area."""
    fr = A.frame(extremes[1]["large"])
    assert fr.sizes[1] > 10 ** 7 and fr.chips == 300
    draws, n = 3000, 100
    pts = A.draw(fr, n, draws, np.random.default_rng(0))
    assert pts.take == (50, 50) and all(np.unique(row).size > 1 for row in pts.chip[:5])
    hist = np.asarray(extremes[1]["large"].hist, np.float64)
    for h, sl, cols in ((0, slice(U.FINE.zero, None), slice(0, 50)), (1, slice(0, U.FINE.zero), slice(50, None))):
        rate = hist[:, 1, sl].sum() / fr.sizes[h]
        got = pts.y[:, cols].mean()
        assert abs(got - rate) < 5 * np.sqrt(rate * (1 - rate) / (draws * 50)), h
        share = np.bincount(pts.chip[:, cols].ravel(), minlength=300) / (draws * 50)
        want = hist[:, :, sl].sum((1, 2)) / fr.sizes[h]
        assert np.abs(share - want).max() < 5 * np.sqrt(want.max() / (draws * 50))
    e = A.estimate(fr, pts, PRIOR, None, LEVEL, design=True)
    assert abs(e["raw"].mean() - fr.true) < 4 * e["raw"].std(ddof=1) / np.sqrt(draws)
    assert 0.8 < e["se"].mean() / e["raw"].std(ddof=1) < 1.6                    # the floored standard error is of the right size
    assert abs(fr.binned - fr.pred) < 2e-4 * fr.pixels                          # bins of 0.05: the base is the map's area
    # the shifted area reads the tables: no shift is the map, and the linear interpolation is within 1 % of the sum
    assert A.area_of(fr, np.zeros((1, 300)))[0] == pytest.approx(fr.pred)
    shift = np.full((1, 300), 0.61)
    exact = float((hist.sum(1) @ D.sigmoid(U.FINE.centres + 0.61)).sum())
    assert A.area_of(fr, shift)[0] == pytest.approx(fr.pred + exact - fr.binned, rel=0.01)


# ------------------------------------------------------------------------------------------- the set network
def test_a_network_reads_an_event_the_same_alone_and_in_a_padded_batch(extremes):
    """Training stacks events of different sizes and pads them; the stage applies the network to one event at a
    time. The correction of an event must not depend on what it is stacked with."""
    cal = extremes[0]
    frames = [A.frame(rd) for rd in cal]
    small = min(range(len(frames)), key=lambda i: frames[i].chips)
    large = max(range(len(frames)), key=lambda i: frames[i].chips)
    assert frames[small].chips < frames[large].chips
    net = active_network()
    pts = A.draw(frames[small], 100, 1, rng_for(0, "review", "small"))
    more = A.draw(frames[large], 400, 1, rng_for(0, "review", "large"))
    alone = A.stack([frames[small]], [pts], "design")
    both = A.stack([frames[small], frames[large]], [pts, more], "design")
    c = frames[small].chips
    one, two = A.shrink(alone, PRIOR), A.shrink(both, PRIOR)
    assert np.allclose(one["b"][0], two["b"][0, :c], atol=1e-12) and np.abs(two["b"][0, c:]).max() == 0.0
    first, second = A.correction(net, alone, one, PRIOR), A.correction(net, both, two, PRIOR)
    assert np.abs(first).max() > 1e-3 and np.allclose(first[0], second[0, :c], atol=1e-6)
    assert np.abs(second[0, c:]).max() == 0.0                                   # padded chips get no correction
    single = A.batch_of(frames[small], pts, A.point_weights(pts.take, frames[small].sizes, "design"))
    assert np.allclose(A.correction(net, single, A.shrink(single, PRIOR), PRIOR), first, atol=1e-6)


def test_training_twice_gives_the_same_network_and_other_draws_another(extremes):
    frames = [A.frame(rd, loss_factor=4) for rd in extremes[0]]
    s = {**A.NETWORK, "width": 16, "steps": 20, "batch": 8, "log_every": 10}
    fit = lambda seed, key: A.train_network(frames, PRIOR, s, [25, 100], "design", seed, rng_for(0, "review", key))
    same = lambda a, b: all(torch.equal(w, b.state_dict()[k]) for k, w in a.state_dict().items())
    (a, curve_a), (b, curve_b) = fit(0, "x"), fit(0, "x")
    assert same(a, b) and curve_a == curve_b and len(curve_a) == 2
    assert not same(a, fit(1, "x")[0]) and not same(a, fit(0, "y")[0])
    assert float(a.head.weight.detach().abs().max()) > 0.0                               # it did move from the shrinkage estimator


# ------------------------------------------------------------------------------------------- the stage
def test_a_failed_primary_scope_does_not_cost_the_other_scopes(tmp_path, monkeypatch):
    """Burned area: the primary scope fails, its seed scope finishes. The stage keeps the scopes that finished,
    judges floods alone and leaves every gate that needs both hazards undetermined or failed."""
    rng = np.random.default_rng(5)
    cal, test = world(rng, 24, "a", chips=(2, 5)), world(rng, 8, "b", chips=(2, 5))
    s = {**A.DEFAULTS, "budgets": [0, 25, 50, 100], "calibration_draws": 4, "test_draws": 8}
    res = A.fold_study(cal, test, PRIOR, None, s, LEVEL, 0)
    r = R12.build(load_config("configs/r12.yaml", []), profile="full", synthetic=True, runs_root=tmp_path,
                  overrides=["r12.bootstrap=50", "r12.variants.seeds=2"])
    r.out.mkdir(parents=True, exist_ok=True)
    scopes = [variant_scope(r, hazard, suffix)[0] for hazard, suffix in (("flood", ""), ("fire", ""), ("flood", "_s1"),
                                                                         ("fire", "_s1"))]

    def scope_result(run, scope, settings, level, out):
        if scope.name == "fire":
            raise A.DataProblem("planted failure")
        rows = [{"scope": scope.name, "hazard": scope.hazard, "variant": scope.variant, "fold": 0, "group": x["event"],
                 "source": "s", **x} for x in res["rows"]]
        return {"rows": rows, "bounds": [], "components": [], "curves": {},
                "info": {"events": 8, "without_labelled_pixel": 0, "reference_events": 0}}

    monkeypatch.setattr(A, "_scope", scope_result)
    monkeypatch.setattr(A.TB, "available", lambda run, hazard=None: scopes)
    out = tmp_path / "assisted"
    out.mkdir()
    got = A.run(r, out)
    assert got["scopes"] == ["fire_s1", "flood", "flood_s1"] and list(got["failed"]) == ["fire"]
    assert got["not_ready"] == ["fire"] and set(got["means"]) == {"flood"}
    assert all(not v["verdict"].endswith("pass") for k, v in got["checks"].items() if k != "R3")
    assert (out / "events.csv").is_file() and (out / "seed_means.csv").is_file()


def test_a_missing_seed_scope_leaves_the_gates_undetermined_and_is_named(tmp_path, monkeypatch):
    """Burned area: its seed scope fails. Its "mean over the seeds" is then over one scope of two: nothing may pass
    on it, what fails on the finished scopes still fails, and the reason names the scope."""
    rng = np.random.default_rng(5)
    cal, test = world(rng, 24, "a", chips=(2, 5)), world(rng, 8, "b", chips=(2, 5))
    s = {**A.DEFAULTS, "budgets": [0, 25, 50, 100], "calibration_draws": 4, "test_draws": 8}
    res = A.fold_study(cal, test, PRIOR, None, s, LEVEL, 0)
    r = R12.build(load_config("configs/r12.yaml", []), profile="full", synthetic=True, runs_root=tmp_path,
                  overrides=["r12.bootstrap=50", "r12.variants.seeds=2"])
    r.out.mkdir(parents=True, exist_ok=True)
    assert A.expected_scopes(r, "fire") == ["fire", "fire_s1"] and XT.expected_scopes(r, "flood") == ["flood", "flood_s1"]
    scopes = [variant_scope(r, hazard, suffix)[0] for hazard, suffix in (("flood", ""), ("fire", ""), ("flood", "_s1"),
                                                                         ("fire", "_s1"))]
    failing: set = set()

    def scope_result(run, scope, settings, level, out):
        if scope.name in failing:
            raise A.DataProblem("planted failure")
        rows = [{"scope": scope.name, "hazard": scope.hazard, "variant": scope.variant, "fold": 0, "group": x["event"],
                 "source": "s", **x} for x in res["rows"]]
        return {"rows": rows, "bounds": [], "components": [], "curves": {},
                "info": {"events": 8, "without_labelled_pixel": 0, "reference_events": 0}}

    monkeypatch.setattr(A, "_scope", scope_result)
    monkeypatch.setattr(A.TB, "available", lambda run, hazard=None: scopes)
    out = tmp_path / "assisted"
    out.mkdir()
    whole = A.run(r, out)
    assert whole["incomplete"] == {} and "did not finish" not in whole["checks"]["R1"]["why"]
    allowed = [name for name, v in whole["checks"]["R3"]["allowed"].items() if v is True]
    assert allowed                                                   # something does hold on the four scopes
    failing.add("fire_s1")
    part = A.run(r, out)
    assert part["scopes"] == ["fire", "flood", "flood_s1"] and part["incomplete"] == {"fire": ["fire_s1"]}
    assert part["not_ready"] == [] and part["means"]["fire"][A.SHR][25]["seeds"] == 1
    assert all(part["checks"]["R3"]["allowed"][name] is None for name in allowed)        # it no longer holds
    for key in ("P0", "R1", "R2"):
        was, now = whole["checks"][key]["verdict"], part["checks"][key]["verdict"]
        assert not now.endswith("pass") and (now == was or now.endswith("undetermined")), key
        assert "fire_s1 (failed: DataProblem: planted failure) did not finish" in part["checks"][key]["why"]
        assert "over 1 of 2 scopes" in part["checks"][key]["why"]
    monkeypatch.setattr(A.TB, "available", lambda run, hazard=None: scopes[:3])           # no event table at all
    failing.clear()
    assert "fire_s1 (no event table) did not finish" in A.run(r, out)["checks"]["R1"]["why"]


# ------------------------------------------------------------------------------------------- extent
class _Store:
    """What `extent.run_scope` reads of an event store: the fold and the linked group of every event."""

    def __init__(self, names, fold):
        self.events = {n: E.Event(n, "s", int(f), n, "set", [], np.zeros((0, 4))) for n, f in zip(names, fold)}


def _extent_scope(scope, wrong: float, events: int = 90) -> dict:
    """The result of `extent.read_scope` for fabricated events of 10^5 to 10^7 pixels; a share `wrong` of the hazard
    pixels is labelled background, also at the highest logits."""
    rng = rng_for(3, "review", "extent", scope.name)
    names = [f"{scope.name}-{i}" for i in range(events)]
    fold = np.arange(events) % scope.k

    def hist():
        n = int(np.exp(rng.uniform(np.log(1e5), np.log(1e7))))
        cdf = st.norm.cdf(EDGES, rng.uniform(-6.0, 0.0), rng.uniform(1.5, 3.0))
        cdf[0], cdf[-1] = 0.0, 1.0
        total = rng.multinomial(n, np.diff(cdf))
        ones = rng.binomial(total, (1.0 - wrong) * D.sigmoid(U.FINE.centres + rng.normal(0.2, 0.8)))
        return np.stack([total - ones, ones]).astype(np.float64)

    target = np.stack([hist() for _ in names])
    training = np.repeat(target[:, None], scope.k, 1)                  # the same reading for every fold: exchangeable
    return {"store": _Store(names, fold), "names": names, "fold": fold, "group": names, "source": ["s"] * events,
            "pred": target.sum(1) @ D.sigmoid(U.FINE.centres), "pixels": target.sum((1, 2)), "true": target[:, 1].sum(1),
            "target": target, "training": training, "reference_events": 0}


def test_gate_r4_needs_every_seed_scope_and_inner_maps_that_are_not_empty(tmp_path, monkeypatch):
    r = R12.build(load_config("configs/r12.yaml", []), profile="full", synthetic=True, runs_root=tmp_path,
                  overrides=["r12.bootstrap=50", "r12.variants.seeds=2"])
    r.out.mkdir(parents=True, exist_ok=True)
    scopes = [variant_scope(r, hazard, suffix)[0] for hazard, suffix in (("flood", ""), ("fire", ""), ("flood", "_s1"),
                                                                         ("fire", "_s1"))]
    wrong = {"fire": 0.0}
    monkeypatch.setattr(XT, "read_scope", lambda run, scope: _extent_scope(scope, wrong[scope.hazard] if scope.hazard
                                                                           in wrong else 0.0))
    monkeypatch.setattr(XT.TB, "available", lambda run, hazard=None: scopes)
    out = tmp_path / "extent"
    out.mkdir()
    whole = XT.run(r, out)
    assert whole["verdict"] == "indicative_pass" and whole["incomplete"] == {}
    assert all(v["empty"] <= 0.05 and v["seeds"] == 2 and v["without_threshold"] == 0 for v in whole["means"].values())
    # a seed scope of burned area has no event table: undetermined, and the reason names it
    monkeypatch.setattr(XT.TB, "available", lambda run, hazard=None: scopes[:3])
    part = XT.run(r, out)
    assert part["verdict"] == "indicative_undetermined" and part["incomplete"] == {"fire": ["fire_s1"]}
    assert part["checks"]["R4"]["by_hazard"] == {"flood": True, "fire": None}
    assert "fire_s1 (no event table) did not finish, the means are over 1 of 2 scopes" in part["why"]
    # wrong labels at high logits on burned area: the envelope empties the inner maps, the losses stay small, and
    # the hazard fails the inner clause (with a seed scope missing too: a failure stays a failure)
    wrong["fire"] = 0.05
    for available in (scopes, scopes[:3]):
        monkeypatch.setattr(XT.TB, "available", lambda run, hazard=None, available=available: available)
        empty = XT.run(r, out)
        fire = empty["means"]["fire"]
        assert fire["empty"] > 0.2 and fire["inner"] < 0.13 and fire["outer"] < 0.13 and fire["without_threshold"] == 0
        assert empty["verdict"] == "indicative_fail" and empty["checks"]["R4"]["by_hazard"] == {"flood": True, "fire": False}
        assert "FAILS the inner clause: too many empty inner maps" in empty["why"]


def test_the_envelope_rule_holds_the_inner_loss_on_large_events_with_wrong_labels_at_high_logits():
    """Events of 10^5 to 10^7 pixels where a share of the hazard pixels is labelled background, also at the highest
    logits: the inner loss is then far from monotone. The threshold calibrated on the envelope keeps the mean loss
    of the contract below alpha on new events, and is never smaller than the one the loss itself would give."""
    rng = np.random.default_rng(7)
    grid = XT.steps(1)
    alpha = XT.GATE["alpha"]

    def event():
        n = int(np.exp(rng.uniform(np.log(1e5), np.log(1e7))))
        cdf = st.norm.cdf(EDGES, rng.uniform(-6.0, 0.0), rng.uniform(1.5, 3.0))
        cdf[0], cdf[-1] = 0.0, 1.0
        total = rng.multinomial(n, np.diff(cdf))
        ones = rng.binomial(total, 0.98 * D.sigmoid(U.FINE.centres + rng.normal(0.2, 0.8)))
        return np.stack([total - ones, ones]).astype(np.float64)

    inner, outer, envelope, gap = [], [], [], []
    for _ in range(12):
        h = np.stack([event() for _ in range(100)])
        cal, test = h[:70], h[70:]
        fit = XT.calibrate(cal, grid, alpha)
        assert fit["found"][XT.EVENT_RULE] == {"outer": True, "inner": True}
        j_out, j_in = fit[XT.EVENT_RULE]["outer"], fit[XT.EVENT_RULE]["inner"]
        loss = XT.losses(cal, grid)[1]
        assert bool((np.diff(loss, axis=1) > 1e-9).any())                       # not monotone
        assert bool((XT.envelope(loss) >= loss).all())
        direct = XT.first_below(XT.risk_bound(loss), alpha)[0]
        gap.append(j_in - direct)
        rows = [XT.evaluate(t, grid, j_out, j_in) for t in test]
        inner.append(np.mean([x["loss_inner"] for x in rows]))
        envelope.append(np.mean([x["loss_inner_envelope"] for x in rows]))
        outer.append(np.mean([x["loss_outer"] for x in rows]))
    assert min(gap) >= 0 and max(gap) > 0
    tol = 3 * 0.2 / np.sqrt(12 * 30)                                            # event losses have a sd below 0.2
    assert np.mean(envelope) < alpha + tol and np.mean(inner) <= np.mean(envelope) and np.mean(outer) < alpha + tol


# ------------------------------------------------------------------------------------------- explain
def test_the_bootstrap_of_the_variance_share_is_the_resampled_data_set():
    """Every bootstrap replicate of `variance_share` equals `units.event_chip_components` on the data set rebuilt
    from the drawn linked groups, a group drawn twice entering as separate events."""
    rng = np.random.default_rng(0)
    off, var, event, groups = [], [], [], {}
    for e in range(45):
        n = int(rng.integers(1, 25))
        noise = rng.uniform(0.001, 0.05, n)
        off.append(rng.normal(0, 0.7) + rng.normal(0, 0.5, n) + rng.normal(0, np.sqrt(noise)))
        var.append(noise); event.append(np.full(n, e)); groups[e] = f"g{e // 3}"
    off, var, event = (np.concatenate(x) for x in (off, var, event))
    names = sorted(set(groups.values()))                                         # the order of np.unique on the names
    of_group = np.array([names.index(groups[e]) for e in range(45)])
    picks = np.random.default_rng(1).integers(0, len(names), size=(60, len(names)))

    class Replay:
        def integers(self, low, high, size):
            assert (low, high, size) == (0, len(names), picks.shape)
            return picks

    brute = []
    for row in picks:
        o, s, ids = [], [], []
        for g in row:
            for e in np.flatnonzero(of_group == g):
                keep = event == e
                o.append(off[keep]); s.append(var[keep]); ids.append(np.full(int(keep.sum()), len(ids)))
        between, within, _ = U.event_chip_components(np.concatenate(o), np.concatenate(s), np.concatenate(ids))
        brute.append(float(XP.share_of(between, within)))
    out = XP.variance_share(off, var, event, groups, Replay(), len(picks))
    lo, hi = np.quantile(brute, [0.025, 0.975])
    assert out["lo"] == pytest.approx(lo, abs=1e-10) and out["hi"] == pytest.approx(hi, abs=1e-10)
    assert out["lo"] < out["share"] < out["hi"] and abs(out["share"] - 0.49 / 0.74) < 0.15


def test_the_metadata_regression_cannot_score_by_reading_the_left_out_groups():
    """Every linked group has a label source of its own and a score of its own: a fit that saw the left-out events
    (or standardised, or chose its penalty, with them) would explain almost everything; the cross-validated R2
    over whole linked groups explains nothing."""
    rng = np.random.default_rng(2)
    groups = [f"g{i // 3}" for i in range(90)]
    effect = np.repeat(rng.normal(0, 1.0, 30), 3)
    y = effect + 0.05 * rng.normal(size=90)
    x = np.column_stack([np.array([g == name for g in groups], np.float64) for name in sorted(set(groups))])
    fitted = M.Ridge(x, y)
    assert 1.0 - np.sum((y - fitted.predict(x)) ** 2) / np.sum((y - y.mean()) ** 2) > 0.9        # in sample: all of it
    m = XP.cv_r2(x, y, groups, 5, np.random.default_rng(0), 100, "review")
    assert m["folds"] == 5 and m["events"] == 90 and m["r2"] < 0.05 and m["hi"] < 0.2
