"""Round 15 (docs/dev/R15_SPEC.md): wrong reference labels (R9), the Monte-Carlo dropout baseline (R10), the forms of
the stratified Wilson interval (R11), the exploratory look at the confirmation read (E1) and the figures."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch
from scipy import stats as st

from obsflood.config import load_config
from obsflood.io import read_csv
from obsflood.r12 import confirm as C
from obsflood.r12 import design as DG
from obsflood.r12 import dropout as DO
from obsflood.r12 import noise as NS
from obsflood.r12 import posthoc as PH
from obsflood.r12 import wilson as W
from obsflood.r12.core import R12
from obsflood.r12.stages import ENGINE

OVERRIDES = ["r12.bootstrap=100", "r12.variants.seeds=1", "r12.variants.arch=", "r12.variants.source=false",
             "r12.variants.time=false", "r12.labels.replications=20", "r12.labels.draws=50",
             "r12.conformal.refolds=50", "r12.mixed.unit_repeats=20", "r12.mixed.draws=100"]


def test_label_errors_are_nested_and_of_the_asked_kind():
    rng = np.random.default_rng(0)
    y = (rng.random((50, 400)) < 0.3).astype(float)
    u = rng.random(y.shape)
    for kind in NS.KINDS:
        assert np.array_equal(NS.corrupt(y, u, 0.0, kind), y)
        low, high = NS.corrupt(y, u, 0.05, kind), NS.corrupt(y, u, 0.10, kind)
        assert ((low != y) <= (high != y)).all()                 # flipped at a rate, flipped at every larger one
    sym, om, co = (NS.corrupt(y, u, 0.10, k) for k in NS.KINDS)
    assert abs((sym != y).mean() - 0.10) < 0.01
    assert ((om != y) <= (y == 1)).all() and abs((om != y)[y == 1].mean() - 0.10) < 0.02 and om.sum() < y.sum()
    assert ((co != y) <= (y == 0)).all() and abs((co != y)[y == 0].mean() - 0.10) < 0.02 and co.sum() > y.sum()
    with pytest.raises(ValueError):
        NS.corrupt(y, u, 0.1, "other")


def test_the_difference_estimator_alone_equals_that_of_the_assisted_stage():
    from obsflood.r12 import assisted as A
    from obsflood.r12 import events as E
    from obsflood.r12 import units as U
    rng = np.random.default_rng(3)
    hist = rng.integers(0, 30, (4, 2, U.FINE.n)).astype(np.uint32)
    tot = hist.sum(1).astype(float)
    p = 1 / (1 + np.exp(-U.FINE.centres))
    ev = E.Event("e", "s", 0, "e", "set", ["c"] * 4, np.full((4, 4), np.nan))
    rd = U.Reading(ev, 0, "target", hist, tot.sum(1), hist[:, 1].sum(1).astype(float), tot @ p, tot @ (p * (1 - p)),
                   np.zeros((4, 1), np.float32), np.ones((4, 1), np.float32))
    fr = A.frame(rd)
    pts = A.draw(fr, 50, 30, np.random.default_rng(1))
    full = A.estimate(fr, pts, A.Prior(0.0, 1.0, 1.0), None, 0.9)
    mine = NS.difference(fr, pts, 0.9)
    for key in ("raw", "se"):
        assert np.allclose(mine[key], full[key])
    assert np.allclose(mine["areas"][NS.DIFF], full["areas"][A.DIFF])


def test_the_interval_of_yan_and_su_against_a_hand_computation():
    z = float(st.norm.ppf(0.95))
    p, n, w = np.array([0.2, 0.25]), np.array([10.0, 20.0]), np.array([0.3, 0.7])
    v = p * (1 - p) / n
    g = z * math.sqrt((w ** 2 * v).sum()) / (w * np.sqrt(v)).sum()
    centre, half = p + g * g / (2 * n), g * np.sqrt(p * (1 - p) / n + g * g / (4 * n * n))
    want = ((w * (centre - half) / (1 + g * g / n)).sum(), (w * (centre + half) / (1 + g * g / n)).sum())
    est, lo, hi, got_g = W.summed_limits([np.array([2]), np.array([5])], [10, 20], [300, 700], 0.9)
    assert est[0] == pytest.approx(0.235) and got_g[0] == pytest.approx(g)
    assert (lo[0], hi[0]) == pytest.approx(want) and z / math.sqrt(2) <= g <= z
    # the variant of this study is close to it away from 0 and 1, and not the same
    _, lo2, hi2 = DG.stratified_wilson([np.array([2]), np.array([5])], [10, 20], [300, 700], 0.9)
    assert abs(lo2[0] - lo[0]) < 0.005 and abs(hi2[0] - hi[0]) < 0.005 and lo2[0] != lo[0]
    # one stratum: both are the ordinary Wilson interval
    one = W.summed_limits([np.array([3])], [30], [1000], 0.9)
    assert one[3][0] == pytest.approx(z)
    assert np.allclose(one[1:3], DG.stratified_wilson([np.array([3])], [30], [1000], 0.9)[1:])
    # no stratum with a sample variance: the formula is 0 / 0 and the critical value is set to z
    none = W.summed_limits([np.array([0]), np.array([0])], [10, 20], [300, 700], 0.9)
    assert none[3][0] == pytest.approx(z) and none[1][0] == 0.0 and 0.0 < none[2][0] < 0.2
    # a stratum without a hazard point drops out of the critical value: it is then that of the other stratum alone
    part = W.summed_limits([np.array([0]), np.array([5])], [10, 20], [300, 700], 0.9)
    assert part[3][0] == pytest.approx(z)
    # summed stratum bounds at a fixed stratum level
    fixed = W.summed_limits([np.array([2]), np.array([5])], [10, 20], [300, 700], 0.9, stratum_level=0.8)
    assert fixed[3][0] == pytest.approx(st.norm.ppf(0.9)) and fixed[1][0] > lo[0] - 0.02
    wide = W.summed_limits([np.array([2]), np.array([5])], [10, 20], [300, 700], 0.9, stratum_level=0.9)
    assert wide[1][0] < fixed[1][0] and wide[2][0] > fixed[2][0]


def test_dropout_is_on_in_training_and_in_the_stochastic_passes_only():
    net, prov = DO.build("unet_r18", ["post_vv", "post_vh"], 0.5, None)
    assert prov["dropout"] == 0.5 and all(k.startswith("net.") for k in net.state_dict())
    x = {"x": torch.randn(3, 2, 64, 64)}
    net.eval()
    with torch.no_grad():
        a, b = net(x)["logits"], net(x)["logits"]
        assert torch.equal(a, b)                                 # evaluation: no dropout
        net.sample = True
        c, d = net(x)["logits"], net(x)["logits"]
        assert not torch.equal(c, d) and not torch.equal(c, a)   # stochastic passes differ
        same = net({"x": x["x"][:1].expand(4, -1, -1, -1)})["logits"]
        assert not torch.equal(same[0], same[1])                 # independent masks within a batch of copies
        net.sample = False
        assert torch.equal(net(x)["logits"], a)
    with pytest.raises(Exception):
        DO.build("pixel", ["post_vv", "post_vh"], 0.5, None)     # no decoder blocks: not a U-Net


def test_the_breakdown_of_fabricated_confirmation_rows():
    rows = []
    for i in range(12):
        rows.append({"check": "C1", "method": C.TWO, "event": f"e{i:03d}", "unit": f"u{i // 3:03d}", "fold": i % 2,
                     "value": 0.0 if i in (0, 1, 7) else 1.0, "pred": 100.0, "pixels": 1000.0 * (i + 1),
                     "true": 400.0 if i in (0, 1) else 20.0 if i == 7 else 100.0})
    rows.append({"check": "C2", "method": "other", "event": "e000", "unit": "u000", "fold": 0, "value": 1.0})
    attrs = {f"e{i:03d}": {"dataset": "a" if i < 6 else "b", "label_source": "s"} for i in range(12)}
    tables, facts = PH.analyse(None, "flood", {"rows": rows}, attrs, np.linspace(-1, 1, 101))
    cell = lambda table, group: next(x for x in tables if x["table"] == table and x["group"] == group)
    assert cell("all events", "all")["events"] == 12 and cell("all events", "all")["covered"] == 9
    assert cell("dataset", "a")["coverage"] == pytest.approx(4 / 6) and cell("dataset", "b")["covered"] == 5
    assert cell("outer fold", "fold 0")["events"] == 6 and cell("label source", "s")["units"] == 4
    fact = {x["item"]: x["value"] for x in facts}
    assert fact["events not covered"] == 3 and fact["units with a miss"] == 2 and fact["most misses in one unit"] == 2
    assert fact["misses with the labelled area above the interval (the map underestimates)"] == 2
    assert fact["misses with the labelled area below the interval (the map overestimates)"] == 1
    assert fact["coverage with one unit left out: highest"] == pytest.approx(8 / 9)
    assert fact["confirmation events above the development 95 % quantile (share)"] == pytest.approx(2 / 12)
    assert not any("e00" in str(v) for x in tables for v in x.values())


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("r15")

    def context(*extra):
        r = R12.build(load_config("configs/r12.yaml", []), profile="full", synthetic=True, runs_root=root,
                      overrides=OVERRIDES + list(extra))
        r.out.mkdir(parents=True, exist_ok=True)
        return r
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        early = ENGINE.run(context(), only=["posthoc"])["posthoc"]
        C.register(context())
        ENGINE.run(context("r12.confirm.read=true"), only=["confirm"])
        res = ENGINE.run(context(), only=["noise", "dropout", "wilson", "posthoc", "figures"])
    return {"r": context(), "early": early, "res": res}


def test_the_stages_of_round_15_run_on_the_synthetic_world(world):
    r, res = world["r"], world["res"]
    assert world["early"]["status"] == "skipped" and "not done" in world["early"]["why"]
    for stage, check in (("noise", "R9"), ("dropout", "R10"), ("wilson", "R11"), ("posthoc", "E1")):
        assert res[stage]["verdict"] == "indicative_reported", (stage, res[stage].get("why"))
        assert set(res[stage]["checks"]) == {check} and res[stage]["why"]
    noise = read_csv(r.stage_dir("noise") / "summary.csv")
    clean = {(x["hazard"], x["interval"], x["n"]): float(x["coverage"]) for x in noise if float(x["rate"]) == 0.0
             and x["errors"] == "symmetric"}
    for x in noise:                                                 # without errors the kind does not matter
        if float(x["rate"]) == 0.0:
            assert float(x["coverage"]) == pytest.approx(clean[(x["hazard"], x["interval"], x["n"])])
    # with no wrong label the Wilson rows are those of the stage wilson only up to the draws (other generator key);
    # the variant of this study on the draws of R7 is exactly R7
    design = ENGINE.run(r, only=["design"])["design"]
    mine = {(x["hazard"], int(x["n"])): float(x["coverage"]) for x in read_csv(r.stage_dir("wilson") / "summary.csv")
            if x["interval"] == W.OURS}
    r7 = {(x["hazard"], int(x["n"])): float(x["coverage"]) for x in read_csv(r.stage_dir("design") / "seed_means.csv")
          if x["interval"] == DG.WILSON}
    assert design["verdict"] and mine and all(mine[k] == pytest.approx(r7[k], abs=1e-9) for k in mine)
    drop = read_csv(r.stage_dir("dropout") / "events.csv")
    assert {x["hazard"] for x in drop} == {"flood", "fire"} and all(float(x["lo"]) <= float(x["hi"]) for x in drop)
    assert (r.stage_dir("dropout") / "flood" / "hold_0" / "model.pt").is_file()
    post = read_csv(r.stage_dir("posthoc") / "breakdown.csv")
    assert {x["table"] for x in post} >= {"all events", "dataset", "label source", "outer fold"}
    names = {str(x["event"]) for name in C.settings(r)["sets"].values() for x in r.require_set(name).rows}
    for p in r.stage_dir("posthoc").glob("*.csv"):
        assert not [n for n in names if n in p.read_text(encoding="utf-8")], p.name


def test_every_figure_is_written_with_its_numbers(world):
    r, res = world["r"], world["res"]["figures"]
    assert res["status"] == "done" and not res["left_out"], res
    assert set(res["figures"]) == {"fig_workflow", "fig_map", "fig_case", "fig_ladder", "fig_levels", "fig_events", "fig_points", "fig_wilson", "fig_noise",
                                   "fig_confirmation", "fig_scaling"}
    for name in res["figures"]:
        for ext in (".pdf", ".png", ".csv"):
            assert (r.stage_dir("figures") / f"{name}{ext}").stat().st_size > 20, (name, ext)
    data = read_csv(r.stage_dir("figures") / "fig_confirmation.csv")
    stored = {(x["hazard"], x["check"], x["method"], x["n"]): float(x["mean"])
              for x in read_csv(r.stage_dir("confirm") / "summary.csv")}
    first = next(x for x in data if x["check"] == "C1" and x["hazard"] == "flood")
    assert float(first["coverage"]) == pytest.approx(stored[("flood", "C1", C.TWO, "0")])


def test_map_preserves_held_out_events_in_archived_tables(tmp_path):
    from obsflood.r12 import figures

    plt, _ = figures.setup(100)
    settings = {"land": str(tmp_path / "no_coastline"), "tiff": False}
    rows = [dict(hazard="fire", set=split, lon="10.5", lat="30.0")
            for split in ("unseen", "held-out", "development")]
    figures.fig_map(None, plt, tmp_path, settings, 0.9, centres=rows)
    assert sorted(row["set"] for row in read_csv(tmp_path / "fig_map.csv")) == [
        "development", "held-out", "held-out"]
    with pytest.raises(ValueError, match="Unknown event set"):
        figures.fig_map(None, plt, tmp_path, settings, 0.9, centres=[dict(rows[0], set="other")])
