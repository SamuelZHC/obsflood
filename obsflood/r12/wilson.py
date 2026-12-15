"""Stage `wilson` (check R11, reported; docs/dev/R15_SPEC.md section 5): the forms of the stratified Wilson interval.

The interval that the stages `design` and `confirm` call "stratified Wilson" was written from memory of Yan and Su
(2010). Checked against restatements of that article (the function prop_strat_wilson of the R package tern, a
statistical analysis plan and a conference text that give its equations; the article itself was not available), it
is a variant of their interval and not the same:

    Yan and Su      one critical value for both bounds, in closed form, with the stratum variances at the sample
                    proportions:  g = z sqrt(sum W_h^2 v_h) / sum W_h sqrt(v_h),  v_h = phat_h (1 - phat_h) / n_h;
                    bounds = sum W_h x Wilson limit of stratum h at g
    this study      the same sum of stratum limits, with v_h evaluated at the limit itself (L_h (1 - L_h) / n_h for
                    the lower bound, U_h for the upper), so g solves a fixed point, separately for each bound

The two agree when the stratum proportions are away from 0 and 1. They differ for a rare class: a stratum whose
sample shows no hazard point (or only hazard points) has v_h = 0 at the sample proportion and drops out of the
original formula, and when every stratum is like that the formula is 0 / 0. Here g is then set to z (the widest
value); the variant of this study has no such case.

A third form is the one the accuracy-assessment literature proposes for map classes (Stehman and Xing 2022,
equations 13 and 14, read in full; they call it "sumstrat"): the bounds of the strata are summed, each stratum's
Wilson limits being taken at a fixed stratum level. Their study is at a nominal level of 95 % with two strata, and
the stratum level is an ad hoc choice: 95 % per stratum overcovered, so they use 85 % (their main results) or 90 %.
They give no rule for another nominal level. This study works at 90 %; the stratum levels reported here are those
with the same ratio of critical values to the nominal one as theirs (z_0.85 / z_0.95 = 0.734 and z_0.90 / z_0.95 =
0.839, which at a nominal 90 % are stratum levels of 77.3 % and 83.2 %), and 80 % between them. In this family
the interval of Yan and Su and the variant of this study are the same sum with a critical value computed from the
data instead of fixed in advance: for two strata it lies between 0.707 z and z.

All forms are computed on the same draws as the stage `design` (the same generator key), on the tested development
events of the primary scope of each hazard, and reported like R7. The confirmation read used the variant of this
study; it is not repeated with the other forms.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy import stats as st

from ..console import get_logger, log_table, progress
from ..io import write_csv
from . import assisted as A
from . import design as DG
from . import events as E
from . import extent as X
from . import plots_area as PA
from . import units as U
from .core import DataProblem, MissingInput, R12, rng_for

log = get_logger("r12")
DEFAULTS = {"budgets": [25, 50, 100, 200, 400], "draws": 200,
            "stratum_levels": [0.773, 0.80, 0.832]}    # 0.773, 0.832: the ratios of Stehman and Xing's 85 % and 90 %
QUICK = {"draws": 100}
SYNTHETIC = {"budgets": [25, 50], "draws": 40}
OURS, YAN = "limits at the bound (this study)", "Yan and Su (2010)"
SUMMED = "summed stratum bounds, stratum level {:.1%}"


def summed_limits(hits: Sequence, points: Sequence[int], sizes: Sequence[int], level: float, *,
                  stratum_level: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(estimate, lower, upper, critical value) of the hazard share from R samples: the weighted sum of the stratum
    Wilson limits at one critical value g for both bounds. `stratum_level` None: g of Yan and Su (module docstring;
    z when no stratum has a sample variance); else the Normal quantile of that two-sided stratum level. Strata
    taken whole, empty or without a point are handled as in `design.stratified_wilson`."""
    hits = [np.atleast_1d(np.asarray(k, np.float64)) for k in hits]
    total = float(sum(sizes))
    if total <= 0:
        raise ValueError("summed_limits: no pixel")
    r = hits[0].shape[0]
    z = float(st.norm.ppf(0.5 + level / 2.0))
    est, lo, hi = np.zeros(r), np.zeros(r), np.zeros(r)
    p, w, m = [], [], []
    for k, n, size in zip(hits, points, sizes):
        weight = size / total
        if size == 0:
            continue
        if n == 0:
            est, hi = np.full(r, np.nan), hi + weight
        elif n >= size:
            est, lo, hi = est + weight * k / n, lo + weight * k / n, hi + weight * k / n
        else:
            est = est + weight * k / n
            p.append(k / n); w.append(weight); m.append(float(n))
    if not p:
        return est, lo, hi, np.full(r, z)
    p, w, m = np.stack(p, -1), np.array(w), np.array(m)
    if stratum_level is None:
        v = p * (1.0 - p) / m
        num, den = np.sqrt((np.square(w) * v).sum(-1)), (w * np.sqrt(v)).sum(-1)
        g = z * np.divide(num, den, out=np.ones_like(num), where=den > 0)
    else:
        g = np.full(r, float(st.norm.ppf(0.5 + float(stratum_level) / 2.0)))
    lower, upper = DG.wilson_limits(p, m, g[:, None])
    return est, lo + (lower * w).sum(-1), hi + (upper * w).sum(-1), g


def event_rows(fr: A.Frame, s: Mapping, level: float, seed: int, key: Sequence) -> list:
    rows = []
    for n in s["budgets"]:
        pts = A.draw(fr, int(n), int(s["draws"]), rng_for(seed, "design", *key, fr.name, n))   # the draws of R7
        take, points = pts.take, int(sum(pts.take))
        hits = [pts.y[:, : take[0]].sum(1), pts.y[:, take[0]:].sum(1)]
        area = lambda v: np.clip(v * fr.pixels, 0.0, fr.pixels)
        forms = {OURS: DG.stratified_wilson(hits, take, fr.sizes, level),
                 YAN: summed_limits(hits, take, fr.sizes, level)[:3]}
        degenerate = float(np.mean((hits[0] % max(take[0], 1) == 0) & (hits[1] % max(take[1], 1) == 0)))
        for c in s["stratum_levels"]:
            forms[SUMMED.format(float(c))] = summed_limits(hits, take, fr.sizes, level, stratum_level=float(c))[:3]
        for name, (est, lo, hi) in forms.items():
            row = A._row(fr, name, int(n), points, area(est), area(lo), area(hi))
            row["no sample variance"] = degenerate          # share of draws in which every stratum shows 0 or all
            rows.append(row)
    return rows


def _scope(r: R12, scope, s: Mapping, level: float) -> list:
    store = E.store_of(r, scope)
    un = U.Units.open(r, scope, store, r.stage_dir("tables") / "units" / scope.name)
    rows = []
    for name in progress(store.names(corpus=True), desc=f"wilson ({scope.name}): draws", unit="event", leave=False):
        rd = un.load(name).target()
        if rd.pixels <= 0:
            continue
        ev = store.events[name]
        for x in event_rows(A.frame(rd), s, level, r.seed, (scope.name,)):
            rows.append({"scope": scope.name, "hazard": scope.hazard, "fold": ev.fold, "group": ev.group, **x})
    if not rows:
        raise DataProblem(f"{scope.name}: no corpus event with a labelled pixel")
    return rows


def summarise(r: R12, rows: Sequence[Mapping]) -> list:
    out = []
    for hazard, name, n in sorted({(x["hazard"], x["estimator"], x["n"]) for x in rows}):
        sel = [x for x in rows if (x["hazard"], x["estimator"], x["n"]) == (hazard, name, n)]
        b = X.boot_mean([x["covered"] for x in sel], [x["group"] for x in sel],
                        rng_for(r.seed, "wilson", "bootstrap", hazard, name, n), r.n_boot)
        share = np.array([x["pred_share"] for x in sel])
        low = share <= np.quantile(share, 1 / 3)
        w = np.array([x["half_width"] for x in sel], np.float64)
        out.append({"hazard": hazard, "interval": name, "n": n, "events": len(sel), "coverage": b["estimate"],
                    "lo": b["lo"], "hi": b["hi"],
                    "median half-width": float(np.median(w[np.isfinite(w)])) if np.isfinite(w).any() else float("nan"),
                    "coverage, lowest tercile": float(np.mean([x["covered"] for x, keep in zip(sel, low) if keep])),
                    "events below 75 %": float(np.mean([x["covered"] < 0.75 for x in sel])),
                    "draws without a sample variance": float(np.mean([x["no sample variance"] for x in sel]))})
    return out


def run(r: R12, out: Path) -> dict:
    s = r.stage_settings("wilson", DEFAULTS)
    if min(s["budgets"]) < 4 or int(s["draws"]) < 1 or any(not 0.0 < float(c) < 1.0 for c in s["stratum_levels"]):
        raise ValueError(f"r12.wilson: budgets {s['budgets']} of at least 4 points, positive draws, stratum levels "
                         f"{s['stratum_levels']} in (0, 1)")
    level = float(r.setting("units", {}).get("level", 0.9))
    ready = E.ready_scopes(r)
    if not any(sc.name == r.scopes()[0].name for sc in ready):
        raise MissingInput("the primary flood scope is not ready: run the stages of round 12 first")
    rows = [x for sc in ready for x in _scope(r, sc, s, level)]
    summary = summarise(r, rows)
    write_csv(out / "events.csv", rows)
    write_csv(out / "summary.csv", summary)
    log_table(f"wilson: forms of the stratified Wilson interval at the nominal level {level:.0%} on the draws of R7 "
              "(primary scopes; half-width relative to the predicted area + 1 pixel)", summary, max_width=44)
    for h in sorted({x["hazard"] for x in summary}):
        part = [x for x in summary if x["hazard"] == h]
        PA.curves(part, out / f"coverage_{h}", x="n", y="coverage", series="interval", ylim=(0, 1.02),
                  xlabel="reference points per event", ylabel="coverage (events and draws)",
                  hlines={"nominal": level}, title=f"Forms of the stratified Wilson interval: {h}")
        PA.curves([x for x in part if np.isfinite(x["median half-width"]) and x["median half-width"] > 0],
                  out / f"half_width_{h}", x="n", y="median half-width", series="interval", logy=True,
                  xlabel="reference points per event", ylabel="median half-width / predicted area",
                  title=f"Half-width: {h}")
    cell = lambda h, name, n: next((x for x in summary if (x["hazard"], x["interval"], x["n"]) == (h, name, n)), None)
    n0 = int(sorted(s["budgets"])[min(1, len(s["budgets"]) - 1)])
    why = f"coverage / median half-width at n = {n0}: " + "; ".join(
        f"{h}: " + ", ".join(f"{name} {x['coverage']:.1%} / {x['median half-width']:.3f}"
                             for name in [OURS, YAN] + [SUMMED.format(float(c)) for c in s["stratum_levels"]]
                             if (x := cell(h, name, n0)) is not None)
        for h in sorted({x["hazard"] for x in summary}))
    verdict = r.reported()
    return {"verdict": verdict, "why": why, "checks": {"R11": {"verdict": verdict, "why": why}}, "level": level,
            "stamp": hashlib.sha256(json.dumps(summary, sort_keys=True, default=str).encode()).hexdigest()[:16]}
