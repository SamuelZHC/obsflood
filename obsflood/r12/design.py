"""Stage `design` of round 14 (docs/dev/R14_SPEC.md, section 2; check R7, reported): the interval the
accuracy-assessment literature recommends for a rare class under stratified sampling, on the design and budgets of
round 13.

Scopes: the primary scope and the seed scopes of each hazard. Every corpus event with a labelled pixel is read
through its target reading and drawn `draws` times at every budget with the design of the stage `assisted` (two
strata by the hard map, equal allocation, without replacement, from the chip histograms: `assisted.draw`). No
calibration event is used and nothing is fitted: the three intervals are design-based, so the folds play no part.

    stratified Wilson   a Wilson score interval for a stratified proportion in the form of Yan and Su (2010) with one
                        change (below); checked against the literature in round 15 (docs/dev/R15_SPEC.md section 5)
    stratified Normal   sum_h N_h ybar_h -+ z sqrt(sum_h N_h^2 (1 - n_h / N_h) s_h^2 / n_h) (`labels.stratified`)
    stratified, exact   Clopper-Pearson per stratum with a union bound (`labels.stratified_exact`)

The stratified Wilson interval (`stratified_wilson`). Strata h with N_h pixels, weights W_h = N_h / N, n_h points
of which k_h are hazard, phat_h = k_h / n_h; the hazard share is estimated by phat = sum_h W_h phat_h. With z the
Normal quantile of the level, the lower bound is L = sum_h W_h L_h, where L_h is the lower Wilson limit of stratum h
at a common critical value g,

    L_h(g) = [phat_h + g^2 / 2 m_h - g sqrt(phat_h (1 - phat_h) / m_h + g^2 / 4 m_h^2)] / (1 + g^2 / m_h),

and g is the root of the score equation of the stratified proportion with the variance evaluated at the bound,

    phat - L(g) = z sqrt(sum_h W_h^2 L_h(g) (1 - L_h(g)) / m_h).

Because every stratum limit satisfies phat_h - L_h = g sqrt(L_h (1 - L_h) / m_h), the equation is the fixed point
g = z sqrt(sum_h W_h^2 v_h) / sum_h W_h sqrt(v_h), v_h = L_h (1 - L_h) / m_h. Yan and Su evaluate v_h at the sample
proportion (phat_h (1 - phat_h) / n_h), which gives g in closed form and one g for both bounds; evaluating it at
the limit is the change made here (written from memory, found on comparison). The right side lies
in [z / sqrt(H), z] for H strata, and the root is found there by bisection. The upper bound is the same with the
upper limits U_h (+ in the place of - before g sqrt). With one stratum g = z and the interval is the ordinary
Wilson interval. A stratum whose sample shows no hazard point still has U_h = g^2 / (m_h + g^2) > 0, so the
interval has a positive width when every sampled label is 0, where the Normal interval collapses.

m_h is the number of points n_h, as in the literature (binomial sampling: no finite-population correction). The
points are in fact drawn without replacement; with the setting `fpc` m_h = n_h (N_h - 1) / (N_h - n_h), which makes
p (1 - p) / m_h the hypergeometric variance. At the budgets of the contract n_h / N_h is below one in a thousand
for all but tiny strata, so the default is the literature's form and the intervals are slightly conservative
where a stratum is small. Whatever the setting, a stratum taken whole is known (L_h = U_h = phat_h; it leaves
the equation), and a stratum with pixels but no point is unknown (L_h = 0, U_h = 1 outside the equation; the
estimate is then nan). The area interval is the share interval times the scored pixels, clipped to [0, N].

Reported per scope, and per hazard as means over the training seeds, with the functions of `assisted`: coverage
(mean over the events of the share of their covered draws, 95 % event-bootstrap interval), the median half-width
relative to the map's predicted area + 1 pixel, coverage in the lowest tercile of the predicted share, and the
share of events with fewer than 75 % of their draws covered. Next to them the rows of round 13 (the calibrated
difference estimator, the t interval with a variance floor, the design-based Normal interval of the difference
estimator) are read from `seed_means.csv` of the stage `assisted` when it exists at the same level; the log says
when it does not. Events without a labelled pixel and reference events are not drawn and are counted.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy import stats as st

from ..console import get_logger, log_table, progress
from ..io import read_csv, read_json_or, write_csv
from . import assisted as A
from . import events as E
from . import intervals as IV
from . import labels as L
from . import plots_area as PA
from . import tables as TB
from . import units as U
from .core import DataProblem, MissingInput, R12, rng_for

log = get_logger("r12")
DEFAULTS = {"budgets": [25, 50, 100, 200, 400], "draws": 200,
            "fpc": False}                 # finite-population correction inside the Wilson interval (module docstring)
QUICK = {"draws": 100}
SYNTHETIC = {"budgets": [25, 50, 100], "draws": 40}
WILSON, NORMAL, EXACT = "stratified Wilson", "stratified Normal", "stratified, exact"
INTERVALS = (WILSON, NORMAL, EXACT)
# the rows of round 13: the name in the stage `assisted` -> the name in the tables of this stage
ROUND13 = {A.DIFF: "difference, calibrated (round 13)", A.TFLOOR: "difference, t with a variance floor (round 13)",
           A.NORMAL: "difference, design-based Normal (round 13)"}
COLUMNS = {"mean coverage": "coverage", "mean median half-width": "half_width",
           f"coverage, {IV.TERCILES[0]} tercile of the predicted share": "lowest",
           "events below 75 % of their draws": "events_below"}


# ------------------------------------------------------------------------------------------- the Wilson interval
def wilson_limits(p: np.ndarray, m: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(lower, upper) Wilson limits of sample proportions p from m points (m > 0) at the critical value g, kept in
    [0, 1] (a proportion of exactly 0 or 1 has that value as its own limit on that side)."""
    g2 = np.square(g)
    centre = p + g2 / (2.0 * m)
    half = g * np.sqrt(p * (1.0 - p) / m + g2 / (4.0 * np.square(m)))
    scale = 1.0 + g2 / m
    return (np.where(p <= 0, 0.0, np.clip((centre - half) / scale, 0.0, 1.0)),
            np.where(p >= 1, 1.0, np.clip((centre + half) / scale, 0.0, 1.0)))


def critical_ratio(limit: np.ndarray, w: np.ndarray, m: np.ndarray, z: float) -> np.ndarray:
    """z sqrt(sum_h W_h^2 v_h) / sum_h W_h sqrt(v_h) with v_h = limit_h (1 - limit_h) / m_h over the last axis: the
    critical value the stratum limits call for; z when every v_h is zero (the bound is then the estimate)."""
    v = limit * (1.0 - limit) / m
    num, den = np.sqrt((np.square(w) * v).sum(-1)), (w * np.sqrt(v)).sum(-1)
    return z * np.divide(num, den, out=np.ones_like(num), where=den > 0)


def stratified_wilson(hits: Sequence, points: Sequence[int], sizes: Sequence[int], level: float, *,
                      fpc: bool = False, iters: int = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(estimate, lower, upper) of the share of hazard pixels of a population of strata of `sizes` N_h, from `hits`
    [(R,) hazard points per stratum] among `points` n_h sampled pixels of each stratum, for R samples at once: the
    stratified Wilson interval of the module docstring at the two-sided `level`. A stratum taken whole is known, an
    empty stratum has no weight, a stratum with pixels and no point is unknown (the estimate is nan and the stratum
    adds its whole weight to the width)."""
    hits = [np.atleast_1d(np.asarray(k, np.float64)) for k in hits]
    total = float(sum(sizes))
    if total <= 0 or any(n < 0 or n > size for n, size in zip(points, sizes)) or any((k < 0).any() or (k > n).any() for k, n in zip(hits, points)):
        raise ValueError(f"stratified_wilson: sizes {list(sizes)}, points {list(points)}: a sample must lie inside its stratum")
    r = hits[0].shape[0]
    z = float(st.norm.ppf(0.5 + level / 2.0))
    est, lo, hi = np.zeros(r), np.zeros(r), np.zeros(r)
    p, w, m = [], [], []
    for k, n, size in zip(hits, points, sizes):
        weight = size / total
        if size == 0:
            continue
        if n == 0:                                           # unknown: anything between none and all of it
            est, hi = np.full(r, np.nan), hi + weight
        elif n >= size:                                      # known
            est, lo, hi = est + weight * k / n, lo + weight * k / n, hi + weight * k / n
        else:
            est = est + weight * k / n
            p.append(k / n); w.append(weight)
            m.append(n * (size - 1.0) / (size - n) if fpc else float(n))
    if not p:
        return est, lo, hi
    p, w, m = np.stack(p, -1), np.array(w), np.array(m)
    out = []
    for side in (0, 1):
        limit = lambda g: wilson_limits(p, m, g[:, None])[side]
        a, b = np.full(r, z / math.sqrt(len(w)) * (1.0 - 1e-12)), np.full(r, z)
        for _ in range(iters):                               # g - ratio(g) <= 0 at a, >= 0 at b
            mid = 0.5 * (a + b)
            below = mid - critical_ratio(limit(mid), w, m, z) < 0
            a, b = np.where(below, mid, a), np.where(below, b, mid)
        out.append((limit(0.5 * (a + b)) * w).sum(-1))
    return est, lo + out[0], hi + out[1]


# ------------------------------------------------------------------------------------------- one event
def event_rows(fr: A.Frame, budgets: Sequence[int], draws: int, level: float, fpc: bool, seed: int, key: Sequence) -> list:
    """The records of one event (`assisted._row`: mean estimate, share of covered draws, median half-width) for
    every budget and interval. The generator of a draw depends on the seed, `key`, the event's name and the budget."""
    rows = []
    for n in budgets:
        pts = A.draw(fr, n, draws, rng_for(seed, "design", *key, fr.name, n))
        take, points = pts.take, int(sum(pts.take))
        y = [pts.y[:, : take[0]], pts.y[:, take[0]:]]
        hits = [v.sum(1) for v in y]
        est, lo, hi = stratified_wilson(hits, take, fr.sizes, level, fpc=fpc)
        area = lambda v: np.clip(v * fr.pixels, 0.0, fr.pixels)
        rows.append(A._row(fr, WILSON, n, points, area(est), area(lo), area(hi)))
        est, lo, hi = L.stratified(y, fr.sizes, level)
        rows.append(A._row(fr, NORMAL, n, points, est, np.clip(lo, 0.0, fr.pixels), np.clip(hi, 0.0, fr.pixels)))
        est, lo, hi = L.stratified_exact(hits, list(take), fr.sizes, level)
        rows.append(A._row(fr, EXACT, n, points, est, np.clip(lo, 0.0, fr.pixels), np.clip(hi, 0.0, fr.pixels)))
    return rows


def _scope(r: R12, scope, s: Mapping, level: float) -> dict:
    """Every tested event of one scope: {'rows', 'info'}."""
    store = E.store_of(r, scope)
    un = U.Units.open(r, scope, store, r.stage_dir("tables") / "units" / scope.name)
    budgets = [b for b in A.budgets_of(s) if b > 0]
    draws = int(s["draws"])
    if not budgets or draws < 1:
        raise ValueError(f"r12.design: budgets {s['budgets']} and draws {s['draws']} must hold a positive budget and draw")
    rows, unlabelled = [], 0
    for name in progress(store.names(corpus=True), desc=f"design ({scope.name}): draws", unit="event", leave=False):
        rd = un.load(name).target()
        if rd.pixels <= 0:
            unlabelled += 1
            continue
        ev = store.events[name]
        for x in event_rows(A.frame(rd), budgets, draws, level, bool(s["fpc"]), r.seed, (scope.name,)):
            rows.append({"scope": scope.name, "hazard": scope.hazard, "variant": scope.variant, "fold": ev.fold,
                         "group": ev.group, "source": ev.source, **x})
    if not rows:
        raise DataProblem(f"{scope.name}: no corpus event with a labelled pixel")
    return {"rows": rows, "info": {"events": len({x["event"] for x in rows}), "without_labelled_pixel": unlabelled,
                                   "reference_events": len(store.names(corpus=False))}}


# ------------------------------------------------------------------------------------------- the table
def round13_rows(folder: Path, level: float) -> tuple[list, str]:
    """(rows, note): the rows of round 13 from `seed_means.csv` of the stage `assisted` under `folder`, in the
    columns of this stage's table; ([], why) when the stage has not run or ran at another level."""
    path = folder / "seed_means.csv"
    if not path.is_file():
        return [], f"the stage assisted has not run ({path.name} not under {folder}): the rows of round 13 are absent"
    made_at = (read_json_or(folder / "selection.json", None) or {}).get("level")
    if made_at is None or abs(float(made_at) - level) > 1e-9:
        return [], f"the stage assisted ran at the level {made_at}, this stage at {level}: the rows of round 13 are absent"
    num = lambda v: float(v) if v not in (None, "") else float("nan")
    rows = [{"hazard": x["hazard"], "interval": ROUND13[x["estimator"]], "n": int(float(x["n"])),
             "seeds": int(float(x["seeds"])), "events": int(float(x["events"])), "source": "assisted",
             **{key: num(x.get(col)) for col, key in COLUMNS.items()}}
            for x in read_csv(path) if x.get("estimator") in ROUND13]
    return rows, "" if rows else f"{path} holds no row of {sorted(ROUND13)}"


def assemble(means: Mapping[str, Mapping], round13: Sequence[Mapping]) -> list:
    """The table of the stage: per hazard and budget one row per interval of this stage (from {hazard:
    `assisted.seed_means`}) followed by the rows of round 13 of the same hazard and budget, when there are any."""
    out = []
    for h, mm in means.items():
        budgets = sorted({n for by_n in mm.values() for n in by_n})
        for n in budgets:
            for name in INTERVALS:
                v = (mm.get(name) or {}).get(n)
                if v:
                    out.append({"hazard": h, "interval": name, "n": n, "seeds": v["seeds"], "events": v["events"],
                                "source": "design", **{key: v[key] for key in COLUMNS.values()}})
            for name in ROUND13.values():
                out.extend(x for x in round13 if x["hazard"] == h and x["n"] == n and x["interval"] == name)
    return out


def run(r: R12, out: Path) -> dict:
    """The stage: every scope of every hazard (primary and seeds), the table with the rows of round 13, the figures."""
    started = time.time()
    s = r.stage_settings("design", DEFAULTS)
    level = float(r.setting("units", {}).get("level", 0.9))
    hazards = [sc.name for sc in r.scopes()]
    scopes = [sc for sc in TB.available(r) if sc.variant in ("main", "seed")]
    if not any(sc.name == hazards[0] for sc in scopes):
        raise MissingInput("the stage tables holds no event table of the primary flood scope: run it first")
    done, failed = {}, {}
    for sc in scopes:
        try:
            done[sc.name] = _scope(r, sc, s, level)
        except Exception as exc:  # noqa: BLE001 - a later scope must not cost the results of the others
            if sc.name == hazards[0]:
                raise
            import traceback
            log.error(f"design ({sc.name}) failed; the other scopes are kept:\n"
                      + "".join(traceback.format_exception(exc))[-3000:])
            failed[sc.name] = f"{type(exc).__name__}: {exc}"[:300]
            continue
        info = done[sc.name]["info"]
        log.info(f"design ({sc.name}): {info['events']} events drawn; left out: {info['without_labelled_pixel']} corpus "
                 f"events without a labelled pixel, {info['reference_events']} reference events")
    rows = [x for m in done.values() for x in m["rows"]]
    summary = [x for name in done for x in A.summarise([y for y in rows if y["scope"] == name], r.boot)]
    judged = [h for h in hazards if h in done]
    means = {h: A.seed_means(summary, h) for h in judged}
    for x in summary:
        x["interval"] = x.pop("estimator")
        for key in ("iou", "iou_events", "unbounded"):
            x.pop(key, None)
    round13, note = round13_rows(r.stage_dir("assisted"), level)
    if note:
        log.warning(f"design: {note}")
    table = assemble(means, round13)
    for x in rows:
        x["interval"] = x.pop("estimator")
        for key in ("iou", "iou_draws", "unbounded"):
            x.pop(key, None)
    write_csv(out / "events.csv", rows)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "seed_means.csv", table)
    log_table(f"design: intervals at the nominal level {level:.0%}, means over the training seeds (half-width relative "
              "to the predicted area + 1 pixel; coverage over events and draws; lowest: the lowest tercile of the "
              "predicted share; events below: covered in fewer than 75 % of their draws)",
              [{k: v for k, v in x.items() if k != "source"} for x in table], max_width=46)
    for h in judged:
        part = [x for x in table if x["hazard"] == h]
        PA.curves([x for x in part if np.isfinite(x["half_width"]) and x["half_width"] > 0], out / f"half_width_{h}",
                  x="n", y="half_width", series="interval", logy=True, xlabel="reference points per event",
                  ylabel="median half-width / predicted area", title=f"Half-width of the {level:.0%} interval: {h}")
        PA.curves(part, out / f"coverage_{h}", x="n", y="coverage", series="interval", ylim=(0, 1.02),
                  xlabel="reference points per event", ylabel="coverage (events and draws)",
                  hlines={"nominal": level}, title=f"Coverage: {h}")
    cell = lambda h, name, n: next((x for x in table if x["hazard"] == h and x["interval"] == name and x["n"] == n), None)
    pct = lambda v: f"{v:.1%}" if np.isfinite(v) else "n = 0"
    num = lambda v: f"{v:.3f}" if np.isfinite(v) else "n = 0"
    said = lambda x, label: f"{label} {pct(x['coverage'])} / {num(x['half_width'])}" if x else f"{label} absent"
    why = "; ".join(f"{h}: " + ", ".join(
        f"n = {n}: " + ", ".join([said(cell(h, WILSON, n), "Wilson"), said(cell(h, NORMAL, n), "Normal"),
                                  said(cell(h, EXACT, n), "exact"), said(cell(h, ROUND13[A.DIFF], n), "calibrated difference"),
                                  said(cell(h, ROUND13[A.TFLOOR], n), "t floor")])
        for n in sorted(means[h].get(WILSON) or {})) for h in judged) + " (coverage / median half-width)"
    absent = [h for h in hazards if h not in judged]
    if absent or note:
        why += "; " + "; ".join(([f"not run on {absent}"] if absent else []) + ([note] if note else []))
    seconds = time.time() - started
    log.info(f"design: {len(done)} scopes in {seconds:.0f} s")
    checks = {"R7": {"verdict": r.reported(), "why": why}}
    return {"verdict": r.reported(), "why": why, "checks": checks, "level": level, "means": means,
            "round13": bool(round13), "scopes": sorted(done), "failed": failed, "not_ready": absent, "seconds": seconds,
            "stamp": str([(x["hazard"], x["interval"], x["n"], round(x["coverage"], 4), round(x["half_width"], 4))
                          for x in table])}
