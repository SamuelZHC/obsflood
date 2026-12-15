"""Stage `noise` (check R9, reported; docs/dev/R15_SPEC.md section 2): what errors in the reference points do to the
two label-assisted intervals that the confirmation read confirmed.

Rounds 13 and 14 take the label of a drawn reference point as correct. In practice a point is labelled by a person
from another image, and some labels are wrong. This stage repeats the draws of the tested development events
(primary scope of each hazard, the design of round 13: two strata by the hard map, equal allocation) and changes
the label of a drawn point with a given probability before the intervals are formed; the labelled area the
intervals are judged against stays the one in the labels.

    symmetric   every drawn label is flipped with probability e
    omission    a drawn hazard label becomes background with probability e (hazard that the interpreter misses)
    commission  a drawn background label becomes hazard with probability e (false hazard)

The same points and the same uniform numbers are used at every rate, so a point flipped at a rate is flipped at
every larger one. The intervals are the stratified Wilson interval (`design.stratified_wilson`) and the difference
estimator calibrated across events (`assisted`): its bounds come from calibration events drawn with correct labels,
as in round 13, because the calibration events carry complete labels; only the tested event's points are noisy.

For orientation: a share p of hazard measured with symmetric flips of rate e has the expectation p + e (1 - 2 p),
so for a rare class a flip rate of a few percent shifts the measured share by more than the share itself, whatever
the interval. Omission scales the share by (1 - e); commission adds e (1 - p).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..console import get_logger, log_table, progress
from ..io import write_csv
from . import assisted as A
from . import design as DG
from . import events as E
from . import extent as X
from . import methods as M
from . import mixed as MX
from . import plots_area as PA
from . import units as U
from .core import DataProblem, MissingInput, R12, rng_for

log = get_logger("r12")
DEFAULTS = {"budgets": [50, 100], "rates": [0.0, 0.02, 0.05, 0.10], "kinds": ["symmetric", "omission", "commission"],
            "draws": 200}
QUICK = {"draws": 100}
SYNTHETIC = {"budgets": [25, 50], "draws": 40}
KINDS = ("symmetric", "omission", "commission")
WILSON, DIFF = DG.WILSON, A.DIFF


def corrupt(y: np.ndarray, uniform: np.ndarray, rate: float, kind: str) -> np.ndarray:
    """The labels `y` (0 / 1) with errors of `kind` at `rate`, decided by the uniform numbers `uniform`."""
    flip = uniform < float(rate)
    if kind == "symmetric":
        return np.where(flip, 1.0 - y, y)
    if kind == "omission":
        return np.where(flip & (y > 0.5), 0.0, y)
    if kind == "commission":
        return np.where(flip & (y < 0.5), 1.0, y)
    raise ValueError(f"r12.noise.kinds: unknown kind {kind!r} (known {KINDS})")


def difference(fr: A.Frame, pts: A.Points, level: float) -> dict:
    """The difference estimator of `assisted.estimate` alone (its 'areas', 'raw' and 'se'): the other estimators of
    that function are not needed here and cost most of its time."""
    resid = pts.y - A.D.sigmoid(pts.u)
    parts = [resid[:, : pts.take[0]], resid[:, pts.take[0]:]]
    est, _, _ = A.L.stratified(parts, fr.sizes, level, base=fr.binned)
    se, dof = A.design_error(parts, fr.sizes, fr.ranges)
    return {"areas": {DIFF: np.clip(est, 0.0, fr.pixels)}, "raw": est, "se": se, "dof": dof}


def event_rows(fr: A.Frame, bounds: Mapping, s: Mapping, level: float, fpc: bool, seed: int, key: Sequence) -> list:
    """The records of one tested event for every budget, kind, rate and interval (`assisted._row`)."""
    rows = []
    for n in s["budgets"]:
        pts = A.draw(fr, int(n), int(s["draws"]), rng_for(seed, "noise", *key, fr.name, n))
        uniform = rng_for(seed, "noise", *key, fr.name, n, "errors").random(pts.y.shape)
        points = int(sum(pts.take))
        for kind in s["kinds"]:
            for rate in s["rates"]:
                y = corrupt(pts.y, uniform, rate, kind)
                noisy = A.Points(pts.u, y, pts.chip, pts.take)
                hits = [y[:, : pts.take[0]].sum(1), y[:, pts.take[0]:].sum(1)]
                est, lo, hi = DG.stratified_wilson(hits, pts.take, fr.sizes, level, fpc=fpc)
                area = lambda v: np.clip(v * fr.pixels, 0.0, fr.pixels)
                e = difference(fr, noisy, level)
                d_lo, d_hi = A.interval_of(DIFF, e, bounds[(DIFF, int(n))], fr.pixels)
                for name, (a, b, c) in ((WILSON, (area(est), area(lo), area(hi))), (DIFF, (e["areas"][DIFF], d_lo, d_hi))):
                    row = A._row(fr, name, int(n), points, a, b, c)
                    row.update({"kind": kind, "rate": float(rate),
                                "error": float(np.mean(a) - fr.true) / (fr.pred + U.EPS_PIXELS)})
                    rows.append(row)
    return rows


def _scope(r: R12, scope, s: Mapping, level: float) -> list:
    store = E.store_of(r, scope)
    un = U.Units.open(r, scope, store, r.stage_dir("tables") / "units" / scope.name)
    sa = {**r.stage_settings("assisted", A.DEFAULTS), "budgets": list(s["budgets"])}
    fpc = bool(r.stage_settings("design", DG.DEFAULTS)["fpc"])
    loaded = {}
    for name in progress(store.names(corpus=True), desc=f"noise ({scope.name}): chip summaries", unit="event", leave=False):
        eu = un.load(name)
        if eu.target().pixels > 0:
            loaded[name] = eu
    rows = []
    for f in range(store.k):
        train = [n for n in loaded if store.events[n].fold != f]
        tested = [n for n in loaded if store.events[n].fold == f]
        if not tested:
            continue
        U.assert_cross_fitted(store, train, f, tested)
        cal = [loaded[n].training(f) for n in train]
        comp, _ = MX.fit_components(cal, float(sa["max_chip_var"]), float(sa["max_block_var"]))
        prior = A.prior_of(comp, float(sa["sd_floor"]))
        # the bounds of round 13: the calibration draws carry correct labels (the same key, so the same draws)
        bounds = A.fold_study(cal, [], prior, None, sa, level, r.seed, key=(scope.name, f))["bounds"]
        for name in progress(tested, desc=f"noise ({scope.name}): fold {f}", unit="event", leave=False):
            ev = store.events[name]
            for x in event_rows(A.frame(loaded[name].target()), bounds, s, level, fpc, r.seed, (scope.name,)):
                rows.append({"scope": scope.name, "hazard": scope.hazard, "fold": f, "group": ev.group, **x})
    if not rows:
        raise DataProblem(f"{scope.name}: no tested event")
    return rows


def summarise(r: R12, rows: Sequence[Mapping]) -> list:
    out = []
    keys = sorted({(x["hazard"], x["kind"], x["estimator"], x["n"], x["rate"]) for x in rows})
    for hazard, kind, name, n, rate in keys:
        sel = [x for x in rows if (x["hazard"], x["kind"], x["estimator"], x["n"], x["rate"]) == (hazard, kind, name, n, rate)]
        b = X.boot_mean([x["covered"] for x in sel], [x["group"] for x in sel],
                        rng_for(r.seed, "noise", "bootstrap", hazard, kind, name, n, rate), r.n_boot)
        w = np.array([x["half_width"] for x in sel], np.float64)
        out.append({"hazard": hazard, "errors": kind, "interval": name, "n": n, "rate": rate, "events": len(sel),
                    "coverage": b["estimate"], "lo": b["lo"], "hi": b["hi"],
                    "median half-width": float(np.median(w[np.isfinite(w)])) if np.isfinite(w).any() else float("nan"),
                    "median error of the estimate": float(np.median([x["error"] for x in sel]))})
    return out


def run(r: R12, out: Path) -> dict:
    s = r.stage_settings("noise", DEFAULTS)
    bad = sorted(set(s["kinds"]) - set(KINDS))
    if bad or not s["kinds"] or any(not 0.0 <= float(e) <= 0.5 for e in s["rates"]) or min(s["budgets"]) < 4:
        raise ValueError(f"r12.noise: kinds {s['kinds']} of {KINDS}, rates {s['rates']} in [0, 0.5], budgets "
                         f"{s['budgets']} of at least 4 points")
    level = float(r.setting("units", {}).get("level", 0.9))
    ready = E.ready_scopes(r)
    if not any(sc.name == r.scopes()[0].name for sc in ready):
        raise MissingInput("the primary flood scope is not ready: run the stages of round 12 first")
    rows, failed = [], {}
    for sc in ready:
        try:
            rows += _scope(r, sc, s, level)
        except MissingInput:
            raise
        except Exception as exc:  # noqa: BLE001 - burned area must not cost the flood result
            if sc.name == r.scopes()[0].name:
                raise
            failed[sc.name] = f"{type(exc).__name__}: {exc}"[:300]
            log.error(f"noise ({sc.name}) failed; the other hazard is kept: {failed[sc.name]}")
    summary = summarise(r, rows)
    write_csv(out / "events.csv", rows)
    write_csv(out / "summary.csv", summary)
    log_table(f"noise: coverage of the labelled area at the nominal level {level:.0%} when drawn reference labels are "
              "wrong (rate: probability of an error per point; half-width relative to the predicted area + 1 pixel; "
              "error of the estimate relative to the predicted area)", summary, max_width=40)
    hazards = sorted({x["hazard"] for x in summary})
    for h in hazards:
        for kind in s["kinds"]:
            part = [{**x, "series": f"{x['interval']}, n = {x['n']}"} for x in summary
                    if x["hazard"] == h and x["errors"] == kind]
            PA.curves(part, out / f"coverage_{h}_{kind}", x="rate", y="coverage", series="series", ylim=(0, 1.02),
                      xlabel=f"probability of a wrong reference label ({kind})", ylabel="coverage (events and draws)",
                      hlines={"nominal": level}, title=f"Coverage under label errors: {h}")
    cell = lambda h, kind, name, n, rate: next((x for x in summary if (x["hazard"], x["errors"], x["interval"], x["n"],
                                                                         x["rate"]) == (h, kind, name, n, rate)), None)
    n0 = int(max(s["budgets"]))
    said = []
    for h in hazards:
        for kind in s["kinds"]:
            parts = []
            for name in (WILSON, DIFF):
                got = [cell(h, kind, name, n0, float(e)) for e in s["rates"]]
                parts.append(f"{name} " + " / ".join(f"{x['coverage']:.0%}" for x in got if x))
            said.append(f"{h}, {kind}: " + "; ".join(parts))
    why = (f"coverage at n = {n0} for error rates " + ", ".join(f"{float(e):.0%}" for e in s["rates"]) + ": "
           + " | ".join(said)) + (f"; failed: {failed}" if failed else "")
    verdict = r.reported()
    return {"verdict": verdict, "why": why, "checks": {"R9": {"verdict": verdict, "why": why}}, "level": level,
            "failed": failed,
            "stamp": hashlib.sha256(json.dumps(summary, sort_keys=True, default=str).encode()).hexdigest()[:16]}
