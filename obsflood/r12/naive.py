"""Stage `naive` (gate B1, first half): three intervals for the hazard area of an event built from its pixels.

For every held-out event (outer view, the numbers of its own fold), at the nominal level and on a grid of levels:

    bernoulli   independent Bernoulli pixels with the calibrated probabilities p: the area is Normal with mean
                sum p and variance sum p (1 - p) (the Normal limit of the Poisson-binomial count; with 10^5 to 10^6
                pixels the approximation error is far below the width)
    ensemble    the spread of the area over the cross-fitted views of the chips: the k models that never saw the
                event (its outer view and its k - 1 inner views) each predict the area, all read with the cut and the
                temperature of the event's own fold (the numbers of another fold were fitted with the event among
                the training events, so they are not used); interval mean +- t(k - 1) sd sqrt(1 + 1 / k), the
                predictive interval of one more member
    pixel       pixel-level split conformal sets. Score of a labelled pixel: 1 - probability of its class. The
                quantile is taken over all labelled pixels of the training events of the fold (inner views), with
                the finite-sample rank ceil((n + 1) level); a pixel's set holds a class when 1 - probability of the
                class is at most the quantile. Lower bound: pixels whose set is {hazard}; upper bound: pixels whose
                set contains hazard

The stage only computes and stores them (verdict `reported`): gate B1 compares them with the event-level interval
of gate B2, so both gates are judged by the stage `conformal`, which reads `intervals.csv` and the summary below.
Coverage is the share of held-out corpus events whose interval holds the labelled area (Wilson 95 % interval); the
relative width is (upper - lower) / (predicted area + one pixel), the same denominator as in gates B2 and B3.
Reference events (no fold) are read with the fold-0 model and its numbers and are listed apart.

The stage also writes the chip summaries of line B (units.py) under `units/<hazard>/`; the stages conformal, mixed
and labels read them from here.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy import stats as st

from ..console import get_logger, log_table, progress
from ..io import write_csv
from . import calib as CB
from . import decide as D
from . import events as E
from . import plots_area as PA
from . import units as U
from .core import R12

log = get_logger("r12")
DEFAULTS = {"levels": [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]}
QUICK: dict = {}
SYNTHETIC: dict = {}
KINDS = ("bernoulli", "ensemble", "pixel")


def levels_of(r: R12, s: Mapping) -> list:
    return sorted({round(float(x), 4) for x in list(s["levels"]) + [float(r.setting("units", {}).get("level", 0.9))]})


def pixel_quantile(hist: np.ndarray, level: float) -> float:
    """The conformal quantile of the pixel scores 1 - probability of the true class, for labelled pixels binned by
    label and logit (2, bins): the ceil((n + 1) level)-th smallest score; 1 when that rank exceeds n."""
    p = D.sigmoid(U.FINE.centres)
    scores = np.concatenate([p, 1.0 - p])
    weights = np.concatenate([hist[0], hist[1]]).astype(np.float64)
    order = np.argsort(scores, kind="stable")
    cum = np.cumsum(weights[order])
    n = float(cum[-1])
    rank = np.ceil((n + 1.0) * level - 1e-9)
    if n <= 0 or rank > n:
        return 1.0
    return float(scores[order][int(np.searchsorted(cum, rank, side="left"))])


def bernoulli_interval(sp: float, spq: float, total: float, level: float) -> tuple[float, float]:
    half = float(st.norm.ppf(0.5 + level / 2.0)) * float(np.sqrt(max(spq, 0.0)))
    return max(sp - half, 0.0), min(sp + half, total)


def ensemble_interval(members: np.ndarray, total: float, level: float) -> tuple[float, float]:
    """mean +- t sd sqrt(1 + 1 / V) over the V member areas; (nan, nan) with fewer than two members."""
    m = np.asarray(members, np.float64)
    if m.size < 2:
        return float("nan"), float("nan")
    half = float(st.t.ppf(0.5 + level / 2.0, m.size - 1)) * float(m.std(ddof=1)) * float(np.sqrt(1.0 + 1.0 / m.size))
    return max(float(m.mean()) - half, 0.0), min(float(m.mean()) + half, total)


def pixel_interval(total_hist: np.ndarray, q: float) -> tuple[float, float]:
    """(pixels whose conformal set is {hazard}, pixels whose set contains hazard) for an event's labelled pixels by
    logit bin and the pixel quantile q."""
    p = D.sigmoid(U.FINE.centres)
    has = (1.0 - p) <= q
    return float(total_hist[has & ~(p <= q)].sum()), float(total_hist[has].sum())


def summary(rows: Sequence[Mapping], kinds: Sequence[str], level: float, where=lambda x: True) -> dict:
    """{kind: coverage (Wilson), median relative width, events} of interval rows at one level."""
    out = {}
    for kind in kinds:
        sel = [x for x in rows if x["kind"] == kind and abs(x["level"] - level) < 1e-9 and np.isfinite(x["lo"]) and where(x)]
        if sel:
            out[kind] = {**U.coverage([x["covered"] for x in sel]), "width": U.median([x["rel_width"] for x in sel])}
    return out


def run(r: R12, out: Path) -> dict:
    s = r.stage_settings("naive", DEFAULTS)
    level = float(r.setting("units", {}).get("level", 0.9))
    levels = levels_of(r, s)
    px_km2 = (r.pixel_m / 1000.0) ** 2

    def work(scope) -> dict:
        store = E.store_of(r, scope)
        cal = CB.Calib.load(r.stage_dir(scope.calib))
        un = U.Units.build(r, scope, store, cal, out / "units" / scope.name, stage="naive")
        k = store.k
        pooled = {f: np.zeros((2, U.FINE.n)) for f in range(k)}        # pixels of the training events of fold f
        members: dict[int, list] = {f: [] for f in range(k)}
        target, unlabelled, rows = {}, 0, []
        for name in progress(store.names(), desc=f"naive ({scope.name}): pixel statistics", unit="event"):
            eu = un.load(name)
            ev = eu.event
            t = eu.target()
            if t.pixels <= 0:                                          # an event without a labelled pixel has no area
                unlabelled += 1
                continue
            target[name] = (t.total.sum(0), float(t.sp.sum()), float(t.spq.sum()), t.pixels, t.true, t.sp_views.sum(0))
            for g in range(k):
                if ev.fold >= 0 and g != ev.fold:
                    pooled[g] += eu.training(g).hist.sum(0)
                    members[g].append(name)
        if unlabelled:
            log.warning(f"naive ({scope.name}): {unlabelled} events without a labelled pixel are left out")
        for f in range(k):
            tested = [n for n in store.names(corpus=True, fold=f) if n in target]
            U.assert_cross_fitted(store, members[f], f, tested)
            reference = [n for n in store.names(corpus=False) if n in target] if f == 0 else []
            for lv in levels:
                q = pixel_quantile(pooled[f], lv)
                for name in tested + reference:
                    ev = store.events[name]
                    hist, sp, spq, total, true, views = target[name]
                    got = {"bernoulli": bernoulli_interval(sp, spq, total, lv),
                           "ensemble": ensemble_interval(views, total, lv), "pixel": pixel_interval(hist, q)}
                    for kind, (lo, hi) in got.items():
                        ok = np.isfinite(lo) and np.isfinite(hi)
                        rows.append({"hazard": scope.name, "event": name, "set": "corpus" if ev.fold >= 0 else "reference",
                                     "fold": ev.fold, "source": ev.source, "kind": kind, "level": lv,
                                     "lo": lo, "hi": hi, "pred": sp, "true": true, "pixels": total,
                                     "covered": bool(U.covers(lo, hi, true)) if ok else False,
                                     "rel_width": float(U.relative_width(lo, hi, sp)) if ok else float("nan"),
                                     "lo_km2": lo * px_km2, "hi_km2": hi * px_km2, "pred_km2": sp * px_km2,
                                     "true_km2": true * px_km2})
        info = {"events": sum(1 for n in store.names(corpus=True) if n in target), "unlabelled_events": unlabelled,
                "corpus": summary(rows, KINDS, level, lambda x: x["set"] == "corpus"),
                "reference": summary(rows, KINDS, level, lambda x: x["set"] == "reference"),
                "pixel_quantile": {str(f): pixel_quantile(pooled[f], level) for f in range(k)}}
        table = [{"interval": kind, "set": which, "events": v["n"], "coverage": v["coverage"],
                  "95 % interval": f"[{v['lo']:.2f}, {v['hi']:.2f}]", "median relative width": v["width"]}
                 for which in ("corpus", "reference") for kind, v in info[which].items()]
        log_table(f"naive ({scope.name}): pixel-level intervals for the hazard area of held-out events at the nominal "
                  f"level {level:.0%} (coverage with its Wilson interval; width relative to the predicted area)", table,
                  max_width=60)
        return {"rows": rows, "info": info}

    def write(done: Mapping[str, dict]) -> None:
        rows = [x for m in done.values() for x in m["rows"]]
        write_csv(out / "intervals.csv", rows)
        curve = []
        for name, m in done.items():
            for lv in levels:
                for kind, v in summary([x for x in m["rows"] if x["set"] == "corpus"], KINDS, lv).items():
                    curve.append({"hazard": name, "kind": kind, "series": f"{kind} ({name})", "level": lv,
                                  "coverage": v["coverage"], "lo": v["lo"], "hi": v["hi"], "events": v["n"],
                                  "median_rel_width": v["width"]})
        write_csv(out / "coverage.csv", curve)
        PA.curves(curve, out / "coverage_by_level", x="level", y="coverage", series="series",
                  xlabel="nominal level", ylabel="share of held-out events covered", diagonal=True, ylim=(0, 1.02),
                  title="Pixel-level intervals for the hazard area")
        at = [x for x in rows if abs(x["level"] - level) < 1e-9 and x["set"] == "corpus" and np.isfinite(x["rel_width"])]
        PA.ecdf({f"{kind} ({name})": [max(x["rel_width"], 1e-6) for x in at if x["kind"] == kind and x["hazard"] == name]
                 for name in done for kind in KINDS}, out / "widths", logx=True,
                xlabel=f"width of the {level:.0%} interval / predicted area (zero drawn at 1e-6)",
                title="Pixel-level intervals: widths")

    done, failed, missing = U.over_hazards(r, "naive", work, write)
    hazards = {n: m["info"] for n, m in done.items()}
    why = "; ".join(f"{name}, {h['events']} events: " + ", ".join(
        f"{kind} covers {v['coverage']:.0%} (width {v['width']:.3f})" for kind, v in h["corpus"].items())
                    for name, h in hazards.items())
    why += "".join(f"; {k} FAILED and is left out: {v}" for k, v in failed.items())
    return {"verdict": r.reported(), "why": f"pixel-level intervals at nominal {level:.0%}: {why}", "level": level,
            "levels": levels, "hazards": hazards, "not_ready": missing, "failed": failed,
            "stamp": str([(n, h["events"], {k: round(v["coverage"], 4) for k, v in h["corpus"].items()})
                          for n, h in hazards.items()]) + str(sorted(failed))}
