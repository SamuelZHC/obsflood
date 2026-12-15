"""Stage `levels` (gate R5, reported; docs/dev/R13_SPEC.md section 5): two-sided intervals for the hazard area of
units of a fixed size, calibrated separately for every size.

Units. Groups of 1, 4 and 16 neighbouring chips (`units.unit_groups` through `budget.unit_index`: compact groups by
recursive bisection, full groups only, so an event with fewer chips than a size has no unit of it) and the whole
event. A unit without a labelled pixel has no area to certify; it is left out on both sides and counted.

Score of a unit: s = log((a + 1) / (p + 1)), a the hazard pixels in its labels, p the sum of its calibrated
probabilities (`units.log_score`).

Calibration, per outer fold f and per size. The calibration events are the corpus events of the other folds read
through their training reading for f; the tested events are those of f through their target reading
(`units.assert_cross_fitted`). The units of the size of all calibration events are pooled, and the bounds on the
score are the pooled empirical quantiles at the conformal ranks of the number m of calibration EVENTS that have a
unit of the size (the pooling rule of the contract's section 3):

    lower   the floor(q_lo x n)-th smallest of the n pooled scores,  q_lo = floor((m + 1) (1 - level) / 2) / m
    upper   the ceil(q_hi x n)-th smallest,                          q_hi = ceil((m + 1) (1 + level) / 2) / m

(-inf / +inf when the rank of the events falls outside 1..m: too few calibration events for the level; such units
are counted as `unbounded`, their interval reaches 0 or the unit's labelled pixels and covers by construction).
For the whole event n = m and this is exactly the two-sided interval of round 12 with a start of one pixel. A
tested unit gets [(p + 1) e^lower - 1, (p + 1) e^upper - 1] clipped to [0, its labelled pixels].

What this can and cannot claim. With one unit per event the interval has the split-conformal guarantee over events.
With several units per event it has none in finite samples: the units of an event are dependent, and an event with
many chips contributes many scores to the pooled quantile and many units to the pooled coverage, so both are
dominated by the large events. The stage therefore reports the share of UNITS covered and the mean over EVENTS of
the share of their units covered, each with a bootstrap interval over linked groups, and makes no gate of them.

Units without hazard in their labels are kept on both sides (dropping them would select on the outcome); their
share is reported, and the coverage is given for all units, for those with hazard and for those without.

Reported per size: units, events, the two coverages, the median relative width (upper - lower) / (p + 1), the share
of units without hazard, the units left out. Primary scopes only. The nominal level is `r12.units.level`.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..console import get_logger, log_table, progress
from ..io import write_csv
from . import budget as BG
from . import events as E
from . import methods as M
from . import plots_area as PA
from . import units as U
from .core import DataProblem, MissingInput, R12, rng_for
from .extent import boot_mean

log = get_logger("r12")
DEFAULTS = {"unit_sizes": [1, 4, 16]}      # chips per unit; the whole event is always added
QUICK: dict = {}
SYNTHETIC: dict = {}
EVENT = BG.EVENT


# ------------------------------------------------------------------------------------------- pieces
def unit_stats(rd: U.Reading, groups: Mapping) -> dict:
    """{unit label: {'true', 'pred', 'pixels', 'score'}} of the labelled units of one reading; `groups` is
    `budget.unit_index` of the event. Units without a labelled pixel are dropped and counted under 'unlabelled'."""
    out = {}
    for label, idx in groups.items():
        pixels = rd.n[idx].sum(1)
        keep = pixels > 0
        true, pred = rd.n1[idx].sum(1)[keep], rd.sp[idx].sum(1)[keep]
        out[label] = {"true": true, "pred": pred, "pixels": pixels[keep], "score": U.log_score(true, pred),
                      "unit": np.flatnonzero(keep), "unlabelled": int((~keep).sum())}
    return out


def pooled_bounds(scores: Sequence[np.ndarray], level: float) -> tuple[float, float, int, int]:
    """(lower, upper, events, units): bounds on the unit score from the scores of the calibration events (one array
    per event; events without a unit do not count), pooled, at the conformal ranks of the number of events (module
    docstring). (-inf, +inf) for a rank outside 1..events and without any event."""
    parts = [np.asarray(x, np.float64).ravel() for x in scores]
    parts = [x for x in parts if x.size]
    m = len(parts)
    if m == 0:
        return float("-inf"), float("inf"), 0, 0
    pool = np.sort(np.concatenate(parts))
    if not np.isfinite(pool).all():
        raise ValueError("unit scores must be finite")
    n = pool.size
    lo_rank, hi_rank = M.tail_ranks(m, level)
    lower = float(pool[max(math.floor(lo_rank / m * n + 1e-9), 1) - 1]) if lo_rank >= 1 else float("-inf")
    upper = float(pool[min(math.ceil(hi_rank / m * n - 1e-9), n) - 1]) if hi_rank <= m else float("inf")
    return lower, upper, m, n


def apply_bounds(stats: Mapping, lower: float, upper: float) -> dict:
    """The intervals of the units of one tested reading and size: {'lo', 'hi', 'covered', 'rel_width'} arrays."""
    lo, hi = U.log_interval(stats["pred"], lower, upper, stats["pixels"])
    return {"lo": lo, "hi": hi, "covered": U.covers(lo, hi, stats["true"]),
            "rel_width": U.relative_width(lo, hi, stats["pred"])}


def summarise(rows: Sequence[Mapping], rng_of, n_boot: int) -> dict:
    """The numbers of one size from its unit rows ({'event', 'group', 'true', 'covered', 'rel_width', 'unbounded'}):
    units, events, the share of units covered and the mean over events of the share of their units covered (both
    with a bootstrap interval over linked groups), the coverage of the units with and without hazard, the median
    relative width and the share of units without hazard. Every number is nan for a size without units."""
    nan = float("nan")
    cov = np.array([x["covered"] for x in rows], np.float64)
    width = np.array([x["rel_width"] for x in rows], np.float64)
    empty = np.array([x["true"] <= 0 for x in rows], bool)
    groups = [x["group"] for x in rows]
    per_event: dict = {}
    for x in rows:
        per_event.setdefault(x["event"], [x["group"], []])[1].append(float(x["covered"]))
    units = boot_mean(cov, groups, rng_of("units"), n_boot)
    events = boot_mean([float(np.mean(v)) for _, v in per_event.values()], [g for g, _ in per_event.values()],
                       rng_of("events"), n_boot)
    mean = lambda v: float(v.mean()) if v.size else nan
    return {"units": len(rows), "events": len(per_event), "coverage": units["estimate"], "lo": units["lo"],
            "hi": units["hi"], "event_coverage": events["estimate"], "event_lo": events["lo"], "event_hi": events["hi"],
            "coverage_with_hazard": mean(cov[~empty]), "coverage_without_hazard": mean(cov[empty]),
            "width": float(np.median(width)) if width.size else nan,
            "without_hazard": mean(empty.astype(np.float64)),
            "unbounded": int(sum(bool(x["unbounded"]) for x in rows))}


def unit_label(label) -> str:
    return "whole event" if label == EVENT else "1 chip" if int(label) == 1 else f"{int(label)} chips"


# ------------------------------------------------------------------------------------------- one hazard
def run_scope(r: R12, scope, sizes: Sequence[int], level: float) -> dict:
    store = E.store_of(r, scope)
    un = U.Units.open(r, scope, store, r.stage_dir("tables") / "units" / scope.name)
    loaded, groups, unlabelled_events = {}, {}, 0
    for name in progress(store.names(corpus=True), desc=f"levels ({scope.name}): reading the chip summaries",
                         unit="event"):
        eu = un.load(name)
        if eu.target().pixels <= 0:
            unlabelled_events += 1
            continue
        loaded[name] = eu
        groups[name] = BG.unit_index(eu.event, len(eu.event.chips), sizes)
    corpus = list(loaded)
    if not corpus:
        raise DataProblem(f"levels ({scope.name}): no corpus event with a labelled pixel")
    labels = list(sizes) + [EVENT]
    rows = {lab: [] for lab in labels}
    left = {lab: {"unlabelled": 0, "events_without_a_unit": 0} for lab in labels}
    fits = []
    for f in range(store.k):
        train = [n for n in corpus if store.events[n].fold != f]
        tested = [n for n in corpus if store.events[n].fold == f]
        if not tested:
            continue
        U.assert_cross_fitted(store, train, f, tested)
        cal = [unit_stats(loaded[n].training(f), groups[n]) for n in train]
        own = {n: unit_stats(loaded[n].target(), groups[n]) for n in tested}
        for lab in labels:
            lower, upper, m, n_cal = pooled_bounds([st[lab]["score"] for st in cal if lab in st], level)
            fits.append({"hazard": scope.name, "fold": f, "unit": unit_label(lab), "calibration events": m,
                         "calibration units": n_cal, "lower": lower, "upper": upper})
            for name in tested:
                st = own[name].get(lab)
                if st is None:
                    left[lab]["events_without_a_unit"] += 1
                    continue
                left[lab]["unlabelled"] += st["unlabelled"]
                res = apply_bounds(st, lower, upper)
                ev = store.events[name]
                unbounded = not (np.isfinite(lower) and np.isfinite(upper))
                rows[lab] += [{"hazard": scope.name, "unit_size": unit_label(lab), "event": name, "fold": f,
                               "group": ev.group, "unit": int(u), "pixels": float(st["pixels"][i]),
                               "true": float(st["true"][i]), "pred": float(st["pred"][i]), "lo": float(res["lo"][i]),
                               "hi": float(res["hi"][i]), "covered": bool(res["covered"][i]),
                               "rel_width": float(res["rel_width"][i]), "unbounded": unbounded}
                              for i, u in enumerate(st["unit"])]
    median_chips = float(np.median([len(loaded[n].event.chips) for n in corpus]))
    summary = []
    for lab in labels:
        m = summarise(rows[lab], lambda what, lab=lab: rng_for(r.seed, "levels", "bootstrap", scope.name, lab, what),
                      r.n_boot)
        summary.append({"hazard": scope.name, "unit": unit_label(lab),
                        "chips": median_chips if lab == EVENT else float(lab), "units": m["units"],
                        "events": m["events"], "coverage of units": m["coverage"], "lo": m["lo"], "hi": m["hi"],
                        "coverage, mean over events": m["event_coverage"], "event lo": m["event_lo"],
                        "event hi": m["event_hi"], "median relative width": m["width"],
                        "share of units without hazard": m["without_hazard"],
                        "coverage, units with hazard": m["coverage_with_hazard"],
                        "coverage, units without hazard": m["coverage_without_hazard"], "unbounded": m["unbounded"],
                        "left out: no labelled pixel": left[lab]["unlabelled"],
                        "tested events without a unit of the size": left[lab]["events_without_a_unit"]})
    return {"rows": [x for lab in labels for x in rows[lab]], "summary": summary, "fits": fits, "label": scope.label,
            "events": len(corpus), "unlabelled_events": unlabelled_events, "median_chips": median_chips}


def run(r: R12, out: Path) -> dict:
    s = r.stage_settings("levels", DEFAULTS)
    level = float(r.setting("units", {}).get("level", 0.9))
    sizes = sorted({int(m) for m in s["unit_sizes"]})
    if not sizes or sizes[0] < 1:
        raise ValueError(f"r12.levels.unit_sizes must be positive integers, got {s['unit_sizes']}")
    if not (r.stage_dir("tables") / r.scopes()[0].name / "table.json").is_file():
        raise MissingInput("the stage tables holds no event table of the primary flood scope: run it first")

    def work(scope) -> dict:
        m = run_scope(r, scope, sizes, level)
        log_table(f"levels ({scope.name}): intervals at the nominal level {level:.0%} by size of the unit "
                  f"({m['events']} corpus events with a labelled pixel, median {m['median_chips']:g} chips; 95 % "
                  "bootstrap intervals over linked groups; a size without a full group has n = 0)",
                  [{k: v for k, v in x.items() if k not in ("hazard", "chips")} for x in m["summary"]], max_width=24)
        return m

    def write(done: Mapping[str, dict]) -> None:
        every = lambda key: [x for m in done.values() for x in m[key]]
        write_csv(out / "units.csv", every("rows"))
        write_csv(out / "summary.csv", every("summary"))
        write_csv(out / "bounds.csv", every("fits"))
        pts = [{"series": f"{m['label']}: {'whole event' if x['unit'] == 'whole event' else 'units'}",
                "chips": x["chips"], "unit": x["unit"], "units": x["units"], "coverage": x["coverage of units"],
                "lo": x["lo"], "hi": x["hi"], "event_coverage": x["coverage, mean over events"],
                "width": x["median relative width"]} for m in done.values() for x in m["summary"] if x["units"] > 0]
        PA.curves(pts, out / "coverage_by_size", x="chips", y="coverage", series="series", lo="lo", hi="hi", logx=True,
                  xlabel="chips in the unit (whole event: at its median size)", ylabel="share of units covered",
                  hlines={"nominal": level}, ylim=(0, 1.02), title="Coverage against unit size")
        PA.curves([x for x in pts if np.isfinite(x["width"]) and x["width"] > 0], out / "width_by_size", x="chips",
                  y="width", series="series", logx=True, logy=True,
                  xlabel="chips in the unit (whole event: at its median size)",
                  ylabel="median width / predicted area", title="Width against unit size")

    done, failed, missing = U.over_hazards(r, "levels", work, write)
    hazards = {n: {x["unit"]: {"units": x["units"], "events": x["events"], "coverage": x["coverage of units"],
                               "event_coverage": x["coverage, mean over events"], "width": x["median relative width"],
                               "without_hazard": x["share of units without hazard"], "unbounded": x["unbounded"]}
                   for x in m["summary"]}
               for n, m in done.items()}
    part = lambda u, v: (f"{u}: n = 0" if v["units"] == 0 else
                         f"{u}: {v['units']} units of {v['events']} events, coverage {v['coverage']:.1%} of units "
                         f"({v['event_coverage']:.1%} as the mean over events), median width {v['width']:.2f}, "
                         f"{v['without_hazard']:.0%} without hazard"
                         + (f", {v['unbounded']} unbounded (too few calibration events for the level)"
                            if v["unbounded"] else ""))
    why = "; ".join(f"{n}: " + ", ".join(part(u, v) for u, v in h.items()) for n, h in hazards.items())
    why += (f" (nominal level {level:.0%}; units of an event are dependent and pooled without weights: no "
            "finite-sample guarantee below the event)")
    if failed or missing:
        why += f"; not reported on {list(missing) + sorted(failed)}"
    verdict = r.reported()
    log_table("levels: gate", [{"gate": "R5", "verdict": verdict, "why": why}], max_width=200)
    return {"verdict": verdict, "why": why, "checks": {"R5": {"verdict": verdict, "why": why}}, "level": level,
            "unit_sizes": sizes, "hazards": hazards, "not_ready": missing, "failed": failed,
            "stamp": str([(n, u, v["units"], None if v["units"] == 0 else round(v["coverage"], 5),
                           None if v["units"] == 0 else round(v["width"], 5))
                          for n, h in hazards.items() for u, v in h.items()]) + str(sorted(failed))}
