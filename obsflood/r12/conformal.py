"""Stage `conformal` (gates B2 and B1): split-conformal intervals for the hazard area with the event as the unit.

Score of an event: s = log(A + eps) - log(P + eps), with A the hazard area in its labels, P the sum of the
calibrated probabilities and eps one pixel (so an event without hazard in its labels has a finite score; such events
are kept, counted and reported apart). For outer fold f the calibration set is the training events of f read
through their inner views for f (`units.EventUnits.training`, i.e. `Calib.training(ev, f)`), and the quantile is
applied to the events of fold f read through their outer views (`Calib.target`). A run-time check refuses a
calibration set that holds an event, or a linked group, of the fold it is applied to.

The gate interval is two-sided and symmetric on the log scale: q is the ceil((n + 1) level)-th smallest |s| of the
calibration events and the interval is [(P + eps) exp(-q) - eps, (P + eps) exp(q) - eps], clipped to [0, scored
area]. Reported next to it: the two-tailed variant (separate conformal quantiles of the signed score, (1 - level) / 2
in each tail), coverage with its Wilson interval, the median relative width ((upper - lower) / (P + eps)), coverage
by label source and by tercile of the labelled hazard share, coverage on a grid of nominal levels, and the reference
events (read with the fold-0 model, calibrated with fold 0's quantile; listed apart, not part of the gate).

Stress tests (reported): leave one label source out (calibration without the source, test on the events of that
source in the held-out fold); calibration restricted to the folds earlier in the fold order than the test fold.

Re-foldings. The fold models cannot be retrained here, so the cross-fitted design itself cannot be redrawn. What is
re-randomised is which events calibrate and which are tested: every corpus event keeps the score of its outer view
(a model and calibration numbers that never saw it), the linked groups are redrawn into k random folds `refolds`
times, and each fold is calibrated on the scores of the others. What is not re-randomised: the base models, the
cuts and the temperatures; and the calibration scores then come from outer views (models trained on k - 1 folds)
instead of the inner views the contract prescribes, with models of other folds having seen the tested event during
training. The spread of the coverage over the re-foldings is therefore a description of how much the gate number
depends on the split, not a second gate.

Gate B2 (as written): coverage within 5 points of the nominal level (85 to 95 % at 90 %) on floods and on burned
area; undetermined when burned area is not ready and floods are in the band, or with fewer events than the inclusion
minimum. An interval that covers by being as wide as the scored area cannot pass: it over-covers.

Gate B1 (as written), judged here because it needs the width of B2: for each pixel-level interval of the stage
`naive`, far = coverage further than 10 points from the nominal level, wide = median relative width at least 1.5
times that of the event-level interval. Premise holds (pass) when every pixel-level interval is far or wide; refuted
(fail) when one of them covers within 5 points of the level with a median width at most 1.1 times that of B2;
otherwise undetermined. The contract does not say on which hazard; the rule is applied to each ready hazard and the
verdict is fail when any hazard refutes, pass when every hazard holds, undetermined otherwise.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..console import get_logger, log_table, progress
from ..io import read_csv, read_json, write_csv
from . import events as E
from . import plots_area as PA
from . import units as U
from .core import DataProblem, MissingInput, R12, rng_for

log = get_logger("r12")
DEFAULTS = {"levels": [0.5, 0.6, 0.7, 0.8, 0.9, 0.95], "refolds": 500}
QUICK: dict = {}
SYNTHETIC = {"refolds": 200}


def area_interval(pred: float, total: float, scores: Sequence[float], level: float, kind: str = "symmetric") -> tuple:
    """(lower, upper, quantile(s)) of the hazard area (pixels) of an event with prediction `pred` from calibration
    log scores: 'symmetric' uses the quantile of |score|, 'two-tailed' the two tail quantiles of the signed score."""
    if kind == "symmetric":
        q = U.conformal_quantile(np.abs(scores), level)
        lo, hi = U.log_interval(pred, -q, q, total)
        return float(lo), float(hi), q
    q_lo, q_hi = U.two_tailed_quantiles(scores, level)
    lo, hi = U.log_interval(pred, q_lo, q_hi, total)
    return float(lo), float(hi), (q_lo, q_hi)


def judge_premise(pixel: Mapping[str, Mapping], event_width: float, level: float) -> tuple:
    """Gate B1 for one hazard: (True holds / False refuted / None undetermined, reason). `pixel`: {interval:
    {'coverage', 'width'}} of the pixel-level intervals; `event_width`: median relative width of B2."""
    if not pixel or not np.isfinite(event_width) or event_width <= 0:
        return None, "no pixel-level interval or no finite event-level width to compare with"
    far = {k: abs(v["coverage"] - level) > 0.10 + 1e-9 for k, v in pixel.items()}
    wide = {k: v["width"] >= 1.5 * event_width for k, v in pixel.items()}
    refuting = [k for k, v in pixel.items() if U.in_band(v["coverage"], level) and v["width"] <= 1.1 * event_width]
    text = ", ".join(f"{k}: coverage {v['coverage']:.0%}, width {v['width'] / event_width:.2f} x B2"
                     for k, v in pixel.items())
    if refuting:
        return False, f"{', '.join(refuting)} is calibrated and no wider than the event-level interval ({text})"
    if all(far[k] or wide[k] for k in pixel):
        return True, f"every pixel-level interval is off by more than 10 points or at least 1.5 x wider ({text})"
    return None, f"neither rule applies ({text})"


def refold_coverage(scores: Mapping[str, float], groups: Mapping[str, str], k: int, level: float, draws: int,
                    rng: np.random.Generator) -> np.ndarray:
    """Coverage of the symmetric interval over `draws` random re-foldings of the linked groups into k folds: each
    fold is calibrated on the scores of the other folds (see the module docstring for what this does and does not
    re-randomise)."""
    names = sorted(scores)
    s = np.abs(np.array([scores[n] for n in names]))
    labels = sorted({groups[n] for n in names})
    gid = np.array([labels.index(groups[n]) for n in names])
    out = np.zeros(draws)
    for d in range(draws):
        fold = (rng.permutation(len(labels)) % k)[gid]
        hit = 0
        for f in range(k):
            q = U.conformal_quantile(s[fold != f], level)
            hit += int((s[fold == f] <= q + 1e-12).sum())
        out[d] = hit / len(names)
    return out


def event_scores(store, un, desc: str = "") -> tuple[dict, dict, list]:
    """(target, train, unlabelled) of the events of a store from their chip summaries: target[name] = (predicted
    pixels, hazard pixels, scored pixels) of the outer view; train[(name, g)] = the log score of the event read as a
    training event of fold g. An event without a single labelled pixel has no area to predict: it is left out of
    both and its name returned in `unlabelled`."""
    target, train, unlabelled = {}, {}, []
    for name in progress(store.names(), desc=desc, unit="event"):
        eu = un.load(name)
        t = eu.target()
        if t.pixels <= 0:
            unlabelled.append(name)
            continue
        target[name] = (t.pred, t.true, t.pixels)
        for g in range(store.k):
            if eu.event.fold >= 0 and g != eu.event.fold:
                tr = eu.training(g)
                train[(name, g)] = float(U.log_score(tr.true, tr.pred))
    return target, train, unlabelled


def hazard_free(store, names: Sequence[str], target: Mapping, fold: int, role: str) -> dict:
    """How many of the given events of a fold's calibration or test set have no hazard in their labels: their score
    is log(eps) - log(prediction + eps), usually the largest of the set, so a quantile calibrated with many of them
    describes them rather than the events with hazard."""
    zero = sum(1 for n in names if target[n][1] <= 0)
    return {"fold": fold, "set": role, "events": len(names), "without_hazard": zero,
            "share": zero / len(names) if names else float("nan")}


def _scope(r: R12, scope, s: Mapping, level: float, levels: Sequence[float], out: Path) -> dict:
    store = E.store_of(r, scope)
    un = U.Units.open(r, scope, store, r.stage_dir("naive") / "units" / scope.name)
    k, px_km2 = store.k, (r.pixel_m / 1000.0) ** 2
    target, train, unlabelled = event_scores(store, un, f"conformal ({scope.name}): event scores")
    if unlabelled:
        log.warning(f"conformal ({scope.name}): {len(unlabelled)} events without a labelled pixel are left out")
    corpus = [n for n in store.names(corpus=True) if n in target]
    rows, curve_rows, stress, zero_rows = [], [], [], []
    for f in range(k):
        cal_names = [n for n in corpus if store.events[n].fold != f]
        tested = [n for n in corpus if store.events[n].fold == f]
        U.assert_cross_fitted(store, cal_names, f, tested)
        cal_scores = np.array([train[(n, f)] for n in cal_names])
        zero_rows += [hazard_free(store, cal_names, target, f, "calibration"), hazard_free(store, tested, target, f, "test")]
        if zero_rows[-2]["share"] > 0.05:
            log.warning(f"conformal ({scope.name}), fold {f}: {zero_rows[-2]['without_hazard']} of {len(cal_names)} "
                        f"calibration events ({zero_rows[-2]['share']:.0%}) have no hazard in their labels; above 5 % "
                        "the conformal quantile is driven by them")
        for name in tested + ([n for n in store.names(corpus=False) if n in target] if f == 0 else []):
            ev = store.events[name]
            pred, true, total = target[name]
            for lv in levels:
                for kind in ("symmetric", "two-tailed"):
                    lo, hi, q = area_interval(pred, total, cal_scores, lv, kind)
                    rows.append({"hazard": scope.name, "event": name, "set": "corpus" if ev.fold >= 0 else "reference",
                                 "fold": ev.fold, "source": ev.source, "kind": kind, "level": lv,
                                 "calibration_events": len(cal_names), "lo": lo, "hi": hi, "pred": pred, "true": true,
                                 "pixels": total, "score": float(U.log_score(true, pred)),
                                 "covered": bool(U.covers(lo, hi, true)), "rel_width": float(U.relative_width(lo, hi, pred)),
                                 "unbounded": bool(not np.all(np.isfinite(q))), "hazard_share": true / max(total, 1.0),
                                 "lo_km2": lo * px_km2, "hi_km2": hi * px_km2, "pred_km2": pred * px_km2,
                                 "true_km2": true * px_km2})
        # stress tests of the contract
        for src in sorted({store.events[n].source for n in corpus}):
            cal_src = [n for n in cal_names if store.events[n].source != src]
            test_src = [n for n in tested if store.events[n].source == src]
            if cal_src and test_src:
                U.assert_cross_fitted(store, cal_src, f, test_src)
                for name in test_src:
                    pred, true, total = target[name]
                    lo, hi, q = area_interval(pred, total, [train[(n, f)] for n in cal_src], level)
                    stress.append({"test": "leave one source out", "group": src, "fold": f, "event": name,
                                   "calibration_events": len(cal_src), "covered": bool(U.covers(lo, hi, true)),
                                   "rel_width": float(U.relative_width(lo, hi, pred)), "unbounded": not np.isfinite(q)})
        earlier = [n for n in cal_names if store.events[n].fold < f]
        if earlier:
            U.assert_cross_fitted(store, earlier, f, tested)
            for name in tested:
                pred, true, total = target[name]
                lo, hi, q = area_interval(pred, total, [train[(n, f)] for n in earlier], level)
                stress.append({"test": "earlier folds only", "group": f"fold {f}", "fold": f, "event": name,
                               "calibration_events": len(earlier), "covered": bool(U.covers(lo, hi, true)),
                               "rel_width": float(U.relative_width(lo, hi, pred)), "unbounded": not np.isfinite(q)})
    at = lambda kind, which="corpus", lv=level: [x for x in rows if x["kind"] == kind and x["set"] == which
                                                 and abs(x["level"] - lv) < 1e-9]
    gate = at("symmetric")
    if not gate:
        raise DataProblem(f"{scope.name}: no held-out corpus event")
    cov = {**U.coverage([x["covered"] for x in gate]), "width": U.median([x["rel_width"] for x in gate])}
    with_hazard = [x for x in gate if x["true"] > 0]
    without = [x for x in gate if x["true"] <= 0]
    table = [{"interval": "event-level, symmetric (gate B2)", "group": "all held-out events", **_cells(gate)},
             {"interval": "event-level, symmetric (not the gate)", "group": "held-out events with hazard in the labels",
              **_cells(with_hazard)},
             {"interval": "event-level, symmetric (not the gate)", "group": "held-out events without hazard in the labels",
              **_cells(without)},
             {"interval": "event-level, two-tailed", "group": "all held-out events", **_cells(at("two-tailed"))}]
    for src in sorted({x["source"] for x in gate}):
        table.append({"interval": "event-level, symmetric", "group": f"source {src}",
                      **_cells([x for x in gate if x["source"] == src])})
    shares = np.array([x["hazard_share"] for x in gate])
    cuts = np.quantile(shares, [1 / 3, 2 / 3])
    for i, label in enumerate(("lowest", "middle", "highest")):
        part = [x for x in gate if np.searchsorted(cuts, x["hazard_share"], side="right") == i]
        table.append({"interval": "event-level, symmetric", "group": f"hazard share, {label} tercile", **_cells(part)})
    if at("symmetric", "reference"):
        table.append({"interval": "event-level, symmetric", "group": "reference events (fold-0 model; not in the gate)",
                      **_cells(at("symmetric", "reference"))})
    for test in ("leave one source out", "earlier folds only"):
        for group in sorted({x["group"] for x in stress if x["test"] == test}):
            table.append({"interval": f"stress: {test}", "group": group,
                          **_cells([x for x in stress if x["test"] == test and x["group"] == group])})
        part = [x for x in stress if x["test"] == test]
        if part:
            table.append({"interval": f"stress: {test}", "group": "all", **_cells(part)})
    for x in table:
        x["hazard"] = scope.name
    cal_zero = sum(x["without_hazard"] for x in zero_rows if x["set"] == "calibration")
    cal_all = sum(x["events"] for x in zero_rows if x["set"] == "calibration")
    log_table(f"conformal ({scope.name}): events without hazard in their labels (score log(eps) - log(prediction + "
              "eps), eps one pixel), per fold", zero_rows)
    log_table(f"conformal ({scope.name}): event-level intervals at the nominal level {level:.0%}; "
              f"{len(without)} of {len(gate)} held-out events have no hazard in their labels (eps = one pixel)",
              [{k: v for k, v in x.items() if k != "hazard"} for x in table], max_width=60)
    for lv in levels:
        for kind in ("symmetric", "two-tailed"):
            part = at(kind, "corpus", lv)
            c = U.coverage([x["covered"] for x in part])
            curve_rows.append({"hazard": scope.name, "kind": f"event-level, {kind}",
                               "series": f"event-level, {kind} ({scope.name})", "level": lv, "coverage": c["coverage"],
                               "lo": c["lo"], "hi": c["hi"], "events": c["n"],
                               "median_rel_width": U.median([x["rel_width"] for x in part])})
    draws = refold_coverage({n: float(U.log_score(target[n][1], target[n][0])) for n in corpus},
                            {n: store.events[n].group for n in corpus}, k, level, int(s["refolds"]),
                            rng_for(r.seed, "conformal", "refold", scope.name))
    refold = {"draws": int(draws.size), "mean": float(draws.mean()), "sd": float(draws.std(ddof=1)) if draws.size > 1 else 0.0,
              "q05": float(np.quantile(draws, 0.05)), "median": float(np.median(draws)),
              "q95": float(np.quantile(draws, 0.95)), "in_band": float(np.mean([U.in_band(d, level) for d in draws]))}
    log.info(f"conformal ({scope.name}): coverage over {refold['draws']} random re-foldings of the events (outer-view "
             f"scores; models and calibration numbers fixed): mean {refold['mean']:.3f}, sd {refold['sd']:.3f}, 5 % to "
             f"95 % range [{refold['q05']:.3f}, {refold['q95']:.3f}]; {refold['in_band']:.0%} of the re-foldings fall in "
             f"the band of the gate")
    PA.ecdf({scope.label: draws}, out / f"refold_{scope.name}", xlabel="coverage of a random re-folding of the events",
            unit="re-foldings", vlines={"nominal level": level, "cross-fitted design": cov["coverage"]},
            title=f"Coverage over re-foldings: {scope.label}")
    PA.area_intervals(gate, out / f"areas_{scope.name}", floor=0.5 * px_km2,
                      title=f"Event-level {level:.0%} intervals: {scope.label}")
    return {"rows": rows, "table": table, "curve": curve_rows, "stress": stress, "gate": cov, "refold": refold,
            "events": len(gate), "without_hazard": len(without), "unlabelled_events": len(unlabelled),
            "without_hazard_share": len(without) / len(gate), "zero_hazard": [{"hazard": scope.name, **x} for x in zero_rows],
            "calibration_without_hazard_share": cal_zero / cal_all if cal_all else float("nan"),
            "with_hazard": {**U.coverage([x["covered"] for x in with_hazard]),
                            "width": U.median([x["rel_width"] for x in with_hazard])},
            "unbounded": int(sum(x["unbounded"] for x in gate)),
            "two_tailed": {**U.coverage([x["covered"] for x in at("two-tailed")]),
                           "width": U.median([x["rel_width"] for x in at("two-tailed")]),
                           "unbounded": int(sum(x["unbounded"] for x in at("two-tailed")))}}


def _cells(part: Sequence[Mapping]) -> dict:
    c = U.coverage([x["covered"] for x in part])
    return {"events": c["n"], "coverage": c["coverage"], "95 % interval": f"[{c['lo']:.2f}, {c['hi']:.2f}]",
            "median relative width": U.median([x["rel_width"] for x in part]),
            "unbounded": int(sum(bool(x.get("unbounded")) for x in part))}


def run(r: R12, out: Path) -> dict:
    s = r.stage_settings("conformal", DEFAULTS)
    level = float(r.setting("units", {}).get("level", 0.9))
    levels = sorted({round(float(x), 4) for x in list(s["levels"]) + [level]})
    naive_dir = r.stage_dir("naive")
    if not (naive_dir / "result.json").is_file() or not (naive_dir / "coverage.csv").is_file():
        raise MissingInput("the stage naive has not written its intervals: run it first")
    naive = read_json(naive_dir / "result.json")
    pixel_curve = [{"hazard": x["hazard"], "kind": x["kind"], "series": x["series"], "level": float(x["level"]),
                    "coverage": float(x["coverage"]), "lo": float(x["lo"]), "hi": float(x["hi"]), "events": int(x["events"]),
                    "median_rel_width": float(x["median_rel_width"]) if x["median_rel_width"] else float("nan")}
                   for x in read_csv(naive_dir / "coverage.csv")]

    def write(done: Mapping[str, dict]) -> None:
        curve = [x for m in done.values() for x in m["curve"]]
        write_csv(out / "events.csv", [x for m in done.values() for x in m["rows"]])
        write_csv(out / "summary.csv", [x for m in done.values() for x in m["table"]])
        write_csv(out / "stress.csv", [{"hazard": n, **x} for n, m in done.items() for x in m["stress"]])
        write_csv(out / "without_hazard.csv", [x for m in done.values() for x in m["zero_hazard"]])
        write_csv(out / "coverage.csv", curve)
        both = [x for x in curve if "symmetric" in x["kind"]] + [x for x in pixel_curve if x["hazard"] in done]
        PA.curves(both, out / "coverage_by_level", x="level", y="coverage", series="series", xlabel="nominal level",
                  ylabel="share of held-out events covered", diagonal=True, ylim=(0, 1.02),
                  title="Coverage of every interval for the hazard area")
        PA.curves([x for x in both if np.isfinite(x["median_rel_width"]) and x["median_rel_width"] > 0],
                  out / "width_by_level", x="level", y="median_rel_width", series="series", logy=True,
                  xlabel="nominal level", ylabel="median width / predicted area", title="Width of every interval")

    done, failed, missing = U.over_hazards(r, "conformal", lambda scope: _scope(r, scope, s, level, levels, out), write)
    keep = ("gate", "refold", "events", "without_hazard", "without_hazard_share", "calibration_without_hazard_share",
            "with_hazard", "unlabelled_events", "unbounded", "two_tailed")
    hazards = {n: {k: m[k] for k in keep} for n, m in done.items()}

    # ---- the gates
    lo, hi = U.band(level)
    b2_parts = {n: U.in_band(h["gate"]["coverage"], level) for n, h in hazards.items()}
    b1_parts = {n: judge_premise((naive.get("hazards", {}).get(n, {}) or {}).get("corpus", {}), h["gate"]["width"], level)
                for n, h in hazards.items()}
    n_min = min(h["events"] for h in hazards.values())
    b2, note = U.gate_state(r, b2_parts, failed, missing)
    b2_why = "; ".join(
        f"{n}: coverage {h['gate']['coverage']:.1%} [{h['gate']['lo']:.1%}, {h['gate']['hi']:.1%}] of "
        f"{h['events']} held-out events at nominal {level:.0%} (band {lo:.0%} to {hi:.0%}), median relative width "
        f"{h['gate']['width']:.2f}; {h['without_hazard']} held-out events ({h['without_hazard_share']:.0%}) and "
        f"{h['calibration_without_hazard_share']:.0%} of the calibration events have no hazard in their labels "
        f"(coverage {h['with_hazard']['coverage']:.1%}, width {h['with_hazard']['width']:.2f} on the events with hazard, "
        f"not the gate); {h['unlabelled_events']} events without a labelled pixel left out; {h['unbounded']} unbounded "
        f"intervals; re-foldings {h['refold']['q05']:.0%} to {h['refold']['q95']:.0%}" for n, h in hazards.items())
    b2_why += f"; {note}" if note else ""
    checks = {"B2": {"verdict": r.verdict(b2, n_min), "why": b2_why,
                     "coverage": {n: h["gate"]["coverage"] for n, h in hazards.items()},
                     "width": {n: h["gate"]["width"] for n, h in hazards.items()}, "by_hazard": b2_parts}}
    b1, note = U.gate_state(r, {n: v[0] for n, v in b1_parts.items()}, failed, missing)
    checks["B1"] = {"verdict": r.verdict(b1, n_min),
                    "why": "; ".join(f"{n}: {'holds' if v[0] else 'refuted' if v[0] is False else 'undetermined'}, {v[1]}"
                                     for n, v in b1_parts.items()) + (f"; {note}" if note else ""),
                    "by_hazard": {n: v[0] for n, v in b1_parts.items()}}
    log_table("conformal: gates", [{"gate": k, "verdict": v["verdict"], "why": v["why"]} for k, v in checks.items()],
              max_width=200)
    return {"verdict": checks["B2"]["verdict"], "why": f"B2: {b2_why}. B1: {checks['B1']['why']}", "checks": checks,
            "level": level, "hazards": hazards, "not_ready": missing, "failed": failed,
            "stamp": str([(n, h["events"], round(h["gate"]["coverage"], 4), round(h["gate"]["width"], 4))
                          for n, h in hazards.items()]) + str(sorted(failed))}
