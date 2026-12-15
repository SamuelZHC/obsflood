"""Stage `mixed` (gate B3): does a model of the error field make the area intervals sharper, and available below
the event?

The error model: logit P(y = 1) = u + a_event + b_chip + s(x), with Normal event and chip effects and a short-range
within-chip field s. What it has to predict is areas, and for the area of a chip the model has an exact handle: the
maximum-likelihood offset of a chip is the shift at which its predicted area equals its labelled area
(`units.Reading.offsets`). The event and chip effects are therefore fitted on these chip offsets; they include what
the field does to the area of a whole chip, so nothing has to be assumed about the field for units made of whole
chips. The field itself is described by the variance of the block offsets (blocks of 320 m,
`units.field_block_px`) within chips, which is reported and saved; gate B0 (stage `scale`) measures its range.

Per outer fold f, everything is fitted on the training events of f read through their inner views for f, and
applied to the events of f read through their outer views (run-time checks refuse anything else):

  1. The training events are split by linked group into a fitting half and a calibration half (seeded hash), so that
     the conformal scores are computed on events the fitted pieces have not seen (split conformal; the same halves
     for the error model and for its competitor).
  2. Variance components (fitting half): the chip offsets with their Laplace variances, chips with a variance above
     `max_chip_var` left out (a chip of one class has no identified offset), then the method of moments of
     `units.event_chip_components` (chips within events, the sampling variance of the fits removed) for the event
     and chip variances and the mean offset; the block variance by `units.nested_components` on the block offsets
     (variance above `max_block_var` left out). Negative estimates are used as zero.
  3. Predictive standard deviation of the log area of an event or of a sub-event unit, by simulation
     (`units.simulate_chip_areas`): one event effect around the mean offset, one effect per chip, the area
     recomputed from each chip's tabulated response to an offset; sd of log(area + eps) over `draws` draws.
  4. Normalised conformal intervals: score |log(A + eps) - log(P + eps)| / sd on the calibration half, its conformal
     quantile q, interval (P + eps) exp(-+ q sd) - eps.
  5. The model-free competitor: conformalised quantile regression of the log ratio on event summaries (log
     predicted area, mean p (1 - p), predicted hazard share, log number of chips), fitted on the fitting half
     (linear quantile regression and quantile gradient boosting, scikit-learn), conformalised on the calibration
     half with the score max(lower - s, s - upper).
  6. Sub-event units (groups of `block_chips` neighbouring chips): the calibration draws one random unit per
     calibration event (`unit_repeats` times), so calibration scores are exchangeable with a random unit of a new
     event; every unit of every held-out event is then tested, events weighted equally.

Gate B3, three conditions, each on every ready hazard (the contract names none; a hazard that fails fails the gate):

  (i)   the median relative width of the error-model intervals is at least 15 % smaller than that of B2 "at equal
        coverage". The comparison is like with like: the comparator is the event-level conformal interval of B2
        calibrated on the *same calibration half* as the error model (the row "event-level, same calibration half"),
        not B2 on its full calibration set, whose quantile rests on twice as many events; the ratio to the full
        B2 is reported and not judged. Two readings are both required, so that a narrower interval cannot pass by
        covering less: at the nominal level, width <= 0.85 x the comparator's; and at matched empirical coverage,
        the smallest width of the error-model intervals over the grid of nominal levels whose empirical coverage
        is at least the coverage the comparator reached, again <= 0.85 x the comparator's width;
  (ii)  that width is not more than 5 % larger than conformalised quantile regression: the comparison is with the
        narrower of the two regressions at the nominal level;
  (iii) the intervals of the sub-event units cover within 5 points of the nominal level.

The stage writes `components.json` (the fitted components per hazard and fold) for the stage `labels`.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy import stats as st

from ..console import get_logger, log_table, progress
from ..io import read_csv, read_json, write_csv, write_json
from . import events as E
from . import plots_area as PA
from . import units as U
from .core import DataProblem, MissingInput, R12, rng_for

log = get_logger("r12")
DEFAULTS = {"draws": 400, "unit_repeats": 200, "max_block_var": 1.0, "max_chip_var": 0.25, "fit_share": 0.5,
            "levels": [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99],
            "boosting": {"n_estimators": 100, "max_depth": 2, "learning_rate": 0.05, "min_samples_leaf": 5}}
QUICK = {"draws": 200, "unit_repeats": 100}
SYNTHETIC = {"draws": 200, "unit_repeats": 50,
             "boosting": {"n_estimators": 30, "max_depth": 2, "learning_rate": 0.1, "min_samples_leaf": 2}}
CQR = ("linear", "boosting")


# ------------------------------------------------------------------------------------------- pieces
def split_halves(names: Sequence[str], groups: Mapping[str, str], share: float, *key) -> tuple[list, list]:
    """(fitting, calibration) events: the linked groups ordered by a seeded hash, the first `share` of them fit."""
    labels = sorted({groups[n] for n in names},
                    key=lambda g: hashlib.sha256("|".join([str(k) for k in key] + [g]).encode()).hexdigest())
    cut = int(min(max(round(share * len(labels)), 1), len(labels) - 1)) if len(labels) > 1 else len(labels)
    first = set(labels[:cut])
    return [n for n in names if groups[n] in first], [n for n in names if groups[n] not in first]


def fit_components(readings: Sequence[U.Reading], max_chip_var: float, max_block_var: float) -> tuple[U.Components, dict]:
    """The error model fitted on a set of readings (module docstring, step 2): (components as used, record with the
    raw estimates and the counts)."""
    off, var, event = [], [], []
    b_off, b_var, b_chip, b_event = [], [], [], []
    for i, rd in enumerate(readings):
        o, v = rd.offsets()
        keep = U.usable_blocks(o, v, max_chip_var)
        off.append(o[keep]); var.append(v[keep]); event.append(np.full(int(keep.sum()), i))
        keep = U.usable_blocks(rd.boff, rd.bvar, max_block_var)
        c = np.broadcast_to(np.arange(rd.boff.shape[0])[:, None], rd.boff.shape)[keep]
        b_off.append(rd.boff[keep]); b_var.append(rd.bvar[keep]); b_chip.append(c); b_event.append(np.full(c.size, i))
    off, var, event = (np.concatenate(x) if x else np.zeros(0) for x in (off, var, event))
    if off.size < 4 or np.unique(event).size < 2:
        raise DataProblem(f"{off.size} identified chip offsets in {np.unique(event).size} of {len(readings)} training "
                          "events: too few to fit the error model")
    ev_var, chip_var, mean = U.event_chip_components(off, var, event)
    b_off = np.concatenate(b_off)
    block = float("nan")
    if b_off.size >= 4:
        block = U.nested_components(U.nested_stats(b_off, np.concatenate(b_var), np.concatenate(b_chip),
                                                   np.concatenate(b_event))).block
    raw = U.Components(ev_var, chip_var, block, mean)
    clean = lambda x: float(x) if np.isfinite(x) and x > 0 else 0.0
    used = U.Components(clean(raw.event), clean(raw.chip), clean(raw.block), raw.mean if np.isfinite(raw.mean) else 0.0)
    return used, {"raw": raw.to_json(), "used": used.to_json(), "events": int(np.unique(event).size),
                  "chips": int(off.size), "blocks": int(b_off.size)}


def predictive_sd(rd: U.Reading, comp: U.Components, groups: Sequence[np.ndarray], rng: np.random.Generator,
                  draws: int) -> tuple[float, np.ndarray]:
    """(sd of the log area of the event, sd of the log area of each unit) under the error model, by simulation."""
    sim = U.simulate_chip_areas(rd.tables(), comp, rng, draws)
    return U.log_area_sd(sim), (U.log_area_sd(sim, groups) if len(groups) else np.zeros(0))


def features(rd: U.Reading) -> np.ndarray:
    """Event summaries for the quantile regression: log predicted area, mean p (1 - p), predicted hazard share,
    log number of chips."""
    pixels = max(rd.pixels, 1.0)
    return np.array([np.log(rd.pred + U.EPS_PIXELS), float(rd.spq.sum()) / pixels, rd.pred / pixels, np.log(len(rd.n))])


def quantile_models(kind: str, x: np.ndarray, y: np.ndarray, level: float, boosting: Mapping, seed: int) -> tuple:
    """(lower, upper) fitted quantile regressors of y on x at (1 - level) / 2 and (1 + level) / 2."""
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import QuantileRegressor
    out = []
    for q in ((1.0 - level) / 2.0, (1.0 + level) / 2.0):
        if kind == "linear":
            model = QuantileRegressor(quantile=q, alpha=0.0, solver="highs")
        else:
            model = GradientBoostingRegressor(loss="quantile", alpha=q, random_state=seed, **dict(boosting))
        out.append(model.fit(x, y))
    return tuple(out)


def cqr_bounds(models: tuple, x_cal: np.ndarray, s_cal: np.ndarray, x_test: np.ndarray, level: float) -> tuple:
    """Conformalised quantile regression: (lower, upper) bounds on the score of the test rows, from the fitted
    quantile models and the calibration rows (crossing quantiles are put in order first)."""
    def band(x):
        a, b = models[0].predict(x), models[1].predict(x)
        return np.minimum(a, b), np.maximum(a, b)
    lo_c, hi_c = band(x_cal)
    q = U.conformal_quantile(np.maximum(lo_c - s_cal, s_cal - hi_c), level)
    lo_t, hi_t = band(x_test)
    return lo_t - q, hi_t + q


def unit_scores(rd: U.Reading, groups: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(log score, predicted pixels, scored pixels) of every unit of a reading."""
    pred = np.array([rd.sp[g].sum() for g in groups])
    true = np.array([rd.n1[g].sum() for g in groups])
    return U.log_score(true, pred), pred, np.array([rd.n[g].sum() for g in groups])


def matched_width(curve: Sequence[Mapping], coverage: float) -> float:
    """The smallest median width among the levels of a (coverage, width) curve whose empirical coverage is at least
    `coverage`; inf when no level reaches it."""
    ok = [x["median_rel_width"] for x in curve if x["coverage"] >= coverage - 1e-9 and np.isfinite(x["median_rel_width"])]
    return float(min(ok)) if ok else float("inf")


def judge(width: float, matched: float, b2_width: float, cqr_width: float, unit_coverage: float, level: float) -> dict:
    """The three conditions of gate B3 for one hazard."""
    one = bool(np.isfinite(width) and np.isfinite(b2_width) and width <= 0.85 * b2_width and matched <= 0.85 * b2_width)
    two = bool(np.isfinite(width) and np.isfinite(cqr_width) and width <= 1.05 * cqr_width)
    three = U.in_band(unit_coverage, level)
    return {"sharper_than_b2": one, "not_worse_than_cqr": two, "units_cover": three, "pass": one and two and three}


# ------------------------------------------------------------------------------------------- one hazard
def _scope(r: R12, scope, s: Mapping, level: float, levels: Sequence[float], out: Path) -> dict:
    store = E.store_of(r, scope)
    un = U.Units.open(r, scope, store, r.stage_dir("naive") / "units" / scope.name)
    units_cfg = dict(r.setting("units", {}) or {})
    block_chips, min_chips = int(units_cfg.get("block_chips", 4)), int(units_cfg.get("min_unit_chips", 2))
    k, px_km2, draws = store.k, (r.pixel_m / 1000.0) ** 2, int(s["draws"])
    corpus, unlabelled = [], 0
    readings: dict = {}
    for name in progress(store.names(corpus=True), desc=f"mixed ({scope.name}): reading the chip summaries", unit="event"):
        eu = un.load(name)
        if eu.target().pixels <= 0:                      # no labelled pixel: no area, left out as in the stage conformal
            unlabelled += 1
            continue
        corpus.append(name)
        readings[(name, "target")] = eu.target()
        for g in range(k):
            if g != eu.event.fold:
                readings[(name, g)] = eu.training(g)
    if unlabelled:
        log.warning(f"mixed ({scope.name}): {unlabelled} events without a labelled pixel are left out")
    groups = {n: U.units_of(store.events[n], block_chips, min_chips) for n in corpus}
    link = {n: store.events[n].group for n in corpus}
    rows, unit_rows, comps = [], [], {}
    for f in progress(range(k), desc=f"mixed ({scope.name}): folds", unit="fold"):
        train = [n for n in corpus if store.events[n].fold != f]
        tested = [n for n in corpus if store.events[n].fold == f]
        fit, cal = split_halves(train, link, float(s["fit_share"]), r.seed, scope.name, f)
        U.assert_cross_fitted(store, train, f, tested)
        if not fit or not cal or {link[n] for n in fit} & {link[n] for n in cal}:
            raise DataProblem(f"{scope.name}, fold {f}: the training events cannot be split into a fitting and a "
                              f"calibration half ({len(fit)} and {len(cal)} events)")
        comp, info = fit_components([readings[(n, f)] for n in fit], float(s["max_chip_var"]), float(s["max_block_var"]))
        comps[str(f)] = {**info, "fit_events": len(fit), "calibration_events": len(cal)}

        def scored(name: str, key) -> dict:
            rd = readings[(name, key)]
            sd, unit_sd = predictive_sd(rd, comp, groups[name], rng_for(r.seed, "mixed", scope.name, f, name, key), draws)
            us, up, ut = unit_scores(rd, groups[name]) if groups[name] else (np.zeros(0),) * 3
            return {"rd": rd, "score": float(U.log_score(rd.true, rd.pred)), "sd": sd, "x": features(rd),
                    "unit_score": us, "unit_sd": unit_sd, "unit_pred": up, "unit_total": ut}
        fit_s = [scored(n, f) for n in fit]
        cal_s = [scored(n, f) for n in cal]
        test_s = [scored(n, "target") for n in tested]
        s_cal = np.array([c["score"] for c in cal_s])
        sd_cal = np.array([c["sd"] for c in cal_s])
        x_fit, y_fit = np.stack([c["x"] for c in fit_s]), np.array([c["score"] for c in fit_s])
        x_cal, x_test = np.stack([c["x"] for c in cal_s]), np.stack([c["x"] for c in test_s])
        cqr = {kind: cqr_bounds(quantile_models(kind, x_fit, y_fit, level, s["boosting"], r.seed), x_cal, s_cal,
                                x_test, level) for kind in CQR}
        for i, (name, t) in enumerate(zip(tested, test_s)):
            rd = t["rd"]
            for lv in levels:
                q_n = U.conformal_quantile(np.abs(s_cal) / sd_cal, lv)
                q_p = U.conformal_quantile(np.abs(s_cal), lv)
                bounds = {"error model": (-q_n * t["sd"], q_n * t["sd"]), "event-level, same calibration half": (-q_p, q_p)}
                if abs(lv - level) < 1e-9:
                    bounds.update({f"quantile regression ({kind})": (cqr[kind][0][i], cqr[kind][1][i]) for kind in CQR})
                for kind, (a, b) in bounds.items():
                    lo, hi = U.log_interval(rd.pred, a, b, rd.pixels)
                    rows.append({"hazard": scope.name, "event": name, "fold": f, "source": rd.event.source, "kind": kind,
                                 "level": lv, "lo": float(lo), "hi": float(hi), "pred": rd.pred, "true": rd.true,
                                 "pixels": rd.pixels, "score": t["score"], "sd": t["sd"],
                                 "covered": bool(U.covers(lo, hi, rd.true)),
                                 "rel_width": float(U.relative_width(lo, hi, rd.pred)),
                                 "unbounded": bool(not (np.isfinite(a) and np.isfinite(b))),
                                 "lo_km2": float(lo) * px_km2, "hi_km2": float(hi) * px_km2,
                                 "pred_km2": rd.pred * px_km2, "true_km2": rd.true * px_km2})
        # sub-event units: one random unit per calibration event, repeated
        cal_u = [c for c in cal_s if c["unit_score"].size]
        if cal_u and any(t["unit_score"].size for t in test_s):
            rng = rng_for(r.seed, "mixed", "units", scope.name, f)
            reps = int(s["unit_repeats"])
            pick = np.stack([rng.integers(0, c["unit_score"].size, reps) for c in cal_u], 1)       # (reps, events)
            norm = np.stack([np.abs(c["unit_score"][pick[:, j]]) / c["unit_sd"][pick[:, j]] for j, c in enumerate(cal_u)], 1)
            plain = np.stack([np.abs(c["unit_score"][pick[:, j]]) for j, c in enumerate(cal_u)], 1)
            q_norm = np.array([U.conformal_quantile(x, level) for x in norm])
            q_plain = np.array([U.conformal_quantile(x, level) for x in plain])
            for name, t in zip(tested, test_s):
                if not t["unit_score"].size:
                    continue
                for kind, half in (("error model", q_norm[:, None] * t["unit_sd"][None, :]),
                                   ("plain", np.broadcast_to(q_plain[:, None], (reps, t["unit_sd"].size)))):
                    lo, hi = U.log_interval(t["unit_pred"][None, :], -half, half, t["unit_total"][None, :])
                    truth = (t["unit_pred"] + U.EPS_PIXELS) * np.exp(t["unit_score"]) - U.EPS_PIXELS
                    unit_rows.append({"hazard": scope.name, "event": name, "fold": f, "kind": kind,
                                      "units": int(t["unit_score"].size),
                                      "coverage": float(U.covers(lo, hi, truth[None, :]).mean()),
                                      "rel_width": float(np.median(U.relative_width(lo, hi, t["unit_pred"][None, :]))),
                                      "unbounded_share": float(np.mean(~np.isfinite(half)))})
    by = lambda kind, lv=level: [x for x in rows if x["kind"] == kind and abs(x["level"] - lv) < 1e-9]
    kinds = ["error model", "event-level, same calibration half"] + [f"quantile regression ({kind})" for kind in CQR]
    summary = {kind: {**U.coverage([x["covered"] for x in by(kind)]), "width": U.median([x["rel_width"] for x in by(kind)]),
                      "unbounded": int(sum(x["unbounded"] for x in by(kind)))} for kind in kinds}
    curve = []
    for kind in kinds[:2]:
        for lv in levels:
            part = by(kind, lv)
            c = U.coverage([x["covered"] for x in part])
            curve.append({"hazard": scope.name, "kind": kind, "series": f"{kind} ({scope.name})", "level": lv,
                          "coverage": c["coverage"], "lo": c["lo"], "hi": c["hi"], "events": c["n"],
                          "median_rel_width": U.median([x["rel_width"] for x in part])})
    units = {}
    for kind in ("error model", "plain"):
        part = [x for x in unit_rows if x["kind"] == kind]
        if part:
            units[kind] = {"coverage": float(np.mean([x["coverage"] for x in part])), "events": len(part),
                           "units": int(sum(x["units"] for x in part)),
                           "width": U.median([x["rel_width"] for x in part]),
                           "unbounded_share": float(np.mean([x["unbounded_share"] for x in part]))}
    test = by("error model")
    rho = float(st.spearmanr([x["sd"] for x in test], [abs(x["score"]) for x in test]).statistic) if len(test) > 2 else float("nan")
    return {"rows": rows, "unit_rows": unit_rows, "components": comps, "summary": summary, "curve": curve,
            "units": units, "events": len(test), "sd_error_rank_correlation": rho}


def run(r: R12, out: Path) -> dict:
    s = r.stage_settings("mixed", DEFAULTS)
    level = float(r.setting("units", {}).get("level", 0.9))
    levels = sorted({round(float(x), 4) for x in list(s["levels"]) + [level]})
    conf_dir = r.stage_dir("conformal")
    if not (conf_dir / "result.json").is_file():
        raise MissingInput("the stage conformal has not finished: gate B3 compares with the width of B2")
    b2 = read_json(conf_dir / "result.json").get("hazards", {})
    b2_curve = [{"hazard": x["hazard"], "kind": "event-level conformal (gate B2)",
                 "series": f"event-level conformal, gate B2 ({x['hazard']})", "level": float(x["level"]),
                 "coverage": float(x["coverage"]), "lo": float(x["lo"]), "hi": float(x["hi"]), "events": int(x["events"]),
                 "median_rel_width": float(x["median_rel_width"])}
                for x in read_csv(conf_dir / "coverage.csv") if "symmetric" in x["kind"]]

    def work(scope) -> dict:
        if scope.name not in b2:
            raise MissingInput(f"the stage conformal holds no result for {scope.label}: run it again")
        m = _scope(r, scope, s, level, levels, out)
        gate = b2[scope.name]["gate"]
        em = m["summary"]["error model"]
        like = m["summary"]["event-level, same calibration half"]
        matched = matched_width([x for x in m["curve"] if x["kind"] == "error model"], like["coverage"])
        cqr_width = min(m["summary"][f"quantile regression ({kind})"]["width"] for kind in CQR)
        unit_cov = m["units"].get("error model", {}).get("coverage", float("nan"))
        m["verdict"] = judge(em["width"], matched, like["width"], cqr_width, unit_cov, level)
        m["info"] = {"events": m["events"], "summary": m["summary"], "units": m["units"],
                     "b2": {"coverage": gate["coverage"], "width": gate["width"]},
                     "b2_same_half": {"coverage": like["coverage"], "width": like["width"]},
                     "width_ratio_nominal": em["width"] / like["width"] if like["width"] > 0 else float("nan"),
                     "width_ratio_matched": matched / like["width"] if like["width"] > 0 else float("nan"),
                     "width_ratio_full_b2": em["width"] / gate["width"] if gate["width"] > 0 else float("nan"),
                     "width_ratio_cqr": em["width"] / cqr_width if cqr_width > 0 else float("nan"),
                     "sd_error_rank_correlation": m["sd_error_rank_correlation"], "conditions": m["verdict"]}
        part = [{"interval": "event-level conformal (gate B2, full calibration set)", "events": b2[scope.name]["events"],
                 "coverage": gate["coverage"], "95 % interval": f"[{gate['lo']:.2f}, {gate['hi']:.2f}]",
                 "median relative width": gate["width"], "unbounded": b2[scope.name]["unbounded"]}]
        part += [{"interval": kind, "events": v["n"], "coverage": v["coverage"],
                  "95 % interval": f"[{v['lo']:.2f}, {v['hi']:.2f}]", "median relative width": v["width"],
                  "unbounded": v["unbounded"]} for kind, v in m["summary"].items()]
        part += [{"interval": f"sub-event units, {kind}", "events": v["events"], "coverage": v["coverage"],
                  "95 % interval": "-", "median relative width": v["width"],
                  "unbounded": f"{v['unbounded_share']:.0%} of unit intervals"} for kind, v in m["units"].items()]
        log_table(f"mixed ({scope.name}): intervals for the hazard area of held-out events at the nominal level "
                  f"{level:.0%}; rank correlation of the predictive sd with the absolute error "
                  f"{m['sd_error_rank_correlation']:.2f}", part, max_width=70)
        log_table(f"mixed ({scope.name}): variance components of the error model per fold (fitting half of the training "
                  "events, inner views; logit units squared)",
                  [{"fold": f, "fitting events": c["fit_events"], "calibration events": c["calibration_events"],
                    "chips": c["chips"], "blocks": c["blocks"], "event": c["raw"]["event"], "chip": c["raw"]["chip"],
                    "block within chip": c["raw"]["block"], "mean offset": c["raw"]["mean"]}
                   for f, c in m["components"].items()])
        m["table"] = [{"hazard": scope.name, **x} for x in part]
        PA.area_intervals([x for x in m["rows"] if x["kind"] == "error model" and abs(x["level"] - level) < 1e-9],
                          out / f"areas_{scope.name}", floor=0.5 * (r.pixel_m / 1000.0) ** 2,
                          title=f"Error-model {level:.0%} intervals: {scope.label}")
        return m

    def write(done: Mapping[str, dict]) -> None:
        rows = [x for m in done.values() for x in m["rows"]]
        write_json(out / "components.json", {"level": level, "hazards": {n: m["components"] for n, m in done.items()}})
        write_csv(out / "events.csv", rows)
        write_csv(out / "units.csv", [x for m in done.values() for x in m["unit_rows"]])
        write_csv(out / "summary.csv", [x for m in done.values() for x in m["table"]])
        both = [x for m in done.values() for x in m["curve"]] + [x for x in b2_curve if x["hazard"] in done]
        PA.curves(both, out / "coverage_by_level", x="level", y="coverage", series="series", xlabel="nominal level",
                  ylabel="share of held-out events covered", diagonal=True, ylim=(0, 1.02),
                  title="Coverage: error model against event-level conformal")
        PA.curves([x for x in both if np.isfinite(x["median_rel_width"]) and x["median_rel_width"] > 0],
                  out / "width_by_coverage", x="coverage", y="median_rel_width", series="series", logy=True, lines=False,
                  xlabel="share of held-out events covered", ylabel="median width / predicted area",
                  title="Width at equal coverage")
        at = [x for x in rows if abs(x["level"] - level) < 1e-9 and np.isfinite(x["rel_width"])]
        PA.ecdf({f"{kind} ({name})": [max(x["rel_width"], 1e-6) for x in at if x["kind"] == kind and x["hazard"] == name]
                 for name in done for kind in dict.fromkeys(x["kind"] for x in at)}, out / "widths", logx=True,
                xlabel=f"width of the {level:.0%} interval / predicted area", title="Interval widths")
        PA.curves([{"series": x["hazard"], "sd": x["sd"], "abs_score": abs(x["score"]), "event": x["event"]}
                   for x in at if x["kind"] == "error model"], out / "sd_against_error", x="sd", y="abs_score",
                  series="series", lines=False, xlabel="predictive sd of the log area (error model)",
                  ylabel="|log true area - log predicted area|", title="Is the predictive sd informative?")

    done, failed, missing = U.over_hazards(r, "mixed", work, write)
    hazards = {n: m["info"] for n, m in done.items()}
    verdicts = {n: m["verdict"] for n, m in done.items()}
    components = {n: m["components"] for n, m in done.items()}
    passed, note = U.gate_state(r, {n: v["pass"] for n, v in verdicts.items()}, failed, missing)
    n_min = min(h["events"] for h in hazards.values())
    why = "; ".join(
        f"{n}: width {h['summary']['error model']['width']:.2f} against {h['b2_same_half']['width']:.2f} for the "
        f"event-level interval calibrated on the same calibration half (ratio {h['width_ratio_nominal']:.2f} at the "
        f"nominal level, {h['width_ratio_matched']:.2f} at the coverage that interval reached, "
        f"{h['b2_same_half']['coverage']:.0%}; needs <= 0.85: {'yes' if h['conditions']['sharper_than_b2'] else 'no'}; "
        f"against B2 on its full calibration set, not judged: {h['width_ratio_full_b2']:.2f}), against quantile regression ratio "
        f"{h['width_ratio_cqr']:.2f} (needs <= 1.05: {'yes' if h['conditions']['not_worse_than_cqr'] else 'no'}), "
        f"coverage {h['summary']['error model']['coverage']:.0%} of {h['events']} events, sub-event units "
        f"{h['units'].get('error model', {}).get('coverage', float('nan')):.0%} (band {U.band(level)[0]:.0%} to "
        f"{U.band(level)[1]:.0%}: {'yes' if h['conditions']['units_cover'] else 'no'})" for n, h in hazards.items())
    why += f"; {note}" if note else ""
    verdict = r.verdict(passed, n_min)
    return {"verdict": verdict, "why": why, "checks": {"B3": {"verdict": verdict, "why": why, "by_hazard": verdicts}},
            "level": level, "hazards": hazards, "components": components, "not_ready": missing, "failed": failed,
            "stamp": str([(n, h["events"], round(h["summary"]["error model"]["width"], 4)) for n, h in hazards.items()])
                     + str(sorted(failed))}
