"""Stage `explain` (gate R6, reported; docs/dev/R13_SPEC.md section 5): three explanatory analyses on outputs that
exist already. Nothing here is a gate; every number is reported.

(a) Interval score of every interval of round 12. From `intervals/events.csv` (one row per event, method and
    scope at the nominal level), on the held-out corpus events. For an interval [l, u], a truth x and a miss rate
    alpha = 1 - level the interval (Winkler) score is

        W = (u - l) + (2 / alpha) (l - x)_+ + (2 / alpha) (x - u)_+

    (smaller is better; it is a proper score for the pair of quantiles at alpha / 2 and 1 - alpha / 2). It is taken
    on two scales: the log-area scale, with l, u, x replaced by log(. + 1), and the area scale divided by the
    point prediction, W / (P + 1). The table gives the mean over events with a percentile bootstrap interval over
    linked groups, per method, for the primary scope of each hazard and as the mean over its training seeds, ranked
    by the log-area score of the primary scope. Rows without an interval (an ensemble with fewer than two members)
    are left out and counted.

(b) Between-event share of the variance of the chip offsets. Per scope (primary, seeds, second architecture): the
    area-matching offset of every chip of every held-out corpus event (`Reading.offsets` of the target reading) with
    its Laplace variance; the chips whose offset is identified (`units.usable_blocks` with `max_chip_var`, the
    filter of `mixed.fit_components`); the one-way random-effects decomposition of `units.event_chip_components`
    (method of moments with unweighted event means: within = pooled mean square within events minus the mean
    sampling variance; between = variance of the event means minus the mean of (mean square within) / n_e). The
    share is between / (between + within) with negative estimates used as zero (the raw estimates are in the
    table), with a percentile bootstrap interval over linked groups of events. The components fitted by the stage
    `budget` on the training readings of each fold are listed next to it for the primary scopes.

(c) What the metadata of the chip sets predicts. Primary scopes, held-out corpus events: the event score
    s = log((A + 1) / (P + 1)) regressed (`methods.Ridge`) on the label source (one column per source), log scored
    pixels, log number of chips, log predicted share log((P + 1) / N), the absolute latitude of the event centre
    (mean chip-box latitude) and the season (sine and cosine of the day of the year, shifted by half a year for an
    event centred south of the equator). No value is imputed: a covariate enters only the fits on the events that
    have it, and every such fit is paired with the fit of the always-available covariates on the same events, so a
    difference is not an effect of the subset:

        all events            source, size, predicted share
        located events        the same; and with the absolute latitude
        dated, located        the same; and with latitude and season (a dated event without a box cannot be
                              assigned a hemisphere and is counted with the events without a season)

    Reported per fit: the events, the cross-validated R2 over folds of whole linked groups
    (`methods.inner_folds`): 1 - sum (s - prediction)^2 / sum (s - mean of the fitting folds)^2, with a percentile
    bootstrap interval over linked groups of the out-of-fold predictions (the fits are not redone in the
    bootstrap); and the standardised coefficients of the fit on all events of the subset (change of the score in
    standard deviations of the score per standard deviation of the covariate).
    Incidence angle, land cover and terrain are not in the chip sets: this analysis has no physical covariate.
"""
from __future__ import annotations

import datetime
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..console import get_logger, log_table, progress
from ..io import read_csv, write_csv
from . import events as E
from . import methods as M
from . import mixed as MX
from . import plots_area as PA
from . import tables as TB
from . import units as U
from .core import DataProblem, MissingInput, R12, rng_for
from .extent import boot_mean, boot_ratio

log = get_logger("r12")
DEFAULTS = {"max_chip_var": MX.DEFAULTS["max_chip_var"],     # a chip offset is identified up to this Laplace variance
            "cv_folds": 5,                                   # folds of linked groups of the metadata regression
            "min_fit_events": 12}                            # a metadata fit on fewer events is reported as not made
QUICK: dict = {}
SYNTHETIC = {"cv_folds": 3, "min_fit_events": 6}
MISSING_COVARIATES = "incidence angle, land cover and terrain are not in the chip sets"
LOG_SCALE, AREA_SCALE = "log area", "area / (prediction + 1)"
BASE = "source, size, predicted share"


# ------------------------------------------------------------------------------------------- (a) interval score
def winkler(lo, hi, truth, alpha: float) -> np.ndarray:
    """The interval score (hi - lo) + (2 / alpha) (lo - x)_+ + (2 / alpha) (x - hi)_+ of intervals [lo, hi] at a
    miss rate alpha."""
    lo, hi, x = (np.asarray(v, np.float64) for v in (lo, hi, truth))
    return (hi - lo) + 2.0 / float(alpha) * (np.maximum(lo - x, 0.0) + np.maximum(x - hi, 0.0))


def interval_scores(lo, hi, truth, pred, level: float) -> dict:
    """{scale: (n,) interval score}: on the log-area scale log(. + 1), and on the area scale divided by
    (prediction + 1). nan where an interval is missing."""
    lo, hi, x, p = (np.asarray(v, np.float64) for v in (lo, hi, truth, pred))
    alpha = 1.0 - float(level)
    ok = np.isfinite(lo) & np.isfinite(hi)
    out = {LOG_SCALE: np.full(lo.shape, np.nan), AREA_SCALE: np.full(lo.shape, np.nan)}
    out[LOG_SCALE][ok] = winkler(np.log(lo[ok] + 1.0), np.log(hi[ok] + 1.0), np.log(x[ok] + 1.0), alpha)
    out[AREA_SCALE][ok] = winkler(lo[ok], hi[ok], x[ok], alpha) / (p[ok] + 1.0)
    return out


def score_tables(rows: Sequence[Mapping], rng_of, n_boot: int) -> tuple[list, list, float]:
    """(per scope and method, ranking per hazard, level) from the rows of intervals/events.csv (strings)."""
    corpus = [x for x in rows if x["set"] == "corpus"]
    if not corpus:
        raise DataProblem("intervals/events.csv holds no held-out corpus event")
    levels = sorted({round(float(x["level"]), 6) for x in corpus})
    if len(levels) != 1:
        raise DataProblem(f"intervals/events.csv holds the levels {levels}: one nominal level is expected")
    level = levels[0]
    cells: dict = {}
    for x in corpus:
        cells.setdefault((x["scope"], x["hazard"], x["variant"], x["method"]), []).append(x)
    num = lambda part, key: np.array([float(x[key]) if x[key] not in ("", None) else np.nan for x in part])
    per = []
    for (scope, hazard, variant, method), part in cells.items():
        sc = interval_scores(num(part, "lo"), num(part, "hi"), num(part, "true"), num(part, "pred"), level)
        groups = [x["group"] for x in part]
        a = boot_mean(sc[LOG_SCALE], groups, rng_of(scope, method, "log"), n_boot)
        b = boot_mean(sc[AREA_SCALE], groups, rng_of(scope, method, "area"), n_boot)
        per.append({"scope": scope, "hazard": hazard, "variant": variant, "method": method, "events": a["n"],
                    "no interval": int(np.isnan(sc[LOG_SCALE]).sum()),
                    "score, log area": a["estimate"], "log lo": a["lo"], "log hi": a["hi"],
                    "score, area / prediction": b["estimate"], "area lo": b["lo"], "area hi": b["hi"]})
    ranking = []
    for hazard in dict.fromkeys(x["hazard"] for x in per):
        main = sorted((x for x in per if x["hazard"] == hazard and x["variant"] == "main" and x["events"] > 0),
                      key=lambda x: x["score, log area"])
        for rank, x in enumerate(main, 1):
            seeds = [y for y in per if y["hazard"] == hazard and y["variant"] in ("main", "seed")
                     and y["method"] == x["method"] and y["events"] > 0]
            ranking.append({"hazard": hazard, "rank": rank, "method": x["method"], "events": x["events"],
                            "no interval": x["no interval"], "score, log area": x["score, log area"],
                            "log lo": x["log lo"], "log hi": x["log hi"],
                            "score, area / prediction": x["score, area / prediction"], "area lo": x["area lo"],
                            "area hi": x["area hi"], "seeds": len(seeds),
                            "seed mean, log area": float(np.mean([y["score, log area"] for y in seeds])),
                            "seed mean, area / prediction": float(np.mean([y["score, area / prediction"] for y in seeds]))})
    return per, ranking, level


# ------------------------------------------------------------------------------------------- (b) variance share
def event_stats(off: np.ndarray, var: np.ndarray, event: np.ndarray) -> dict:
    """Per-event sufficient statistics of the one-way decomposition of chip offsets: {'n': chips, 'mean', 'ssw':
    sum of squares about the event mean, 'sv': sum of the sampling variances}, events in the order of np.unique."""
    off, var = np.asarray(off, np.float64), np.asarray(var, np.float64)
    _, eidx = np.unique(event, return_inverse=True)
    n = np.bincount(eidx).astype(np.float64)
    mean = np.bincount(eidx, off) / n
    return {"n": n, "mean": mean, "ssw": np.bincount(eidx, (off - mean[eidx]) ** 2), "sv": np.bincount(eidx, var)}


def components_from_sums(events, s_mean, s_mean2, s_inv, ssw, dfw, sv, chips) -> tuple[np.ndarray, np.ndarray]:
    """(between, within) of `units.event_chip_components` from sums over events (arrays broadcast, so a bootstrap is
    one call): events E, sum of the event means and of their squares, sum of 1 / n_e, sum of squares within, its
    degrees of freedom, sum of the sampling variances, chips. nan where a level has no degree of freedom."""
    e, dfw, chips = (np.asarray(v, np.float64) for v in (events, dfw, chips))
    ok = (dfw > 0) & (e > 1)
    safe = lambda x: np.where(ok, x, 1.0)
    msw = np.asarray(ssw, np.float64) / safe(dfw)
    within = msw - np.asarray(sv, np.float64) / safe(chips)
    between = (np.asarray(s_mean2, np.float64) - np.square(s_mean) / safe(e)) / safe(e - 1.0) - msw * s_inv / safe(e)
    return np.where(ok, between, np.nan), np.where(ok, within, np.nan)


def share_of(between, within) -> np.ndarray:
    """between / (between + within) with negative estimates used as zero; nan when both are zero or not numbers."""
    b, w = np.maximum(np.asarray(between, np.float64), 0.0), np.maximum(np.asarray(within, np.float64), 0.0)
    total = b + w
    ok = np.isfinite(total) & (total > 0)
    return np.where(ok, b / np.where(ok, total, 1.0), np.nan)


def variance_share(off, var, event, groups: Mapping, rng: np.random.Generator, n_boot: int, conf: float = 0.95) -> dict:
    """The between-event share of the variance of chip offsets nested in events ({'share', 'lo', 'hi', 'between',
    'within', 'mean', 'events', 'chips', 'groups'}), with a percentile bootstrap over the linked groups of the
    events (`groups`: {event id: linked group}); a group drawn twice counts its events twice, as separate events."""
    nan = float("nan")
    ids = np.unique(event)
    out = {"share": nan, "lo": nan, "hi": nan, "between": nan, "within": nan, "mean": nan, "events": int(ids.size),
           "chips": int(np.asarray(off).size), "groups": len({groups[i] for i in ids.tolist()})}
    if ids.size < 2:
        return out
    between, within, mean = U.event_chip_components(off, var, event)
    out.update(between=float(between), within=float(within), mean=float(mean),
               share=float(share_of(between, within)))
    s = event_stats(off, var, event)
    _, gi = np.unique(np.asarray([str(groups[i]) for i in ids.tolist()]), return_inverse=True)
    g = int(gi.max()) + 1
    if g < 2 or n_boot < 1:
        return out
    per = lambda x: np.bincount(gi, x, minlength=g)
    cols = [per(np.ones(ids.size)), per(s["mean"]), per(s["mean"] ** 2), per(1.0 / s["n"]), per(s["ssw"]),
            per(s["n"] - 1.0), per(s["sv"]), per(s["n"])]
    pick = rng.integers(0, g, size=(int(n_boot), g))
    b, w = components_from_sums(*(c[pick].sum(1) for c in cols))
    shares = share_of(b, w)
    shares = shares[np.isfinite(shares)]
    if shares.size:
        lo, hi = np.quantile(shares, [(1.0 - conf) / 2.0, (1.0 + conf) / 2.0])
        out["lo"], out["hi"] = float(lo), float(hi)
    return out


def scope_share(r: R12, scope, max_var: float) -> dict:
    """The row of one scope: the usable chip offsets of the target reading of its held-out corpus events."""
    store = E.store_of(r, scope)
    un = U.Units.open(r, scope, store, r.stage_dir("tables") / "units" / scope.name)
    off, var, event, groups = [], [], [], {}
    chips = unusable = unlabelled = without = 0
    names = store.names(corpus=True)
    for i, name in enumerate(progress(names, desc=f"explain ({scope.name}): chip offsets", unit="event")):
        rd = un.load(name).target()
        if rd.pixels <= 0:
            unlabelled += 1
            continue
        o, v = rd.offsets()
        keep = U.usable_blocks(o, v, max_var)
        chips += int(keep.size)
        unusable += int((~keep).sum())
        if not keep.any():
            without += 1
            continue
        off.append(o[keep]); var.append(v[keep]); event.append(np.full(int(keep.sum()), i))
        groups[i] = rd.event.group
    cat = lambda x: np.concatenate(x) if x else np.zeros(0)
    m = variance_share(cat(off), cat(var), cat(event).astype(np.int64), groups,
                       rng_for(r.seed, "explain", "share", scope.name), r.n_boot)
    return {"scope": scope.name, "hazard": scope.hazard, "variant": scope.variant, "readings": "held-out (target)",
            "events": m["events"], "chips": m["chips"], "share between events": m["share"], "lo": m["lo"],
            "hi": m["hi"], "between (raw)": m["between"], "within (raw)": m["within"], "mean offset": m["mean"],
            "chips not identified": unusable, "events without an identified chip": without,
            "events without a labelled pixel": unlabelled}


def budget_rows(rows: Sequence[Mapping]) -> list:
    """The components the stage `budget` fitted on the training readings of each fold, as rows of the share table."""
    out = []
    num = lambda v: float(v) if v not in ("", None) else float("nan")       # write_csv leaves a non-finite cell empty
    for x in rows:
        b, w = num(x["event (raw)"]), num(x["chip (raw)"])
        out.append({"scope": x["hazard"], "hazard": x["hazard"], "variant": "main",
                    "readings": f"training readings of fold {x['fold']} (stage budget)",
                    "events": int(float(x["training events"])), "chips": int(float(x["chips"])),
                    "share between events": float(share_of(b, w)), "lo": float("nan"), "hi": float("nan"),
                    "between (raw)": b, "within (raw)": w, "mean offset": num(x["mean (raw)"])})
    return out


# ------------------------------------------------------------------------------------------- (c) metadata
def season(day: np.ndarray, latitude: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(sine, cosine) of the day of the year of ordinal days, shifted by half a year for a southern latitude; nan
    where the day or the latitude is missing."""
    day, lat = np.asarray(day, np.float64), np.asarray(latitude, np.float64)
    sin, cos = np.full(day.shape, np.nan), np.full(day.shape, np.nan)
    for i in np.flatnonzero(np.isfinite(day) & np.isfinite(lat)):
        doy = datetime.date.fromordinal(int(day[i])).timetuple().tm_yday
        phase = 2.0 * math.pi * doy / 365.25 + (math.pi if lat[i] < 0 else 0.0)
        sin[i], cos[i] = math.sin(phase), math.cos(phase)
    return sin, cos


def centre_latitude(boxes: np.ndarray) -> float:
    """Mean latitude of the centres of the chip boxes (n, 4: lon / lat) that exist; nan without one."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    ok = np.isfinite(b).all(1)
    return float(np.mean(0.5 * (b[ok, 1] + b[ok, 3]))) if ok.any() else float("nan")


def covariates(source: Sequence[str], day, latitude, pixels, chips, pred) -> dict:
    """{name: (n,) column} of the metadata: one column per label source, the sizes, the predicted share, and (nan
    where missing) the absolute latitude and the two season columns."""
    pixels, pred = np.maximum(np.asarray(pixels, np.float64), 1.0), np.asarray(pred, np.float64)
    lat = np.asarray(latitude, np.float64)
    sin, cos = season(day, lat)
    out = {f"source: {s}": np.array([x == s for x in source], np.float64) for s in sorted(set(source))}
    out.update({"log scored pixels": np.log(pixels), "log chips": np.log(np.maximum(np.asarray(chips, np.float64), 1.0)),
                "log predicted share": np.log((pred + 1.0) / pixels), "absolute latitude": np.abs(lat),
                "season (sine)": sin, "season (cosine)": cos})
    return out


def cv_r2(x: np.ndarray, y: np.ndarray, groups: Sequence[str], folds: int, rng: np.random.Generator, n_boot: int,
          *key) -> dict:
    """Cross-validated R2 of the ridge regression of y on x over folds of whole linked groups: {'r2', 'lo', 'hi',
    'events', 'folds'}; the reference of a left-out event is the mean of its fitting folds, and the interval is a
    percentile bootstrap over linked groups of the out-of-fold squared errors. nan with fewer than two groups."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    nan = float("nan")
    if len(set(groups)) < 2:
        return {"r2": nan, "lo": nan, "hi": nan, "events": int(y.size), "folds": 0}
    fold = M.inner_folds(list(groups), int(folds), *key)
    res, ref = np.zeros(y.size), np.zeros(y.size)
    for j in np.unique(fold):
        out = fold == j
        model = M.Ridge(x[~out], y[~out])
        res[out] = (y[out] - model.predict(x[out])) ** 2
        ref[out] = (y[out] - float(y[~out].mean())) ** 2
    b = boot_ratio(res, ref, groups, rng, n_boot)
    flip = lambda v: 1.0 - v if np.isfinite(v) else nan
    return {"r2": flip(b["estimate"]), "lo": flip(b["hi"]), "hi": flip(b["lo"]), "events": int(y.size),
            "folds": int(np.unique(fold).size)}


def standardised(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Coefficients of the ridge fit on all rows, in standard deviations of y per standard deviation of a column
    (0 for a constant column or a constant y)."""
    sd = float(np.std(y))
    return M.Ridge(x, y).coef / sd if sd > 0 else np.zeros(x.shape[1])


def metadata_fits(cov: Mapping[str, np.ndarray], y: np.ndarray, groups: Sequence[str], folds: int, min_events: int,
                  rng_of, n_boot: int, *key) -> tuple[list, list, dict]:
    """(fit rows, coefficient rows, counts) of the nested fits of the module docstring."""
    y = np.asarray(y, np.float64)
    base = [n for n in cov if n not in ("absolute latitude", "season (sine)", "season (cosine)")]
    located = np.isfinite(cov["absolute latitude"])
    dated = located & np.isfinite(cov["season (sine)"])
    everyone = np.ones(y.size, bool)
    plan = [("all events", everyone, BASE, base)]
    if not located.all():
        plan.append(("located events", located, BASE, base))
    plan.append(("located events", located, BASE + ", latitude", base + ["absolute latitude"]))
    if not (dated == located).all():
        plan.append(("dated, located events", dated, BASE, base))
        plan.append(("dated, located events", dated, BASE + ", latitude", base + ["absolute latitude"]))
    plan.append(("dated, located events", dated, BASE + ", latitude, season",
                 base + ["absolute latitude", "season (sine)", "season (cosine)"]))
    fits, coefs = [], []
    for subset, mask, label, names in plan:
        n = int(mask.sum())
        row = {"events": n, "subset": subset, "covariates": label, "columns": len(names)}
        if n < int(min_events):
            fits.append({**row, "fitted": False, "cross-validated R2": float("nan"), "lo": float("nan"),
                         "hi": float("nan"), "folds": 0, "sd of the score": float("nan")})
            continue
        x = np.column_stack([cov[c][mask] for c in names])
        g = [gr for gr, keep in zip(groups, mask) if keep]
        m = cv_r2(x, y[mask], g, folds, rng_of(subset, label), n_boot, *key, subset, label)
        fits.append({**row, "fitted": True, "cross-validated R2": m["r2"], "lo": m["lo"], "hi": m["hi"],
                     "folds": m["folds"], "sd of the score": float(np.std(y[mask]))})
        for c, v in zip(names, standardised(x, y[mask])):
            coefs.append({"subset": subset, "covariates": label, "columns": len(names), "covariate": c,
                          "standardised coefficient": float(v)})
    counts = {"events": int(y.size), "without a box": int((~located).sum()),
              "without a season (no date, or no box to assign a hemisphere)": int((~dated).sum())}
    return fits, coefs, counts


def scope_metadata(r: R12, scope, s: Mapping) -> dict:
    table = TB.Table.load(r.stage_dir("tables") / scope.name)
    store = E.store_of(r, scope)
    idx = np.flatnonzero(table.corpus)
    if not idx.size:
        raise DataProblem(f"explain ({scope.name}): the event table holds no corpus event")
    lat = np.array([centre_latitude(store.events[table.names[i]].boxes) for i in idx])
    cov = covariates([table.source[i] for i in idx], table.day[idx], lat, table.pixels[idx], table.chips[idx],
                     table.pred[idx, 0])
    y = U.log_score(table.true[idx], table.pred[idx, 0])
    fits, coefs, counts = metadata_fits(
        cov, y, [table.group[i] for i in idx], int(s["cv_folds"]), int(s["min_fit_events"]),
        lambda *what: rng_for(r.seed, "explain", "metadata", scope.name, *what), r.n_boot, r.seed, scope.name)
    counts["undated"] = int((~np.isfinite(table.day[idx])).sum())
    counts["label sources"] = len(set(table.source[i] for i in idx))
    head = {"hazard": scope.name}
    return {"fits": [{**head, **x} for x in fits], "coefficients": [{**head, **x} for x in coefs], "counts": counts}


# ------------------------------------------------------------------------------------------- the stage
def run(r: R12, out: Path) -> dict:
    s = r.stage_settings("explain", DEFAULTS)
    events_csv = r.stage_dir("intervals") / "events.csv"
    budget_csv = r.stage_dir("budget") / "components.csv"
    if not events_csv.is_file():
        raise MissingInput(f"{events_csv} missing: run the stage intervals first")
    if not budget_csv.is_file():
        raise MissingInput(f"{budget_csv} missing: run the stage budget first")
    hazards = [sc.name for sc in r.scopes()]
    available = TB.available(r)
    if not any(sc.name == hazards[0] for sc in available):
        raise MissingInput("the stage tables holds no event table of the primary flood scope: run it first")

    # ---- (a) the interval score
    per, ranking, level = score_tables(
        read_csv(events_csv), lambda *what: rng_for(r.seed, "explain", "score", *what), r.n_boot)
    write_csv(out / "interval_score_scopes.csv", per)
    write_csv(out / "interval_score.csv", ranking)
    log_table(f"explain: interval (Winkler) score at the nominal level {level:.0%}, held-out corpus events of the "
              "primary scopes (smaller is better; 95 % bootstrap intervals over linked groups; the last columns: mean "
              "over the training seeds)", ranking, max_width=40)
    PA.dots([{"label": x["method"], "series": x["hazard"], "value": x["score, log area"], "lo": x["log lo"],
              "hi": x["log hi"]} for x in ranking], out / "interval_score_dots", label="label", value="value",
            lo="lo", hi="hi", series="series", xlabel="interval score on the log-area scale (smaller is better)",
            title=f"Interval score at {level:.0%}")

    # ---- (b) the between-event share of the chip-offset variance
    share_rows, failed = [], {}
    for sc in available:
        if sc.variant not in ("main", "seed", "arch"):
            continue
        try:
            share_rows.append(scope_share(r, sc, float(s["max_chip_var"])))
        except Exception as exc:  # noqa: BLE001 - another scope must not cost the results of the primary one
            if sc.name == hazards[0]:
                raise
            import traceback
            log.error(f"explain ({sc.name}) failed; the other scopes are kept:\n"
                      + "".join(traceback.format_exception(exc))[-2000:])
            failed[sc.name] = f"{type(exc).__name__}: {exc}"[:300]
    from_budget = budget_rows(read_csv(budget_csv))
    write_csv(out / "variance_share.csv", share_rows + from_budget)
    log_table("explain: between-event share of the variance of the chip offsets (held-out events through their "
              "target reading; negative estimates count as zero; 95 % bootstrap interval over linked groups)",
              [{k: v for k, v in x.items() if k not in ("hazard", "readings")} for x in share_rows], max_width=26)
    log_table("explain: the same share from the components of the stage budget (training readings of each fold)",
              [{k: v for k, v in x.items() if k not in ("hazard", "variant", "lo", "hi")} for x in from_budget],
              max_width=44)
    PA.dots([{"label": x["scope"], "series": x["hazard"], "value": x["share between events"], "lo": x["lo"],
              "hi": x["hi"]} for x in share_rows], out / "variance_share_dots", label="label", value="value", lo="lo",
            hi="hi", series="series", vlines={"": 0.0},
            xlabel="between-event share of the chip-offset variance\n(95 % bootstrap interval over linked groups)",
            title="How much of the offset variance is between events")

    # ---- (c) what the metadata predicts
    fits, coefs, counts = [], [], {}
    for sc in available:
        if sc.name not in hazards:
            continue
        try:
            m = scope_metadata(r, sc, s)
        except Exception as exc:  # noqa: BLE001 - a later hazard must not cost the results of the first one
            if sc.name == hazards[0]:
                raise
            import traceback
            log.error(f"explain ({sc.name}): the metadata regression failed; the other hazard is kept:\n"
                      + "".join(traceback.format_exception(exc))[-2000:])
            failed[f"{sc.name} (metadata)"] = f"{type(exc).__name__}: {exc}"[:300]
            continue
        fits += m["fits"]
        coefs += m["coefficients"]
        counts[sc.name] = m["counts"]
        log.info(f"explain ({sc.name}): metadata of {m['counts']['events']} held-out corpus events: "
                 + ", ".join(f"{v} {k}" for k, v in m["counts"].items() if k != "events")
                 + f"; {MISSING_COVARIATES}")
    write_csv(out / "metadata_fits.csv", fits)
    write_csv(out / "metadata_coefficients.csv", coefs)
    log_table("explain: cross-validated R2 of the event score on the metadata (ridge; folds of linked groups; 95 % "
              f"bootstrap interval over linked groups; {MISSING_COVARIATES})", fits, max_width=44)
    most = {h: max((x["columns"] for x in coefs if x["hazard"] == h), default=0) for h in hazards}
    full = [x for x in coefs if x["columns"] == most[x["hazard"]]]
    if full:
        log_table("explain: standardised coefficients of the fit with the most covariates",
                  [{k: v for k, v in x.items() if k != "columns"} for x in full], max_width=44)
        PA.dots([{"label": x["covariate"], "series": x["hazard"], "value": x["standardised coefficient"],
                  "lo": x["standardised coefficient"], "hi": x["standardised coefficient"]} for x in full],
                out / "metadata_coefficients_dots", label="label", value="value", lo="lo", hi="hi", series="series",
                vlines={"": 0.0}, xlabel="standardised ridge coefficient (fit with the most covariates)",
                title="Metadata and the event score")

    # ---- the result
    best = {h: next((x for x in ranking if x["hazard"] == h), None) for h in hazards}
    main_share = {x["scope"]: x for x in share_rows}
    r2 = {h: [x for x in fits if x["hazard"] == h and x["fitted"]] for h in hazards}
    f3 = lambda v: "nan" if v is None or not np.isfinite(v) else f"{v:.2f}"
    parts = []
    for h in hazards:
        if best[h] is None:
            continue
        text = (f"{h}: best interval score on the log-area scale: {best[h]['method']} "
                f"({f3(best[h]['score, log area'])} [{f3(best[h]['log lo'])}, {f3(best[h]['log hi'])}])")
        if h in main_share:
            x = main_share[h]
            others = [y for y in share_rows if y["hazard"] == h and y["scope"] != h]
            text += (f"; between-event share of the chip-offset variance {f3(x['share between events'])} "
                     f"[{f3(x['lo'])}, {f3(x['hi'])}]"
                     + (" (" + ", ".join(f"{y['scope']} {f3(y['share between events'])}" for y in others) + ")"
                        if others else ""))
        if r2[h]:
            top = max(r2[h], key=lambda x: x["columns"])
            text += (f"; cross-validated R2 of the score on the metadata ({top['covariates']}; {top['subset']}, "
                     f"{top['events']} events) {f3(top['cross-validated R2'])} [{f3(top['lo'])}, {f3(top['hi'])}]")
        else:
            text += "; too few events for a metadata fit"
        parts.append(text)
    why = "; ".join(parts) + f"; {MISSING_COVARIATES}"
    if failed:
        why += f"; failed (variance share, or the metadata regression where it says so) on {sorted(failed)}"
    verdict = r.reported()
    log_table("explain: gate", [{"gate": "R6", "verdict": verdict, "why": why}], max_width=200)
    return {"verdict": verdict, "why": why, "checks": {"R6": {"verdict": verdict, "why": why}}, "level": level,
            "interval_score": {h: [{"method": x["method"], "rank": x["rank"], "log": x["score, log area"],
                                    "area": x["score, area / prediction"]} for x in ranking if x["hazard"] == h]
                               for h in hazards},
            "variance_share": {x["scope"]: {"share": x["share between events"], "lo": x["lo"], "hi": x["hi"],
                                            "events": x["events"], "chips": x["chips"]} for x in share_rows},
            "metadata": {h: {"counts": counts.get(h), "fits": [x for x in fits if x["hazard"] == h]} for h in hazards},
            "missing_covariates": MISSING_COVARIATES, "failed": failed,
            "stamp": str([(x["hazard"], x["method"], round(x["score, log area"], 5)) for x in ranking if x["rank"] == 1])
                     + str([(x["scope"], None if not np.isfinite(x["share between events"])
                             else round(x["share between events"], 5)) for x in share_rows]) + str(sorted(failed))}
