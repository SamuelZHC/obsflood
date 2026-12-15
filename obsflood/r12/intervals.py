"""Stage `intervals` (gates M1 to M5): the family of event-level intervals for the mapped hazard area, the ladder of
baselines, the conditional coverage, the stability over training seeds and the stress tests.

Everything is computed from the event tables of the stage `tables` with the pure functions of methods.py, scope by
scope and outer fold by outer fold: the calibration events of fold f are the corpus events of the other folds read
as training events of f, the tested events are those of f read through their outer views (and, with fold 0, the
reference events, which are listed apart). A run-time check refuses a calibration set that shares a linked group
with the tested events.

Methods (methods.py has the constructions). Relative width is (upper - lower) / (P + 1 pixel) for every method.

    event, symmetric (round 11)             the gate interval of round 11, start one pixel: the reference of M1
    event, two-sided                        two conformal tails of the signed score, start one pixel
    event, two-sided, started log     [T]   the same with the start share chosen on the calibration events
    event, by predicted share         [TM]  T calibrated within the tercile of the predicted hazard share
    event, adaptive: location               CV+ with a ridge model of the score on the label-free descriptors
    event, adaptive: location, scale  [AD]  CV+ with ridge models of the score and of its log absolute residual
    event, quantile regression (...)        conformalised quantile regression, CV+ form: linear, gradient boosting
    pixels, independent                     P -+ z sqrt(sum p (1 - p))
    view ensemble / flip ensemble           t interval over the areas of the cross-fitted views / of the four flips
    seed ensemble                           t interval over the areas of the training seeds (a deep ensemble)
    chips, conformal                        conformal chip intervals summed over the chips of the event

Gates (docs/dev/R12_SPEC.md section 6; the numbers are GATE below). `mean` is the mean over the training seeds.

    M1  on floods and on burned area: mean coverage of T within 5 points of the level, and mean median width of T at
        most 0.60 of that of the symmetric interval.
    M2  on both hazards: mean coverage of AD within 5 points of the level, and mean median width of AD at most 0.85
        of that of T.
    M3  a candidate (T, TM, AD) is *admissible* when, on both hazards, its mean coverage is within 5 points of the
        level and its mean coverage in every tercile of the predicted hazard share is at least the level minus 10 points. M3 passes when
        a candidate is admissible. The *selected* interval is the admissible candidate with the smallest width
        relative to T (mean over the hazards); when none is admissible it is the candidate within the coverage band
        with the smallest width (T when none is), and M3 fails.
    M4  the selected interval, on both hazards: the coverage of every seed within 7 points of the level and the
        largest median width at most 1.2 times the smallest. Undetermined with fewer than two seeds.
    M5  reported: the selected interval, T and the symmetric interval on the second architecture, with one fold per
        label source, and with folds that are blocks of time (all blocks, and the last block, for which every model
        and calibration event is earlier).

The selection of M3 is made on the development events. It is the one step of the round that a held-out set must
confirm; the report says so.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..console import get_logger, log_table, progress
from ..io import read_json_or, write_csv, write_json
from . import methods as M
from . import plots_area as PA
from . import tables as TB
from .core import DataProblem, MissingInput, R12, rng_for

log = get_logger("r12")
DEFAULTS = {"levels": [0.5, 0.6, 0.7, 0.8, 0.9, 0.95], "inner_folds": 5, "kappas": list(M.KAPPAS), "parts": 3,
            "boosting": {"n_estimators": 100, "max_depth": 2, "learning_rate": 0.05, "min_samples_leaf": 5}}
QUICK: dict = {}
SYNTHETIC = {"inner_folds": 3,
             "boosting": {"n_estimators": 30, "max_depth": 2, "learning_rate": 0.1, "min_samples_leaf": 2}}
GATE = {"band": 0.05, "sharper_than_symmetric": 0.60, "adaptive_gain": 0.85, "tercile_drop": 0.10,
        "seed_band": 0.07, "seed_width_ratio": 1.2}

SYM, TWO, T, TM = ("event, symmetric (round 11)", "event, two-sided", "event, two-sided, started log",
                   "event, by predicted share")
LOC, AD = "event, adaptive: location", "event, adaptive: location and scale"
QLIN, QGB = "event, quantile regression (linear)", "event, quantile regression (boosting)"
PIX, VIEWS, FLIPS, SEEDS, CHIPS = ("pixels, independent", "view ensemble", "flip ensemble", "seed ensemble",
                                   "chips, conformal")
CANDIDATES = (T, TM, AD)
CURVE_METHODS = (SYM, TWO, T, AD, PIX, VIEWS)
LADDER = (PIX, VIEWS, FLIPS, SEEDS, CHIPS, SYM, TWO, T, TM, LOC, AD, QLIN, QGB)
TERCILES = ("lowest", "middle", "highest")


def _rows(table: TB.Table, idx: np.ndarray, method: str, level: float, lo, hi, extra: Mapping | None = None,
          unbounded=None) -> list:
    pred, true, total = table.pred[idx, 0], table.true[idx], table.pixels[idx]
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    out = []
    for j, i in enumerate(idx):
        ok = bool(np.isfinite(lo[j]) and np.isfinite(hi[j]))
        out.append({"scope": table.scope, "hazard": table.hazard, "variant": table.variant, "event": table.names[i],
                    "set": "corpus" if table.fold[i] >= 0 else "reference", "fold": int(table.fold[i]),
                    "source": table.source[i], "group": table.group[i], "method": method, "level": float(level),
                    "lo": float(lo[j]), "hi": float(hi[j]), "pred": float(pred[j]), "true": float(true[j]),
                    "pixels": float(total[j]),
                    "covered": bool(ok and lo[j] <= true[j] + 1e-6 and true[j] <= hi[j] + 1e-6),
                    "rel_width": float((hi[j] - lo[j]) / (pred[j] + M.EPS)) if ok else float("nan"),
                    "pred_share": float(pred[j] / max(total[j], 1.0)), "true_share": float(true[j] / max(total[j], 1.0)),
                    "unbounded": bool(unbounded[j]) if unbounded is not None else False,
                    **dict(extra or {})})
    return out


def _desc(table: TB.Table, idx: np.ndarray, cols: np.ndarray, c: np.ndarray) -> dict:
    take = lambda name: table.take(name, idx, cols)
    return M.descriptors(take("pred"), take("spq"), take("hard"), take("margin"), take("chip_sd"),
                         table.chips[idx], table.pixels[idx], c)


def _chips(table: TB.Table, idx: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(hazard pixels, predicted pixels, pointer) of the chips of the events `idx`, each read through its column."""
    true, pred, ptr = [], [], [0]
    for i, col in zip(idx, cols):
        a, b = int(table.chip_ptr[i]), int(table.chip_ptr[i + 1])
        true.append(table.chip_n1[a:b]); pred.append(table.chip_sp[col, a:b]); ptr.append(ptr[-1] + b - a)
    return np.concatenate(true), np.concatenate(pred), np.array(ptr)


def run_table(table: TB.Table, s: Mapping, level: float, levels: Sequence[float], seed: int,
              features: Sequence[str] | None = None, extras: bool = True) -> dict:
    """Every interval of one scope: {'rows': one per event, method and level, 'starts': the chosen start share per
    fold, 'coefficients': the standardised ridge coefficients of AD per fold}. `extras`: also the quantile
    regressions, the ablations and the baselines (the primary scopes); the candidates are always computed."""
    features = list(features or M.FEATURES)
    groups = {g for g in M.FEATURES.values()}
    rows, starts, coefs = [], [], []
    corpus = table.corpus
    for f in range(table.k):
        cols = table.reading(f)
        cal = np.flatnonzero(corpus & (table.fold != f))
        test = np.flatnonzero((table.fold == f) | ((table.fold < 0) if f == 0 else False))
        if not len(test):
            continue
        shared = {table.group[i] for i in cal} & {table.group[i] for i in test if table.fold[i] >= 0}
        if shared:
            raise DataProblem(f"{table.scope}, fold {f}: linked groups on both sides of the calibration: {sorted(shared)[:3]}")
        a_c, p_c, n_c = table.true[cal], table.pred[cal, cols[cal]], table.pixels[cal]
        if len(cal) < 4 or not np.isfinite(p_c).all():
            raise DataProblem(f"{table.scope}, fold {f}: {len(cal)} calibration events, "
                              f"{int((~np.isfinite(p_c)).sum())} without the training reading of the fold")
        p_t, n_t = table.pred[test, 0], table.pixels[test]
        own = test[table.fold[test] >= 0]                  # the tested corpus events (reference events apart)
        # the inner folds depend on the hazard and the fold protocol, not on the scope: the seeds and the second
        # architecture of a hazard share them, so that M4 measures retraining and nothing else
        inner = M.inner_folds([table.group[i] for i in cal], int(s["inner_folds"]), seed, table.hazard,
                              table.protocol, f)
        kappa, widths = M.choose_start(a_c, p_c, n_c, inner, level, s["kappas"])
        starts.append({"scope": table.scope, "fold": f, "calibration_events": len(cal), "start_share": kappa,
                       "median score, calibration readings": float(np.median(M.score(a_c, p_c, 1.0))),
                       "median score, tested events": float(np.median(M.score(
                           table.true[own], table.pred[own, 0], 1.0))) if len(own) else float("nan"),
                       **{f"width at {k:g}": v for k, v in widths.items()}})
        one_c, one_t = M.start(n_c, 0.0), M.start(n_t, 0.0)
        c_c, c_t = M.start(n_c, kappa), M.start(n_t, kappa)
        s1, sk = M.score(a_c, p_c, one_c), M.score(a_c, p_c, c_c)
        d_c, d_t = _desc(table, cal, cols[cal], c_c), _desc(table, test, np.zeros(len(test), np.int64), c_t)
        x_c, x_t = M.matrix(d_c, features), M.matrix(d_t, features)
        add = lambda method, lv, lo, hi, c=None: rows.extend(
            _rows(table, test, method, lv, *(M.to_area(p_t, c, lo, hi, n_t) if c is not None else (lo, hi)),
                  {"start_share": kappa if c is c_t else 0.0},
                  unbounded=(~(np.isfinite(lo) & np.isfinite(hi))) if c is not None else None))
        for lv in levels:
            main = abs(lv - level) < 1e-9
            add(SYM, lv, *M.symmetric(s1, len(test), lv), one_t)
            add(TWO, lv, *M.two_sided(s1, len(test), lv), one_t)
            add(T, lv, *M.two_sided(sk, len(test), lv), c_t)
            lo, hi, models = M.cv_plus(x_c, sk, inner, x_t, lv)
            add(AD, lv, lo, hi, c_t)
            add(PIX, lv, *M.bernoulli(p_t, table.spq[test, 0], n_t, lv))
            add(VIEWS, lv, *M.member_interval(table.members[test], n_t, lv))
            if not main:
                continue
            for j, model in enumerate(models):
                for part, ridge in (("location", model.m), ("log scale", model.log_sigma)):
                    for name, value in zip(features, ridge.coef):
                        coefs.append({"scope": table.scope, "fold": f, "inner": j, "model": part, "descriptor": name,
                                      "group": M.FEATURES[name], "coefficient": float(value)})
            lo, hi, _ = M.mondrian(sk, p_c / np.maximum(n_c, 1.0), p_t / np.maximum(n_t, 1.0), lv, int(s["parts"]))
            add(TM, lv, lo, hi, c_t)
            lo, hi, _ = M.cv_plus(x_c, sk, inner, x_t, lv, scale=False)
            add(LOC, lv, lo, hi, c_t)
            if not extras:
                continue
            for kind, name in (("linear", QLIN), ("boosting", QGB)):
                add(name, lv, *M.quantile_cv_plus(x_c, sk, inner, x_t, lv, kind, s["boosting"], seed), c_t)
            for g in sorted(groups):
                own = [n for n in features if M.FEATURES[n] == g]
                rest = [n for n in features if M.FEATURES[n] != g]
                for label, names in ((f"AD without {g}", rest), (f"AD with {g} only", own)):
                    if names and len(names) < len(features):
                        lo, hi, _ = M.cv_plus(M.matrix(d_c, names), sk, inner, M.matrix(d_t, names), lv)
                        add(label, lv, lo, hi, c_t)
            if np.isfinite(table.flips[test]).any():
                add(FLIPS, lv, *M.member_interval(table.flips[test], n_t, lv))
            ct, cp, _ = _chips(table, cal, cols[cal])
            _, tp, ptr = _chips(table, test, np.zeros(len(test), np.int64))
            lo, hi = M.chip_conformal(ct, cp, tp, ptr, lv)
            add(CHIPS, lv, np.minimum(lo, n_t), np.minimum(hi, n_t))
    return {"rows": rows, "starts": starts, "coefficients": coefs}


def seed_ensemble(tabs: Sequence[TB.Table], level: float) -> list:
    """Rows of the seed ensemble on the first table (the primary scope): the t interval over the predicted areas of
    the same event under each training seed. Empty with fewer than two seeds or when the events do not match."""
    if len(tabs) < 2:
        return []
    first = tabs[0]
    index = [{n: i for i, n in enumerate(t.names)} for t in tabs]
    idx = np.array([i for i, n in enumerate(first.names) if first.fold[i] >= 0 and all(n in ix for ix in index)])
    if not len(idx):
        return []
    members = np.column_stack([t.pred[[ix[first.names[i]] for i in idx], 0] for t, ix in zip(tabs, index)])
    lo, hi = M.member_interval(members, first.pixels[idx], level)
    return _rows(first, idx, SEEDS, level, lo, hi, {"start_share": 0.0})


# ------------------------------------------------------------------------------------------- summaries
def cells(part: Sequence[Mapping]) -> dict:
    return M.summarise([x["covered"] for x in part], [x["rel_width"] for x in part],
                       [x.get("unbounded", False) for x in part])


def tercile_of(values: np.ndarray) -> np.ndarray:
    cuts = np.quantile(values, [1 / 3, 2 / 3]) if len(values) else np.zeros(2)
    return np.searchsorted(cuts, values, side="right")


def summarise_scope(rows: Sequence[Mapping], level: float) -> tuple[list, list]:
    """(summary rows, conditional rows) of one scope at the main level: per method over the held-out corpus events;
    and per method by tercile of the predicted share, of the labelled share, by label source and by presence of
    hazard in the labels."""
    main = [x for x in rows if abs(x["level"] - level) < 1e-9 and x["set"] == "corpus"]
    methods = list(dict.fromkeys(x["method"] for x in main))
    head = {k: main[0][k] for k in ("scope", "hazard", "variant")} if main else {}
    summary, cond = [], []
    for m in methods:
        part = [x for x in main if x["method"] == m]
        summary.append({**head, "method": m, **cells(part)})
        for key, label in (("pred_share", "predicted share"), ("true_share", "labelled share")):
            t = tercile_of(np.array([x[key] for x in part]))
            for i, name in enumerate(TERCILES):
                cond.append({**head, "method": m, "by": label, "group": name,
                             **cells([x for x, g in zip(part, t) if g == i])})
        for src in sorted({x["source"] for x in part}):
            cond.append({**head, "method": m, "by": "label source", "group": src,
                         **cells([x for x in part if x["source"] == src])})
        for name, keep in (("with hazard", True), ("without hazard", False)):
            cond.append({**head, "method": m, "by": "hazard in the labels", "group": name,
                         **cells([x for x in part if (x["true"] > 0) == keep])})
    ref = [x for x in rows if abs(x["level"] - level) < 1e-9 and x["set"] == "reference"]
    for m in dict.fromkeys(x["method"] for x in ref):
        cond.append({**head, "method": m, "by": "reference events (fold-0 model; listed apart)", "group": "all",
                     **cells([x for x in ref if x["method"] == m])})
    return summary, cond


def seed_means(summary: Sequence[Mapping], cond: Sequence[Mapping], hazard: str) -> dict:
    """{method: {'coverage', 'width', 'seeds', 'per_seed': [...], 'terciles': [mean coverage per tercile of the
    predicted share]}} over the main and seed scopes of a hazard."""
    out = {}
    scopes = list(dict.fromkeys(x["scope"] for x in summary if x["hazard"] == hazard and x["variant"] in ("main", "seed")))
    for m in dict.fromkeys(x["method"] for x in summary if x["hazard"] == hazard):
        per = [x for x in summary if x["hazard"] == hazard and x["method"] == m and x["scope"] in scopes]
        if not per:
            continue
        ter = [float(np.mean([x["coverage"] for x in cond if x["hazard"] == hazard and x["scope"] in scopes
                              and x["method"] == m and x["by"] == "predicted share" and x["group"] == name] or [np.nan]))
               for name in TERCILES]
        out[m] = {"coverage": float(np.mean([x["coverage"] for x in per])), "width": float(np.mean([x["width"] for x in per])),
                  "seeds": len(per), "events": int(per[0]["events"]),
                  "per_seed": [{"scope": x["scope"], "coverage": x["coverage"], "width": x["width"]} for x in per],
                  "terciles": ter}
    return out


def judge(means: Mapping[str, Mapping[str, dict]], level: float) -> dict:
    """The gates M1 to M4 from {hazard: seed_means}; every hazard of `means` is judged (the caller decides whether
    a missing hazard leaves a gate undetermined)."""
    g = GATE
    band = lambda cov, tol=g["band"]: bool(np.isfinite(cov) and level - tol - 1e-9 <= cov <= level + tol + 1e-9)
    have = lambda h, m: m in means[h] and np.isfinite(means[h][m]["width"])
    m1, m2, admissible, in_band = {}, {}, {m: {} for m in CANDIDATES}, {m: {} for m in CANDIDATES}
    for h, mm in means.items():
        m1[h] = (band(mm[T]["coverage"]) and mm[T]["width"] <= g["sharper_than_symmetric"] * mm[SYM]["width"] + 1e-9) \
            if have(h, T) and have(h, SYM) else None
        m2[h] = (band(mm[AD]["coverage"]) and mm[AD]["width"] <= g["adaptive_gain"] * mm[T]["width"] + 1e-9) \
            if have(h, AD) and have(h, T) else None
        for m in CANDIDATES:
            if have(h, m):
                in_band[m][h] = band(mm[m]["coverage"])
                admissible[m][h] = in_band[m][h] and all(np.isfinite(c) and c >= level - g["tercile_drop"] - 1e-9
                                                         for c in mm[m]["terciles"])
    ratio = lambda m: float(np.mean([means[h][m]["width"] / means[h][T]["width"] for h in means if have(h, m) and have(h, T)]
                                    or [np.inf]))
    full = lambda table, m: bool(table[m]) and len(table[m]) == len(means) and all(table[m].values())
    ok = [m for m in CANDIDATES if full(admissible, m)]
    pool = ok or [m for m in CANDIDATES if full(in_band, m)]
    selected = min(pool, key=lambda m: (round(ratio(m), 6), CANDIDATES.index(m))) if pool else T
    m4 = {}
    for h, mm in means.items():
        per = (mm.get(selected) or {}).get("per_seed") or []
        if len(per) < 2:
            m4[h] = None
            continue
        widths = [x["width"] for x in per]
        m4[h] = bool(all(band(x["coverage"], g["seed_band"]) for x in per)
                     and max(widths) <= g["seed_width_ratio"] * min(widths) + 1e-9)
    return {"M1": m1, "M2": m2, "M3": {h: bool(ok) for h in means}, "M4": m4, "admissible": ok, "selected": selected,
            "width_ratio": {m: ratio(m) for m in CANDIDATES},
            "by_candidate": {m: {"in_band": in_band[m], "admissible": admissible[m]} for m in CANDIDATES}}


def gate(r: R12, states: Mapping[str, bool | None], hazards: Sequence[str]) -> bool | None:
    """Fail when a judged hazard fails; pass only when every hazard of the round is judged and passes."""
    if any(v is False for v in states.values()):
        return False
    if any(h not in states or states[h] is None for h in hazards):
        return None
    return True


def shift_rows(table: TB.Table, rows: Sequence[Mapping], level: float, methods: Sequence[str]) -> list:
    """The stress-test rows of a variant scope: all held-out events; per fold label; for folds by time the last
    block; for folds by source the events of a label source held wholly in their fold."""
    main = [x for x in rows if abs(x["level"] - level) < 1e-9 and x["set"] == "corpus" and x["method"] in methods]
    out = []
    for m in methods:
        part = [x for x in main if x["method"] == m]
        if not part:
            continue
        head = {"scope": table.scope, "variant": table.variant, "method": m}
        out.append({**head, "group": "all held-out events", **cells(part)})
        if table.fold_labels:
            for f, label in enumerate(table.fold_labels):
                out.append({**head, "group": f"fold {f}: {label}", **cells([x for x in part if x["fold"] == f])})
        if table.variant == "time":
            last = table.k - 1
            out.append({**head, "group": "forward test: the last block (everything used for it is earlier)",
                        **cells([x for x in part if x["fold"] == last])})
        if table.variant == "source":
            folds_of: dict = {}
            for src, f in zip(table.source, table.fold):
                if f >= 0:
                    folds_of.setdefault(src, set()).add(int(f))
            own = [x for x in part if len(folds_of.get(x["source"], ())) == 1]
            out.append({**head, "group": "events of a label source held wholly in their fold (no model, cut or "
                                         "calibration event behind them is of their source)", **cells(own)})
    return out


# ------------------------------------------------------------------------------------------- the stage
def run(r: R12, out: Path) -> dict:
    s = r.stage_settings("intervals", DEFAULTS)
    level = float(r.setting("units", {}).get("level", 0.9))
    levels = sorted({round(float(x), 4) for x in list(s["levels"]) + [level]})
    scopes = TB.available(r)
    hazards = [sc.name for sc in r.scopes()]
    if not any(sc.name == hazards[0] for sc in scopes):
        raise MissingInput("the stage tables holds no event table of the primary flood scope: run it first")
    folder = r.stage_dir("tables")
    px_km2 = (r.pixel_m / 1000.0) ** 2
    tabs, all_rows, summary, cond, starts, coefs, shifts, failed = {}, [], [], [], [], [], [], {}
    for sc in progress(scopes, desc="intervals: scopes", unit="scope"):
        try:
            table = TB.Table.load(folder / sc.name)
            res = run_table(table, s, level, levels if sc.variant == "main" else [level], r.seed,
                            extras=sc.variant == "main")
        except Exception as exc:  # noqa: BLE001 - a variant scope must not cost the results of the others
            if sc.name == hazards[0]:
                raise
            import traceback
            log.error(f"intervals ({sc.name}) failed; the other scopes are kept:\n"
                      + "".join(traceback.format_exception(exc))[-2000:])
            failed[sc.name] = f"{type(exc).__name__}: {exc}"[:300]
            continue
        tabs[sc.name] = table
        rows = res["rows"]
        all_rows += rows
        starts += res["starts"]
        coefs += res["coefficients"]
    for hz in hazards:                                       # the seed ensemble, on the primary scope of each hazard
        members = [TB.Table.load(folder / x.name) for x in scopes
                   if x.hazard == hz and x.variant in ("main", "seed") and x.name in tabs]
        if members and members[0].scope == hz:
            all_rows += seed_ensemble(members, level)
    for name, table in tabs.items():
        own = [x for x in all_rows if x["scope"] == name]
        a, b = summarise_scope(own, level)
        summary += a
        cond += b
        if table.variant in ("arch", "source", "time"):
            shifts += shift_rows(table, own, level, (SYM, T, TM, AD))
    for x in all_rows:
        for key in ("lo", "hi", "pred", "true"):
            x[f"{key}_km2"] = x[key] * px_km2

    # ---- gates
    judged = [h for h in hazards if h in tabs]
    means = {h: seed_means(summary, cond, h) for h in judged}
    j = judge(means, level)
    selected = j["selected"]
    n_min = min(int(tabs[h].corpus.sum()) for h in judged)
    lo, hi = level - GATE["band"], level + GATE["band"]
    line = lambda h, m: (f"{m}: coverage {means[h][m]['coverage']:.1%}, width {means[h][m]['width']:.2f}"
                         if m in means[h] else f"{m}: not computed")
    why = {
        "M1": "; ".join(f"{h}: {line(h, T)}; {line(h, SYM)} (mean of {means[h][T]['seeds']} seeds; needs coverage "
                        f"{lo:.0%} to {hi:.0%} and width at most {GATE['sharper_than_symmetric']:.2f} of the symmetric)"
                        for h in judged),
        "M2": "; ".join(f"{h}: {line(h, AD)}; {line(h, T)} (needs coverage {lo:.0%} to {hi:.0%} and width at most "
                        f"{GATE['adaptive_gain']:.2f} of the two-sided)" for h in judged),
        "M3": f"admissible candidates: {j['admissible'] or 'none'}; selected: {selected}; "
              + "; ".join(f"{h}: " + ", ".join(
                  f"{m} terciles of the predicted share " + "/".join(f"{c:.0%}" for c in means[h][m]["terciles"])
                  for m in CANDIDATES if m in means[h]) for h in judged)
              + f" (needs every tercile at least {level - GATE['tercile_drop']:.0%} and the coverage band on both hazards)",
        "M4": "; ".join(f"{h}: {selected}: " + ", ".join(
            f"{x['scope']} {x['coverage']:.1%} / {x['width']:.2f}" for x in (means[h].get(selected) or {}).get("per_seed", []))
                        for h in judged) + f" (needs every seed within {GATE['seed_band']:.0%} of the level and widths "
                                           f"within a factor {GATE['seed_width_ratio']})"}
    absent = [h for h in hazards if h not in judged]
    note = f"; not judged on {absent}: a gate needs every hazard of the round" if absent else ""
    checks = {k: {"verdict": r.verdict(gate(r, j[k], hazards), n_min), "why": why[k] + note, "by_hazard": j[k]}
              for k in ("M1", "M2", "M3", "M4")}
    variants_done = sorted({t.variant for t in tabs.values()} - {"main", "seed"})
    checks["M5"] = {"verdict": r.reported() if shifts else r.verdict(None),
                    "why": ("; ".join(f"{x['scope']} ({x['group']}): {x['method']} coverage {x['coverage']:.1%}, width "
                                      f"{x['width']:.2f}, {x['events']} events" for x in shifts
                                      if x["method"] == selected and (x["group"].startswith("all") or
                                                                      x["group"].startswith("forward") or x["group"].startswith("events of a label")))
                            or "no variant scope with another architecture, folds by source or folds by time is ready")}

    # ---- tables and figures
    order = {m: i for i, m in enumerate(LADDER)}
    ladder = sorted((x for x in summary if x["variant"] == "main" and x["method"] in order),
                    key=lambda x: (hazards.index(x["hazard"]), order[x["method"]]))
    for x in ladder:
        base = next((y["width"] for y in ladder if y["hazard"] == x["hazard"] and y["method"] == SYM), np.nan)
        x["width / symmetric"] = x["width"] / base if base and np.isfinite(base) else float("nan")
    ablation = [x for x in summary if x["variant"] == "main" and (x["method"].startswith("AD ") or x["method"] in (T, LOC, AD))]
    seeds_rows = [{"hazard": h, "method": m, "scope": x["scope"], "coverage": x["coverage"], "width": x["width"]}
                  for h in judged for m in (SYM, TWO, T, TM, LOC, AD) if m in means[h] for x in means[h][m]["per_seed"]]
    mean_rows = [{"hazard": h, "method": m, "seeds": v["seeds"], "mean coverage": v["coverage"],
                  "mean median width": v["width"],
                  **{f"coverage, {t} tercile of the predicted share": c for t, c in zip(TERCILES, v["terciles"])}}
                 for h in judged for m, v in means[h].items() if m in (SYM, TWO, T, TM, LOC, AD)]
    imp: dict = {}
    for x in coefs:
        imp.setdefault((x["scope"], x["model"], x["descriptor"], x["group"]), []).append(x["coefficient"])
    importance = [{"scope": k[0], "model": k[1], "descriptor": k[2], "group": k[3], "coefficient": float(np.mean(v)),
                   "lo": float(np.quantile(v, 0.05)), "hi": float(np.quantile(v, 0.95)), "fits": len(v)}
                  for k, v in imp.items() if k[0] in hazards]
    curve = []
    for name in judged:
        for m in CURVE_METHODS:
            for lv in levels:
                part = [x for x in all_rows if x["scope"] == name and x["method"] == m and x["set"] == "corpus"
                        and abs(x["level"] - lv) < 1e-9]
                if part:
                    c = cells(part)
                    curve.append({"hazard": name, "method": m, "series": f"{m} ({name})", "level": lv,
                                  "coverage": c["coverage"], "lo": c["lo"], "hi": c["hi"], "events": c["events"],
                                  "median_rel_width": c["width"]})
    at_level = [x for x in all_rows if abs(x["level"] - level) < 1e-9]
    write_csv(out / "events.csv", at_level)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "conditional.csv", cond)
    write_csv(out / "ladder.csv", ladder)
    write_csv(out / "ablation.csv", ablation)
    write_csv(out / "seeds.csv", seeds_rows)
    write_csv(out / "seed_means.csv", mean_rows)
    write_csv(out / "starts.csv", starts)
    write_csv(out / "coefficients.csv", coefs)
    write_csv(out / "shift.csv", shifts)
    write_json(out / "selection.json", {"selected": selected, "admissible": j["admissible"], "gate": GATE,
                                        "width_ratio": j["width_ratio"], "by_candidate": j["by_candidate"],
                                        "level": level})
    show = lambda rows_, drop=(): [{k: v for k, v in x.items() if k not in drop} for x in rows_]
    log_table(f"intervals: the ladder at the nominal level {level:.0%} (primary scopes; median width relative to the "
              "predicted area)", show(ladder, ("scope", "variant")), max_width=44)
    log_table("intervals: means over the training seeds", mean_rows, max_width=44)
    log_table("intervals: by training seed", seeds_rows, max_width=44)
    log_table("intervals: ablation of the descriptors of the adaptive interval (primary scopes)",
              show(ablation, ("scope", "variant")), max_width=44)
    if shifts:
        log_table("intervals: stress tests (variant scopes)", shifts, max_width=60)
    log_table("intervals: start share chosen on the calibration events, per fold",
              [{k: v for k, v in x.items() if not k.startswith("width at")} for x in starts], max_width=40)
    PA.curves(curve, out / "coverage_by_level", x="level", y="coverage", series="series", xlabel="nominal level",
              ylabel="share of held-out events covered", diagonal=True, ylim=(0, 1.02),
              title="Coverage of the intervals for the hazard area")
    PA.curves([x for x in curve if np.isfinite(x["median_rel_width"]) and x["median_rel_width"] > 0],
              out / "width_by_level", x="level", y="median_rel_width", series="series", logy=True,
              xlabel="nominal level", ylabel="median width / predicted area", title="Width of the intervals")
    PA.dots([{"label": x["method"], "series": x["hazard"], "value": x["coverage"], "lo": x["lo"], "hi": x["hi"]}
             for x in ladder], out / "ladder_coverage", label="label", value="value", lo="lo", hi="hi", series="series",
            xlabel=f"coverage at the nominal level {level:.0%}", vlines={"nominal": level},
            title="Coverage of every interval (held-out events)")
    PA.dots([{"label": x["method"], "series": x["hazard"], "value": x["width"], "lo": x["width"], "hi": x["width"]}
             for x in ladder if np.isfinite(x["width"])], out / "ladder_width", label="label", value="value", lo="lo",
            hi="hi", series="series", xlabel="median width / predicted area", title="Width of every interval")
    ter = [{"label": f"{x['method']}: {x['group']}", "series": x["hazard"], "value": x["coverage"], "lo": x["lo"],
            "hi": x["hi"]} for x in cond if x["variant"] == "main" and x["by"] == "predicted share"
           and x["method"] in (SYM, T, TM, AD)]
    PA.dots(ter, out / "coverage_by_predicted_share", label="label", value="value", lo="lo", hi="hi", series="series",
            xlabel="coverage within a tercile of the predicted hazard share", vlines={"nominal": level},
            title="Conditional coverage")
    if importance:
        PA.dots([{"label": f"{x['descriptor']} ({x['model']})", "series": x["scope"], "value": x["coefficient"],
                  "lo": x["lo"], "hi": x["hi"]} for x in importance], out / "descriptor_coefficients", label="label",
                value="value", lo="lo", hi="hi", series="series", vlines={"": 0.0},
                xlabel="standardised ridge coefficient (5 % to 95 % of the fits)",
                title="Descriptors of the adaptive interval")
        write_csv(out / "importance.csv", importance)
    if seeds_rows:
        PA.curves([{"series": f"{x['method']} ({x['hazard']})", "coverage": x["coverage"], "width": x["width"]}
                   for x in seeds_rows if x["method"] in (SYM, T, AD)], out / "seeds", x="width", y="coverage",
                  series="series", xlabel="median width / predicted area", ylabel="coverage", lines=False,
                  hlines={"nominal": level}, title="Each training seed")
    if shifts:
        PA.dots([{"label": f"{x['scope']}: {x['group'][:38]}", "series": x["method"], "value": x["coverage"],
                  "lo": x["lo"], "hi": x["hi"]} for x in shifts if x["method"] in (T, selected) and x["events"] > 0],
                out / "stress_tests", label="label", value="value", lo="lo", hi="hi", series="series",
                xlabel="coverage", vlines={"nominal": level}, title="Stress tests")
    for name in judged:
        part = [x for x in at_level if x["scope"] == name and x["method"] == selected and x["set"] == "corpus"]
        PA.area_intervals(part, out / f"areas_{name}", floor=0.5 * px_km2,
                          title=f"Selected {level:.0%} interval: {tabs[name].hazard}")
    log_table("intervals: gates", [{"gate": k, "verdict": v["verdict"], "why": v["why"]} for k, v in checks.items()],
              max_width=200)
    words = ", ".join(f"{k} {v['verdict']}" for k, v in checks.items())
    return {"verdict": checks["M1"]["verdict"], "why": f"{words}; selected interval: {selected}", "checks": checks,
            "level": level, "selected": selected, "admissible": j["admissible"], "means": means,
            "scopes": sorted(tabs), "variants": variants_done, "failed": failed, "not_ready": absent,
            "stamp": str([(h, m, round(v["coverage"], 4), round(v["width"], 4)) for h in judged
                          for m, v in means[h].items() if m in (SYM, T, TM, AD)]) + selected}
