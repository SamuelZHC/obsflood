"""Stage `extent` (gate R4, docs/dev/R13_SPEC.md section 5): an outer and an inner extent map with a risk guarantee
that takes the event as the unit.

Maps. With u the centred logit of a scored pixel (the hard map is u >= 0) and a threshold lambda >= 0:

    outer map   {u >= -lambda_out}     meant to hold the hazard: it grows with lambda
    inner map   {u >= lambda_in}       meant to be hazard throughout: it shrinks as lambda grows

Losses of one event (the contract's row R4), both in [0, 1]:

    outer   hazard pixels outside the outer map / hazard pixels            (0 for an event without hazard)
    inner   pixels of the inner map that are not hazard / its pixels       (0 when the inner map is empty)

Grid. lambda runs over the bin edges of the chip summaries: 0, 0.05, ..., 12.0 (`step_bins` x the bin width of
units.FINE up to its limit), so every map is an exact sum of histogram bins. The end bins of a summary hold the
logits beyond +-12, so at lambda = 12 the outer map is every scored pixel (loss 0) and the inner map is empty by
definition (loss 0): the largest threshold always controls both losses.

Calibration (conformal risk control, Angelopoulos et al. 2024, with the event as the unit). For outer fold f the
calibration events are the corpus events of the other folds read through their training reading for f, the tested
events those of f through their target reading (`units.assert_cross_fitted`). With m calibration events and their
losses L_i(lambda), the threshold is the smallest lambda of the grid with

    (m x mean_i L_i(lambda) + 1) / (m + 1) <= alpha,        alpha = 0.10

which needs m >= 9 to hold anywhere; when no lambda of the grid meets it the largest one is used and the fold is
counted as `not found` (both maps are then trivial).

Monotonicity. The rule above carries its guarantee only when every L_i is non-increasing in lambda. The outer loss
is, by construction, and this is asserted. The inner loss is a share of false pixels among the pixels of a shrinking
map and is NOT monotone in general (the pixels with the highest logits of an event may be the wrong ones). The stage
therefore calibrates the inner threshold on the monotone envelope max over lambda' >= lambda of L_i(lambda'), which
is non-increasing (asserted), is never below the loss itself, and so keeps the guarantee for the loss of the
contract at the price of a larger threshold. The loss of the contract (not the envelope) is what the gate reads; the
envelope's mean is reported next to it. A hazard with a calibration that found no threshold is not judged: its
trivial maps have a loss of zero, which would pass the gate without showing anything.

What the guarantee is. Under exchangeable events the EXPECTED loss of a new event is at most alpha: on average over
events at most 10 % of the hazard lies outside the outer map, and at most 10 % of the inner map is not hazard. It is
not a containment probability: nothing says that the hazard of 90 % of the events lies inside their outer map, and
a single event may lose much more than alpha. The share of events with a loss of at most alpha and the share whose
labelled area lies between the inner and the outer area are reported as descriptions, not as guarantees.

Reported with it: thresholds calibrated on the pooled pixels of the calibration events (the same two losses on the
summed histogram; smallest lambda with a pooled loss of at most alpha, the inner one on its envelope), which control
the loss of the average pixel and not of the average event; per event the outer and inner areas, their ratio and
whether the labelled area lies between them; the mean loss by tercile of the predicted hazard share; every mean with
a percentile bootstrap interval over linked groups.

Gate R4: on both hazards the mean loss of the tested events is at most 0.13 for both maps (mean over the training
seeds of the scope means). Scopes: the primary and the seed scopes of each hazard. Reference events are not tested.
Three further rules of the gate (`judge`, `run`):

    empty inner maps   the envelope can push the inner threshold so high that the inner map of most events is empty,
                       and an empty map has a loss of zero. A hazard on which more than 10 % of the tested events
                       have an empty inner map (mean over the seeds) FAILS the inner clause: an empty map is not a
                       product. The share is judged only when every calibration found a threshold (the fallback
                       of a calibration without one makes every inner map empty by definition).
    no threshold       a hazard with a calibration that found no threshold is not judged, unless the mean loss of
                       its tested events already exceeds the limit: the trivial maps of that fold only lower the
                       mean, so the hazard fails.
    missing scopes     a hazard with fewer finished scopes than the configuration enables (the primary scope and
                       `r12.variants.seeds` - 1 seed scopes) cannot pass: undetermined unless it fails on the scopes
                       that finished.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..console import get_logger, log_table, progress
from ..io import write_csv
from . import events as E
from . import intervals as IV
from . import plots_area as PA
from . import tables as TB
from . import units as U
from . import viz
from .core import DataProblem, MissingInput, R12, rng_for

log = get_logger("r12")
DEFAULTS = {"step_bins": 1,            # grid step of lambda in bins of the chip summaries (1 bin = 0.05 logit units)
            "parts": 3}                # quantile groups of the predicted hazard share (terciles)
QUICK: dict = {}
SYNTHETIC: dict = {}
GATE = {"alpha": 0.10, "limit": 0.13, "empty_limit": 0.10}
EVENT_RULE, PIXEL_RULE = "event-level", "pixel-pooled"
RULES = (EVENT_RULE, PIXEL_RULE)
MAPS = ("outer", "inner")
TOL = 1e-12


# ------------------------------------------------------------------------------------------- bootstrap
def boot_ratio(num, den, groups: Sequence, rng: np.random.Generator, n_boot: int, conf: float = 0.95) -> dict:
    """{'estimate', 'lo', 'hi', 'n', 'groups'} of sum(num) / sum(den) over rows, with a percentile interval from a
    bootstrap of the linked groups of the rows (whole groups are drawn with replacement). nan without rows or with a
    zero denominator; no interval with fewer than two groups."""
    num, den = np.asarray(num, np.float64).ravel(), np.asarray(den, np.float64).ravel()
    nan = float("nan")
    out = {"estimate": nan, "lo": nan, "hi": nan, "n": int(num.size), "groups": 0}
    if not num.size:
        return out
    _, gi = np.unique(np.asarray([str(g) for g in groups]), return_inverse=True)
    n = int(gi.max()) + 1
    out["groups"] = n
    total = float(den.sum())
    if total != 0:
        out["estimate"] = float(num.sum() / total)
    if n < 2 or n_boot < 1:
        return out
    a, b = np.bincount(gi, num, minlength=n), np.bincount(gi, den, minlength=n)
    pick = rng.integers(0, n, size=(int(n_boot), n))
    top, bottom = a[pick].sum(1), b[pick].sum(1)
    ok = bottom != 0
    if ok.any():
        lo, hi = np.quantile(top[ok] / bottom[ok], [(1.0 - conf) / 2.0, (1.0 + conf) / 2.0])
        out["lo"], out["hi"] = float(lo), float(hi)
    return out


def boot_mean(values, groups: Sequence, rng: np.random.Generator, n_boot: int, conf: float = 0.95) -> dict:
    """Mean over the rows with a finite value, with the bootstrap interval of `boot_ratio` over their linked groups."""
    v = np.asarray(values, np.float64).ravel()
    ok = np.isfinite(v)
    return boot_ratio(v[ok], np.ones(int(ok.sum())), [g for g, keep in zip(groups, ok) if keep], rng, n_boot, conf)


# ------------------------------------------------------------------------------------------- maps and losses
def steps(step_bins: int = 1, bins: U.Bins = U.FINE) -> np.ndarray:
    """The grid of thresholds as numbers of bins: 0, step, ..., bins.zero (lambda = steps / bins.per_unit, from 0 to
    the bin limit). The step must divide the number of bins on one side, so that the limit is on the grid."""
    step = int(step_bins)
    if step < 1 or bins.zero % step:
        raise ValueError(f"r12.extent.step_bins must be a positive divisor of {bins.zero}, got {step_bins}")
    return np.arange(0, bins.zero + 1, step)


def thresholds(grid: np.ndarray, bins: U.Bins = U.FINE) -> np.ndarray:
    return np.asarray(grid, np.float64) / bins.per_unit


def tail_counts(hist: np.ndarray) -> np.ndarray:
    """(..., 2, bins + 1) pixels by label with a bin index of at least i, for i = 0 .. bins (the last entry is 0)."""
    h = np.asarray(hist, np.float64)
    c = np.cumsum(h[..., ::-1], axis=-1)[..., ::-1]
    return np.concatenate([c, np.zeros(c.shape[:-1] + (1,))], axis=-1)


def map_counts(hist: np.ndarray, grid: np.ndarray, bins: U.Bins = U.FINE) -> dict:
    """Counts behind the two maps of a histogram (..., 2, bins) at every threshold of the grid: {'hazard': (...,)
    hazard pixels, 'outer_hazard', 'outer_pixels', 'inner_false', 'inner_pixels': (..., G)}."""
    t = tail_counts(hist)
    out_i, in_i = bins.zero - np.asarray(grid), bins.zero + np.asarray(grid)
    return {"hazard": t[..., 1, 0], "outer_hazard": t[..., 1, out_i], "outer_pixels": t[..., 0, out_i] + t[..., 1, out_i],
            "inner_false": t[..., 0, in_i], "inner_pixels": t[..., 0, in_i] + t[..., 1, in_i]}


def losses(hist: np.ndarray, grid: np.ndarray, bins: U.Bins = U.FINE) -> tuple[np.ndarray, np.ndarray]:
    """(outer, inner) losses (..., G) of a histogram (..., 2, bins) at every threshold of the grid (module
    docstring): the outer loss is 0 without hazard, the inner loss 0 for an empty inner map."""
    c = map_counts(hist, grid, bins)
    n1 = c["hazard"][..., None]
    missed = n1 - c["outer_hazard"]
    outer = np.divide(missed, n1, out=np.zeros_like(missed), where=n1 > 0)
    inner = np.divide(c["inner_false"], c["inner_pixels"], out=np.zeros_like(c["inner_false"]),
                      where=c["inner_pixels"] > 0)
    return outer, inner


def envelope(loss: np.ndarray) -> np.ndarray:
    """The smallest non-increasing function of the threshold that is nowhere below the loss: the running maximum
    from the largest threshold down (last axis)."""
    return np.maximum.accumulate(np.asarray(loss, np.float64)[..., ::-1], axis=-1)[..., ::-1]


def assert_monotone(loss: np.ndarray, what: str) -> None:
    """Every row of `loss` (..., G) is non-increasing in the threshold; AssertionError otherwise."""
    loss = np.asarray(loss, np.float64)
    if loss.shape[-1] > 1 and bool((np.diff(loss, axis=-1) > 1e-9).any()):
        raise AssertionError(f"{what}: the loss is not non-increasing in the threshold")


def risk_bound(loss: np.ndarray) -> np.ndarray:
    """(G,) the calibration quantity of conformal risk control for losses (m, G) bounded by 1:
    (m x mean loss + 1) / (m + 1)."""
    loss = np.asarray(loss, np.float64)
    m = loss.shape[0]
    return (loss.sum(0) + 1.0) / (m + 1.0)


def first_below(curve: np.ndarray, alpha: float) -> tuple[int, bool]:
    """(index, found): the smallest index of a non-increasing curve with a value of at most alpha; the last index
    and False when there is none."""
    ok = np.flatnonzero(np.asarray(curve, np.float64) <= float(alpha) + TOL)
    return (int(ok[0]), True) if ok.size else (len(curve) - 1, False)


def crc_choice(loss: np.ndarray, alpha: float, what: str = "loss") -> tuple[int, bool, np.ndarray]:
    """(grid index, found, bound curve) of conformal risk control on the losses (m, G) of m calibration events,
    which must be non-increasing in the threshold (asserted)."""
    loss = np.asarray(loss, np.float64)
    if loss.ndim != 2 or loss.shape[0] < 1:
        raise ValueError(f"{what}: losses of shape {loss.shape}: at least one calibration event is needed")
    assert_monotone(loss, what)
    bound = risk_bound(loss)
    j, found = first_below(bound, alpha)
    return j, found, bound


def calibrate(hists: np.ndarray, grid: np.ndarray, alpha: float) -> dict:
    """Thresholds of one calibration set, hists (m, 2, bins): {rule: {map: grid index}, 'found': {rule: {map: bool}},
    'curves': {rule: {map: (G,) the curve that was thresholded}}}. Event-level: conformal risk control on the event
    losses (inner: on their envelopes). Pixel-pooled: the same two losses on the summed histogram (inner: its
    envelope), smallest threshold with a pooled loss of at most alpha."""
    outer, inner = losses(hists, grid)
    env = envelope(inner)
    assert_monotone(env, "envelope of the inner loss")
    j_out, f_out, c_out = crc_choice(outer, alpha, "outer loss")
    j_in, f_in, c_in = crc_choice(env, alpha, "envelope of the inner loss")
    p_outer, p_inner = losses(np.asarray(hists, np.float64).sum(0), grid)
    p_env = envelope(p_inner)
    assert_monotone(p_outer, "pooled outer loss")
    pj_out, pf_out = first_below(p_outer, alpha)
    pj_in, pf_in = first_below(p_env, alpha)
    return {EVENT_RULE: {"outer": j_out, "inner": j_in}, PIXEL_RULE: {"outer": pj_out, "inner": pj_in},
            "found": {EVENT_RULE: {"outer": f_out, "inner": f_in}, PIXEL_RULE: {"outer": pf_out, "inner": pf_in}},
            "curves": {EVENT_RULE: {"outer": c_out, "inner": c_in}, PIXEL_RULE: {"outer": p_outer, "inner": p_env}},
            "events": int(np.asarray(hists).shape[0])}


def evaluate(hist: np.ndarray, grid: np.ndarray, j_out: int, j_in: int) -> dict:
    """One tested event (2, bins) under the thresholds with grid indices j_out and j_in: its two losses, the
    envelope of its inner loss, the areas of the two maps (pixels), their ratio (nan for an empty inner map) and
    whether its labelled hazard area lies between the inner and the outer area."""
    c = map_counts(hist, grid)
    outer, inner = losses(hist, grid)
    a_out, a_in, true = float(c["outer_pixels"][j_out]), float(c["inner_pixels"][j_in]), float(c["hazard"])
    return {"loss_outer": float(outer[j_out]), "loss_inner": float(inner[j_in]),
            "loss_inner_envelope": float(envelope(inner)[j_in]), "outer_area": a_out, "inner_area": a_in,
            "ratio": a_out / a_in if a_in > 0 else float("nan"), "between": bool(a_in <= true <= a_out)}


def cross_fit(target: np.ndarray, training: np.ndarray, fold: np.ndarray, grid: np.ndarray, alpha: float,
              check=None) -> tuple[list, list]:
    """(event rows, fold records) of one scope. `target` (E, 2, bins): every corpus event through its target reading;
    `training` (E, k, 2, bins): event i as a training event of outer fold g at [i, g] (unused for g = fold[i]);
    `fold` (E,). For every outer fold the thresholds come from the events of the other folds (training readings) and
    are applied to its own events (target readings). `check(calibration indices, f, tested indices)` is called per
    fold (the cross-fitting check). Event rows carry both rules; a fold without calibration events is an error."""
    fold = np.asarray(fold, np.int64)
    lam = thresholds(grid)
    rows, records = [], []
    for f in range(training.shape[1]):
        cal, test = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        if not test.size:
            continue
        if not cal.size:
            raise DataProblem(f"fold {f}: no calibration event")
        if check is not None:
            check(cal, f, test)
        fit = calibrate(training[cal, f], grid, alpha)
        records.append({"fold": f, "calibration_events": int(cal.size), "tested_events": int(test.size), **fit})
        for i in test:
            row = {"index": int(i), "fold": f}
            for rule in RULES:
                j_out, j_in = fit[rule]["outer"], fit[rule]["inner"]
                row[rule] = {"lambda_outer": float(lam[j_out]), "lambda_inner": float(lam[j_in]),
                             **evaluate(target[i], grid, j_out, j_in)}
            rows.append(row)
    return rows, records


# ------------------------------------------------------------------------------------------- summaries and the gate
def tercile_means(values: np.ndarray, key: np.ndarray, parts: int = 3) -> list:
    """Mean of `values` within the `parts` quantile groups of `key` (nan for an empty group)."""
    values, key = np.asarray(values, np.float64), np.asarray(key, np.float64)
    cuts = np.quantile(key, np.arange(1, parts) / parts) if key.size else np.zeros(parts - 1)
    g = np.searchsorted(cuts, key, side="right")
    return [float(values[g == i].mean()) if bool((g == i).any()) else float("nan") for i in range(parts)]


def summarise(rows: Sequence[Mapping], rule: str, alpha: float, parts: int, rng_of, n_boot: int) -> dict:
    """The numbers of one scope and rule over its tested events (rows with 'group', 'true', 'pred_share' and the
    per-rule values of `cross_fit`); `rng_of(what)` gives the generator of a bootstrap."""
    groups = [x["group"] for x in rows]
    col = lambda key: np.array([x[rule][key] for x in rows], np.float64)
    share = np.array([x["pred_share"] for x in rows], np.float64)
    hazard = np.array([x["true"] > 0 for x in rows], bool)
    ratio = col("ratio")
    fin = ratio[np.isfinite(ratio)]
    out = {"events": len(rows), "events_without_hazard": int((~hazard).sum()),
           "inner_map_empty": int((col("inner_area") <= 0).sum()),
           "median_ratio": float(np.median(fin)) if fin.size else float("nan"),
           "median_lambda_outer": float(np.median(col("lambda_outer"))) if rows else float("nan"),
           "median_lambda_inner": float(np.median(col("lambda_inner"))) if rows else float("nan"),
           "between": boot_mean(col("between"), groups, rng_of("between"), n_boot),
           "inner_envelope": boot_mean(col("loss_inner_envelope"), groups, rng_of("envelope"), n_boot),
           "outer_with_hazard": boot_mean(col("loss_outer")[hazard], [g for g, h in zip(groups, hazard) if h],
                                          rng_of("with hazard"), n_boot)}
    for name in MAPS:
        loss = col(f"loss_{name}")
        out[name] = boot_mean(loss, groups, rng_of(name), n_boot)
        out[f"{name}_within_alpha"] = boot_mean(loss <= alpha + TOL, groups, rng_of(f"{name} within"), n_boot)
        out[f"{name}_terciles"] = tercile_means(loss, share, parts)
    return out


def judge(outer: float, inner: float, limit: float = GATE["limit"], without_threshold: int = 0,
          empty_share: float = 0.0, empty_limit: float = GATE["empty_limit"]) -> bool | None:
    """Gate R4 for one hazard from its mean losses (means over the seeds) and the share of its tested events whose
    inner map is empty (mean over the seeds). None when a loss is not a number. False when a loss is larger than
    `limit`, whatever else holds: the trivial maps of a calibration without a threshold have a loss of zero and can
    only lower the mean. Otherwise None when `without_threshold` > 0: that many calibrations (fold, map and scope)
    met the rule at no threshold of the grid and fell back to the largest one, where the maps are trivial and their
    loss of zero says nothing. Otherwise False when `empty_share` is larger than `empty_limit` (the inner clause
    fails: an empty map is not a product; nan counts as not shown), and True when it is not."""
    if not (np.isfinite(outer) and np.isfinite(inner)):
        return None
    if outer > limit + 1e-9 or inner > limit + 1e-9:
        return False
    if int(without_threshold) > 0:
        return None
    return bool(np.isfinite(empty_share) and empty_share <= empty_limit + 1e-9)


def expected_scopes(r: R12, hazard: str) -> list[str]:
    """The scopes the gate of a hazard needs: its primary scope and the seed scopes the configuration enables."""
    return [sc.name for sc in r.variants() if sc.hazard == hazard and sc.variant in ("main", "seed")]


def seed_means(summary: Sequence[Mapping], hazard: str, rule: str = EVENT_RULE) -> dict:
    """{'outer', 'inner': means over the main and seed scopes of a hazard of their mean tested loss, 'seeds',
    'events': tested events of the first scope, 'without_threshold': calibrations (fold and map, over the scopes)
    that found no threshold, 'empty': mean over the scopes of the share of their tested events with an empty inner
    map, 'per_seed'} from the rows of the summary table."""
    per = [x for x in summary if x["hazard"] == hazard and x["variant"] in ("main", "seed") and x["rule"] == rule]
    if not per:
        return {"outer": float("nan"), "inner": float("nan"), "seeds": 0, "events": 0, "without_threshold": 0,
                "empty": float("nan"), "per_seed": []}
    return {"outer": float(np.mean([x["mean outer loss"] for x in per])),
            "inner": float(np.mean([x["mean inner loss"] for x in per])), "seeds": len(per),
            "events": int(per[0]["events"]),
            "empty": float(np.mean([x.get("inner map empty", 0) / max(int(x["events"]), 1) for x in per])),
            "without_threshold": int(sum(x.get("folds without a threshold (outer)", 0)
                                         + x.get("folds without a threshold (inner)", 0) for x in per)),
            "per_seed": [{"scope": x["scope"], "outer": x["mean outer loss"], "inner": x["mean inner loss"]} for x in per]}


# ------------------------------------------------------------------------------------------- figures
def threshold_figure(rows: Sequence[Mapping], chosen: Mapping, stem, *, alpha: float, title: str = "") -> list:
    """The calibration curves of one outer fold against the threshold: per map the event-level quantity
    (m x mean loss + 1) / (m + 1) (solid) and the loss of the pooled pixels (dashed), with the chosen thresholds as
    vertical lines of the same colour and style. Rows {'map', 'rule', 'threshold', 'value'}; `chosen`
    {(map, rule): threshold}. The rows are written to <stem>.csv."""
    plt = viz._plt()
    write_csv(Path(stem).with_suffix(".csv"), rows)
    fig, ax = plt.subplots(figsize=(3.9, 2.8))
    top = 0.0
    for i, name in enumerate(MAPS):
        for rule, ls in ((EVENT_RULE, "-"), (PIXEL_RULE, "--")):
            pts = sorted((x for x in rows if x["map"] == name and x["rule"] == rule), key=lambda x: x["threshold"])
            if not pts:
                continue
            col = viz.PALETTE[i % len(viz.PALETTE)]
            ys = [x["value"] for x in pts]
            top = max(top, max(ys))
            ax.plot([x["threshold"] for x in pts], ys, color=col, ls=ls, marker="none", label=f"{name} map, {rule}")
            if (name, rule) in chosen:
                ax.axvline(chosen[(name, rule)], color=col, ls=ls, lw=0.8, alpha=0.8)
    ax.axhline(alpha, color="0.3", lw=0.8, ls=":", label=f"alpha = {alpha:g}")
    ax.set_ylim(0.0, min(1.02, max(1.15 * top, 2.0 * alpha)))
    ax.set_xlabel("threshold $\\lambda$ (logit units); vertical lines: the chosen thresholds")
    ax.set_ylabel("calibration loss")
    if title:
        ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    return viz.save(fig, stem)


# ------------------------------------------------------------------------------------------- the stage
def read_scope(r: R12, scope) -> dict:
    """The corpus events of a scope with a labelled pixel: their histograms summed over the chips, through the target
    reading and through the training reading of every other outer fold."""
    store = E.store_of(r, scope)
    table = TB.Table.load(r.stage_dir("tables") / scope.name)
    un = U.Units.open(r, scope, store, r.stage_dir("tables") / "units" / scope.name)
    idx = np.flatnonzero(table.corpus)
    if not idx.size:
        raise DataProblem(f"extent ({scope.name}): the event table holds no corpus event")
    k = store.k
    target = np.zeros((idx.size, 2, U.FINE.n))
    training = np.zeros((idx.size, k, 2, U.FINE.n))
    for row, i in enumerate(progress(idx, desc=f"extent ({scope.name}): reading the chip summaries", unit="event")):
        eu = un.load(table.names[i])
        f = int(table.fold[i])
        target[row] = eu.target().hist.sum(0)
        for g in range(k):
            if g != f:
                training[row, g] = eu.training(g).hist.sum(0)
    names = [table.names[i] for i in idx]
    return {"store": store, "names": names, "fold": table.fold[idx].astype(np.int64),
            "group": [table.group[i] for i in idx], "source": [table.source[i] for i in idx],
            "pred": table.pred[idx, 0], "pixels": table.pixels[idx], "true": table.true[idx],
            "target": target, "training": training, "reference_events": int((~table.corpus).sum())}


def run_scope(r: R12, scope, s: Mapping, grid: np.ndarray) -> dict:
    alpha = GATE["alpha"]
    d = read_scope(r, scope)
    store, names = d["store"], d["names"]
    check = lambda cal, f, test: U.assert_cross_fitted(store, [names[i] for i in cal], f, [names[i] for i in test])
    raw, records = cross_fit(d["target"], d["training"], d["fold"], grid, alpha, check)
    rows = []
    for x in raw:
        i = x["index"]
        rows.append({"scope": scope.name, "hazard": scope.hazard, "variant": scope.variant, "event": names[i],
                     "fold": x["fold"], "group": d["group"][i], "source": d["source"][i],
                     "pixels": float(d["pixels"][i]), "true": float(d["true"][i]), "pred": float(d["pred"][i]),
                     "pred_share": float(d["pred"][i] / max(d["pixels"][i], 1.0)),
                     **{rule: x[rule] for rule in RULES}})
    summary = []
    for rule in RULES:
        m = summarise(rows, rule, alpha, int(s["parts"]),
                      lambda what, rule=rule: rng_for(r.seed, "extent", "bootstrap", scope.name, rule, what), r.n_boot)
        not_found = {name: sum(1 for rec in records if not rec["found"][rule][name]) for name in MAPS}
        summary.append({
            "scope": scope.name, "hazard": scope.hazard, "variant": scope.variant, "rule": rule, "events": m["events"],
            "mean outer loss": m["outer"]["estimate"], "outer lo": m["outer"]["lo"], "outer hi": m["outer"]["hi"],
            "mean inner loss": m["inner"]["estimate"], "inner lo": m["inner"]["lo"], "inner hi": m["inner"]["hi"],
            "mean inner loss (envelope)": m["inner_envelope"]["estimate"],
            "mean outer loss, events with hazard": m["outer_with_hazard"]["estimate"],
            "events without hazard": m["events_without_hazard"],
            "share with outer loss within alpha": m["outer_within_alpha"]["estimate"],
            "share with inner loss within alpha": m["inner_within_alpha"]["estimate"],
            "labelled area between inner and outer": m["between"]["estimate"],
            "between lo": m["between"]["lo"], "between hi": m["between"]["hi"],
            "median outer / inner area": m["median_ratio"], "inner map empty": m["inner_map_empty"],
            "median lambda outer": m["median_lambda_outer"], "median lambda inner": m["median_lambda_inner"],
            "folds without a threshold (outer)": not_found["outer"],
            "folds without a threshold (inner)": not_found["inner"],
            **{f"outer loss, tercile {i + 1} of the predicted share": v for i, v in enumerate(m["outer_terciles"])},
            **{f"inner loss, tercile {i + 1} of the predicted share": v for i, v in enumerate(m["inner_terciles"])}})
    lam = thresholds(grid)
    folds = [{"scope": scope.name, "fold": rec["fold"], "calibration events": rec["calibration_events"],
              "tested events": rec["tested_events"], "rule": rule,
              "lambda outer": float(lam[rec[rule]["outer"]]), "lambda inner": float(lam[rec[rule]["inner"]]),
              "outer found": rec["found"][rule]["outer"], "inner found": rec["found"][rule]["inner"]}
             for rec in records for rule in RULES]
    curves = [{"scope": scope.name, "fold": rec["fold"], "map": name, "rule": rule, "threshold": float(t),
               "value": float(v)} for rec in records for rule in RULES for name in MAPS
              for t, v in zip(lam, rec["curves"][rule][name])]
    first = records[0]
    chosen = {(name, rule): float(lam[first[rule][name]]) for rule in RULES for name in MAPS}
    return {"rows": rows, "summary": summary, "folds": folds, "curves": curves, "chosen": chosen,
            "figure_fold": first["fold"], "reference_events": d["reference_events"], "label": scope.label}


def flat(rows: Sequence[Mapping]) -> list:
    """The per-event rows with one line per event and rule (for the CSV)."""
    return [{**{k: v for k, v in x.items() if k not in RULES}, "rule": rule, **x[rule]} for x in rows for rule in RULES]


def run(r: R12, out: Path) -> dict:
    s = r.stage_settings("extent", DEFAULTS)
    alpha, limit = GATE["alpha"], GATE["limit"]
    grid = steps(int(s["step_bins"]))
    lam = thresholds(grid)
    hazards = [sc.name for sc in r.scopes()]
    scopes = [sc for sc in TB.available(r) if sc.variant in ("main", "seed")]
    if not any(sc.name == hazards[0] for sc in scopes):
        raise MissingInput("the stage tables holds no event table of the primary flood scope: run it first")
    log.info(f"extent: thresholds on the grid {lam[0]:g}, {lam[1]:g}, ..., {lam[-1]:g} ({len(lam)} values); alpha = "
             f"{alpha:g}; scopes: {', '.join(sc.name for sc in scopes)}")
    done, failed = {}, {}
    for sc in scopes:
        try:
            done[sc.name] = run_scope(r, sc, s, grid)
        except Exception as exc:  # noqa: BLE001 - another scope must not cost the results of the primary one
            if sc.name == hazards[0]:
                raise
            import traceback
            log.error(f"extent ({sc.name}) failed; the other scopes are kept:\n"
                      + "".join(traceback.format_exception(exc))[-2000:])
            failed[sc.name] = f"{type(exc).__name__}: {exc}"[:300]
    summary = [x for m in done.values() for x in m["summary"]]
    rows = [x for m in done.values() for x in m["rows"]]
    write_csv(out / "events.csv", flat(rows))
    write_csv(out / "summary.csv", summary)
    write_csv(out / "folds.csv", [x for m in done.values() for x in m["folds"]])
    write_csv(out / "calibration_curves.csv", [x for m in done.values() for x in m["curves"]])
    for name, m in done.items():
        if name not in hazards:
            continue
        mine = m["rows"]
        fold = m["figure_fold"]
        threshold_figure([{k: v for k, v in x.items() if k not in ("scope", "fold")} for x in m["curves"]
                          if x["fold"] == fold], m["chosen"], out / f"loss_by_threshold_{name}", alpha=alpha,
                         title=f"Calibration events of fold {fold}: {m['label']}")
        PA.ecdf({f"{mp} map, {rule}": [x[rule][f"loss_{mp}"] for x in mine] for mp in MAPS for rule in RULES},
                out / f"event_losses_{name}", xlabel="loss of a tested event", vlines={f"alpha = {alpha:g}": alpha},
                title=f"Loss of the extent maps: {m['label']}")
        PA.ecdf({rule: [x[rule]["ratio"] for x in mine] for rule in RULES}, out / f"area_ratio_{name}",
                xlabel="outer area / inner area\n(events with an empty inner map are not drawn)", logx=True,
                title=f"Between the two maps: {m['label']}")
    show = ("scope", "rule", "events", "mean outer loss", "outer lo", "outer hi", "mean inner loss", "inner lo",
            "inner hi", "mean inner loss (envelope)", "labelled area between inner and outer",
            "median outer / inner area", "inner map empty", "median lambda outer", "median lambda inner")
    log_table(f"extent: mean loss of the tested events at alpha = {alpha:g} (95 % bootstrap intervals over linked "
              "groups; a guarantee on the expected loss over events, not a containment probability)",
              [{k: x[k] for k in show} for x in summary], max_width=30)
    log_table("extent: what is reported with it",
              [{k: v for k, v in x.items() if k not in show[2:] and k not in ("hazard", "variant")} for x in summary],
              max_width=30)

    judged = [h for h in hazards if h in done]
    means = {h: seed_means(summary, h) for h in judged}
    pooled = {h: seed_means(summary, h, PIXEL_RULE) for h in judged}
    states = {h: judge(v["outer"], v["inner"], limit, v["without_threshold"], v["empty"]) for h, v in means.items()}
    # a hazard with fewer finished scopes than the configuration enables cannot pass: its mean is not over the seeds
    lacking = {h: [n for n in expected_scopes(r, h) if n not in done] for h in judged}
    lacking = {h: v for h, v in lacking.items() if v}
    states = {h: None if v is True and h in lacking else v for h, v in states.items()}
    passed = IV.gate(r, states, hazards)
    absent = [h for h in hazards if h not in judged]
    n_min = min(v["events"] for v in means.values())
    first = lambda h, rule: next(x for x in summary if x["scope"] == h and x["rule"] == rule)
    why = "; ".join(
        f"{h}: mean loss of the tested events {v['outer']:.3f} (outer) and {v['inner']:.3f} (inner), mean of "
        f"{v['seeds']} seeds over {v['events']} events (needs at most {limit:g} for both); inner map empty for "
        f"{v['empty']:.0%} of the tested events (mean over seeds; more than {GATE['empty_limit']:.0%} fails the inner "
        "clause)"
        + ((f"; {v['without_threshold']} calibrations (fold and map) met the rule at no threshold, too few "
            "calibration events (nine are the minimum) or losses too large: their maps are trivial; "
            + ("FAILS all the same: a mean loss exceeds the limit although those maps have a loss of zero"
               if states[h] is False else "NOT JUDGED (the share of empty inner maps is not judged either)"))
           if v["without_threshold"] else
           "; FAILS the inner clause: too many empty inner maps" if v["empty"] > GATE["empty_limit"] + 1e-9 else "")
        + ("; UNDETERMINED unless failing: "
           + ", ".join(n + (" (failed)" if n in failed else " (no event table)") for n in lacking[h])
           + f" did not finish, the means are over {v['seeds']} of {len(expected_scopes(r, h))} scopes"
           if h in lacking else "")
        + "; pixel-pooled thresholds "
        f"{pooled[h]['outer']:.3f} and {pooled[h]['inner']:.3f}; primary scope: median outer / inner area "
        f"{first(h, EVENT_RULE)['median outer / inner area']:.2f}, labelled area between the two for "
        f"{first(h, EVENT_RULE)['labelled area between inner and outer']:.0%} of the events, "
        f"{first(h, EVENT_RULE)['inner map empty']} events with an empty inner map" for h, v in means.items())
    why += (f"; not judged on {absent}: the gate needs every hazard of the round" if absent else "")
    why += "; the guarantee is on the expected loss over events, not a containment probability"
    verdict = r.verdict(passed, n_min)
    log_table("extent: gate", [{"gate": "R4", "verdict": verdict, "why": why}], max_width=200)
    return {"verdict": verdict, "why": why,
            "checks": {"R4": {"verdict": verdict, "why": why, "by_hazard": states}}, "gate": GATE,
            "grid": {"first": float(lam[0]), "step": float(lam[1] - lam[0]), "last": float(lam[-1]), "values": len(lam)},
            "means": means, "pixel_pooled": pooled, "scopes": sorted(done), "failed": failed, "not_ready": absent,
            "incomplete": lacking,
            "reference_events_not_tested": {n: m["reference_events"] for n, m in done.items()},
            "stamp": str([(h, round(v["outer"], 5), round(v["inner"], 5), v["seeds"], v["events"])
                          for h, v in means.items()]) + str(sorted(failed))}
