"""Stage `labels` (B4): what do reference points buy for the hazard area of an event?

The sample. The scored, labelled pixels of a held-out event (outer view) are the population. The base map splits it
into two strata, mapped hazard (u >= 0) and mapped background (u < 0), and n reference points are drawn without
replacement as a stratified simple random sample with *equal allocation*: n / 2 points in each stratum (a stratum
smaller than its share is taken whole and the rest goes to the other). Equal allocation is the usual choice of
accuracy assessment when the mapped class is rare: proportional allocation would put almost every point in the
background. Budgets are nested: the points of a smaller budget are the first points of the larger one, which is
again a simple random sample of each stratum. The draws are exact resampling from the dense labels,
`replications` per event; coverage and widths are means over replications and then over events.

The budgets n are the setting `r12.labels.budgets` (points per event; 0 is the row without points).

Three estimators of the area A, each with an interval at the nominal level:

  (a) stratified          A^ = sum_h N_h ybar_h, variance sum_h N_h^2 (1 - n_h / N_h) s_h^2 / n_h, Normal interval
                          (design-based). With a rare class a stratum sample often holds no hazard point; its
                          estimated variance is then zero and the interval too short. The table therefore also
                          gives the exact variant: a Clopper-Pearson interval per stratum, combined by a union bound.
  (b) difference          A^ = sum_i p_i + sum_h N_h mean_h(y - p) with p the calibrated probability of the map:
                          the map's total plus the design-based estimate of its total error, variance as in (a) with
                          the residual y - p. This is prediction-powered inference for a mean: the mean prediction
                          over all pixels plus the mean rectifier (label minus prediction) over the labelled sample.
  (b') difference, t with a variance floor
                          the point estimate of (b) with an interval that cannot collapse when a stratum sample
                          shows no spread (`difference_floor`). With a rare class the residuals y - p of a stratum
                          sample are often all of one label and nearly identical, the estimated variance of (b) is
                          then close to zero and the Normal interval too short (81 to 87 % coverage at the nominal
                          90 % on floods in round 11). Two changes:
                            the floor   in stratum h the residual of a pixel lies in [a_h, b_h] with
                                        a_h = -max p and b_h = 1 - min p over all N_h pixels of the stratum (p is
                                        known everywhere, y is 0 or 1). The variance used for the stratum is
                                        max(s_h^2, f_h^2): s_h^2 is the sample variance of its n_h residuals
                                        (divisor n_h - 1) and f_h^2 the sample variance of the n_h residuals
                                        together with two pseudo-observations, one at a_h and one at b_h (n_h + 2
                                        values, divisor n_h + 1). With one point only f_h^2 exists and is used.
                                        Since b_h - a_h >= 1, f_h^2 >= (b_h - a_h)^2 / (2 (n_h + 1)) > 0: a stratum
                                        that is not a census always contributes, and its floor shrinks like 1 / n_h,
                                        the order of the variance of a class whose rate is too low to have been
                                        seen in n_h points. The variance is never below the one of (b), so the
                                        interval is never shorter than a t interval with the plain variance: this
                                        is the only sense in which it is conservative.
                            the t       the quantile is Student's t with the Satterthwaite degrees of freedom of
                                        the stratified design, (sum_h v_h)^2 / sum_h [v_h^2 / (n_h - 1)], with
                                        v_h = N_h^2 (1 - n_h / N_h) max(s_h^2, f_h^2) / n_h over the strata that are
                                        not a census; a stratum with a single point counts one degree of freedom,
                                        and the total is at least one.
                          No guarantee is claimed or proved for this interval: the pseudo-observations are a
                          regularisation, not a bound, and the truth of a skewed stratum can still fall outside.
                          Its coverage is measured by the table, next to the others.
  (c) model-based update  the posterior of the event effect and the chip effects of the error model of gate B3
                          (variance components of the event's fold from the stage `mixed`: fitted without the event)
                          given the points, by a Laplace approximation (Newton on the arrow-shaped Hessian), then
                          the predictive interval of the area from posterior draws pushed through each chip's
                          response to an offset. The effects live on the scale of the chips' area-matching
                          offsets, so a point is read as a draw from sigmoid(u + a + b_chip). Because the two
                          strata are sampled at very different rates and a single offset per chip is at best an
                          approximation, the points enter the likelihood with their design weights N_h / n_h,
                          rescaled to sum to the effective sample size (sum w)^2 / sum w^2: the weighted score
                          equation is then the one of the difference estimator (estimated total residual zero),
                          so the update aims at the area-matching offset instead of the offset of the over-sampled
                          stratum, and the information is not overstated. With n = 0 this is the prior predictive
                          interval. It is a model's credible interval, not a conformal one: its coverage is what
                          the table measures.

The relative half-width is half the interval width divided by (the estimator's own estimate + one pixel), the
quantity an analyst can compute; the median is over replications, then over events.

The continuum (`continuum.csv`, `continuum_<hazard>.png`): the relative half-width and the coverage of the interval
for the hazard area against the reference points per event, from none to the largest budget. Without points there
are two intervals: the prior predictive interval of (c), and the event-level interval selected by the stage
`intervals` (read from its `selection.json` and `events.csv`: the rows of the selected method on the held-out corpus
events of the hazard's primary scope; half-width = rel_width / 2, which is relative to the map's predicted area + one
pixel, and an event without a finite interval counts as not covered and is left out of the median, with its count).
When the stage `intervals` has not run, that point is absent and the log says so. With points: (a), the exact
variant, (b), (b') and (c).

Counts instead of empty means. Every mean, median or quantile of the stage is taken over a selection whose size is
counted first and reported (`replications` / `with_interval` per event, `events` / `coverage_events` / `iou_events`
per table row); a cell without any event prints "n = 0". The IoU of an event without a hazard pixel in its labels
and in the map is undefined: such an event has no IoU gain and is counted out of `iou_events`.

Sub-event units with fewer than `unit_max_points` points (counting units with no point at all): the model-based
interval of the unit (posterior draws summed over its chips, borrowing the event effect) against the design-based
one (the exact variant of (a) within the unit, which exists only when every non-empty stratum of the unit holds a
point; its availability is reported).

Correct or certify. The same n points can correct the map or certify its area, and the certified map must not have
seen its certifying points: "all for the area" is (b); "all for the correction" fits the event and chip offsets on
all n points (posterior mode under the error model) and reports the gain in pooled event IoU of the corrected map
over the source cut, with no certified area (the corrected map is u + a + b_chip - mean offset >= 0: the source cut
was tuned on training events whose offsets average the model's mean, so only the departure from that mean moves the
threshold, and without points the corrected map is the source map); "split" fits the offsets on the first half of each stratum's points
(IoU gain) and certifies the area with the other half, by the difference estimator around the corrected
probabilities. On floods in round 11 the area interval after the correction covered less often than the one without
correction; the cause is unexplained, and nothing in this stage explains it: the coverage of the split use is a
measurement. The IoU is pooled over all scored pixels of the event; the reference points themselves (at most
`max(budgets)` of 10^5 to 10^6 pixels) are not removed from the score.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy import stats as st

from ..console import get_logger, log_table, progress
from ..io import read_csv, read_json, write_csv
from . import calib as CB
from . import contrast as CT
from . import decide as D
from . import events as E
from . import plots_area as PA
from . import viz as V
from . import units as U
from .core import IGNORE, DataProblem, MissingInput, R12, fmt_ci, rng_for

log = get_logger("r12")
DEFAULTS = {"budgets": [0, 25, 50, 100, 200, 400],     # reference points per event; 0: the row without points
            "replications": 200, "draws": 200, "unit_max_points": 10, "sd_floor": 0.05}
QUICK = {"budgets": [0, 50, 100, 200], "replications": 100, "draws": 100}
SYNTHETIC = {"budgets": [0, 25, 50, 100], "replications": 60, "draws": 100}
DIFF_T = "difference, t with a variance floor"
DESIGN = ("stratified", "stratified, exact", "difference", DIFF_T)
MODEL = "model-based"
ESTIMATORS = DESIGN + (MODEL,)
USES = ("all for the area", "all for the correction", "split")
NONE = "n = 0"                         # what a table cell without any event shows


def budgets_of(s: Mapping) -> list[int]:
    """The point budgets of the settings, ascending; anything but distinct non-negative whole numbers is an error."""
    raw = list(s["budgets"])
    if not raw or any(isinstance(b, bool) or float(b) != int(b) or int(b) < 0 for b in raw):
        raise ValueError(f"r12.labels.budgets must be non-negative whole numbers, got {raw}")
    budgets = sorted(int(b) for b in raw)
    if len(set(budgets)) != len(budgets):
        raise ValueError(f"r12.labels.budgets holds a budget twice: {raw}")
    return budgets


# ------------------------------------------------------------------------------------------- design-based pieces
def allocate(n: int, n_map: int, n_rest: int) -> tuple[int, int]:
    """Equal allocation of n points to the mapped-hazard stratum (size n_map) and the rest (size n_rest); a stratum
    smaller than its share is taken whole and the remainder goes to the other."""
    first = min(n_map, n // 2)
    second = min(n_rest, n - first)
    return min(n_map, n - second), second


def _stratum_var(x: np.ndarray, size: int) -> np.ndarray:
    """N^2 (1 - n / N) s^2 / n of a stratum sample x (R, n) (nan with one point of a larger stratum, 0 for a census
    or an empty stratum)."""
    n = x.shape[1]
    if n == 0 or n >= size:
        return np.zeros(x.shape[0])
    if n == 1:
        return np.full(x.shape[0], np.nan)
    return size ** 2 * (1.0 - n / size) * x.var(axis=1, ddof=1) / n


def stratified(samples: Sequence[np.ndarray], sizes: Sequence[int], level: float, base: float | np.ndarray = 0.0) -> tuple:
    """(estimate, lower, upper) of the population total of a variable from stratified simple random samples
    `samples` [(R, n_h)] of strata of sizes N_h: base + sum_h N_h mean_h, Normal interval with the stratified
    variance (finite-population correction included). `base` is a known total added to the estimate: 0 for the
    stratified estimator of the labels, the map's total for the difference estimator of y - p."""
    est = np.zeros(samples[0].shape[0]) + base
    var = np.zeros(samples[0].shape[0])
    for x, size in zip(samples, sizes):
        if x.shape[1]:
            est = est + size * x.mean(axis=1)
        var = var + _stratum_var(x, size)
    half = float(st.norm.ppf(0.5 + level / 2.0)) * np.sqrt(var)
    return est, est - half, est + half


def floored_variance(x: np.ndarray, lower: float, upper: float) -> np.ndarray:
    """(R,) variance of a stratum from its sample x (R, n), n >= 1, of a variable known to lie in [lower, upper]:
    max(s^2, f^2) with s^2 the sample variance (divisor n - 1) and f^2 the sample variance of the n values together
    with one pseudo-observation at each end of the range (n + 2 values, divisor n + 1); f^2 alone when n = 1. It is
    positive whenever lower < upper, whatever the sample shows."""
    if x.shape[1] < 1:
        raise ValueError("floored_variance needs at least one sampled value per replication")
    ends = np.broadcast_to(np.array([float(lower), float(upper)]), (x.shape[0], 2))
    floor = np.concatenate([x, ends], axis=1).var(axis=1, ddof=1)
    return floor if x.shape[1] < 2 else np.maximum(x.var(axis=1, ddof=1), floor)


def difference_floor(samples: Sequence[np.ndarray], sizes: Sequence[int], ranges: Sequence[tuple[float, float]],
                     level: float, base: float | np.ndarray = 0.0) -> tuple:
    """(estimate, lower, upper, degrees of freedom) of base + the population total of a residual from stratified
    simple random samples `samples` [(R, n_h)] of strata of sizes N_h, the residual of stratum h lying in
    `ranges[h]`: the estimate of the difference estimator, base + sum_h N_h mean_h, with a Student t interval whose
    variance is sum_h N_h^2 (1 - n_h / N_h) floored_variance_h / n_h over the strata that are not a census and whose
    degrees of freedom are Satterthwaite's, (sum_h v_h)^2 / sum_h [v_h^2 / max(n_h - 1, 1)], at least one. A non-empty
    stratum without a point makes the estimate and the interval nan. The coverage is not guaranteed (module
    docstring): it is what the tables measure."""
    r = samples[0].shape[0]
    est = np.zeros(r) + base
    var, spread = np.zeros(r), np.zeros(r)
    for x, size, (lower, upper) in zip(samples, sizes, ranges):
        n = x.shape[1]
        if size == 0:
            continue
        if n == 0:
            est = np.full(r, np.nan)
            continue
        est = est + size * x.mean(axis=1)
        if n >= size:
            continue
        v = size ** 2 * (1.0 - n / size) * floored_variance(x, lower, upper) / n
        var, spread = var + v, spread + np.square(v) / max(n - 1, 1)
    some = spread > 0                                        # False: every stratum is a census, or has no spread at all
    dof = np.where(some, np.maximum(np.square(var) / np.where(some, spread, 1.0), 1.0), 1.0)
    half = st.t.ppf(0.5 + level / 2.0, dof) * np.sqrt(var)
    return est, est - half, est + half, dof


def stratified_exact(hits: Sequence[np.ndarray], points: Sequence[np.ndarray | int], sizes: Sequence, level: float) -> tuple:
    """(estimate, lower, upper) of the number of hazard pixels from the hazard counts `hits` among `points` sampled
    pixels of strata of sizes `sizes`: a Clopper-Pearson interval per stratum at level 1 - (1 - level) / H, summed
    (union bound over the H strata that are not fully known), each bound kept within what the sample already shows.
    A non-empty stratum without a point makes the estimate nan."""
    hits = [np.asarray(k, np.float64) for k in hits]
    points = [np.broadcast_to(np.asarray(n, np.float64), k.shape) for n, k in zip(points, hits)]
    sizes = [np.broadcast_to(np.asarray(s, np.float64), k.shape) for s, k in zip(sizes, hits)]
    open_strata = sum((s > n).astype(float) for s, n in zip(sizes, points))
    tail = (1.0 - level) / (2.0 * np.maximum(open_strata, 1.0))
    est, lo, hi = (np.zeros(hits[0].shape) for _ in range(3))
    for k, n, size in zip(hits, points, sizes):
        with np.errstate(invalid="ignore", divide="ignore"):
            p_lo = np.where(k > 0, st.beta.ppf(tail, k, n - k + 1), 0.0)
            p_hi = np.where(k < n, st.beta.ppf(1.0 - tail, k + 1, n - k), 1.0)
            mean = np.where(n > 0, k / np.maximum(n, 1.0), np.nan)
        census = n >= size
        est = est + np.where(size > 0, size * mean, 0.0)
        lo = lo + np.where(size > 0, np.where(census, k, np.maximum(size * p_lo, k)), 0.0)
        hi = hi + np.where(size > 0, np.where(census, k, np.minimum(size * p_hi, size - (n - k))), 0.0)
    return est, lo, hi


# ------------------------------------------------------------------------------------------- the model-based update
def design_weights(take: Sequence[int], sizes: Sequence[int]) -> np.ndarray:
    """Weights of the points of a stratified sample, in the order (stratum 0 points, stratum 1 points): N_h / n_h,
    rescaled so that they sum to the effective sample size (sum w)^2 / sum w^2."""
    w = np.concatenate([np.full(n, size / n) for n, size in zip(take, sizes) if n > 0])
    return w * (w.sum() / np.square(w).sum()) if w.size else w


def posterior(u: np.ndarray, y: np.ndarray, chip: np.ndarray, n_chips: int, event_sd: float, chip_sd: np.ndarray,
              mean: float = 0.0, weight: np.ndarray | None = None, iters: int = 30) -> dict:
    """Laplace approximation of the posterior of (a, b_1 .. b_C) in logit P(y = 1) = u + a + b_chip given points
    (R, n) (logit, label, chip index), for R replications at once, under a ~ N(mean, event_sd^2), b_c ~ N(0,
    chip_sd_c^2); `weight` (n,) are observation weights (design_weights; None: 1). Newton with the exact solve of the arrow-shaped Hessian (a is coupled with every b_c, the b_c are
    not coupled with each other). Returns the mode (a, b) and the pieces of the precision: `schur` (the precision of
    a after the chips are eliminated), `d` (the diagonal of the chips) and `hab` (the coupling)."""
    r = u.shape[0]
    prec_a, prec_b = 1.0 / event_sd ** 2, 1.0 / np.square(chip_sd)
    flat = (np.arange(r)[:, None] * n_chips + chip).ravel()
    a, b = np.full(r, float(mean)), np.zeros((r, n_chips))
    w = np.ones(u.shape[1]) if weight is None else np.asarray(weight, np.float64)
    per_chip = lambda x: np.bincount(flat, x.ravel(), minlength=r * n_chips).reshape(r, n_chips)
    for _ in range(iters):
        p = D.sigmoid(u + a[:, None] + np.take_along_axis(b, chip, 1)) if u.shape[1] else np.zeros(u.shape)
        hab = per_chip(w * p * (1.0 - p))
        g_b = per_chip(w * (y - p)) - b * prec_b
        g_a = (w * (y - p)).sum(1) - (a - mean) * prec_a
        d = hab + prec_b
        schur = hab.sum(1) + prec_a - (hab ** 2 / d).sum(1)
        step_a = np.clip((g_a - (hab * g_b / d).sum(1)) / schur, -2.0, 2.0)
        step_b = np.clip((g_b - hab * step_a[:, None]) / d, -2.0, 2.0)
        a, b = a + step_a, b + step_b
        if max(float(np.abs(step_a).max(initial=0.0)), float(np.abs(step_b).max(initial=0.0))) < 1e-6:
            break
    p = D.sigmoid(u + a[:, None] + np.take_along_axis(b, chip, 1)) if u.shape[1] else np.zeros(u.shape)
    hab = per_chip(w * p * (1.0 - p))
    d = hab + prec_b
    return {"a": a, "b": b, "hab": hab, "d": d, "schur": hab.sum(1) + prec_a - (hab ** 2 / d).sum(1)}


def posterior_shifts(post: Mapping, rng: np.random.Generator, draws: int) -> np.ndarray:
    """(R, draws, C) draws of the total shift a + b_c of each chip from the Laplace posterior: a from its marginal,
    then every b_c from its conditional given a."""
    a, b, hab, d = post["a"], post["b"], post["hab"], post["d"]
    r, c = b.shape
    da = rng.normal(size=(r, draws)) / np.sqrt(post["schur"])[:, None]
    bb = b[:, None, :] - (hab / d)[:, None, :] * da[:, :, None] + rng.normal(size=(r, draws, c)) / np.sqrt(d)[:, None, :]
    return (a[:, None] + da)[:, :, None] + bb


def draw_interval(areas: np.ndarray, level: float) -> tuple:
    """(median, lower, upper) of simulated areas over the draws (last axis)."""
    q = np.quantile(areas, [0.5, (1.0 - level) / 2.0, (1.0 + level) / 2.0], axis=-1)
    return q[0], q[1], q[2]


def chip_tails(hist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(tp, fp) per chip (C, bins + 1) of the map "u >= lower edge of bin j", for labelled pixels by label and bin."""
    pad = np.zeros((hist.shape[0], 1))
    rev = lambda x: np.concatenate([np.cumsum(x[:, ::-1], 1)[:, ::-1], pad], 1)
    return rev(hist[:, 1].astype(np.float64)), rev(hist[:, 0].astype(np.float64))


def corrected_iou(tp: np.ndarray, fp: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Pooled event IoU (points) of the map u + shift_c >= 0 for shifts (R, C): each chip is cut at the first bin
    edge at or above -shift_c, and the counts are summed over the chips before the ratio is taken."""
    j = np.clip(np.ceil((-shift + U.FINE.limit) * U.FINE.per_unit - 1e-9), 0, U.FINE.n).astype(np.int64)
    rows = np.arange(tp.shape[0])[None, :]
    t, f = tp[rows, j].sum(1), fp[rows, j].sum(1)
    denom = tp[:, 0].sum() + f
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, 100.0 * t / denom, np.nan)


# ------------------------------------------------------------------------------------------- one event
def _record(acc: dict, key: tuple, est, lo, hi, truth, scored, eps: float = U.EPS_PIXELS) -> None:
    """Coverage, median half-width (relative to the estimate, and as a share of the `scored` pixels of the event or
    unit) and availability of one estimator over the replications of an event. `replications` counts what was
    asked for and `with_interval` what has a finite estimate and interval: every statistic is over the latter, and
    is absent when there is none."""
    est, lo, hi = (np.asarray(v, np.float64) for v in (est, lo, hi))
    ok = np.isfinite(est) & np.isfinite(lo) & np.isfinite(hi)
    row: dict = {"replications": int(ok.size), "with_interval": int(ok.sum())}
    if ok.size:
        row["available"] = row["with_interval"] / row["replications"]
    if ok.any():
        row["coverage"] = float(U.covers(lo[ok], hi[ok], np.broadcast_to(truth, est.shape)[ok]).mean())
        row["half_width"] = float(np.median(0.5 * (hi[ok] - lo[ok]) / (np.maximum(est[ok], 0.0) + eps)))
        row["half_width_of_scored"] = float(np.median(0.5 * (hi[ok] - lo[ok])
                                                      / np.maximum(np.broadcast_to(scored, est.shape)[ok], 1.0)))
        row["bias"] = float(np.mean(est[ok] - np.broadcast_to(truth, est.shape)[ok]))
    acc[key] = row


def _iou_gain(iou: np.ndarray, source: float) -> dict:
    """{'iou_replications': replications whose corrected map has a defined IoU, 'iou_gain': their mean IoU minus
    the IoU of the source cut}; no gain when the IoU of the source cut is undefined (no hazard pixel in the labels
    and none in the map) or no replication has a defined IoU (the same, after the correction)."""
    iou = np.asarray(iou, np.float64).ravel()
    ok = np.isfinite(iou) & bool(np.isfinite(source))
    out: dict = {"iou_replications": int(ok.sum())}
    if ok.any():
        out["iou_gain"] = float(iou[ok].mean() - source)
    return out


def event_study(a: E.Arrays, view, rd: U.Reading, comp: U.Components, groups: Sequence[np.ndarray],
                s: Mapping, level: float, rng: np.random.Generator) -> dict | None:
    """Every number of the stage for one event: {(what, budget, estimator): {coverage, half_width, ...}}; None for
    an event without a labelled pixel (there is no population to sample; the caller counts it)."""
    us, ys, cs = [], [], []
    for c, (lab, z) in enumerate(zip(a.labels, a.z)):
        keep = lab != IGNORE
        us.append(view.u(z)[keep]); ys.append(lab[keep] == 1); cs.append(np.full(int(keep.sum()), c, np.int32))
    if not sum(x.size for x in us):
        return None
    u, y, chip = np.concatenate(us).astype(np.float64), np.concatenate(ys).astype(np.float64), np.concatenate(cs)
    c_n = len(a)
    strata = [np.flatnonzero(u >= 0), np.flatnonzero(u < 0)]
    sizes = [int(x.size) for x in strata]
    truth = float(y.sum())
    p = D.sigmoid(u)
    sum_p = float(p.sum())
    reps, draws = int(s["replications"]), int(s["draws"])
    budgets = budgets_of(s)
    # the range of the residual y - p within each stratum, known from the map alone (the variance floor)
    ranges = [(-float(p[i].max()), 1.0 - float(p[i].min())) if i.size else (0.0, 0.0) for i in strata]
    most = allocate(max(budgets), *sizes)
    picks = [np.stack([strata[h][rng.choice(sizes[h], most[h], replace=False)] for _ in range(reps)])
             if most[h] else np.zeros((reps, 0), np.int64) for h in (0, 1)]
    tables = rd.tables()
    floor = float(s["sd_floor"])
    event_sd = max(float(np.sqrt(max(comp.event, 0.0))), floor)
    chip_sd = np.full(c_n, max(float(np.sqrt(max(comp.chip, 0.0))), floor))
    tp, fp = chip_tails(rd.hist)
    iou_source = float(corrected_iou(tp, fp, np.zeros((1, c_n)))[0])
    # per chip and stratum: pixels and hazard pixels (for the units)
    n_cs = np.stack([np.bincount(chip[strata[h]], minlength=c_n) for h in (0, 1)], 1).astype(np.float64)
    pixels = float(u.size)
    out: dict = {"truth": truth, "pixels": pixels, "iou_source": iou_source}

    def model_areas(post: Mapping | None) -> np.ndarray:
        """(R or 1, draws, C) simulated hazard pixels of each chip from the posterior (None: the prior)."""
        if post is None:
            shifts = (rng.normal(comp.mean, event_sd, size=(1, draws, 1)) + rng.normal(size=(1, draws, c_n)) * chip_sd)
        else:
            shifts = posterior_shifts(post, rng, draws)
        return U.interp_tables(tables, shifts)

    for n in budgets:
        if n == 0:
            est, lo, hi = draw_interval(model_areas(None).sum(-1), level)
            _record(out, ("event", 0, "model-based"), est, lo, hi, truth, pixels)
            continue
        take = allocate(n, *sizes)
        idx = [picks[h][:, : take[h]] for h in (0, 1)]
        yy, pp = [y[i] for i in idx], [p[i] for i in idx]
        _record(out, ("event", n, "stratified"), *stratified(yy, sizes, level), truth, pixels)
        _record(out, ("event", n, "stratified, exact"),
                *stratified_exact([v.sum(1) for v in yy], list(take), sizes, level), truth, pixels)
        diff = stratified([v - q for v, q in zip(yy, pp)], sizes, level, base=sum_p)
        _record(out, ("event", n, "difference"), *diff, truth, pixels)
        _record(out, ("event", n, DIFF_T),
                *difference_floor([v - q for v, q in zip(yy, pp)], sizes, ranges, level, base=sum_p)[:3], truth, pixels)
        both = np.concatenate(idx, 1)
        post = posterior(u[both], y[both], chip[both], c_n, event_sd, chip_sd, comp.mean, design_weights(take, sizes))
        areas = model_areas(post)
        _record(out, ("event", n, "model-based"), *draw_interval(areas.sum(-1), level), truth, pixels)
        # sub-event units with few points
        if groups:
            stratum = np.concatenate([np.full(idx[h].shape, h) for h in (0, 1)], 1)
            flat = (np.arange(reps)[:, None] * c_n + chip[both]) * 2 + stratum
            pts = np.bincount(flat.ravel(), minlength=reps * c_n * 2).reshape(reps, c_n, 2).astype(np.float64)
            hit = np.bincount(flat.ravel(), y[both].ravel(), minlength=reps * c_n * 2).reshape(reps, c_n, 2)
            sums = lambda x: np.stack([x[..., g, :].sum(-2) if x.ndim == 3 else x[g].sum(0) for g in groups], -2)
            pts_u, hit_u, size_u = sums(pts), sums(hit), sums(n_cs)               # (R, U, 2), (R, U, 2), (U, 2)
            few = pts_u.sum(-1) < int(s["unit_max_points"])
            truth_u = np.array([rd.n1[g].sum() for g in groups])
            d_est, d_lo, d_hi = stratified_exact([hit_u[..., h] for h in (0, 1)], [pts_u[..., h] for h in (0, 1)],
                                                 [np.broadcast_to(size_u[:, h], few.shape) for h in (0, 1)], level)
            unit_areas = np.stack([areas[..., g].sum(-1) for g in groups], 1)     # (R, U, draws)
            m_est, m_lo, m_hi = draw_interval(unit_areas, level)
            t_u = np.broadcast_to(truth_u, few.shape)
            n_u = np.broadcast_to(size_u.sum(-1), few.shape)
            out[("unit", n, "share")] = {"few": float(few.mean()), "units": len(groups)}     # few: (R, U), U >= 1
            if few.any():
                _record(out, ("unit", n, "design-based"), d_est[few], d_lo[few], d_hi[few], t_u[few], n_u[few])
                _record(out, ("unit", n, "model-based"), m_est[few], m_lo[few], m_hi[few], t_u[few], n_u[few])
        # correct or certify
        shift = post["a"][:, None] + post["b"] - comp.mean
        unchanged = _iou_gain(np.full(reps, iou_source), iou_source)                       # the source map itself
        out[("use", n, "all for the area")] = {**out[("event", n, "difference")], **unchanged,
                                               **({"iou_gain": 0.0} if "iou_gain" in unchanged else {})}
        out[("use", n, "all for the correction")] = _iou_gain(corrected_iou(tp, fp, shift), iou_source)
        half = [take[h] // 2 for h in (0, 1)]
        fit = np.concatenate([idx[h][:, : half[h]] for h in (0, 1)], 1)
        rest = [idx[h][:, half[h]:] for h in (0, 1)]
        post_half = posterior(u[fit], y[fit], chip[fit], c_n, event_sd, chip_sd, comp.mean, design_weights(half, sizes))
        fitted = post_half["a"][:, None] + post_half["b"]
        base = U.interp_tables(tables, fitted).sum(1)
        resid = [y[i] - D.sigmoid(u[i] + np.take_along_axis(fitted, chip[i], 1)) for i in rest]
        row: dict = {}
        _record(row, "x", *stratified(resid, sizes, level, base=base), truth, pixels)
        out[("use", n, "split")] = {**row["x"], **_iou_gain(corrected_iou(tp, fp, fitted - comp.mean), iou_source)}
    return out


# ------------------------------------------------------------------------------------------- rows over events
def _finite(have: Mapping[str, Mapping], key: str) -> dict:
    """{event: value} of the events whose record holds a finite `key`."""
    return {e: float(v[key]) for e, v in have.items() if v.get(key) is not None and np.isfinite(v[key])}


def _aggregate(per_event: Mapping[str, Mapping], key: tuple, boot: Mapping) -> dict:
    """One table row over the events whose study holds `key`. The counts always come first: `events` (events with
    the key), `coverage_events` (those with a coverage: an interval in at least one replication) and, for the uses of
    the points, `iou_events` (those with a defined IoU gain). A statistic is present only when its count is not zero;
    the coverage and the IoU gain are means over events with a 95 % event-bootstrap interval, the half-widths medians
    over events."""
    have = {e: v[key] for e, v in per_event.items() if key in v}
    out: dict = {"events": len(have)}
    cover = _finite(have, "coverage")
    out["coverage_events"] = len(cover)
    if cover:
        c = CT.bootstrap_mean(cover, **boot)
        out.update({"coverage": c["estimate"], "coverage_lo": c["lo"], "coverage_hi": c["hi"]})
    for name in ("half_width", "half_width_of_scored"):
        values = list(_finite(have, name).values())
        if values:
            out[name] = float(np.median(values))
    available = list(_finite(have, "available").values())
    if available:
        out["available"] = float(np.mean(available))
    if any("iou_replications" in v for v in have.values()):
        gain = _finite(have, "iou_gain")
        out["iou_events"] = len(gain)
        if gain:
            g = CT.bootstrap_mean(gain, **boot)
            out.update({"iou_gain": g["estimate"], "iou_lo": g["lo"], "iou_hi": g["hi"]})
    return out


def _cell(row: Mapping, key: str, count: str = "coverage_events"):
    """The value of a table cell, or "n = 0" when no event stands behind it."""
    return row[key] if row.get(count) and key in row else NONE


def _ci(row: Mapping, key: str, lo: str, hi: str, count: str) -> str:
    """'mean [lo, hi]' of a table cell, or "n = 0" when no event stands behind it."""
    return fmt_ci({"estimate": row[key], "lo": row[lo], "hi": row[hi]}) if row.get(count) and key in row else NONE


def _text(value, spec: str) -> str:
    """A number of the summary line, or "n = 0" when it does not exist."""
    return format(value, spec) if value is not None and np.isfinite(value) else NONE


# ------------------------------------------------------------------------------------------- the continuum
def selected_interval(folder: Path, hazard: str, level: float, boot: Mapping) -> tuple[dict | None, str]:
    """(row, note): the event-level interval selected by the stage `intervals` on the held-out corpus events of the
    primary scope `hazard`, as the point without reference points of the continuum, read from `selection.json` and
    `events.csv` under `folder`. The half-width is rel_width / 2 (the width relative to the map's predicted area +
    one pixel), its median over the events with a finite interval; an event without one counts as not covered, as in
    the stage `intervals`, and is counted in `without_finite_interval`. (None, why) when the outputs are absent, were
    made at another level or hold no row of the hazard."""
    selection, events = folder / "selection.json", folder / "events.csv"
    absent = [f.name for f in (selection, events) if not f.is_file()]
    if absent:
        return None, f"the stage intervals has not run ({' and '.join(absent)} not under {folder})"
    chosen = read_json(selection)
    method, made_at = str(chosen.get("selected") or ""), chosen.get("level")
    if not method:
        return None, f"{selection} names no selected interval"
    if made_at is None or abs(float(made_at) - level) > 1e-9:
        return None, f"the stage intervals selected at the level {made_at}, this stage runs at {level}"
    part = [x for x in read_csv(events) if x["method"] == method and x["set"] == "corpus" and x["scope"] == hazard
            and abs(float(x["level"]) - level) < 1e-9]
    if not part:
        return None, f"{events} holds no held-out corpus event of the scope {hazard} for the interval '{method}'"
    widths = [float(x["rel_width"]) for x in part if x["rel_width"] not in ("", None) and np.isfinite(float(x["rel_width"]))]
    cover = CT.bootstrap_mean({x["event"]: float(x["covered"] == "True") for x in part}, **boot)
    row = {"hazard": hazard, "points": 0, "estimator": f"selected event-level interval ({method})",
           "kind": "event-level interval (stage intervals)", "events": len(part), "coverage_events": len(part),
           "coverage": cover["estimate"], "coverage_lo": cover["lo"], "coverage_hi": cover["hi"],
           "width_events": len(widths), "without_finite_interval": len(part) - len(widths)}
    if widths:
        row["half_width"] = 0.5 * float(np.median(widths))
    return row, ""


def continuum_rows(rows: Sequence[Mapping], first: Mapping | None) -> list:
    """The rows of the continuum of one hazard, by points and then by estimator: `first` (selected_interval; None:
    absent) and the model-based row without points, then every estimator at each budget."""
    kind = lambda est: "model-based" if est == MODEL else "design-based"
    out = [dict(first)] if first else []
    for x in sorted(rows, key=lambda x: (x["points"], ESTIMATORS.index(x["estimator"]))):
        row = {"hazard": x["hazard"], "points": x["points"], "estimator": x["estimator"], "kind": kind(x["estimator"]),
               "events": x["events"], "coverage_events": x["coverage_events"], "width_events": x["coverage_events"]}
        row.update({k: x[k] for k in ("coverage", "coverage_lo", "coverage_hi", "half_width") if k in x})
        out.append(row)
    return out


def continuum_figure(rows: Sequence[Mapping], stem, level: float, title: str) -> list:
    """Two panels over the reference points per event (one tick per budget, evenly spaced, 0 first): the median
    relative half-width of the interval (logarithmic above 0.01, so that an interval of no width is drawn at zero)
    and its coverage with the 95 % event-bootstrap interval. The numbers drawn are written to `<stem>.csv`."""
    plt = V._plt()
    write_csv(Path(stem).with_suffix(".csv"), rows)
    budgets = sorted({int(x["points"]) for x in rows})
    at = {n: i for i, n in enumerate(budgets)}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    names = list(dict.fromkeys(str(x["estimator"]) for x in rows))
    for i, name in enumerate(names):
        col, mark = V.PALETTE[i % len(V.PALETTE)], V.MARKERS[i % len(V.MARKERS)]
        mine = sorted((x for x in rows if x["estimator"] == name), key=lambda x: x["points"])
        for ax, key, count in ((axes[0], "half_width", "width_events"), (axes[1], "coverage", "coverage_events")):
            pts = [x for x in mine if x.get(count) and key in x and np.isfinite(x[key])]
            if not pts:
                continue
            xs, ys = [at[int(x["points"])] for x in pts], [float(x[key]) for x in pts]
            ax.plot(xs, ys, color=col, marker=mark, ms=6 if len(mine) == 1 else 3.5, label=name)
            if key == "coverage":
                ax.errorbar(xs, ys, yerr=V.whiskers(ys, [x["coverage_lo"] for x in pts], [x["coverage_hi"] for x in pts]),
                            fmt="none", ecolor=col, elinewidth=0.6, alpha=0.6)
    axes[0].set_yscale("symlog", linthresh=0.01, linscale=0.3)
    axes[0].set_ylim(0.0, max(axes[0].get_ylim()[1], 1.05))          # the tick at 1 is always on the axis
    ticks = [v for v in (0.0, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0) if v <= axes[0].get_ylim()[1]]
    axes[0].set_yticks(ticks)
    axes[0].set_yticklabels([f"{v:g}" for v in ticks])
    axes[0].minorticks_off()
    axes[0].set_ylabel("median relative half-width")
    axes[1].axhline(level, color="0.35", lw=0.8, ls="--", label=f"nominal level ({level:.0%})")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_ylabel("coverage")
    for ax in axes:
        ax.set_xticks(range(len(budgets)))
        ax.set_xticklabels([str(n) for n in budgets])
        ax.set_xlim(-0.4, len(budgets) - 0.6)
        ax.set_xlabel("reference points per event (n)")
    handles, labels = axes[1].get_legend_handles_labels()
    extra = [(h, l) for h, l in zip(*axes[0].get_legend_handles_labels()) if l not in labels]
    fig.legend(handles + [h for h, _ in extra], labels + [l for _, l in extra], loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=2)
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return V.save(fig, stem)


# ------------------------------------------------------------------------------------------- the stage
def run(r: R12, out: Path) -> dict:
    s = r.stage_settings("labels", DEFAULTS)
    level = float(r.setting("units", {}).get("level", 0.9))
    units_cfg = dict(r.setting("units", {}) or {})
    path = r.stage_dir("mixed") / "components.json"
    if not path.is_file():
        raise MissingInput(f"{path} missing: the stage mixed writes the error model the model-based update needs")
    fitted = read_json(path)["hazards"]
    budgets = budgets_of(s)
    with_points = [n for n in budgets if n > 0]
    cov = lambda x: _ci(x, "coverage", "coverage_lo", "coverage_hi", "coverage_events")

    def work(scope) -> dict:
        if scope.name not in fitted:
            raise MissingInput(f"the stage mixed holds no error model for {scope.label}: run it again")
        store = E.store_of(r, scope)
        cal = CB.Calib.load(r.stage_dir(scope.calib))
        un = U.Units.open(r, scope, store, r.stage_dir("naive") / "units" / scope.name)
        per_event, event_rows, unlabelled = {}, [], 0
        rows, unit_rows, use_rows = [], [], []
        for name in progress(store.names(corpus=True), desc=f"labels ({scope.name}): reference points", unit="event"):
            ev = store.events[name]
            comp = U.Components(**fitted[scope.name][str(ev.fold)]["used"])
            groups = U.units_of(ev, int(units_cfg.get("block_chips", 4)), int(units_cfg.get("min_unit_chips", 2)))
            study = event_study(U.load_event(store, name), cal.target(ev), un.load(name).target(), comp, groups, s,
                                level, rng_for(r.seed, "labels", scope.name, name))
            if study is None:
                unlabelled += 1
                continue
            per_event[name] = study
            event_rows += [{"hazard": scope.name, "event": name, "what": k[0], "points": k[1], "estimator": k[2], **v}
                           for k, v in study.items() if isinstance(k, tuple)]
        if unlabelled:
            log.warning(f"labels ({scope.name}): {unlabelled} events without a labelled pixel are left out")
        if not per_event:
            raise DataProblem(f"{scope.name}: no event with a labelled pixel")
        for n in budgets:
            for est in ESTIMATORS if n > 0 else (MODEL,):
                rows.append({"hazard": scope.name, "points": n, "estimator": est,
                             **_aggregate(per_event, ("event", n, est), r.boot)})
            if n == 0:
                continue
            shares = [v[("unit", n, "share")]["few"] for v in per_event.values() if ("unit", n, "share") in v]
            for est in ("design-based", MODEL):
                row = {"hazard": scope.name, "points": n, "estimator": est,
                       **_aggregate(per_event, ("unit", n, est), r.boot), "events_with_units": len(shares)}
                if shares:
                    row["share_of_units_with_few_points"] = float(np.mean(shares))
                unit_rows.append(row)
            for use in USES:
                use_rows.append({"hazard": scope.name, "points": n, "use": use,
                                 **_aggregate(per_event, ("use", n, use), r.boot)})
        log_table(f"labels ({scope.name}): hazard area of an event from n reference points (stratified by the base "
                  f"map, equal allocation), nominal level {level:.0%}; {s['replications']} replications per event, "
                  f"{len(per_event)} held-out events ({unlabelled} without a labelled pixel left out); coverage with "
                  f"its 95 % event-bootstrap interval; the coverage of '{DIFF_T}' is measured here, it has no proof",
                  [{"points": x["points"], "estimator": x["estimator"], "events": x["events"],
                    "events with an interval": x["coverage_events"], "coverage": cov(x),
                    "median relative half-width": _cell(x, "half_width"),
                    "half-width / scored pixels": _cell(x, "half_width_of_scored"),
                    "interval available": _cell(x, "available", "events")} for x in rows], max_width=60, floatfmt=".4f")
        if any(x["events"] for x in unit_rows):
            log_table(f"labels ({scope.name}): sub-event units with fewer than {s['unit_max_points']} points (events: "
                      "those with at least one such unit in a replication)",
                      [{"points": x["points"], "estimator": x["estimator"], "events": x["events"],
                        "events with units": x["events_with_units"], "coverage": cov(x),
                        "median relative half-width": _cell(x, "half_width"),
                        "half-width / unit pixels": _cell(x, "half_width_of_scored"),
                        "interval available": _cell(x, "available", "events"),
                        "share of units with few points": _cell(x, "share_of_units_with_few_points", "events_with_units")}
                       for x in unit_rows], max_width=60, floatfmt=".4f")
        else:
            log.info(f"labels ({scope.name}): no sub-event unit with fewer than {s['unit_max_points']} points at any "
                     f"budget ({NONE} events; {max((x['events_with_units'] for x in unit_rows), default=0)} events "
                     "have sub-event units)")
        log_table(f"labels ({scope.name}): correct or certify with the same n points (IoU gain of the corrected map "
                  "over the source cut, pooled event IoU, points; area by the difference estimator). The lower "
                  "coverage of the area after the correction (split) seen on floods in round 11 is unexplained: "
                  "this table measures it again and does not explain it",
                  [{"points": x["points"], "use of the points": x["use"], "events": x["events"],
                    "events with an IoU": x.get("iou_events", 0),
                    "IoU gain": _ci(x, "iou_gain", "iou_lo", "iou_hi", "iou_events"),
                    "coverage of the area": "-" if x["use"] == "all for the correction" else cov(x),
                    "median relative half-width": "-" if x["use"] == "all for the correction" else _cell(x, "half_width")}
                   for x in use_rows], max_width=60)
        first, note = selected_interval(r.stage_dir("intervals"), scope.name, level, r.boot)
        if first is None:
            log.warning(f"labels ({scope.name}): the continuum has no event-level interval without points: {note}")
        continuum = continuum_rows(rows, first)
        log_table(f"labels ({scope.name}): the continuum, relative half-width and coverage of the {level:.0%} interval "
                  "for the hazard area against reference points per event (half-width relative to the estimator's "
                  "own estimate; for the interval of the stage intervals, to the map's predicted area)",
                  [{"points": x["points"], "estimator": x["estimator"], "kind": x["kind"], "events": x["events"],
                    "median relative half-width": _cell(x, "half_width", "width_events"), "coverage": cov(x)}
                   for x in continuum], max_width=70, floatfmt=".4f")
        return {"rows": rows, "unit_rows": unit_rows, "use_rows": use_rows, "event_rows": event_rows,
                "continuum": continuum,
                "info": {"events": len(per_event), "unlabelled_events": unlabelled,
                         "interval_without_points": first["estimator"] if first else f"absent: {note}"}}

    def write(done: Mapping[str, dict]) -> None:
        rows = [x for m in done.values() for x in m["rows"]]
        use_rows = [x for m in done.values() for x in m["use_rows"]]
        write_csv(out / "estimators.csv", rows)
        write_csv(out / "units.csv", [x for m in done.values() for x in m["unit_rows"]])
        write_csv(out / "correct_or_certify.csv", use_rows)
        write_csv(out / "events.csv", [x for m in done.values() for x in m["event_rows"]])
        write_csv(out / "continuum.csv", [x for m in done.values() for x in m["continuum"]])
        for name, m in done.items():
            continuum_figure(m["continuum"], out / f"continuum_{name}", level,
                             f"From no reference point to {max(budgets)} per event: {name}")
        drawn = [{**x, "series": f"{x['estimator']} ({x['hazard']})"} for x in rows
                 if x["points"] > 0 and x["coverage_events"] and "half_width" in x]
        prior = {f"model-based, no point ({x['hazard']})": x["half_width"] for x in rows
                 if x["points"] == 0 and x["coverage_events"] and "half_width" in x}
        PA.curves(drawn, out / "half_width_by_points", x="points", y="half_width", series="series", logx=True, logy=True,
                  xlabel="reference points per event (n)", ylabel="median relative half-width of the area interval",
                  hlines=prior, title="What reference points buy")
        PA.curves(drawn, out / "coverage_by_points", x="points", y="coverage",
                  lo="coverage_lo", hi="coverage_hi", series="series", logx=True, xlabel="reference points per event (n)",
                  ylabel="coverage of the area interval", hlines={"nominal level": level}, ylim=(0, 1.02),
                  title="Coverage with reference points")
        PA.curves([{**x, "series": f"{x['use']} ({x['hazard']})"} for x in use_rows if x.get("iou_events")
                   and x["use"] != "all for the area"], out / "correct_or_certify", x="points", y="iou_gain", lo="iou_lo",
                  hi="iou_hi", series="series", logx=True, xlabel="reference points per event (n)",
                  ylabel="gain in pooled event IoU (points)", hlines={"": 0.0}, title="Correcting with the points")

    done, failed, missing = U.over_hazards(r, "labels", work, write)
    rows = [x for m in done.values() for x in m["rows"]]
    use_rows = [x for m in done.values() for x in m["use_rows"]]
    hazards = {n: m["info"] for n, m in done.items()}

    def line(name: str) -> str:
        top = max(budgets)
        get = lambda est, key, n=top: next((x.get(key) for x in rows if x["hazard"] == name and x["points"] == n
                                            and x["estimator"] == est), None)
        use = lambda u, key: next((x.get(key) for x in use_rows if x["hazard"] == name and x["points"] == top
                                   and x["use"] == u), None)
        pair = lambda est, n=top: f"{_text(get(est, 'half_width', n), '.2f')} ({_text(get(est, 'coverage', n), '.0%')})"
        text = f"{name} ({hazards[name]['events']} events)"
        if with_points:
            text += (f", n = {top}: relative half-width (coverage) stratified {pair('stratified')}, difference "
                     f"{pair('difference')}, {DIFF_T} {pair(DIFF_T)}, model-based {pair(MODEL)}")
        if 0 in budgets:
            text += f"; without points, model-based {pair(MODEL, 0)}"
        first = next((x for x in done[name]["continuum"] if x["kind"].startswith("event-level")), None)
        text += ("; without points, " + (f"{first['estimator']} {_text(first.get('half_width'), '.2f')} "
                                         f"({_text(first.get('coverage'), '.0%')})" if first else
                                         f"no event-level interval ({hazards[name]['interval_without_points']})"))
        if with_points:
            text += (f"; split use: IoU gain {_text(use('split', 'iou_gain'), '.1f')} points and half-width "
                     f"{_text(use('split', 'half_width'), '.2f')}, against "
                     f"{_text(use('all for the correction', 'iou_gain'), '.1f')} points or "
                     f"{_text(use('all for the area', 'half_width'), '.2f')}")
        return text
    why = "; ".join(line(n) for n in hazards) + "".join(f"; {k} FAILED and is left out: {v}" for k, v in failed.items())
    return {"verdict": r.reported(), "why": why, "level": level, "budgets": budgets, "hazards": hazards,
            "estimators": rows, "units": [x for m in done.values() for x in m["unit_rows"]],
            "correct_or_certify": use_rows, "continuum": [x for m in done.values() for x in m["continuum"]],
            "not_ready": missing, "failed": failed,
            "stamp": str([(n, h["events"]) for n, h in hazards.items()]) + str(sorted(failed))}
