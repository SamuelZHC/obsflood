"""Stage `assisted` of round 13 (docs/dev/R13_SPEC.md, sections 3 to 5; gates P0, R1, R2, R3): intervals for the
hazard area of an event from the map and n reference points, calibrated across events.

Scopes: the primary scope and the seed scopes of each hazard. Per scope and outer fold f the *calibration events* are
the corpus events of the other folds read through their training reading for f, the *tested events* are the events of
f read through their target reading (`units.assert_cross_fitted` refuses anything else). Nothing of a tested event
enters its own interval: the variance components, the set network, and the calibration scores come from the
calibration events of its fold; its own labels are read only by its own draws (the points a user would have bought)
and as the truth its interval is checked against.

The design. The scored pixels of an event are two strata, mapped hazard (centred logit u >= 0) and the rest. n points
are drawn without replacement with equal allocation (`labels.allocate`). A point carries its chip, its logit bin and
its label, so a draw is made from the chip histograms of the summaries: a uniform subset of the pixels of a stratum
is drawn as distinct ranks 0 .. N_h - 1 and each rank is read through the cumulated counts of the cells (chip, label,
bin) of the stratum. The counts of a draw over the cells are then multivariate hypergeometric, exactly as if the
dense labels had been sampled (`draw`). Draws of different budgets are independent.

Estimators of the hazard area (all clipped to [0, scored pixels]):

    map            P, the exact sum of the calibrated probabilities (no point)
    difference     P_b + sum_h N_h mean_h(y - p), with p of a point read at the centre of its logit bin and P_b the
                   sum of the same binned probabilities over all scored pixels (so that the estimator is exactly
                   design-unbiased for what a point carries; P_b differs from P by the binning, bins of 0.05)
    chip offsets   every chip with points gets the posterior mode of its offset under a Normal(0, 5^2) prior; chips
                   without points are unchanged
    shrinkage      event and chip offsets with Normal priors (mean, event and chip variance: the variance components
                   of `mixed.fit_components` on the training readings of the fold), posterior mode by
                   `labels.posterior`
    network        the shrinkage offsets plus the correction of the set network (below)

The area under chip offsets d_c is P + sum_c [T_c(d_c) - T_c(0)] with T_c the tabulated response of a chip to an
offset (`units.Reading.tables`, linear interpolation), so that no offset gives the map. The points enter the two
likelihoods with their design weights (`labels.design_weights`, the choice of the stage `labels`; the setting
`weights` = "equal" gives the unweighted fit): the contract does not say.

Calibration across events (`pooled_bounds`). Score log(A + 1) - log(estimate + 1) for the map, the chip offsets,
shrinkage and the network, with the interval [(estimate + 1) e^lower - 1, (estimate + 1) e^upper - 1]. The error of
the difference estimator is additive, so its score is the studentised error (A - estimate) / se and its interval
estimate + se [lower, upper] (section 7.3 of the contract): se is the design standard error with the variance floor
of the stage `labels` (`design_error`), which is positive whenever a stratum is not taken whole; when both strata
are taken whole the estimate is the labelled area and se is set to one pixel. The estimate inside this score and
interval is the one before clipping; the interval is clipped to [0, scored pixels]. Every calibration event gives K
draws; with m events the bounds are order statistics of the m K pooled scores: the upper one is the (K r_up)-th
smallest, r_up = ceil((m + 1)(1 + level) / 2), the lower one the (K (r_lo - 1) + 1)-th smallest, r_lo =
floor((m + 1)(1 - level) / 2); a rank outside 1 .. m gives an infinite bound (the interval then reaches 0 or the
scored pixels). The upper bound is the pooled empirical quantile at r_up / m of the contract. For the lower bound the
contract's "quantile at r_lo / m" has two readings K - 1 positions apart; the stage takes the mirror image of the
upper bound, which is the one that never exceeds the tail mass and which, like the other, is the two-sided interval
of round 12 when all draws of an event are equal (n = 0). A tested event is drawn `test_draws` times.

Comparators on the same draws of the tested events: the design-based Normal interval of the difference estimator
(`labels.stratified`) and the t interval with a variance floor, both clipped to [0, scored pixels]. The t interval
is built from the same estimate and se as the calibrated interval of the difference estimator, with the quantiles
of Student's t (Satterthwaite degrees of freedom) in the place of the calibrated bounds; it is the interval of
`labels.difference_floor`. Half-width of every interval: (upper - lower) / (2 (P + 1)).

The set network (`SetNetwork`, section 4 of the contract). Per chip: the counts of its points by stratum and label,
the sums of their logits and of their residuals, the chip's predicted share, ambiguity mass per pixel and log pixels,
its shrinkage offset and relative posterior standard deviation. An encoder gives a token per chip; the mean token
with the event's totals gives the event code; a decoder maps (token, code) to a correction of the chip's offset. The
last layer starts at zero. Trained on training readings of the fold with draws made on the fly. A network is never
calibrated on events it was trained on (section 7.4): the training events of an outer fold are split into three
inner folds of whole linked groups (`methods.inner_folds`, the same for the seeds of a hazard); three networks,
each trained without one inner fold, give the calibration scores of the events of that inner fold and nothing
else; a fourth, trained on all training events, is applied to the tested events only (`cross_fit`). So there are
four networks per scope and outer fold; the loss of an event is the mean over its chips of the mean log-loss of the labelled pixels of the chip
under its corrected offset, from the chip histogram. Two approximations keep the training to about a minute on a
processor, both in the loss only: the histogram is merged to bins of `loss_bin_factor` fine bins, and an event with
more than `loss_chips` chips contributes a random subset of them at each step (an unbiased estimate of its loss).

The pooled event IoU of a corrected map: every chip is cut at u + d_c - mean >= 0 for shrinkage and the network (the
source cut was tuned on events whose offsets average the fitted mean: `labels`), at u + d_c >= 0 for the chip
offsets (that estimator uses nothing fitted on other events).

What the numbers are. Coverage of a scope: the mean over its tested events of the share of their draws that are
covered, with a 95 % event-bootstrap interval (the per-event value is a share, not a 0 / 1 outcome, so a Wilson
interval does not apply). Median half-width: the median over the tested events of the median over their draws.
Terciles of the predicted hazard share are formed among the tested events of a scope and are used for reporting
only. "Mean" in a gate is the mean over the scopes (training seeds) of a hazard.

Counts instead of silent omissions: events without a labelled pixel and reference events are not tested and are
counted; a draw whose comparator has no finite interval counts as not covered and is counted (`no_interval`); an
infinite calibration bound is counted (`unbounded`).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from scipy import stats as st
from torch import nn

from ..console import get_logger, log_table, progress
from ..io import read_json_or, write_csv, write_json
from . import contrast as CT
from . import decide as D
from . import events as E
from . import intervals as IV
from . import labels as L
from . import methods as M
from . import mixed as MX
from . import plots_area as PA
from . import tables as TB
from . import units as U
from . import viz as V
from .core import DataProblem, MissingInput, R12, fmt_ci, rng_for

log = get_logger("r12")
NETWORK = {"width": 64, "layers": 2, "steps": 3000, "batch": 16, "lr": 1e-3, "weight_decay": 1e-4,
           "loss_chips": 256,           # chips of an event in the loss of a step (all of them when it has fewer)
           "loss_bin_factor": 4,        # fine logit bins merged into one bin of the loss
           "log_every": 50}             # steps per point of the training curve
DEFAULTS = {"budgets": [0, 25, 50, 100, 200, 400],     # reference points per event; 0: the map alone
            "calibration_draws": 20, "test_draws": 200,
            "weights": "design",                       # weights of the points in the offset fits: design or equal
            "sd_floor": 0.05,                          # smallest prior sd of an offset (a component fitted as zero)
            "max_chip_var": MX.DEFAULTS["max_chip_var"], "max_block_var": MX.DEFAULTS["max_block_var"],
            "network": dict(NETWORK)}
QUICK = {"test_draws": 100, "network": {**NETWORK, "steps": 1500}}
SYNTHETIC = {"budgets": [0, 25, 50, 100], "calibration_draws": 10, "test_draws": 40,
             "network": {**NETWORK, "width": 32, "steps": 300, "batch": 8, "log_every": 25}}
GATE = {"band": 0.05, "tercile_drop": 0.10,                                  # R1
        "no_point_ratio": 1.05, "floor_gain": 0.30, "floor_budgets": (25, 50),          # R2
        "design_ratio": 1.15, "design_budget": 400,
        "p0_gain": 0.15, "p0_iou": 2.0, "p0_budgets": (50, 100), "p0_small": 25, "p0_small_ratio": 1.05,   # P0
        "p0_coverage": (25, 50, 100), "inner_folds": 3,
        "event_share": 0.75, "event_limit": 0.15,                            # R3
        "select_budgets": (25, 50, 100)}

MAP, DIFF, CHIP, SHR, NET = "map", "difference", "chip offsets", "shrinkage", "network"
NORMAL, TFLOOR = "design-based Normal", "t with a variance floor"
ESTIMATORS = (MAP, DIFF, CHIP, SHR, NET)
COMPARATORS = (NORMAL, TFLOOR)
CANDIDATES = (DIFF, SHR)               # the estimators R1 and R2 judge
CORRECTED = (CHIP, SHR, NET)           # the estimators that give a corrected map
CHIP_PRIOR_SD = 5.0
FEATURES = 1                           # revision of the network's inputs (part of the stamp of a saved network)
CHIP_IN, EVENT_IN = 11, 9
ZERO_OFFSET = int(np.argmin(np.abs(U.TABLE_OFFSETS)))
MAX_TOKENS = 200_000                   # chips x draws per forward pass of the network


def budgets_of(s: Mapping) -> list[int]:
    """The budgets of the settings, ascending. A positive budget below 4 is refused: a stratum that is not taken
    whole would hold a single point and the design-based variance would not exist."""
    budgets = L.budgets_of(s)
    small = [b for b in budgets if 0 < b < 4]
    if small:
        raise ValueError(f"r12.assisted.budgets: positive budgets must be at least 4 points, got {small}")
    return budgets


def network_settings(s: Mapping) -> dict:
    """The settings of the set network: `r12.assisted.network` over the contract's values (a key that is not given
    keeps the contract's value); an unknown key is an error."""
    given = dict(s.get("network") or {})
    unknown = sorted(set(given) - set(NETWORK))
    if unknown:
        raise ValueError(f"r12.assisted.network: unknown settings {unknown} (known {sorted(NETWORK)})")
    return {**NETWORK, **given}


# ------------------------------------------------------------------------------------------- the sampling frame
@dataclass
class Frame:
    """One reading of an event prepared for drawing points and for the estimators. Stratum 0 is the mapped hazard
    (u >= 0), stratum 1 the rest; `cum`, `cell_chip`, `cell_y`, `cell_u` describe the occupied cells (chip, label,
    logit bin) of each stratum."""
    name: str
    pixels: float                          # scored pixels N
    true: float                            # hazard pixels A in the labels
    pred: float                            # P, the exact sum of the calibrated probabilities
    binned: float                          # P_b, the sum of the probabilities at the bin centres
    sizes: tuple                           # (N_0, N_1)
    cum: tuple                             # per stratum: cumulated pixels of its occupied cells
    cell_chip: tuple
    cell_y: tuple
    cell_u: tuple                          # centre of the logit bin of the cell
    ranges: tuple                          # per stratum: the range of the residual y - p (the variance floor)
    tables: np.ndarray                     # (C, offsets) area of each chip under an offset
    desc: np.ndarray                       # (C, 3) predicted share, ambiguity per pixel, scaled log pixels
    has: np.ndarray                        # (C,) chips with a labelled pixel
    event_desc: np.ndarray                 # (4,) label-free descriptors of the event
    tails: tuple | None = None             # labels.chip_tails of the reading (tested events)
    coarse: np.ndarray | None = None       # (C, 2, merged bins) histogram of the loss (training events)
    chip_pixels: np.ndarray | None = None  # (C,)

    @property
    def chips(self) -> int:
        return int(self.tables.shape[0])


def frame(rd: U.Reading, *, tails: bool = False, loss_factor: int = 0) -> Frame:
    """The frame of a reading. `tails`: keep the cumulated counts for the IoU of a corrected map; `loss_factor`:
    keep the histogram merged by that many bins for the loss of the network (0: neither is kept)."""
    hist = np.asarray(rd.hist, np.int64)
    c, zero, centres = hist.shape[0], U.FINE.zero, U.FINE.centres
    total = hist.sum(1)
    pixels = float(total.sum())
    if pixels <= 0:
        raise DataProblem(f"event {rd.event.name} has no labelled pixel: it has no area to estimate")
    cum, cell_chip, cell_y, cell_u, ranges, sizes = [], [], [], [], [], []
    for sl in (slice(zero, None), slice(0, zero)):
        part = hist[:, :, sl]
        width = part.shape[2]
        idx = np.flatnonzero(part.ravel())
        chip, rest = np.divmod(idx, 2 * width)
        y, b = np.divmod(rest, width)
        cum.append(np.cumsum(part.ravel()[idx]))
        cell_chip.append(chip); cell_y.append(y.astype(np.float64)); cell_u.append(centres[sl][b])
        sizes.append(int(cum[-1][-1]) if idx.size else 0)
        p = D.sigmoid(centres[sl][np.unique(b)]) if idx.size else np.zeros(0)
        ranges.append((-float(p.max()), 1.0 - float(p.min())) if p.size else (0.0, 0.0))
    if sum(sizes) != int(round(float(np.sum(rd.n)))) or int(hist[:, 1].sum()) != int(round(rd.true)):
        raise DataProblem(f"event {rd.event.name}: the histograms hold {sum(sizes)} pixels and {int(hist[:, 1].sum())} "
                          f"hazard pixels, the summary {rd.pixels:.0f} and {rd.true:.0f}")
    n_c = total.sum(1).astype(np.float64)
    has = n_c > 0
    safe = np.where(has, n_c, 1.0)
    desc = np.stack([rd.sp / safe, rd.spq / safe, (np.log(safe) - 10.0) / 3.0], 1) * has[:, None]
    pred = float(np.sum(rd.sp))
    event_desc = np.array([np.log((pred + U.EPS_PIXELS) / pixels), float(np.sum(rd.spq)) / pixels,
                           (np.log(pixels) - 13.0) / 3.0, np.log(max(int(has.sum()), 1)) / 5.0])
    tables = rd.tables()
    out = Frame(rd.event.name, pixels, float(hist[:, 1].sum()), pred, float(tables[:, ZERO_OFFSET].sum()),
                tuple(sizes), tuple(cum), tuple(cell_chip), tuple(cell_y), tuple(cell_u), tuple(ranges), tables,
                desc, has, event_desc)
    if tails:
        out.tails = L.chip_tails(rd.hist)
    if loss_factor:
        if hist.shape[2] % int(loss_factor):
            raise ValueError(f"r12.assisted.network.loss_bin_factor = {loss_factor} does not divide {hist.shape[2]} bins")
        out.coarse = hist.reshape(c, 2, -1, int(loss_factor)).sum(-1).astype(np.float32)
        out.chip_pixels = n_c
    return out


def loss_centres(factor: int) -> np.ndarray:
    """Centres of the merged logit bins of the loss."""
    return U.FINE.centres.reshape(-1, int(factor)).mean(1)


# ------------------------------------------------------------------------------------------- drawing points
def distinct(rng: np.random.Generator, size: int, n: int, draws: int) -> np.ndarray:
    """(draws, n) ranks in 0 .. size - 1, each row a uniform random subset of n distinct ranks (n <= size).

    A small or nearly exhausted population is sampled by the n smallest of `size` random keys. Otherwise ranks are
    drawn with replacement and the first n distinct values of each row are kept: whatever the number of repeats,
    the set of the first n distinct values of an independent uniform sequence is a uniform subset, and a row that
    does not hold n distinct values is drawn again as a whole (the rule does not depend on which ranks came up, so
    the subset stays uniform)."""
    if n > size:
        raise ValueError(f"{n} points asked of a stratum of {size} pixels")
    if n == 0:
        return np.zeros((draws, 0), np.int64)
    if n == size:
        return np.broadcast_to(np.arange(size, dtype=np.int64), (draws, size)).copy()
    if size <= max(2 * n, 512):
        return np.argpartition(rng.random((draws, size)), n - 1, axis=1)[:, :n].astype(np.int64)
    m = int(math.ceil(-size * math.log1p(-n / size) * 1.1)) + 4 * int(math.ceil(math.sqrt(n))) + 8
    out = np.zeros((draws, n), np.int64)
    todo = np.arange(draws)
    while todo.size:
        x = rng.integers(0, size, size=(todo.size, m))
        order = np.argsort(x, axis=1, kind="stable")
        xs = np.take_along_axis(x, order, 1)
        repeat = np.zeros(x.shape, bool)
        np.put_along_axis(repeat, order[:, 1:], xs[:, 1:] == xs[:, :-1], 1)    # stable: the later one of two equals
        rank = np.cumsum(~repeat, 1)
        ok = rank[:, -1] >= n
        keep = ~repeat & (rank <= n)
        out[todo[ok]] = x[ok][keep[ok]].reshape(-1, n)
        todo = todo[~ok]
    return out


@dataclass
class Points:
    """`draws` samples of an event: the logit (bin centre), label and chip of every point (draws, points); the
    first `take[0]` columns are the points of the mapped-hazard stratum."""
    u: np.ndarray
    y: np.ndarray
    chip: np.ndarray
    take: tuple

    @property
    def stratum(self) -> np.ndarray:
        return (np.arange(self.u.shape[1]) >= self.take[0]).astype(np.int64)


def draw(fr: Frame, n: int, draws: int, rng: np.random.Generator) -> Points:
    """`draws` independent stratified samples of n points of the event, without replacement, equal allocation (a
    stratum smaller than its share is taken whole and the rest goes to the other; an event with fewer than n pixels
    is taken whole)."""
    take = L.allocate(int(n), *fr.sizes)
    u, y, chip = [], [], []
    for h in (0, 1):
        cell = np.searchsorted(fr.cum[h], distinct(rng, fr.sizes[h], take[h], draws), side="right")
        u.append(fr.cell_u[h][cell]); y.append(fr.cell_y[h][cell]); chip.append(fr.cell_chip[h][cell])
    return Points(np.concatenate(u, 1), np.concatenate(y, 1), np.concatenate(chip, 1).astype(np.int64), take)


def point_weights(take: Sequence[int], sizes: Sequence[int], kind: str) -> np.ndarray:
    """(points,) weights of the points in the offset fits, in the order of `Points`: the design weights N_h / n_h
    rescaled to the effective sample size (`labels.design_weights`), or one for every point."""
    if kind == "design":
        return L.design_weights(take, sizes)
    if kind == "equal":
        return np.ones(int(sum(take)))
    raise ValueError(f"r12.assisted.weights must be 'design' or 'equal', got {kind!r}")


# ------------------------------------------------------------------------------------------- the estimators
@dataclass(frozen=True)
class Prior:
    """The Normal priors of the shrinkage estimator: the mean offset and the standard deviations of the event and
    chip effects (the variance components of the training events of the fold, floored)."""
    mean: float
    event_sd: float
    chip_sd: float


def prior_of(comp: U.Components, floor: float) -> Prior:
    sd = lambda v: max(float(np.sqrt(max(v, 0.0))), float(floor))
    return Prior(float(comp.mean), sd(comp.event), sd(comp.chip))


def chip_modes(u: np.ndarray, y: np.ndarray, chip: np.ndarray, n_chips: int, sd: float,
               weight: np.ndarray, iters: int = 40) -> np.ndarray:
    """(R, C) posterior mode of the offset b_c of every chip in logit P(y = 1) = u + b_chip under b_c ~ N(0, sd^2),
    given points (R, n) with weights (n,) or (R, n); a chip without points keeps 0. Damped Newton, one chip at a
    time in closed form (the chips are not coupled)."""
    r = u.shape[0]
    b = np.zeros((r, n_chips))
    if not u.shape[1]:
        return b
    flat = (np.arange(r)[:, None] * n_chips + chip).ravel()
    per_chip = lambda x: np.bincount(flat, x.ravel(), minlength=r * n_chips).reshape(r, n_chips)
    w = np.broadcast_to(np.asarray(weight, np.float64), u.shape)
    prec = 1.0 / sd ** 2
    for _ in range(iters):
        p = D.sigmoid(u + np.take_along_axis(b, chip, 1))
        step = np.clip((per_chip(w * (y - p)) - b * prec) / (per_chip(w * p * (1.0 - p)) + prec), -2.0, 2.0)
        b = np.clip(b + step, -U.OFFSET_LIMIT, U.OFFSET_LIMIT)
        if float(np.abs(step).max()) < 1e-6:
            break
    return b


def area_of(fr: Frame, shift: np.ndarray) -> np.ndarray:
    """(R,) hazard area of the event when its chips are shifted by `shift` (R, C): the map's area plus the change
    of every chip's tabulated area, clipped to [0, scored pixels]. No shift gives the map exactly."""
    moved = U.interp_tables(fr.tables, shift) - fr.tables[:, ZERO_OFFSET]
    return np.clip(fr.pred + moved.sum(-1), 0.0, fr.pixels)


@dataclass
class Batch:
    """Points of R rows (draws of one event, or one draw of several events) padded to common numbers of points and
    chips: `valid` marks real points, `mask` real chips with a labelled pixel; `w` is zero on padding."""
    u: np.ndarray
    y: np.ndarray
    chip: np.ndarray
    stratum: np.ndarray
    w: np.ndarray
    valid: np.ndarray
    desc: np.ndarray                       # (R, C, 3)
    mask: np.ndarray                       # (R, C)
    event: np.ndarray                      # (R, 4)


def batch_of(fr: Frame, pts: Points, weight: np.ndarray) -> Batch:
    """The draws of one event as a batch (nothing is padded)."""
    shape = pts.u.shape
    return Batch(pts.u, pts.y, pts.chip, np.broadcast_to(pts.stratum, shape), np.broadcast_to(weight, shape),
                 np.ones(shape, bool), np.broadcast_to(fr.desc, (shape[0],) + fr.desc.shape),
                 np.broadcast_to(fr.has, (shape[0], fr.chips)), np.broadcast_to(fr.event_desc, (shape[0], 4)))


def stack(frames: Sequence[Frame], points: Sequence[Points], kind: str) -> Batch:
    """One draw of each of several events as a padded batch (the batch of a training step)."""
    r, n, c = len(frames), max(p.u.shape[1] for p in points), max(f.chips for f in frames)
    out = Batch(np.zeros((r, n)), np.zeros((r, n)), np.zeros((r, n), np.int64), np.zeros((r, n), np.int64),
                np.zeros((r, n)), np.zeros((r, n), bool), np.zeros((r, c, 3)), np.zeros((r, c), bool), np.zeros((r, 4)))
    for i, (fr, p) in enumerate(zip(frames, points)):
        k = p.u.shape[1]
        out.u[i, :k], out.y[i, :k], out.chip[i, :k], out.stratum[i, :k] = p.u[0], p.y[0], p.chip[0], p.stratum
        out.w[i, :k], out.valid[i, :k] = point_weights(p.take, fr.sizes, kind), True
        out.desc[i, : fr.chips], out.mask[i, : fr.chips], out.event[i] = fr.desc, fr.has, fr.event_desc
    return out


def shrink(batch: Batch, prior: Prior) -> dict:
    """The posterior mode of the event and chip offsets of every row of a batch (`labels.posterior`)."""
    c = batch.mask.shape[1]
    return L.posterior(batch.u, batch.y, batch.chip, c, prior.event_sd, np.full(c, prior.chip_sd), prior.mean, batch.w)


def design_error(parts: Sequence[np.ndarray], sizes: Sequence[int], ranges: Sequence[tuple]) -> tuple:
    """(standard error, degrees of freedom) (R,) of the difference estimator from the residuals `parts` [(R, n_h)]
    of stratified samples of strata of sizes N_h whose residuals lie in `ranges`: the variance of
    `labels.difference_floor`, sum_h N_h^2 (1 - n_h / N_h) floored_variance_h / n_h over the strata that are not
    taken whole, and its Satterthwaite degrees of freedom (at least one). The floor makes the standard error
    positive whatever the sample shows (identical residuals, a single point); only when every stratum is taken
    whole is the variance zero, the estimate is then the population total, and the standard error is set to one
    pixel so that the studentised error (zero) exists."""
    r = parts[0].shape[0]
    var, spread = np.zeros(r), np.zeros(r)
    for x, size, (lower, upper) in zip(parts, sizes, ranges):
        n = x.shape[1]
        if n == 0 or n >= size:
            if n == 0 and size > 0:
                raise ValueError(f"a stratum of {size} pixels without a point: the difference estimator does not exist")
            continue
        v = size ** 2 * (1.0 - n / size) * L.floored_variance(x, lower, upper) / n
        var, spread = var + v, spread + np.square(v) / max(n - 1, 1)
    some = spread > 0
    dof = np.where(some, np.maximum(np.square(var) / np.where(some, spread, 1.0), 1.0), 1.0)
    return np.where(var > 0, np.sqrt(var), U.EPS_PIXELS), dof


def studentised_interval(raw, se, lower, upper, pixels: float) -> tuple[np.ndarray, np.ndarray]:
    """The area interval raw + se [lower, upper] clipped to [0, pixels]: `lower` and `upper` bound the studentised
    error (A - raw) / se (numbers or one per draw; an infinite bound gives 0 or the scored pixels)."""
    raw, se = np.asarray(raw, np.float64), np.asarray(se, np.float64)
    return (np.clip(raw + se * np.asarray(lower, np.float64), 0.0, pixels),
            np.clip(raw + se * np.asarray(upper, np.float64), 0.0, pixels))


def estimate(fr: Frame, pts: Points, prior: Prior, net: "SetNetwork | None", level: float, *,
             weights: str = "design", design: bool = False) -> dict:
    """Every estimate of the hazard area of an event from the draws `pts` (at least one point per draw):
    'areas' {estimator: (R,)}, 'shifts' {estimator: (R, C) offsets of the corrected map, relative to the source cut},
    'raw', 'se', 'dof' (R,) of the difference estimator (the estimate before clipping, `design_error`) and, with
    `design`, 'design' {comparator: (lower, upper)} clipped to [0, scored pixels]."""
    hi_n = fr.pixels
    resid = pts.y - D.sigmoid(pts.u)
    parts = [resid[:, : pts.take[0]], resid[:, pts.take[0]:]]
    est, lo, hi = L.stratified(parts, fr.sizes, level, base=fr.binned)
    se, dof = design_error(parts, fr.sizes, fr.ranges)
    out: dict = {"areas": {DIFF: np.clip(est, 0.0, hi_n)}, "shifts": {}, "design": {}, "raw": est, "se": se, "dof": dof}
    if design:
        t = st.t.ppf(0.5 + level / 2.0, dof)
        out["design"] = {NORMAL: (np.clip(lo, 0.0, hi_n), np.clip(hi, 0.0, hi_n)),
                         TFLOOR: studentised_interval(est, se, -t, t, hi_n)}
    batch = batch_of(fr, pts, point_weights(pts.take, fr.sizes, weights))
    chip = chip_modes(pts.u, pts.y, pts.chip, fr.chips, CHIP_PRIOR_SD, batch.w)
    post = shrink(batch, prior)
    both = post["a"][:, None] + post["b"]
    out["areas"].update({CHIP: area_of(fr, chip), SHR: area_of(fr, both)})
    out["shifts"].update({CHIP: chip, SHR: both - prior.mean})
    if net is not None:
        total = both + correction(net, batch, post, prior)
        out["areas"][NET] = area_of(fr, total)
        out["shifts"][NET] = total - prior.mean
    return out


# ------------------------------------------------------------------------------------------- the set network
def features(batch: Batch, post: Mapping, prior: Prior) -> tuple[np.ndarray, np.ndarray]:
    """The inputs of the network: (R, C, CHIP_IN) per chip and (R, EVENT_IN) per event.

    Per chip: log(1 + points) by stratum and label (4), the signed log of the sum of their logits and of the sum of
    their residuals y - p, the chip's label-free descriptors (predicted share, ambiguity per pixel, scaled log
    pixels), its shrinkage offset b_c and the posterior sd of b_c given the event offset relative to the prior sd.
    Per event: log(1 + points), the event offset minus the prior mean, its posterior sd relative to the prior sd,
    the event's descriptors (log predicted share, ambiguity per pixel, scaled log pixels, scaled log chips) and the
    two prior sds of the fold."""
    r, c = batch.mask.shape
    row = np.arange(r)[:, None] * c + batch.chip
    v = batch.valid.astype(np.float64)
    cell = (row * 4 + batch.stratum * 2 + batch.y.astype(np.int64)).ravel()
    counts = np.bincount(cell, v.ravel(), minlength=r * c * 4).reshape(r, c, 4)
    per_chip = lambda x: np.bincount(row.ravel(), (x * v).ravel(), minlength=r * c).reshape(r, c)
    slog = lambda x: np.sign(x) * np.log1p(np.abs(x))
    chip_x = np.concatenate([np.log1p(counts), slog(per_chip(batch.u))[..., None],
                             slog(per_chip(batch.y - D.sigmoid(batch.u)))[..., None], batch.desc,
                             post["b"][..., None], (1.0 / np.sqrt(post["d"]) / prior.chip_sd)[..., None]], -1)
    event_x = np.concatenate([(np.log1p(v.sum(1)) / 6.0)[:, None], (post["a"] - prior.mean)[:, None],
                              (1.0 / np.sqrt(post["schur"]) / prior.event_sd)[:, None], batch.event,
                              np.full((r, 1), prior.event_sd), np.full((r, 1), prior.chip_sd)], -1)
    return chip_x * batch.mask[..., None], event_x


class SetNetwork(nn.Module):
    """Chip tokens, their mean with the event's totals as the event code, and a decoder from (token, code) to a
    correction of the chip's offset. Every block has `layers` linear layers of `width` units with GELU; the output
    layer starts at zero, so the untrained network adds nothing to the shrinkage offsets. The initial weights
    depend only on `seed` (a generator of their own: the global random state of torch is not touched)."""

    def __init__(self, width: int = 64, layers: int = 2, seed: int = 0):
        super().__init__()
        linear = lambda i, o: nn.utils.skip_init(nn.Linear, i, o)      # no draw from the global generator
        block = lambda first: nn.Sequential(*[m for j in range(int(layers))
                                              for m in (linear(first if j == 0 else width, width), nn.GELU())])
        self.encoder, self.code, self.decoder = block(CHIP_IN), block(width + EVENT_IN), block(2 * width)
        self.head = linear(width, 1)
        gen = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    bound = 1.0 / math.sqrt(m.in_features)
                    m.weight.copy_((torch.rand(m.weight.shape, generator=gen) * 2 - 1) * bound)
                    m.bias.copy_((torch.rand(m.bias.shape, generator=gen) * 2 - 1) * bound)
            self.head.weight.zero_()
            self.head.bias.zero_()

    def forward(self, chip_x: torch.Tensor, event_x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """(R, C) corrections for chip inputs (R, C, CHIP_IN), event inputs (R, EVENT_IN) and the chip mask."""
        m = mask.unsqueeze(-1).to(chip_x.dtype)
        tok = self.encoder(chip_x)
        mean = (tok * m).sum(1) / m.sum(1).clamp(min=1.0)
        code = self.code(torch.cat([mean, event_x], -1))
        both = torch.cat([tok, code.unsqueeze(1).expand(-1, tok.shape[1], -1)], -1)
        return self.head(self.decoder(both)).squeeze(-1) * m.squeeze(-1)


def _tensors(batch: Batch, post: Mapping, prior: Prior) -> tuple:
    chip_x, event_x = features(batch, post, prior)
    return (torch.from_numpy(np.ascontiguousarray(chip_x, np.float32)),
            torch.from_numpy(np.ascontiguousarray(event_x, np.float32)), torch.from_numpy(np.array(batch.mask, bool)))


def correction(net: SetNetwork, batch: Batch, post: Mapping, prior: Prior) -> np.ndarray:
    """(R, C) corrections of the network for the rows of a batch (no gradient; rows in pieces of bounded size)."""
    chip_x, event_x, mask = _tensors(batch, post, prior)
    rows = max(1, MAX_TOKENS // max(mask.shape[1], 1))
    net.eval()
    with torch.no_grad():
        out = [net(chip_x[i: i + rows], event_x[i: i + rows], mask[i: i + rows]) for i in range(0, mask.shape[0], rows)]
    return torch.cat(out).double().numpy()


def step_loss(net: SetNetwork, frames: Sequence[Frame], n: int, prior: Prior, rng: np.random.Generator, *,
              weights: str, factor: int, loss_chips: int = 0) -> tuple[torch.Tensor, float]:
    """(loss of the network, loss of the shrinkage offsets alone) for one fresh draw of n points of each event of
    `frames` (built with `loss_factor` = factor): the mean over the events of the mean over their chips of the mean
    log-loss (nats per pixel) of the labelled pixels of the chip under its offset. `loss_chips` > 0: an event with
    more chips contributes a random subset of that size."""
    batch = stack(frames, [draw(fr, n, 1, rng) for fr in frames], weights)
    post = shrink(batch, prior)
    chip_x, event_x, mask = _tensors(batch, post, prior)
    base = torch.from_numpy((post["a"][:, None] + post["b"]).astype(np.float32))
    total = base + net(chip_x, event_x, mask)
    picks = []
    for fr in frames:
        idx = np.flatnonzero(fr.has)
        picks.append(idx if not loss_chips or idx.size <= loss_chips else rng.choice(idx, loss_chips, replace=False))
    m = max(p.size for p in picks)
    bins = frames[0].coarse.shape[2]
    hist, pixels = np.zeros((len(frames), m, 2, bins), np.float32), np.ones((len(frames), m), np.float32)
    index, used = np.zeros((len(frames), m), np.int64), np.zeros((len(frames), m), np.float32)
    for i, (fr, p) in enumerate(zip(frames, picks)):
        hist[i, : p.size], pixels[i, : p.size], index[i, : p.size], used[i, : p.size] = \
            fr.coarse[p], fr.chip_pixels[p], p, 1.0
    hist_t, used_t = torch.from_numpy(hist), torch.from_numpy(used)
    centres = torch.from_numpy(loss_centres(factor).astype(np.float32))
    idx_t = torch.from_numpy(index)

    def loss_of(shift: torch.Tensor) -> torch.Tensor:
        s = centres + shift.gather(1, idx_t).unsqueeze(-1)
        per_chip = (hist_t[:, :, 1] * nn.functional.softplus(-s) + hist_t[:, :, 0] * nn.functional.softplus(s)).sum(-1)
        per_chip = per_chip / torch.from_numpy(pixels)
        return ((per_chip * used_t).sum(1) / used_t.sum(1).clamp(min=1.0)).mean()

    with torch.no_grad():
        plain = float(loss_of(base))
    return loss_of(total), plain


def train_network(frames: Sequence[Frame], prior: Prior, s: Mapping, budgets: Sequence[int], weights: str, seed: int,
                  rng: np.random.Generator, desc: str = "") -> tuple[SetNetwork, list]:
    """The set network of one fold: Adam with cosine decay on fresh draws of the training events (`frames`, built
    with the loss histogram), each step a batch of events at one budget drawn from the positive `budgets`. Returns
    the network and its training curve, one record per `log_every` steps: the mean loss, the mean loss of the
    shrinkage offsets on the same batches and their difference (`gain`: positive when the network is better)."""
    budgets = [int(b) for b in budgets if int(b) > 0]
    if not frames or not budgets:
        raise DataProblem(f"the set network needs training events and a positive budget ({len(frames)} events, "
                          f"budgets {list(budgets)})")
    net = SetNetwork(int(s["width"]), int(s["layers"]), int(seed))
    steps, size, every = int(s["steps"]), min(int(s["batch"]), len(frames)), max(1, int(s["log_every"]))
    opt = torch.optim.Adam(net.parameters(), lr=float(s["lr"]), weight_decay=float(s["weight_decay"]))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    history, acc = [], []
    net.train()
    with progress(total=steps, desc=desc or "assisted: set network", unit="step", leave=False) as bar:
        for step in range(1, steps + 1):
            n = int(budgets[int(rng.integers(len(budgets)))])
            pick = rng.choice(len(frames), size=size, replace=False)
            loss, plain = step_loss(net, [frames[i] for i in pick], n, prior, rng, weights=weights,
                                    factor=int(s["loss_bin_factor"]), loss_chips=int(s["loss_chips"]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
            acc.append((float(loss.detach()), plain))
            if step % every == 0 or step == steps:
                a = np.mean(acc, 0)
                history.append({"step": step, "loss": float(a[0]), "shrinkage_loss": float(a[1]),
                                "gain": float(a[1] - a[0])})
                acc = []
            bar.update(1)
    net.eval()
    return net, history


def network_stamp(units_stamp, fold: int, names: Sequence[str], prior: Prior, s: Mapping, budgets: Sequence[int],
                  weights: str, seed: int, draw_seed: int) -> str:
    """The identity of everything a saved network depends on: the chip summaries (their stamp holds the calibration
    and the design), the fold and its training events, the priors, the settings and the seeds."""
    text = json.dumps({"units": units_stamp, "fold": int(fold), "events": sorted(names),
                       "prior": [prior.mean, prior.event_sd, prior.chip_sd], "network": dict(s),
                       "budgets": [int(b) for b in budgets], "weights": weights, "seed": int(seed),
                       "draw_seed": int(draw_seed), "features": FEATURES}, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def fold_network(out: Path, tag: str, stamp: str, train, s: Mapping, seed: int) -> tuple[SetNetwork, list, bool]:
    """(network, training curve, reused) of one scope and fold: read from `net_<tag>.pt` when its stamp is `stamp`,
    otherwise trained by `train()` -> (network, curve) and saved with the curve and the stamp next to it."""
    path, meta = out / f"net_{tag}.pt", out / f"net_{tag}.json"
    saved = read_json_or(meta, None)
    if saved is not None and saved.get("stamp") == stamp and path.is_file():
        net = SetNetwork(int(s["width"]), int(s["layers"]), int(seed))
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        net.eval()
        return net, list(saved.get("history") or []), True
    meta.unlink(missing_ok=True)
    net, history = train()
    out.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), path)
    write_json(meta, {"stamp": stamp, "history": history})
    return net, history, False


def cross_fit(inner: Sequence[int], train) -> tuple[list, "SetNetwork", dict]:
    """The networks of one outer fold (section 7.4 of the contract). `inner` gives the inner fold of every training
    event; `train(indices, label)` returns the network trained on the training events `indices`. Returns (the
    network that scores each training event as a calibration event: the one trained without its inner fold; the
    network for the tested events, trained on all training events; {label: indices} of what each was trained on).
    No calibration event is scored by a network that saw it."""
    inner = np.asarray(inner, np.int64)
    parts = sorted(set(inner.tolist()))
    if len(parts) < 2:
        raise DataProblem(f"{len(parts)} inner fold among {inner.size} training events: the networks cannot be cross-fitted")
    sets = {f"without inner fold {j}": np.flatnonzero(inner != j) for j in parts}
    nets = {j: train(sets[f"without inner fold {j}"], f"inner{j}") for j in parts}
    sets["all"] = np.arange(inner.size)
    return [nets[int(j)] for j in inner], train(sets["all"], "all"), sets


def score_of(name: str, true: float, e: Mapping) -> np.ndarray:
    """(R,) calibration scores of an estimator from the result of `estimate`: the studentised error of the
    difference estimator, the log-area score of the others."""
    return (true - e["raw"]) / e["se"] if name == DIFF else U.log_score(true, e["areas"][name])


def interval_of(name: str, e: Mapping, bounds: tuple, pixels: float) -> tuple[np.ndarray, np.ndarray]:
    """The calibrated interval of an estimator under the score bounds of `pooled_bounds`."""
    if name == DIFF:
        return studentised_interval(e["raw"], e["se"], *bounds, pixels)
    return U.log_interval(e["areas"][name], *bounds, pixels)


# ------------------------------------------------------------------------------------------- calibration across events
def pooled_bounds(scores: np.ndarray, level: float) -> tuple[float, float]:
    """(lower, upper) bounds on the score of a new event from the scores (m events, K draws each) of the calibration
    events: order statistics of the m K pooled scores at the conformal ranks of m events (module docstring). With
    K = 1, or with all draws of an event equal, these are the two conformal tails of `methods.tails`."""
    scores = np.asarray(scores, np.float64)
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError("calibration scores must be a finite (events, draws) array")
    m, k = scores.shape
    lo_rank, hi_rank = M.tail_ranks(m, level)
    s = np.sort(scores.ravel())
    return (float(s[(lo_rank - 1) * k]) if lo_rank >= 1 else float("-inf"),
            float(s[hi_rank * k - 1]) if hi_rank <= m else float("inf"))


def _row(fr: Frame, name: str, n: int, points: int, est, lo, hi, iou=None, unbounded: bool = False) -> dict:
    """The record of one tested event, estimator and budget over its draws: the mean estimate, the share of the
    draws whose interval holds the labelled area (a draw without a finite interval is not covered), the median
    half-width relative to the map's predicted area + 1 over the draws with an interval, and the mean IoU of the
    corrected map over the draws where it is defined."""
    est, lo, hi = (np.atleast_1d(np.asarray(x, np.float64)) for x in (est, lo, hi))
    ok = np.isfinite(lo) & np.isfinite(hi)
    row = {"event": fr.name, "pixels": fr.pixels, "true": fr.true, "pred": fr.pred,
           "pred_share": fr.pred / fr.pixels, "estimator": name, "n": int(n), "points": int(points),
           "draws": int(lo.size), "estimate": float(est.mean()) if np.isfinite(est).all() else float("nan"),
           "covered": float((U.covers(np.where(ok, lo, 0.0), np.where(ok, hi, 0.0), fr.true) & ok).mean()),
           "half_width": float(np.median(0.5 * (hi[ok] - lo[ok]) / (fr.pred + U.EPS_PIXELS))) if ok.any() else float("nan"),
           "no_interval": int((~ok).sum()), "unbounded": bool(unbounded), "iou": float("nan"), "iou_draws": 0}
    if iou is not None:
        iou = np.atleast_1d(np.asarray(iou, np.float64))
        fin = np.isfinite(iou)
        row["iou_draws"] = int(fin.sum())
        if fin.any():
            row["iou"] = float(iou[fin].mean())
    return row


def fold_study(cal: Sequence[U.Reading], test: Sequence[U.Reading], prior: Prior, net: SetNetwork | None, s: Mapping,
               level: float, seed: int, key: Sequence = (), bar=None, cal_nets: Sequence | None = None) -> dict:
    """One outer fold: the bounds of every estimator and budget from the calibration readings `cal`, and the records
    of the tested readings `test` under them. {'bounds': {(estimator, n): (lower, upper)}, 'rows': [...]}. `net` is
    the network applied to the tested readings, `cal_nets` the network that scores each calibration reading (one
    per reading, from `cross_fit`; required with `net`).

    The bounds are a function of `cal`, the prior, the networks of `cal_nets` and the seed only: a tested reading is used to draw
    its own points, to form its own estimates and as the truth of its own interval. The generator of a draw depends
    on the seed, `key`, the side, the event's name and the budget, never on a label."""
    budgets, weights = budgets_of(s), str(s["weights"])
    k_cal, k_test = int(s["calibration_draws"]), int(s["test_draws"])
    if k_cal < 1 or k_test < 1 or not cal:
        raise ValueError(f"{len(cal)} calibration events, {k_cal} calibration and {k_test} test draws: all must be positive")
    names = (DIFF, CHIP, SHR) + ((NET,) if net is not None else ())
    if net is not None and (cal_nets is None or len(cal_nets) != len(cal)):
        raise ValueError("a network needs the networks that score the calibration events, one per event (cross_fit)")
    cal_frames = [frame(rd) for rd in cal]
    test_frames = [frame(rd, tails=True) for rd in test]
    bounds: dict = {}
    rows: list = []
    for n in budgets:
        if n == 0:
            bounds[(MAP, 0)] = pooled_bounds(U.log_score([fr.true for fr in cal_frames],
                                                         [fr.pred for fr in cal_frames])[:, None], level)
        else:
            scores = {name: np.zeros((len(cal_frames), k_cal)) for name in names}
            for i, fr in enumerate(cal_frames):
                pts = draw(fr, n, k_cal, rng_for(seed, "assisted", *key, "calibration", fr.name, n))
                e = estimate(fr, pts, prior, cal_nets[i] if net is not None else None, level, weights=weights)
                for name in names:
                    scores[name][i] = score_of(name, fr.true, e)
                if bar is not None:
                    bar.update(1)
            for name in names:
                bounds[(name, n)] = pooled_bounds(scores[name], level)
        for fr in test_frames:
            tp, fp = fr.tails
            if n == 0:
                b = bounds[(MAP, 0)]
                lo, hi = U.log_interval(fr.pred, *b, fr.pixels)
                rows.append(_row(fr, MAP, 0, 0, fr.pred, lo, hi, L.corrected_iou(tp, fp, np.zeros((1, fr.chips))),
                                 not np.isfinite(b).all()))
                continue
            pts = draw(fr, n, k_test, rng_for(seed, "assisted", *key, "test", fr.name, n))
            e = estimate(fr, pts, prior, net, level, weights=weights, design=True)
            points = int(sum(pts.take))
            for name in names:
                b = bounds[(name, n)]
                lo, hi = interval_of(name, e, b, fr.pixels)
                iou = L.corrected_iou(tp, fp, e["shifts"][name]) if name in e["shifts"] else None
                rows.append(_row(fr, name, n, points, e["areas"][name], lo, hi, iou, not np.isfinite(b).all()))
            for name, (lo, hi) in e["design"].items():
                rows.append(_row(fr, name, n, points, e["areas"][DIFF], lo, hi))
            if bar is not None:
                bar.update(1)
    return {"bounds": bounds, "rows": rows}


# ------------------------------------------------------------------------------------------- summaries
def _mean(values) -> float:
    v = np.asarray(list(values), np.float64)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def summarise(rows: Sequence[Mapping], boot: Mapping) -> list:
    """One row per estimator and budget of one scope over its tested events: the coverage (mean over the events of
    the share of their covered draws, 95 % event-bootstrap interval), the median over the events of the median
    half-width, the coverage within the terciles of the predicted hazard share (terciles among these events), the
    share of the events with less than GATE['event_share'] of their draws covered, and the mean IoU."""
    out = []
    keys = list(dict.fromkeys((x["estimator"], x["n"]) for x in rows))
    for name, n in keys:
        part = [x for x in rows if x["estimator"] == name and x["n"] == n]
        cov = CT.bootstrap_mean({x["event"]: x["covered"] for x in part}, **boot)
        ter = IV.tercile_of(np.array([x["pred_share"] for x in part]))
        share = np.array([x["covered"] for x in part])
        iou = [x["iou"] for x in part if np.isfinite(x["iou"])]
        out.append({**{k: part[0][k] for k in ("scope", "hazard", "variant") if k in part[0]},
                    "estimator": name, "n": n, "events": len(part), "coverage": cov["estimate"], "lo": cov["lo"],
                    "hi": cov["hi"], "half_width": U.median([x["half_width"] for x in part]),
                    **{f"coverage, {t} tercile": _mean(share[ter == i]) for i, t in enumerate(IV.TERCILES)},
                    "events_below": float((share < GATE["event_share"]).mean()),
                    "iou": _mean(iou), "iou_events": len(iou), "points": _mean(x["points"] for x in part),
                    "no_interval": int(sum(x["no_interval"] for x in part)),
                    "unbounded": int(sum(bool(x["unbounded"]) for x in part))})
    return out


def seed_means(summary: Sequence[Mapping], hazard: str) -> dict:
    """{estimator: {n: {'coverage', 'lowest', 'half_width', 'iou', 'events_below', 'seeds', 'events'}}}: the means
    over the scopes (training seeds) of a hazard of the rows of `summarise`."""
    out: dict = {}
    for x in summary:
        if x["hazard"] == hazard:
            out.setdefault(x["estimator"], {}).setdefault(int(x["n"]), []).append(x)
    mean = lambda per, key: _mean(x[key] for x in per)
    return {name: {n: {"coverage": mean(per, "coverage"), "lowest": mean(per, f"coverage, {IV.TERCILES[0]} tercile"),
                       "terciles": [mean(per, f"coverage, {t} tercile") for t in IV.TERCILES],
                       "half_width": mean(per, "half_width"), "iou": mean(per, "iou"),
                       "events_below": mean(per, "events_below"), "seeds": len(per), "events": int(per[0]["events"])}
                   for n, per in sorted(by_n.items())} for name, by_n in out.items()}


def iou_contrasts(rows: Sequence[Mapping], hazard: str, boot: Mapping, a: str = NET, b: str = SHR) -> dict:
    """{n: contrast} of the pooled event IoU of estimator `a` minus `b` on a hazard: the IoU of an event is first
    averaged over the scopes (training seeds) that hold it, then `contrast.paired` over the events."""
    acc: dict = {}
    for x in rows:
        if x["hazard"] == hazard and x["estimator"] in (a, b) and np.isfinite(x["iou"]):
            acc.setdefault(int(x["n"]), {}).setdefault(x["estimator"], {}).setdefault(x["event"], []).append(x["iou"])
    avg = lambda d: {e: float(np.mean(v)) for e, v in d.items()}
    return {n: CT.paired(avg(v[a]), avg(v[b]), **boot) for n, v in sorted(acc.items()) if a in v and b in v}


# ------------------------------------------------------------------------------------------- the gates
def combine(states: Mapping[str, bool | None], hazards: Sequence[str], incomplete: Sequence[str] = ()) -> bool | None:
    """A gate over the hazards of the round: fail when a judged hazard fails; pass only when every hazard is judged
    and passes; undetermined otherwise (the rule of `intervals.gate`). A hazard in `incomplete` (fewer of its scopes
    finished than the configuration enables: its "mean over the seeds" is not the contract's) cannot pass: it
    leaves the gate undetermined unless a hazard fails on the scopes that did finish."""
    if any(v is False for v in states.values()):
        return False
    if any(states.get(h) is None or h in incomplete for h in hazards):
        return None
    return True


def expected_scopes(r: R12, hazard: str) -> list[str]:
    """The scopes a gate of the hazard needs: its primary scope and the seed scopes the configuration enables
    (`r12.variants.seeds` - 1 of them)."""
    return [sc.name for sc in r.variants() if sc.hazard == hazard and sc.variant in ("main", "seed")]


def _all(parts: Sequence[bool | None]) -> bool | None:
    """False when a part fails, None when a part could not be judged (and none fails), True otherwise."""
    if any(p is False for p in parts):
        return False
    return None if any(p is None for p in parts) or not parts else True


def _get(means: Mapping, name: str, n: int, key: str) -> float:
    v = ((means.get(name) or {}).get(n) or {}).get(key)
    return float(v) if v is not None and np.isfinite(v) else float("nan")


def _at_most(a: float, b: float, factor: float) -> bool | None:
    """a <= factor x b, None when either does not exist."""
    return bool(a <= factor * b + 1e-9) if np.isfinite(a) and np.isfinite(b) else None


def judge_r1(means: Mapping[str, Mapping], level: float, hazards: Sequence[str], incomplete: Sequence[str] = ()) -> dict:
    """Gate R1 from {hazard: seed_means}. An estimator (difference, shrinkage) meets it on a hazard when at every
    budget n > 0 its mean coverage lies within GATE['band'] of the level and its coverage in the lowest tercile of
    the predicted share is at least the level minus GATE['tercile_drop']; None without a budget or a number.
    'passed': True when an estimator meets it on every hazard of `hazards`, False when every estimator fails on
    some hazard, None otherwise; 'admitted': the estimators that meet it on every hazard. A hazard in `incomplete`
    (`combine`) admits no estimator."""
    by: dict = {name: {} for name in CANDIDATES}
    for h, mm in means.items():
        for name in CANDIDATES:
            parts = []
            for n in sorted(k for k in (mm.get(name) or {}) if k > 0):
                cov, low = _get(mm, name, n, "coverage"), _get(mm, name, n, "lowest")
                parts.append(None if not (np.isfinite(cov) and np.isfinite(low)) else
                             bool(U.in_band(cov, level, GATE["band"]) and low >= level - GATE["tercile_drop"] - 1e-9))
            by[name][h] = _all(parts)
    states = {name: combine(by[name], hazards, incomplete) for name in CANDIDATES}
    admitted = [name for name in CANDIDATES if states[name] is True]
    passed = True if admitted else False if all(v is False for v in states.values()) else None
    return {"passed": passed, "admitted": admitted, "by_estimator": by, "states": states}


def judge_r2(means: Mapping[str, Mapping], r1: Mapping, hazards: Sequence[str], incomplete: Sequence[str] = ()) -> dict:
    """Gate R2 from {hazard: seed_means} and the result of `judge_r1`. Three parts per estimator and hazard, each
    True / False / None (a number it needs does not exist, e.g. the budget was not run):

        'no wider than without points'   at every n > 0 the half-width is at most 1.05 x that of the map at n = 0
        'sharper than the t interval'    at n = 25 and 50 it is at least 30 % smaller than the t interval's
        'close to the design at n = 400' at n = 400 it is at most 1.15 x the design-based Normal interval's

    'passed': True when an estimator admitted by R1 holds all three on every hazard; False when every admitted
    estimator fails a part, or when R1 failed (no estimator can be judged); None otherwise."""
    g = GATE
    parts: dict = {name: {} for name in CANDIDATES}
    for h, mm in means.items():
        base = _get(mm, MAP, 0, "half_width")
        for name in CANDIDATES:
            hw = lambda n: _get(mm, name, n, "half_width")
            budgets = sorted(k for k in (mm.get(name) or {}) if k > 0)
            parts[name][h] = {
                "no wider than without points": _all([_at_most(hw(n), base, g["no_point_ratio"]) for n in budgets]),
                "sharper than the t interval": _all([_at_most(hw(n), _get(mm, TFLOOR, n, "half_width"),
                                                              1.0 - g["floor_gain"]) for n in g["floor_budgets"]]),
                f"close to the design at n = {g['design_budget']}": _at_most(
                    hw(g["design_budget"]), _get(mm, NORMAL, g["design_budget"], "half_width"), g["design_ratio"])}
    states = {name: combine({h: _all(list(p.values())) for h, p in parts[name].items()}, hazards, incomplete)
              for name in CANDIDATES}
    admitted = list(r1.get("admitted") or [])
    if not admitted:
        passed = False if r1.get("passed") is False else None
    else:
        passed = True if any(states[m] is True for m in admitted) else \
            False if all(states[m] is False for m in admitted) else None
    return {"passed": passed, "parts": parts, "states": states, "holding": [m for m in admitted if states[m] is True]}


def judge_p0(means: Mapping[str, Mapping], contrasts: Mapping[str, Mapping], hazards: Sequence[str],
             level: float, incomplete: Sequence[str] = ()) -> dict:
    """Gate P0 from {hazard: seed_means} and {hazard: {n: IoU contrast network minus shrinkage}}. On a hazard: the
    network's half-width is at least 15 % smaller than shrinkage's at BOTH n = 50 and n = 100, or its pooled event
    IoU is at least 2.0 points higher with the lower end of the interval above 0 at BOTH (the stricter reading of
    the contract's "or": one budget by the half-width and the other by the IoU is not enough); and at n = 25 its
    half-width is at most 5 % larger; and the mean coverage of the network's interval lies within GATE['band'] of
    `level` at n = 25, 50 and 100. A clause whose numbers do not exist is None. 'routes': per hazard the two ways
    of the first clause, each True / False / None."""
    g = GATE
    by, clauses, routes = {}, {}, {}
    both = " and ".join(str(n) for n in g["p0_budgets"])
    for h, mm in means.items():
        own: dict = {}
        sharper, better = [], []
        for n in g["p0_budgets"]:
            sharper.append(_at_most(_get(mm, NET, n, "half_width"), _get(mm, SHR, n, "half_width"), 1.0 - g["p0_gain"]))
            c = (contrasts.get(h) or {}).get(n) or {}
            est, lo = c.get("estimate"), c.get("lo")
            better.append(bool(est >= g["p0_iou"] - 1e-9 and lo > 0) if est is not None and lo is not None
                          and np.isfinite(est) and np.isfinite(lo) else None)
        way = routes[h] = {"half-width": _all(sharper), "IoU": _all(better)}
        own[f"n = {both}"] = True if True in way.values() else None if None in way.values() else False
        own[f"n = {g['p0_small']}"] = _at_most(_get(mm, NET, g["p0_small"], "half_width"),
                                               _get(mm, SHR, g["p0_small"], "half_width"), g["p0_small_ratio"])
        cover = [_get(mm, NET, n, "coverage") for n in g["p0_coverage"]]
        own["coverage"] = _all([bool(U.in_band(c, level, g["band"])) if np.isfinite(c) else None for c in cover])
        clauses[h], by[h] = own, _all(list(own.values()))
    return {"passed": combine(by, hazards, incomplete), "by_hazard": by, "clauses": clauses, "routes": routes}


def summarise_r3(shares: Mapping[str, Mapping[str, Mapping[int, Sequence[float]]]], hazards: Sequence[str],
                 incomplete: Sequence[str] = ()) -> dict:
    """R3 from {hazard: {scope: {n: the share of covered draws of every tested event}}} for one interval: per
    hazard and budget the mean over the scopes of the share of events below GATE['event_share'] and of the quartiles
    of the distribution. 'allowed': whether "approximately valid for most single events" may be written: True when
    that share is at most GATE['event_limit'] at every budget n > 0 on every hazard of `hazards`, False when it is
    exceeded somewhere, None when a hazard or every budget is missing."""
    out: dict = {}
    states: dict = {}
    for h, scopes in shares.items():
        per: dict = {}
        for by_n in scopes.values():
            for n, values in by_n.items():
                v = np.asarray(values, np.float64)
                if v.size:
                    per.setdefault(int(n), []).append([float((v < GATE["event_share"]).mean()),
                                                       *np.quantile(v, [0.1, 0.25, 0.5]), float(v.min()), v.size])
        out[h] = {n: {**dict(zip(("below", "p10", "p25", "median", "min"), np.mean(rows, 0).tolist())),
                      "events": int(rows[0][-1]), "seeds": len(rows)} for n, rows in sorted(per.items())}
        states[h] = _all([bool(x["below"] <= GATE["event_limit"] + 1e-9) for n, x in out[h].items() if n > 0])
    return {"allowed": combine(states, hazards, incomplete), "by_hazard": out, "states": states}


def select(r1: Mapping, means: Mapping[str, Mapping], r2: Mapping | None = None) -> str | None:
    """The label-assisted interval of the study: chosen among the estimators that R1 admits and that hold all three
    parts of R2 on every hazard (`r2['holding']`) when there is one, otherwise (or without `r2`) among those R1
    admits; with two, the one with the smaller mean half-width over n = 25 to 100 (mean over the hazards); None
    when R1 admits none. `selection_basis` names the case."""
    pool = list((r2 or {}).get("holding") or []) or list(r1.get("admitted") or [])
    if len(pool) < 2:
        return pool[0] if pool else None
    width = lambda name: _mean(_mean(_get(mm, name, n, "half_width") for n in GATE["select_budgets"])
                               for mm in means.values())
    return min(pool, key=lambda name: (round(width(name), 9), CANDIDATES.index(name)))


def selection_basis(r1: Mapping, r2: Mapping | None = None) -> str | None:
    """Which case of `select` applied: among the estimators that pass R1 and R2, among those that pass R1 only
    (none of them holds all three parts of R2), or None (R1 admits none)."""
    if (r2 or {}).get("holding"):
        return "chosen among the estimators that pass R1 and all three parts of R2"
    return "chosen among the estimators that pass R1 (none of them holds all three parts of R2)" \
        if r1.get("admitted") else None


# ------------------------------------------------------------------------------------------- one scope
def _scope(r: R12, scope, s: Mapping, level: float, out: Path) -> dict:
    """Every fold of one scope: {'rows', 'bounds', 'components', 'curves', 'info'}."""
    store = E.store_of(r, scope)
    folder = r.stage_dir("tables") / "units" / scope.name
    un = U.Units.open(r, scope, store, folder)
    units_stamp = read_json_or(folder / "stamp.json", None)
    budgets, weights, ns = budgets_of(s), str(s["weights"]), network_settings(s)
    loaded, unlabelled = {}, 0
    for name in progress(store.names(corpus=True), desc=f"assisted ({scope.name}): reading the chip summaries",
                         unit="event", leave=False):
        eu = un.load(name)
        if eu.target().pixels <= 0:
            unlabelled += 1
            continue
        loaded[name] = eu
    corpus = list(loaded)
    positive = [b for b in budgets if b > 0]
    net_seed = r.seed + scope.seed
    rows, bound_rows, comp_rows, curves, folds = [], [], [], {}, []
    for f in range(store.k):                             # first the priors and the networks, then the draws
        train = [n for n in corpus if store.events[n].fold != f]
        tested = [n for n in corpus if store.events[n].fold == f]
        if not tested:
            continue
        U.assert_cross_fitted(store, train, f, tested)
        cal = [loaded[n].training(f) for n in train]
        comp, info = MX.fit_components(cal, float(s["max_chip_var"]), float(s["max_block_var"]))
        prior = prior_of(comp, float(s["sd_floor"]))
        comp_rows.append({"scope": scope.name, "fold": f, "training events": len(train), "tested events": len(tested),
                          "chips": info["chips"], **{f"{k} (raw)": v for k, v in info["raw"].items()},
                          "prior mean": prior.mean, "prior event sd": prior.event_sd, "prior chip sd": prior.chip_sd})
        frames = [frame(rd, loss_factor=int(ns["loss_bin_factor"])) for rd in cal] if positive else []
        # the inner folds depend on the hazard and the outer fold, not on the scope: the seeds of a hazard share them
        inner = M.inner_folds([store.events[n].group for n in train], GATE["inner_folds"], r.seed, scope.hazard,
                              "assisted", f)
        notes = []

        def network(idx: np.ndarray, label: str, f=f, train=train, prior=prior, frames=frames, notes=notes):
            """The network of fold f trained on the training events `idx` (saved and reused under its stamp)."""
            names = [train[i] for i in idx]
            tag = f"{scope.name}_fold{f}" + ("" if label == "all" else f"_{label}")
            fit = lambda: train_network([frames[i] for i in idx], prior, ns, positive, weights, net_seed,
                                        rng_for(r.seed, "assisted", scope.name, "network", f, label),
                                        desc=f"assisted ({scope.name}): set network of fold {f}, {label}")
            stamp = network_stamp(units_stamp, f, names, prior, ns, positive, weights, net_seed, r.seed)
            net, history, reused = fold_network(out, tag, stamp, fit, ns, net_seed)
            curves[f"fold {f}, {label}"] = history
            notes.append(f"{label} ({len(names)} events, {'reused' if reused else 'trained'}): gain "
                         f"{history[-1]['gain']:+.4f}")
            return net

        cal_nets, net, _ = cross_fit(inner, network) if positive else (None, None, {})
        if notes:
            log.info(f"assisted ({scope.name}), fold {f}: set networks, last gain over shrinkage in nats per pixel: "
                     + "; ".join(notes))
        del frames
        folds.append((f, train, tested, prior, net, cal_nets))
    work = len(positive) * sum(len(train) + len(tested) for _, train, tested, _, _, _ in folds)
    with progress(total=work, desc=f"assisted ({scope.name}): draws", unit="event x budget", leave=False) as bar:
        for f, train, tested, prior, net, cal_nets in folds:
            res = fold_study([loaded[n].training(f) for n in train], [loaded[n].target() for n in tested], prior, net,
                             s, level, r.seed, key=(scope.name, f), bar=bar, cal_nets=cal_nets)
            for (name, n), (lo, hi) in res["bounds"].items():
                bound_rows.append({"scope": scope.name, "fold": f, "estimator": name, "n": n,
                                   "calibration events": len(train), "lower": lo, "upper": hi})
            for x in res["rows"]:
                ev = store.events[x["event"]]
                rows.append({"scope": scope.name, "hazard": scope.hazard, "variant": scope.variant, "fold": f,
                             "group": ev.group, "source": ev.source, **x})
    if not rows:
        raise DataProblem(f"{scope.name}: no tested event")
    return {"rows": rows, "bounds": bound_rows, "components": comp_rows, "curves": curves,
            "info": {"events": len({x["event"] for x in rows}), "without_labelled_pixel": unlabelled,
                     "reference_events": len(store.names(corpus=False))}}


# ------------------------------------------------------------------------------------------- the stage
def _pct(x: float) -> str:
    return f"{x:.1%}" if np.isfinite(x) else "n = 0"


def _num(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}" if np.isfinite(x) else "n = 0"


def _figures(out: Path, means: Mapping, contrasts: Mapping, per_event: Mapping, level: float, shown: Sequence[str]) -> None:
    """The continuum (half-width against the points), the coverage against the points, the comparison of gate P0
    and the distribution of gate R3, per hazard."""
    for h, mm in means.items():
        curve = [{"series": name, "n": n, "half_width": v["half_width"], "coverage": v["coverage"]}
                 for name in (DIFF, CHIP, SHR, NET) + COMPARATORS for n, v in (mm.get(name) or {}).items()]
        base = _get(mm, MAP, 0, "half_width")
        PA.curves([x for x in curve if np.isfinite(x["half_width"]) and x["half_width"] > 0], out / f"continuum_{h}",
                  x="n", y="half_width", series="series", logy=True, xlabel="reference points per event",
                  ylabel="median half-width / predicted area",
                  hlines={"map, no point": base} if np.isfinite(base) and base > 0 else None,
                  title=f"Half-width of the {level:.0%} interval: {h}")
        PA.curves(curve, out / f"coverage_{h}", x="n", y="coverage", series="series", ylim=(0, 1.02),
                  xlabel="reference points per event", ylabel="coverage (events and draws)",
                  hlines={"nominal": level}, title=f"Coverage: {h}")
        if shown and per_event.get(h):
            PA.ecdf({f"{name}, n = {n}": v for name in shown for n, v in sorted((per_event[h].get(name) or {}).items())},
                    out / f"event_coverage_{h}", xlabel="share of the draws of an event that are covered",
                    vlines={"": GATE["event_share"]}, title=f"Coverage of single events (primary scope): {h}")
    ratio = [{"series": h, "n": n, "ratio": _get(mm, NET, n, "half_width") / _get(mm, SHR, n, "half_width")}
             for h, mm in means.items() for n in sorted(mm.get(NET) or {})
             if _get(mm, SHR, n, "half_width") > 0 and np.isfinite(_get(mm, NET, n, "half_width"))]
    if ratio:
        PA.curves(ratio, out / "p0_half_width", x="n", y="ratio", series="series", xlabel="reference points per event",
                  ylabel="half-width, network / shrinkage",
                  hlines={"needed at 50 and 100": 1.0 - GATE["p0_gain"], "allowed at 25": GATE["p0_small_ratio"]},
                  title="Gate P0: half-width")
    dots = [{"label": f"n = {n}", "series": h, "value": c["estimate"], "lo": c["lo"], "hi": c["hi"]}
            for h, by_n in contrasts.items() for n, c in by_n.items() if np.isfinite(c["estimate"])]
    if dots:
        PA.dots(dots, out / "p0_iou", label="label", value="value", lo="lo", hi="hi", series="series",
                xlabel="pooled event IoU, network minus shrinkage (points)", vlines={"": 0.0, "needed": GATE["p0_iou"]},
                title="Gate P0: corrected map")


def run(r: R12, out: Path) -> dict:
    """The stage: every scope of every hazard (primary and seeds), the tables and figures, the gates P0, R1, R2, R3."""
    started = time.time()
    s = r.stage_settings("assisted", DEFAULTS)
    level = float(r.setting("units", {}).get("level", 0.9))
    hazards = [sc.name for sc in r.scopes()]
    scopes = [sc for sc in TB.available(r) if sc.variant in ("main", "seed")]
    if not any(sc.name == hazards[0] for sc in scopes):
        raise MissingInput("the stage tables holds no event table of the primary flood scope: run it first")
    done, failed = {}, {}
    for sc in scopes:
        t0 = time.time()
        try:
            done[sc.name] = _scope(r, sc, s, level, out)
        except Exception as exc:  # noqa: BLE001 - a later scope must not cost the results of the others
            if sc.name == hazards[0]:
                raise
            import traceback
            log.error(f"assisted ({sc.name}) failed; the other scopes are kept:\n"
                      + "".join(traceback.format_exception(exc))[-3000:])
            failed[sc.name] = f"{type(exc).__name__}: {exc}"[:300]
            continue
        info = done[sc.name]["info"]
        log.info(f"assisted ({sc.name}): {info['events']} tested events in {time.time() - t0:.0f} s; left out: "
                 f"{info['without_labelled_pixel']} corpus events without a labelled pixel, "
                 f"{info['reference_events']} reference events (they have no fold)")
        if done[sc.name]["curves"]:
            curves = {k: {key: [x[key] for x in v] for key in ("loss", "gain")} for k, v in done[sc.name]["curves"].items()}
            V.model_curves(curves, out / f"training_{sc.name}", keys=("loss", "gain"),
                           labels={"loss": "training loss (nats per pixel)", "gain": "shrinkage loss minus network loss"},
                           xlabel=f"training steps / {int(network_settings(s)['log_every'])}", title=f"Set network: {sc.label}")
    every = lambda key: [x for m in done.values() for x in m[key]]
    rows = every("rows")
    summary = [x for name in done for x in summarise([y for y in rows if y["scope"] == name], r.boot)]
    judged = [h for h in hazards if h in done]
    means = {h: seed_means(summary, h) for h in judged}
    contrasts = {h: iou_contrasts(rows, h, r.boot) for h in judged}

    # ---- gates
    # a hazard with fewer finished scopes than the configuration enables cannot pass a gate (`combine`)
    lacking = {h: [n for n in expected_scopes(r, h) if n not in done] for h in hazards}
    incomplete = [h for h in hazards if lacking[h]]
    r1 = judge_r1(means, level, hazards, incomplete)
    r2 = judge_r2(means, r1, hazards, incomplete)
    p0 = judge_p0(means, contrasts, hazards, level, incomplete)
    chosen, basis = select(r1, means, r2), selection_basis(r1, r2)
    shown = [chosen] if chosen else list(CANDIDATES)
    hazard_of = {sc.name: sc.hazard for sc in scopes}
    shares = {name: {h: {sc: {} for sc in done if hazard_of[sc] == h} for h in judged} for name in shown}
    for x in rows:
        # a seed scope may have finished while the primary scope of its hazard failed: that hazard is not judged
        if x["estimator"] in shown and x["n"] > 0 and x["hazard"] in judged:
            shares[x["estimator"]][x["hazard"]][x["scope"]].setdefault(x["n"], []).append(x["covered"])
    r3 = {name: summarise_r3(shares[name], hazards, incomplete) for name in shown}
    n_min = min(done[h]["info"]["events"] for h in judged)
    g, lo, hi = GATE, level - GATE["band"], level + GATE["band"]
    absent = [h for h in hazards if h not in judged]
    note = f"; not judged on {absent}: a gate needs every hazard of the round" if absent else ""
    partial = {h: v for h, v in lacking.items() if v and h in judged}
    if partial:
        note += "; " + "; ".join(
            f"{h}: " + ", ".join(f"{n} ({'failed: ' + failed[n] if n in failed else 'no event table'})" for n in v)
            + f" did not finish, so its means are over {len(expected_scopes(r, h)) - len(v)} of "
              f"{len(expected_scopes(r, h))} scopes" for h, v in partial.items()) \
            + ": a gate is undetermined on such a hazard unless it fails on the scopes that finished"
    per_n = lambda h, name, key, fmt: ", ".join(f"n = {n}: {fmt(v[key])}" for n, v in (means[h].get(name) or {}).items())
    why = {
        "P0": "; ".join(
            f"{h}: " + ", ".join(
                f"n = {n}: half-width network {_num(_get(means[h], NET, n, 'half_width'))} against shrinkage "
                f"{_num(_get(means[h], SHR, n, 'half_width'))}, IoU network minus shrinkage "
                f"{fmt_ci(contrasts[h].get(n) or {})}, coverage network {_pct(_get(means[h], NET, n, 'coverage'))}"
                for n in sorted({g["p0_small"], *g["p0_budgets"]}))
            + f" ({p0['clauses'][h]}; by the half-width at both: {p0['routes'][h]['half-width']}, by the IoU at "
              f"both: {p0['routes'][h]['IoU']})" for h in judged)
              + f" (needs a half-width at least {g['p0_gain']:.0%} smaller at both n = 50 and n = 100, or an IoU at "
                f"least {g['p0_iou']} points higher with the interval above 0 at both, and at n = 25 a half-width at most "
                f"{g['p0_small_ratio'] - 1:.0%} larger, and a coverage of the network of {lo:.0%} to {hi:.0%} at n = 25, "
                f"50 and 100; the network is calibrated on events it was not trained on)",
        "R1": "; ".join(f"{h}: " + "; ".join(
            f"{name}: coverage {per_n(h, name, 'coverage', _pct)}; lowest tercile {per_n(h, name, 'lowest', _pct)}"
            for name in CANDIDATES) for h in judged)
              + f" (needs at every n > 0 a coverage of {lo:.0%} to {hi:.0%} and at least "
                f"{level - g['tercile_drop']:.0%} in the lowest tercile of the predicted share; meeting it on every "
                f"hazard: {r1['admitted'] or 'none'})",
        "R2": "; ".join(f"{h}: map without points {_num(_get(means[h], MAP, 0, 'half_width'))}; " + "; ".join(
            f"{name}: {per_n(h, name, 'half_width', _num)}" + (f" ({r2['parts'][name][h]})" if name in CANDIDATES else "")
            for name in CANDIDATES + COMPARATORS) for h in judged)
              + f" (median half-widths; an estimator that meets R1 needs all three parts; holding: {r2['holding'] or 'none'})",
        "R3": "; ".join(f"{name}: " + "; ".join(f"{h}: " + ", ".join(
            f"n = {n}: {_pct(x['below'])} of the events below {g['event_share']:.0%} (median event {_pct(x['median'])})"
            for n, x in r3[name]["by_hazard"].get(h, {}).items()) for h in judged)
                        + f": 'approximately valid for most single events' "
                          f"{'may' if r3[name]['allowed'] else 'may not'} be written (at most {g['event_limit']:.0%} of "
                          f"the events below {g['event_share']:.0%} at every n)" for name in shown)}
    by = {"P0": p0, "R1": r1, "R2": r2}
    checks = {k: {"verdict": r.verdict(by[k]["passed"], n_min), "why": why[k] + note, **by[k]} for k in ("P0", "R1", "R2")}
    checks["R3"] = {"verdict": r.reported(), "why": why["R3"] + note, "by_interval": r3,
                    "allowed": {name: v["allowed"] for name, v in r3.items()}}

    # ---- tables and figures
    mean_rows = [{"hazard": h, "estimator": name, "n": n, "seeds": v["seeds"], "events": v["events"],
                  "mean coverage": v["coverage"], "mean median half-width": v["half_width"],
                  **{f"coverage, {t} tercile of the predicted share": c for t, c in zip(IV.TERCILES, v["terciles"])},
                  "events below 75 % of their draws": v["events_below"], "mean IoU": v["iou"]}
                 for h in judged for name in ESTIMATORS + COMPARATORS for n, v in (means[h].get(name) or {}).items()]
    p0_rows = [{"hazard": h, "n": n,
                **{f"half-width, {name}": _get(means[h], name, n, "half_width") for name in (NET, SHR, CHIP)},
                "half-width, network / shrinkage": _get(means[h], NET, n, "half_width") / _get(means[h], SHR, n, "half_width")
                if _get(means[h], SHR, n, "half_width") > 0 else float("nan"),
                **{f"coverage, {name}": _get(means[h], name, n, "coverage") for name in (NET, SHR)},
                "IoU, base map": _get(means[h], MAP, 0, "iou"),
                **{f"IoU, {name}": _get(means[h], name, n, "iou") for name in CORRECTED},
                "IoU, network minus shrinkage": (contrasts[h].get(n) or {}).get("estimate", float("nan")),
                "lo": (contrasts[h].get(n) or {}).get("lo", float("nan")),
                "hi": (contrasts[h].get(n) or {}).get("hi", float("nan"))}
               for h in judged for n in sorted(k for k in (means[h].get(SHR) or {}))]
    r3_rows = [{"hazard": h, "estimator": name, "n": n, **x}
               for name in shown for h in judged for n, x in r3[name]["by_hazard"].get(h, {}).items()]
    per_event = {h: {name: {} for name in shown} for h in judged}
    for x in rows:
        if x["scope"] in judged and x["estimator"] in shown and x["n"] > 0:
            per_event[x["hazard"]][x["estimator"]].setdefault(x["n"], []).append(x["covered"])
    write_csv(out / "events.csv", rows)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "seed_means.csv", mean_rows)
    write_csv(out / "p0.csv", p0_rows)
    write_csv(out / "r3.csv", r3_rows)
    write_csv(out / "bounds.csv", every("bounds"))
    write_csv(out / "components.csv", every("components"))
    write_csv(out / "training.csv", [{"scope": name, "fold": fold, **x} for name, m in done.items()
                                     for fold, hist in m["curves"].items() for x in hist])
    write_json(out / "selection.json", {"selected": chosen, "basis": basis, "admitted": r1["admitted"],
                                        "holding": r2["holding"], "level": level, "gate": GATE, "settings": s})
    short = {"mean coverage": "coverage", "mean median half-width": "half-width",
             f"coverage, {IV.TERCILES[0]} tercile of the predicted share": "lowest tercile",
             "events below 75 % of their draws": "events below 75 %", "mean IoU": "IoU"}
    log_table(f"assisted: means over the training seeds at the nominal level {level:.0%} (half-width relative to the "
              "predicted area + 1 pixel; coverage over events and draws)",
              [{"hazard": x["hazard"], "estimator": x["estimator"], "n": x["n"], "seeds": x["seeds"],
                "events": x["events"], **{v: x[k] for k, v in short.items()}} for x in mean_rows], max_width=32)
    log_table("assisted: gate P0, the set network against shrinkage (means over the training seeds)", p0_rows, max_width=18)
    log_table("assisted: gate R3, the share of covered draws of single events (" + ", ".join(shown) + ")", r3_rows,
              max_width=24)
    _figures(out, means, contrasts, per_event, level, shown)
    log_table("assisted: gates", [{"gate": k, "verdict": v["verdict"], "why": v["why"]} for k, v in checks.items()],
              max_width=200)
    words = ", ".join(f"{k} {v['verdict']}" for k, v in checks.items())
    named = f"label-assisted interval of the study: {chosen} calibrated across events ({basis})" if chosen else \
        "no label-assisted interval is named: no estimator meets R1 on every hazard"
    seconds = time.time() - started
    log.info(f"assisted: {len(done)} scopes in {seconds:.0f} s")
    return {"verdict": checks["R1"]["verdict"], "why": f"{words}; {named}", "checks": checks, "level": level,
            "selected": chosen, "selection_basis": basis, "incomplete": partial, "means": means,
            "contrasts": contrasts, "scopes": sorted(done), "failed": failed,
            "not_ready": absent, "seconds": seconds,
            "stamp": str([(h, name, n, round(v["coverage"], 4), round(v["half_width"], 4)) for h in judged
                          for name in (MAP, DIFF, SHR, NET) for n, v in (means[h].get(name) or {}).items()]) + str(chosen)}
