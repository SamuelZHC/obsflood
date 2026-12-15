"""Decisions on water logits: thresholds tuned for IoU, the expected-IoU cut, temperature and prior-shift calibration.

Conventions: `z` is a water logit, `p = sigmoid(z)`, `y` is 0/1 (callers drop ignored pixels first). A decision is
`z >= t`. IoU is tp / (tp + fp + fn) as a fraction; NaN when there is neither water nor a prediction of water.

Why an expected-IoU cut: for calibrated probabilities the threshold that maximises IoU lies below 0.5 (it equals
IoU* / (1 + IoU*)), so a model cut at 0.5 is handicapped against any rule tuned for IoU. Every probabilistic method of the round can be cut
by `expected_iou_cut`, which needs no label.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

EPS = 1e-12


def sigmoid(z):
    z = np.asarray(z, np.float64)
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-9, 1 - 1e-9)
    return np.log(p) - np.log1p(-p)


def iou_counts(pred, y) -> tuple[int, int, int]:
    pred = np.asarray(pred, bool).ravel()
    y = np.asarray(y).ravel() > 0
    tp = int(np.count_nonzero(pred & y))
    return tp, int(np.count_nonzero(pred & ~y)), int(np.count_nonzero(~pred & y))


def iou_of(tp: float, fp: float, fn: float) -> float:
    d = tp + fp + fn
    return float(tp / d) if d > 0 else float("nan")


def iou_at(z, y, t: float) -> float:
    return iou_of(*iou_counts(np.asarray(z) >= t, y))


def best_iou_cut(z, y) -> tuple[float, float]:
    """(threshold, IoU) of the cut `z >= t` with the highest IoU (exact, over every distinct value of z).

    The threshold returned is the midpoint between the chosen value and the next lower one, so that it transfers to
    other pixels without sitting on an observed value. Without water in `y` the best cut predicts nothing: (+inf, nan).
    """
    z = np.asarray(z, np.float64).ravel()
    y = (np.asarray(y).ravel() > 0)
    if z.size == 0 or not y.any():
        return float("inf"), float("nan")
    order = np.argsort(-z, kind="stable")
    zs, ys = z[order], y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(~ys)
    last = np.r_[zs[1:] != zs[:-1], True]
    score = np.where(last, tp / (ys.sum() + fp), -1.0)
    i = int(np.argmax(score))
    t = zs[i] if i + 1 >= zs.size else 0.5 * (zs[i] + zs[i + 1])
    return float(t), float(score[i])


class EventCounts:
    """Sorted water and dry logits of an event, for fast tp / fp at any threshold."""

    def __init__(self, z, y):
        z = np.asarray(z).ravel()
        y = np.asarray(y).ravel() > 0
        self.pos = np.sort(z[y])
        self.neg = np.sort(z[~y])

    def counts(self, t):
        t = np.atleast_1d(np.asarray(t, np.float64))
        tp = self.pos.size - np.searchsorted(self.pos, t, side="left")
        fp = self.neg.size - np.searchsorted(self.neg, t, side="left")
        return tp, fp, self.pos.size - tp

    def iou(self, t):
        tp, fp, fn = self.counts(t)
        d = tp + fp + fn
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(d > 0, tp / np.maximum(d, 1), np.nan)


def mean_event_iou_cut(events: Sequence[EventCounts], grid: np.ndarray | None = None) -> tuple[float, float]:
    """(threshold, mean event IoU) of the single cut that maximises the unweighted mean of the events' IoU.

    Events without water are skipped. The grid defaults to 401 quantiles of the pooled logits, clipped to [-12, 12].
    """
    events = [e for e in events if e.pos.size]
    if not events:
        return 0.0, float("nan")
    if grid is None:
        pooled = np.concatenate([np.quantile(np.r_[e.pos, e.neg], np.linspace(0, 1, 101)) for e in events])
        grid = np.unique(np.clip(np.quantile(pooled, np.linspace(0, 1, 401)), -12.0, 12.0))
    table = np.stack([e.iou(grid) for e in events])
    mean = np.nanmean(table, axis=0)
    i = int(np.argmax(mean))
    return float(grid[i]), float(mean[i])


def expected_iou_cut(p, *, max_pixels: int = 2_000_000, rng: np.random.Generator | None = None
                     ) -> tuple[float, float]:
    """(probability threshold, expected IoU) maximising E[tp] / (E[positives] + E[fp]) under the probabilities `p`.

    Sorting `p` in descending order, a cut after the k-th pixel has E[tp] = sum of the k largest p and
    E[fp] = k - E[tp]; E[positives] = sum of all p. The decision is `p >= threshold`. With no mass (sum p = 0) the cut
    predicts nothing: (1.0, nan).
    """
    p = np.asarray(p, np.float64).ravel()
    if p.size > max_pixels:
        rng = rng or np.random.default_rng(0)
        p = p[rng.choice(p.size, max_pixels, replace=False)]
    total = float(p.sum())
    if p.size == 0 or total <= EPS:
        return 1.0, float("nan")
    ps = np.sort(p)[::-1]
    etp = np.cumsum(ps)
    k = np.arange(1, ps.size + 1)
    score = etp / (total + (k - etp))
    last = np.r_[ps[1:] != ps[:-1], True]
    score = np.where(last, score, -1.0)
    i = int(np.argmax(score))
    t = ps[i] if i + 1 >= ps.size else 0.5 * (ps[i] + ps[i + 1])
    return float(t), float(score[i])


def fit_temperature(z, y, *, lo: float = 0.05, hi: float = 20.0, iters: int = 60) -> float:
    """T > 0 minimising the negative log-likelihood of sigmoid(z / T) (golden-section search on log T)."""
    z = np.asarray(z, np.float64).ravel()
    y = (np.asarray(y).ravel() > 0).astype(np.float64)
    if z.size == 0:
        return 1.0

    def nll(log_t: float) -> float:
        s = z / np.exp(log_t)
        return float(np.mean(np.logaddexp(0.0, s) - y * s))
    a, b = np.log(lo), np.log(hi)
    g = (np.sqrt(5.0) - 1.0) / 2.0
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = nll(c), nll(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = nll(d)
    return float(np.exp(0.5 * (a + b)))


def prior_shift(p, prior_train: float, *, iters: int = 100, tol: float = 1e-6) -> tuple[np.ndarray, float]:
    """(adjusted probabilities, estimated prior) by the EM re-estimation of the class prior of an unlabelled set.

    `p` are probabilities calibrated for the training prior `prior_train`. Each step rescales the odds by the ratio of
    the new to the old prior odds and sets the new prior to the mean adjusted probability.
    """
    p = np.clip(np.asarray(p, np.float64).ravel(), 1e-9, 1 - 1e-9)
    pt = float(np.clip(prior_train, 1e-6, 1 - 1e-6))
    pi = pt
    q = p
    for _ in range(iters):
        ratio = (pi / pt) / ((1 - pi) / (1 - pt))
        q = ratio * p / (ratio * p + (1 - p))
        new = float(np.clip(q.mean(), 1e-6, 1 - 1e-6))
        if abs(new - pi) < tol:
            pi = new
            break
        pi = new
    return q, pi


def calibration_error(p, y, bins: int = 15) -> float:
    """Expected calibration error of probabilities `p` against 0/1 labels (equal-width bins)."""
    p = np.asarray(p, np.float64).ravel()
    y = (np.asarray(y).ravel() > 0).astype(np.float64)
    if p.size == 0:
        return float("nan")
    idx = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(idx, minlength=bins).astype(np.float64)
    conf = np.bincount(idx, weights=p, minlength=bins)
    acc = np.bincount(idx, weights=y, minlength=bins)
    keep = n > 0
    return float(np.sum(np.abs(acc[keep] - conf[keep])) / p.size)
