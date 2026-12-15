"""The interval methods of round 12 (docs/dev/R12_SPEC.md section 5): pure functions on arrays, no file is read.

Setting. For an outer fold f the *calibration events* are the corpus events of the other folds read as training
events of f (inner views, the cut and the temperature of f) and the *tested events* are the events of f read through
their outer views. For an event: N scored pixels, P predicted hazard pixels (sum of the calibrated probabilities),
A hazard pixels in its labels, x label-free descriptors.

Score. s = log(A + c) - log(P + c) with the start c = max(1, kappa N): one pixel for kappa = 0 (the score of round
11), a share of the scored area otherwise, so that events with little hazard are judged by an absolute error and
events with much hazard by a relative one. kappa is chosen on the calibration events only (`choose_start`).

One engine. Every event-level method is the same construction, cross-validation+ (Barber et al. 2021) on signed
scores: the calibration events are split into J inner folds of whole linked groups; a location m and a scale sigma
are fitted on J - 1 of them and give the standardised residual e_i = (s_i - m_{-j(i)}(x_i)) / sigma_{-j(i)}(x_i) of
every left-out event; for a tested event with descriptors x the candidate scores are
v_i = m_{-j(i)}(x) + sigma_{-j(i)}(x) e_i and the bounds are the floor((n + 1) (1 - level) / 2)-th and the
ceil((n + 1) (1 + level) / 2)-th smallest v_i. With m = 0 and sigma = 1 (no model) v_i = s_i and this is exactly
split-conformal calibration with two tails. With a fitted model each tail keeps the jackknife+ guarantee (at least
1 - 2 x its nominal miss rate under exchangeability of the events); the measured coverage on the held-out fold is
what the gates read.

    two-sided                     no model
    by predicted share            no model, calibrated within the tercile of the predicted hazard share (Mondrian);
                                  a group with too few calibration events for the level falls back to all of them
    location                      m: ridge regression of the score on the descriptors
    location and scale            m as above; log sigma: ridge regression of log |residual| on the descriptors
    quantile regression           conformalised quantile regression (Romano et al. 2019) in its CV+ form: the bounds
                                  are the quantiles of q_lo,-j(i)(x) - E_i and q_hi,-j(i)(x) + E_i with
                                  E_i = max(q_lo(x_i) - s_i, s_i - q_hi(x_i)); linear or gradient boosting

Baselines that do not use the event as the unit are in `pixel_baselines` and `chip_conformal`.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy import stats as st

EPS = 1.0
KAPPAS = (0.0, 1e-5, 1e-4, 1e-3, 1e-2)
# descriptor -> group (the ablations of the stage `intervals` drop or keep whole groups)
# The spread over the cross-fitted views of an event is not a descriptor: for a calibration event those views include
# models trained on the tested fold, which the cross-fitting rule forbids. It stays a baseline (the view ensemble).
FEATURES = {"log_share": "area", "log_pixels": "area", "log_chips": "area",
            "ambiguity": "pixel uncertainty", "soft_hard": "pixel uncertainty", "margin": "pixel uncertainty",
            "patchiness": "spatial"}
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)


# ------------------------------------------------------------------------------------------- scores and intervals
def start(pixels, kappa: float) -> np.ndarray:
    return np.maximum(EPS, float(kappa) * np.asarray(pixels, np.float64))


def score(true, pred, c) -> np.ndarray:
    return np.log(np.asarray(true, np.float64) + c) - np.log(np.asarray(pred, np.float64) + c)


def to_area(pred, c, lower, upper, total) -> tuple[np.ndarray, np.ndarray]:
    """The area interval of score bounds: [(P + c) exp(lower) - c, (P + c) exp(upper) - c] clipped to [0, N]."""
    pred, c, total = (np.asarray(v, np.float64) for v in (pred, c, total))
    with np.errstate(over="ignore", invalid="ignore"):
        lo = (pred + c) * np.exp(np.asarray(lower, np.float64)) - c
        hi = (pred + c) * np.exp(np.asarray(upper, np.float64)) - c
    return np.clip(np.nan_to_num(lo, neginf=0.0), 0.0, total), np.clip(np.nan_to_num(hi, posinf=np.inf), 0.0, total)


def tail_ranks(n: int, level: float) -> tuple[int, int]:
    """1-based ranks of the two conformal quantiles among n scores (0 / n + 1: the bound is infinite)."""
    return (math.floor((n + 1) * (1.0 - level) / 2.0 + 1e-12), math.ceil((n + 1) * (1.0 + level) / 2.0 - 1e-12))


def tails(values: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """(lower, upper) conformal quantiles along the last axis of `values` (n candidates per row)."""
    v = np.sort(np.asarray(values, np.float64), axis=-1)
    n = v.shape[-1]
    lo, hi = tail_ranks(n, level)
    lower = v[..., lo - 1] if lo >= 1 else np.full(v.shape[:-1], -np.inf)
    upper = v[..., hi - 1] if hi <= n else np.full(v.shape[:-1], np.inf)
    return lower, upper


def inner_folds(groups: Sequence[str], j: int, *key) -> np.ndarray:
    """(n,) inner fold of every calibration event: whole linked groups, ordered by a seeded hash, dealt in turn."""
    labels = sorted(set(groups), key=lambda g: hashlib.sha256("|".join([str(k) for k in key] + [str(g)]).encode()).hexdigest())
    j = max(2, min(int(j), len(labels)))
    of = {g: i % j for i, g in enumerate(labels)}
    return np.array([of[g] for g in groups], np.int64)


# ------------------------------------------------------------------------------------------- descriptors
def descriptors(pred, spq, hard, margin, chip_sd, chips, pixels, c) -> dict:
    """{name: (n,) array} of the label-free descriptors of FEATURES."""
    pred, pixels = np.asarray(pred, np.float64), np.maximum(np.asarray(pixels, np.float64), 1.0)
    return {"log_share": np.log((pred + c) / pixels), "log_pixels": np.log(pixels),
            "log_chips": np.log(np.maximum(np.asarray(chips, np.float64), 1.0)),
            "ambiguity": np.log((np.asarray(spq, np.float64) + EPS) / (pred + EPS)),
            "soft_hard": np.log((pred + EPS) / (np.asarray(hard, np.float64) + EPS)),
            "margin": np.asarray(margin, np.float64) / pixels,
            "patchiness": np.asarray(chip_sd, np.float64)}


def matrix(desc: Mapping[str, np.ndarray], names: Sequence[str]) -> np.ndarray:
    return np.column_stack([np.asarray(desc[n], np.float64) for n in names]) if names else np.zeros((len(next(iter(desc.values()))), 0))


# ------------------------------------------------------------------------------------------- models
class Ridge:
    """Ridge regression on standardised columns; the penalty is chosen by leave-one-out error among RIDGE_ALPHAS
    (closed form). With no column, or fewer than three rows, it predicts the mean. A prediction never extrapolates:
    every column is clipped to the range it had on the fitting rows, so a descriptor that hardly varied there cannot
    move a prediction far when it shifts a little elsewhere."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        self.mean = float(y.mean()) if y.size else 0.0
        self.mu = x.mean(0) if x.size else np.zeros(x.shape[1])
        sd = x.std(0) if x.size else np.ones(x.shape[1])
        self.keep = sd > 1e-9
        self.lo = x.min(0) if x.size else np.zeros(x.shape[1])
        self.hi = x.max(0) if x.size else np.zeros(x.shape[1])
        self.sd = np.where(self.keep, sd, 1.0)
        self.coef = np.zeros(x.shape[1])
        self.alpha = float("nan")
        if x.shape[1] == 0 or len(y) < 3 or not self.keep.any():
            return
        z = ((x - self.mu) / self.sd)[:, self.keep]
        u, s, vt = np.linalg.svd(z, full_matrices=False)
        r = y - self.mean
        best = None
        for alpha in RIDGE_ALPHAS:
            shrink = s * s / (s * s + alpha)
            fitted = u @ (shrink * (u.T @ r))
            lever = np.clip((u * u) @ shrink + 1.0 / len(y), 0.0, 1.0 - 1e-6)
            loo = float(np.mean(((r - fitted) / (1.0 - lever)) ** 2))
            if best is None or loo < best[0]:
                best = (loo, alpha, vt.T @ ((s / (s * s + alpha)) * (u.T @ r)))
        self.alpha = best[1]
        self.coef[self.keep] = best[2]

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.clip(np.asarray(x, np.float64), self.lo, self.hi)
        return self.mean + ((x - self.mu) / self.sd) @ self.coef


@dataclass
class LocationScale:
    """m(x) and sigma(x) of the signed score; `scale=False` keeps sigma = 1, `location=False` keeps m = 0."""
    m: Ridge | None
    log_sigma: Ridge | None
    bounds: tuple = (0.0, np.inf)

    @classmethod
    def fit(cls, x: np.ndarray, s: np.ndarray, *, location: bool = True, scale: bool = True) -> "LocationScale":
        m = Ridge(x, s) if location else None
        res = s - (m.predict(x) if m is not None else 0.0)
        if not scale:
            return cls(m, None)
        floor = 0.05 * float(np.median(np.abs(res))) + 1e-6
        ls = Ridge(x, np.log(np.abs(res) + floor))
        fitted = np.exp(ls.predict(x))
        return cls(m, ls, (float(np.quantile(fitted, 0.05)), float(np.quantile(fitted, 0.95))))

    def location(self, x: np.ndarray) -> np.ndarray:
        return self.m.predict(x) if self.m is not None else np.zeros(len(x))

    def sigma(self, x: np.ndarray) -> np.ndarray:
        if self.log_sigma is None:
            return np.ones(len(x))
        return np.clip(np.exp(self.log_sigma.predict(x)), *self.bounds)       # no extrapolated scale


def cv_plus(x_cal: np.ndarray, s_cal: np.ndarray, fold: np.ndarray, x_test: np.ndarray, level: float, *,
            location: bool = True, scale: bool = True) -> tuple[np.ndarray, np.ndarray, list]:
    """(lower, upper) bounds on the score of every tested event by cross-validation+ with a location-scale model
    fitted on the calibration events; the third value holds the fitted models (one per inner fold)."""
    cand = np.zeros((len(x_test), len(s_cal)))
    models = []
    for j in np.unique(fold):
        out = fold == j
        model = LocationScale.fit(x_cal[~out], s_cal[~out], location=location, scale=scale)
        models.append(model)
        e = (s_cal[out] - model.location(x_cal[out])) / model.sigma(x_cal[out])
        cand[:, out] = model.location(x_test)[:, None] + model.sigma(x_test)[:, None] * e[None, :]
    lower, upper = tails(cand, level)
    return lower, upper, models


def two_sided(s_cal: np.ndarray, n_test: int, level: float) -> tuple[np.ndarray, np.ndarray]:
    lower, upper = tails(np.asarray(s_cal, np.float64)[None, :], level)
    return np.repeat(lower, n_test), np.repeat(upper, n_test)


def symmetric(s_cal: np.ndarray, n_test: int, level: float) -> tuple[np.ndarray, np.ndarray]:
    """The interval of round 11: the ceil((n + 1) level)-th smallest |score| on both sides."""
    a = np.sort(np.abs(np.asarray(s_cal, np.float64)))
    rank = math.ceil((a.size + 1) * float(level) - 1e-12)
    q = float(a[rank - 1]) if 1 <= rank <= a.size else float("inf")
    return np.full(n_test, -q), np.full(n_test, q)


def mondrian(s_cal: np.ndarray, key_cal: np.ndarray, key_test: np.ndarray, level: float, parts: int = 3
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-sided bounds calibrated within the `parts` quantile groups of a label-free key (cut points from the
    calibration events). A group whose calibration events are too few for a finite bound at the level uses all
    calibration events. Returns (lower, upper, group of every tested event)."""
    cuts = np.quantile(key_cal, np.arange(1, parts) / parts) if len(key_cal) else np.zeros(parts - 1)
    g_cal, g_test = np.searchsorted(cuts, key_cal, side="right"), np.searchsorted(cuts, key_test, side="right")
    lower, upper = np.zeros(len(key_test)), np.zeros(len(key_test))
    for g in range(parts):
        own = s_cal[g_cal == g]
        lo_rank, hi_rank = tail_ranks(own.size, level)
        use = own if (lo_rank >= 1 and hi_rank <= own.size) else s_cal
        lo, hi = tails(use[None, :], level)
        lower[g_test == g], upper[g_test == g] = lo[0], hi[0]
    return lower, upper, g_test


def quantile_cv_plus(x_cal: np.ndarray, s_cal: np.ndarray, fold: np.ndarray, x_test: np.ndarray, level: float,
                     kind: str, boosting: Mapping, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Conformalised quantile regression in its CV+ form (module docstring)."""
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import QuantileRegressor
    lo_c, hi_c = np.zeros((len(x_test), len(s_cal))), np.zeros((len(x_test), len(s_cal)))
    mu, sd = x_cal.mean(0), np.where(x_cal.std(0) > 1e-9, x_cal.std(0), 1.0)
    zc, zt = (x_cal - mu) / sd, (x_test - mu) / sd
    for j in np.unique(fold):
        out = fold == j
        fitted = []
        for q in ((1.0 - level) / 2.0, (1.0 + level) / 2.0):
            model = (QuantileRegressor(quantile=q, alpha=0.0, solver="highs") if kind == "linear" else
                     GradientBoostingRegressor(loss="quantile", alpha=q, random_state=int(seed), **dict(boosting)))
            fitted.append(model.fit(zc[~out], s_cal[~out]))
        band = lambda z: (np.minimum(fitted[0].predict(z), fitted[1].predict(z)),
                          np.maximum(fitted[0].predict(z), fitted[1].predict(z)))
        a, b = band(zc[out])
        e = np.maximum(a - s_cal[out], s_cal[out] - b)
        ta, tb = band(zt)
        lo_c[:, out], hi_c[:, out] = ta[:, None] - e[None, :], tb[:, None] + e[None, :]
    n = len(s_cal)
    lo_rank, hi_rank = math.floor((n + 1) * (1.0 - level) + 1e-12), math.ceil((n + 1) * level - 1e-12)
    lo_s, hi_s = np.sort(lo_c, axis=1), np.sort(hi_c, axis=1)
    lower = lo_s[:, lo_rank - 1] if lo_rank >= 1 else np.full(len(x_test), -np.inf)
    upper = hi_s[:, hi_rank - 1] if hi_rank <= n else np.full(len(x_test), np.inf)
    return lower, upper


def choose_start(true: np.ndarray, pred: np.ndarray, pixels: np.ndarray, fold: np.ndarray, level: float,
                 kappas: Sequence[float] = KAPPAS) -> tuple[float, dict]:
    """The start share kappa with the smallest median relative width of the two-sided interval over the calibration
    events, each interval calibrated on the other inner folds (so no event sets its own width). Ties go to the
    smaller kappa. Returns (kappa, {kappa: median width})."""
    widths = {}
    for kappa in kappas:
        c = start(pixels, kappa)
        s = score(true, pred, c)
        w = np.full(len(s), np.nan)
        for j in np.unique(fold):
            out = fold == j
            if (~out).sum() < 2:
                continue
            lo, hi = two_sided(s[~out], int(out.sum()), level)
            a, b = to_area(pred[out], c[out], lo, hi, pixels[out])
            w[out] = (b - a) / (pred[out] + EPS)
        widths[float(kappa)] = float(np.nanmedian(w)) if np.isfinite(w).any() else float("inf")
    best = min(widths, key=lambda k: (round(widths[k], 9), k))
    return best, widths


# ------------------------------------------------------------------------------------------- other units
def bernoulli(pred: np.ndarray, spq: np.ndarray, total: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Independent pixels: P -+ z sqrt(sum p (1 - p))."""
    half = float(st.norm.ppf(0.5 + level / 2.0)) * np.sqrt(np.maximum(spq, 0.0))
    return np.maximum(pred - half, 0.0), np.minimum(pred + half, total)


def member_interval(members: np.ndarray, total: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """mean -+ t sd sqrt(1 + 1 / V) over the V member areas of every event (rows); nan with fewer than two finite
    members."""
    m = np.asarray(members, np.float64)
    m = np.where(np.isfinite(m), m, np.nan)
    v = np.isfinite(m).sum(1)
    lo, hi = np.full(len(m), np.nan), np.full(len(m), np.nan)
    ok = v >= 2
    if ok.any():
        mean, sd = np.nanmean(m[ok], axis=1), np.nanstd(m[ok], axis=1, ddof=1)
        half = st.t.ppf(0.5 + level / 2.0, v[ok] - 1) * sd * np.sqrt(1.0 + 1.0 / v[ok])
        lo[ok], hi[ok] = np.maximum(mean - half, 0.0), np.minimum(mean + half, np.asarray(total, np.float64)[ok])
    return lo, hi


def chip_conformal(cal_true: np.ndarray, cal_pred: np.ndarray, test_pred: np.ndarray, test_ptr: np.ndarray,
                   level: float) -> tuple[np.ndarray, np.ndarray]:
    """The chip as the unit: two-sided conformal bounds on the chip score log((a + 1) / (p + 1)) from the chips of
    the calibration events, applied to every chip of a tested event; the event interval is the sum of its chip
    intervals. (Chips of one event are not exchangeable with chips of another, and summing chip intervals is not a
    calibrated operation: this is the baseline that asks whether a smaller unit is enough.)"""
    s = score(cal_true, cal_pred, EPS)
    lo_q, hi_q = tails(s[None, :], level)
    with np.errstate(over="ignore"):
        lo_c = np.maximum((test_pred + EPS) * np.exp(lo_q[0]) - EPS, 0.0)
        hi_c = (test_pred + EPS) * np.exp(hi_q[0]) - EPS
    lo = np.array([lo_c[a:b].sum() for a, b in zip(test_ptr[:-1], test_ptr[1:])])
    hi = np.array([hi_c[a:b].sum() for a, b in zip(test_ptr[:-1], test_ptr[1:])])
    return lo, hi


# ------------------------------------------------------------------------------------------- summaries
def wilson(k: float, n: float, conf: float = 0.95) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    z = float(st.norm.ppf(0.5 + conf / 2.0))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarise(covered, width, unbounded=None) -> dict:
    """{'events', 'coverage', 'lo', 'hi', 'width', 'no_interval', 'unbounded'}: coverage with its Wilson 95 %
    interval and the median relative width over the rows that have an interval; `no_interval` counts the rows
    without one (a member interval with fewer than two members), `unbounded` the rows whose score bound was infinite
    on a side (too few calibration events for the level: the interval then reaches 0 or the scored area and covers
    by construction)."""
    c, w = np.asarray(covered, bool), np.asarray(width, np.float64)
    ok = np.isfinite(w)
    n = int(ok.sum())
    lo, hi = wilson(int(c[ok].sum()), n)
    return {"events": n, "coverage": float(c[ok].mean()) if n else float("nan"), "lo": lo, "hi": hi,
            "width": float(np.median(w[ok])) if n else float("nan"), "no_interval": int((~ok).sum()),
            "unbounded": int(np.asarray(unbounded, bool).sum()) if unbounded is not None else 0}
