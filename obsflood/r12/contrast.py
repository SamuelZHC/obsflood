"""Paired contrasts between methods over events: event-bootstrap intervals, Holm correction, recovery of the room."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


def bootstrap_mean(values: Mapping[str, float], *, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    """Mean over events with a percentile event-bootstrap interval and a two-sided bootstrap p-value against zero."""
    units = sorted(k for k, v in values.items() if v is not None and np.isfinite(v))
    x = np.array([float(values[k]) for k in units])
    if x.size == 0:
        return {"estimate": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0, "p": float("nan")}
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(int(n_boot), x.size))].mean(1)
    a = (1.0 - level) / 2.0
    p = 2.0 * min(float(np.mean(means <= 0.0)), float(np.mean(means >= 0.0)))
    return {"estimate": float(x.mean()), "lo": float(np.quantile(means, a)), "hi": float(np.quantile(means, 1 - a)),
            "n": int(x.size), "p": float(min(1.0, max(p, 1.0 / n_boot)))}


def paired(a: Mapping[str, float], b: Mapping[str, float], **kw) -> dict:
    """a minus b over the events both have (per-event values already averaged over draws)."""
    common = [k for k in a if k in b and np.isfinite(a[k]) and np.isfinite(b[k])]
    out = bootstrap_mean({k: a[k] - b[k] for k in common}, **kw)
    out["mean_a"] = float(np.mean([a[k] for k in common])) if common else float("nan")
    out["mean_b"] = float(np.mean([b[k] for k in common])) if common else float("nan")
    return out


def excludes_zero(c: Mapping) -> bool:
    return bool(np.isfinite(c.get("lo", np.nan)) and np.isfinite(c.get("hi", np.nan)) and (c["lo"] > 0 or c["hi"] < 0))


def holm(pvalues: Mapping[str, float], alpha: float = 0.05) -> dict:
    """Holm step-down: {name: {"p", "adjusted", "reject"}}; NaN p-values are never rejected."""
    names = [k for k, v in pvalues.items() if np.isfinite(v)]
    order = sorted(names, key=lambda k: pvalues[k])
    out, running, m = {}, 0.0, len(order)
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * float(pvalues[k])))
        out[k] = {"p": float(pvalues[k]), "adjusted": running, "reject": bool(running <= alpha)}
    for k in pvalues:
        out.setdefault(k, {"p": float("nan"), "adjusted": float("nan"), "reject": False})
    return out


def recovery(value: Mapping[str, float], floor: Mapping[str, float], ceiling: Mapping[str, float], **kw) -> dict:
    """Ratio of sums sum(value - floor) / sum(ceiling - floor) over events, with an event-bootstrap interval."""
    units = sorted(k for k in value if k in floor and k in ceiling
                   and all(np.isfinite(d[k]) for d in (value, floor, ceiling)))
    if not units:
        return {"estimate": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    num = np.array([value[k] - floor[k] for k in units])
    den = np.array([ceiling[k] - floor[k] for k in units])
    rng = np.random.default_rng(kw.get("seed", 0))
    idx = rng.integers(0, len(units), size=(int(kw.get("n_boot", 2000)), len(units)))
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = num[idx].sum(1) / den[idx].sum(1)
        est = num.sum() / den.sum() if den.sum() != 0 else float("nan")
    boots = boots[np.isfinite(boots)]
    lo, hi = (np.quantile(boots, [0.025, 0.975]) if boots.size else (np.nan, np.nan))
    return {"estimate": float(est), "lo": float(lo), "hi": float(hi), "n": len(units)}


def budget_reaching(curve: Mapping[int, float], target: float) -> float:
    """The smallest budget K at which the curve {K: share of the room} reaches `target` (log-linear interpolation
    between budgets); inf when it never does."""
    ks = sorted(curve)
    prev_k, prev_v = None, None
    for k in ks:
        v = curve[k]
        if not np.isfinite(v):
            continue
        if v >= target:
            if prev_k is None or prev_v is None or v == prev_v:
                return float(k)
            a, b = np.log1p(prev_k), np.log1p(k)
            return float(np.expm1(a + (target - prev_v) / (v - prev_v) * (b - a)))
        prev_k, prev_v = k, v
    return float("inf")


def mean_by_event(rows: Sequence[Mapping], value: str = "iou", key: str = "event") -> dict:
    """{event: mean of `value` over the rows of that event} (draws averaged)."""
    acc: dict = {}
    for r in rows:
        v = r.get(value)
        if v is None or not np.isfinite(v):
            continue
        acc.setdefault(str(r[key]), []).append(float(v))
    return {k: float(np.mean(v)) for k, v in acc.items()}
