"""Figures of round 12: one style, vector and raster output, no figure without the numbers it shows.

Every function takes plain numbers and writes `<stem>.png` (300 dpi) and `<stem>.pdf`; it returns the two paths. The
palette is colour-blind safe (Okabe-Ito); intervals are drawn as bands or bars and are always the 95 % event-bootstrap
intervals of the tables. Matplotlib is imported inside the functions with the non-interactive backend, so importing
this module never needs a display.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2, "lines.markersize": 3.5,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.grid": True, "grid.linewidth": 0.3, "grid.alpha": 0.5, "legend.frameon": False})
    return plt


def save(fig, stem: str | Path) -> list:
    """Write <stem>.png and <stem>.pdf, close the figure, return the paths."""
    plt = _plt()
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(ext))
        out.append(str(stem.with_suffix(ext)))
    plt.close(fig)
    return out


def whiskers(estimate, lo, hi) -> np.ndarray:
    """(2, n) non-negative lower and upper whisker lengths of intervals [lo, hi] around estimates. A bootstrap
    interval need not contain its estimate (a ratio, a skewed statistic); the whisker on that side is then zero, and
    a missing bound draws no whisker."""
    e, lo, hi = (np.atleast_1d(np.asarray(v, float)) for v in (estimate, lo, hi))
    return np.nan_to_num(np.maximum(np.stack([e - lo, hi - e]), 0.0), nan=0.0)


def _budget_axis(ax, budgets: Sequence[float]):
    ax.set_xscale("symlog", linthresh=5, linscale=0.5)
    ax.set_xticks(list(budgets))
    ax.set_xticklabels([f"{int(b):,}" for b in budgets], rotation=45, ha="right")
    ax.set_xlabel("labelled points in the target event (K)")


def budget_curves(curves: Mapping[str, Mapping[int, Mapping[str, float]]], stem, *, ylabel: str = "mean event IoU (%)",
                  title: str = "", reference: Mapping[str, float] | None = None) -> list:
    """curves: {method: {K: {"estimate", "lo", "hi"}}}; reference: {label: level} drawn as horizontal lines."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    budgets = sorted({k for c in curves.values() for k in c})
    for i, (name, c) in enumerate(curves.items()):
        ks = [k for k in budgets if k in c and np.isfinite(c[k]["estimate"])]
        if not ks:
            continue
        est = np.array([c[k]["estimate"] for k in ks])
        col = PALETTE[i % len(PALETTE)]
        ax.plot(ks, est, color=col, marker=MARKERS[i % len(MARKERS)], label=name)
        if all("lo" in c[k] for k in ks):
            ax.fill_between(ks, [c[k]["lo"] for k in ks], [c[k]["hi"] for k in ks], color=col, alpha=0.15, lw=0)
    for j, (label, level) in enumerate((reference or {}).items()):
        ax.axhline(level, color="0.35", lw=0.8, ls=("--", ":", "-.")[j % 3], label=label)
    _budget_axis(ax, budgets)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend(loc="best", ncol=1)
    return save(fig, stem)


def paired_forest(contrasts: Mapping[str, Mapping[str, float]], stem, *, xlabel: str = "paired difference (IoU points)",
                  threshold: float | None = None, title: str = "") -> list:
    """Forest plot of paired differences {label: {"estimate", "lo", "hi"}} with a zero line and an optional rule."""
    plt = _plt()
    names = list(contrasts)
    fig, ax = plt.subplots(figsize=(3.5, 0.6 + 0.28 * max(len(names), 1)))
    for i, name in enumerate(names):
        c = contrasts[name]
        y = len(names) - 1 - i
        ax.plot([c["lo"], c["hi"]], [y, y], color=PALETTE[0], lw=1.4)
        ax.plot([c["estimate"]], [y], "o", color=PALETTE[0])
    ax.axvline(0.0, color="0.2", lw=0.8)
    if threshold is not None:
        ax.axvline(threshold, color=PALETTE[1], lw=0.8, ls="--", label=f"rule: {threshold:g}")
        ax.legend(loc="lower right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names[::-1])
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    if title:
        ax.set_title(title)
    return save(fig, stem)


def grouped_bars(groups: Mapping[str, Mapping[str, Mapping[str, float]]], stem, *, ylabel: str, title: str = "") -> list:
    """Bars with interval whiskers: {group: {series: {"estimate", "lo", "hi"}}}."""
    plt = _plt()
    names = list(groups)
    series = list(dict.fromkeys(s for g in groups.values() for s in g))
    fig, ax = plt.subplots(figsize=(max(3.5, 0.5 * len(names) * len(series) + 1.2), 2.6))
    width = 0.8 / max(len(series), 1)
    for j, s in enumerate(series):
        xs, est, lo, hi = [], [], [], []
        for i, g in enumerate(names):
            c = groups[g].get(s)
            if c is None or not np.isfinite(c["estimate"]):
                continue
            xs.append(i + (j - (len(series) - 1) / 2) * width)
            est.append(c["estimate"])
            lo.append(c["estimate"] - c.get("lo", c["estimate"]))
            hi.append(c.get("hi", c["estimate"]) - c["estimate"])
        ax.bar(xs, est, width * 0.92, color=PALETTE[j % len(PALETTE)], label=s,
               yerr=whiskers(0.0, [-v for v in lo], hi) if xs else None, error_kw={"lw": 0.7, "capsize": 1.5})
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    if title:
        ax.set_title(title)
    if len(series) > 1:
        ax.legend(loc="best")
    return save(fig, stem)


def histogram(values: Mapping[str, Sequence[float]], stem, *, xlabel: str, bins: int = 30, title: str = "",
              vline: Mapping[str, float] | None = None, ylabel: str = "events") -> list:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    allv = np.concatenate([np.asarray(v, float)[np.isfinite(v)] for v in values.values() if len(v)] or [np.zeros(1)])
    edges = np.linspace(allv.min(), allv.max() if allv.max() > allv.min() else allv.min() + 1, bins + 1)
    for i, (name, v) in enumerate(values.items()):
        ax.hist(np.asarray(v, float), bins=edges, histtype="stepfilled", alpha=0.35, color=PALETTE[i % len(PALETTE)],
                label=f"{name} (n = {len(v)})", edgecolor=PALETTE[i % len(PALETTE)], lw=0.8)
    for j, (label, x) in enumerate((vline or {}).items()):
        ax.axvline(x, color="0.2", lw=0.8, ls=("--", ":")[j % 2], label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend(loc="best")
    return save(fig, stem)


def reliability_bins(p, y, bins: int = 10) -> tuple:
    """(mean predicted probability, observed frequency) of the non-empty equal-width bins of probabilities `p`."""
    p = np.asarray(p, np.float64).ravel()
    y = (np.asarray(y).ravel() > 0).astype(np.float64)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(idx, minlength=bins).astype(np.float64)
    keep = n > 0
    return (np.bincount(idx, weights=p, minlength=bins)[keep] / n[keep],
            np.bincount(idx, weights=y, minlength=bins)[keep] / n[keep])


def reliability(curves: Mapping[str, tuple], stem, *, title: str = "") -> list:
    """Reliability diagram: {name: (mean predicted probability per bin, observed frequency per bin)}."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(2.6, 2.6))
    ax.plot([0, 1], [0, 1], color="0.4", lw=0.8, ls="--")
    for i, (name, (conf, acc)) in enumerate(curves.items()):
        ax.plot(conf, acc, color=PALETTE[i % len(PALETTE)], marker=MARKERS[i % len(MARKERS)], label=name)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed frequency")
    if title:
        ax.set_title(title)
    ax.legend(loc="upper left")
    return save(fig, stem)


def scatter(x, y, stem, *, xlabel: str, ylabel: str, diagonal: bool = False, title: str = "", annotate: str = "") -> list:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(2.8, 2.6))
    ax.plot(x, y, "o", color=PALETTE[0], alpha=0.6, mec="none")
    if diagonal and len(x):
        lo, hi = float(np.nanmin([np.nanmin(x), np.nanmin(y)])), float(np.nanmax([np.nanmax(x), np.nanmax(y)]))
        ax.plot([lo, hi], [lo, hi], color="0.4", lw=0.8, ls="--")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if annotate:
        ax.text(0.03, 0.97, annotate, transform=ax.transAxes, va="top", ha="left")
    if title:
        ax.set_title(title)
    return save(fig, stem)


def heatmap(matrix, stem, *, xticks: Sequence[str], yticks: Sequence[str], label: str, title: str = "",
            cmap: str = "viridis", fmt: str = "{:.2f}") -> list:
    plt = _plt()
    m = np.asarray(matrix, float)
    fig, ax = plt.subplots(figsize=(0.45 * m.shape[1] + 1.6, 0.35 * m.shape[0] + 1.0))
    im = ax.imshow(m, cmap=cmap, aspect="auto")
    ax.set_xticks(range(m.shape[1]))
    ax.set_xticklabels(xticks, rotation=45, ha="right")
    ax.set_yticks(range(m.shape[0]))
    ax.set_yticklabels(yticks)
    ax.grid(False)
    mid = np.nanmean(m)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if np.isfinite(m[i, j]):
                ax.text(j, i, fmt.format(m[i, j]), ha="center", va="center", fontsize=6,
                        color="white" if m[i, j] < mid else "black")
    fig.colorbar(im, ax=ax, label=label, fraction=0.05, pad=0.03)
    if title:
        ax.set_title(title)
    return save(fig, stem)


def sar_composite(vv_db: np.ndarray, vh_db: np.ndarray) -> np.ndarray:
    """(H, W, 3) display composite of a dual-polarisation image in dB: R = VV, G = VH, B = VV - VH, fixed stretches."""
    def stretch(a, lo, hi):
        return np.clip((np.nan_to_num(np.asarray(a, np.float32), nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    return np.dstack([stretch(vv_db, -25.0, 0.0), stretch(vh_db, -32.0, -5.0), stretch(vv_db - vh_db, 0.0, 15.0)])


def map_panels(panels: Sequence[tuple], stem, *, title: str = "", points: tuple | None = None) -> list:
    """A row of image panels [(caption, array, kind)], kind in {"rgb", "mask", "prob", "signed", "error"}.

    `error` expects codes 0 correct dry, 1 correct water, 2 false alarm, 3 miss, 255 unknown. `points` =
    (rows, cols, labels) marks labelled points on every panel (water points filled, dry points hollow).
    """
    plt = _plt()
    from matplotlib.colors import ListedColormap
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(2.1 * n, 2.3), squeeze=False)
    for ax, (caption, arr, kind) in zip(axes[0], panels):
        arr = np.asarray(arr)
        if kind == "rgb":
            ax.imshow(arr, interpolation="nearest")
        elif kind == "mask":
            ax.imshow(np.ma.masked_equal(arr, 255), cmap=ListedColormap(["#f2f2f2", PALETTE[0]]), vmin=0, vmax=1,
                      interpolation="nearest")
        elif kind == "prob":
            im = ax.imshow(arr, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        elif kind == "signed":
            lim = float(np.nanmax(np.abs(arr))) or 1.0
            im = ax.imshow(arr, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        elif kind == "error":
            ax.imshow(np.ma.masked_equal(arr, 255), cmap=ListedColormap(["#f2f2f2", PALETTE[0], PALETTE[1], PALETTE[4]]),
                      vmin=0, vmax=3, interpolation="nearest")
        else:
            raise ValueError(f"unknown panel kind {kind!r}")
        if points is not None and len(points[0]):
            r, c, lab = (np.asarray(v) for v in points)
            ax.scatter(c[lab == 1], r[lab == 1], s=6, c="white", edgecolors="black", linewidths=0.5)
            ax.scatter(c[lab == 0], r[lab == 0], s=6, facecolors="none", edgecolors="black", linewidths=0.5)
        ax.set_title(caption, fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    if title:
        fig.suptitle(title, fontsize=8)
    return save(fig, stem)


def training_curves(history: Sequence[Mapping[str, float]], stem, *, keys: Sequence[str] = ("loss",), title: str = "",
                    xlabel: str = "step") -> list:
    """Loss, gradient norm or metric against steps from a list of records carrying `step` and the keys."""
    plt = _plt()
    fig, axes = plt.subplots(1, len(keys), figsize=(2.6 * len(keys), 2.2), squeeze=False)
    for ax, key in zip(axes[0], keys):
        pts = [(h["step"], h[key]) for h in history if key in h and np.isfinite(h[key])]
        if pts:
            ax.plot(*zip(*pts), color=PALETTE[0])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(key.replace("_", " "))
        if "grad" in key or "loss" in key:
            ax.set_yscale("log")
    if title:
        fig.suptitle(title, fontsize=8)
    return save(fig, stem)


def model_curves(curves: Mapping[str, Mapping[str, Sequence[float]]], stem, *, keys: Sequence[str] = ("loss", "grad_norm"),
                 labels: Mapping[str, str] | None = None, title: str = "", xlabel: str = "epoch") -> list:
    """Per-epoch curves of several models: {model: {key: [value per epoch]}}; one panel per key, one thin line per
    model and the mean across models in bold."""
    plt = _plt()
    labels = {"loss": "training loss", "grad_norm": "gradient norm", **dict(labels or {})}
    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 2.4), squeeze=False, layout="constrained")
    for ax, key in zip(axes[0], keys):
        rows = [np.asarray(c.get(key, []), float) for c in curves.values() if len(c.get(key, []))]
        for v in rows:
            ax.plot(np.arange(1, v.size + 1), v, color=PALETTE[5], lw=0.6, alpha=0.7)
        if rows and len({v.size for v in rows}) == 1:
            ax.plot(np.arange(1, rows[0].size + 1), np.nanmean(np.stack(rows), 0), color=PALETTE[0], lw=1.6,
                    label=f"mean of {len(rows)} models")
            ax.legend()
        ax.set_xlabel(xlabel)
        ax.set_ylabel(labels.get(key, key))
        if key == "grad_norm":
            ax.set_yscale("log")
    if title:
        fig.suptitle(title, fontsize=9)
    return save(fig, stem)
