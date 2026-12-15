"""Figures of line B beyond viz.py: curves with bands, dot plots with intervals, empirical distributions and the
predicted-against-true area plot. Same style as viz.py (colour-blind-safe palette, PNG at 300 dpi and PDF), and every
function writes the numbers it draws to `<stem>.csv` next to the figure, so no figure exists without its table.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..io import write_csv
from .viz import MARKERS, PALETTE, _plt, save, whiskers

LINES = ("-", "--", "-.", ":")


def _log_ticks(ax, x: bool = True, y: bool = True) -> None:
    """Readable ticks on the logarithmic axes of a finished plot: plain numbers at 1, 2 and 5 per decade when the
    axis spans less than two and a half decades (so a short axis is never left without a label), at the decades
    otherwise; no labels on the minor ticks (they collide)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    for axis, wanted, limits in ((ax.xaxis, x, ax.get_xlim()), (ax.yaxis, y, ax.get_ylim())):
        if not wanted or axis.get_scale() != "log" or min(limits) <= 0:
            continue
        short = np.log10(max(limits) / min(limits)) < 2.5
        axis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0) if short else (1.0,), numticks=15))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())


def _legend(ax, entries: int) -> None:
    """The legend inside the axes for one or two entries, to the right of them for more (so it never hides the data)."""
    if entries > 2:
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    else:
        ax.legend(loc="best")


def _num(row: Mapping, key: str | None) -> float:
    v = row.get(key) if key else None
    return float(v) if v is not None and np.isfinite(v) else float("nan")


def curves(rows: Sequence[Mapping], stem, *, x: str, y: str, series: str, xlabel: str, ylabel: str,
           lo: str | None = None, hi: str | None = None, logx: bool = False, logy: bool = False,
           hlines: Mapping[str, float] | None = None, vlines: Mapping[str, float] | None = None,
           diagonal: bool = False, title: str = "", ylim: tuple | None = None, lines: bool = True) -> list:
    """Lines of `y` against `x`, one per value of `series`, with a band between `lo` and `hi` when given; with
    `lines` False the points are drawn without joining them (a scatter)."""
    plt = _plt()
    write_csv(Path(stem).with_suffix(".csv"), rows)
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    names = list(dict.fromkeys(str(r[series]) for r in rows))
    for i, name in enumerate(names):
        pts = sorted((r for r in rows if str(r[series]) == name and np.isfinite(_num(r, y))), key=lambda r: r[x])
        if not pts:
            continue
        xs = [float(r[x]) for r in pts]
        col = PALETTE[i % len(PALETTE)]
        ax.plot(xs, [_num(r, y) for r in pts], color=col, marker=MARKERS[i % len(MARKERS)],
                ls=LINES[(i // len(PALETTE)) % len(LINES)] if lines else "none", label=name)
        if lo and hi and all(np.isfinite(_num(r, lo)) and np.isfinite(_num(r, hi)) for r in pts):
            ax.fill_between(xs, [_num(r, lo) for r in pts], [_num(r, hi) for r in pts], color=col, alpha=0.15, lw=0)
    if diagonal:
        ax.axline((0.5, 0.5), slope=1.0, color="0.4", lw=0.8, ls="--", label="nominal")
    for j, (label, v) in enumerate((hlines or {}).items()):
        ax.axhline(v, color="0.35", lw=0.8, ls=("--", ":", "-.")[j % 3], label=label)
    for j, (label, v) in enumerate((vlines or {}).items()):
        ax.axvline(v, color="0.35", lw=0.8, ls=(":", "--", "-.")[j % 3], label=label)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if logy:
        ax.set_yscale("log")
        _log_ticks(ax, x=False)
    if logx:
        ax.set_xscale("log")
        ticks = sorted({float(r[x]) for r in rows})
        if len(ticks) <= 10:
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{t:g}" for t in ticks])
            ax.xaxis.set_minor_locator(plt.NullLocator())
        else:
            _log_ticks(ax, y=False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    _legend(ax, len(names) + len(hlines or {}) + len(vlines or {}) + int(diagonal))
    return save(fig, stem)


def dots(rows: Sequence[Mapping], stem, *, label: str, value: str, lo: str, hi: str, series: str | None = None,
         xlabel: str, title: str = "", vlines: Mapping[str, float] | None = None) -> list:
    """Horizontal dot plot with interval bars: one line per `label` (in the order of the rows), one colour per
    `series`."""
    plt = _plt()
    write_csv(Path(stem).with_suffix(".csv"), rows)
    labels = list(dict.fromkeys(str(r[label]) for r in rows))
    names = list(dict.fromkeys(str(r[series]) for r in rows)) if series else [""]
    fig, ax = plt.subplots(figsize=(4.2, 0.7 + 0.24 * max(len(labels), 1)))
    for j, name in enumerate(names):
        shift = (j - (len(names) - 1) / 2) * 0.5 / max(len(names), 1)
        pts = [r for r in rows if (not series or str(r[series]) == name) and np.isfinite(_num(r, value))]
        if not pts:
            continue
        ys = np.array([len(labels) - 1 - labels.index(str(r[label])) for r in pts]) - shift
        est = np.array([_num(r, value) for r in pts])
        ax.errorbar(est, ys, xerr=whiskers(est, [_num(r, lo) for r in pts], [_num(r, hi) for r in pts]), fmt="none",
                    ecolor=PALETTE[j % len(PALETTE)], elinewidth=1.1)
        ax.plot(est, ys, MARKERS[j % len(MARKERS)], color=PALETTE[j % len(PALETTE)], label=name or None)
    for j, (text, v) in enumerate((vlines or {"": 0.0}).items()):
        ax.axvline(v, color="0.3", lw=0.8, ls=("-", "--", ":")[j % 3], label=text or None)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels[::-1])
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    if title:
        ax.set_title(title)
    if series or any(vlines or {}):
        ax.legend(loc="best")
    return save(fig, stem)


def ecdf(groups: Mapping[str, Sequence[float]], stem, *, xlabel: str, logx: bool = False, title: str = "",
         vlines: Mapping[str, float] | None = None, unit: str = "events") -> list:
    """Empirical distribution functions of several samples (non-finite values are left out and counted in the
    legend); the CSV holds every value drawn."""
    plt = _plt()
    write_csv(Path(stem).with_suffix(".csv"), [{"series": name, "value": float(v)} for name, vals in groups.items()
                                               for v in np.asarray(vals, float).ravel()])
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for i, (name, vals) in enumerate(groups.items()):
        v = np.asarray(vals, float).ravel()
        fin = np.sort(v[np.isfinite(v) & ((v > 0) | (not logx))])
        if fin.size:
            ax.step(fin, np.arange(1, fin.size + 1) / v.size, where="post", color=PALETTE[i % len(PALETTE)],
                    ls=LINES[(i // len(PALETTE)) % len(LINES)], label=f"{name} (n = {v.size})")
    for j, (text, x) in enumerate((vlines or {}).items()):
        ax.axvline(x, color="0.3", lw=0.8, ls=("--", ":", "-.")[j % 3], label=text)
    if logx:
        ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"share of {unit}")
    if title:
        ax.set_title(title)
    _log_ticks(ax)
    _legend(ax, len(groups) + len(vlines or {}))
    return save(fig, stem)


def area_intervals(rows: Sequence[Mapping], stem, *, true: str = "true_km2", pred: str = "pred_km2",
                   lo: str = "lo_km2", hi: str = "hi_km2", covered: str = "covered", title: str = "",
                   floor: float | None = None) -> list:
    """Predicted against true hazard area of each event (km2, logarithmic axes) with its interval as a vertical bar;
    events whose interval misses the truth are drawn in the second colour. Values below `floor` (events without
    hazard) are drawn at the floor."""
    plt = _plt()
    write_csv(Path(stem).with_suffix(".csv"), rows)
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    vals = np.array([[_num(r, true), _num(r, pred), _num(r, lo), _num(r, hi)] for r in rows], float).reshape(-1, 4)
    positive = vals[np.isfinite(vals) & (vals > 0)]
    floor = float(floor if floor is not None else (positive.min() / 2 if positive.size else 1e-4))
    v = np.maximum(np.nan_to_num(vals, nan=floor), floor)
    ok = np.array([bool(r.get(covered)) for r in rows], bool)
    for mask, col, text in ((ok, PALETTE[0], "interval holds the truth"), (~ok, PALETTE[1], "interval misses")):
        if mask.any():
            ax.errorbar(v[mask, 0], v[mask, 1], yerr=whiskers(v[mask, 1], v[mask, 2], v[mask, 3]), fmt="o", ms=2.5,
                        color=col, ecolor=col, elinewidth=0.6, alpha=0.8, label=f"{text} ({int(mask.sum())})")
    if len(v):
        span = [float(v.min()), float(v.max())]
        ax.plot(span, span, color="0.4", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    _log_ticks(ax)
    ax.set_xlabel("hazard area in the labels (km$^2$)")
    ax.set_ylabel("predicted hazard area and interval (km$^2$)")
    if title:
        ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    return save(fig, stem)
