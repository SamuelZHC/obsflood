"""Stage `figures` (docs/dev/R15_SPEC.md section 6): the figures of the study, drawn from the tables the other stages
wrote. Every number in a figure is a number of a stage's CSV file, and the numbers of each figure are written again
to `<figure>.csv` next to it. The one exception is `fig_case`, which reads the chips, labels and stored logits of
one development event and makes one seeded draw of reference points for it; it reads no event outside the corpus.

Format (the artwork rules of Elsevier journals): widths of 90 mm (one column), 140 mm or 190 mm (two columns); a
sans-serif face (Arial or Helvetica when installed, else Liberation Sans or DejaVu Sans) at 8 pt, 7 pt for ticks and
legends; lines of 0.5 to 1.2 pt; a colour-blind-safe palette in which every series also differs by marker or line
style, so the figures read in grey; panels lettered (a), (b), ...; no title inside the artwork (the caption carries
it). Each figure is written as PDF (vector, fonts embedded as TrueType), PNG at 600 dpi and TIFF at 600 dpi with LZW
compression.

A figure whose tables are absent (a stage that did not run, a hazard that is not ready) is left out and named in the
result; the stage never fails for it.

    fig_ladder        the baseline ladder: coverage against the median relative half-width of every interval
    fig_levels        measured coverage against the nominal level
    fig_events        the event-level interval of every development event, with its reference area
    fig_points        coverage and half-width against the number of reference points per event
    fig_wilson        the forms of the stratified Wilson interval
    fig_noise         coverage when reference labels are wrong
    fig_confirmation  the prespecified evaluation on the held-out events next to the development events
    fig_scaling       predicted and observed spread of the log-area score as the unit grows
    fig_workflow      a diagram of the design of the study (no data)
    fig_case          one development flood event: chips with the SAR image, the reference and the map, the points of
                      one seeded draw, and the area with its intervals in km2 (the event is the one with the
                      median labelled share among the flood events with at least `case_min_chips` scored chips,
                      unless `case_event` names one)
    fig_map           where the development and the held-out events lie (event centres rounded to 0.1 degree in the
                      CSV file, no name); a land outline is drawn when a GeoJSON file of one is given
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..console import get_logger
from ..io import read_csv, write_csv
from .core import MissingInput, R12

log = get_logger("r12")
DEFAULTS = {"dpi": 600, "tiff": True,
            "land": "",      # GeoJSON of a land outline for the map ("": <runs_root>/ne_110m_land.geojson when there)
            "case_event": "",        # the event of fig_case ("": the median labelled share, see the module docstring)
            "case_min_chips": 8, "case_chips": 4, "case_seed": 20261120}
QUICK: dict = {}
SYNTHETIC = {"dpi": 200, "tiff": False, "land": "", "case_min_chips": 1}
MM = 1.0 / 25.4
WIDTHS = {"single": 90 * MM, "medium": 140 * MM, "double": 190 * MM}
BLUE, VERMILION, GREEN, PURPLE, ORANGE, SKY, BLACK, GREY = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
                                                             "#56B4E9", "#000000", "#7F7F7F")
HAZARDS = {"flood": "Floods", "fire": "Burned area"}
# stage names of the intervals -> (label in the figures, colour, marker, line style)
STYLE = {
    "pixels, independent": ("Independent pixels", GREY, "x", ":"),
    "view ensemble": ("Cross-fitted models", GREY, "+", ":"),
    "flip ensemble": ("Four flips", GREY, "1", ":"),
    "seed ensemble": ("Ensemble of three seeds", GREY, "v", ":"),
    "Monte-Carlo dropout": ("Monte-Carlo dropout", GREY, "d", ":"),
    "chips, conformal": ("Conformal, chip as unit", SKY, "s", "-."),
    "event, symmetric (round 11)": ("Event, symmetric", ORANGE, "^", "--"),
    "event, two-sided": ("Event, two-sided", BLUE, "o", "-"),
    "event, two-sided, started log": ("Event, two-sided, tuned start", GREEN, "D", "-"),
    "event, by predicted share": ("Event, by predicted share", PURPLE, "P", "-."),
    "event, adaptive: location and scale": ("Event, adaptive", VERMILION, "s", "--"),
    "stratified Wilson": ("Stratified Wilson", BLUE, "o", "-"),
    "difference, calibrated (round 13)": ("Difference, calibrated across events", VERMILION, "s", "-"),
    "difference": ("Difference, calibrated across events", VERMILION, "s", "-"),
    "difference, t with a variance floor (round 13)": ("Difference, t with variance floor", GREEN, "D", "--"),
    "stratified Normal": ("Stratified Normal (Wald)", GREY, "x", ":"),
    "stratified, exact": ("Stratified exact", ORANGE, "^", "-."),
    "limits at the bound (this study)": ("Stratified Wilson, this study", BLUE, "o", "-"),
    "Yan and Su (2010)": ("Stratified Wilson, Yan and Su", VERMILION, "s", "--"),
}


def style(name: str, i: int = 0) -> tuple:
    if name in STYLE:
        return STYLE[name]
    colours, markers, lines = (PURPLE, ORANGE, GREEN, SKY, GREY), ("^", "D", "v", "P", "X"), ("-.", ":", "--")
    return name[:1].upper() + name[1:], colours[i % 5], markers[i % 5], lines[i % 3]


def setup(dpi: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    face = next((f for f in ("Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "FreeSans", "DejaVu Sans")
                 if f in have), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": face, "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
        "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out",
        "ytick.direction": "out", "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.0,
        "lines.markersize": 3.5, "figure.dpi": 150, "savefig.dpi": int(dpi), "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.grid": True, "grid.linewidth": 0.3,
        "grid.color": "#D9D9D9", "axes.axisbelow": True, "legend.frameon": False, "legend.handlelength": 2.2,
        "mathtext.default": "regular", "axes.unicode_minus": True})
    return plt, face


def save(fig, stem: Path, rows: Sequence[Mapping], s: Mapping) -> list:
    import matplotlib.pyplot as plt
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"))
    if bool(s["tiff"]):
        fig.savefig(stem.with_suffix(".tiff"), pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    write_csv(stem.with_suffix(".csv"), list(rows))
    return [stem.name]


def letter(ax, i: int, text: str = "") -> None:
    ax.set_title(f"({'abcdefgh'[i]}) {text}".strip(), loc="left", pad=4)


def table(r: R12, stage: str, name: str) -> list:
    path = r.stage_dir(stage) / name
    if not path.is_file():
        raise MissingInput(f"{stage}/{name} is absent")
    rows = read_csv(path)
    if not rows:
        raise MissingInput(f"{stage}/{name} is empty")
    return rows


def num(x, key: str) -> float:
    try:
        return float(x[key])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def hazards_of(rows: Sequence[Mapping]) -> list:
    return [h for h in HAZARDS if any(x.get("hazard") == h for x in rows)]


def percent(ax, axis: str = "y") -> None:
    from matplotlib.ticker import FuncFormatter
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}"))


def plain_log(ax, axis: str = "y") -> None:
    """Plain numbers on a logarithmic axis; at 1, 2 and 5 per decade when the axis spans less than two and a half
    decades, so that a short axis is never left without a label. Called once the data are drawn."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    a = ax.yaxis if axis == "y" else ax.xaxis
    lo, hi = ax.get_ylim() if axis == "y" else ax.get_xlim()
    short = lo > 0 and np.log10(hi / lo) < 2.5
    a.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0) if short else (1.0,), numticks=15))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def legend_below(fig, handles, labels, ncol: int, y: float = -0.02) -> None:
    seen = dict(zip(labels, handles))
    fig.legend(list(seen.values()), list(seen), loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol,
               columnspacing=1.2, handletextpad=0.5)


# ------------------------------------------------------------------------------------------- the figures
def fig_ladder(r: R12, plt, out: Path, s: Mapping, level: float) -> list:
    rows = [{"hazard": x["hazard"], "method": x["method"], "mean coverage": x["coverage"],
             "mean median width": x["width"]} for x in table(r, "intervals", "ladder.csv") if x["variant"] == "main"]
    extra = []
    try:
        for x in table(r, "dropout", "summary.csv"):
            extra.append({"hazard": x["hazard"], "method": x["interval"], "mean coverage": x["coverage"],
                          "mean median width": x["median width"]})
    except MissingInput:
        pass
    wanted = ["pixels, independent", "view ensemble", "flip ensemble", "seed ensemble", "Monte-Carlo dropout",
              "chips, conformal", "event, symmetric (round 11)", "event, two-sided", "event, two-sided, started log",
              "event, adaptive: location and scale"]
    hz = hazards_of(rows)
    fig, axes = plt.subplots(1, len(hz), figsize=(WIDTHS["double"], 68 * MM), sharey=True, squeeze=False)
    data, handles, labels = [], [], []
    for i, h in enumerate(hz):
        ax = axes[0][i]
        ax.axvline(level, color=BLACK, lw=0.6, ls=(0, (4, 3)))
        for j, m in enumerate(wanted):
            x = next((x for x in rows + extra if x["hazard"] == h and x["method"] == m), None)
            if x is None or not np.isfinite(num(x, "mean median width")) or num(x, "mean median width") <= 0:
                continue
            label, colour, marker, _ = style(m, j)
            half = num(x, "mean median width") / 2.0            # the article reports (upper - lower) / (2 (P + 1))
            # Open markers keep nearly coincident burned-area estimates visible without jitter.
            if m in {"flip ensemble", "event, two-sided, started log"}:
                marker = "o" if m == "flip ensemble" else marker
                hd = ax.scatter(num(x, "mean coverage"), half, s=58, edgecolors=colour, facecolors="none",
                                marker=marker, linewidths=0.8, zorder=4)
            else:
                hd = ax.scatter(num(x, "mean coverage"), half, s=20, color=colour, marker=marker,
                                linewidths=0.9, zorder=3)
            handles.append(hd); labels.append(label)
            data.append({"hazard": h, "interval": label, "coverage": num(x, "mean coverage"),
                         "median relative half-width": half})
        ax.set_yscale("log"); plain_log(ax); percent(ax, "x")
        ax.set_xlim(-0.03, 1.03)
        ax.set_xlabel("Event coverage of the reference area (%)")
        letter(ax, i, HAZARDS[h])
    axes[0][0].set_ylabel("Median of w / (P + 1)")
    legend_below(fig, handles, labels, 3, 0.0)
    fig.tight_layout(w_pad=1.5)
    return save(fig, out / "fig_ladder", data, s)


def fig_levels(r: R12, plt, out: Path, s: Mapping, level: float) -> list:
    rows = table(r, "intervals", "coverage_by_level.csv")
    wanted = ["pixels, independent", "view ensemble", "event, symmetric (round 11)", "event, two-sided",
              "event, adaptive: location and scale"]
    hz = hazards_of(rows)
    fig, axes = plt.subplots(1, len(hz), figsize=(WIDTHS["medium"], 62 * MM), sharey=True, squeeze=False)
    data, handles, labels = [], [], []
    for i, h in enumerate(hz):
        ax = axes[0][i]
        ax.plot([0.45, 1.0], [0.45, 1.0], color=BLACK, lw=0.6, ls=(0, (4, 3)))
        for j, m in enumerate(wanted):
            pts = sorted((x for x in rows if x["hazard"] == h and x["method"] == m), key=lambda x: num(x, "level"))
            if not pts:
                continue
            label, colour, marker, ls = style(m, j)
            xs, ys = [num(x, "level") for x in pts], [num(x, "coverage") for x in pts]
            hd, = ax.plot(xs, ys, color=colour, marker=marker, ls=ls)
            handles.append(hd); labels.append(label)
            data += [{"hazard": h, "interval": label, "nominal level": a, "coverage": b} for a, b in zip(xs, ys)]
        percent(ax, "x"); percent(ax, "y")
        ax.set_xlim(0.47, 0.98); ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("Nominal level (%)")
        letter(ax, i, HAZARDS[h])
    axes[0][0].set_ylabel("Measured event coverage (%)")
    legend_below(fig, handles, labels, 3, 0.0)
    fig.tight_layout(w_pad=1.5)
    return save(fig, out / "fig_levels", data, s)


def fig_events(r: R12, plt, out: Path, s: Mapping, level: float) -> list:
    rows = [x for x in table(r, "intervals", "events.csv")
            if x["method"] == "event, two-sided" and x["variant"] == "main" and x["set"] == "corpus"
            and abs(num(x, "level") - level) < 1e-9]
    if not rows:
        raise MissingInput("intervals/events.csv holds no two-sided interval of the primary scopes")
    hz = hazards_of(rows)
    fig, axes = plt.subplots(len(hz), 1, figsize=(WIDTHS["double"], 62 * MM * len(hz)), squeeze=False)
    data = []
    for i, h in enumerate(hz):
        ax = axes[i][0]
        part = sorted((x for x in rows if x["hazard"] == h), key=lambda x: num(x, "pred_km2"))
        idx = np.arange(1, len(part) + 1)
        floor = 1e-4                                         # one pixel of 10 m is 1e-4 km2
        lo = np.maximum([num(x, "lo_km2") for x in part], floor)
        hi = np.maximum([num(x, "hi_km2") for x in part], floor)
        pred = np.maximum([num(x, "pred_km2") for x in part], floor)
        true = np.maximum([num(x, "true_km2") for x in part], floor)
        cov = np.array([str(x["covered"]).lower() in ("true", "1", "1.0") for x in part])
        ax.vlines(idx, lo, hi, color=SKY, lw=1.1, zorder=1)
        ax.plot(idx, pred, ls="none", marker="_", color=BLUE, ms=4, mew=1.0, zorder=2, label="Predicted area")
        ax.plot(idx[cov], true[cov], ls="none", marker="o", color=BLACK, ms=2.2, zorder=3, label="Reference area, covered")
        ax.plot(idx[~cov], true[~cov], ls="none", marker="o", mfc="white", mec=VERMILION, mew=0.9, ms=3.4, zorder=4,
                label="Reference area, not covered")
        ax.set_yscale("log"); plain_log(ax)
        ax.set_xlim(0, len(part) + 1)
        ax.set_ylabel("Area (km$^2$)")
        ax.grid(axis="x", visible=False)
        letter(ax, i, f"{HAZARDS[h]}: {len(part)} events, {int(cov.sum())} covered")
        data += [{"hazard": h, "rank": int(j), "lower km2": a, "upper km2": b, "predicted km2": c, "reference km2": d,
                  "covered": bool(e)} for j, a, b, c, d, e in zip(idx, lo, hi, pred, true, cov)]
    axes[-1][0].set_xlabel("Events ordered by predicted area")
    handles, labels = axes[0][0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=SKY, lw=1.6)] + handles
    labels = [f"{level:.0%} interval"] + labels
    legend_below(fig, handles, labels, 4, 0.0)
    fig.tight_layout(h_pad=1.2)
    return save(fig, out / "fig_events", data, s)


def _by_points(plt, rows, hz, wanted, name_key, cov_key, width_key, level, out, stem, s, logx=True) -> list:
    fig, axes = plt.subplots(2, len(hz), figsize=(WIDTHS["double"], 112 * MM), sharex=True, squeeze=False)
    data, handles, labels = [], [], []
    for i, h in enumerate(hz):
        for row, key in enumerate((cov_key, width_key)):
            ax = axes[row][i]
            if row == 0:
                ax.axhline(level, color=BLACK, lw=0.6, ls=(0, (4, 3)))
            for j, m in enumerate(wanted):
                pts = sorted((x for x in rows if x["hazard"] == h and x[name_key] == m and num(x, "n") > 0
                              and np.isfinite(num(x, key))), key=lambda x: num(x, "n"))
                if not pts:
                    continue
                label, colour, marker, ls = style(m, j)
                hd, = ax.plot([num(x, "n") for x in pts], [num(x, key) for x in pts], color=colour, marker=marker, ls=ls)
                handles.append(hd); labels.append(label)
                if row == 0:
                    data += [{"hazard": h, "interval": label, "points": num(x, "n"), "coverage": num(x, cov_key),
                              "median half-width": num(x, width_key)} for x in pts]
            if logx:
                ax.set_xscale("log"); plain_log(ax, "x")
                ticks = sorted({num(x, "n") for x in rows if num(x, "n") > 0})
                ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks]); ax.minorticks_off()
            if row == 0:
                percent(ax)
            else:
                ax.set_yscale("log"); plain_log(ax)
            letter(ax, 2 * row + i if len(hz) > 1 else row, HAZARDS[h] if row == 0 else "")
    # Use one coverage range across hazards. The Wilson variants have a much narrower
    # spread than the comparison that includes the Wald interval.
    limits = [level, *(x["coverage"] for x in data)]
    if stem == "fig_wilson":
        lo = min(0.85, min(limits) - 0.01)
        hi = max(0.97, max(limits) + 0.01)
    else:
        lo, hi = min(0.45, min(limits) - 0.01), 1.02
    for ax in axes[0]:
        ax.set_ylim(lo, hi)
    axes[0][0].set_ylabel("Mean draw coverage (%)")
    axes[1][0].set_ylabel("Median of w / (P + 1)")
    for ax in axes[1]:
        ax.set_xlabel("Reference points per event")
    legend_below(fig, handles, labels, 3, 0.0)
    fig.tight_layout(w_pad=1.5, h_pad=1.0)
    return save(fig, out / stem, data, s)


def fig_points(r: R12, plt, out: Path, s: Mapping, level: float) -> list:
    rows = table(r, "design", "seed_means.csv")
    wanted = ["stratified Normal", "stratified Wilson", "stratified, exact", "difference, calibrated (round 13)",
              "difference, t with a variance floor (round 13)"]
    names = {x["interval"] for x in rows}
    wanted = [m for m in wanted if m in names] or sorted(names)
    return _by_points(plt, rows, hazards_of(rows), wanted, "interval", "coverage", "half_width", level, out,
                      "fig_points", s)


def fig_wilson(r: R12, plt, out: Path, s: Mapping, level: float) -> list:
    rows = table(r, "wilson", "summary.csv")
    wanted = list(dict.fromkeys(x["interval"] for x in rows))
    return _by_points(plt, rows, hazards_of(rows), wanted, "interval", "coverage", "median half-width", level, out,
                      "fig_wilson", s)


def fig_noise(r: R12, plt, out: Path, s: Mapping, level: float) -> list:
    rows = table(r, "noise", "summary.csv")
    hz = hazards_of(rows)
    kinds = [k for k in ("symmetric", "omission", "commission") if any(x["errors"] == k for x in rows)]
    budgets = sorted({int(num(x, "n")) for x in rows})
    titles = {"symmetric": "Symmetric errors", "omission": "Hazard missed", "commission": "False hazard"}
    fig, axes = plt.subplots(len(hz), len(kinds), figsize=(WIDTHS["double"], 58 * MM * len(hz)), sharex=True,
                             sharey=True, squeeze=False)
    data, handles, labels = [], [], []
    for i, h in enumerate(hz):
        for j, kind in enumerate(kinds):
            ax = axes[i][j]
            ax.axhline(level, color=BLACK, lw=0.6, ls=(0, (4, 3)))
            for name in ("stratified Wilson", "difference"):
                for b, n in enumerate(budgets):
                    pts = sorted((x for x in rows if (x["hazard"], x["errors"], x["interval"]) == (h, kind, name)
                                  and int(num(x, "n")) == n), key=lambda x: num(x, "rate"))
                    if not pts:
                        continue
                    label, colour, marker, _ = style(name)
                    ls = "-" if b == len(budgets) - 1 else (0, (3, 2))
                    hd, = ax.plot([num(x, "rate") for x in pts], [num(x, "coverage") for x in pts], color=colour,
                                  marker=marker, ls=ls, mfc=colour if b == len(budgets) - 1 else "white")
                    handles.append(hd); labels.append(f"{label}, {n} points")
                    data += [{"hazard": h, "errors": kind, "interval": label, "points": n, "rate": num(x, "rate"),
                              "coverage": num(x, "coverage")} for x in pts]
            percent(ax); percent(ax, "x")
            ax.set_ylim(-0.03, 1.03)
            letter(ax, i * len(kinds) + j, f"{HAZARDS[h]}: {titles[kind].lower()}")
            if i == len(hz) - 1:
                ax.set_xlabel("Wrong reference labels (%)")
        axes[i][0].set_ylabel("Mean draw coverage (%)")
    legend_below(fig, handles, labels, 2, 0.0)
    fig.tight_layout(w_pad=1.0, h_pad=1.0)
    return save(fig, out / "fig_noise", data, s)


def fig_confirmation(r: R12, plt, out: Path, s: Mapping, level: float) -> list:
    rows = table(r, "confirm", "summary.csv")
    dev: dict = {}
    try:
        for x in table(r, "intervals", "seed_means.csv"):
            dev[(x["hazard"], x["method"], 0)] = num(x, "mean coverage")
    except MissingInput:
        pass
    try:
        for x in table(r, "design", "seed_means.csv"):
            name = "difference" if x["interval"].startswith("difference, calibrated") else x["interval"]
            dev[(x["hazard"], name, int(num(x, "n")))] = num(x, "coverage")
    except MissingInput:
        pass
    try:
        for x in table(r, "extent", "summary.csv"):
            if x["variant"] == "main" and x["rule"] == "event-level":
                dev[(x["hazard"], "outer map", 0)] = num(x, "mean outer loss")
    except MissingInput:
        pass
    budgets = sorted({int(num(x, "n")) for x in rows if x["check"] == "C2"})
    items = [("C1", "event, two-sided", 0, "Two-sided interval,\nno reference point")]
    items += [("C2", "stratified Wilson", n, f"Stratified Wilson,\n{n} points") for n in budgets]
    items += [("C2", "difference", n, f"Difference, calibrated,\n{n} points") for n in budgets]
    hz = hazards_of(rows)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTHS["double"], 78 * MM), gridspec_kw={"width_ratios": [3.2, 1.0]})
    colours, markers = {"flood": BLUE, "fire": VERMILION}, {"flood": "o", "fire": "s"}
    data = []
    ax = axes[0]
    ax.axvline(level, color=BLACK, lw=0.6, ls=(0, (4, 3)))
    ypos = np.arange(len(items))[::-1].astype(float)
    for k, h in enumerate(hz):
        off = (0.17 if k == 0 else -0.17) if len(hz) > 1 else 0.0
        for y, (check, method, n, label) in zip(ypos, items):
            x = next((x for x in rows if (x["hazard"], x["check"], x["method"]) == (h, check, method)
                      and int(num(x, "n")) == n), None)
            if x is None:
                continue
            m, lo, hi = num(x, "mean"), num(x, "lo"), num(x, "hi")
            ax.errorbar(m, y + off, xerr=[[max(m - lo, 0)], [max(hi - m, 0)]], color=colours[h], marker=markers[h],
                        ms=4, capsize=2, lw=1.0, label=f"{HAZARDS[h]}, held-out events" if y == ypos[0] else None)
            d = dev.get((h, method, n))
            if d is not None and np.isfinite(d):
                ax.plot(d, y + off, marker="|", ms=9, mew=1.2, color=colours[h], ls="none",
                        label=f"{HAZARDS[h]}, development events" if y == ypos[0] else None)
            data.append({"hazard": h, "check": check, "interval": label.replace("\n", " "), "coverage": m, "lower": lo,
                         "upper": hi, "development": d if d is not None else float("nan"),
                         "events": int(num(x, "events")), "units": int(num(x, "units"))})
    ax.set_yticks(ypos); ax.set_yticklabels([it[3] for it in items])
    ax.set_ylim(-0.6, len(items) - 0.4)
    percent(ax, "x")
    ax.set_xlim(0.6, 1.005)
    ax.set_xlabel("Event coverage (no points) or mean draw coverage (with points) (%)")
    ax.grid(axis="y", visible=False)
    letter(ax, 0, "Intervals")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax = axes[1]
    alpha = 0.10
    ax.axhline(alpha, color=BLACK, lw=0.6, ls=(0, (4, 3)))
    for k, h in enumerate(hz):
        x = next((x for x in rows if (x["hazard"], x["check"]) == (h, "C3")), None)
        if x is None:
            continue
        m, lo, hi = num(x, "mean"), num(x, "lo"), num(x, "hi")
        ax.errorbar(k, m, yerr=[[max(m - lo, 0)], [max(hi - m, 0)]], color=colours[h], marker=markers[h], ms=4,
                    capsize=2, lw=1.0)
        d = dev.get((h, "outer map", 0))
        if d is not None and np.isfinite(d):
            ax.plot(k, d, marker="_", ms=9, mew=1.2, color=colours[h], ls="none")
        data.append({"hazard": h, "check": "C3", "interval": "outer extent map (mean outer loss)", "coverage": m,
                     "lower": lo, "upper": hi, "development": d if d is not None else float("nan"),
                     "events": int(num(x, "events")), "units": int(num(x, "units"))})
    ax.set_xticks(range(len(hz))); ax.set_xticklabels([HAZARDS[h] for h in hz])
    ax.set_xlim(-0.6, len(hz) - 0.4); ax.set_ylim(0, 0.2)
    ax.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20])            # whole per cent on the axis
    percent(ax)
    ax.set_ylabel("Hazard missed by the outer map (%)")
    ax.grid(axis="x", visible=False)
    letter(ax, 1, "Outer extent map")
    fig.tight_layout(w_pad=1.5)
    return save(fig, out / "fig_confirmation", data, s)


def fig_scaling(r: R12, plt, out: Path, s: Mapping, level: float) -> list:
    rows = table(r, "budget", "scaling.csv")
    hz = hazards_of(rows)
    series = (("observed", "Observed", BLACK, "o", "-"), ("independent pixels", "Independent pixels", GREY, "x", ":"),
              ("block", "+ blocks within a chip", SKY, "s", "-."), ("block + chip", "+ chips", ORANGE, "^", "--"),
              ("block + chip + event", "+ event", VERMILION, "D", "-"))
    fig, axes = plt.subplots(1, len(hz), figsize=(WIDTHS["medium"], 62 * MM), sharey=True, squeeze=False)
    data, handles, labels = [], [], []
    for i, h in enumerate(hz):
        ax = axes[0][i]
        part = [x for x in rows if x["hazard"] == h]
        ticks = [x["unit"] for x in part]
        for key, label, colour, marker, ls in series:
            ys = [num(x, key) for x in part]
            if not np.isfinite(ys).any():
                continue
            hd, = ax.plot(range(len(part)), ys, color=colour, marker=marker, ls=ls)
            handles.append(hd); labels.append(label)
            data += [{"hazard": h, "unit": u, "series": label, "sd of the log-area score": y} for u, y in zip(ticks, ys)]
        ax.set_yscale("log"); plain_log(ax)
        short = [str(t).replace(" chips", "").replace(" chip", "") for t in ticks]      # "1", "2", ..., "event"
        ax.set_xticks(range(len(part))); ax.set_xticklabels(short, rotation=0)
        ax.set_xlabel("Chips per unit of analysis")
        letter(ax, i, HAZARDS[h])
    axes[0][0].set_ylabel("Spread of the log-area score")
    legend_below(fig, handles, labels, 3, 0.0)
    fig.tight_layout(w_pad=1.5)
    return save(fig, out / "fig_scaling", data, s)


def fig_workflow(r: R12, plt, out: Path, s: Mapping, level: float) -> list:
    """The design of the study as a diagram (no data): events and folds, the two kinds of fold model, the three
    families of intervals, and the single prespecified read of the held-out events."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(WIDTHS["double"], 104 * MM))
    ax.set_xlim(0, 190); ax.set_ylim(0, 104); ax.axis("off")
    fills = {"data": "#E8F1F8", "model": "#FBEEE4", "method": "#E6F4EE", "check": "#F6E9F1", "plain": "#F3F3F3"}

    def box(x, y, w, h, text, kind="plain", bold=False, size=7):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", lw=0.6,
                                    edgecolor="#555555", facecolor=fills[kind]))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
                fontweight="bold" if bold else "normal", linespacing=1.25)

    def arrow(a, b, style="-|>", ls="-", colour="#444444"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=7, lw=0.7, color=colour, linestyle=ls,
                                     shrinkA=1.5, shrinkB=1.5))

    def head(x, y, text):
        ax.text(x, y, text, fontsize=8, fontweight="bold", ha="left", va="center")

    head(1, 101, "(a) Events and folds")
    box(1, 80, 40, 17, "Development events\n140 floods\n187 burned areas\nSentinel-1 before and after", "data")
    box(1, 60, 40, 15, "Linked groups\n(overlap in place and time)\nk folds of whole groups", "data")
    box(1, 41, 40, 14, "Held-out events\n64 floods, 42 burned areas", "data")
    arrow((21, 80), (21, 75))
    head(50, 101, "(b) Fold models")
    box(50, 80, 44, 17, "Outer model of fold f\ntrained without fold f\nmaps the events of fold f", "model")
    box(50, 60, 44, 15, "Inner model of folds f, f\u2032\ntrained without f and f\u2032\nmaps fold f\u2032 to calibrate fold f", "model")
    arrow((41, 67.5), (50, 86)); arrow((41, 67.5), (50, 67.5))
    head(103, 101, "(c) Intervals for the reference area of an event")
    box(103, 84, 86, 13, "From pixels: independent pixels, ensembles,\nMonte-Carlo dropout", "method")
    box(103, 67, 86, 13, "From events, no reference point: conformal interval on the\nlog-area score of the calibration events", "method")
    box(103, 46, 86, 17, "With n reference points per event (stratified by the map):\nWald, stratified Wilson, difference estimator\ncalibrated across events", "method")
    box(103, 30, 86, 12, "Outer extent map: conformal risk control\non the share of hazard missed", "method")
    arrow((94, 88.5), (103, 90.5)); arrow((94, 88.5), (103, 73.5)); arrow((94, 67.5), (103, 73.5))
    arrow((94, 67.5), (103, 54.5)); arrow((94, 67.5), (103, 36))
    head(1, 26, "(d) Evaluation on the held-out events")
    box(1, 4, 44, 17, "Frozen before the read:\ncode, protocol, fold models,\ncalibration, list of what is read", "check")
    box(52, 4, 44, 17, "One read of the\nheld-out labels\n(marker, ledger, access log)", "check")
    box(103, 4, 86, 17, "C1: interval without reference points\nC2: intervals with 50 and 100 points\nC3: outer extent map", "check")
    arrow((45, 12.5), (52, 12.5)); arrow((96, 12.5), (103, 12.5))
    arrow((21, 41), (21, 29), ls=(0, (3, 2)))                # stops above the heading of part (d); arrow((146, 30), (146, 21), ls=(0, (3, 2)))
    return save(fig, out / "fig_workflow", [{"note": "diagram of the design; no data"}], s)


def event_points(r: R12) -> list:
    """[{hazard, set, lon, lat}] of the development events of the primary scopes and of the confirmation events:
    the centre of the scored chips of each event. No name is kept."""
    from ..core import audit
    from . import confirm as C
    from . import events as E
    rows = []
    for scope in E.ready_scopes(r):
        store = E.store_of(r, scope)
        for name in store.names(corpus=True):
            b = store.events[name].boxes
            b = b[np.isfinite(b).all(1)] if len(b) else b
            if len(b):
                rows.append({"hazard": scope.hazard, "set": "development",
                             "lon": float((b[:, 0] + b[:, 2]).mean() / 2), "lat": float((b[:, 1] + b[:, 3]).mean() / 2)})
        cs = r.chipset(str(C.settings(r)["sets"][scope.hazard]))
        if cs is None or not (C.folder(r) / f"DONE_{scope.hazard}.json").is_file():
            continue
        from ..geo import Grid
        centres: dict[str, list] = {}
        for x in C.scored_rows(r, cs):
            g = cs.load(x, [])["meta"].get("grid")
            if g:
                b = Grid.from_dict(g).lonlat_bounds()
                centres.setdefault(str(x["event"]), []).append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
        for pts in centres.values():
            a = np.array(pts)
            rows.append({"hazard": scope.hazard, "set": "held-out", "lon": float(a[:, 0].mean()), "lat": float(a[:, 1].mean())})
    return rows


def land_polygons(r: R12, s: Mapping) -> list:
    """Rings of a land outline from a GeoJSON file (`r12.figures.land`, else <runs_root>/ne_110m_land.geojson; the
    Natural Earth 1:110 m land layer is in the public domain); [] when there is none."""
    import json as js
    path = Path(str(s["land"])) if str(s["land"]) else r.runs_root / "ne_110m_land.geojson"
    if not path.is_file():
        return []
    rings = []
    for feat in js.loads(path.read_text(encoding="utf-8")).get("features", []):
        geom = feat.get("geometry") or {}
        polys = geom.get("coordinates") or []
        for poly in ([polys] if geom.get("type") == "Polygon" else polys):
            if poly:
                rings.append(np.asarray(poly[0], np.float64)[:, :2])
    return rings


def fig_map(r: R12, plt, out: Path, s: Mapping, level: float, *, centres=None) -> list:
    """Draw from the run, or from the archived event centres at 0.1 degree precision."""
    pts = []
    for row in (event_points(r) if centres is None else centres):
        # Earlier saved tables used "unseen" for the same held-out partition.
        split = "held-out" if row["set"] == "unseen" else row["set"]
        if split not in {"development", "held-out"} or row["hazard"] not in {"flood", "fire"}:
            raise ValueError("Unknown event set or hazard in the map input")
        pts.append(dict(row, set=split, lat=float(row["lat"]), lon=float(row["lon"])))
    if not pts:
        raise MissingInput("no located event")
    rings = land_polygons(r, s)
    lon, lat = np.array([x["lon"] for x in pts]), np.array([x["lat"] for x in pts])
    world = bool(rings) or (np.ptp(lon) > 40 and np.abs(lon).max() <= 180 and np.abs(lat).max() <= 90)
    fig, ax = plt.subplots(figsize=(WIDTHS["double"], 92 * MM))
    for ring in rings:
        ax.fill(ring[:, 0], ring[:, 1], facecolor="#EDEDED", edgecolor="#9A9A9A", lw=0.3, zorder=1)
    looks = {("flood", "development"): (BLUE, "o", "Floods, development"), ("flood", "held-out"): (BLUE, "o", "Floods, held-out"),
             ("fire", "development"): (VERMILION, "^", "Burned area, development"),
             ("fire", "held-out"): (VERMILION, "^", "Burned area, held-out")}
    for (h, kind), (colour, marker, label) in looks.items():
        sel = [x for x in pts if x["hazard"] == h and x["set"] == kind]
        if sel:
            ax.scatter([x["lon"] for x in sel], [x["lat"] for x in sel], s=18 if kind == "held-out" else 11, marker=marker,
                       facecolors=colour if kind == "development" else "white", edgecolors=colour, linewidths=0.7,
                       alpha=0.9, zorder=3 if kind == "held-out" else 2, label=f"{label} ({len(sel)})")
    if world:
        ax.set_xlim(-180, 180); ax.set_ylim(-60, 85)
        ax.set_xticks(range(-180, 181, 60)); ax.set_yticks(range(-60, 91, 30))
        ax.set_aspect("equal")
    ax.set_xlabel("Longitude (degrees)"); ax.set_ylabel("Latitude (degrees)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, columnspacing=1.2, handletextpad=0.3)
    fig.tight_layout()
    data = [{"hazard": x["hazard"], "set": x["set"], "lon": round(x["lon"], 1), "lat": round(x["lat"], 1)} for x in pts]
    return save(fig, out / "fig_map", sorted(data, key=lambda x: (x["hazard"], x["set"], x["lon"], x["lat"])), s)


def case_event(r: R12, store, s: Mapping, level: float) -> tuple:
    """(name, the row of its two-sided interval): `case_event` when set, else the flood event with the median
    labelled share among the corpus events with at least `case_min_chips` scored chips and hazard in their labels."""
    rows = {x["event"]: x for x in table(r, "intervals", "events.csv")
            if x["method"] == "event, two-sided" and x["variant"] == "main" and x["set"] == "corpus"
            and x["hazard"] == "flood" and abs(num(x, "level") - level) < 1e-9}
    name = str(s.get("case_event") or "")
    if name:
        if name not in rows or name not in store.events:
            raise MissingInput(f"case_event {name!r} is not a flood corpus event with a two-sided interval")
        return name, rows[name]
    pool = sorted((num(x, "true_share"), n) for n, x in rows.items()
                  if n in store.events and len(store.events[n].chips) >= int(s["case_min_chips"]) and num(x, "true") > 0)
    if not pool:
        raise MissingInput("no flood corpus event with enough scored chips and hazard in its labels")
    name = pool[(len(pool) - 1) // 2][1]
    return name, rows[name]


def fig_case(r: R12, plt, out: Path, s: Mapping, level: float) -> list:
    from matplotlib.colors import ListedColormap
    from . import assisted as A, calib as CB, design as DG, events as E, units as U
    scope = r.scopes()[0]
    if scope.hazard != "flood" or not E.is_ready(r, scope):
        raise MissingInput("the primary flood scope is not ready")
    store = E.store_of(r, scope)
    name, row = case_event(r, store, s, level)
    ev = store.events[name]
    view = CB.Calib.load(r.stage_dir(scope.calib)).target(ev)
    a = store.load(name, sar=True)
    fr = A.frame(U.Units.open(r, scope, store, r.stage_dir("tables") / "units" / scope.name).load(name).target())
    px_km2 = (r.pixel_m / 1000.0) ** 2
    seed = int(s["case_seed"])
    draws = {}
    for n in (50, 100):
        pts = A.draw(fr, n, 1, np.random.default_rng([seed, n]))
        take = pts.take
        hits = [pts.y[:, : take[0]].sum(1), pts.y[:, take[0]:].sum(1)]
        est, lo, hi = (float(np.clip(v[0] * fr.pixels, 0.0, fr.pixels)) for v in
                       DG.stratified_wilson(hits, take, fr.sizes, level))
        draws[n] = {"points": pts, "estimate": est, "lower": lo, "upper": hi}
    us = [view.u(z) for z in a.z]
    order = np.argsort([-(lab == 1).sum() for lab in a.labels], kind="stable")[: int(s["case_chips"])]
    pts = draws[100]["points"]
    rng = np.random.default_rng([seed, 0])
    fig = plt.figure(figsize=(WIDTHS["double"], 100 * MM))
    gs = fig.add_gridspec(3, len(order) + 2, width_ratios=[1.0] * len(order) + [1.05, 1.9])
    ref_map = ListedColormap(["#F2F2F2", BLUE, "#9A9A9A"])
    shown = 0
    for j, c in enumerate(order):
        lab, u, sar = a.labels[c], us[c], a.sar[c]
        valid = lab != 255
        panels = (np.clip(sar[0], -25.0, 0.0), np.where(valid, lab, 2), np.where(valid, (u >= 0).astype(int), 2))
        for i, img in enumerate(panels):
            ax = fig.add_subplot(gs[i, j])
            if i == 0:
                ax.imshow(img, cmap="gray", vmin=-25.0, vmax=0.0, interpolation="nearest")
            else:
                ax.imshow(img, cmap=ref_map, vmin=0, vmax=2, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if j == 0:
                ax.set_ylabel(("Sentinel-1 VV (dB)", "Reference", "Map and points")[i])
            if i == 0 and j == 0:
                letter(ax, 0, f"{len(order)} of {len(a)} scored chips")
        sel = np.flatnonzero(pts.chip[0] == c)
        bins = U.FINE.index(u)
        for k in sel:
            cand = np.argwhere(valid & (lab == int(pts.y[0, k])) & (bins == U.FINE.index(pts.u[0, k])))
            if not len(cand):
                continue
            yy, xx = cand[rng.integers(len(cand))]
            ax.plot(xx, yy, ls="none", marker="o", ms=2.6, mew=0.6, mec=BLACK,
                    mfc=VERMILION if pts.y[0, k] == 1 else "white", zorder=5)
            shown += 1
    ax = fig.add_subplot(gs[:, -1])
    true, pred = fr.true * px_km2, fr.pred * px_km2
    bars = [("No points\n(event-level)", num(row, "lo_km2"), num(row, "hi_km2"), pred, BLUE),
            ("50 points\n(Wilson, one draw)", draws[50]["lower"] * px_km2, draws[50]["upper"] * px_km2,
             draws[50]["estimate"] * px_km2, GREEN),
            ("100 points\n(Wilson, one draw)", draws[100]["lower"] * px_km2, draws[100]["upper"] * px_km2,
             draws[100]["estimate"] * px_km2, VERMILION)]
    for i, (label, lo, hi, mid, colour) in enumerate(bars):
        y = len(bars) - 1 - i
        ax.hlines(y, lo, hi, color=colour, lw=2.0)
        ax.plot([lo, hi], [y, y], ls="none", marker="|", ms=7, mew=1.2, color=colour)
        ax.plot(mid, y, ls="none", marker="o", ms=4, color=colour)
        ax.text(0.5 * (lo + hi), y + 0.16, f"{lo:.2f} to {hi:.2f}", ha="center", va="bottom", fontsize=7, zorder=6,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
    ax.axvline(true, color=BLACK, lw=0.9, ls="--")
    ax.text(true, len(bars) - 0.42, f" reference: {true:.2f}", ha="left", va="center", fontsize=7, zorder=6,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
    ax.set_yticks(range(len(bars))); ax.set_yticklabels([b[0] for b in bars][::-1])
    ax.set_ylim(-0.6, len(bars) - 0.2)
    ax.set_xlim(left=0.0)
    ax.set_xlabel("Area on the scored chips (km$^2$)")
    ax.grid(axis="y", visible=False)
    letter(ax, 1, f"{level:.0%} intervals; dot: estimate")
    fig.subplots_adjust(left=0.04, right=0.99, top=0.93, bottom=0.11, wspace=0.06, hspace=0.06)
    design = {(x["interval"], int(num(x, "n"))): x for x in table(r, "design", "events.csv")
              if x.get("event") == name and x.get("scope") == scope.name}
    data = [{"event": name, "source": ev.source, "scored chips": len(a), "scored km2": fr.pixels * px_km2,
             "reference km2": true, "predicted km2": pred, "seed": seed, "points shown": shown,
             "interval": "event, two-sided", "n": 0, "estimate km2": pred, "lower km2": num(row, "lo_km2"),
             "upper km2": num(row, "hi_km2"), "covered": str(row["covered"]),
             "coverage over the stored draws": "", "median half-width over the stored draws": ""}]
    for n in (50, 100):
        d, st_ = draws[n], design.get(("stratified Wilson", n), {})
        data.append({**data[0], "interval": "stratified Wilson, one draw", "n": n, "estimate km2": d["estimate"] * px_km2,
                     "lower km2": d["lower"] * px_km2, "upper km2": d["upper"] * px_km2,
                     "covered": str(d["lower"] <= fr.true <= d["upper"]),
                     "coverage over the stored draws": st_.get("covered", ""),
                     "median half-width over the stored draws": st_.get("half_width", "")})
    return save(fig, out / "fig_case", data, s)


FIGURES = (fig_workflow, fig_map, fig_case, fig_ladder, fig_levels, fig_events, fig_points, fig_wilson, fig_noise, fig_confirmation, fig_scaling)


def run(r: R12, out: Path) -> dict:
    s = r.stage_settings("figures", DEFAULTS)
    level = float(r.setting("units", {}).get("level", 0.9))
    plt, face = setup(int(s["dpi"]))
    done, absent = [], {}
    with plt.rc_context():
        for fn in FIGURES:
            try:
                done += fn(r, plt, out, s, level)
            except MissingInput as exc:
                absent[fn.__name__] = str(exc)
            except Exception as exc:  # noqa: BLE001 - one figure must not cost the others
                absent[fn.__name__] = f"{type(exc).__name__}: {exc}"[:200]
                log.error(f"figures: {fn.__name__} failed: {absent[fn.__name__]}")
    plt.close("all")
    for name in done:
        log.info(f"figures: {name}.pdf, .png" + (", .tiff" if bool(s["tiff"]) else "") + f", .csv in {out}")
    for name, why in absent.items():
        log.warning(f"figures: {name} left out: {why}")
    if not done:
        raise MissingInput("no figure could be drawn: " + "; ".join(f"{k}: {v}" for k, v in absent.items()))
    why = (f"{len(done)} figures ({', '.join(done)}) at {s['dpi']} dpi in the face {face}"
           + (f"; left out: {absent}" if absent else ""))
    return {"status": "done", "why": why, "figures": done, "left_out": absent, "font": face,
            "stamp": hashlib.sha256(json.dumps([done, sorted(absent)], sort_keys=True).encode()).hexdigest()[:16]}
