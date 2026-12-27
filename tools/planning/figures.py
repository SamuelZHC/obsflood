"""Figures of the manuscript that are drawn from stored tables.

    python figures.py --results RESULTS --heldout HELDOUT --out NEW_OR_EXISTING_DIRECTORY

RESULTS holds the CSV files written by planning.py (Figs. 4 and 5). HELDOUT holds figure8_coverage.csv and
figure8_precision.csv, the stored summaries of the held-out evaluation (Fig. 3; without it, that figure is skipped).
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter, NullLocator

GROUPS = ("low", "middle", "high")
COLOURS = {"flood": dict(low="#7DB8DE", middle="#0072B2", high="#003A5C"), "fire": dict(low="#F0A070", middle="#D55E00", high="#7A3300")}
RANGES = {"flood": dict(low="under 6.5%", middle="6.5 to 16.7%", high="16.7% or more"), "fire": dict(low="under 20.5%", middle="20.5 to 35.3%", high="35.3% or more")}
MARKERS = dict(low="o", middle="s", high="D")
NAMES = {"flood": "Floods", "fire": "Burned area"}
INK, MUTED, GRID = "#222222", "#666666", "#DDDDDD"
BUDGETS = (25, 50, 100, 200, 400, 800, 1600, 3200, 6400)

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold", "mathtext.cal": "Liberation Sans", "axes.titlesize": 8.5, "axes.titlelocation": "left", "legend.frameon": False})


def rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def log_axis(axis, ticks, text):
    axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: text(v)))
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())


def points_figure(results, out):
    budget, needed, curve = (rows(results / f) for f in ("summary_by_budget.csv", "points_needed_events.csv", "planning_curve.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(7.28, 6.0))
    for j, hazard in enumerate(("flood", "fire")):
        ax = axes[0, j]
        for g in GROUPS:
            r = [r for r in budget if (r["hazard"], r["form"], r["mapped_share_of_points"], r["share_group"]) == (hazard, "limit", "0.3", g)]
            ax.plot([int(x["budget"]) for x in r], [100 * float(x["median_halfwidth_A"]) for x in r], color=COLOURS[hazard][g], lw=1.6, marker=MARKERS[g], ms=4.2, mec="white", mew=0.5,
                    label=f"{g.capitalize()} ({RANGES[hazard][g]})")
        ax.axhline(20, color=INK, lw=0.9, ls=(0, (4, 3)))
        ax.annotate("20% tolerance", (6400, 20), xytext=(0, 3), textcoords="offset points", ha="right", va="bottom", fontsize=7.5)
        ax.set(xscale="log", yscale="log", xlim=(21, 7600), ylim=(1.9, 460), xlabel="Reference points", ylabel="Median half-width (% of reference area)" if not j else "")
        ax.set_title(f"({'ab'[j]}) {NAMES[hazard]}: precision by budget")
        log_axis(ax.xaxis, BUDGETS, lambda v: f"{v:g}")
        log_axis(ax.yaxis, (2, 5, 10, 20, 50, 100, 200), lambda v: f"{v:g}")
        ax.tick_params(axis="x", labelsize=7.5)
        ax.legend(title="Predicted share", title_fontsize=7.5, fontsize=7.5, loc="upper right", borderaxespad=0.1, handlelength=1.6, alignment="left")

        ax = axes[1, j]
        fit = next(r for r in curve if r["hazard"] == hazard and r["predictor"] == "P/N")
        a, b = float(fit["constant"]), float(fit["exponent"])
        x = [0.0085 * (0.95 / 0.0085) ** (k / 200) for k in range(201)]
        shown = [(v, a * v**b) for v in x if 25 <= a * v**b <= 6400]
        ax.plot([100 * v for v, _ in shown], [n for _, n in shown], color=INK, lw=1.3, zorder=4)
        for g in GROUPS:
            r = [r for r in needed if r["hazard"] == hazard and r["share_group"] == g]
            n = [float(x["mapped30_tolerance_20"]) for x in r]
            s = [100 * float(x["predicted_share"]) for x in r]
            inside = [(u, v) for u, v in zip(s, n) if 0 < v < float("inf")]
            ax.plot(*zip(*inside), ls="", marker=MARKERS[g], ms=4, color=COLOURS[hazard][g], mec="white", mew=0.5, zorder=3)
            for limit, marker in ((lambda v: v == float("inf"), "^"), (lambda v: v == 0, "v")):
                hit = [u for u, v in zip(s, n) if limit(v)]
                if hit:
                    ax.plot(hit, [8300 if marker == "^" else 19.5] * len(hit), ls="", marker=marker, ms=4.6, mfc="white", mec=COLOURS[hazard][g], mew=1.0, zorder=3, clip_on=False)
        ax.annotate(f"$n$ = {a:.2f} ($P/N$)$^{{-{abs(b):.3f}}}$", (0.03, 0.093), xycoords="axes fraction", ha="left", va="bottom", fontsize=8.5)
        ax.set(xscale="log", yscale="log", xlim=(0.85, 100), ylim=(16, 10500), xlabel="Predicted share $P/N$ (%, 10% = 0.10)", ylabel="Points for 20% half-width" if not j else "")
        ax.set_title(f"({'cd'[j]}) {NAMES[hazard]}: points needed by event")
        log_axis(ax.xaxis, (1, 2, 5, 10, 20, 50, 100), lambda v: f"{v:g}")
        log_axis(ax.yaxis, BUDGETS, lambda v: f"{v:g}")
    fig.tight_layout(h_pad=1.6, w_pad=1.6)
    fig.savefig(out / "fig_needed.pdf")
    fig.savefig(out / "fig_needed.png", dpi=200)
    plt.close(fig)


def examples_figure(results, out):
    data = rows(results / "examples.csv")
    names = list(dict.fromkeys(r["example"] for r in data))
    fig = plt.figure(figsize=(7.28, 4.9))
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.45), height_ratios=(1.3, 1))
    axes = [fig.add_subplot(grid[0, j]) for j in range(2)]
    for j, (ax, name) in enumerate(zip(axes, names)):
        r = [x for x in data if x["example"] == name]
        r = r[:[x["stop"] for x in r].index("True") + 1]              # stages up to the stop of the evaluated form
        f = {k: float(r[0][k]) for k in ("examined_km2", "probability_sum_km2", "mapped_km2", "reference_km2", "predicted_share")}
        centre, low, high = ([float(x[k]) for x in r] for k in ("estimate_km2", "lower_km2", "upper_km2"))
        for k, style, text in (("probability_sum_km2", (0, (1, 1.6)), "probability sum"), ("mapped_km2", (0, (5, 2.5)), "thresholded map"), ("reference_km2", "-", "reference")):
            ax.axhline(f[k], color=INK if k == "reference_km2" else MUTED, lw=1.1, ls=style, zorder=1)
            ax.annotate(f"{text} {f[k]:.{1 if j == 0 else 2}f}", (1, f[k]), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK, annotation_clip=False)
        at = range(len(r))
        ax.errorbar(at, centre, [[c - l for c, l in zip(centre, low)], [h - c for h, c in zip(high, centre)]], fmt="o", ms=5.5, color=COLOURS["flood"]["middle"], ecolor=COLOURS["flood"]["middle"], elinewidth=1.8, capsize=3.5, capthick=1.4, mec="white", mew=0.7, zorder=3)
        ax.set_xticks(list(at), [x["points"] for x in r])
        ax.set(xlim=(-0.5, len(r) - 0.5), ylim=(0, 1.13 * max(high + [f["probability_sum_km2"]])), xlabel="Reference points labelled so far", ylabel="Water area (km$^2$)")
        ax.set_title(f"({'ab'[j]}) {f['examined_km2']:.0f} km$^2$ examined, predicted share {100 * f['predicted_share']:.1f}%")
        ax.grid(axis="x", visible=False)
    # The lower panel uses event summaries, not the two selected trajectories.
    ax = fig.add_subplot(grid[1, :])
    records = [r for r in rows(results / "doubling.csv")
               if r["hazard"] == "flood" and r["share_group"] == "low" and r["form"] == "limit"
               and float(r["mapped_share_of_points"]) == .3 and float(r["tolerance"]) == .2
               and float(r["missed_hazard"]) == 0]
    x = sorted({float(r["false_hazard"]) for r in records})
    summaries = []
    for rate in x:
        sel = [r for r in records if float(r["false_hazard"]) == rate]
        if len(sel) != 41 or {int(r["surveys"]) for r in sel} != {2000}:
            raise ValueError("Expected 41 low-share floods with 2000 surveys per event")
        def total(k):
            return sum(float(r[k]) for r in sel)
        summaries.append((total("share_met") / len(sel), total("coverage") / len(sel),
                          total("covered_and_met") / total("share_met")))
    for y, label, color, mark, ls in zip(zip(*summaries),
            ["Stopping criterion met", "Coverage, all surveys", "Coverage when criterion met"],
            ["#555555", "#0072B2", "#B04A00"], ["s", "o", "D"], ["--", "-", ":"]):
        ax.plot([100*v for v in x], [100*v for v in y], marker=mark, ls=ls, color=color,
                mec="white", mew=.55, lw=1.6, ms=5, label=label)
    ax.set(ylim=(-2,103), yticks=[0,25,50,75,100], xticks=[100*v for v in x],
           ylabel="Surveys (%)", xlabel="Background points mislabelled as water (%)")
    ax.set_title("(c) Low predicted water share: 41 development floods")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=7.5)
    fig.tight_layout(w_pad=1.2, h_pad=1.35)
    fig.savefig(out / "fig_examples.pdf")
    fig.savefig(out / "fig_examples.png", dpi=200)
    plt.close(fig)


def heldout_figure(tables, out):
    coverage, precision = rows(tables / "figure8_coverage.csv"), rows(tables / "figure8_precision.csv")
    hue = {h: COLOURS[h]["middle"] for h in COLOURS}
    shape = {"flood": "o", "fire": "^"}
    fig, axes = plt.subplots(1, 3, figsize=(7.28, 3.0), width_ratios=(1.75, 1, 1))
    ax = axes[0]
    for x, style, text, side in ((82, (0, (1, 1.6)), "82% minimum", "right"), (90, (0, (4, 3)), "90% nominal", "left")):
        ax.axvline(x, color=INK, lw=0.9, ls=style, zorder=1)
        ax.annotate(text, (x, 1), xycoords=("data", "axes fraction"), xytext=(4 if side == "right" else -4, 2), textcoords="offset points", ha=side, va="bottom", fontsize=7.5)
    for hazard, shift in (("flood", -0.14), ("fire", 0.14)):
        r = sorted((x for x in coverage if x["hazard"] == hazard), key=lambda x: int(x["row"]))
        mid, low, high = ([100 * float(x[k]) for x in r] for k in ("coverage", "lower_95", "upper_95"))
        ax.errorbar(mid, [k + shift for k in range(len(r))], xerr=[[m - l for m, l in zip(mid, low)], [h - m for h, m in zip(high, mid)]], fmt=shape[hazard], ms=5.2, color=hue[hazard], elinewidth=1.5, capsize=2.6, capthick=1.1,
                    mec="white", mew=0.6, zorder=3, label=f"{NAMES[hazard]} ({r[0]['events']} events)")
    ax.set_yticks(range(5), ["No points (C1)", "Wilson-type, 50 points", "Wilson-type, 100 points", "Calibrated difference, 50", "Calibrated difference, 100"])
    ax.set(xlim=(66, 100), ylim=(4.5, -0.5), xlabel="Coverage (%) and 95% interval")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncols=2, fontsize=8, handletextpad=0.4, columnspacing=2.5, borderaxespad=0.2)
    ax.set_title("(a) Coverage", pad=14)
    names = ("low", "mid", "high")
    for ax, key, factor, title, places in ((axes[1], "median_halfwidth_km2", 1, "(b) Half-width (km$^2$)", 1), (axes[2], "median_halfwidth_A", 100, "(c) Half-width (% of $A$)", 0)):
        for hazard in ("flood", "fire"):
            y = [factor * float(next(x[key] for x in precision if x["hazard"] == hazard and x["group"] == g)) for g in names]
            ax.plot(range(3), y, color=hue[hazard], lw=1.6, marker=shape[hazard], ms=5.6, mec="white", mew=0.6, zorder=3)
            above = {("flood", 1): (False, False, True), ("fire", 1): (True, True, False), ("flood", 0): (True, True, True), ("fire", 0): (False, True, False)}[hazard, places]
            for k, v in enumerate(y):
                ax.annotate(f"{v:.{places}f}", (k, v), xytext=(4 if places == 0 and above[k] else 0, 5 if above[k] else -6), textcoords="offset points", ha="center" if not (places == 0 and above[k]) else "left", va="bottom" if above[k] else "top", fontsize=7.5)
        count = [[next(x["events"] for x in precision if x["hazard"] == h and x["group"] == g) for h in ("flood", "fire")] for g in names]
        ax.set_xticks(range(3), [f"{t}\n{a} / {b}" for t, (a, b) in zip(("Low", "Middle", "High"), count)])
        ax.set(xlim=(-0.4, 2.55), xlabel="Predicted share")
        ax.grid(axis="x", visible=False)
        ax.set_title(title, pad=14)
    axes[1].set_ylim(0, 10.4)
    axes[2].set(yscale="log", ylim=(9, 300))
    log_axis(axes[2].yaxis, (10, 20, 50, 100, 200), lambda v: f"{v:g}")
    axes[2].axhline(20, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
    axes[2].annotate("20% tolerance", (0, 20), xycoords=("axes fraction", "data"), xytext=(3, -3), textcoords="offset points", ha="left", va="top", fontsize=7.5)
    fig.tight_layout(w_pad=1.4, rect=(0, 0, 1, 0.94))
    fig.savefig(out / "fig_heldout.pdf")
    fig.savefig(out / "fig_heldout.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--heldout", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    points_figure(args.results, args.out)
    examples_figure(args.results, args.out)
    if args.heldout:
        heldout_figure(args.heldout, args.out)
