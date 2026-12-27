#!/usr/bin/env python3
"""Reproduce the earlier Figure 8 (now Figure 3) and Table S20 from anonymous, saved confirmation summaries.

From the source repository:
  python tools/figure_confirmation.py --tables-root /path/to/ObsFlood_Reproducibility_Materials --out /path/to/new_figure8

Only CSV/JSON summaries are read. No labels, predictions, models or experiment code
are loaded. Precision summaries are exploratory; original coverage CIs are copied
without refitting or re-bootstrap. Requires Python 3.10+ and Matplotlib.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics

if __package__:
    from .planning.archive_paths import stored_audit
else:
    from planning.archive_paths import stored_audit


HAZARDS = ("flood", "fire")
GROUPS = ("low", "mid", "high")
COLORS = {"flood": "#0072B2", "fire": "#D55E00"}
MARKERS = {"flood": "o", "fire": "^"}
NAMES = {"flood": "Floods", "fire": "Burned area"}
SPECIFICATIONS = (
    ("C1", "event, two-sided", 0, "C1  Event interval, no points"),
    ("C2", "stratified Wilson", 50, "C2  Wilson-type, 50 points"),
    ("C2", "stratified Wilson", 100, "Wilson-type, 100 points"),
    ("C2", "difference", 50, "Calibrated difference, 50 points"),
    ("C2", "difference", 100, "Calibrated difference, 100 points"),
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique(rows, key):
    result = {r[key]: r for r in rows}
    check(len(result) == len(rows), f"Duplicate {key}")
    return result


def close(a, b, label):
    check(math.isclose(float(a), float(b), rel_tol=1e-11, abs_tol=1e-11), label)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(root, review_csv=None):
    follow = root / "development_followup"
    files = {
        "cuts": stored_audit(root) / "fixed_development_cuts.csv",
        "coverage": follow / "record/confirmation/summary.csv",
        "s18": follow / "tables/heldout_precision.csv",
        **{h: follow / f"record/registration/rows_{h}.json" for h in HAZARDS},
    }
    for path in files.values():
        check(path.is_file(), f"Missing summary input: {path}")
    cut_rows, aggregate, s18 = (read_csv(files[k]) for k in ("cuts", "coverage", "s18"))
    coverage, precision, tolerance, cuts = [], [], [], {}
    review = read_csv(review_csv) if review_csv else None
    checks = 0
    for hazard in HAZARDS:
        rows = json.loads(files[hazard].read_text())["rows"]
        base = unique([r for r in rows if r["check"] == "C1" and r["method"] == "event, two-sided"], "event")
        check(len(base) == {"flood": 64, "fire": 42}[hazard], "Unexpected confirmation denominator")
        qs = [r for r in cut_rows if r["hazard"] == hazard and r["source"] == "development"]
        check(len(qs) == 3, "Missing development cutpoints")
        pairs = {(float(r["development_cut_low"]), float(r["development_cut_high"])) for r in qs}
        check(len(pairs) == 1, "Inconsistent development cutpoints")
        cuts[hazard] = next(iter(pairs))
        for panel_row, (kind, method, budget, label) in enumerate(SPECIFICATIONS):
            chosen = unique([r for r in rows if (r["check"], r["method"], r["n"]) == (kind, method, budget)], "event")
            check(chosen.keys() == base.keys(), "Coverage event sets differ")
            saved = [r for r in aggregate if (r["hazard"], r["check"], r["method"], int(r["n"])) == (hazard, kind, method, budget)]
            check(len(saved) == 1, "Missing/duplicate registered coverage summary")
            summary = saved[0]
            mean = statistics.mean(r["value"] for r in chosen.values())
            close(mean, summary["mean"], "Coverage summary differs from anonymous event rows")
            check(int(summary["events"]) == len(base), "Coverage denominator mismatch")
            lo, hi = float(summary["lo"]), float(summary["hi"])
            check(0 <= lo <= mean <= hi <= 1, "Invalid original bootstrap interval")
            coverage.append(dict(panel="a", hazard=hazard, check=kind, method=method, budget=budget,
                                 row=panel_row, events=len(base), linked_groups=int(summary["units"]),
                                 coverage=mean, lower_95=lo, upper_95=hi, label=label))
            checks += 1
        points = unique([r for r in rows if (r["check"], r["method"], r["n"]) == ("C2", "stratified Wilson", 100)], "event")
        values = []
        for key, row in base.items():
            point = points[key]
            check((row["hazard"], row["unit"], row["fold"]) == (point["hazard"], point["unit"], point["fold"]),
                  "Event/fold/group join mismatch")
            check(row["true"] > 0 and row["pixels"] > 0, "This figure requires positive reference area")
            group = GROUPS[sum(row["pred"] / row["pixels"] >= cut for cut in cuts[hazard])]
            hw = point["width"] * (row["pred"] + 1)
            values.append(dict(group=group, coverage=point["value"], hp=point["width"],
                               ha=hw / row["true"], km2=hw * 1e-4))
        for group in (*GROUPS, "all"):
            selected = [r for r in values if group == "all" or r["group"] == group]
            record = dict(hazard=hazard, method="stratified Wilson", budget=100, group=group,
                          events=len(selected), median_halfwidth_km2=statistics.median(r["km2"] for r in selected),
                          median_halfwidth_A=statistics.median(r["ha"] for r in selected),
                          median_halfwidth_Pplus1=statistics.median(r["hp"] for r in selected),
                          mean_draw_coverage=statistics.mean(r["coverage"] for r in selected))
            precision.append(record)
            counts = dict(hazard=hazard, method="stratified Wilson", budget=100, group=group, events=len(selected))
            for level in (10, 20, 30, 50):
                counts[f"events_hA_le_{level}pct"] = sum(r["ha"] <= level / 100 for r in selected)
            counts["events_hA_gt_100pct"] = sum(r["ha"] > 1 for r in selected)
            tolerance.append(counts)
            if group != "all":
                saved = [r for r in s18 if (r["hazard"], r["method"], int(r["n"]), r["group"]) == (hazard, "stratified Wilson", 100, group)]
                check(len(saved) == 1, "Missing S18 comparison")
                for field in ("events", "median_halfwidth_km2", "median_halfwidth_A", "median_halfwidth_Pplus1", "mean_draw_coverage"):
                    close(record[field], saved[0][field], f"S18 mismatch: {hazard} {group} {field}")
                    checks += 1
                close(counts["events_hA_le_20pct"], saved[0]["events_halfwidth_le20_A"], "S18 precision count mismatch")
                close(counts["events_hA_gt_100pct"], saved[0]["events_halfwidth_gt100_A"], "S18 wide-interval count mismatch")
                checks += 2
            if review is not None:
                saved = [r for r in review if (r["hazard"], r["method"], int(r["budget"]), r["group"]) == (hazard, "stratified Wilson", 100, group)]
                check(len(saved) == 1, "Missing independent review comparison")
                for level in (10, 20, 30, 50):
                    close(counts[f"events_hA_le_{level}pct"], saved[0][f"ha{level}"], "Independent tolerance mismatch")
                    checks += 1
                close(counts["events_hA_gt_100pct"], saved[0]["ha_gt_1"], "Independent >100% mismatch")
                checks += 1
    provenance = dict(inputs={str(p.relative_to(root)): sha256(p) for p in files.values()},
                      numerical_comparisons_passed=checks, development_cuts=cuts,
                      precision_uncertainty="No confidence interval fitted for exploratory group medians",
                      coverage_uncertainty="Original 95% linked-group bootstrap intervals, unchanged",
                      raw_label_access=False, model_inference=False, training=False)
    if review_csv:
        provenance["independent_review_sha256"] = sha256(review_csv)
    return coverage, precision, tolerance, provenance


def plot(coverage, precision, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FixedFormatter
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.0,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": .6,
                         "xtick.major.width": .6, "ytick.major.width": .6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "axes.labelsize": 8.2, "text.color": "#202020", "axes.labelcolor": "#202020"})
    fig = plt.figure(figsize=(155 / 25.4, 165 / 25.4), facecolor="white")
    fig.text(.035, .965, "a  Prespecified C1/C2 coverage", fontsize=9.4, weight="bold")
    handles = [Line2D([], [], marker=MARKERS[h], color=COLORS[h], ls="", ms=4.3,
                      label=f"{NAMES[h]} ({ {'flood':64, 'fire':42}[h]})") for h in HAZARDS]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.985, .997),
               frameon=False, fontsize=7.8, handletextpad=.45, labelspacing=.35)
    top = fig.add_axes([.365, .57, .595, .345])
    top.set_axisbelow(True)
    top.axhspan(3.56, 4.44, color="#f2f4f5", zorder=0)
    top.grid(axis="x", color="#e1e4e6", lw=.55)
    top.axvline(90, color="#5e6367", ls=(0, (3.2, 2.3)), lw=.9)
    for hazard, dy in (("flood", .13), ("fire", -.13)):
        for row in [r for r in coverage if r["hazard"] == hazard]:
            x, lo, hi = (100 * row[k] for k in ("coverage", "lower_95", "upper_95"))
            top.errorbar(x, 4 - row["row"] + dy, xerr=[[x - lo], [hi - x]],
                         marker=MARKERS[hazard], ms=4.3, color=COLORS[hazard],
                         elinewidth=1.05, capsize=2.1, capthick=.8, lw=0, zorder=3)
    top.set_yticks([4, 3, 2, 1, 0], [r[3] for r in SPECIFICATIONS], fontsize=7.9)
    top.tick_params(axis="y", length=0, pad=5)
    top.spines["left"].set_visible(False)
    top.set_ylim(-.51, 4.51)
    top.set_xlim(65, 100)
    top.set_xticks([65, 70, 75, 80, 85, 90, 95, 100])
    top.set_xlabel("Coverage (%) with original 95% bootstrap interval", labelpad=5)

    fig.text(.035, .47, "Exploratory: 100-point Wilson-type intervals", fontsize=9.4, weight="bold")
    fig.text(.035, .442, "Groups use development cutpoints for predicted share P/N.", fontsize=8.1)
    axes = [fig.add_axes([.10, .13, .35, .25]), fig.add_axes([.61, .13, .35, .25])]
    fig.text(.10, .402, "b  Absolute half-width", fontsize=9.1, weight="bold")
    fig.text(.61, .402, "c  Relative half-width", fontsize=9.1, weight="bold")
    for axis, key, factor in zip(axes, ("median_halfwidth_km2", "median_halfwidth_A"), (1, 100)):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e1e4e6", lw=.6)
        axis.set_xlim(-.35, 2.35)
        axis.spines["left"].set_visible(False)
        for hazard, dx in (("flood", -.065), ("fire", .065)):
            selected = [next(r for r in precision if r["hazard"] == hazard and r["group"] == g) for g in GROUPS]
            x = [i + dx for i in range(3)]
            y = [factor * r[key] for r in selected]
            axis.plot(x, y, color=COLORS[hazard], marker=MARKERS[hazard], ms=4.5, lw=.85)
            for i, (xp, yp) in enumerate(zip(x, y)):
                if key == "median_halfwidth_A" and i == 2:
                    offset = (-6, 7) if hazard == "flood" else (6, -11)
                else:
                    offset = (-3, 7) if hazard == "flood" else (3, 7)
                axis.annotate(f"{yp:.1f}", (xp, yp), xytext=offset, textcoords="offset points",
                              ha="center", color=COLORS[hazard], fontsize=7.4)
        ticklabels = []
        for group, label in zip(GROUPS, ("Low", "Middle", "High")):
            counts = [next(r["events"] for r in precision if r["hazard"] == h and r["group"] == group) for h in HAZARDS]
            ticklabels.append(f"{label}\n{counts[0]} / {counts[1]}")
        axis.set_xticks([0, 1, 2], ticklabels, fontsize=7.7)
        axis.set_xlabel("Predicted-share group", labelpad=5)
        axis.tick_params(axis="y", length=0)
    axes[0].set_ylim(0, 10.3)
    axes[0].set_yticks([0, 2, 4, 6, 8, 10])
    axes[0].set_ylabel("Half-width (km²)", labelpad=5)
    axes[1].set_yscale("log")
    axes[1].set_ylim(10, 260)
    axes[1].yaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 200]))
    axes[1].yaxis.set_major_formatter(FixedFormatter(["10", "20", "50", "100", "200"]))
    axes[1].minorticks_off()
    axes[1].set_ylabel("Half-width / A (%)", labelpad=5)
    axes[1].axhline(20, color="#5e6367", ls=(0, (3.2, 2.3)), lw=.8, zorder=0)
    fig.text(.035, .038, "Counts below groups: floods / burned area. Panel c uses a logarithmic scale.", fontsize=7.5)
    fig.text(.035, .014, "Dashed lines: 90% nominal coverage (a); illustrative 20% half-width tolerance (c).", fontsize=7.5)
    fig.canvas.draw()
    # Export at the stated physical size; do not use bbox_inches='tight'.
    fig.savefig(out / "fig_confirmation.pdf", metadata={"Title": "Held-out coverage and exploratory Wilson precision", "Creator": "figure_confirmation.py / Matplotlib", "CreationDate": None, "ModDate": None})
    fig.savefig(out / "fig_confirmation.png", dpi=400)
    plt.close(fig)
    return dict(width_mm=155, height_mm=165, png_dpi=400, matplotlib=matplotlib.__version__,
                smallest_text_pt=7.4, relative_width_axis="logarithmic, reference area A denominator")


CAPTION = r"""Held-out evaluation and exploratory precision analysis. (a) Prespecified C1 event coverage for the two-sided interval without new labels, and C2 mean draw coverage for the Wilson-type and calibrated difference intervals at 50 and 100 points. C2 first averages over 200 samples within each event and then over events. Error bars are the original 95% bootstrap intervals obtained by resampling linked groups; the vertical dashed line is the nominal 90% level. (b,c) Exploratory analysis of the stored 100-point Wilson-type results, grouped by predicted share P/N using fixed development cutpoints: 0.06513 and 0.16729 for floods, and 0.20529 and 0.35338 for burned area. Equality enters the higher group. Points show the median across events of the event-specific median half-width, expressed in km² (b) and relative to reference area A (c, logarithmic scale). The horizontal dashed line is an illustrative 20% tolerance, not a registered precision criterion. Counts below groups are flood / burned-area events. No new uncertainty intervals are assigned to these exploratory medians. All areas refer to the original scored pixel observations, which may include repeated locations; no held-out labels were reopened. C3 is reported in Table 2."""


def latex_table(rows):
    lines = [r"\begin{table}[t]", r"\caption{Exploratory tolerance sensitivity for 100-point Wilson-type intervals on held-out events. Groups use the fixed development predicted-share cutpoints of Table~S16. Each entry is the number of events whose median half-width meets the stated condition relative to reference area $A$. The tolerances are illustrative; all held-out events have $A>0$. Counts use unrounded values.}",
             r"\label{tab:tolerance_sensitivity}", r"\centering\small", r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
             r"Hazard & Group & Events & $h_A\le .10$ & $h_A\le .20$ & $h_A\le .30$ & $h_A\le .50$ & $h_A>1$ \\", r"\midrule"]
    for index, row in enumerate(rows):
        if index == 4:
            lines.append(r"\midrule")
        values = [NAMES[row["hazard"]] if index % 4 == 0 else "", {"low": "Low", "mid": "Middle", "high": "High", "all": "All"}[row["group"]], str(row["events"])]
        values += [str(row[f"events_hA_le_{n}pct"]) for n in (10, 20, 30, 50)]
        values += [str(row["events_hA_gt_100pct"])]
        lines.append(" & ".join(values) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-root", type=Path, required=True, help="Root of the extracted manuscript attachment")
    parser.add_argument("--out", type=Path, required=True, help="New output directory for Figure 8 and Table S20")
    parser.add_argument("--review-csv", type=Path, help="optional independently generated review_precision.csv comparison")
    args = parser.parse_args()
    root, out = args.tables_root.resolve(), args.out.resolve()
    try:
        coverage, precision, tolerance, provenance = collect(root, args.review_csv)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(f"check input files: {exc}")
    out.mkdir(parents=True, exist_ok=False)
    provenance.update(plot(coverage, precision, out))
    write_csv(out / "figure8_coverage.csv", coverage)
    write_csv(out / "figure8_precision.csv", precision)
    write_csv(out / "precision_tolerance_s20.csv", tolerance)
    (out / "precision_tolerance_s20.tex").write_text(latex_table(tolerance), encoding="utf-8")
    (out / "figure8_caption.txt").write_text(CAPTION + "\n", encoding="utf-8")
    provenance.update(python=platform.python_version(), script_sha256=sha256(Path(__file__)), status="verified")
    provenance["outputs"] = {p.name: sha256(p) for p in out.iterdir() if p.name in {
        "fig_confirmation.pdf", "fig_confirmation.png", "figure8_coverage.csv", "figure8_precision.csv",
        "precision_tolerance_s20.csv", "precision_tolerance_s20.tex", "figure8_caption.txt"}}
    (out / "validation.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "verified", "numerical_comparisons": provenance["numerical_comparisons_passed"],
                      "figure_mm": [155, 165], "tolerance_rows": len(tolerance)}, indent=2))


if __name__ == "__main__":
    main()
