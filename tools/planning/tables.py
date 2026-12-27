"""LaTeX tables of the planning analysis, written from the CSV files of planning.py and diagnostics.py.

    python tables.py --results RESULTS [--diagnostics DIAGNOSTICS] [--grid GRID] --heldout HELDOUT_PRECISION_CSV --out NEW_OR_EXISTING_DIRECTORY

Writes table2.tex and, with --diagnostics, table3.tex (main text) and s30.tex to s31.tex, s21.tex to s25.tex and examples.tex (supplement). HELDOUT_PRECISION_CSV is
development_followup/tables/heldout_precision.csv of this archive. Use --grid with budget_grid.py outputs for s32.tex. Standard library only.
"""
import argparse
import csv
import math
from pathlib import Path
from statistics import median

HAZARDS = (("flood", "Floods"), ("fire", "Burned area"))
GROUPS = (("low", "Low"), ("middle", "Middle"), ("high", "High"), ("all", "All"))
BUDGETS = (25, 50, 100, 200, 400, 800, 1600, 3200, 6400)


def rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def pick(table, **want):
    hit = [r for r in table if all(r[k] == str(v) for k, v in want.items())]
    assert len(hit) == 1, (want, len(hit))
    return hit[0]


def points(value):
    v = float(value)
    return "${<}25$" if v == 0 else "${>}6400$" if math.isinf(v) else f"{v:.0f}"


def pct(value, places=1):
    return f"{100 * float(value):.{places}f}"


def write_tex(path, lines):
    """The attachment verifier compares UTF-8 fragments byte for byte, including LF."""
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def table(path, caption, label, columns, body, size="footnotesize", gap="3.4pt", note=""):
    text = [r"\begin{table}[H]", r"\caption{" + caption + "}", r"\label{" + label + "}", rf"\centering\{size}", rf"\setlength{{\tabcolsep}}{{{gap}}}", rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}", r"\toprule",
            *body, r"\bottomrule", r"\end{tabular}", *([note] if note else []), r"\end{table}"]
    write_tex(path, text)


def matched_rows(summary):
    """Table 3. Predicted budgets, even division and square-root allocation."""
    lines = []
    for hazard, name in HAZARDS:
        if lines:
            lines.append(r"\midrule")
        lines.append(r"\multicolumn{9}{@{}l}{\emph{" + name + r"}} \\")
        for group, label in GROUPS:
            data = [pick(summary, hazard=hazard, P_share_group=group, rule=k)
                    for k in ("matched", "P/N", "sqrt")]
            if len({int(r["events"]) for r in data}) != 1:
                raise ValueError("Unmatched event counts in the budget comparison")
            if group == "all" and len({int(r["total_budget"]) for r in data}) != 1:
                raise ValueError("Unequal point totals in the matched comparison")
            even, full, root = data
            delta, lo, hi = (float(root[k]) for k in ("minus_even_pp", "ci_low_pp", "ci_high_pp"))
            actual = float(root["mean_met_reference_pct"]) - float(even["mean_met_reference_pct"])
            if not math.isclose(actual, delta, abs_tol=0.000002):
                raise ValueError("Square-root contrast differs from the reported probabilities")
            cells = [label, even["events"]]
            cells.extend(f'{int(r["total_budget"]) / int(r["events"]):.0f}' for r in data)
            cells.extend(f'{float(r["mean_met_reference_pct"]):.1f}' for r in data)
            cells.append(rf"${delta:.1f}\,[{lo:.1f}, {hi:.1f}]$".replace("-0.0", "0.0"))
            lines.append(" & ".join(cells) + r" \\")
    return lines


def difference_interval(row):
    delta, lo, hi = (float(row[k]) for k in ("minus_even_pp", "ci_low_pp", "ci_high_pp"))
    return rf"${delta:.1f}\,[{lo:.1f}, {hi:.1f}]$".replace("-0.0", "0.0")


def sensitivity_rows(summary):
    """Table S30. Include all candidate rules at the baseline budget."""
    labels = [
        ("matched", "Even"), ("P/N", "Full"), ("power_0.25", "$g=0.25$"),
        ("sqrt", "Root"), ("power_0.75", "$g=0.75$"),
        *[(f"priority_{k}", f"Priority {k}") for k in (1.5, 2, 2.5, 3)],
        *[(f"price_{h:.2f}", f"Price {h:.2f}") for h in (0.10, 0.25, 0.50)],
        ("price_nested", "Nested 0.25"), ("reference", "Reference"), ("double", "Double"),
    ]
    lines = []
    for hazard, name in HAZARDS:
        if lines:
            lines.append(r"\midrule")
        lines.append(r"\multicolumn{10}{@{}l}{\emph{" + name + r"}} \\")
        for rule, title in labels:
            if rule in ("reference", "priority_1.5", "price_0.10"):
                lines.append(r"\addlinespace[3pt]")
            data = [pick(summary, hazard=hazard, rule=rule, P_share_group=g)
                    for g in ("all", "low", "middle", "high")]
            total = data[0]
            if sum(int(r["total_budget"]) for r in data[1:]) != int(total["total_budget"]):
                raise ValueError("Point counts do not sum across groups")
            cells = [title, total["total_budget"], total["events_at_minimum"]]
            cells.extend(f'{float(total[k]):.1f}' for k in ("mean_coverage_pct", "mean_met_and_covered_pct"))
            cells.extend(f'{float(r["mean_met_reference_pct"]):.1f}' for r in data)
            cells.append(difference_interval(total) if total["minus_even_pp"] else "--")
            lines.append(" & ".join(cells) + r" \\")
    return lines


def budget_rows(summary):
    """Table S31. Use a separate even comparison for each cap."""
    lines = []
    for hazard, name in HAZARDS:
        if lines:
            lines.append(r"\midrule")
        lines.append(r"\multicolumn{8}{@{}l}{\emph{" + name + r"}} \\")
        for mult in (0.25, 0.5, 1, 2, 4):
            suffix = "" if mult == 1 else f"@{mult}"
            data = [pick(summary, hazard=hazard, rule=k+suffix, P_share_group="all")
                    for k in ("matched", "P/N", "sqrt", "price_0.25")]
            if len({int(r["total_budget"]) for r in data[:3]}) != 1:
                raise ValueError("Unequal point totals for even and proportional allocations")
            if int(data[3]["total_budget"]) > int(data[0]["total_budget"]):
                raise ValueError("Price rule exceeded its cap")
            cells = [str(mult), data[0]["total_budget"], data[3]["total_budget"]]
            cells.extend(f'{float(r["mean_met_reference_pct"]):.1f}' for r in data)
            cells.append(difference_interval(data[2]))
            lines.append(" & ".join(cells) + r" \\")
    return lines


def grid_rows(common, detail):
    """Table S32. The five original multiples are already shown in S31."""
    index = {(r["hazard"], float(r["multiple"])): r for r in common}
    levels = sorted({level for _, level in index})
    original = {0.25, 0.5, 1., 2., 4.}
    if len(common) != 60 or len(index) != 60 or len(levels) != 30 or not original.issubset(levels):
        raise ValueError("Expected 30 distinct matched levels per hazard")
    if len(detail) != 51 or {float(r["multiple"]) for r in detail} != {i/100 for i in range(50, 101)}:
        raise ValueError("Expected the 51-level flood grid")
    for r in detail:
        pair = ("flood", float(r["multiple"]))
        if r["hazard"] != "flood" or any(r[k] != v for k, v in index.get(pair, {}).items()):
            raise ValueError("The two grids disagree")
    lines = []
    for level in levels:
        if level in original:
            continue
        cells = [f"{level:.2f}"]
        for hazard, _ in HAZARDS:
            r = index[hazard, level]
            even, root, delta, lo, hi = (float(r[k]) for k in
                ("even_pct", "root_pct", "root_minus_even_pp", "lo_pp", "hi_pp"))
            if not math.isclose(root - even, delta, abs_tol=0.000002):
                raise ValueError("Unmatched probabilities in the budget grid")
            cells.extend([f"{even:.1f}", f"{root:.1f}", rf"${delta:.1f}\,[{lo:.1f}, {hi:.1f}]$"])
        lines.append(" & ".join(cells) + r" \\")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, help="Directory of diagnostic CSVs for Tables 3, S30 and S31")
    parser.add_argument("--grid", type=Path, help="Directory of budget grids for Table S32")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.grid:
        try:
            extra = grid_rows(rows(args.grid / "budget_grid.csv"), rows(args.grid / "flood_detail.csv"))
        except (FileNotFoundError, ValueError, KeyError) as exc:
            parser.error(f"Check budget_grid.py outputs: {exc}")
        write_tex(args.out / "s32.tex", extra)
    if args.diagnostics:
        if not (args.diagnostics / "allocation_summary.csv").is_file():
            parser.error("Regenerate diagnostic CSVs with the current diagnostics.py before creating Table 3")
        summary = rows(args.diagnostics / "allocation_summary.csv")
        lines = matched_rows(summary)
        write_tex(args.out / "s30.tex", sensitivity_rows(summary))
        write_tex(args.out / "s31.tex", budget_rows(summary))
        write_tex(args.out / "table3.tex", lines)
    budget, need, ratio, stop, curve, bias = (rows(args.results / f"{n}.csv") for n in ("summary_by_budget", "points_needed", "points_ratio", "doubling_summary", "planning_curve", "label_error_bias"))
    held, single = rows(args.heldout), [r for r in rows(args.results / "curves.csv") if r["halfwidth_A"]]          # events with A > 0

    def width(hz, form, f, g, n, column):
        return median(float(r[column]) for r in single if (r["hazard"], r["form"], r["mapped_share_of_points"], r["budget"]) == (hz, form, f, str(n)) and g in ("all", r["share_group"]))

    # Table 2 of the main text
    label = {"flood": {"low": r"Low (${<}6.5$\,\%)", "middle": "Middle", "high": r"High (${\ge}16.7$\,\%)", "all": "All"}, "fire": {"low": r"Low (${<}20.5$\,\%)", "middle": "Middle", "high": r"High (${\ge}35.3$\,\%)", "all": "All"}}
    body = [r" & & \multicolumn{2}{c}{With 100 points} & \multicolumn{3}{c}{Points needed for} & Ratio to \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}", r"Predicted share & Events & km$^2$ & \% of $A$ & $\pm$30\,\% & $\pm$20\,\% & $\pm$10\,\% & equal \\", r"\midrule"]
    for k, (hz, name) in enumerate(HAZARDS):
        body += ([r"\midrule"] if k else []) + [rf"\emph{{{name}}} \\"]
        for g, _ in GROUPS:
            b = pick(budget, hazard=hz, form="limit", mapped_share_of_points="0.3", share_group=g, budget=100)
            n = {t: pick(need, hazard=hz, form="limit", mapped_share_of_points="0.3", share_group=g, tolerance=t) for t in ("0.1", "0.2", "0.3")}
            r = pick(ratio, hazard=hz, share_group=g, form="limit", mapped_share_of_points="0.3")
            body.append(f"{label[hz][g]} & {n['0.2']['events']} & {width(hz, 'limit', '0.3', g, 100, 'halfwidth_km2'):.2f} & {pct(b['median_halfwidth_A'], 0)} & {points(n['0.3']['median'])} & {points(n['0.2']['median'])} [{points(n['0.2']['median_ci_low'])}, {points(n['0.2']['median_ci_high'])}] & {points(n['0.1']['median'])} & {float(r['median_ratio']):.2f} \\\\")
    write_tex(args.out / "table2.tex", body)

    # S21 coverage and precision by budget, for the evaluated and the published form
    body = [" & & " + " & ".join(str(b) for b in BUDGETS) + r" \\", r"\midrule"]
    for k, (hz, name) in enumerate(HAZARDS):
        count = pick(budget, hazard=hz, form="limit", mapped_share_of_points="0.3", share_group="all", budget=50)
        for f in ("0.3", "0.5", "0.15"):
            body += ([r"\midrule"] if k or f != "0.3" else []) + [rf"\multicolumn{{11}}{{@{{}}l}}{{\emph{{{name}, {round(100 * float(f))}\,\% of the points in the mapped hazard ({count['events']} events)}}}} \\"]
            for form, short in (("limit", "W"), ("yan-su", "Y")):
                get = [next((r for r in budget if (r["hazard"], r["form"], r["mapped_share_of_points"], r["share_group"], r["budget"]) == (hz, form, f, "all", str(b))), None) for b in BUDGETS]
                if get[0] is None:
                    continue
                body.append(f"{short} & Mean coverage (\\%) & " + " & ".join(pct(r["mean_coverage"]) for r in get) + r" \\")
                body.append(" & Lowest event (\\%) & " + " & ".join(pct(r["minimum_coverage"]) for r in get) + r" \\")
                body.append(" & Median half-width (\\% of $A$) & " + " & ".join(pct(r["median_halfwidth_A"], 0 if float(r["median_halfwidth_A"]) >= 0.0995 else 1) for r in get) + r" \\")
                if form == "limit":
                    body.append(" & Median half-width (km$^2$) & " + " & ".join(f"{width(hz, form, f, 'all', b, 'halfwidth_km2'):.2f}" for b in BUDGETS) + r" \\")
                    body.append(r" & Events with $h_A\le0.20$ & " + " & ".join(r["events_halfwidth_A_le_20"] for r in get) + r" \\")
    table(args.out / "s21.tex", r"Design coverage and half-width by number of points on the development events, nominal level 90\,\% (Section~S5). W: Wilson-type interval as evaluated; Y: published form of \citet{yan2010stratified}. Coverage is exact for each event and averaged over events. Half-widths are medians over the events with $A>0$ (107 floods and 163 fires).",
          "tab:budget", "ll" + "c" * 9, body, "scriptsize", "2.9pt")

    # S22 points needed by allocation, and paired ratios
    body = [r" & & & \multicolumn{5}{c}{Median number of points for a half-width of} & \multicolumn{2}{c}{Above 6400 points} \\", r"\cmidrule(lr){4-8}\cmidrule(l){9-10}",
            r"Predicted share & Events & Mapped & $\pm50$\,\% & $\pm30$\,\% & $\pm20$\,\% & Quartiles, $\pm20$\,\% & $\pm10$\,\% & $\pm20$\,\% & $\pm10$\,\% \\", r"\midrule"]
    for k, (hz, name) in enumerate(HAZARDS):
        body += ([r"\midrule"] if k else []) + [rf"\emph{{{name}}} \\"]
        for g, short in GROUPS:
            for f in ("0.5", "0.3", "0.15"):
                n = {t: pick(need, hazard=hz, form="limit", mapped_share_of_points=f, share_group=g, tolerance=t) for t in ("0.1", "0.2", "0.3", "0.5")}
                a = n["0.2"]
                head = f"{short} & {a['events']}" if f == "0.5" else " & "
                body.append(f"{head} & {round(100 * float(f))}\\,\\% & {points(n['0.5']['median'])} & {points(n['0.3']['median'])} & {points(a['median'])} [{points(a['median_ci_low'])}, {points(a['median_ci_high'])}] & {points(a['lower_quartile'])}--{points(a['upper_quartile'])} & {points(n['0.1']['median'])} & {a['events_above_6400']} & {n['0.1']['events_above_6400']} \\\\")
    table(args.out / "s22a.tex", r"Points needed for a stated half-width relative to the reference area, by share of the points placed in the mapped hazard. Wilson-type interval, development events with $A>0$. Brackets: 95\,\% intervals of the median from resampling linked groups. Needs outside 25 to 6400 points are not extrapolated.",
          "tab:allocation_needed", "lcccccccrr", body, "scriptsize", "3.2pt")
    body = [r" & \multicolumn{3}{c}{Points needed relative to W with equal allocation} & Variance from \\", r"\cmidrule(lr){2-4}", r"Predicted share & W, 30\,\% mapped & W, 15\,\% mapped & Y, equal allocation & the rest (\%) \\", r"\midrule"]
    for k, (hz, name) in enumerate(HAZARDS):
        body += ([r"\midrule"] if k else []) + [rf"\emph{{{name}}} \\"]
        for g, short in GROUPS:
            r = [pick(ratio, hazard=hz, share_group=g, form=form, mapped_share_of_points=f) for form, f in (("limit", "0.3"), ("limit", "0.15"), ("yan-su", "0.5"))]
            cell = lambda x, p: f"{float(x['median_ratio']):.{p}f} [{float(x['ci_low']):.{p}f}, {float(x['ci_high']):.{p}f}] ({x['events_needing_fewer']}/{x['events']})"
            body.append(f"{short} & {cell(r[0], 2)} & {cell(r[1], 2)} & {cell(r[2], 3)} & {pct(r[2]['variance_from_unmapped_stratum'], 0)} \\\\")
    write_tex(args.out / "s22b.tex", [r"\begin{center}", r"\scriptsize\setlength{\tabcolsep}{4.5pt}", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", *body, r"\bottomrule", r"\end{tabular}", r"\end{center}"])

    # S23 stopping rule
    body = [r" & & \multicolumn{2}{c}{Coverage (\%)} & Tolerance & Coverage & \multicolumn{2}{c}{Points used} & Always 1600: \\", r"\cmidrule(lr){3-4}\cmidrule(lr){7-8}", r"Rule and predicted share & Events & mean & lowest & met (\%) & when met (\%) & median & mean & coverage (\%) \\", r"\midrule"]
    for k, (hz, name) in enumerate(HAZARDS):
        for j, (form, f, t, title) in enumerate((("limit", "0.3", "0.2", r"30\,\% mapped, $\pm20$\,\%"), ("limit", "0.5", "0.2", r"50\,\% mapped, $\pm20$\,\%"), ("limit", "0.3", "0.3", r"30\,\% mapped, $\pm30$\,\%"),
                                                 ("yan-su", "0.3", "0.2", r"30\,\% mapped, $\pm20$\,\%, published form"))):
            body += ([r"\midrule"] if k and j == 0 else []) + [rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{name}, {title}}}}} \\"]
            for g, short in GROUPS:
                r = pick(stop, hazard=hz, share_group=g, form=form, mapped_share_of_points=f, tolerance=t, false_hazard="0", missed_hazard="0")
                body.append(f"\\quad {short} & {r['events']} & {pct(r['mean_coverage'])} & {pct(r['minimum_coverage'])} & {pct(r['mean_share_met'], 0)} & {pct(r['coverage_when_met'])} & {float(r['median_points']):.0f} & {float(r['mean_points']):.0f} & {pct(r['mean_coverage_always_1600'])} \\\\")
    table(args.out / "s23a.tex", r"Adding points until the interval is narrow enough: 2000 simulated surveys per development event with the Wilson-type interval and, in the last panel of each hazard, with the published form of \citet{yan2010stratified}. A survey starts with 50 points and doubles the sample until the half-width is within the tolerance relative to the estimated area, at most 1600 points. Coverage refers to the interval at the stop, whether or not the tolerance was met, and is averaged over events; ``coverage when met'' pools the surveys of all events that met the tolerance.",
          "tab:stopping", "lcccccccc", body, "footnotesize", "3.6pt")
    body = [r" & & \multicolumn{4}{c}{Mean coverage at the stop (\%)} & \multicolumn{3}{c}{Expected bias of the area (\%)} \\", r"\cmidrule(lr){3-6}\cmidrule(l){7-9}",
            r" & Correct & \multicolumn{3}{c}{background called hazard} & hazard missed & \multicolumn{3}{c}{background called hazard} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-6}\cmidrule(l){7-9}",
            r"Predicted share & labels & 0.5\,\% & 1\,\% & 2\,\% & 5\,\% & 0.5\,\% & 1\,\% & 2\,\% \\", r"\midrule"]
    for k, (hz, name) in enumerate(HAZARDS):
        body += ([r"\midrule"] if k else []) + [rf"\emph{{{name}}} \\"]
        for g, short in GROUPS:
            cells = [pct(pick(stop, hazard=hz, share_group=g, form="limit", mapped_share_of_points="0.3", tolerance="0.2", false_hazard=a, missed_hazard=b)["mean_coverage"]) for a, b in (("0", "0"), ("0.005", "0"), ("0.01", "0"), ("0.02", "0"), ("0", "0.05"))]
            b = pick(bias, hazard=hz, share_group=g)
            body.append(f"{short} & " + " & ".join(cells) + " & " + " & ".join(pct(b[f"median_relative_bias_{r}"]) for r in ("0.005", "0.01", "0.02")) + r" \\")
    write_tex(args.out / "s23b.tex", [r"\begin{center}", r"\footnotesize\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule", *body, r"\bottomrule", r"\end{tabular}", r"\end{center}"])

    # S24 predictors of the points needed
    title = {"P/N": "$P/N$", "H/N": "$H/N$", "formula, typical accuracies": r"Eq.~(\ref{eq:textbook}), typical", "formula, own accuracies": r"Eq.~(\ref{eq:textbook}), own"}
    body = [r" & & & & \multicolumn{2}{c}{Within factor two (\%)} & \multicolumn{2}{c}{Median factor} & Rank \\", r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}", r"Predictor & Events & $a$ & $b$ & predictor & one number & predictor & one number & corr. \\", r"\midrule"]
    for k, (hz, name) in enumerate(HAZARDS):
        body += ([r"\midrule"] if k else []) + [rf"\emph{{{name}}} \\"]
        for r in (r for r in curve if r["hazard"] == hz):
            a, b = (f"{float(r['constant']):.2f}", f"${float(r['exponent']):.3f}$") if r["constant"] else ("--", "--")
            body.append(f"{title[r['predictor']]} & {r['events']} & {a} & {b} & {pct(r['within_factor_two'])} & {pct(r['within_factor_two_common_median'])} & {float(r['median_factor']):.2f} & {float(r['median_factor_common_median']):.2f} & ${float(r['rank_correlation']):.2f}$ \\\\")
    typical = {hz: pick(curve, hazard=hz, predictor="formula, typical accuracies") for hz, _ in HAZARDS}
    table(args.out / "s24.tex", r"Predicting the points needed for a half-width of 20\,\% before labelling, with 30\,\% of the points in the mapped hazard. Curves are $n=a\,x^{b}$ with $x=P/N$ or $H/N$. ``Within factor two'' and ``median factor'' compare the prediction with the need of each event; the predictions use the other folds only, except the last row. ``One number'' predicts every event by the median need of the other folds. The first row uses all events with $A>0$, the others the events that also have mapped hazard. ``Typical'' and ``own'': the variance formula with median accuracies and with the accuracies of the event. Medians over all these events: "
          + f"{pct(typical['flood']['typical_correct_in_mapped'])}\\,\\% of the mapped hazard correct and {pct(typical['flood']['typical_hazard_in_rest'], 2)}\\,\\% hazard in the rest for floods, {pct(typical['fire']['typical_correct_in_mapped'])} and {pct(typical['fire']['typical_hazard_in_rest'], 2)}\\,\\% for burned area.",
          "tab:predictors", "lcccccccc", body, "footnotesize", "4pt")

    # S25 held-out and development widths with equal allocation
    body = [r" & \multicolumn{2}{c}{Events} & \multicolumn{3}{c}{$h_A$, 50 points} & \multicolumn{3}{c}{$h_A$, 100 points} & \multicolumn{2}{c}{km$^2$, 100 points} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-11}", r"Predicted share & D & H & D & H & H/D & D & H & H/D & D & H \\", r"\midrule"]
    for k, (hz, name) in enumerate(HAZARDS):
        body += ([r"\midrule"] if k else []) + [rf"\emph{{{name}}} \\"]
        for g, short in GROUPS:
            cells = []
            for n in ("50", "100"):
                h = next((r for r in held if (r["hazard"], r["method"], r["n"], r["group"]) == (hz, "stratified Wilson", n, {"middle": "mid"}.get(g, g))), None)
                d = width(hz, "limit", "0.5", g, n, "halfwidth_A")
                cells += [f"{d:.3f}"] + (["--", "--"] if h is None else [f"{float(h['median_halfwidth_A']):.3f}", f"{float(h['median_halfwidth_A']) / d:.2f}"])
            size = [f"{width(hz, 'limit', '0.5', g, 100, 'halfwidth_km2'):.2f}", "--" if h is None else f"{float(h['median_halfwidth_km2']):.2f}"]
            events = pick(need, hazard=hz, form="limit", mapped_share_of_points="0.5", share_group=g, tolerance="0.2")["events"]
            body.append(f"{short} & {events} & {'--' if h is None else h['events']} & " + " & ".join(cells + size) + r" \\")
    table(args.out / "s25.tex", r"Median half-width of the Wilson-type interval on development events (D) and held-out events (H), equal allocation. Development: exact design medians of the events with exact stratum counts and $A>0$. Held-out: stored medians over 200 draws (Table~S18 and the accompanying CSV).",
          "tab:held_dev", "lcccccccccc", body, "footnotesize", "4pt")

    # every stage of the two worked examples, with both forms of the interval, each until it stops
    body = [r" & \multicolumn{2}{c}{Mapped hazard} & \multicolumn{2}{c}{Rest} & Estimate & \multicolumn{2}{c}{Wilson-type} & \multicolumn{2}{c}{Published form} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){7-8}\cmidrule(l){9-10}",
            r"Points & points & hazard & points & hazard & (km$^2$) & interval & \% & interval & \% \\", r"\midrule"]
    previous = None
    for r in rows(args.results / "examples.csv"):
        if r["example"] != previous:
            body += ([r"\midrule"] if previous else []) + [rf"\multicolumn{{10}}{{@{{}}l}}{{\emph{{Example {'1' if previous is None else '2'}: predicted share {pct(r['predicted_share'])}\,\%, {float(r['examined_km2']):.1f}\,km$^2$ examined}}}} \\"]
            places, previous, stopped = (1 if float(r["examined_km2"]) > 100 else 2), r["example"], {"": False, "published_": False}
        cells = []
        for form, share in (("", "halfwidth_of_estimate"), ("published_", "published_halfwidth_of_estimate")):
            cells += ["--", "--"] if stopped[form] else [f"{float(r[form + 'lower_km2']):.{places}f}--{float(r[form + 'upper_km2']):.{places}f}", pct(r[share], 0)]
            stopped[form] = stopped[form] or r[form + "stop"] == "True"
        body.append(f"{r['points']} & {r['points_mapped']} & {r['positive_mapped']} & {r['points_rest']} & {r['positive_rest']} & {float(r['estimate_km2']):.{places}f} & " + " & ".join(cells) + r" \\")
    write_tex(args.out / "examples.tex", [r"\begin{center}", r"\footnotesize\setlength{\tabcolsep}{4.5pt}", r"\begin{tabular}{@{}cccccccccc@{}}", r"\toprule", *body, r"\bottomrule", r"\end{tabular}", r"\end{center}"])


if __name__ == "__main__":
    main()
