"""Evaluate sample budgets, stopping rules and the archived equal-allocation summaries.

All calculations here are exploratory. The first three analyses use development
events. Only equal_budget_comparison.csv uses archived held-out summaries.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

if __package__:
    from . import allocation, archive_paths, planning as p
else:
    import allocation
    import archive_paths
    import planning as p

LOW, HIGH = np.log([p.BUDGETS[0], p.BUDGETS[-1]])
TOL = 0.20
MAPPED = 0.30


def percentage(x):
    return round(100 * np.mean(x), 4) if len(x) and np.isfinite(x).all() else ""


def balanced_budgets(budgets, folds, keys):
    """Spend the same total in each fold, assigning remainder points in anonymous key order."""
    out = np.empty(len(budgets), dtype=int)
    for fold in np.unique(folds):
        ids = sorted(np.flatnonzero(folds == fold), key=lambda i: keys[i])
        base, extra = divmod(int(budgets[ids].sum()), len(ids))
        out[ids] = base
        out[ids[:extra]] += 1
    return out


def budget_probabilities(e, n):
    """Coverage, precision and their intersection at a fixed budget, with A > 0."""
    if e["A"] <= 0:
        raise ValueError("Relative precision requires a positive reference area")
    n1, n2, lo, hi, prob = p.design_distribution(e, n, MAPPED)
    if n1 + n2 != n:
        raise ValueError("Budget exceeds the event population")
    a = e["A"] / e["N"]
    covered = (lo <= a + 1e-12) & (hi >= a - 1e-12)
    met = (hi - lo) / 2 <= TOL * a
    return [prob[covered].sum(), prob[met].sum(), prob[met & covered].sum()]


def planners(events, truth, folds, mapped):
    """Compute predictions on omitted folds. 'own' is an oracle comparator."""
    x = {"P/N": np.log([e["share"] for e in events])}
    if mapped:
        x["H/N"] = np.log([e["H"] / e["N"] for e in events])
        weights = np.array([[e["mapped_pixels"], e["rest_pixels"]] for e in events])
        acc = np.array([[e["mapped_positive"], e["rest_positive"]] for e in events]) / weights
        weights /= weights.sum(axis=1, keepdims=True)
    names = ["common", *x] + (["typical", "own"] if mapped else [])
    estimates = {name: np.empty(len(events)) for name in names}
    for fold in np.unique(folds):
        test = folds == fold
        fit = ~test
        estimates["common"][test] = np.median(truth[fit])
        for name, data in x.items():
            a, b = p.fit_line(data[fit], truth[fit], LOW, HIGH)
            estimates[name][test] = a + b * data[test]
        if mapped:
            for name, q in (("typical", np.median(acc[fit], axis=0)), ("own", acc[test])):
                variance = (weights[test] ** 2 * q * (1 - q) / [MAPPED, 1 - MAPPED]).sum(axis=1)
                area = (weights[test] * q).sum(axis=1)
                n = p.Z**2 * variance / (TOL * area) ** 2
                estimates[name][test] = np.log(np.maximum(1.0, n))
    return {name: np.clip(vals, LOW, HIGH) for name, vals in estimates.items()}


def summarise_predictor(events, target, name, diff, baseline):
    """Verify the fold predictions against the archived factor-of-two scores."""
    hz = events[0]["hazard"]
    label = {
        "common": "one number",
        "own": "formula, own accuracies",
        "typical": "formula, typical accuracies",
    }.get(name, name)
    src, col = (
        ("P/N", "within_factor_two_common_median") if name == "common" else (label, "within_factor_two")
    )
    n = len(events)
    within = np.abs(diff) <= np.log(2) + 1e-12
    usable = np.isfinite(target) & (target > 0)
    if abs(within.mean() - float(baseline[hz, n, src][col])) > 1e-10:
        raise ValueError(f"Recomputed factor-of-two rate differs for {hz}, {n} events, {src}")
    return dict(
        n=n,
        events_H0=sum(e["H"] == 0 for e in events),
        predictor=label,
        within_factor_2=within.sum(),
        within_factor_2_pct=percentage(within),
        under_by_more_than_factor_2=((diff < 0) & ~within).sum(),
        over_by_more_than_factor_2=((diff > 0) & ~within).sum(),
        median_error_factor=round(np.exp(np.median(abs(diff))), 4),
        censored_needs=(~usable).sum(),
        uncensored_n=usable.sum(),
        within_factor_2_uncensored=(within & usable).sum(),
        prediction_at_least_need=(diff >= 0).sum(),
    )


def resampled_groups(groups):
    """Resample linked groups and retain all member events, including multiplicities."""
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(p.SEED)
    for draw in rng.integers(0, len(members), size=(p.BOOTSTRAPS, len(members))):
        yield np.concatenate([members[i] for i in draw])


def budget_analysis(hz, eligible, needs, baseline, out):
    for mapped in (False, True):
        ev = [e for e in eligible if e["A"] > 0 and (not mapped or e["H"] > 0)]
        key = [e["key"] for e in ev]
        fold = np.array([e["fold"] for e in ev])
        linked = np.array([e["linked"] for e in ev])
        if len(set(zip(linked, fold))) != len(set(linked)):
            raise ValueError("Linked group spans folds")
        target = np.array([float(needs[hz, k]["mapped30_tolerance_20"]) for k in key])
        truth = np.log(np.clip(target, p.BUDGETS[0], p.BUDGETS[-1]))
        estimates = planners(ev, truth, fold, mapped)
        budgets = {k: np.ceil(np.exp(v) - 1e-9).astype(int) for k, v in estimates.items()}
        if not mapped:
            budgets["matched"] = balanced_budgets(budgets["P/N"], fold, key)
        scores = {}
        for name, points in budgets.items():
            log_points = estimates[name] if name != "matched" else np.log(points)
            diff = log_points - truth
            if name != "matched":
                predictor = summarise_predictor(ev, target, name, diff, baseline)
                out["planner_comparison"].append(
                    dict(hazard=hz, subset="positive_and_mapped" if mapped else "positive", **predictor)
                )
            if name == "own":
                continue
            scores[name] = np.array([budget_probabilities(e, int(n)) for e, n in zip(ev, points)])
            for group in p.GROUPS:
                idx = np.array([group in ("all", e["group"]) for e in ev])
                cov, met, joint = scores[name][idx].T
                within = np.abs(diff[idx]) <= np.log(2) + 1e-12
                out["budget_check"].append(
                    dict(
                        hazard=hz,
                        subset="positive_mapped" if mapped else "positive",
                        predictor=name,
                        P_share_group=group,
                        events=len(met),
                        within_factor2_pct=round(100 * within.mean(), 3),
                        mean_budget=round(np.mean(points[idx]), 1),
                        median_budget=np.median(points[idx]),
                        mean_coverage_pct=round(100 * cov.mean(), 3),
                        mean_met_reference_pct=round(100 * met.mean(), 3),
                        mean_met_and_covered_pct=round(100 * joint.mean(), 3),
                        events_prob_at_least_half=int(np.sum(met >= 0.5 - 1e-12)),
                        total_budget=points[idx].sum(),
                    )
                )
        if not mapped:
            extra = allocation.designs(estimates["P/N"], truth, fold, key,
                                       np.log([e["share"] for e in ev]), p.fit_line)
            allocation.evaluate(ev, np.exp(estimates["P/N"]), {**budgets, **extra}, scores, out,
                                budget_probabilities, resampled_groups)
            # The following intervals condition on the fitted curves and assigned budgets.
            delta = 100 * (scores["P/N"][:, 1] - scores["matched"][:, 1])
            for group in p.GROUPS:
                idx = np.array([group in ("all", e["group"]) for e in ev])
                d = delta[idx]
                reps = [d[j].mean() for j in resampled_groups(linked[idx])]
                low, high = np.percentile(reps, [2.5, 97.5])
                out["matched_difference"].append(
                    dict(
                        hazard=hz,
                        P_share_group=group,
                        events=len(d),
                        groups=len(set(linked[idx])),
                        curve_minus_matched_pp=round(d.mean(), 4),
                        ci_low_pp=round(low, 4),
                        ci_high_pp=round(high, 4),
                        bootstrap_draws=len(reps),
                    )
                )


def binary_groups(hz, events, cuts):
    """Count assignment changes if probability cutpoints were reused with H/N."""
    pos = [e for e in events if e["A"] > 0]
    both = [e for e in pos if e["H"] > 0]
    binary = [p.share_group(e["H"] / e["N"], cuts) for e in both]
    return dict(
        hazard=hz,
        events=len(events),
        events_H0=sum(e["H"] == 0 for e in events),
        events_A_positive=len(pos),
        events_A_positive_H0=len(pos) - len(both),
        events_A_positive_H_positive=len(both),
        changed_group=sum(e["group"] != b for e, b in zip(both, binary)),
        changed_allocation=sum((e["group"] == "high") != (b == "high") for e, b in zip(both, binary)),
    )


def stopping_draws(e, form, fraction, archived):
    """Return per-survey outcomes under the operational and retrospective criteria."""
    final, _ = p.stopping_draws(e, form, fraction)
    met = final["met"]
    reference = final["half"] <= TOL * (e["A"] / e["N"]) if e["A"] > 0 else np.full(p.SURVEYS, np.nan)
    values = np.column_stack([final["points"], final["cover"], met, reference])
    stored = archived.get((e["key"], form, fraction))
    if stored is not None:
        expected = [float(stored[k]) for k in ("points_mean", "coverage", "share_met")]
        np.testing.assert_allclose(values[:, :3].mean(axis=0), expected, atol=1e-12, rtol=0)
    elif not (form == "yan-su" and fraction == 0.5):
        raise ValueError("Missing baseline survey results")
    return values


def stopping_analysis(hz, events, stored, out):
    archived = {
        (r["event_key"], r["form"], float(r["mapped_share_of_points"])): r
        for r in stored
        if float(r["tolerance"]) == TOL and float(r["missed_hazard"]) == float(r["false_hazard"]) == 0
    }
    for form, prefix in (("limit", "W"), ("yan-su", "Yan_Su")):
        regular = [stopping_draws(e, form, MAPPED, archived) for e in events]
        mixed = [
            stopping_draws(e, form, 0.5, archived) if e["group"] == "high" else r
            for e, r in zip(events, regular)
        ]
        fixed_name = "Table_S23_W30" if form == "limit" else "Yan_Su_30"
        for label, runs in ((fixed_name, regular), (f"Sec_5_{prefix}_30_30_50", mixed)):
            for scope in ("all", "positive", "positive_low", "positive_middle", "positive_high"):
                chosen = [
                    r
                    for e, r in zip(events, runs)
                    if scope == "all" or (e["A"] > 0 and scope in ("positive", "positive_" + e["group"]))
                ]
                n, cov, stop, actual = np.concatenate(chosen).T
                triggered = stop == 1
                out["stopping_comparison"].append(
                    dict(
                        hazard=hz,
                        rule=label,
                        scope=scope,
                        events=len(chosen),
                        simulations_per_event=p.SURVEYS,
                        mean_coverage_pct=percentage(cov),
                        met_vs_estimate_pct=percentage(stop),
                        met_vs_reference_pct=percentage(actual),
                        met_both_pct=percentage(actual * stop),
                        met_vs_reference_given_met_vs_estimate_pct=percentage(actual[triggered]),
                        mean_final_n=round(n.mean(), 4),
                        coverage_given_met_pct=percentage(cov[triggered]),
                        minimum_event_coverage_pct=round(100 * min(r[:, 1].mean() for r in chosen), 4),
                        at_cap_pct=percentage(n == p.LADDER[-1]),
                    )
                )


def low_share_errors(stored, out):
    """Pool low-share floods, retaining the equal number of surveys per event."""
    for err in (0, 0.005, 0.01, 0.02):
        sel = [
            r
            for r in stored
            if r["share_group"] == "low"
            and r["form"] == "limit"
            and float(r["mapped_share_of_points"]) == MAPPED
            and float(r["tolerance"]) == TOL
            and float(r["false_hazard"]) == err
            and float(r["missed_hazard"]) == 0
        ]
        if (
            not sel
            or len({r["event_key"] for r in sel}) != len(sel)
            or any(int(r["surveys"]) != p.SURVEYS for r in sel)
        ):
            raise ValueError("Expected one complete row per low-share event")

        def avg(k):
            return sum(float(r[k]) for r in sel) / len(sel)

        out["low_group"].append(
            dict(
                group="flood_low",
                events=len(sel),
                simulations_per_event=p.SURVEYS,
                false_positive_pct=100 * err,
                met_estimate_pct=round(100 * avg("share_met"), 4),
                coverage_pct=round(100 * avg("coverage"), 4),
                coverage_given_met_pct=round(100 * avg("covered_and_met") / avg("share_met"), 4),
            )
        )


def ratio(a, b):
    return round(100 * a / b, 3) if b else ""


def bounds(values):
    vals = [v for v in values if v != "" and np.isfinite(v)]
    if not vals:
        return "", ""
    return tuple(round(s, 2) for s in np.percentile(vals, [2.5, 97.5]))


def equal_budget(hz, archive, train, out):
    """Fit an equal-allocation curve and score archived medians at 50 and 100 only."""
    x = np.log([float(r["predicted_share"]) for r in train])
    y = np.log(np.clip([float(r["equal_tolerance_20"]) for r in train], p.BUDGETS[0], p.BUDGETS[-1]))
    a, b = p.fit_line(x, y, LOW, HIGH)
    stored = {
        int(r["n"]): r
        for r in p.rows(archive_paths.stored_audit(archive) / "heldout_width_scales.csv")
        if r["method"] == "stratified Wilson" and r["hazard"] == hz
    }
    data = json.loads((archive / f"development_followup/record/registration/rows_{hz}.json").read_text())[
        "rows"
    ]
    events = {r["event"]: r for r in data if r["check"] == "C1" and r["method"] == "event, two-sided"}
    ids = sorted(events)
    share = np.array([events[i]["pred"] / events[i]["pixels"] for i in ids])
    guess = np.exp(np.clip(a + b * np.log(share), LOW, HIGH))
    groups = np.array([events[i]["unit"] for i in ids])
    for n in (50, 100):
        test = {
            r["event"]: r
            for r in data
            if r["check"] == "C2" and r["method"] == "stratified Wilson" and r["n"] == n
        }
        if sorted(test) != ids or any(test[i]["unit"] != events[i]["unit"] for i in ids):
            raise ValueError(f"Inconsistent held-out event keys for {hz}")
        # Stored widths are normalised by P + 1. Convert to reference-relative half-widths.
        relative = np.array([test[i]["width"] * (events[i]["pred"] + 1) / events[i]["true"] for i in ids])
        met = relative <= TOL
        enough = guess <= n
        if (
            met.sum() != int(stored[n]["events_halfwidth_le20_A"])
            or abs(np.median(relative) - float(stored[n]["median_halfwidth_A"])) >= 1e-10
        ):
            raise ValueError(f"Archived summary mismatch for {hz} at {n} points")
        tp, fp = (enough & met).sum(), (enough & ~met).sum()
        fn, tn = (~enough & met).sum(), (~enough & ~met).sum()
        rho = spearmanr(share, relative)[0]
        draws = []
        for sel in resampled_groups(groups):
            pred, actual = enough[sel], met[sel]
            hit = (pred & actual).sum()
            draws.append(
                [ratio(hit, pred.sum()), ratio(hit, actual.sum()), spearmanr(share[sel], relative[sel])[0]]
            )
        ppv, sens, corr = zip(*draws)
        # Do not print degenerate bootstrap intervals at a boundary.
        pl, ph = bounds(ppv) if tp and fp else ("", "")
        sl, sh = bounds(sens) if tp and fn else ("", "")
        rl, rh = bounds(corr)
        out["equal_budget_comparison"].append(
            dict(
                hazard=hz,
                allocation=0.5,
                a=round(np.exp(a), 7),
                b=round(b, 7),
                budget=n,
                minimum_P_share_for_predicted_success=round(np.exp((np.log(n) - a) / b), 7),
                events=len(ids),
                groups=len(set(groups)),
                meets_observed=met.sum(),
                meets_predicted=enough.sum(),
                TP=tp,
                FP=fp,
                FN=fn,
                TN=tn,
                PPV_pct=ratio(tp, tp + fp),
                sensitivity_pct=ratio(tp, tp + fn),
                specificity_pct=ratio(tn, tn + fp),
                rank_corr_P_share_and_relative_width=round(rho, 5),
                PPV_95_low=pl,
                PPV_95_high=ph,
                sensitivity_95_low=sl,
                sensitivity_95_high=sh,
                rank_corr_95_low=rl,
                rank_corr_95_high=rh,
                resamples_without_predicted_success=ppv.count(""),
                resamples_without_observed_success=sens.count(""),
            )
        )


def analyse(archive, results):
    names = (
        "allocation_summary",
        "allocation_events",
        "planner_comparison",
        "budget_check",
        "matched_difference",
        "binary_groups",
        "stopping_comparison",
        "low_group",
        "equal_budget_comparison",
    )
    out = {name: [] for name in names}
    needs = {(r["hazard"], r["event_key"]): r for r in p.rows(results / "points_needed_events.csv")}
    baseline = {
        (r["hazard"], int(r["events"]), r["predictor"]): r for r in p.rows(results / "planning_curve.csv")
    }
    surveys = p.rows(results / "doubling.csv")
    for hz in ("flood", "fire"):
        events = p.load(archive, hz)
        if {e["key"] for e in events if e["A"] > 0} != {k for h, k in needs if h == hz}:
            raise ValueError(f"Development keys in event counts and results differ for {hz}")
        stored = [r for r in surveys if r["hazard"] == hz]
        print(f"{hz}: checking development budgets and stopping rules", flush=True)
        out["binary_groups"].append(binary_groups(hz, events, p.cutpoints(archive, hz)))
        budget_analysis(hz, events, needs, baseline, out)
        stopping_analysis(hz, events, stored, out)
        if hz == "flood":
            low_share_errors(stored, out)
        print(f"{hz}: checking archived equal-allocation medians", flush=True)
        equal_budget(hz, archive, [r for (h, _), r in needs.items() if h == hz], out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="extracted reproducibility archive")
    parser.add_argument(
        "--results", type=Path, help="planning.py outputs (default: planning results in the archive)"
    )
    parser.add_argument("--out", type=Path, required=True, help="new directory for the summary CSVs")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")
    if not args.archive.is_dir():
        parser.error("--archive must be an extracted archive directory")
    try:
        results = args.results or archive_paths.archived_results(args.archive)
        tables = analyse(args.archive, results)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        parser.error(f"check input files: {exc}")
    args.out.mkdir(parents=True)
    for name, rows in tables.items():
        p.write(args.out / f"{name}.csv", rows)
    print(f"Wrote {len(tables)} CSV files to {args.out}")


if __name__ == "__main__":
    main()
