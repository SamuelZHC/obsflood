"""How many reference points does a mapped flood or burned area need, and where should they go?

Post hoc analysis of development events. Input: the anonymous stratum counts and the two stored development
cutpoints of this archive. No image, label array or model is read, and no held-out result is used.

    python planning.py --archive ARCHIVE --out NEW_DIRECTORY [--jobs 4]
"""
import argparse
import csv
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

if __package__:
    from . import archive_paths
else:
    import archive_paths

Z = stats.norm.ppf(0.95)
BUDGETS = (25, 50, 100, 200, 400, 800, 1600, 3200, 6400)
SHARES = (0.50, 0.30, 0.15)                    # share of the points placed in the mapped hazard
TOLERANCES = (0.10, 0.20, 0.30, 0.50)
GROUPS = ("all", "low", "middle", "high")
KM2 = 1e-4                                     # area of one 10 m pixel
FIELDS = "N A P H mapped_pixels mapped_positive rest_pixels rest_positive".split()
SEED, EXAMPLE_SEED, BOOTSTRAPS, SURVEYS = 20261227, 20261120, 2000, 2000
LADDER = (50, 100, 200, 400, 800, 1600)


def rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, table):
    with open(path, "w", newline="") as handle:
        out = csv.DictWriter(handle, fieldnames=list(table[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(table)


def cutpoints(archive, hazard):
    """Terciles of P/N over all development events, as stored for the earlier analyses."""
    stored = rows(archive_paths.stored_audit(archive) / "fixed_development_cuts.csv")
    cuts = {(float(r["development_cut_low"]), float(r["development_cut_high"])) for r in stored if r["hazard"] == hazard}
    assert len(cuts) == 1
    return cuts.pop()


def share_group(share, cuts):
    """Allow for rounding in stored shares at the two cutpoints."""
    return ("low", "middle", "high")[sum(share * (1 + 1e-6) >= c for c in cuts)]


def load(archive, hazard):
    """Eligible development events in file order, counted on the original observations."""
    out, cuts = [], cutpoints(archive, hazard)
    for r in rows(Path(archive) / f"development_followup/support_{hazard}/development_unique_support.csv"):
        if r["status"] != "ok":
            continue
        e = {k: float(r[k + "_original"]) for k in FIELDS}
        assert e["mapped_pixels"] + e["rest_pixels"] == e["N"]
        assert e["mapped_positive"] + e["rest_positive"] == e["A"]
        e.update(hazard=hazard, event=len(out), key=r["event_key"], linked=r["group_key"], fold=int(r["fold"]), share=e["P"] / e["N"])
        e["group"] = share_group(e["share"], cuts)
        out.append(e)
    return out


# ------------------------------------------------------------------ design and intervals
def allocate(e, n, f):
    """floor(f n) points in the mapped hazard, the rest elsewhere; a stratum smaller than its share is taken whole."""
    mapped, rest = int(e["mapped_pixels"]), int(e["rest_pixels"])
    n1 = min(int(np.floor(n * f + 1e-9)), mapped)
    n2 = min(n - n1, rest)
    return min(n - n2, mapped), n2


def limits(p, n, g):
    centre, scale = p + g * g / (2 * n), 1 + g * g / n
    radius = g * np.sqrt(p * (1 - p) / n + g * g / (4 * n * n))
    lower = np.where(p == 0, 0.0, (centre - radius) / scale)
    upper = np.where(p == 1, 1.0, (centre + radius) / scale)
    return np.clip(lower, 0, 1), np.clip(upper, 0, 1)


def critical(live, variance, shape):
    num = den = 0.0
    for (w, _, _), v in zip(live, variance):
        num, den = num + w * w * v, den + w * np.sqrt(v)
    return Z * np.where(den > 0, np.sqrt(num) / np.where(den > 0, den, 1), 1.0) * np.ones(shape)


def interval(e, n1, n2, x1, x2, form="limit", steps=60):
    """Bounds of the hazard share of N. form: 'limit' (evaluated variant) or 'yan-su'. A census stratum is known."""
    x1, x2 = np.broadcast_arrays(np.asarray(x1, float), np.asarray(x2, float))
    known, live = np.zeros(x1.shape), []
    for size, x, n in ((e["mapped_pixels"], x1, n1), (e["rest_pixels"], x2, n2)):
        if size == 0:
            continue
        w = size / e["N"]
        if n >= size:
            known = known + w * x / n
        else:
            live.append((w, x / n, n))
    ends = []
    for side in (0, 1):
        if not live:
            ends.append(known)
            continue
        if form == "yan-su":
            g = critical(live, [p * (1 - p) / n for _, p, n in live], x1.shape)
        else:                                  # variance evaluated at the Wilson limit itself, solved by bisection
            low, high = np.full(x1.shape, Z * (1 - 1e-12) / np.sqrt(len(live))), np.full(x1.shape, Z)
            for _ in range(steps):
                g = (low + high) / 2
                at = [limits(p, n, g)[side] for _, p, n in live]
                below = g < critical(live, [a * (1 - a) / n for a, (_, _, n) in zip(at, live)], x1.shape)
                low, high = np.where(below, g, low), np.where(below, high, g)
            g = (low + high) / 2
        ends.append(known + sum(w * limits(p, n, g)[side] for w, p, n in live))
    return np.clip(ends[0], 0, 1), np.clip(ends[1], 0, 1)


def support(total, positive, n):
    """Hypergeometric counts holding all but 1e-9 of the probability."""
    if n == 0 or total == 0:
        return np.zeros(1), np.ones(1)
    law = stats.hypergeom(int(total), int(positive), int(n))
    k = np.arange(int(max(law.ppf(5e-10), 0)), int(law.ppf(1 - 5e-10)) + 1)
    return k.astype(float), law.pmf(k)


def design_distribution(e, n, f, form="limit"):
    """Return the allocation, interval endpoints and normalised hypergeometric weights."""
    n1, n2 = allocate(e, n, f)
    k1, q1 = support(e["mapped_pixels"], e["mapped_positive"], n1)
    k2, q2 = support(e["rest_pixels"], e["rest_positive"], n2)
    lower, upper = interval(e, n1, n2, k1[:, None], k2[None, :], form, 60 if n <= 400 else 40)
    q = np.outer(q1, q2)
    return n1, n2, lower, upper, q / q.sum()


def design(e, n, f, form="limit"):
    """Design coverage and median half-width (smallest width with cumulative probability of one half)."""
    n1, n2, lower, upper, q = design_distribution(e, n, f, form)
    a, tol, half = e["A"] / e["N"], 1e-12, ((upper - lower) / 2).ravel()
    order = np.argsort(half, kind="stable")
    median = half[order][np.searchsorted(np.cumsum(q.ravel()[order]), 0.5 - 1e-12)]
    return n1, n2, float(q[(lower <= a + tol) & (upper >= a - tol)].sum()), float(median * e["N"])


def curves(e):
    table = []
    for form, shares in (("limit", SHARES), ("yan-su", SHARES[:2])):
        for f in shares:
            for n in BUDGETS:
                n1, n2, coverage, half = design(e, n, f, form)
                table.append(dict(hazard=e["hazard"], event=e["event"], event_key=e["key"], linked_group=e["linked"], fold=e["fold"],
                                  predicted_share=e["share"], share_group=e["group"], form=form, mapped_share_of_points=f, budget=n,
                                  points_mapped=n1, points_rest=n2, coverage=coverage, halfwidth_pixels=half,
                                  halfwidth_P=half / (e["P"] + 1), halfwidth_A=half / e["A"] if e["A"] > 0 else "", halfwidth_km2=half * KM2))
    return table


# ------------------------------------------------------------------ adding points until the interval is narrow enough
def draw_more(e, rng, x, taken, new, surveys):
    """Extend nested samples without replacement from `taken` to `new` points per stratum."""
    out = []
    for h, (size, positive) in enumerate(((e["mapped_pixels"], e["mapped_positive"]), (e["rest_pixels"], e["rest_positive"]))):
        add = new[h] - taken[h]
        assert add >= 0
        left, good = int(size - taken[h]), (positive - x[h]).astype(int)
        out.append(x[h] + (rng.hypergeometric(good, left - good, add, surveys) if add else 0))
    return out


def estimate(e, x, n):
    return sum(size / e["N"] * x[h] / n[h] for h, size in enumerate((e["mapped_pixels"], e["rest_pixels"])) if n[h])


def stopping_draws(e, form="limit", f=0.30, tolerance=0.20, false_hazard=0.0, missed=0.0):
    """Simulate nested surveys and retain each first stop plus coverage at the fixed cap."""
    rng = np.random.default_rng([SEED, 0 if e["hazard"] == "flood" else 1, e["event"]])
    true, x, taken, done, a = [np.zeros(SURVEYS)] * 2, [np.zeros(SURVEYS)] * 2, (0, 0), np.zeros(SURVEYS, bool), e["A"] / e["N"]
    final = {k: np.full(SURVEYS, np.nan) for k in ("points", "cover", "half", "met")}
    for n in LADDER:
        new = allocate(e, n, f)
        grown = draw_more(e, rng, true, taken, new, SURVEYS)
        if false_hazard or missed:             # labels of the added points only; earlier labels are kept
            x = [x[h] + rng.binomial((grown[h] - true[h]).astype(int), 1 - missed)
                 + rng.binomial((new[h] - taken[h] - grown[h] + true[h]).astype(int), false_hazard) for h in (0, 1)]
        else:
            x = grown
        true, taken = grown, new
        lower, upper = interval(e, *new, *x, form=form, steps=40)
        half, cover = (upper - lower) / 2, (lower <= a + 1e-12) & (upper >= a - 1e-12)
        narrow = half <= tolerance * estimate(e, x, new)
        now = ~done & (narrow | (n == LADDER[-1]))
        for k, v in (("points", float(sum(new))), ("cover", cover), ("half", half), ("met", narrow)):
            final[k] = np.where(now, v, final[k])
        done = done | now
    return final, cover


def doubling(e, form="limit", f=0.30, tolerance=0.20, false_hazard=0.0, missed=0.0):
    final, cover = stopping_draws(e, form, f, tolerance, false_hazard, missed)
    a = e["A"] / e["N"]
    met = final["met"] == 1
    return dict(hazard=e["hazard"], event=e["event"], event_key=e["key"], share_group=e["group"], form=form, mapped_share_of_points=f, tolerance=tolerance,
                false_hazard=false_hazard, missed_hazard=missed, surveys=SURVEYS, coverage=float(final["cover"].mean()), coverage_always_1600=float(cover.mean()), share_met=float(met.mean()),
                covered_and_met=float((met & (final["cover"] == 1)).mean()), points_median=float(np.median(final["points"])),
                points_mean=float(final["points"].mean()), halfwidth_A_median=float(np.median(final["half"]) / a) if a > 0 else "")


def example(e, k, name):
    """One simulated survey with the doubling rule; every stage is kept until both forms of the interval have stopped."""
    rng = np.random.default_rng([EXAMPLE_SEED, k])
    x, taken, table = [np.zeros(1)] * 2, (0, 0), []
    for n in LADDER:
        new = allocate(e, n, 0.30)
        x, taken = draw_more(e, rng, x, taken, new, 1), new
        lower, upper = (float(v[0]) * e["N"] * KM2 for v in interval(e, *new, *x))
        lower_y, upper_y = (float(v[0]) * e["N"] * KM2 for v in interval(e, *new, *x, form="yan-su"))
        centre = float(estimate(e, x, new)[0]) * e["N"] * KM2
        table.append(dict(example=name, event_key=e["key"], share_group=e["group"], predicted_share=e["share"], examined_km2=e["N"] * KM2,
                          probability_sum_km2=e["P"] * KM2, mapped_km2=e["H"] * KM2, reference_km2=e["A"] * KM2, points=sum(new),
                          points_mapped=new[0], positive_mapped=int(x[0][0]), points_rest=new[1], positive_rest=int(x[1][0]),
                          estimate_km2=centre, lower_km2=lower, upper_km2=upper, halfwidth_km2=(upper - lower) / 2,
                          halfwidth_of_estimate=(upper - lower) / 2 / centre if centre else "", stop=(upper - lower) / 2 <= 0.20 * centre,
                          published_lower_km2=lower_y, published_upper_km2=upper_y, published_halfwidth_of_estimate=(upper_y - lower_y) / 2 / centre if centre else "",
                          published_stop=(upper_y - lower_y) / 2 <= 0.20 * centre))
        if any(r["stop"] for r in table) and any(r["published_stop"] for r in table):
            break
    return table


def second_example(floods):
    """Low-share flood with a non-empty mapped stratum and the median reference share (lower median)."""
    pool = sorted((e for e in floods if e["group"] == "low" and e["mapped_pixels"] > 0), key=lambda e: (e["A"] / e["N"], e["event"]))
    return pool[(len(pool) - 1) // 2]


# ------------------------------------------------------------------ summaries
def needed(widths, tolerance):
    """Budget at which the median half-width meets the tolerance (log-log interpolation; 0 below 25, inf above 6400)."""
    b, w = np.asarray(BUDGETS, float), np.asarray(widths, float)
    ok = w <= tolerance
    if ok[0]:
        return 0.0
    if not ok.any():
        return np.inf
    j = int(np.argmax(ok))
    t = (np.log(w[j - 1]) - np.log(tolerance)) / (np.log(w[j - 1]) - np.log(w[j])) if w[j] > 0 else 1.0
    return float(np.exp(np.log(b[j - 1]) + t * (np.log(b[j]) - np.log(b[j - 1]))))


def quantile(values, q):
    v = np.sort(np.asarray(values, float))
    k = q * (len(v) - 1)
    lo, hi = v[int(np.floor(k))], v[int(np.ceil(k))]
    return float(lo if lo == hi else hi if np.isinf(hi) else lo + (hi - lo) * (k - np.floor(k)))


def bootstrap(values, linked, seed):
    """95 % percentile interval of the median, resampling linked groups."""
    rng, names = np.random.default_rng(seed), sorted(set(linked))
    member = {g: [v for v, l in zip(values, linked) if l == g] for g in names}
    reps = [quantile([v for j in rng.integers(0, len(names), len(names)) for v in member[names[j]]], 0.5) for _ in range(BOOTSTRAPS)]
    return quantile(reps, 0.025), quantile(reps, 0.975)


def fit_line(x, y, lower, upper):
    """Censored median regression y = a + b x; needs and predictions limited to the range of budgets.
    Exact: an optimal line passes through two events, so all these lines are compared."""
    i, j = np.triu_indices(len(x), 1)
    i, j = i[x[i] != x[j]], j[x[i] != x[j]]
    b = (y[j] - y[i]) / (x[j] - x[i])
    a = y[i] - b * x[i]
    k = int(np.argmin(np.abs(y - np.clip(a[:, None] + b[:, None] * x, lower, upper)).sum(1)))
    return a[k], b[k]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be a positive integer")
    if args.out.exists():
        parser.error("--out must point to a new directory")
    try:
        events = {hz: load(args.archive, hz) for hz in ("flood", "fire")}
    except (FileNotFoundError, ValueError, KeyError) as exc:
        parser.error(f"check input files: {exc}")
    args.out.mkdir(parents=True)
    everything = events["flood"] + events["fire"]

    # 0. The function reproduces the stored design results of the archive at 50 and 100 points, equal allocation.
    worst, compared = np.zeros(2), 0
    with ProcessPoolExecutor(args.jobs) as pool:
        table = [r for part in pool.map(curves, everything, chunksize=4) for r in part]
        settings = [("limit", 0.30, 0.20, 0, 0), ("limit", 0.50, 0.20, 0, 0), ("limit", 0.30, 0.30, 0, 0), ("limit", 0.30, 0.20, 0.005, 0), ("limit", 0.30, 0.20, 0.01, 0),
                    ("limit", 0.30, 0.20, 0.02, 0), ("limit", 0.30, 0.20, 0, 0.05), ("yan-su", 0.30, 0.20, 0, 0)]
        stopping = [r for s in settings for r in pool.map(doubling, everything, *([v] * len(everything) for v in s), chunksize=8)]
    at = {(r["hazard"], r["event_key"], r["form"], r["mapped_share_of_points"], r["budget"]): r for r in table}
    for hz in events:
        for r in rows(args.archive / f"development_followup/wilson_{hz}/event_intervals.csv"):
            if r["arm"] != "original":
                continue
            mine = at[hz, r["event_key"], "limit", 0.50, int(r["budget"])]
            assert (mine["points_mapped"], mine["points_rest"]) == (int(r["points_mapped"]), int(r["points_rest"]))
            worst = np.maximum(worst, (abs(mine["coverage"] - float(r["coverage"])), abs(mine["halfwidth_pixels"] / float(r["median_halfwidth_pixels"]) - 1)))
            compared += 1
    assert worst.max() < 1e-8

    write(args.out / "curves.csv", table)
    write(args.out / "doubling.csv", stopping)

    budget_table, need_table, ratio_table, stop_table, fit_table, bias_table, need = [], [], [], [], [], [], {}
    for hz, ev in events.items():
        for form, shares in (("limit", SHARES), ("yan-su", SHARES[:2])):
            for f in shares:
                for g in GROUPS:
                    sel = [e for e in ev if g in ("all", e["group"])]
                    pos = [e for e in sel if e["A"] > 0]
                    get = lambda e, n: at[hz, e["key"], form, f, n]
                    for n in BUDGETS:
                        cov, ha = np.array([get(e, n)["coverage"] for e in sel]), np.array([get(e, n)["halfwidth_A"] for e in pos])
                        budget_table.append(dict(hazard=hz, form=form, mapped_share_of_points=f, share_group=g, budget=n, events=len(sel), events_with_reference_area=len(pos),
                                                 mean_coverage=cov.mean(), minimum_coverage=cov.min(), events_coverage_below_85=int((cov < 0.85).sum()),
                                                 median_halfwidth_P=np.median([get(e, n)["halfwidth_P"] for e in sel]), median_halfwidth_A=np.median(ha),
                                                 median_halfwidth_km2=np.median([get(e, n)["halfwidth_km2"] for e in sel]),
                                                 **{f"events_halfwidth_A_le_{round(100 * t)}": int((ha <= t).sum()) for t in TOLERANCES}))
                    for t in TOLERANCES:
                        values = [needed([get(e, n)["halfwidth_A"] for n in BUDGETS], t) for e in pos]
                        need[hz, form, f, g, t] = dict(zip([e["key"] for e in pos], values))
                        low, high = bootstrap(values, [e["linked"] for e in pos], SEED) if form == "limit" and t == 0.20 else ("", "")
                        need_table.append(dict(hazard=hz, form=form, mapped_share_of_points=f, share_group=g, tolerance=t, events=len(pos), linked_groups=len({e["linked"] for e in pos}),
                                               lower_quartile=quantile(values, 0.25), median=quantile(values, 0.5), upper_quartile=quantile(values, 0.75),
                                               median_ci_low=low, median_ci_high=high, events_below_25=sum(v == 0 for v in values), events_above_6400=int(np.isinf(values).sum())))
        for g in GROUPS:                       # paired ratio of the points needed: another design against equal allocation
            for form, f in (("limit", 0.30), ("limit", 0.15), ("yan-su", 0.50)):
                a, b = need[hz, form, f, g, 0.20], need[hz, "limit", 0.50, g, 0.20]
                keys = [k for k in a if 0 < a[k] < np.inf and 0 < b[k] < np.inf]
                linked = {e["key"]: e["linked"] for e in ev}
                ratio = [a[k] / b[k] for k in keys]
                low, high = bootstrap(ratio, [linked[k] for k in keys], SEED)
                sel = [e for e in ev if g in ("all", e["group"])]
                part = []
                for e in sel:                  # sampling variance that comes from the stratum the map calls background
                    v = [(e[k + "_pixels"] / e["N"]) ** 2 * p * (1 - p) / share for k, share in (("mapped", f), ("rest", 1 - f)) if e[k + "_pixels"] for p in [e[k + "_positive"] / e[k + "_pixels"]]]
                    if e["mapped_pixels"] and sum(v):
                        part.append(v[1] / sum(v))
                ratio_table.append(dict(hazard=hz, share_group=g, form=form, mapped_share_of_points=f, compared_with="limit, 0.50", events=len(keys), median_ratio=quantile(ratio, 0.5), ci_low=low, ci_high=high,
                                        events_needing_fewer=sum(r < 1 for r in ratio), variance_from_unmapped_stratum=np.median(part)))
            for form, f, t, false_hazard, missed in settings:
                s = [r for r in stopping if (r["hazard"], r["form"], r["mapped_share_of_points"], r["tolerance"], r["false_hazard"], r["missed_hazard"]) == (hz, form, f, t, false_hazard, missed) and g in ("all", r["share_group"])]
                col = lambda k: np.array([r[k] for r in s if r[k] != ""], float)
                stop_table.append(dict(hazard=hz, share_group=g, form=form, mapped_share_of_points=f, tolerance=t, false_hazard=false_hazard, missed_hazard=missed, events=len(s), mean_coverage=col("coverage").mean(), minimum_coverage=col("coverage").min(),
                                       mean_coverage_always_1600=col("coverage_always_1600").mean(), mean_share_met=col("share_met").mean(), events_coverage_below_85=int((col("coverage") < 0.85).sum()), coverage_when_met=col("covered_and_met").sum() / col("share_met").sum(),
                                       median_points=np.median(col("points_median")), mean_points=col("points_mean").mean(), median_halfwidth_A=np.median(col("halfwidth_A_median"))))
        # planning curve, for the probability share P/N and for the share H/N of a map without probabilities
        lower, upper = np.log(BUDGETS[0]), np.log(BUDGETS[-1])
        for name, keep in (("P/N", lambda e: e["A"] > 0), ("P/N", lambda e: e["A"] > 0 and e["mapped_pixels"] > 0), ("H/N", lambda e: e["A"] > 0 and e["mapped_pixels"] > 0)):
            pos = [e for e in ev if keep(e)]
            x = np.log([e["share"] if name == "P/N" else e["mapped_pixels"] / e["N"] for e in pos])
            y = np.log(np.clip([need[hz, "limit", 0.30, "all", 0.20][e["key"]] for e in pos], BUDGETS[0], BUDGETS[-1]))
            fold = np.array([e["fold"] for e in pos])
            a, b = fit_line(x, y, lower, upper)
            curve, common = np.zeros(len(y)), np.zeros(len(y))
            for k in sorted(set(fold)):
                t = fit_line(x[fold != k], y[fold != k], lower, upper)
                curve[fold == k], common[fold == k] = np.clip(t[0] + t[1] * x[fold == k], lower, upper), np.median(y[fold != k])
            fit_table.append(dict(hazard=hz, predictor=name, events=len(y), folds=len(set(fold)), constant=float(np.exp(a)), exponent=float(b), smallest_share=float(np.exp(x.min())), largest_share=float(np.exp(x.max())),
                                  within_factor_two=float((np.abs(y - curve) <= np.log(2) + 1e-12).mean()), within_factor_two_common_median=float((np.abs(y - common) <= np.log(2) + 1e-12).mean()),
                                  median_factor=float(np.exp(np.median(np.abs(y - curve)))), median_factor_common_median=float(np.exp(np.median(np.abs(y - common)))), rank_correlation=float(stats.spearmanr(x, y)[0]),
                                  typical_correct_in_mapped="", typical_hazard_in_rest=""))
        # A12. the variance formula of stratified sampling, with typical map accuracies or with the event's own
        part = lambda e, k: e[k + "_positive"] / e[k + "_pixels"] if e[k + "_pixels"] else np.nan
        w = np.array([[e["mapped_pixels"] / e["N"], e["rest_pixels"] / e["N"]] for e in pos])
        p = np.array([[part(e, "mapped"), part(e, "rest")] for e in pos])
        guess = np.array([np.nanmedian(p[fold != k], axis=0) for k in fold])
        for name, q in (("formula, typical accuracies", guess), ("formula, own accuracies", p)):
            q = np.where(w > 0, q, 0)
            with np.errstate(divide="ignore"):
                x = np.log(Z**2 * (w**2 * q * (1 - q) / (0.30, 0.70)).sum(1) / (0.20 * (w * q).sum(1)) ** 2)
            miss = np.abs(y - np.clip(x, lower, upper))
            typical = np.nanmedian(p, axis=0) if name.endswith("typical accuracies") else ("", "")
            fit_table.append(dict(hazard=hz, predictor=name, events=len(y), folds=len(set(fold)), constant="", exponent="", smallest_share="", largest_share="",
                                  within_factor_two=float((miss <= np.log(2) + 1e-12).mean()), within_factor_two_common_median=fit_table[-1]["within_factor_two_common_median"],
                                  median_factor=float(np.exp(np.median(miss))), median_factor_common_median=fit_table[-1]["median_factor_common_median"], rank_correlation=float(stats.spearmanr(np.clip(x, lower, upper), y)[0]),
                                  typical_correct_in_mapped=typical[0], typical_hazard_in_rest=typical[1]))
        for g in GROUPS:
            pos = [e for e in ev if e["A"] > 0 and g in ("all", e["group"])]
            bias_table.append(dict(hazard=hz, share_group=g, events=len(pos), median_reference_share=np.median([e["A"] / e["N"] for e in pos]),
                                   **{f"median_relative_bias_{r}": np.median([r * (e["N"] - e["A"]) / e["A"] for e in pos]) for r in (0.005, 0.01, 0.02)}))

    write(args.out / "summary_by_budget.csv", budget_table)
    write(args.out / "points_needed.csv", need_table)
    write(args.out / "points_ratio.csv", ratio_table)
    write(args.out / "doubling_summary.csv", stop_table)
    write(args.out / "planning_curve.csv", fit_table)
    write(args.out / "label_error_bias.csv", bias_table)
    write(args.out / "points_needed_events.csv", [dict(hazard=hz, event=e["event"], event_key=e["key"], share_group=e["group"], predicted_share=e["share"], reference_km2=e["A"] * KM2,
                                                       **{f"equal_tolerance_{round(100 * t)}": need[hz, "limit", 0.50, "all", t][e["key"]] for t in TOLERANCES},
                                                       **{f"mapped30_tolerance_{round(100 * t)}": need[hz, "limit", 0.30, "all", t][e["key"]] for t in TOLERANCES})
                                                  for hz, ev in events.items() for e in ev if e["A"] > 0])

    # A6. direct evaluation at the interpolated budget
    ratio = []
    for hz, ev in events.items():
        for e in ev:
            n = need[hz, "limit", 0.30, "all", 0.20].get(e["key"], 0)
            if 25 < n <= 1600:
                ratio.append(design(e, int(round(n)), 0.30)[3] / e["A"] / 0.20)
    one = [e for e in events["flood"] if e["A"] == 335192 and e["N"] == 4184584]
    assert len(one) == 1
    line = next(r for r in fit_table if r["hazard"] == "flood" and r["predictor"] == "P/N")
    shown = example(one[0], 1, "flood of Fig. 1") + example(second_example(events["flood"]), 2, "low-share flood")
    write(args.out / "examples.csv", [dict(r, planning_curve_points=line["constant"] * r["predicted_share"] ** line["exponent"]) for r in shown])
    record = dict(status="post hoc, exploratory; development events only", events={hz: len(v) for hz, v in events.items()}, stored_results_compared=compared,
                  largest_coverage_difference=worst[0], largest_relative_width_difference=worst[1],
                  interpolation_check=dict(events=len(ratio), ratio_quantiles_0_5_50_95_100=[float(np.quantile(ratio, q)) for q in (0, .05, .5, .95, 1)]),
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    (args.out / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
