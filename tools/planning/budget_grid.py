"""Post hoc comparison of even and square-root allocations on development events.

    python -B budget_grid.py --archive ARCHIVE --out NEW_DIRECTORY [--jobs 4]

This calculation uses stratum counts and the median-width planning results.
Only the two policies are compared. No held-out results or label arrays are read.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

if __package__:
    from . import allocation, archive_paths, diagnostics, planning
else:
    import allocation
    import archive_paths
    import diagnostics
    import planning

# Integer percentages avoid ambiguity about which budget multiples were checked.
COMMON = (25, 30, 40, *range(50, 101, 5), 110, 120, 125, 130, 140, 150, 160,
          170, 175, 180, 190, 200, 250, 300, 350, 400)
FINE = tuple(range(50, 101))


def schedules(predicted, folds, keys, levels):
    """Match total spending in each fold. Axis order: level, policy, event."""
    base = allocation.ceiling(predicted)
    points = np.empty((len(levels), 2, len(keys)), dtype=int)
    for fold in np.unique(folds):
        idx = np.flatnonzero(folds == fold)
        ids = keys[idx]
        ordered = idx[np.argsort(ids)]
        total = int(base[idx].sum())
        m = len(idx)
        for i, level in enumerate(levels):
            cap = int(np.clip(round(level * total / 100), m * allocation.MINIMUM,
                              m * allocation.MAXIMUM))
            per_event, extra = divmod(cap, m)
            points[i, 0, idx] = per_event
            points[i, 0, ordered[:extra]] += 1
            points[i, 1, idx] = allocation.proportional(np.sqrt(predicted[idx]), cap, ids)
            if not np.all(points[i][:, idx].sum(axis=1) == cap):
                raise ValueError("Fold spending differs between policies")
    return points


def event_probabilities(job):
    """Evaluate each distinct integer sample size once for this event."""
    event, budgets = job
    cache = {int(n): diagnostics.budget_probabilities(event, int(n))[1] for n in np.unique(budgets)}
    return [100 * cache[n] for n in budgets.ravel()]


def intervals(differences, links, fine):
    """Paired percentiles and a max-deviation band restricted to the fine grid."""
    size = differences.shape[1]
    weights = np.array([np.bincount(draw, minlength=size) / len(draw)
                        for draw in diagnostics.resampled_groups(links)])
    replicates = weights @ differences.T
    lower, upper = np.percentile(replicates, [2.5, 97.5], axis=0)
    radius = None
    if np.any(fine):
        centred = replicates[:, fine] - differences[fine].mean(axis=1)
        radius = np.percentile(np.max(np.abs(centred), axis=1), 95)
    return lower, upper, radius


def compare(archive, needs, hazard, pool):
    events = [e for e in planning.load(archive, hazard) if e["A"] > 0]
    keys, folds, links, group = (np.array([e[k] for e in events])
                                  for k in ("key", "fold", "linked", "group"))
    if len(set(zip(links, folds))) != len(set(links)):
        raise ValueError("Linked events span folds")
    if set(keys) != {k for h, k in needs if h == hazard}:
        raise ValueError("Event counts and planning keys differ")
    y = np.log(np.clip([needs[hazard, k] for k in keys], allocation.MINIMUM, allocation.MAXIMUM))
    predicted = np.exp(diagnostics.planners(events, y, folds, False)["P/N"])
    levels = sorted(set(COMMON).union(FINE if hazard == "flood" else ()))
    fine = np.array([hazard == "flood" and level in FINE for level in levels])
    points = schedules(predicted, folds, keys, levels)
    jobs = ((event, points[:, :, i]) for i, event in enumerate(events))
    values = np.array(list(pool.map(event_probabilities, jobs))).T.reshape(points.shape)
    delta = values[:, 1] - values[:, 0]
    lo, hi, radius = intervals(delta, links, fine)
    common_rows, fine_rows = [], []
    for i, level in enumerate(levels):
        effect = delta[i].mean()
        row = dict(hazard=hazard, multiple=level / 100, points=int(points[i, 0].sum()),
                   even_pct=round(values[i, 0].mean(), 6), root_pct=round(values[i, 1].mean(), 6),
                   root_minus_even_pp=round(effect, 6), lo_pp=round(lo[i], 6), hi_pp=round(hi[i], 6))
        for g in ("low", "middle", "high"):
            row[g + "_difference_pp"] = round(delta[i, group == g].mean(), 6)
        if level in COMMON:
            common_rows.append(row)
        if fine[i]:
            fine_rows.append(dict(row, grid_lo_pp=round(effect - radius, 6),
                                  grid_hi_pp=round(effect + radius, 6)))
    return common_rows, fine_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--results", type=Path, help="Directory containing points_needed_events.csv")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be a positive integer")
    if args.out.exists():
        parser.error("--out must be a new directory")
    try:
        results = args.results or archive_paths.archived_results(args.archive)
        needs = {(r["hazard"], r["event_key"]): float(r["mapped30_tolerance_20"])
                 for r in planning.rows(results / "points_needed_events.csv")}
        with ProcessPoolExecutor(args.jobs) as pool:
            print("Evaluating development floods", flush=True)
            floods, fine = compare(args.archive, needs, "flood", pool)
            print("Evaluating development fires", flush=True)
            fires, _ = compare(args.archive, needs, "fire", pool)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        parser.error(f"Check input files: {exc}")
    args.out.mkdir(parents=True)
    planning.write(args.out / "budget_grid.csv", floods + fires)
    planning.write(args.out / "flood_detail.csv", fine)
    print(f"Wrote {len(floods)+len(fires)} common and {len(fine)} detailed comparisons to {args.out}")


if __name__ == "__main__":
    main()
