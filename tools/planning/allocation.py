"""Exploratory allocation of a fixed labelling budget across development events.

All limits and predictions are in points. Allocation is done separately within
each omitted fold. Need and predicted budget refer to a design median width.
"""
import numpy as np

MINIMUM = 25
MAXIMUM = 6400


def ceiling(x):
    """Round up, allowing for a log/exp round trip at integer budgets."""
    return np.ceil(np.clip(x, MINIMUM, MAXIMUM) - 1e-9).astype(int)


def proportional(weights, total, keys):
    """Bounded proportional allocation with deterministic largest remainders."""
    w = np.asarray(weights, dtype=float)
    if (not len(w) or w.shape != (len(keys),) or len(set(keys)) != len(keys)
            or not np.isfinite(w).all() or np.any(w <= 0)):
        raise ValueError("Each event needs a unique key and a positive finite weight")
    if total != int(total) or not len(w) * MINIMUM <= total <= len(w) * MAXIMUM:
        raise ValueError("Infeasible point total")
    lo, hi = 0., MAXIMUM / w.min()
    for _ in range(80):
        c = (lo + hi) / 2
        if np.clip(w * c, MINIMUM, MAXIMUM).sum() < total:
            lo = c
        else:
            hi = c
    raw = np.clip(w * hi, MINIMUM, MAXIMUM)
    n = np.floor(raw).astype(int)
    order = np.lexsort((keys, n - raw))
    n[order[:int(total) - n.sum()]] += 1
    if n.sum() != total or np.any(n < MINIMUM) or np.any(n > MAXIMUM):
        raise ValueError("Integer allocation failed to conserve the point total")
    return n


def priority(need, total, factor, keys):
    """Top up the least costly events first. Leave any indivisible remainder unused."""
    points = np.full(len(need), MINIMUM)
    remaining = total - int(points.sum())
    for i in np.lexsort((keys, need)):
        extra = min(int(np.ceil(need[i] * factor)), MAXIMUM) - MINIMUM
        if extra > remaining:
            break
        points[i] += extra
        remaining -= extra
    paid = points > MINIMUM
    if paid.any():
        points[paid] += remaining // paid.sum()
    return np.minimum(points, MAXIMUM)


def residual_sample(log_share, truth, folds, fit_line, nested):
    """Estimate log errors using only the fitting events of an outer fold."""
    lower, upper = np.log([MINIMUM, MAXIMUM])
    errors = np.empty(len(truth))
    for f in np.unique(folds) if nested else [None]:
        train = folds != f if nested else np.ones(len(folds), bool)
        test = ~train if nested else train
        a, b = fit_line(log_share[train], truth[train], lower, upper)
        errors[test] = truth[test] - np.clip(a + b * log_share[test], lower, upper)
    return errors


def price_rule(need, total, errors, bandwidth):
    """Price search on a smoothed distribution of median needs, a heuristic."""
    from scipy.special import ndtr

    grid = np.unique(np.rint(np.geomspace(MINIMUM, MAXIMUM, 200)).astype(int))
    differences = np.log(grid)[None, :] - np.log(need)[:, None]
    utility = ndtr((differences[:, :, None] - errors) / bandwidth).mean(axis=2)

    def choose(price):
        return grid[np.argmax(utility - price * grid, axis=1)]

    lower, upper = 1e-9, 1.0
    for _ in range(100):
        price = np.sqrt(lower * upper)
        if choose(price).sum() > total:
            lower = price
        else:
            upper = price
    points = choose(upper)
    return np.minimum(MAXIMUM, points + (total - points.sum()) // len(points))


def alternatives(d, total, keys, residuals, nested_errors):
    """The extra comparisons at the baseline cap and at four other caps."""
    schedules = {}
    for g in (0.25, 0.75):
        schedules[f"power_{g}"] = proportional(d ** g, total, keys)
    for factor in (1.5, 2, 2.5, 3):
        schedules[f"priority_{factor}"] = priority(d, total, factor, keys)
    for h in (0.10, 0.25, 0.50):
        schedules[f"price_{h:.2f}"] = price_rule(d, total, residuals, h)
    schedules["price_nested"] = price_rule(d, total, nested_errors, 0.25)
    for multiple in (0.25, 0.5, 2, 4):
        limit = int(np.clip(round(multiple * total), MINIMUM * len(d), MAXIMUM * len(d)))
        for rule, g in (("matched", 0), ("sqrt", 0.5), ("P/N", 1)):
            schedules[f"{rule}@{multiple}"] = proportional(d ** g, limit, keys)
        schedules[f"price_0.25@{multiple}"] = price_rule(d, limit, residuals, 0.25)
    return schedules


def designs(log_d, truth, fold, keys, log_share=None, fit_line=None):
    """Return fold schedules with explicit limits and two unmatched checks."""
    d = np.clip(np.exp(log_d), MINIMUM, MAXIMUM)
    full = ceiling(d)
    result = {}
    for f in np.unique(fold):
        test = fold == f
        total = int(full[test].sum())
        ids = np.asarray(keys)[test]
        rules = {"sqrt": proportional(np.sqrt(d[test]), total, ids)}
        if log_share is not None:
            training = log_share[~test], truth[~test], fold[~test], fit_line
            rules.update(alternatives(d[test], total, ids, residual_sample(*training, False),
                                      residual_sample(*training, True)))
        for name, points in rules.items():
            cap = rules["matched@" + name.split("@")[1]].sum() if "@" in name else total
            if (points.min() < MINIMUM or points.max() > MAXIMUM or points.sum() > cap or
                    (not name.startswith(("price_", "priority_")) and points.sum() != cap)):
                raise ValueError(f"Invalid allocation for {name}")
            result.setdefault(name, np.empty_like(full))[test] = points
    result["double"] = ceiling(2 * d)
    result["reference"] = ceiling(np.exp(truth))
    return result


def evaluate(events, predictions, budgets, scores, out, probability, bootstrap):
    """Retain event data, then average each survey probability over events."""
    hazard = events[0]["hazard"]
    linked = np.array([e["linked"] for e in events])
    cache = {(i, int(n)): scores[k][i] for k in ("P/N", "matched")
             for i, n in enumerate(budgets[k])}
    values = {}
    for name, points in budgets.items():
        if name == "common":
            continue
        for i, (event, n) in enumerate(zip(events, points)):
            if (i, int(n)) not in cache:
                cache[i, int(n)] = probability(event, int(n))
            cov, met, joint = cache[i, int(n)]
            out["allocation_events"].append(dict(
                hazard=hazard, event_key=event["key"], fold=event["fold"], group=event["group"],
                rule=name, predicted_need=round(float(predictions[i]), 8), points=n,
                coverage=round(cov, 10), attainment=round(met, 10), joint=round(joint, 10)))
        values[name] = np.array([cache[i, int(n)] for i, n in enumerate(points)])
    for group in ("all", "low", "middle", "high"):
        idx = np.array([group in ("all", e["group"]) for e in events])
        draws = list(bootstrap(linked[idx]))
        for name, probabilities in values.items():
            points = budgets[name][idx]
            cov, met, joint = probabilities[idx].T
            rule, _, multiple = name.partition("@")
            baseline = "matched" + ("@" + multiple if multiple else "")
            comparable = rule not in {"reference", "double"}
            contrast = comparable and rule != "matched"
            matched = comparable and budgets[baseline].sum() == budgets[name].sum()
            delta = 100 * (met - values[baseline][idx, 1])
            if contrast:
                low, high = np.percentile([delta[ix].mean() for ix in draws], [2.5, 97.5])
            out["allocation_summary"].append(dict(
                hazard=hazard, rule=name, matched_fold_total=matched, P_share_group=group,
                cap_multiple=(multiple or 1) if comparable else "", events_at_minimum=sum(points == MINIMUM),
                events=len(points), groups=len(set(linked[idx])), total_budget=points.sum(),
                mean_budget=round(points.mean(), 6), mean_coverage_pct=round(100 * cov.mean(), 6),
                mean_met_reference_pct=round(100 * met.mean(), 6),
                mean_met_and_covered_pct=round(100 * joint.mean(), 6),
                minus_even_pp=round(delta.mean(), 6) if contrast else "",
                ci_low_pp=round(low, 6) if contrast else "", ci_high_pp=round(high, 6) if contrast else "",
                bootstrap_draws=len(draws) if contrast else ""))
