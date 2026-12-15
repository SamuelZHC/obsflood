#!/usr/bin/env python3
"""Exact design enumeration for Wilson intervals on audited development support.

Reads only metadata.json and development_unique_support.csv produced by
``paper audit --mode support``. This is a new post hoc comparison, not a replay
of the original 200 draws, and does not evaluate C1, calibrated difference or C3.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys


REPO = Path(__file__).resolve().parents[1]
SCHEMA = "obsflood.support_interval_sensitivity.v1"
MAX_BUDGET = 400
MAX_ENUM_STATES = 50_000
MASS_TOLERANCE = 1e-8
PIXEL_KM2 = 0.0001
ARMS = ("original", "unique")
SUBSETS = ("all_eligible", "overlap_affected")


class SensitivityError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise SensitivityError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def integer(value, field):
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        raise SensitivityError(f"Invalid integer field: {field}") from None
    require(number.is_finite() and number == number.to_integral_value()
            and 0 <= number <= 2**53-1, f"Invalid nonnegative integer field: {field}")
    return int(number)


def finite(value, field):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise SensitivityError(f"Invalid numeric field: {field}") from None
    require(math.isfinite(number), f"Nonfinite numeric field: {field}")
    return number


def validate_options(budgets, level):
    require(bool(budgets), "At least one budget is required")
    parsed = [integer(n, "budget") for n in budgets]
    require(len(set(parsed)) == len(parsed), "Budgets must be distinct")
    require(all(1 <= n <= MAX_BUDGET for n in parsed), f"Budgets must be in 1..{MAX_BUDGET}")
    require(math.isfinite(level) and 0 < level < 1, "Level must be strictly between zero and one")
    return sorted(parsed)


def check_destination(support_dir, out, run_name, runs_root=None):
    # resolve also catches a parent symlink pointing into a protected directory.
    require(not out.exists() and not out.is_symlink(), "Output already exists; choose a new directory")
    require(not out.is_relative_to(support_dir), "Output must be outside the input support directory")
    protected = [REPO / "runs"]
    if runs_root is not None:
        protected.append(Path(runs_root).resolve())
    require(all(not out.is_relative_to(p.resolve()) for p in protected),
            "Output must be outside the original runs tree")
    for parent in (out, *out.parents):
        require(not (parent.name == "runs" or parent.name.startswith("runs_")),
                "Output must not be inside a runs/runs_* directory")
        require(not (parent / run_name / "pilot").is_dir(),
                "Output ancestor contains the source run; choose a separate output tree")
        require(not ((parent / "chips").is_dir() and (parent / "ledger").is_dir()),
                "Output ancestor contains a runs tree")


def population(row, arm):
    counts = {name: integer(row.get(f"{name}_{arm}"), f"{name}_{arm}")
              for name in ("N", "A", "H", "mapped_pixels", "mapped_positive", "rest_pixels", "rest_positive")}
    predicted = finite(row.get(f"P_{arm}"), f"P_{arm}")
    sizes = (counts["mapped_pixels"], counts["rest_pixels"])
    positives = (counts["mapped_positive"], counts["rest_positive"])
    require(counts["N"] > 0 and sum(sizes) == counts["N"], f"Inconsistent N_{arm}")
    require(sum(positives) == counts["A"] and all(k <= n for k, n in zip(positives, sizes)),
            f"Inconsistent positive counts for {arm}")
    require(counts["H"] == sizes[0], f"Inconsistent hard-map count for {arm}")
    require(0 <= predicted <= counts["N"] + 1e-6, f"P_{arm} outside population range")
    return dict(N=counts["N"], A=counts["A"], P=predicted, H=counts["H"], sizes=sizes, positives=positives)


def read_support(support_dir):
    meta_path = support_dir / "metadata.json"
    csv_path = support_dir / "development_unique_support.csv"
    for path in (meta_path, csv_path):
        require(path.is_file() and not path.is_symlink(), f"Expected ordinary input file: {path.name}")
    payloads = {p.name: p.read_bytes() for p in (meta_path, csv_path)}
    input_hashes = {name: hashlib.sha256(payload).hexdigest() for name, payload in payloads.items()}
    meta = json.loads(payloads[meta_path.name])
    require(meta.get("schema") == "obsflood.paper_audit.v1", "Unsupported support-audit schema")
    require(meta.get("mode") == "support" and meta.get("scope") == "development",
            "Input must be a development support audit, not overlap/stored/confirmation")
    require(meta.get("confirmation_label_access") is False and meta.get("training") is False,
            "Input audit must declare no confirmation-label access or training")
    run_name = meta.get("run_name", "")
    require(isinstance(run_name, str) and run_name not in ("", ".", "..")
            and Path(run_name).name == run_name, "Invalid source run name")
    with io.StringIO(payloads[csv_path.name].decode("utf-8-sig"), newline="") as stream:
        reader = csv.DictReader(stream)
        require({"hazard", "event_key", "group_key", "status"} <= set(reader.fieldnames or ()),
                "Support CSV lacks required identity/status columns")
        rows = list(reader)
    require(bool(rows), "Support CSV has no events")
    seen, accepted, events = set(), [], []
    for row in rows:
        hazard, key, status = row["hazard"], row["event_key"], row["status"]
        require(hazard in ("flood", "fire"), "Unknown hazard in support CSV")
        require(key and row["group_key"], "Empty event/group key")
        require((hazard, key) not in seen, "Repeated event in support CSV")
        seen.add((hazard, key))
        require(status in ("ok", "refused"), "Unknown support status")
        event = dict(hazard=hazard, event_key=key, group_key=row["group_key"],
                     fold=row.get("fold", ""), support_status=status,
                     reason=row.get("reason", ""), eligible=status == "ok", overlap_affected="")
        if status == "refused":
            require(bool(event["reason"]), "Refused event has no reason")
        else:
            original, unique = population(row, "original"), population(row, "unique")
            require(unique["N"] <= original["N"] and unique["A"] <= original["A"]
                    and all(a <= b for a, b in zip(unique["sizes"], original["sizes"]))
                    and all(a <= b for a, b in zip(unique["positives"], original["positives"]))
                    and all(n-k <= m-j for n, k, m, j in zip(unique["sizes"], unique["positives"],
                                                            original["sizes"], original["positives"])),
                    "Unique support is not a subset of original observations")
            removed = original["N"] - unique["N"]
            sum_tolerance = max(1e-9, 8 * math.ulp(float(original["N"])))
            removed_probability = original["P"] - unique["P"]
            require(-sum_tolerance <= removed_probability <= removed+sum_tolerance,
                    "Removed probability mass is inconsistent with removed observations")
            require(integer(row.get("removed_valid_pixels"), "removed_valid_pixels") == removed,
                    "Removed-valid count disagrees with support totals")
            require(integer(row.get("removed_reference_positive_pixels"), "removed_reference_positive_pixels")
                    == original["A"] - unique["A"], "Removed-positive count disagrees with support totals")
            event.update(overlap_affected=removed > 0, removed_valid_pixels=removed,
                         original_N=original["N"], unique_N=unique["N"],
                         original_A=original["A"], unique_A=unique["A"])
            accepted.append((event, {"original": original, "unique": unique}))
        events.append(event)
    require(integer(meta.get("events"), "metadata.events") == len(rows)
            and integer(meta.get("accepted"), "metadata.accepted") == len(accepted)
            and integer(meta.get("refused"), "metadata.refused") == len(rows)-len(accepted),
            "Metadata denominators disagree with support CSV")
    expected = "complete_with_refusals" if len(rows) > len(accepted) else "complete"
    require(meta.get("status") == expected, "Metadata completion status disagrees with refusals")
    return meta, events, accepted, [meta_path, csv_path], input_hashes


def production_functions():
    # Use this checkout, never a different installed version. The imported
    # modules define training helpers but this script calls only these functions.
    if str(REPO) in sys.path:
        sys.path.remove(str(REPO))
    sys.path.insert(0, str(REPO))
    from obsflood.r12.design import stratified_wilson
    from obsflood.r12.labels import allocate
    require(Path(sys.modules[stratified_wilson.__module__].__file__).resolve() == REPO / "obsflood/r12/design.py",
            "A different checkout's obsflood module is already imported; run in a fresh Python process")
    return stratified_wilson, allocate


def hypergeometric_support(size, positives, take):
    import numpy as np
    from scipy.stats import hypergeom
    if size == 0 or take == 0:
        return np.array([0], dtype=np.int64), np.array([1.0]), 1.0
    if take == size:
        return np.array([positives], dtype=np.int64), np.array([1.0]), 1.0
    hits = np.arange(max(0, take-(size-positives)), min(take, positives)+1, dtype=np.int64)
    weights = np.asarray(hypergeom.pmf(hits, size, positives, take), dtype=np.float64)
    mass = math.fsum(weights.tolist())
    require(np.isfinite(weights).all() and (weights >= 0).all()
            and abs(mass-1) <= MASS_TOLERANCE, f"Hypergeometric probability mass is {mass!r}, expected one")
    return hits, weights / mass, mass


def weighted_median(values, integer_weights, total):
    """Lower inverse-CDF median; integer combination counts resolve exact .5 ties."""
    import numpy as np
    order = np.argsort(values, kind="stable")
    cumulative = 0
    for index in order:
        cumulative += integer_weights[index]
        if 2*cumulative >= total:
            return float(values[index])
    raise SensitivityError("Integer probability weights do not reach their denominator")


def enumerate_population(pop, budget, level):
    import numpy as np
    wilson, allocate = production_functions()
    sizes, positives = pop["sizes"], pop["positives"]
    take = allocate(budget, *sizes)
    first, second = [hypergeometric_support(n, k, m) for n, k, m in zip(sizes, positives, take)]
    states = len(first[0])*len(second[0])
    require(states <= MAX_ENUM_STATES, f"Enumeration has {states} states; limit is {MAX_ENUM_STATES}")
    hits = [np.repeat(first[0], len(second[0])), np.tile(second[0], len(first[0]))]
    weights = np.multiply.outer(first[1], second[1]).ravel()
    mass = math.fsum(weights.tolist())
    require(abs(mass-1) <= MASS_TOLERANCE, "Joint enumeration probability mass is not one")
    weights /= mass
    counts = [[math.comb(k, int(x))*math.comb(n-k, m-int(x)) for x in support[0]]
              for n, k, m, support in zip(sizes, positives, take, (first, second))]
    integer_weights = [a*b for a in counts[0] for b in counts[1]]
    denominator = math.comb(sizes[0], take[0])*math.comb(sizes[1], take[1])
    require(sum(integer_weights) == denominator, "Integer hypergeometric mass is not conserved")
    _, lower, upper = wilson(hits, take, sizes, level, fpc=False, iters=60)
    lower, upper = np.clip(lower*pop["N"], 0, pop["N"]), np.clip(upper*pop["N"], 0, pop["N"])
    # A full census has exactly known A, regardless of floating point W_h*n_h/N_h.
    if all(m == n for m, n in zip(take, sizes)):
        lower[:] = upper[:] = pop["A"]
    require(np.isfinite(lower).all() and np.isfinite(upper).all() and (upper >= lower).all(),
            "Wilson returned invalid endpoints")
    tolerance = 8 * float(np.spacing(float(pop["N"])))
    covered = (lower <= pop["A"]+tolerance) & (upper >= pop["A"]-tolerance)
    width = .5 * (upper-lower)
    median = weighted_median(width, integer_weights, denominator)
    coverage = sum(w for w, c in zip(integer_weights, covered) if c) / denominator
    return dict(points_mapped=take[0], points_rest=take[1], points_taken=sum(take),
                enumeration_states=states, numerical_positive_mass_states=int((weights > 0).sum()),
                integer_mass_conserved=True,
                mass_before_normalization=first[2]*second[2]*mass,
                max_marginal_mass_error=max(abs(first[2]-1), abs(second[2]-1)),
                endpoint_tolerance_pixels=tolerance,
                coverage=coverage, median_halfwidth_pixels=median,
                median_halfwidth_P=median/(pop["P"]+1),
                median_halfwidth_A=median/pop["A"] if pop["A"] > 0 else None,
                median_halfwidth_km2=median*PIXEL_KM2)


def summaries(events, intervals, paired, budgets):
    output, changes, reasons = [], [], []
    for hazard in sorted({r["hazard"] for r in events}):
        all_events = [r for r in events if r["hazard"] == hazard]
        ok = [r for r in all_events if r["eligible"]]
        refused = [r for r in all_events if not r["eligible"]]
        for reason in sorted({r["reason"] for r in refused}):
            reasons.append(dict(hazard=hazard, reason=reason, events=sum(r["reason"] == reason for r in refused),
                                total_input_events=len(all_events), refused_events=len(refused)))
        for budget in budgets:
            for subset in SUBSETS:
                keys = {r["event_key"] for r in ok if subset == "all_eligible" or r["overlap_affected"]}
                base = dict(hazard=hazard, budget=budget, subset=subset,
                            status="estimated" if keys else "not_estimable", total_input_events=len(all_events),
                            support_ok_events=len(ok), support_refused_events=len(refused), eligible_events=len(keys))
                for arm in ARMS:
                    rows = [r for r in intervals if r["hazard"] == hazard and r["budget"] == budget
                            and r["arm"] == arm and r["event_key"] in keys]
                    require(len(rows) == len(keys), "Original/unique event sets do not match")
                    values = [r["median_halfwidth_A"] for r in rows if r["median_halfwidth_A"] is not None]
                    result = dict(base, arm=arm, reference_positive_events=len(values))
                    result.update(mean_design_coverage=statistics.mean(r["coverage"] for r in rows) if rows else None,
                                  minimum_event_coverage=min((r["coverage"] for r in rows), default=None),
                                  events_coverage_below_075=sum(r["coverage"] < .75 for r in rows))
                    for metric in ("P", "A", "km2"):
                        vals = [r[f"median_halfwidth_{metric}"] for r in rows
                                if r[f"median_halfwidth_{metric}"] is not None]
                        result[f"median_event_halfwidth_{metric}"] = statistics.median(vals) if vals else None
                    result["events_halfwidth_P_le_020"] = sum(r["median_halfwidth_P"] <= .2 for r in rows)
                    result["events_halfwidth_A_le_020"] = sum(v <= .2 for v in values)
                    output.append(result)
                rows = [r for r in paired if r["hazard"] == hazard and r["budget"] == budget and r["event_key"] in keys]
                delta = dict(base)
                delta["mean_delta_coverage_pp"] = statistics.mean(r["delta_coverage_pp"] for r in rows) if rows else None
                for metric in ("P", "A", "km2"):
                    vals = [r[f"delta_halfwidth_{metric}"] for r in rows if r[f"delta_halfwidth_{metric}"] is not None]
                    delta[f"paired_width_events_{metric}"] = len(vals)
                    delta[f"median_delta_halfwidth_{metric}"] = statistics.median(vals) if vals else None
                changes.append(delta)
    return output, changes, reasons


def write_csv(path, rows, default_fields):
    fields = list(dict.fromkeys(key for row in rows for key in row)) if rows else default_fields
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(support_dir, out, *, budgets=(50, 100), level=.9, runs_root=None):
    budgets = validate_options(budgets, level)
    require(not Path(out).exists() and not Path(out).is_symlink(), "Output already exists; choose a new directory")
    support_dir, out = Path(support_dir).resolve(), Path(out).resolve()
    meta, events, accepted, inputs, input_hashes = read_support(support_dir)
    check_destination(support_dir, out, meta["run_name"], runs_root)
    source_paths = [Path(__file__).resolve(), REPO / "obsflood/r12/design.py", REPO / "obsflood/r12/labels.py"]
    source_hashes = {str(p.relative_to(REPO)): sha256(p) for p in source_paths}
    interval_rows, pairs = [], []
    for index, (event, populations) in enumerate(accepted, 1):
        print(f"Enumerating eligible event {index}/{len(accepted)} ({event['hazard']})", flush=True)
        for budget in budgets:
            result = {}
            identity = {k: event[k] for k in ("hazard", "event_key", "group_key", "fold", "overlap_affected")}
            for arm in ARMS:
                result[arm] = enumerate_population(populations[arm], budget, level)
                interval_rows.append(dict(identity, arm=arm, budget=budget, level=level,
                                          N=populations[arm]["N"], A=populations[arm]["A"], P=populations[arm]["P"],
                                          **result[arm]))
            pair = dict(identity, budget=budget, coverage_original=result["original"]["coverage"],
                        coverage_unique=result["unique"]["coverage"],
                        delta_coverage_pp=100*(result["unique"]["coverage"]-result["original"]["coverage"]))
            for metric in ("P", "A", "km2"):
                before, after = (result[arm][f"median_halfwidth_{metric}"] for arm in ARMS)
                pair[f"halfwidth_{metric}_original"], pair[f"halfwidth_{metric}_unique"] = before, after
                pair[f"delta_halfwidth_{metric}"] = after-before if before is not None and after is not None else None
            pairs.append(pair)
    summary, deltas, refusals = summaries(events, interval_rows, pairs, budgets)
    require(input_hashes == {p.name: sha256(p) for p in inputs}, "Support inputs changed during enumeration")
    check_destination(support_dir, out, meta["run_name"], runs_root)
    require(source_hashes == {str(p.relative_to(REPO)): sha256(p) for p in source_paths},
            "Statistical source files changed during enumeration")
    status = "not_estimable" if not accepted else ("complete_with_refusals" if len(accepted) < len(events) else "complete")
    affected = {hazard: sum(e["hazard"] == hazard and e["overlap_affected"] is True for e in events)
                for hazard in sorted({e["hazard"] for e in events})}
    metadata = dict(schema=SCHEMA, status=status, scope="development", source_run_name=meta["run_name"],
                    source_support_status=meta["status"], source_max_events_per_hazard=meta.get("max_events_per_hazard"),
                    input_hashes=input_hashes, source_hashes=source_hashes, budgets=budgets, level=level,
                    total_input_events=len(events), support_ok_events=len(accepted), support_refused_events=len(events)-len(accepted),
                    eligible_overlap_affected_events=sum(affected.values()),
                    eligible_overlap_affected_events_by_hazard=affected,
                    overlap_effect_status="estimated_for_eligible_subset" if sum(affected.values()) else "not_estimable",
                    method="frozen limit-variance stratified Wilson; fpc=False; 60 bisection steps",
                    sampling="equal allocation with small-stratum census and reallocation; SRSWOR within strata",
                    probability="independent stratum hypergeometric success-count distributions, all feasible counts",
                    coverage="numerical exact finite-population design probability; not the original 200-draw realization",
                    width="lower inverse-CDF median using exact integer combination weights per event; ordinary median across events",
                    exact_mass="sum of integer combination weights equals C(N_1,n_1)*C(N_2,n_2); coverage uses this denominator",
                    boundary="full census endpoints set exactly to known A; otherwise 8 ULP of N for closed endpoint comparisons",
                    probability_mass_tolerance=MASS_TOLERANCE, maximum_budget=MAX_BUDGET, maximum_states=MAX_ENUM_STATES,
                    pixel_area_km2=PIXEL_KM2, overlap_affected="removed_valid_pixels > 0; may include exact and partial overlap",
                    uncertainty="descriptive eligible-event averages; no CI for an event superpopulation is computed",
                    limits=["Refused events remain in denominator reports and are not imputed.",
                            "Original means the observation support reconstructed by the support audit, not a replay of historical draw rows.",
                            "Results cover only support-audit eligible events, and any source max-events restriction remains.",
                            "A=0 has undefined h_A; coverage and other widths remain in the comparison.",
                            "C1, calibrated difference and C3 are not recomputed; no new exchangeability guarantee.",
                            "No raw payload hashes are revalidated; this analysis trusts the supplied audit summaries."],
                    training=False, inference=False, gpu=False, raw_label_access=False, confirmation_label_access=False,
                    python=platform.python_version())
    if accepted:
        import numpy as np
        import scipy
        metadata.update(numpy=np.__version__, scipy=scipy.__version__)
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "events.csv", events, ["hazard", "event_key", "support_status", "reason"])
    write_csv(out / "event_intervals.csv", interval_rows, ["hazard", "event_key", "arm", "budget", "coverage"])
    write_csv(out / "paired_changes.csv", pairs, ["hazard", "event_key", "budget", "delta_coverage_pp"])
    write_csv(out / "summary.csv", summary, ["hazard", "budget", "subset", "arm", "status"])
    write_csv(out / "paired_summary.csv", deltas, ["hazard", "budget", "subset", "status"])
    write_csv(out / "refusal_reasons.csv", refusals, ["hazard", "reason", "events", "total_input_events", "refused_events"])
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    lines = ["# Development support: Wilson design sensitivity", "", f"Status: **{status}**.",
             f"Input events: {len(events)}; eligible: {len(accepted)}; refused: {len(events)-len(accepted)}.", "",
             "This enumerates finite-population sampling probabilities, rather than replaying the original 200 draws.",
             "Both supports use the same eligible events. Refused events are listed separately and not imputed.",
             "No C1, calibrated difference or C3 result, training, inference or raw-label read is performed.", "",
             "See summary.csv and paired_summary.csv for all-eligible and overlap-affected comparisons.",
             "The overlap-affected subset means removed valid observations, including exact or partial overlap.",
             "h_A is omitted only where A=0; its denominator is reported separately."]
    if not accepted:
        lines += ["", "**No event is eligible: coverage sensitivity cannot be estimated from this input.**"]
    for hazard, count in affected.items():
        lines += ["", f"Eligible overlap-affected {hazard} events: {count}."]
        if count == 0:
            lines += [f"**No eligible overlap-affected {hazard} events: the overlap effect is not estimable. "
                      "Agreement on unaffected events does not resolve this question.**"]
    if meta.get("max_events_per_hazard") is not None:
        lines += ["", f"**The source audit was limited to {meta['max_events_per_hazard']} events per hazard; this is not a full audit.**"]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--support-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[50, 100])
    parser.add_argument("--level", type=float, default=.9)
    parser.add_argument("--runs-root", type=Path, help="additional original runs tree that output must not enter")
    args = parser.parse_args(argv)
    # CPU statistics only; do this before lazy imports of the production module.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    try:
        result = run(args.support_dir, args.out, budgets=args.budgets, level=args.level, runs_root=args.runs_root)
    except (SensitivityError, OSError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(2, f"Sensitivity stopped: {exc}\n")
    print(json.dumps({k: result[k] for k in ("status", "total_input_events", "support_ok_events", "support_refused_events")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
