"""Small finite populations only: no real chips, labels, models or confirmation data."""
import csv
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "tools/support_interval_sensitivity.py"
spec = importlib.util.spec_from_file_location("support_interval_sensitivity", SCRIPT)
sis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sis)


def pop(sizes, positives, predicted=None):
    n = sum(sizes)
    return dict(N=n, A=sum(positives), H=sizes[0], P=n/2 if predicted is None else predicted,
                sizes=tuple(sizes), positives=tuple(positives))


def support_row(key="a", hazard="flood", original=None, unique=None):
    original = pop((4, 4), (2, 1), 4.) if original is None else original
    unique = original if unique is None else unique
    row = dict(hazard=hazard, event_key=key, group_key="g-"+key, fold=0, status="ok")
    for arm, values in (("original", original), ("unique", unique)):
        for field in ("N", "A", "P", "H"):
            row[f"{field}_{arm}"] = values[field]
        for index, prefix in enumerate(("mapped", "rest")):
            row[f"{prefix}_pixels_{arm}"] = values["sizes"][index]
            row[f"{prefix}_positive_{arm}"] = values["positives"][index]
    row["removed_valid_pixels"] = original["N"]-unique["N"]
    row["removed_reference_positive_pixels"] = original["A"]-unique["A"]
    return row


def refused(key="r", hazard="fire"):
    return dict(hazard=hazard, event_key=key, group_key="g-"+key, fold=0, status="refused",
                reason="overlap_acquisition_time_conflict")


def audit_dir(tmp_path, rows, **overrides):
    root = tmp_path / "support"
    root.mkdir()
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (root / "development_unique_support.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    ok = sum(r["status"] == "ok" for r in rows)
    meta = dict(schema="obsflood.paper_audit.v1", mode="support", scope="development", run_name="r12_full",
                confirmation_label_access=False, training=False, gpu=False, events=len(rows), accepted=ok,
                refused=len(rows)-ok, status="complete" if ok == len(rows) else "complete_with_refusals",
                max_events_per_hazard=None)
    meta.update(overrides)
    (root / "metadata.json").write_text(json.dumps(meta))
    return root


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def brute_force(population, budget, level=.9):
    """Uniform subsets of labelled tiny populations: independent enumeration oracle."""
    wilson, allocate = sis.production_functions()
    take = allocate(budget, *population["sizes"])
    options = []
    for size, positive, n in zip(population["sizes"], population["positives"], take):
        options.append([sum(i < positive for i in subset) for subset in itertools.combinations(range(size), n)])
    outcomes = list(itertools.product(*options))
    _, lo, hi = wilson([np.array([v[h] for v in outcomes]) for h in (0, 1)], take,
                       population["sizes"], level, fpc=False)
    lo, hi = lo*population["N"], hi*population["N"]
    tolerance = 8*np.spacing(float(population["N"]))
    coverage = np.mean((lo <= population["A"]+tolerance) & (hi >= population["A"]-tolerance))
    widths = np.sort((hi-lo)/2)
    # The lower inverse-CDF median differs from np.median for an even count.
    median = widths[(len(widths)-1)//2]
    return coverage, median


def test_analytic_rare_class_coverage_is_not_a_guarantee():
    result = sis.enumerate_population(pop((20, 20), (1, 1)), 2, .9)
    # Only the two-zero draw covers A=2; its probability is (19/20)^2.
    assert result["coverage"] == pytest.approx((19/20)**2, abs=1e-14)
    assert result["integer_mass_conserved"]
    assert result["enumeration_states"] == 4


@pytest.mark.parametrize("sizes,positives,budget", [
    ((4, 3), (2, 1), 4),
    ((1, 8), (1, 3), 4),
    ((8, 1), (3, 1), 4),
    ((0, 5), (0, 2), 3),
    ((3, 4), (1, 3), 3),  # CDF exactly .5: floating PMF sums previously chose the next width.
])
def test_matches_all_uniform_microstates(sizes, positives, budget):
    population = pop(sizes, positives)
    expected_coverage, expected_median = brute_force(population, budget)
    result = sis.enumerate_population(population, budget, .9)
    assert result["coverage"] == pytest.approx(expected_coverage, abs=2e-14)
    assert result["median_halfwidth_pixels"] == pytest.approx(expected_median, abs=2e-14)
    assert result["mass_before_normalization"] == pytest.approx(1, abs=1e-12)


def test_exact_half_cdf_regression():
    result = sis.enumerate_population(pop((3, 4), (1, 3)), 3, .9)
    assert result["median_halfwidth_pixels"] == pytest.approx(2.2451398588112252)


def test_census_roundoff_and_empty_strata():
    result = sis.enumerate_population(pop((1, 4), (0, 3)), 100, .9)
    assert result["coverage"] == 1 and result["median_halfwidth_pixels"] == 0
    assert result["points_taken"] == 5 and result["enumeration_states"] == 1
    empty = sis.enumerate_population(pop((0, 9), (0, 0)), 4, .9)
    assert (empty["points_mapped"], empty["points_rest"]) == (0, 4)
    assert empty["coverage"] == 1 and empty["median_halfwidth_A"] is None
    assert empty["median_halfwidth_pixels"] > 0
    reallocated = sis.enumerate_population(pop((10, 1), (2, 1)), 6, .9)
    assert (reallocated["points_mapped"], reallocated["points_rest"]) == (5, 1)


def test_probability_mass_failure_is_not_silently_normalized(monkeypatch):
    from scipy.stats import hypergeom
    original = hypergeom.pmf
    monkeypatch.setattr(hypergeom, "pmf", lambda *args, **kwargs: .8*original(*args, **kwargs))
    with pytest.raises(sis.SensitivityError, match="probability mass"):
        sis.enumerate_population(pop((10, 10), (2, 3)), 4, .9)


def test_paired_denominators_zero_area_refusals_and_no_raw_load(tmp_path, monkeypatch):
    source = audit_dir(tmp_path, [
        support_row("affected", original=pop((4, 4), (2, 1), 4), unique=pop((3, 3), (1, 1), 3)),
        support_row("zero", original=pop((4, 4), (0, 0), 1)),
        refused("refused-flood", "flood"), refused("refused-fire", "fire")], max_events_per_hazard=3)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}
    monkeypatch.setattr(np, "load", lambda *a, **kw: pytest.fail("raw archive was opened"))
    out = tmp_path / "result"
    result = sis.run(source, out, budgets=[2, 4])
    assert result["status"] == "complete_with_refusals"
    assert result["source_max_events_per_hazard"] == 3
    assert result["eligible_overlap_affected_events"] == 1
    assert result["eligible_overlap_affected_events_by_hazard"] == {"fire": 0, "flood": 1}
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()} == before
    event_rows = read_rows(out / "event_intervals.csv")
    assert len(event_rows) == 8
    for budget in ("2", "4"):
        keys = [{r["event_key"] for r in event_rows if r["budget"] == budget and r["arm"] == arm} for arm in sis.ARMS]
        assert keys == [{"affected", "zero"}, {"affected", "zero"}]
    summary = read_rows(out / "summary.csv")
    for row in summary:
        if row["hazard"] == "flood" and row["subset"] == "all_eligible":
            assert row["total_input_events"] == "3" and row["support_refused_events"] == "1"
            assert row["eligible_events"] == "2" and row["reference_positive_events"] == "1"
        if row["hazard"] == "fire":
            assert row["status"] == "not_estimable" and row["mean_design_coverage"] == ""
    assert len(read_rows(out / "events.csv")) == 4
    assert len(read_rows(out / "refusal_reasons.csv")) == 2
    assert "not a full audit" in (out / "report.md").read_text()
    assert result["input_hashes"] == before


def test_all_refused_writes_report_without_importing_statistical_backend(tmp_path, monkeypatch):
    source = audit_dir(tmp_path, [refused()])
    monkeypatch.setattr(sis, "production_functions", lambda: pytest.fail("unneeded backend import"))
    result = sis.run(source, tmp_path / "out")
    assert result["status"] == "not_estimable" and result["support_ok_events"] == 0
    assert read_rows(tmp_path / "out/event_intervals.csv") == []
    assert "No event is eligible" in (tmp_path / "out/report.md").read_text()
    assert "overlap effect is not estimable" in (tmp_path / "out/report.md").read_text()


def test_no_affected_events_is_explicit(tmp_path):
    source = audit_dir(tmp_path, [support_row()])
    result = sis.run(source, tmp_path / "out", budgets=[2])
    assert result["status"] == "complete"
    assert result["overlap_effect_status"] == "not_estimable"
    assert "Agreement on unaffected events does not resolve" in (tmp_path / "out/report.md").read_text()


@pytest.mark.parametrize("change", [
    {"scope": "confirmation"}, {"mode": "overlap"}, {"accepted": 7},
    {"confirmation_label_access": True}, {"training": True},
])
def test_wrong_scope_or_inconsistent_metadata_rejected(tmp_path, change):
    source = audit_dir(tmp_path, [support_row()], **change)
    with pytest.raises(sis.SensitivityError):
        sis.run(source, tmp_path / "out", budgets=[2])
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("kind", ["positive", "background", "probability_increase", "probability_excess", "unchanged_N"])
def test_impossible_subset_rejected(tmp_path, kind):
    before = pop((5, 5), (4, 1), 5)
    after = pop((3, 4), (2, 1), 4)
    if kind == "positive":
        after = pop((3, 4), (2, 2), 4)
    elif kind == "background":
        after = pop((3, 4), (1, 1), 4)  # mapped background increases 1 -> 2
    elif kind == "probability_increase":
        after["P"] = 5.5
    elif kind == "probability_excess":
        after["P"] = 1  # removed probability 4 exceeds 3 removed observations
    else:
        after = pop((5, 5), (4, 1), 4.5)
    source = audit_dir(tmp_path, [support_row(original=before, unique=after)])
    with pytest.raises(sis.SensitivityError):
        sis.run(source, tmp_path / "out", budgets=[2])


def test_output_protection_and_no_overwrite(tmp_path):
    source = audit_dir(tmp_path, [refused()])
    with pytest.raises(sis.SensitivityError, match="outside the input"):
        sis.run(source, source / "new")
    with pytest.raises(sis.SensitivityError, match="already exists"):
        sis.run(source, source)
    protected = tmp_path / "original-experiment"
    protected.mkdir()
    link = tmp_path / "alias"
    link.symlink_to(protected, target_is_directory=True)
    with pytest.raises(sis.SensitivityError, match="runs tree"):
        sis.run(source, link / "new", runs_root=protected)
    with pytest.raises(sis.SensitivityError, match="runs/runs_"):
        sis.run(source, tmp_path / "runs" / "new")
    (protected / "r12_full/pilot").mkdir(parents=True)
    with pytest.raises(sis.SensitivityError, match="ancestor contains"):
        sis.run(source, protected / "new")
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "absent")
    with pytest.raises(sis.SensitivityError, match="already exists"):
        sis.run(source, dangling)


@pytest.mark.parametrize("budgets,level", [([], .9), ([0], .9), ([401], .9), ([50, 50], .9), ([50], 1), ([50], float("nan"))])
def test_budget_and_level_limits(budgets, level):
    with pytest.raises(sis.SensitivityError):
        sis.validate_options(budgets, level)
