"""Small development populations for the planning and exploratory scripts."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tools import figure_confirmation
from tools.planning import archive_paths
from tools.planning import diagnostics as d
from tools.planning import planning as p


def event(mapped, rest, mapped_y, rest_y):
    return dict(
        N=mapped + rest,
        A=mapped_y + rest_y,
        H=mapped,
        mapped_pixels=mapped,
        rest_pixels=rest,
        mapped_positive=mapped_y,
        rest_positive=rest_y,
        event=0,
        hazard="flood",
        key="fixture",
        group="low",
    )


def test_allocations_and_empty_strata():
    assert p.allocate(event(100, 100, 20, 1), 25, 0.5) == (12, 13)
    assert p.allocate(event(2, 100, 1, 4), 50, 0.3) == (2, 48)
    assert p.allocate(event(100, 2, 1, 1), 50, 0.3) == (48, 2)
    e = event(0, 100, 0, 9)
    assert p.allocate(e, 50, 0.3) == (0, 50)
    assert d.budget_probabilities(e, 100) == [1.0, 1.0, 1.0]
    with pytest.raises(ValueError, match="population"):
        d.budget_probabilities(e, 101)
    with pytest.raises(ValueError, match="positive"):
        d.budget_probabilities(event(0, 25, 0, 0), 25)


def test_both_intervals_census_degenerate_and_one_live_stratum():
    for form in ("limit", "yan-su"):
        e = event(10, 20, 2, 7)
        assert p.interval(e, 10, 20, 2, 7, form) == pytest.approx((0.3, 0.3))
        lower, upper = p.interval(event(0, 100, 0, 0), 0, 50, 0, 0, form)
        assert lower == 0
        assert upper == pytest.approx(p.Z**2 / (50 + p.Z**2))
        # Fully observed mapped stratum contributes a known fraction.
        lower, upper = p.interval(e, 10, 10, 2, 0, form)
        assert lower == pytest.approx(2 / 30)
        assert upper == pytest.approx(2 / 30 + 20 / 30 * p.Z**2 / (10 + p.Z**2))


def test_budget_boundaries_and_share_tolerance():
    assert p.needed([0.5] * 9, 0.2) == np.inf
    assert p.needed([0.2] * 9, 0.2) == 0
    assert p.needed([0.4] + [0.2] * 8, 0.2) == pytest.approx(50)
    assert p.needed([0.4] + [0.1] * 8, 0.2) == pytest.approx(np.sqrt(25 * 50))
    cuts = (0.205294259140, 0.3533794)
    assert p.share_group(0.205294259034, cuts) == "middle"
    assert p.share_group(0.205293, cuts) == "low"
    assert p.share_group(cuts[1], cuts) == "high"


def test_matched_budget_spends_each_fold_total_deterministically():
    folds = np.array([1, 0, 1, 1, 0])
    budgets = np.array([110, 28, 50, 30, 51])
    keys = ["e", "a", "c", "b", "d"]
    result = d.balanced_budgets(budgets, folds, keys)
    assert result.tolist() == [63, 40, 63, 64, 39]
    for k in (0, 1):
        assert budgets[folds == k].sum() == result[folds == k].sum()


def test_group_cutpoints_cannot_be_substituted():
    e = event(10, 90, 4, 10)
    e["group"] = "high"
    rows = [e, event(0, 500, 0, 11), event(0, 100, 0, 0)]
    data = d.binary_groups("flood", rows, (0.08, 0.3))
    assert data["events_H0"] == 2
    assert data["events_A_positive_H0"] == 1
    assert data["events_A_positive_H_positive"] == 1
    assert data["changed_allocation"] == data["changed_group"] == 1


def test_stopping_cap_zero_reference_and_first_stop(monkeypatch):
    monkeypatch.setattr(p, "SURVEYS", 8)
    zero = event(0, 9000, 0, 0)
    values = d.stopping_draws(zero, "yan-su", 0.5, {})
    assert np.all(values[:, 0] == 1600)
    assert np.all(values[:, 1] == 1)
    assert np.all(values[:, 2] == 0)
    assert np.isnan(values[:, 3]).all()
    observed = p.stopping_draws(event(5000, 4000, 5000, 4000))[0]
    assert np.all(observed["points"] == 50)
    assert np.all(observed["met"] == 1)


def test_stopping_criterion_and_reference_relative_target_can_differ(monkeypatch):
    monkeypatch.setattr(p, "SURVEYS", 3)
    monkeypatch.setattr(p, "LADDER", (50, 100))
    monkeypatch.setattr(p, "draw_more", lambda *args: (np.zeros(3), np.zeros(3)))
    monkeypatch.setattr(p, "estimate", lambda *args: np.array([0.25, 0.11, 0.02]))
    monkeypatch.setattr(p, "interval", lambda *args, **kw: (np.zeros(3), np.array([0.08, 0.03, 0.02])))
    arr = d.stopping_draws(event(0, 1000, 0, 100), "yan-su", 0.5, {})
    assert arr[:, 0].tolist() == [50, 50, 100]
    assert arr[:, 2].tolist() == [1, 1, 0]
    assert arr[:, 3].tolist() == [0, 1, 1]


@pytest.mark.parametrize("script", ["planning.py", "diagnostics.py", "budget_grid.py", "tables.py",
                                    "../figure_confirmation.py"])
def test_standalone_help_from_another_directory(tmp_path, script):
    path = (Path(p.__file__).parent / script).resolve()
    run = subprocess.run(
        [sys.executable, "-B", str(path), "--help"], cwd=tmp_path, text=True, capture_output=True
    )
    assert run.returncode == 0, run.stderr
    assert "--out" in run.stdout


@pytest.mark.parametrize(("evidence", "analysis"), [
    ("submission_evidence", "planning"),
    ("submission_evidence_20261215", "planning_20261227"),
])
def test_archive_inputs(tmp_path, evidence, analysis):
    audit = tmp_path / evidence / "stored_audit"
    audit.mkdir(parents=True)
    (audit / "fixed_development_cuts.csv").write_text(
        "hazard,development_cut_low,development_cut_high\nflood,0.05,0.2\n"
    )
    results = tmp_path / analysis / "results"
    results.mkdir(parents=True)
    assert archive_paths.archived_results(tmp_path) == results
    assert p.cutpoints(tmp_path, "flood") == (0.05, 0.2)
    # Without the full attachment the next missing input is the confirmation summary.
    with pytest.raises(ValueError, match=r"Missing summary input: .*summary\.csv"):
        figure_confirmation.collect(tmp_path)


@pytest.mark.parametrize(("resolver", "name", "dated"), [
    (archive_paths.archived_results, "planning", "planning_20261227"),
    (archive_paths.stored_audit, "submission_evidence", "submission_evidence_20261215"),
])
def test_missing_and_duplicate_archive_directories(tmp_path, resolver, name, dated):
    with pytest.raises(FileNotFoundError, match=f"{name} or {dated}"):
        resolver(tmp_path)
    (tmp_path / name).mkdir()
    (tmp_path / dated).mkdir()
    with pytest.raises(ValueError, match="Extract each archive separately"):
        resolver(tmp_path)


@pytest.mark.parametrize("directory", ["planning", "planning_20261227"])
def test_diagnostic_cli_reads_data_only(tmp_path, directory):
    archive = tmp_path / "archive"
    files = archive / directory
    files.mkdir(parents=True)
    (files / "planning.py").write_text("raise RuntimeError('archive code executed')")
    cmd = [sys.executable, "-B", d.__file__, "--archive", str(archive), "--out"]
    out = tmp_path / "output"
    missing = subprocess.run([*cmd, str(out)], text=True, capture_output=True)
    assert missing.returncode == 2 and "check input files" in missing.stderr
    assert not out.exists()
    clash = subprocess.run([*cmd, str(archive)], text=True, capture_output=True)
    assert clash.returncode == 2 and "new directory" in clash.stderr


def test_matched_table_uses_unrounded_contrasts_and_equal_totals():
    from tools.planning import tables

    rows = []
    for hazard, _ in tables.HAZARDS:
        for group, _ in tables.GROUPS:
            for rule, pct in (("matched", "21.787"), ("P/N", "46.223"), ("sqrt", "40.005")):
                rows.append(dict(hazard=hazard, P_share_group=group, events="10", rule=rule,
                                 total_budget="1000", mean_met_reference_pct=pct,
                                 minus_even_pp="18.218", ci_low_pp="10.7", ci_high_pp="26.94"))
    output = tables.matched_rows(rows)
    assert "21.8 & 46.2 & 40.0 & $18.2" in output[1]
    rows[-1]["total_budget"] = "999"
    with pytest.raises(ValueError, match="Unequal point totals"):
        tables.matched_rows(rows)


def test_bounded_apportionment_preserves_total_and_uses_key_to_break_ties():
    from tools.planning.allocation import proportional

    result = proportional([1, 1, 1], 77, ["b", "c", "a"])
    np.testing.assert_array_equal(result, [26, 25, 26])
    np.testing.assert_array_equal(proportional([1, 1e6, 100], 7000, list("abc")), [25, 6400, 575])
    for total in (75, 76, 3000, 19199, 19200):
        arr = proportional([4.2, 80, 27.1], total, list("xyz"))
        assert arr.sum() == total and min(arr) >= 25 and max(arr) <= 6400
    for bad in ([0, 1], [-1, 1], [float("nan"), 1], [np.inf, 1]):
        with pytest.raises(ValueError):
            proportional(bad, 100, ["a", "b"])
    with pytest.raises(ValueError, match="Infeasible"):
        proportional([1, 2], 49, ["a", "b"])


def test_square_root_allocation_uses_continuous_weights_with_integer_total():
    from tools.planning.allocation import designs

    values = np.array([25.0001, 6399.999, 100., 400.])
    folds = np.array([0, 0, 1, 1])
    data = designs(np.log(values), np.log(values[::-1]), folds, list("dcba"))
    np.testing.assert_array_equal(data["sqrt"], [378, 6048, 167, 333])
    np.testing.assert_array_equal(data["double"], [51, 6400, 200, 800])
    np.testing.assert_array_equal(data["reference"], [400, 100, 6400, 26])


def test_exploratory_rules_match_limits_and_allow_unused_points():
    from tools.planning.allocation import alternatives, priority

    d = np.array([30., 90., 200., 320.])
    keys = list("abdc")
    # At most two events can be topped up, one indivisible point is unused.
    np.testing.assert_array_equal(priority(d, 309, 2, keys), [69, 189, 25, 25])
    schedules = alternatives(d, 640, keys, np.array([0., .2]), np.array([-.2, .3]))
    assert len(schedules) == 26
    for name, values in schedules.items():
        mult = name.partition("@")[2]
        cap = round(640 * float(mult or 1))
        assert 25 <= values.min() <= values.max() <= 6400
        assert values.sum() <= cap
        if not name.startswith(("price", "priority")):
            assert values.sum() == cap
    np.testing.assert_array_equal(schedules["matched@0.25"], [40] * 4)


def test_training_residuals_exclude_evaluation_fold():
    from tools.planning.allocation import designs

    keys = list("abcdefghij")
    log_d = np.linspace(4, 6, 10)
    shares = np.linspace(-3, -1, 10)
    fold = np.repeat(np.arange(5), 2)
    before = log_d.copy()
    after = before.copy()
    after[:2] += 1
    runs = [designs(log_d, y, fold, keys, shares, d.p.fit_line) for y in (before, after)]
    for k in runs[0]:
        if k != "reference":
            np.testing.assert_array_equal(runs[0][k][:2], runs[1][k][:2])


def test_budget_sensitivity_distinguishes_spent_points_and_cap():
    from tools.planning import tables

    rows = []
    for hazard, _ in tables.HAZARDS:
        for mult in ("@0.25", "@0.5", "", "@2", "@4"):
            for k in ("matched", "P/N", "sqrt", "price_0.25"):
                rows.append(dict(hazard=hazard, P_share_group="all", rule=k + mult,
                                 total_budget="97" if k == "price_0.25" else "100",
                                 mean_met_reference_pct="73.42", minus_even_pp="-4.91",
                                 ci_low_pp="-8.87", ci_high_pp="-1.20"))
    lines = tables.budget_rows(rows)
    assert "0.5 & 100 & 97" in lines[2] and "$-4.9" in lines[2]
    rows[-1]["total_budget"] = "101"
    with pytest.raises(ValueError, match="exceeded its cap"):
        tables.budget_rows(rows)


def test_planning_table_matches_archived_lf_under_windows_defaults(tmp_path, monkeypatch):
    from tools.planning import tables

    write_text = Path.write_text

    def windows_write(path, text, encoding=None, errors=None, newline=None):
        return write_text(path, text, encoding=encoding, errors=errors,
                          newline="\r\n" if newline is None else newline)

    monkeypatch.setattr(Path, "write_text", windows_write)
    target = tmp_path / "example.tex"
    tables.write_tex(target, ["Area", "1 km²"])
    assert target.read_bytes() == "Area\n1 km²\n".encode("utf-8")
    tables.table(target, "Areas", "tab:areas", "l", [r"Area \\"])
    assert b"\r" not in target.read_bytes()
    assert target.read_bytes().endswith(b"\\end{table}\n")


def test_budget_grid_matches_even_by_fold_with_rounding_and_caps():
    from tools.planning import budget_grid as grid

    folds = np.array([1, 1, 1, 2, 2])
    d = np.array([25., 36., 42., 6400., 6300.])
    points = grid.schedules(d, folds, np.array(list("bacde")), [25, 90, 100, 400])
    # 70% of 22805 is 15963.5, a tie rounded to the even integer.
    ties = grid.schedules(np.array([5700., 5700., 5700., 5705.]), np.ones(4),
                          np.array(list("abcd")), [70])
    np.testing.assert_array_equal(ties.sum(axis=2), [[15964, 15964]])
    assert points.shape == (4, 2, 5)
    assert 25 <= points.min() and points.max() <= 6400
    np.testing.assert_array_equal(points[2, 0, :3], [34, 35, 34])
    for label, expected in [(1, [75, 93, 103, 412]), (2, [3175, 11430, 12700, 12800])]:
        for policy in (0, 1):
            np.testing.assert_array_equal(points[:, policy, folds == label].sum(axis=1), expected)


def test_budget_grid_resamples_linked_groups_and_limits_band_to_flood_grid():
    from tools.planning import budget_grid as grid

    delta = np.array([[1, 1, 1], [2, 2, 2], [10, 10, -10]])
    links = np.array([1, 1, 2])
    lo, hi, radius = grid.intervals(delta, links, np.array([True, True, False]))
    np.testing.assert_allclose(lo, [1, 2, -10])
    np.testing.assert_allclose(hi, [1, 2, 10])
    assert radius == pytest.approx(0)
    assert grid.intervals(delta, links, np.zeros(3, bool))[2] is None


def test_grid_table_omits_original_levels_and_checks_duplicate_results():
    from tools.planning import budget_grid as grid, tables

    def row(name, pct):
        return dict(hazard=name, multiple=str(pct/100), even_pct="54.0", root_pct="55.5",
                    root_minus_even_pp="1.5", lo_pp="-3", hi_pp="4.5")

    common = [row(h, v) for h in ("flood", "fire") for v in grid.COMMON]
    detail = [row("flood", v) for v in grid.FINE]
    lines = tables.grid_rows(common, detail)
    assert len(lines) == 25 and any(x.startswith("0.90 & ") for x in lines)
    assert not any(x.startswith("1.00 & ") for x in lines)
    detail[-1]["root_pct"] = "5.5"
    with pytest.raises(ValueError, match="disagree"):
        tables.grid_rows(common, detail)
