"""Small development populations for the planning and exploratory scripts."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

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


@pytest.mark.parametrize("script", ["planning.py", "diagnostics.py", "tables.py"])
def test_standalone_help_from_another_directory(tmp_path, script):
    path = Path(p.__file__).with_name(script)
    run = subprocess.run(
        [sys.executable, "-B", str(path), "--help"], cwd=tmp_path, text=True, capture_output=True
    )
    assert run.returncode == 0, run.stderr
    assert "--out" in run.stdout


def test_diagnostic_cli_reads_data_only(tmp_path):
    archive = tmp_path / "archive"
    files = archive / "planning_20261227"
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

    rows, effects = [], []
    for hazard, _ in tables.HAZARDS:
        for group, _ in tables.GROUPS:
            keys = dict(hazard=hazard, P_share_group=group, events="10")
            effects.append(dict(keys, curve_minus_matched_pp="24.4357", ci_low_pp="14.57", ci_high_pp="34.85"))
            for method, pct in (("matched", "21.787"), ("P/N", "46.223")):
                rows.append(dict(keys, subset="positive", predictor=method, total_budget="1000",
                                 mean_budget="100", mean_met_reference_pct=pct))
    output = tables.matched_rows(rows, effects)
    assert "21.8 & 46.2 & $24.4" in output[1]
    rows[-1]["total_budget"] = "999"
    with pytest.raises(ValueError, match="Unequal point totals"):
        tables.matched_rows(rows, effects)
