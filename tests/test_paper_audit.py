"""Small planted fixtures for the public read-only audit; no model or GPU imports."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from obsflood import paper_audit as audit


def csv_file(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stored_world(tmp_path):
    root = tmp_path / "runs"
    pilot = root / "r12_full/pilot"
    events = []
    for name, unit, p, a, value in [("private-a", "private-group", 9., 5, 1),
                                   ("private-b", "private-group", 19., 0, 0),
                                   ("private-c", "private-group-c", 29., 15, 1)]:
        base = dict(hazard="flood", event=name, unit=unit, fold=0, pred=p, true=a, pixels=100)
        events.append(dict(**base, check="C1", method="event, two-sided", n=0, value=value, width=.6))
        for method in ("stratified Wilson", "difference"):
            events.append(dict(**base, check="C2", method=method, n=50, value=.9, width=.1))
    csv_file(pilot / "confirm/events.csv", events)
    csv_file(pilot / "alloc/mass_events.csv", [dict(hazard="flood", event_number=i, predicted_share=s, covered=1)
                                              for i, s in enumerate((.1, .2, .3))])
    return root


def snapshots(root):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def test_stored_audit_widths_groups_zero_area_and_inputs_unchanged(tmp_path):
    root = stored_world(tmp_path)
    before = snapshots(root)
    result = audit.run_audit(root, tmp_path / "out", hazards=("flood",))
    assert result["status"] == "complete"
    assert snapshots(root) == before
    with (tmp_path / "out/heldout_width_scales.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    # hA is undefined for zero-reference events: omit only that ratio, retain event coverage.
    assert int(rows[0]["events"]) == 3 and int(rows[0]["reference_positive_events"]) == 2
    assert float(rows[0]["median_halfwidth_A"]) == pytest.approx(.2)
    with (tmp_path / "out/event_vs_group_weights.csv").open() as stream:
        c1 = next(r for r in csv.DictReader(stream) if r["check"] == "C1")
    assert float(c1["event_weighted_mean"]) == pytest.approx(2/3)
    assert float(c1["equal_group_mean"]) == pytest.approx(.75)
    text = (tmp_path / "out/keyed_confirmation.csv").read_text()
    assert "private-a" not in text and "private-group" not in text


def test_input_validation_and_output_isolation(tmp_path):
    root = stored_world(tmp_path)
    with pytest.raises(audit.AuditError, match="outside"):
        audit.run_audit(root, root / "new", hazards=("flood",))
    with pytest.raises(audit.AuditError, match="already exists"):
        audit.run_audit(root, tmp_path, hazards=("flood",))
    with pytest.raises(audit.AuditError, match="allow-development-arrays"):
        audit.run_audit(root, tmp_path / "out", mode="support", hazards=("flood",))
    with pytest.raises(audit.AuditError, match="Only development"):
        audit.run_audit(root, tmp_path / "out", mode="support", scope="confirmation",
                        allow_development_arrays=True, hazards=("flood",))
    path = root / "r12_full/pilot/confirm/events.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    rows[1]["unit"] = "wrong-group"
    csv_file(path, rows)
    with pytest.raises(audit.AuditError, match="unit/fold"):
        audit.run_audit(root, tmp_path / "out", hazards=("flood",))
    assert not (tmp_path / "out").exists()


def chip(tmp_path, cid, *, x=0, label=None, probability=.75, crs="EPSG:32632", time="2020-01-01T12:00:00"):
    label = np.array([[1, 0], [1, 0]], np.uint8) if label is None else np.asarray(label, np.uint8)
    meta = dict(chip_id=cid, event="private-event", label_scheme="water2", post_time=time,
                grid=dict(crs=crs, transform=[10., 0., x, 0., -10., 100.], width=2, height=2))
    path, view = tmp_path / f"{cid}.npz", tmp_path / f"{cid}-view.npz"
    np.savez(path, label=label, valid=np.ones_like(label), __meta__=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))
    z = np.full((1, 2, 2), np.log(probability/(1-probability)), np.float32)
    np.savez(view, z=z)
    return dict(id=cid, path=path, view=view, meta=meta)


def test_exact_native_union_and_first_valid_prediction_policy(tmp_path):
    a = chip(tmp_path, "a", label=[[1, 0], [1, 0]])
    b = chip(tmp_path, "b", x=10, label=[[0, 1], [0, 1]], probability=.5)
    geometric = audit.overlap_event([a, b])
    assert geometric["partial_pairs"] == 1
    assert geometric["geometric_excess_fraction"] == pytest.approx(.25)
    result = audit.unique_support([b, a], 0, 1)  # input order cannot change chosen prediction
    assert result["N_original"] == 8 and result["N_unique"] == 6
    assert result["A_original"] == result["A_unique"] == 4
    assert result["P_original"] == pytest.approx(5)
    assert result["P_unique"] == pytest.approx(4)
    assert result["mapped_pixels_unique"] == 6
    assert result["overlap_max_probability_difference"] == pytest.approx(.25)


def test_invalid_first_observation_does_not_hide_valid_later_one(tmp_path):
    a = chip(tmp_path, "a", label=[[255, 0], [1, 0]])
    b = chip(tmp_path, "b", label=[[1, 0], [1, 0]])
    result = audit.unique_support([a, b], 0, 1)
    assert result["N_original"] == 7 and result["N_unique"] == 4
    assert result["A_unique"] == 2


@pytest.mark.parametrize("kind,reason", [
    ("label", "overlapping_valid_labels_disagree"),
    ("date", "overlap_acquisition_time_conflict"),
    ("unknown", "overlap_acquisition_time_unknown"),
    ("crs", "cross_crs"),
    ("align", "unaligned"),
])
def test_ambiguous_support_is_explicitly_refused(tmp_path, kind, reason):
    a = chip(tmp_path, "a")
    kwargs = {"label": {"label": [[0, 0], [1, 0]]}, "date": {"time": "2020-01-02T12:00:00"},
              "unknown": {"time": ""}, "crs": {"crs": "EPSG:32633"}, "align": {"x": 5}}[kind]
    b = chip(tmp_path, "b", **kwargs)
    with pytest.raises(audit.SupportRefusal, match=reason):
        audit.unique_support([a, b], 0, 1)


def test_metadata_mode_never_decodes_label_arrays(tmp_path, monkeypatch):
    a, b = chip(tmp_path, "a"), chip(tmp_path, "b", x=10)
    root = tmp_path / "runs"
    folder = root / "chips/corpus_dev"
    folder.mkdir(parents=True)
    rows = []
    for c in (a, b):
        dest = folder / c["path"].name
        c["path"].replace(dest)
        rows.append(dict(chip_id=c["id"], file=dest.name, event="private-event"))
    csv_file(folder / "manifest.csv", rows)
    base = root / "r12_full/pilot/base"
    base.mkdir(parents=True)
    (base / "design.json").write_text(json.dumps(dict(events={"private-event": dict(
        fold=0, group="private-group", source="collection", set="corpus_dev", chips=["a", "b"])})))
    original = np.lib.npyio.NpzFile.__getitem__
    def guarded(self, key):
        assert key == "__meta__", "Metadata audit opened an image, label or logit array"
        return original(self, key)
    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", guarded)
    result = audit.run_audit(root, tmp_path / "out", mode="overlap", hazards=("flood",))
    assert result["status"] == "complete"
    assert "private-event" not in (tmp_path / "out/development_overlap.csv").read_text()


def test_support_api_reports_refusal_without_changing_sources(tmp_path):
    a, b = chip(tmp_path, "a"), chip(tmp_path, "b", label=[[0, 0], [1, 0]])
    root = tmp_path / "runs"
    folder = root / "chips/corpus_dev"
    base = root / "r12_full/pilot/base"
    views = base / "views"
    folder.mkdir(parents=True)
    views.mkdir(parents=True)
    manifest = []
    for c in (a, b):
        c["path"].replace(folder / f"{c['id']}.npz")
        c["view"].replace(views / f"{c['id']}.npz")
        manifest.append(dict(chip_id=c["id"], file=f"{c['id']}.npz", event="private-event"))
    csv_file(folder / "manifest.csv", manifest)
    (base / "design.json").write_text(json.dumps(dict(events={"private-event": dict(
        fold=0, group="private-group", source="collection", set="corpus_dev", chips=["a", "b"])})))
    cal = root / "r12_full/pilot/calib"
    cal.mkdir()
    (cal / "folds.json").write_text(json.dumps(dict(folds={"0": dict(cuts={}, cut_global=0, temperature=1)})))
    before = snapshots(root)
    result = audit.run_audit(root, tmp_path / "out", mode="support", hazards=("flood",), allow_development_arrays=True)
    assert result["status"] == "complete_with_refusals" and result["refused"] == 1
    assert "overlapping_valid_labels_disagree" in (tmp_path / "out/development_unique_support.csv").read_text()
    assert snapshots(root) == before


def test_default_module_import_is_standard_library_only():
    import subprocess
    import sys
    code = "import sys; from obsflood import paper_audit; assert 'numpy' not in sys.modules; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
