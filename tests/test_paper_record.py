"""Integrity and no-overwrite guarantees on tiny invented record artifacts."""
from __future__ import annotations

import hashlib
import json

import pytest

from obsflood.r12 import record as R


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


@pytest.fixture
def source(tmp_path):
    ledger, run = tmp_path / "ledger", tmp_path / "run" / "pilot"
    write_json(run / "base/design.json", {"k": 2})
    paths = R.pipeline_files(run, "flood")
    for p in paths[1:]:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"invented small pipeline content")
    aggregate = hashlib.sha256()
    for p in paths:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        aggregate.update(f"{p.relative_to(run).as_posix()}:{digest}\n".encode())
    reg = {"schema": "obsflood.r14_confirmation", "run": "r12_full", "commit": "frozen",
           "parts": {"flood": {"pipeline_sha256": aggregate.hexdigest()}},
           "doc_sha256": hashlib.sha256(b"frozen protocol").hexdigest(),
           "config_sha256": hashlib.sha256(b"{}").hexdigest()}
    write_json(ledger / "registration.json", reg)
    write_json(ledger / "rows_flood.json", {"rows": [{"method": "design-based Normal", "value": .81}]})
    sha = hashlib.sha256((ledger / "registration.json").read_bytes()).hexdigest()
    mark = {"part": "flood", "registration_sha256": sha}
    write_json(ledger / "STARTED_flood.json", mark)
    write_json(ledger / "DONE_flood.json", {**mark, "rows_sha256": hashlib.sha256(
        (ledger / "rows_flood.json").read_bytes()).hexdigest()})
    (ledger / "protocol_at_read_R14_SPEC.md").write_bytes(b"frozen protocol")
    (ledger / "resolved_configuration_at_read.json").write_bytes(b"{}")
    (run / "confirm").mkdir()
    (run / "confirm/summary.csv").write_text("hazard,check,method,n,mean,median width\n"
                                           "flood,C2,design-based Normal,50,.81,.21\n")
    return ledger, run


def test_default_export_and_verify_never_hash_pipeline_content(source, tmp_path, monkeypatch):
    ledger, run = source
    original = {p: p.read_bytes() for p in ledger.iterdir()}

    def forbidden(path):
        raise AssertionError(f"pipeline content was hashed: {path}")

    monkeypatch.setattr(R, "_hash_file", forbidden)
    out = tmp_path / "export"
    result = R.export_record(ledger, out, run_dir=run)
    assert not result["pipeline_verified"] and result["parts"] == {"flood": "done"}
    assert R.verify_record(out)["status"] == "verified"
    assert not R.verify_record(out)["pipeline_verified"]
    assert original == {p: p.read_bytes() for p in ledger.iterdir()}
    assert "Difference, design-based Wald" in (out / "summary.md").read_text()
    assert "design-based Normal" in (out / "confirmation/summary.csv").read_text()


def test_full_hash_checks_frozen_aggregate_and_detects_a_changed_checkpoint(source, tmp_path):
    ledger, run = source
    out = tmp_path / "export"
    assert R.export_record(ledger, out, run_dir=run, hash_pipeline=True)["pipeline_verified"]
    assert R.verify_record(out, run_dir=run, hash_pipeline=True)["pipeline_verified"]
    (run / "base/models/hold_0/model.pt").write_bytes(b"changed checkpoint")
    assert R.verify_record(out)["status"] == "verified"  # summaries only, explicitly not a model check
    with pytest.raises(R.RecordError, match="pipeline differs"):
        R.verify_record(out, run_dir=run, hash_pipeline=True)


def test_changed_rows_or_snapshots_refuse_export_before_output_is_created(source, tmp_path):
    ledger, run = source
    out = tmp_path / "export"
    (ledger / "rows_flood.json").write_bytes(b"changed")
    with pytest.raises(R.RecordError, match="stored rows"):
        R.export_record(ledger, out, run_dir=run)
    assert not out.exists()


def test_export_does_not_overwrite_and_allows_an_empty_output_directory(source, tmp_path):
    ledger, run = source
    out = tmp_path / "export"
    out.mkdir()
    R.export_record(ledger, out, run_dir=run)
    before = (out / "export_manifest.json").read_bytes()
    with pytest.raises(R.RecordError, match="not empty"):
        R.export_record(ledger, out, run_dir=run)
    assert (out / "export_manifest.json").read_bytes() == before
    with pytest.raises(R.RecordError, match="separate"):
        R.export_record(ledger, ledger / "new", run_dir=run)


def test_verification_checks_export_manifest_and_data_integrity(source, tmp_path):
    ledger, run = source
    out = tmp_path / "export"
    R.export_record(ledger, out, run_dir=run)
    (out / "summary.md").write_bytes(b"changed summary")
    with pytest.raises(R.RecordError, match="changed exported file"):
        R.verify_record(out)
    (out / "export_manifest.json").write_bytes(b"{}")
    with pytest.raises(R.RecordError, match="manifest checksum"):
        R.verify_record(out)


def test_no_registration_is_never_created(tmp_path):
    with pytest.raises(R.RecordError, match="never creates"):
        R.export_record(tmp_path / "absent", tmp_path / "export")
    assert not (tmp_path / "absent").exists() and not (tmp_path / "export").exists()


def test_wrong_frozen_snapshot_and_missing_full_hash_source_are_rejected(source, tmp_path):
    ledger, _ = source
    (ledger / "protocol_at_read_R14_SPEC.md").write_bytes(b"new protocol")
    with pytest.raises(R.RecordError, match="snapshot differs"):
        R.export_record(ledger, tmp_path / "export")
    (ledger / "protocol_at_read_R14_SPEC.md").write_bytes(b"frozen protocol")
    out = tmp_path / "export"
    R.export_record(ledger, out)
    with pytest.raises(R.RecordError, match="requires an existing"):
        R.verify_record(out, hash_pipeline=True)


def test_missing_export_file_and_unlisted_file_are_refused(source, tmp_path):
    ledger, run = source
    out = tmp_path / "export"
    R.export_record(ledger, out, run_dir=run)
    summary = out / "summary.md"
    saved = summary.read_bytes()
    summary.unlink()
    with pytest.raises(R.RecordError, match="missing"):
        R.verify_record(out)
    summary.write_bytes(saved)
    (out / "unlisted.txt").write_text("not in manifest")
    with pytest.raises(R.RecordError, match="inventory"):
        R.verify_record(out)


def test_symlinks_in_source_export_or_output_are_refused(source, tmp_path):
    ledger, run = source
    out = tmp_path / "export"
    R.export_record(ledger, out, run_dir=run)
    rows = out / "registration/rows_flood.json"
    rows.unlink()
    rows.symlink_to(ledger / "rows_flood.json")
    with pytest.raises(R.RecordError, match="directory|symlink"):
        R.verify_record(out)
    empty = tmp_path / "empty"
    empty.mkdir()
    link = tmp_path / "link"
    link.symlink_to(empty, target_is_directory=True)
    with pytest.raises(R.RecordError, match="symlink"):
        R.export_record(ledger, link, run_dir=run)
    original = ledger / "rows_flood.json"
    moved = ledger / "saved_rows.json"
    original.rename(moved)
    original.symlink_to(moved.name)
    with pytest.raises(R.RecordError, match="symlink"):
        R.export_record(ledger, tmp_path / "newexport", run_dir=run)


def test_done_marker_without_started_marker_is_an_incomplete_record(source, tmp_path):
    ledger, _ = source
    (ledger / "STARTED_flood.json").unlink()
    with pytest.raises(R.RecordError, match="STARTED"):
        R.export_record(ledger, tmp_path / "export")
