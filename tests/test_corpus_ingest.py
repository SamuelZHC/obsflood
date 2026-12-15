"""Ingest: row validation (EXCLUDED with a reason), dropped columns, duplicates, continent and exposure, per-dataset
failures, reader unit errors, merging and --limit."""
from __future__ import annotations

import json

import pytest

import corpus_fakes as fakes
from obsflood.config import ConfigError
from obsflood.corpus.ingest import (is_excluded, merge_manifest, note_flags, parse_datasets, run_ingest,
                                    validate_row, normalise_row)
from obsflood.io import read_csv, read_jsonl
from obsflood.schema import MANIFEST_COLUMNS


def _rows():
    rows = fakes.world_rows()
    kuro = rows["kurosiwo"]
    kuro[1]["post_date"] = "01/05/2021"                     # not ISO
    kuro[2]["minlon"] = float("nan")                        # no footprint
    kuro[3]["crs"] = "EPSG:not-a-code"
    kuro.append(dict(kuro[0]))                              # a repeated tile id
    rows["c2sms"][0]["transform"] = "1;2;3"
    rows["c2sms"][1]["pre_dates"] = ["2020-01-01", "2020-01-13"]
    return rows


def test_validation_marks_rows_excluded_with_reasons(tmp_path, monkeypatch):
    ctx = fakes.make_world(tmp_path, monkeypatch, rows=_rows())
    out = run_ingest(ctx)
    assert not out["errors"]
    report = out["reports"]["kurosiwo"]
    assert report["duplicates"] == 1 and report["excluded"] == 3
    assert set(report["problems"]) == {"post_date is not an ISO day", "footprint box missing or not finite",
                                       "crs does not parse"}
    rows = {r["tile_id"]: r for r in read_csv(tmp_path / "corpus" / "manifest" / "manifest.csv")}
    assert tuple(read_csv(tmp_path / "corpus" / "manifest" / "manifest.csv")[0]) == MANIFEST_COLUMNS
    bad = rows["kurosiwo/100_2"]
    assert is_excluded(bad) and "footprint" in bad["note"] and bad["continent"] == "" and bad["exposure"] == "read"
    assert rows["kurosiwo/100_0"]["continent"] == "Europe" and rows["kurosiwo/100_0"]["lon"]
    assert rows["c2sms/aaaa_0"]["note"].startswith("EXCLUDED: transform")
    assert rows["c2sms/aaaa_1"]["pre_dates"] == "2020-01-01;2020-01-13" and not is_excluded(rows["c2sms/aaaa_1"])
    assert rows["kurosiwo/205_0"]["exposure"] == "sealed" and rows["geoid/EMSR901_0"]["exposure"] == "sealed"
    assert out["datasets"]["kurosiwo"]["excluded"] == 3 and out["datasets"]["impactmesh"]["open"] == 5
    info = json.loads((tmp_path / "corpus" / "manifest" / "ingest_kurosiwo.json").read_text())
    assert info["summary"]["tiles"] == len([r for r in rows if r.startswith("kurosiwo/")])
    assert read_jsonl(tmp_path / "corpus" / "build" / "ingest_errors.jsonl") == []


def test_a_failing_dataset_keeps_the_previous_manifest(tmp_path, monkeypatch):
    ctx = fakes.make_world(tmp_path, monkeypatch)
    assert not run_ingest(ctx)["errors"]
    manifest = tmp_path / "corpus" / "manifest" / "manifest.csv"
    before = manifest.read_text()
    classes = fakes.install(monkeypatch)

    def broken(self):
        yield from ()
        raise OSError("archive unreadable")

    classes["geoid"].discover = broken
    out = run_ingest(ctx, ["geoid", "c2sms"])
    assert [e["dataset"] for e in out["errors"]] == ["geoid"] and out["manifest"] is None
    assert manifest.read_text() == before                                  # not rewritten after a failure
    errors = read_jsonl(tmp_path / "corpus" / "build" / "ingest_errors.jsonl")
    assert errors[0]["dataset"] == "geoid" and "archive unreadable" in errors[0]["error"]
    # a subset run re-merges the other datasets' ingest files
    fakes.install(monkeypatch)
    out = run_ingest(ctx, "c2sms")
    assert out["manifest"] is not None and manifest.read_text() == before


def test_unit_errors_and_limit_block_the_freeze(tmp_path, monkeypatch):
    from obsflood.corpus.split import run_freeze, run_split
    ctx = fakes.make_world(tmp_path, monkeypatch, unit_errors=[{"unit": "<sealed>", "error": "OSError"}])
    out = run_ingest(ctx)
    assert len(out["unit_errors"]) == 6 and out["manifest"] is not None
    run_split(ctx)
    with pytest.raises(ConfigError, match="could not read"):
        run_freeze(ctx)
    fakes.install(monkeypatch)
    out = run_ingest(ctx, limit=3)
    assert all(s["tiles"] <= 3 for s in out["datasets"].values())
    run_split(ctx)
    with pytest.raises(ConfigError, match="--limit"):
        run_freeze(ctx)
    run_ingest(ctx)
    run_split(ctx)
    assert run_freeze(ctx)


def test_merge_refuses_duplicate_tiles_across_files(tmp_path):
    folder = tmp_path / "manifest"
    folder.mkdir()
    row = {c: "" for c in MANIFEST_COLUMNS}
    row.update(tile_id="c2sms/a", dataset="c2sms")
    from obsflood.io import write_csv
    write_csv(folder / "ingest_c2sms.csv", [row], MANIFEST_COLUMNS)
    write_csv(folder / "ingest_sen1floods11.csv", [row], MANIFEST_COLUMNS)
    with pytest.raises(ConfigError, match="appears in"):
        merge_manifest(tmp_path, ["c2sms", "sen1floods11"])
    write_csv(folder / "ingest_c2sms.csv", [{"tile_id": "x"}], ["tile_id"])
    with pytest.raises(ConfigError, match="columns"):
        merge_manifest(tmp_path, ["c2sms"])


def test_small_helpers():
    cfg = {"corpus": {"datasets": ["kurosiwo", "geoid"]}}
    assert parse_datasets(None, cfg) == ["kurosiwo", "geoid"]
    assert parse_datasets(["c2sms,geoid", "c2sms"], cfg) == ["c2sms", "geoid"]
    with pytest.raises(ConfigError):
        parse_datasets("nowhere", cfg)
    assert note_flags("tree=main;local_images=1, local_labels=0 x") == {"tree": "main", "local_images": "1",
                                                                         "local_labels": "0"}
    from collections import Counter
    dropped = Counter()
    row = normalise_row({"tile_id": "c2sms/a", "dataset": "c2sms", "transform": (10, 0, 5, 0, -10, 7),
                         "width": 3.0, "pwater": 1.0}, dropped)
    assert row["transform"] == "10.0;0.0;5.0;0.0;-10.0;7.0" and dropped == {"pwater": 1}
    row.update(event_id="c2sms:e", minlon="1", minlat="2", maxlon="1.1", maxlat="2.1", asserts="DW", height="")
    problems, warnings = validate_row(row, "c2sms")
    assert problems == [] and set(warnings) == {"crs", "height"} and row["width"] == "3"
    row["event_id"] = "other:e"
    assert "event_id is not '<dataset>:<event>'" in validate_row(row, "c2sms")[0]
