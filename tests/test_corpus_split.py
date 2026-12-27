"""Split outputs, the freeze (refusals, supersession), verify, status and the 'corpus' command line."""
from __future__ import annotations

import shutil

import pytest

import corpus_fakes as fakes
from obsflood.cli import main
from obsflood.config import ConfigError
from obsflood.corpus.ingest import run_ingest
from obsflood.corpus.split import fold_params, pilot_folds, run_freeze, run_split, run_verify, select_cal
from obsflood.freeze import FreezeError, load_freeze
from obsflood.io import read_csv, read_json
from obsflood.schema import SPLIT_COLUMNS


def test_split_outputs(tmp_path, monkeypatch):
    ctx = fakes.make_world(tmp_path, monkeypatch)
    run_ingest(ctx)
    out = run_split(ctx)
    folder = tmp_path / "corpus" / "manifest"
    split_rows = read_csv(folder / "split.csv")
    assert tuple(split_rows[0]) == SPLIT_COLUMNS and len(split_rows) == 85
    record = read_json(folder / "split.json")
    assert record["schema"] == "obsflood.split" and record["salt"] == ctx.cfg["corpus"]["folds"]["salt"]
    assert set(record["folds"]) == {"0", "1", "2"} and set(record["lodo"]) == {"kurosiwo", "impactmesh", "geoid"}
    assert "Europe" in record["loro"] and record["loro"]["North_America"]["continent"] == "North America"
    assert record["counts"]["roles"] == out["roles"] and record["counts"]["tiles"] == 85
    assert (folder / "exposure.yaml").read_bytes() == open("configs/exposure.yaml", "rb").read()
    clusters = read_csv(folder / "clusters.csv")
    assert {c["cluster"] for c in clusters} == set(record["clusters"]) == {r["cluster"] for r in split_rows}
    linked = [c for c in clusters if c["links"]]
    assert linked and linked[0]["links"] == "kurosiwo:273|kurosiwo:277" and "link:1" in linked[0]["edges"]
    # every DEV tile carries its cluster's fold; the fold of a cluster is its test fold
    fold_of = {c: e["fold"] for c, e in record["clusters"].items()}
    for row in split_rows:
        if row["role"] == "DEV":
            assert int(row["fold"]) == fold_of[row["cluster"]]
            assert row["cluster"] in record["folds"][str(row["fold"])]["test"]
    # a rerun is identical (deterministic)
    again = read_json(folder / "split.json")
    run_split(ctx)
    rerun = read_json(folder / "split.json")
    for key in ("folds", "lodo", "loro", "clusters", "pilot"):
        assert rerun[key] == again[key]


def test_identical_resplit_keeps_the_freeze(tmp_path, monkeypatch):
    """Regression: split.json carried the wall-clock time of the split, so re-running an unchanged split gave a new
    freeze id and 'corpus freeze' demanded --supersede. The time now goes to the unfrozen manifest/split_run.json."""
    import itertools
    from obsflood.corpus import split as split_mod
    stamps = (f"2026-10-26T16:00:{s:02d}" for s in itertools.count())
    monkeypatch.setattr(split_mod, "now_iso", lambda: next(stamps))           # every split run at another time
    ctx = fakes.make_world(tmp_path, monkeypatch)
    run_ingest(ctx)
    run_split(ctx)
    folder = tmp_path / "corpus" / "manifest"
    first_bytes = (folder / "split.json").read_bytes()
    first = run_freeze(ctx)
    first_created = load_freeze(tmp_path / "corpus").record["params"]["split_created"]
    run_split(ctx)                                                            # identical inputs, later time
    assert (folder / "split.json").read_bytes() == first_bytes
    assert run_freeze(ctx) == first and load_freeze(tmp_path / "corpus").freeze_id == first
    assert not (tmp_path / "corpus" / "DECISIONS.jsonl").exists()
    assert "created" not in read_json(folder / "split.json")["params"]
    assert first_created and read_json(folder / "split_run.json")["created"] > first_created
    assert split_mod.split_created(tmp_path / "corpus") == read_json(folder / "split_run.json")["created"]
    # 'corpus status' shows that time, not 'None'
    import logging
    from obsflood.corpus.build import run_status
    messages = []
    handler = logging.Handler()
    handler.emit = lambda record: messages.append(record.getMessage())
    logger = logging.getLogger("obsflood")
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        run_status(ctx)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    created = read_json(folder / "split_run.json")["created"]
    assert [m for m in messages if m.startswith("split.json:") and f"(created {created})" in m], messages
    (folder / "split.json").write_bytes(first_bytes + b"\n")                # another split.json: time unknown
    assert split_mod.split_created(tmp_path / "corpus") is None


def test_freeze_refusals_and_supersession(tmp_path, monkeypatch):
    ctx = fakes.make_world(tmp_path, monkeypatch)
    with pytest.raises(ConfigError, match="corpus ingest"):
        run_split(ctx)
    run_ingest(ctx)
    run_split(ctx)
    folder = tmp_path / "corpus" / "manifest"
    # a changed split file is refused
    original = (folder / "split.csv").read_text()
    (folder / "split.csv").write_text(original.replace(",DEV,", ",T1,", 1))
    with pytest.raises(ConfigError, match="changed after the split"):
        run_freeze(ctx)
    (folder / "split.csv").write_text(original)
    first = run_freeze(ctx)
    assert run_freeze(ctx) == first                                    # identical content: reused
    # an exposure record edited after the split is refused
    edited = tmp_path / "exposure.yaml"
    shutil.copyfile("configs/exposure.yaml", edited)
    edited.write_text(edited.read_text() + "\n# edited\n")
    ctx.cfg["corpus"]["exposure"] = str(edited)
    with pytest.raises(ConfigError, match="changed after the split"):
        run_freeze(ctx)
    with pytest.raises(ConfigError, match="exposure record changed"):  # the rows were decided by the old record
        edited.write_text(edited.read_text().replace("default: xsensor", "default: read"))
        run_split(ctx)
    ctx.cfg["corpus"]["exposure"] = "configs/exposure.yaml"
    # a new split (other salt) needs --supersede
    ctx.cfg["corpus"]["folds"]["salt"] = "another salt"
    run_split(ctx)
    with pytest.raises(FreezeError, match="supersede"):
        run_freeze(ctx)
    second = run_freeze(ctx, supersede="new salt for the test")
    assert second != first and load_freeze(tmp_path / "corpus").freeze_id == second
    assert "new salt for the test" in (tmp_path / "corpus" / "DECISIONS.jsonl").read_text()
    assert run_verify(ctx) == 0


def test_verify_detects_inconsistent_roles(tmp_path, monkeypatch):
    ctx = fakes.make_world(tmp_path, monkeypatch)
    run_ingest(ctx)
    run_split(ctx)
    folder = tmp_path / "corpus" / "manifest"
    # forge a consistent-looking split whose T1 tile became DEV, then freeze it by hand
    rows = read_csv(folder / "split.csv")
    target = next(r for r in rows if r["role"] == "T1")
    target["role"] = "DEV"
    from helpers import freeze_from
    manifest = read_csv(folder / "manifest.csv")
    freeze_from(tmp_path / "forged", manifest, {r["tile_id"]: r["role"] for r in rows},
                clusters={r["tile_id"]: r["cluster"] for r in rows})
    import dataclasses
    forged = fakes.Context(cfg=ctx.cfg, local_path=ctx.local_path)
    forged.__dict__["local"] = dataclasses.replace(ctx.local, corpus_root=tmp_path / "forged")
    assert run_verify(forged) == 1


def test_unsafe_links_are_directional():
    from obsflood.corpus.split import unsafe_links
    rows = [{"event_id": "kurosiwo:277", "exposure": "sealed"}, {"event_id": "kurosiwo:273", "exposure": "read"}]
    links = [("kurosiwo:273", "kurosiwo:277")]
    assert unsafe_links(rows, links) == 0                                # both present
    assert unsafe_links(rows[:1], links) == 0                            # only the sealed side: harmless
    assert unsafe_links(rows[1:], links) == 1                            # the dependent side alone: refused
    assert unsafe_links([], links) == 0


def test_freeze_refuses_a_dependent_event_without_its_sealed_partner(tmp_path, monkeypatch):
    rows = fakes.world_rows()
    rows["kurosiwo"] = [r for r in rows["kurosiwo"] if r["event_id"] != "kurosiwo:277"]
    ctx = fakes.make_world(tmp_path, monkeypatch, rows=rows)
    run_ingest(ctx)
    run_split(ctx)
    assert read_json(tmp_path / "corpus" / "manifest" / "split.json")["counts"]["links_unsafe"] == 1
    with pytest.raises(ConfigError, match="link"):
        run_freeze(ctx)


def test_cal_never_drains_a_dataset_and_params():
    comp = {"a": {"n": 10, "datasets": {"k": 10}}, "b": {"n": 3, "datasets": {"c": 3}},
            "c": {"n": 2, "datasets": {"k": 2}}, "d": {"n": 2, "datasets": {"k": 2}}}
    cal = select_cal(["a", "b", "c", "d"], comp, fraction=0.15, salt="s", tag="t", max_fraction=0.3)
    assert "b" not in cal and "a" not in cal and cal                    # c: one cluster only; a: too big
    assert select_cal(["a"], comp, fraction=0.0, salt="s", tag="t") == []
    with pytest.raises(ConfigError):
        fold_params({"corpus": {"folds": {"cal_fraction": 1.5}}})
    assert pilot_folds({"corpus": {"pilot": {"folds": [3]}}}) == [3]
    assert pilot_folds({}) == [0, 1]                                     # configs/data.yaml corpus.pilot.folds


def test_command_line(tmp_path, monkeypatch):
    fakes.make_world(tmp_path, monkeypatch)
    common = ["--local-paths", str(tmp_path / "local_paths.yaml")]
    for item in fakes.OVERRIDES:
        common += ["--set", item]
    assert main(["prepare", "corpus", "status", *common]) == 0
    assert main(["prepare", "corpus", "ingest", *common]) == 0
    assert main(["prepare", "corpus", "ingest", "--datasets", "nowhere", *common]) == 2       # ConfigError -> exit 2
    assert main(["prepare", "corpus", "split", *common]) == 0
    assert main(["prepare", "corpus", "freeze", *common]) == 0
    assert main(["prepare", "corpus", "verify", *common]) == 0
    assert main(["prepare", "corpus", "build", "--scope", "pilot", "--workers", "0", *common]) == 0
    assert main(["prepare", "corpus", "status", *common]) == 0
    assert main(["prepare", "corpus", "fetch-geoid", "--scope", "pilot", "--list", "--shard-dir", str(tmp_path / "none"),
                 *common]) == 3                                                    # no offline shard index
    main(["prepare", "corpus", "split", *common, "--set", "corpus.folds.salt=other"])
    assert main(["prepare", "corpus", "freeze", *common]) == 2                                # needs --supersede
    assert main(["prepare", "corpus", "freeze", "--supersede", "test", *common]) == 0
    assert main(["prepare", "corpus", *common]) == 2                                          # no action: help
