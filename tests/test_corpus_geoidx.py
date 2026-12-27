"""The GEOID-X test part without an external record (exposure.geoidx_test): derived from the freeze in use, exactly the
part the freeze was decided with, checked by re-deciding every frozen GEOID row, fail-closed, never named; an
explicitly configured split record is still honoured and verified; ingest, split, build and the GEOID reader all use
the same function."""
from __future__ import annotations

import logging
import re
import shutil
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

import corpus_fakes as fakes
from obsflood.config import ConfigError, load_config
from obsflood.corpus import build as build_mod
from obsflood.corpus import exposure as ex
from obsflood.corpus.ingest import run_ingest
from obsflood.corpus.split import run_freeze, run_split
from obsflood.freeze import FROZEN_FILES, load_freeze, write_freeze
from obsflood.io import write_csv, write_json
from obsflood.runtime import Context
from obsflood.schema import MANIFEST_COLUMNS, SPLIT_COLUMNS

CODE = re.compile(r"EMSR\d")
RECORD = yaml.safe_load(open("configs/exposure.yaml", encoding="utf-8"))


@contextmanager
def said():
    """Messages of the 'obsflood' loggers while the block runs."""
    out: list[str] = []

    class Keep(logging.Handler):
        def emit(self, record):
            out.append(record.getMessage())
    handler = Keep()
    logging.getLogger("obsflood").addHandler(handler)
    try:
        yield out
    finally:
        logging.getLogger("obsflood").removeHandler(handler)


def world_rows() -> dict:
    """The fake world plus two GEOID main-tree tiles of EMSR902: every code of the fixture record has frozen rows."""
    rows = fakes.world_rows()
    for k in range(2):
        grid = fakes.tile_grid("geoid", 150.0, -35.0, k)
        rows["geoid"].append(fakes.fake_row("geoid", f"EMSR902_{k}", "geoid:EMSR902", grid, part="main",
                                            emsr="EMSR902", aoi="EMSR902-1", post_date="2023-06-01",
                                            note="tree=main;local_images=1"))
    return rows


def frozen(tmp_path, monkeypatch, rows=None) -> Context:
    """The fake world ingested, split and frozen with the GEOID-X split record (as the real corpus was)."""
    ctx = fakes.make_world(tmp_path, monkeypatch, rows=rows)
    run_ingest(ctx)
    run_split(ctx)
    run_freeze(ctx)
    return ctx


def without_record(tmp_path, ctx) -> Context:
    """The same corpus once the split record is gone: the local paths no longer name it and the file is deleted."""
    Path(ctx.local.extra["geoidx_split"]).unlink()
    return Context(cfg=ctx.cfg, local_path=str(fakes.write_local_paths(tmp_path)))


def geoid_row(code: str, exposure: str, part: str = "main", k: int = 0) -> dict:
    row = {c: "" for c in MANIFEST_COLUMNS}
    row.update({"tile_id": f"geoid/{code or 'x'}_{part}_{k}", "dataset": "geoid", "part": part, "emsr": code,
                "event_id": f"geoid:{code or 'x'}", "exposure": exposure})
    return row


def freeze_rows(corpus_root: Path, rows: list[dict]):
    """A freeze of `rows` with the repository exposure record (roles: T1 for sealed rows, DEV otherwise)."""
    work = Path(corpus_root) / "work"
    work.mkdir(parents=True, exist_ok=True)
    write_csv(work / "manifest.csv", rows, MANIFEST_COLUMNS)
    write_csv(work / "split.csv", [{"tile_id": r["tile_id"], "cluster": r["event_id"].replace(":", "_"),
                                    "role": "T1" if r["exposure"] == "sealed" else "DEV", "fold": -1, "pilot": 0}
                                   for r in rows], SPLIT_COLUMNS)
    write_json(work / "split.json", {"params": {}, "folds": {}, "lodo": {}, "loro": {}})
    shutil.copyfile("configs/exposure.yaml", work / "exposure.yaml")
    write_freeze(corpus_root, {n: work / n for n in FROZEN_FILES}, {"test": True}, supersede_reason="test")
    return load_freeze(corpus_root)


# ------------------------------------------------------------------ exact, from the freeze
def test_the_freeze_gives_exactly_the_record_s_part(tmp_path, monkeypatch):
    ctx = frozen(tmp_path, monkeypatch, world_rows())
    recorded = ex.load_rules(ctx.cfg, ctx.local)
    assert recorded.geoidx.source == "split record" and set(recorded.sealed_codes.geoid_main_test) == set(
        fakes.GEOIDX_TEST)
    fid = ctx.freeze.freeze_id
    bare = without_record(tmp_path, ctx)
    part = ex.geoidx_test(bare.local, bare.cfg)
    assert (part.source, part.origin) == ("freeze", fid)
    assert part.codes == frozenset(recorded.sealed_codes.geoid_main_test)       # neither a subset nor a superset
    rules = ex.load_rules(bare.cfg, bare.local)
    assert rules.sealed_codes.geoid_main_test == recorded.sealed_codes.geoid_main_test
    frozen_rules = ex.ExposureRules.load(bare.freeze.directory / "exposure.yaml", bare.local, freeze=bare.freeze)
    assert all(frozen_rules.of(r) == r["exposure"] for r in bare.freeze.manifest)
    # ingest, split and freeze again without the record: the same freeze (identical decisions, no supersession)
    run_ingest(bare)
    run_split(bare)
    assert run_freeze(bare) == fid


def test_build_of_a_tile_list_without_the_record(tmp_path, monkeypatch):
    """'corpus build --scope dev --datasets geoid --tiles-from' on the frozen synthetic corpus once the split record
    is gone (the server case): the GEOID-X part comes from the freeze, logged once with counts only."""
    from obsflood.cli import main
    ctx = frozen(tmp_path, monkeypatch, world_rows())
    fid = ctx.freeze.freeze_id
    bare = without_record(tmp_path, ctx)
    dev = sorted(t for t in bare.freeze.tiles("DEV", "dev") if t.startswith("geoid/"))
    assert any(bare.freeze.manifest_by_id[t]["part"] == "main" for t in dev)
    listed = tmp_path / "tiles.txt"
    listed.write_text("\n".join(dev) + "\n", encoding="utf-8")
    monkeypatch.setattr(ex, "_SAID", set())
    fakes.CALLS["load_inputs"].clear()
    overrides = [x for o in fakes.OVERRIDES for x in ("--set", o)]
    with said() as text:
        assert main(["--config", "configs/data.yaml", *overrides, "--local-paths",
                     str(tmp_path / "local_paths.yaml"), "prepare", "corpus", "build", "--scope", "dev", "--datasets", "geoid",
                     "--tiles-from", str(listed)]) == 0
    assert set(fakes.CALLS["load_inputs"]) == set(dev)
    joined = "\n".join(text)
    line = f"geoid: GEOID-X test part from the freeze {fid} (2 activations sealed)"
    assert joined.count(line) == 1, joined
    assert not any(code in joined for code in fakes.GEOIDX_TEST) and "TRACE" not in joined


def test_a_new_corpus_without_the_record_is_refused(tmp_path, monkeypatch):
    ctx = fakes.make_world(tmp_path, monkeypatch)
    bare = without_record(tmp_path, ctx)
    with pytest.raises(ConfigError, match="no freeze") as info:
        run_ingest(bare)
    assert "TRACE" not in str(info.value) and "corpus.geoid_main: false" in str(info.value)
    off = Context(cfg=load_config("configs/data.yaml", [*fakes.OVERRIDES, "corpus.geoid_main=false"]),
                  local_path=bare.local_path)
    assert not ex.load_rules(off.cfg, off.local).geoidx_loaded                    # the explicit opt-out


def test_a_record_code_without_frozen_rows_stays_undecided(tmp_path, monkeypatch):
    """The plain fake world has no row of EMSR902: the freeze cannot name it, and every frozen decision is the same
    without it. A row of an activation the freeze does not hold is refused, never called open."""
    ctx = frozen(tmp_path, monkeypatch)
    bare = without_record(tmp_path, ctx)
    part = ex.geoidx_test(bare.local, bare.cfg)
    assert part.codes == {"EMSR901"} and part.knows("EMSR901") and not part.knows("EMSR902")
    rules = ex.load_rules(bare.cfg, bare.local)
    assert all(rules.of(r) == r["exposure"] for r in bare.freeze.manifest)
    assert rules.of(geoid_row("EMSR205", "")) == "sealed"                         # Kuro TEST: decided earlier
    with pytest.raises(ConfigError, match="does not hold") as info:
        rules.of(geoid_row("EMSR902", ""))
    assert not CODE.search(str(info.value))


# ------------------------------------------------------------------ fail closed
def test_derivation_fails_closed_with_counts_only():
    rows = [geoid_row("EMSR901", "sealed", k=0), geoid_row("EMSR901", "sealed", k=1), geoid_row("EMSR950", "open"),
            geoid_row("EMSR162", "read"), geoid_row("EMSR205", "sealed"), geoid_row("EMSR858", "sealed", "heldout"),
            geoid_row("EMSR857", "read", "heldout")]
    part = ex.derive_geoidx_test(rows, RECORD, origin="abc")
    assert part.codes == {"EMSR901"} and part.source == "freeze" and part.origin == "abc"
    assert not CODE.search(repr(part)) and part.describe() == "the freeze abc (1 activations sealed)"
    broken = {
        "changes 1 row": rows + [geoid_row("EMSR901", "open", k=2)],              # one row of the code left open
        "other than the GEOID-X": rows + [geoid_row("EMSR865", "sealed", "heldout")],   # a read held-out code sealed
        "other than the GEOID-X ": rows + [geoid_row("", "sealed")],              # a sealed main row without a code
        "none of its": [r for r in rows if r["emsr"] != "EMSR901"],               # no row sealed by the GEOID-X rule
        "shares": rows + [geoid_row("EMSR162", "sealed", k=1)],                   # a read development code sealed
    }
    for expected, case in broken.items():
        with pytest.raises(ConfigError) as info:
            ex.derive_geoidx_test(case, RECORD, origin="abc")
        assert expected.strip() in str(info.value) and not CODE.search(str(info.value)), (expected, info.value)


def test_a_freeze_that_cannot_be_reproduced_fails_closed(tmp_path):
    rows = [geoid_row("EMSR901", "sealed", k=0), geoid_row("EMSR901", "open", k=1), geoid_row("EMSR950", "open")]
    freeze_rows(tmp_path / "corpus", rows)
    local = fakes.write_local_paths(tmp_path)
    ctx = Context(cfg=load_config("configs/data.yaml"), local_path=str(local))
    for call in (lambda: ex.geoidx_test(ctx.local, ctx.cfg),
                 lambda: ex.ExposureRules.load(ctx.freeze.directory / "exposure.yaml", ctx.local, freeze=ctx.freeze)):
        with pytest.raises(ConfigError, match="changes 1 row") as info:
            call()
        assert not CODE.search(str(info.value))
    pinned = Context(cfg=load_config("configs/data.yaml", ["corpus.freeze_id=abcdefabcdef"]),
                     local_path=str(local))
    with pytest.raises(ConfigError, match="cannot be derived from the freeze"):
        ex.geoidx_test(pinned.local, pinned.cfg)                                  # a pinned freeze that is absent


# ------------------------------------------------------------------ the explicit record
def test_an_explicit_record_is_still_honoured_and_verified(tmp_path, monkeypatch):
    ctx = frozen(tmp_path, monkeypatch, world_rows())
    part = ex.geoidx_test(ctx.local, ctx.cfg)
    assert part.source == "split record" and part.codes == set(fakes.GEOIDX_TEST) and part.known is None
    record = Path(ctx.local.extra["geoidx_split"])
    fakes.write_geoidx_split(record, tamper=True)
    with pytest.raises(ConfigError, match="altered") as info:                     # never a silent fallback
        ex.geoidx_test(ctx.local, ctx.cfg)
    assert not CODE.search(str(info.value).replace(str(record), ""))
    record.unlink()
    with pytest.raises(ConfigError, match="missing"):
        ex.load_rules(ctx.cfg, ctx.local)


def test_the_origin_is_logged_once_with_counts_only(tmp_path, monkeypatch):
    ctx = frozen(tmp_path, monkeypatch, world_rows())
    bare = without_record(tmp_path, ctx)
    monkeypatch.setattr(ex, "_SAID", set())
    with said() as text:
        for _ in range(3):
            ex.load_rules(bare.cfg, bare.local)
        rules = ex.ExposureRules.load(bare.freeze.directory / "exposure.yaml", bare.local, freeze=bare.freeze)
        summary = repr(rules) + str(rules.summary()) + repr(rules.geoidx)
    joined = "\n".join(text)
    assert joined.count("geoid: GEOID-X test part from the freeze") == 1
    assert not any(code in joined + summary for code in fakes.GEOIDX_TEST)
    assert rules.summary()["geoidx_from"] == f"freeze {bare.freeze.freeze_id}"


# ------------------------------------------------------------------ the GEOID reader
def test_the_reader_takes_the_part_from_the_freeze(tmp_path):
    from obsflood.corpus.readers import GeoidReader, SealedCodes
    from obsflood.corpus.readers.base import parse_note
    from readers_fixtures import geoid_cfg, local_paths, make_geoid_heldout, make_geoid_main
    main = make_geoid_main(tmp_path)
    main["split"].unlink()                                       # no record: the freeze decides EMSR700 and EMSR701
    freeze_rows(tmp_path / "corpus", [geoid_row("EMSR700", "open", k=0), geoid_row("EMSR700", "open", k=1),
                                      geoid_row("EMSR701", "sealed")])
    local = local_paths(tmp_path, {"geoid_flood": make_geoid_heldout(tmp_path / "data" / "geoid-flood-heldout"),
                                   "geoid_x": main["main"]}, geoid_catalog=str(main["catalogue"]))
    reader = GeoidReader(local, geoid_cfg(), SealedCodes.defaults())
    assert reader.main_test_codes() == {"EMSR701"}
    assert reader._geoidx is ex.geoidx_test(local, geoid_cfg())                   # the one function, cached
    rows = {r["native_id"]: r for r in reader.discover()}
    notes = {k: parse_note(r["note"]) for k, r in rows.items() if r["part"] == "main"}
    assert {k.split("-")[0] for k in notes} == {"EMSR700", "EMSR701", "EMSR702"}
    for key, note in notes.items():
        unsealed = key.startswith("EMSR700")
        assert ("delineation_post" in note) == unsealed, key         # 701 sealed; 702 outside the freeze: sealed too
    assert reader.sealed_reason(rows[next(k for k in notes if k.startswith("EMSR701"))]).startswith("GEOID sealed")
    assert "outside the freeze" in reader.sealed_reason(rows[next(k for k in notes if k.startswith("EMSR702"))])
    assert reader.sealed_reason(rows[next(k for k in notes if k.startswith("EMSR700"))]) is None
