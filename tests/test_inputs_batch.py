"""Batch machinery: console lines of failures never name a tile of a sealed role (T1, T2, QUARANTINE); the errors
jsonl keeps the full record."""
from __future__ import annotations

import logging

from obsflood.inputs.batch import FetchGroup, Outcome, error_type, is_sealed_role, role_of, run_groups
from obsflood.io import read_jsonl

SEALED_TILE = "kurosiwo/k00205"
SEALED_CODE = "EMSR205"


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


def _capture():
    handler = _Lines()
    logging.getLogger("obsflood.inputs").addHandler(handler)
    return handler


def test_failures_of_sealed_tiles_are_logged_without_id_or_message(tmp_path):
    """Regression: run_groups logged '<tile>: <reason>: <error>' for every failed tile, so a T1 fetch by the sealed
    stage printed sealed tile ids (and messages naming them or their codes) on the console."""
    roles = {SEALED_TILE: "T1", "kurosiwo/q1": "QUARANTINE", "impactmesh/d1": "DEV"}

    def process(group, emit, stop):
        for tile in group.tiles:
            code = SEALED_CODE if group.event.startswith("kurosiwo") else "EMSR1"
            emit(Outcome(tile, group.group_id, "error", "read",
                         f"RasterioIOError: {tile} of {code}: HTTP response code: 503"))

    groups = [FetchGroup("kurosiwo_205__b0_0__x", "kurosiwo:205", (0, 0), [SEALED_TILE, "kurosiwo/q1"]),
              FetchGroup("impactmesh_1__b0_0__y", "impactmesh:EMSR1", (0, 0), ["impactmesh/d1", "t2/abc"])]
    handler = _capture()
    try:
        outcomes = run_groups("inputs_test", "test", groups, process, workers=1, cache_root=tmp_path / "cache",
                              corpus_root=tmp_path / "corpus", roles=roles)
    finally:
        logging.getLogger("obsflood.inputs").removeHandler(handler)
    assert len(outcomes) == 4
    text = "\n".join(handler.lines)
    assert SEALED_TILE not in text and SEALED_CODE not in text and "kurosiwo/q1" not in text and "t2/abc" not in text
    assert "kurosiwo T1 tile (failure 1 of this role): read (RasterioIOError)" in text
    assert "kurosiwo QUARANTINE tile (failure 1 of this role): read (RasterioIOError)" in text
    assert "t2 T2 tile (failure 1 of this role)" in text
    assert "impactmesh/d1: read: RasterioIOError" in text                    # label-free roles keep their ids
    records = {r["tile"]: r for r in read_jsonl(tmp_path / "corpus" / "build" / "inputs_test_errors.jsonl")}
    assert SEALED_CODE in records[SEALED_TILE]["error"] and set(records) == {SEALED_TILE, "kurosiwo/q1",
                                                                             "impactmesh/d1", "t2/abc"}


def test_a_crashing_worker_of_a_sealed_group_is_logged_without_group_id(tmp_path):
    def process(group, emit, stop):
        raise RuntimeError(f"bug while reading {group.tiles[0]}")

    groups = [FetchGroup("kurosiwo_205__b0_0__x", "kurosiwo:205", (0, 0), [SEALED_TILE])]
    handler = _capture()
    try:
        outcomes = run_groups("inputs_test", "test", groups, process, workers=1, cache_root=tmp_path / "cache",
                              corpus_root=tmp_path / "corpus", roles={})          # a tile the roles do not list
    finally:
        logging.getLogger("obsflood.inputs").removeHandler(handler)
    text = "\n".join(handler.lines)
    assert [o.reason for o in outcomes] == ["worker"]
    assert "kurosiwo_205" not in text and SEALED_TILE not in text and "worker failed: RuntimeError" in text


def test_roles_and_error_types():
    assert role_of({"a/1": "DEV"}, "a/1") == "DEV" and role_of({}, "t2/x") == "T2" and role_of(None, "a/2") == "?"
    assert [is_sealed_role(r) for r in ("T1", "T2", "QUARANTINE", "?", "DEV", "COMPARE")] == [True] * 4 + [False] * 2
    assert error_type(Outcome("a/1", "g", "error", "read", "ReadError: https://x: 4 attempt(s)")) == "ReadError"
    assert error_type(Outcome("a/1", "g", "error", "interrupted", "stopped before this tile")) == "interrupted"


def test_group_tiles_are_fetched_in_spatial_order():
    """Neighbouring tiles follow each other (bands north to south, alternating direction): the COG blocks one tile
    reads are still cached for the next. Every tile appears once."""
    from obsflood.geo import Grid
    from obsflood.inputs.batch import TileInfo, make_groups, spatial_order
    infos = {}
    names = iter(f"kurosiwo/t{i:03d}" for i in (7, 3, 11, 5, 0, 9, 2, 8, 1, 10, 4, 6))
    for row in range(3):                       # three bands of ~5.5 km, four tiles each, names shuffled
        for col in range(4):
            lat, lon = 45.0 - row * 0.05, 11.0 + col * 0.03
            name = next(names)
            infos[name] = TileInfo(name, "kurosiwo", "ev", Grid("EPSG:4326", (0.02, 0.0, lon, 0.0, -0.02, lat), 1, 1),
                                   (lon, lat - 0.02, lon + 0.02, lat))
    order = spatial_order(list(infos), infos)
    assert sorted(order) == sorted(infos)
    coords = [(infos[t].box[1], infos[t].box[0]) for t in order]
    assert [round(c[0], 2) for c in coords] == [44.98] * 4 + [44.93] * 4 + [44.88] * 4
    assert [c[1] for c in coords[:4]] == sorted(c[1] for c in coords[:4])              # west to east
    assert [c[1] for c in coords[4:8]] == sorted((c[1] for c in coords[4:8]), reverse=True)   # then back
    groups = make_groups(infos, 50.0)
    assert len(groups) == 1 and groups[0].tiles == order


def test_block_cache_target_and_never_lowered(monkeypatch):
    from obsflood.inputs import gdal_env as G
    monkeypatch.delenv("OBSFLOOD_GDAL_BLOCK_CACHE_MB", raising=False)
    monkeypatch.setattr(G, "physical_ram_mb", lambda: 64 * 1024)
    assert G.block_cache_target_mb(16) == 16 * G.BLOCK_CACHE_PER_WORKER_MB
    assert G.block_cache_target_mb(200) == 16 * 1024                      # a quarter of the memory at most
    assert G.block_cache_target_mb(16, configured=1000) == 1000
    monkeypatch.setenv("OBSFLOOD_GDAL_BLOCK_CACHE_MB", "2048")
    assert G.block_cache_target_mb(16, configured=1000) == 2048
    current = G.ensure_block_cache(None)
    assert current is None or G.ensure_block_cache(64) >= min(current, 64)          # never lowered
    assert "GDAL block cache" in G.cache_note(2, 64, 32)


def _scope_record(corpus_root, tiles):
    """A measurement-seal scope record listing `tiles` (what obsflood.measure.seal.write_scope writes)."""
    from obsflood.io import write_json
    from obsflood.measure.seal import SCHEMA, digest
    from obsflood.store import MEASURE_SEAL_FILE
    tiles = sorted(tiles)
    write_json(corpus_root / "access" / MEASURE_SEAL_FILE, {"schema": SCHEMA, "freeze_id": "x", "tiles": tiles,
                                                             "codes": [], "clusters": [], "sha256": digest([], tiles)})


def test_failures_of_measurement_seal_tiles_name_no_tile(tmp_path):
    """Regression: a DEV tile of the measurement seal's scope record (role DEV) was named on the console and in the
    errors file by 'inputs fetch'; it is reported as role SEAL with the exception type only."""
    sealed, plain = "impactmesh/EMSR9302_1_p000", "impactmesh/d1"
    corpus = tmp_path / "corpus"
    _scope_record(corpus, [sealed])

    def process(group, emit, stop):
        for tile in group.tiles:
            emit(Outcome(tile, group.group_id, "error", "read", f"ValueError: {tile}: operands could not be broadcast"))

    groups = [FetchGroup("impactmesh_9302__b0_0__x", "impactmesh:EMSR9302", (0, 0), [sealed, plain])]
    handler = _capture()
    try:
        run_groups("inputs_test", "test", groups, process, workers=1, cache_root=tmp_path / "cache",
                   corpus_root=corpus, roles={sealed: "DEV", plain: "DEV"})
    finally:
        logging.getLogger("obsflood.inputs").removeHandler(handler)
    text = "\n".join(handler.lines)
    assert sealed not in text and "EMSR9302_1" not in text and "impactmesh SEAL tile" in text
    assert f"{plain}: read: ValueError" in text
    records = read_jsonl(corpus / "build" / "inputs_test_errors.jsonl")
    assert sealed not in str(records) and "EMSR9302" not in str(records)
    hidden = [r for r in records if r["tile"] == ""]
    assert len(hidden) == 1 and hidden[0]["role"] == "SEAL" and hidden[0]["error"] == "ValueError"
    assert is_sealed_role("SEAL")
    # regression: the group's own errors file (cache_root/inputs/<kind>/<group>/errors.jsonl) kept the id and message
    group_file = tmp_path / "cache" / "inputs" / "test" / "impactmesh_9302__b0_0__x" / "errors.jsonl"
    group_records = read_jsonl(group_file)
    assert sealed not in str(group_records) and "EMSR9302_1" not in str(group_records)
    assert {r["tile"] for r in group_records} == {"", plain}
    assert [r for r in group_records if r["tile"] == ""][0]["error"] == "ValueError"


def test_failures_of_computed_confirmation_tiles_name_no_tile_before_the_record(tmp_path, monkeypatch):
    """Regression: before the scope record (RUN 1.3: inputs fetch / register / corpus build of the new events) only
    a record's tiles were hidden, so a failing confirmation tile was named on the console and in the errors files.
    With a context the computed confirmation set (store.computed_seal_tiles) is hidden the same way."""
    import obsflood.store as store
    sealed, plain = "impactmesh/EMSR9302_1_p000", "impactmesh/d1"
    corpus = tmp_path / "corpus"                                     # no scope record
    monkeypatch.setattr(store, "computed_seal_tiles", lambda ctx: frozenset({sealed}))

    def process(group, emit, stop):
        for tile in group.tiles:
            emit(Outcome(tile, group.group_id, "error", "read", f"ValueError: {tile}: operands could not be broadcast"))

    groups = [FetchGroup("impactmesh_9302__b0_0__x", "impactmesh:EMSR9302", (0, 0), [sealed, plain])]
    handler = _capture()
    try:
        run_groups("inputs_test", "test", groups, process, workers=1, cache_root=tmp_path / "cache",
                   corpus_root=corpus, roles={sealed: "DEV", plain: "DEV"}, ctx=object())
    finally:
        logging.getLogger("obsflood.inputs").removeHandler(handler)
    text = "\n".join(handler.lines)
    assert sealed not in text and "EMSR9302_1" not in text and f"{plain}: read: ValueError" in text
    for path in (corpus / "build" / "inputs_test_errors.jsonl",
                 tmp_path / "cache" / "inputs" / "test" / "impactmesh_9302__b0_0__x" / "errors.jsonl"):
        assert sealed not in path.read_text(encoding="utf-8")


def test_inputs_confirmation_set_selects_the_seal_tiles_counts_only(monkeypatch):
    import pytest
    import logging
    from types import SimpleNamespace
    from obsflood.config import ConfigError
    from obsflood.inputs import cli as inputs_cli
    from obsflood.measure import scope as measure_scope
    monkeypatch.setattr(measure_scope, "confirmation_tiles", lambda ctx, unit=None: ["geoid/a", "impactmesh/b"])
    monkeypatch.setattr(measure_scope, "seal_settings", lambda cfg, unit=None: {"unit": "cluster"})
    log = logging.getLogger("obsflood.inputs.test")
    ctx = SimpleNamespace(cfg={})
    args = SimpleNamespace(confirmation_set=True, tiles_from=None, scope="dev")
    seen = []

    class Keep(logging.Handler):
        def emit(self, record):
            seen.append(record.getMessage())

    handler = Keep()
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        assert inputs_cli._tile_list(args, log, ctx) == ["geoid/a", "impactmesh/b"]
    finally:
        log.removeHandler(handler)
    text = " ".join(seen)
    assert "2 confirmation tile(s)" in text and "geoid/a" not in text
    with pytest.raises(ConfigError):
        inputs_cli._tile_list(SimpleNamespace(confirmation_set=True, tiles_from=None, scope="pilot"), log, ctx)
    with pytest.raises(ConfigError):
        inputs_cli._tile_list(SimpleNamespace(confirmation_set=True, tiles_from="x.txt", scope="dev"), log, ctx)
    assert inputs_cli._tile_list(SimpleNamespace(confirmation_set=False, tiles_from=None, scope="dev"), log, ctx) is None
