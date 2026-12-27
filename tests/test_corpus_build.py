"""Tile builds: warping (linear power for SAR, nearest for labels, plain values for SAR that is not dB), layer
contents, per-tile failures (sealed-role tiles reported without their ids), resume, --force, the sealed stage's
input switch and the process pool."""
from __future__ import annotations

import logging

import numpy as np
import pytest

import corpus_fakes as fakes
from obsflood import geo
from obsflood.corpus import build as build_mod
from obsflood.corpus.build import labels_layer, native_layer, same_grid, warp_codes, warp_db, warp_values
from obsflood.corpus.ingest import run_ingest
from obsflood.config import ConfigError
from obsflood.corpus.split import run_freeze, run_split
from obsflood.io import load_npz, read_jsonl
from obsflood.schema import NEW, UNKNOWN
from obsflood.store import TileStore


def test_warp_db_averages_linear_power():
    src = geo.Grid("EPSG:32632", (20.0, 0.0, 500000.0, 0.0, -20.0, 5000000.0), 8, 8)
    dst = geo.canonical_grid(src)
    assert dst.res == (10.0, 10.0) and dst.shape == (16, 16) and not same_grid(src, dst)
    db = np.full((2, 8, 8), -10.0, np.float32)
    db[:, :, 4:] = -20.0
    out = warp_db(db, src, dst)
    assert out.shape == (2, 16, 16) and out.dtype == np.float32
    expected = 10 * np.log10(0.75 * 0.1 + 0.25 * 0.01)            # dst column 7: 3/4 of src column 3, 1/4 of 4
    assert abs(out[0, 8, 7] - expected) < 0.05 and abs(out[0, 8, 7] - (-12.5)) > 1.0
    assert abs(out[0, 8, 2] + 10.0) < 1e-3 and abs(out[1, 8, 13] + 20.0) < 1e-3
    same = warp_db(db, src, src)
    assert same is not db and np.array_equal(same, db)


def test_warp_keeps_nan_outside_and_handles_mercator():
    mercator = geo.Grid("EPSG:3857", (10.0, 0.0, 1113194.9, 0.0, -10.0, 5621521.5), 40, 40)
    canon = geo.canonical_grid(mercator)
    db = np.full((3, 2, 40, 40), -12.0, np.float32)
    out = warp_db(db, mercator, canon)
    assert out.shape == (3, 2) + canon.shape
    finite = np.isfinite(out)
    assert finite.mean() > 0.5 and not finite.all()               # the UTM box covers more than the footprint
    assert np.allclose(out[finite], -12.0, atol=1e-3)
    dem = np.full((40, 40), 55.0, np.float32)
    dem[:5] = np.nan
    warped = warp_values(dem, mercator, canon)
    assert np.allclose(warped[np.isfinite(warped)], 55.0, atol=1e-3)
    labels = np.zeros((40, 40), np.uint8)
    labels[20:] = NEW
    codes = warp_codes(labels, mercator, canon)
    assert codes.dtype == np.uint8 and set(np.unique(codes)) == {0, NEW, UNKNOWN}
    with pytest.raises(ValueError):
        warp_codes(np.full((40, 40), 7, np.uint8), mercator, canon)
    with pytest.raises(ValueError):
        warp_db(np.zeros((2, 5, 5), np.float32), mercator, canon)
    assert warp_db(np.zeros((0, 2, 40, 40), np.float32), mercator, canon).shape == (0, 2) + canon.shape


def test_layers_from_reader_objects():
    grid = geo.Grid("EPSG:32632", (10.0, 0.0, 500000.0, 0.0, -10.0, 5000000.0), 16, 16)
    post = np.full((2, 16, 16), -10.0, np.float32)
    post[:, 0, 0] = np.nan
    native = fakes.FakeInputs(grid, post, np.full((1, 2, 16, 16), -9.0, np.float32), "2021-05-01", ["2021-04-20"],
                              {"dem": np.ones((16, 16), np.float32), "post2": post.copy()},
                              {"files": {"post": "x.tif"}, "checks": {"dx": np.float32(0.1)}, "other": object()})
    arrays, meta = native_layer(native, grid, {"tile_id": "geoid/x", "dataset": "geoid"})
    assert arrays["post"].dtype == np.float16 and arrays["pre"].shape == (1, 2, 16, 16)
    assert arrays["valid"][0, 0] == 0 and arrays["valid"].sum() == 255 and arrays["dem"].dtype == np.float32
    assert "post2" in arrays and meta["warp"] == "identity" and meta["grid"] == grid.to_dict()
    assert isinstance(meta["reader_meta"]["other"], str) and meta["checks"]["dx"] == pytest.approx(0.1)
    labels = fakes.FakeLabels(np.zeros((16, 16), np.uint8), None, "DON", "fake")
    arrays, meta = labels_layer(labels, grid, grid)
    assert meta["counts"] == {0: 256} and "label_alt" not in arrays
    with pytest.raises(ValueError):
        labels_layer(fakes.FakeLabels(np.zeros((16, 16), np.uint8), None, "XY", "fake"), grid, grid)
    with pytest.raises(ValueError):
        native_layer(fakes.FakeInputs(grid, post[:1], post[None], "", [""]), grid, {"tile_id": "g/x",
                                                                                     "dataset": "geoid"})


def _frozen(tmp_path, monkeypatch, **attrs):
    ctx = fakes.make_world(tmp_path, monkeypatch, **attrs)
    run_ingest(ctx)
    run_split(ctx)
    run_freeze(ctx)
    return ctx


def test_failures_are_recorded_and_resumed(tmp_path, monkeypatch):
    bad = {"kurosiwo/100_1", "impactmesh/EMSR500_0"}
    ctx = _frozen(tmp_path, monkeypatch, fail_tiles=bad)
    out = build_mod.run_build(ctx, "pilot", workers=0)
    pilot_bad = bad & ctx.freeze.pilot
    assert out["failed"] == len(pilot_bad)
    errors = read_jsonl(tmp_path / "corpus" / "build" / "build_errors.jsonl")
    assert {e["tile"] for e in errors} == pilot_bad and all(e["stage"] == "inputs" for e in errors)
    store = TileStore(tmp_path / "corpus")
    pilot = ctx.freeze.pilot
    assert all(store.has(t, "native") for t in pilot - bad)
    native = load_npz(store.path(sorted(pilot - bad)[0], "native"))
    assert native["post"].dtype == np.float16 and native["meta"]["grid"]["crs"].startswith("EPSG:32")
    kuro = sorted(t for t in pilot - bad if t.startswith("kurosiwo/"))[0]
    meta = load_npz(store.path(kuro, "native"), keys=[])["meta"]
    assert meta["native_grid"]["crs"] == "EPSG:3857" and meta["grid"]["crs"].startswith("EPSG:326")
    # repaired reader: only the failed tiles are built again
    for cls in fakes.install(monkeypatch).values():
        cls.fail_tiles = set()
    out = build_mod.run_build(ctx, "pilot", workers=0)
    assert out["built"] == len(pilot_bad) and out["failed"] == 0
    assert set(fakes.CALLS["load_inputs"]) == pilot_bad
    # --force rebuilds every selected tile; --datasets and --limit narrow it
    out = build_mod.run_build(ctx, "pilot", datasets=["c2sms"], workers=0, force=True)
    assert out["built"] == sum(1 for t in pilot if t.startswith("c2sms/"))
    out = build_mod.run_build(ctx, "dev", workers=0, limit=3, force=True)
    assert out["selected"] == 3


def test_labels_only_rebuild_after_a_label_failure(tmp_path, monkeypatch):
    ctx = _frozen(tmp_path, monkeypatch, labels_raise=True)
    out = build_mod.run_build(ctx, "pilot", datasets=["c2sms"], workers=0)
    tiles = [t for t in ctx.freeze.pilot if t.startswith("c2sms/")]
    assert out["failed"] == len(tiles)
    store = TileStore(tmp_path / "corpus")
    assert all(store.has(t, "native") and not store.has(t, "labels") for t in tiles)
    fakes.install(monkeypatch)
    out = build_mod.run_build(ctx, "pilot", datasets=["c2sms"], workers=0)
    assert out["built"] == len(tiles) and sum(fakes.CALLS["load_inputs"].values()) == 0
    label = ctx.store.read(tiles[0], "labels")                     # through the freeze's label guard
    assert label["label"].shape == store.grid(tiles[0]).shape and label["meta"]["asserts"] == "DW"


def test_process_pool(tmp_path, monkeypatch):
    import multiprocessing
    if multiprocessing.get_start_method(allow_none=True) not in (None, "fork"):
        pytest.skip("the fake readers reach worker processes only when they are forked")
    ctx = _frozen(tmp_path, monkeypatch)
    out = build_mod.run_build(ctx, "pilot", workers=2)
    assert out["failed"] == 0 and out["built"] == len(ctx.freeze.tiles("DEV", "pilot")) + len(
        ctx.freeze.tiles("COMPARE", "pilot"))
    store = TileStore(tmp_path / "corpus")
    assert all(store.has(t, "labels") for t in ctx.freeze.pilot)


def test_dn_sar_is_warped_as_values_with_validity_of_the_filled_channel():
    """GF-3 DN in post[0], NaN in post[1] (sar_units dn): resampled as values (not as a dB power average), valid
    where the filled channel is."""
    grid = geo.Grid("EPSG:32650", (4.0, 0.0, 500000.0, 0.0, -4.0, 3100000.0), 256, 256)
    rng = np.random.default_rng(0)
    dn = rng.uniform(20.0, 200.0, (256, 256)).astype(np.float32)
    post = np.stack([dn, np.full((256, 256), np.nan, np.float32)])
    native = fakes.FakeInputs(grid, post, np.zeros((0, 2, 256, 256), np.float32), "", [], {},
                              {"notes": {"sar_units": "dn", "sensor": "GF-3"}})
    canon = geo.canonical_grid(grid)
    arrays, meta = native_layer(native, canon, {"tile_id": "gf_floodnet/x", "dataset": "gf_floodnet"})
    inside = np.isfinite(arrays["post"][0].astype(np.float32))
    assert meta["sar_units"] == "dn" and meta["valid_channels"] == [0] and "average on values" in meta["warp"]
    assert meta["valid_fraction"] > 0.8 and np.array_equal(arrays["valid"].astype(bool), inside)
    assert abs(float(np.nanmean(arrays["post"][0].astype(np.float32))) - float(dn.mean())) < 3.0   # was ~174
    assert arrays["pre"].shape == (0, 2) + canon.shape
    db = fakes.FakeInputs(grid, np.stack([np.log10(dn), np.log10(dn)]) * 10 - 30, np.zeros((0, 2, 256, 256)), "",
                          [], {}, {})
    _, meta = native_layer(db, canon, {"tile_id": "x/y", "dataset": "x"})
    assert meta["sar_units"] == "db" and meta["valid_channels"] == [0, 1] and "linear power" in meta["warp"]


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def test_sealed_role_failures_name_no_tile_on_the_console(tmp_path, monkeypatch):
    """A failing T1 tile (a GEOID-X test code in its id and in the reader's message) is logged by index and error
    type; its id stays in build_errors.jsonl only."""
    ctx = _frozen(tmp_path, monkeypatch)
    assert ctx.freeze.roles["geoid/EMSR901_0"] == "T1"

    def failing(self, row, _original=fakes.FakeReader.load_inputs):
        if row["tile_id"] == "geoid/EMSR901_0":
            raise OSError(f"{row['tile_id']}: synthetic read failure of EMSR901")
        return _original(self, row)
    monkeypatch.setattr(fakes.FakeReader, "load_inputs", failing)
    handler = _Lines()
    logging.getLogger("obsflood").addHandler(handler)
    try:
        out = build_mod.run_build(ctx, "dev", roles=("T1",), labels=False, workers=0)
    finally:
        logging.getLogger("obsflood").removeHandler(handler)
    assert out["failed"] == 1
    assert not [line for line in handler.lines if "EMSR901" in line]
    assert [line for line in handler.lines if "geoid T1 tile" in line and "(OSError)" in line]
    errors = read_jsonl(tmp_path / "corpus" / "build" / "build_errors.jsonl")
    assert [e["tile"] for e in errors] == ["geoid/EMSR901_0"] and "EMSR901" in errors[0]["error"]


def test_sealed_inputs_only_for_the_label_free_t1_build(tmp_path, monkeypatch):
    ctx = _frozen(tmp_path, monkeypatch)
    for kwargs in ({"roles": ("T1",), "labels": True}, {"roles": ("DEV",), "labels": False},
                   {"roles": ("T1", "DEV"), "labels": False}):
        with pytest.raises(ConfigError):
            build_mod.run_build(ctx, "dev", workers=0, sealed_inputs=True, **kwargs)
    seen = []

    class Reader(fakes.FakeReader):
        dataset = "geoid"
        sealed_inputs = False

        def load_inputs(self, row):
            seen.append(self.sealed_inputs)
            return super().load_inputs(row)
    monkeypatch.setattr(build_mod, "make_reader", lambda dataset, *a: Reader(*a))
    out = build_mod.run_build(ctx, "dev", datasets=["geoid"], roles=("T1",), labels=False, workers=0,
                              sealed_inputs=True)
    assert out["failed"] == 0 and seen and all(seen)


def test_build_of_a_tile_list(tmp_path, monkeypatch):
    """Regression: the labels step of RUN 1.3 ('corpus build --scope dev --datasets geoid impactmesh') had no tile
    filter, so it built native and labels of every DEV tile of those datasets lacking them (labels of non-pilot DEV
    tiles outside the confirmation set). --tiles-from limits the build to the listed tiles within the scope."""
    from obsflood.cli import main
    ctx = _frozen(tmp_path, monkeypatch)
    dev = sorted(t for t in ctx.freeze.tiles("DEV", "dev") if t.startswith(("geoid/", "impactmesh/")))
    listed = dev[:2] + ["geoid/not-a-frozen-tile"]
    out = build_mod.run_build(ctx, "dev", datasets=["geoid", "impactmesh"], workers=0, only=listed)
    assert out["selected"] == 2 and set(fakes.CALLS["load_inputs"]) == set(dev[:2])
    store = TileStore(tmp_path / "corpus")
    assert not any(store.has(t, "labels") for t in dev[2:] if t not in ctx.freeze.pilot)
    path = tmp_path / "tiles.txt"
    path.write_text("# new events\n" + "\n".join(dev[2:4]) + "\n", encoding="utf-8")
    fakes.CALLS["load_inputs"].clear()
    overrides = [x for o in fakes.OVERRIDES for x in ("--set", o)]
    assert main(["--config", "configs/data.yaml", *overrides, "--local-paths", str(tmp_path / "local_paths.yaml"),
                 "prepare", "corpus", "build", "--scope", "dev", "--datasets", "geoid", "impactmesh",
                 "--tiles-from", str(path)]) == 0
    assert set(fakes.CALLS["load_inputs"]) == set(dev[2:4])


def test_confirmation_set_build_hides_its_tiles_while_another_record_exists(tmp_path, monkeypatch):
    """Regression: with a scope record of other tiles (measure.seal changed after it was written), 'corpus build
    --confirmation-set' builds the labels of the new set before 'measure seal scope --force' replaces the record, but
    only the record's tiles were hidden: a failing tile of the new set was named with its message and trace on the
    console and in build_errors.jsonl. The record's tiles and the computed set are both hidden now, and the build
    says the record differs (counts only)."""
    import types
    import scope_fixtures as SF
    from obsflood import console
    from obsflood.cli import main
    from obsflood.measure import seal
    local, _ = SF.build_world(tmp_path)
    corpus = tmp_path / "corpus"
    SF.write_labels(corpus, SF.CLUSTER_RULE)
    assert seal.write_scope(SF.world_ctx(local))["status"] == "written"
    monkeypatch.setattr(build_mod, "ExposureRules",
                        types.SimpleNamespace(load=lambda *a, **k: types.SimpleNamespace(sealed_codes=set())))
    tasks = []

    def failing(task):
        tile = task["row"]["tile_id"]
        tasks.append(tile)
        return {"tile": tile, "dataset": task["row"]["dataset"], "role": task.get("role", ""), "status": "error",
                "stage": "inputs", "error": f"FileNotFoundError: /data/{tile}/s1.tif", "trace": f"... {tile} ...",
                "load_labels": 0, "seconds": 0.0, "environment": False}
    monkeypatch.setattr(build_mod, "build_tile", failing)
    log = tmp_path / "console.log"
    handler = console.add_log_file(log)
    try:
        code = main(["--config", "configs/data.yaml", *(x for o in SF.SEAL for x in ("--set", o)),
                     "--set", "measure.seal.unit=event", "--local-paths", str(local), "prepare", "corpus", "build", "--scope",
                     "dev", "--confirmation-set", "--workers", "1"])
    finally:
        console.remove_log_file(handler)
    outside = SF.EVENT_RULE - SF.CLUSTER_RULE
    assert code == 1 and outside & set(tasks)                           # the new set's tiles were built (and failed)
    text = log.read_text(encoding="utf-8")
    errors = (corpus / "build" / "build_errors.jsonl").read_text(encoding="utf-8")
    assert "the scope record lists 3 tile(s) and differs from this set" in text
    for tile in SF.EVENT_RULE:
        assert tile.split("/", 1)[1] not in text and tile.split("/", 1)[1] not in errors, tile


def test_build_of_the_confirmation_set(tmp_path, monkeypatch):
    """Regression: RUN 1.3 built the labels of the round-4 tile list ($T, the event rule) while measure.seal.unit is
    'cluster': a listed tile whose cluster holds a pilot tile (another dataset's event of a pilot flood) is neither a
    pilot nor a confirmation tile, yet its labels were decoded. --confirmation-set selects exactly the configured-unit
    confirmation set, counted and never named."""
    import scope_fixtures as SF
    from obsflood import console
    from obsflood.cli import main
    from obsflood.config import ConfigError
    local, _ = SF.build_world(tmp_path)
    seen = {}

    def fake_build(ctx, scope, datasets=None, **kwargs):
        seen.update(scope=scope, only=sorted(kwargs.get("only") or []))
        return {"failed": 0}
    monkeypatch.setattr(build_mod, "run_build", fake_build)
    common = ["--config", "configs/data.yaml", *(x for o in SF.SEAL for x in ("--set", o)),
              "--local-paths", str(local), "prepare", "corpus", "build"]
    handler = console.add_log_file(tmp_path / "console.log")
    try:
        assert main(common + ["--scope", "dev", "--confirmation-set"]) == 0
    finally:
        console.remove_log_file(handler)
    assert seen == {"scope": "dev", "only": sorted(SF.CLUSTER_RULE)}
    assert SF.EVENT_RULE - SF.CLUSTER_RULE and not (SF.EVENT_RULE - SF.CLUSTER_RULE) & set(seen["only"])
    out = (tmp_path / "console.log").read_text(encoding="utf-8")
    assert "3 confirmation tile(s)" in out and not any(t.split("/")[1] in out for t in SF.CLUSTER_RULE)
    path = tmp_path / "tiles.txt"
    path.write_text("\n".join(sorted(SF.EVENT_RULE)) + "\n", encoding="utf-8")
    for extra in (["--scope", "pilot", "--confirmation-set"],
                  ["--scope", "dev", "--confirmation-set", "--tiles-from", str(path)]):
        seen.clear()
        assert main(common + extra) == 2 and not seen                   # a configuration error: nothing built
    with pytest.raises(ConfigError, match="--scope dev"):
        from obsflood.corpus.cli import confirmation_selection
        confirmation_selection(SF.world_ctx(local), "pilot", None, console.get_logger("corpus"))


def test_confirmation_selection_compares_a_record_under_its_exclusion_rule(tmp_path):
    """After 'measure seal scope --drop-without-inputs' the record lacks the tiles without inputs: --confirmation-set
    compares it with the computed set under the record's rule (no 'differs' warning while nothing changed) and still
    selects the whole computed set; a tile that gets its inputs later makes it differ. Counts only."""
    import scope_fixtures as SF
    from obsflood.corpus.cli import confirmation_selection
    from obsflood.io import save_npz
    from obsflood.measure import seal
    local, _ = SF.build_world(tmp_path)
    ctx = SF.world_ctx(local)
    SF.write_labels(ctx.corpus_root)

    def inputs(*tiles):
        for tile in tiles:
            dataset, key = tile.split("/", 1)
            for layer in ("native", "unified"):
                save_npz(tmp_path / "corpus" / "tiles" / dataset / key / f"{layer}.npz",
                         {"x": np.zeros((2, 2), np.uint8)}, meta={}, compress=True)
    inputs("impactmesh/EMSR13_0", "impactmesh/EMSR13_1")
    assert seal.write_scope(ctx, drop_without_inputs="no imagery")["excluded"]["tiles"] == 1
    lines: list[str] = []

    class Keep(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())
    log = logging.getLogger("obsflood.corpus.selectiontest")
    log.handlers[:] = [Keep()]
    log.setLevel(logging.DEBUG)
    assert confirmation_selection(ctx, "dev", None, log) == sorted(SF.CLUSTER_RULE)
    assert "differs" not in "\n".join(lines) and any("leaves out 1 of them now" in line for line in lines)
    inputs("geoid/EMSR23-a_0")
    lines.clear()
    assert confirmation_selection(ctx, "dev", None, log) == sorted(SF.CLUSTER_RULE)
    text = "\n".join(lines)
    assert "the scope record lists 2 tile(s) and differs from this set (1 tile(s) not in it)" in text
    assert not any(t.split("/", 1)[1] in text for t in SF.TILES)


def test_redacted_cause_names_no_tile_code_or_number():
    from obsflood.corpus.build import redacted_cause
    text = redacted_cause("geoid/EMSR123-2-0_r1c2: matched image quadrant lies 40.2 px from the catalogue tile "
                          "(limit 32) in /data/geoid-flood/test/EMSR123-2/s1grd/EMSR123-2-0_s1grd.tif", {"geoid"})
    assert text == ("<tile>: matched image quadrant lies # px from the catalogue tile (limit #) in "
                    "/data/geoid-flood/test/EMSR<n>/s1grd/EMSR<n>.tif")
    assert "123" not in text and "r1c2" not in text
