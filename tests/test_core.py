"""Core modules: atomic io, config inheritance, local paths, geometry, the freeze and the label guard."""
from __future__ import annotations

import io as _io
import json

import numpy as np
import pytest

from helpers import freeze_from, guarded_store, manifest_row
from obsflood import geo
from obsflood.config import ConfigError, apply_overrides, get, load_config, load_local_paths
from obsflood.freeze import FreezeError, load_freeze, write_freeze
from obsflood.io import load_npz, read_csv, read_json, save_npz, write_csv, write_json
from obsflood.store import SealedAccessError, TileStore, dequantise_db, quantise_db


def test_atomic_json_csv_npz_roundtrip(tmp_path):
    write_json(tmp_path / "a.json", {"x": float("nan"), "y": np.float32(1.5), "z": [np.int64(3)]})
    assert read_json(tmp_path / "a.json") == {"x": None, "y": 1.5, "z": [3]}
    write_csv(tmp_path / "t.csv", [{"a": 1, "b": [1, 2]}, {"a": 2.5, "b": None}])
    assert read_csv(tmp_path / "t.csv") == [{"a": "1", "b": "1;2"}, {"a": "2.5", "b": ""}]
    save_npz(tmp_path / "x.npz", {"v": np.arange(4, dtype=np.uint8)}, meta={"k": "v"})
    out = load_npz(tmp_path / "x.npz")
    assert out["v"].tolist() == [0, 1, 2, 3] and out["meta"] == {"k": "v"}
    with pytest.raises(KeyError):
        load_npz(tmp_path / "x.npz", ["missing"])
    assert not list(tmp_path.glob(".*.tmp"))


def test_config_inheritance_and_overrides(tmp_path):
    (tmp_path / "base.yaml").write_text("a: {b: 1, c: 2}\nd: x\n")
    (tmp_path / "child.yaml").write_text("base: base.yaml\na: {c: 3}\n")
    cfg = load_config(tmp_path / "child.yaml", ["a.e=[1, 2]", "d=null"])
    assert cfg["a"] == {"b": 1, "c": 3, "e": [1, 2]} and cfg["d"] is None
    assert get(cfg, "a.c") == 3 and get(cfg, "a.zz", 7) == 7
    with pytest.raises(ConfigError):
        apply_overrides({}, ["novalue"])


def test_repository_configs_load():
    data = load_config("configs/data.yaml")
    assert data["run"]["name"] == "r6" and data["study"]["folds"] == [2, 3, 4]
    assert data["measure"]["folds"] == [2, 3, 4] and data["corpus"]["pilot"]["folds"] == [0, 1]
    smoke = load_config("configs/smoke.yaml")
    assert smoke["run"]["name"] == "smoke" and smoke["corpus"]["folds"]["k"] == 3
    assert smoke["corpus"]["clusters"]["distance_km"] == 10.0          # inherited from data.yaml
    assert {k: v for k, v in smoke["inputs"].items()} == data["inputs"]     # the same S1 settings: no stale layer
    core = load_config("configs/core.yaml")
    assert core["inputs"] == data["inputs"] and core["labels"] == data["labels"] and core["corpus"] == data["corpus"]
    assert core["sets"]["corpus"] == "corpus_dev" and core["folds"] == {"k": 5, "seed": 0}
    # no section of an archived round, and no switch that opens the official test splits
    assert not {"pilot", "adapt", "bench", "diagnose", "dualfreq", "r7", "r8"} & set(core)
    assert "allow_official_test" not in open("configs/core.yaml", encoding="utf-8").read()


def test_local_paths_reads_the_trace_flood_layout(tmp_path):
    path = tmp_path / "lp.yaml"
    path.write_text("paths:\n  raw_datasets:\n    impactmesh_dev: /d/ImpactMesh-Flood/data\n    kurosiwo: /d/k.tortilla\n"
                    "  official_assets:\n    resnet50_imagenet: /w/resnet50.pth\n"
                    f"  obsflood:\n    corpus_root: {tmp_path}/corpus\n")
    local = load_local_paths(path)
    assert local.raw_root("impactmesh").as_posix() == "/d/ImpactMesh-Flood/hf"
    assert local.raw_root("kurosiwo").as_posix() == "/d/k.tortilla"
    assert local.weight("resnet50").name == "resnet50.pth"
    with pytest.raises(ConfigError):
        local.raw_root("c2sms")
    (tmp_path / "bad.yaml").write_text("paths: {raw_datasets: {}}\n")
    with pytest.raises(ConfigError):
        load_local_paths(tmp_path / "bad.yaml")


def test_local_paths_ignore_the_trace_flood_keys(tmp_path):
    """An older file with paths.obsflood.trace_flood_root and paths.download_cache still loads: the first is ignored
    with one warning, the second is not read (no ObsFlood code reads a TRACE-Flood file or cache; the directories
    need not exist)."""
    import warnings
    path = tmp_path / "lp.yaml"
    path.write_text("paths:\n  download_cache: /gone/trace_cache\n"
                    f"  obsflood:\n    corpus_root: {tmp_path}/corpus\n    trace_flood_root: /gone/TRACE-Flood\n"
                    "    geoid_catalog: /d/catalog.parquet\n")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        local = load_local_paths(path)
        load_local_paths(path)
    said = [str(w.message) for w in caught if "trace_flood_root" in str(w.message)]
    assert len(said) == 1 and "ignored" in said[0]
    assert not hasattr(local, "trace_flood_root") and not hasattr(local, "download_cache")
    assert local.extra == {"geoid_catalog": "/d/catalog.parquet"}


def test_canonical_grid_and_distances():
    native = geo.Grid("EPSG:32633", (10.0, 0.0, 400000.0, 0.0, -10.0, 5000000.0), 256, 256)
    assert geo.canonical_grid(native) is native
    mercator = geo.Grid("EPSG:3857", (10.0, 0.0, 1113194.9, 0.0, -10.0, 5621521.5), 224, 224)
    canon = geo.canonical_grid(mercator)
    assert canon.crs == "EPSG:32632" and canon.res == (10.0, 10.0)
    assert 140 <= canon.width <= 170                  # 10 Web Mercator units are ~7 m at 45 N
    assert geo.utm_epsg(-70.0, -33.0) == 32719
    a, b = (10.0, 45.0, 10.1, 45.1), (10.2, 45.0, 10.3, 45.1)
    assert 7.0 < geo.box_distance_km(a, b) < 8.5 and geo.box_distance_km(a, a) == 0.0
    assert geo.box_distance_km((179.9, 0, 179.99, 0.1), (-179.99, 0, -179.9, 0.1)) < 3.0
    pairs = geo.boxes_within(np.array([a, b, (20.0, 10.0, 20.1, 10.1)]), 10.0)
    assert pairs == [(0, 1)]


def test_freeze_is_verified_and_never_overwritten(tmp_path):
    rows = [manifest_row("kurosiwo/k1", event="kurosiwo:1"), manifest_row("kurosiwo/k2", event="kurosiwo:2")]
    freeze = freeze_from(tmp_path, rows, {"kurosiwo/k1": "DEV", "kurosiwo/k2": "T1"})
    assert freeze.roles == {"kurosiwo/k1": "DEV", "kurosiwo/k2": "T1"}
    work = tmp_path / "manifest"
    (work / "split.json").write_text(json.dumps({"changed": True}))
    files = {n: work / n for n in ("manifest.csv", "split.csv", "split.json", "exposure.yaml")}
    with pytest.raises(FreezeError):
        write_freeze(tmp_path, files, {})                   # a second freeze needs a reason
    target = freeze.directory / "split.csv"
    target.chmod(0o644)
    target.write_text("tile_id,cluster,role,fold,pilot\n")
    with pytest.raises(FreezeError):
        load_freeze(tmp_path)                                # tampering is detected


def test_label_guard_refuses_sealed_tiles_and_logs_sessions(tmp_path):
    rows = [manifest_row("kurosiwo/dev", event="kurosiwo:1"), manifest_row("kurosiwo/test", event="kurosiwo:2")]
    freeze_from(tmp_path, rows, {"kurosiwo/dev": "DEV", "kurosiwo/test": "T1"})
    store = guarded_store(tmp_path)
    label = np.zeros((4, 4), np.uint8)
    store.write("kurosiwo/dev", "labels", {"label": label}, {"asserts": "DON"})
    assert store.read("kurosiwo/dev", "labels")["label"].shape == (4, 4)
    with pytest.raises(SealedAccessError):
        store.write("kurosiwo/test", "labels", {"label": label})
    with pytest.raises(SealedAccessError):
        store.read("kurosiwo/test", "labels")
    with pytest.raises(SealedAccessError):
        TileStore(tmp_path).read("kurosiwo/dev", "labels")     # no guard, no labels

    class Session:
        roles, session_id = ("T1",), "s1"

        def covers(self, tile):
            return True

    sealed = guarded_store(tmp_path, session=Session())
    sealed.write("kurosiwo/test", "labels", {"label": label})
    log = (tmp_path / "access" / "label_reads.jsonl").read_text().splitlines()
    assert len(log) == 1 and json.loads(log[0])["tile"] == "kurosiwo/test"


def test_derived_and_evidence_are_written_compressed_and_read_either_way(tmp_path):
    import zipfile
    store = TileStore(tmp_path)
    plane = np.full((64, 64), np.nan, np.float16)
    codes = np.zeros((64, 64), np.uint8)
    for layer in ("derived", "evidence"):
        path = store.write("geoid/t", layer, {"a": plane, "b": codes}, {"k": 1})
        with zipfile.ZipFile(path) as z:
            assert {i.compress_type for i in z.infolist()} == {zipfile.ZIP_DEFLATED}
        got = store.read("geoid/t", layer)
        assert np.isnan(got["a"]).all() and got["a"].dtype == np.float16 and (got["b"] == 0).all()
    save_npz(store.path("geoid/u", "evidence"), {"b": codes}, compress=False)    # a layer written before
    assert (store.read("geoid/u", "evidence")["b"] == 0).all()


def test_db_quantisation_roundtrip():
    db = np.array([-35.0, -30.0, -12.3, 5.0, 9.0, np.nan], np.float32)
    q = quantise_db(db)
    assert q.tolist()[-1] == 255 and q.max() <= 255
    back = dequantise_db(q)
    assert np.isnan(back[-1]) and abs(back[2] + 12.3) < 0.08 and back[0] == -30.0 and back[4] == 5.0


def test_partition_restricts_to_dev_and_lodo_dataset(tmp_path):
    rows = [manifest_row("kurosiwo/a", event="kurosiwo:1"), manifest_row("impactmesh/b", event="impactmesh:E1"),
            manifest_row("kurosiwo/c", event="kurosiwo:3"), manifest_row("kurosiwo/q", event="kurosiwo:4")]
    clusters = {"kurosiwo/a": "c1", "impactmesh/b": "c1", "kurosiwo/c": "c2", "kurosiwo/q": "c3"}
    roles = {"kurosiwo/a": "DEV", "impactmesh/b": "DEV", "kurosiwo/c": "DEV", "kurosiwo/q": "QUARANTINE"}
    split = {"folds": {"0": {"test": ["c1"], "cal": [], "train": ["c2", "c3"]}},
             "lodo": {"impactmesh": {"test": ["c1"], "cal": [], "train": ["c2"]}}, "loro": {}}
    freeze = freeze_from(tmp_path, rows, roles, clusters=clusters, split_json=split, pilot={"kurosiwo/a"})
    assert freeze.partition("f0") == {"train": ["kurosiwo/c"], "cal": [], "test": ["impactmesh/b", "kurosiwo/a"]}
    assert freeze.partition("lodo-impactmesh")["test"] == ["impactmesh/b"]
    assert freeze.partition("f0", scope="pilot")["test"] == ["kurosiwo/a"]
    assert freeze.splits() == ["f0", "lodo-impactmesh"]


def test_progress_bar_redraws_in_place(monkeypatch):
    from obsflood import console
    monkeypatch.setenv("OBSFLOOD_PROGRESS", "auto")
    monkeypatch.setattr(console, "_terminal_columns", lambda: 80)
    stream = _io.StringIO()
    for _ in console.progress(range(50), desc="x", file=stream, mininterval=0, miniters=1):
        pass
    text = stream.getvalue()
    assert text.count("\n") <= 1 and text.count("\r") >= 10
    assert max(len(line) for line in text.replace("\r", "\n").splitlines()) <= 79


def test_bars_into_a_regular_file_use_the_plain_mode(tmp_path, monkeypatch):
    """nohup keeps the controlling terminal (/dev/tty answers), but its stream is a file: plain ASCII bars."""
    from obsflood import console
    monkeypatch.setenv("OBSFLOOD_PROGRESS", "auto")
    monkeypatch.setattr(console, "_terminal_columns", lambda: 80)
    with open(tmp_path / "nohup.out", "w", encoding="utf-8") as stream:
        for _ in console.progress(range(50), desc="x", file=stream, miniters=1):
            pass
    text = (tmp_path / "nohup.out").read_text(encoding="utf-8")
    assert "x: 100%" in text and "█" not in text and "#" in text           # ascii, never unicode blocks
    with open(tmp_path / "other.out", "w", encoding="utf-8") as stream:
        assert console.bar_settings(stream)["mininterval"] == 30.0
    assert console.bar_settings(_io.StringIO())["mininterval"] == 0.5          # a pipe or tee: interactive


def test_python_warnings_reach_the_console_and_every_log_file(tmp_path, monkeypatch, capsys):
    import logging
    import warnings
    from obsflood import console
    logger = logging.getLogger("obsflood")
    monkeypatch.setattr(logger, "handlers", [])                               # a fresh process' logging
    monkeypatch.setitem(console._CONFIGURED, "done", False)
    monkeypatch.setitem(console._CONFIGURED, "file", None)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        console.setup(tmp_path / "main.log")
        extra = console.add_log_file(tmp_path / "logs" / "run.log")
        try:
            warnings.warn("lbfgs failed to converge", UserWarning)
            np.nanmean(np.full(3, np.nan))                                    # RuntimeWarning: Mean of empty slice
        finally:
            console.remove_log_file(extra)
            console.remove_log_file(console._CONFIGURED["file"])
    for path in (tmp_path / "main.log", tmp_path / "logs" / "run.log"):
        text = path.read_text(encoding="utf-8")
        assert "WARNING UserWarning: lbfgs failed to converge" in text and "Mean of empty slice" in text, text
    assert "lbfgs failed to converge" in capsys.readouterr().out


def test_set_before_and_after_the_command_is_merged():
    from obsflood.cli import build_parser
    parser = build_parser()
    argv = ["--set", "runtime.workers=4", "--config", "configs/data.yaml", "prepare", "chips", "list", "--set",
            "train.max_minutes=10"]
    assert parser.parse_args(argv).overrides == ["runtime.workers=4", "train.max_minutes=10"]
    assert parser.parse_args(["--set", "a=1", "prepare", "chips", "--set", "b=2", "list", "--set", "c=3"]).overrides == \
        ["a=1", "b=2", "c=3"]
    assert parser.parse_args(["prepare", "chips", "list", "--set", "c=3"]).overrides == ["c=3"]
    assert parser.parse_args(["--set", "a=1", "prepare", "chips", "list"]).overrides == ["a=1"]
    assert parser.parse_args(["prepare", "chips", "list"]).overrides == []
    assert parser.parse_args(["prepare", "chips", "list"]).config == "configs/core.yaml"  # the inherited data config


def test_the_command_line_lists_no_archived_command():
    from obsflood.cli import PREPARE_COMMANDS, build_parser
    assert set(PREPARE_COMMANDS) == {"paths", "corpus", "inputs", "qa", "synth", "chips"}
    assert not {"labels", "models", "bench", "observe", "adapt", "pilot", "r7", "r8"} & set(PREPARE_COMMANDS)
    with pytest.raises(SystemExit):
        build_parser().parse_args(["pilot", "run"])


def test_the_command_line_parser_imports_neither_torch_nor_numpy():
    import subprocess
    import sys
    from pathlib import Path
    code = ("import sys; from obsflood.cli import build_parser; build_parser(); "
            "print('torch' in sys.modules, 'numpy' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                         cwd=Path(__file__).resolve().parents[1])
    assert out.stdout.split() == ["False", "False"], out.stderr


def test_a_command_that_cannot_be_imported_fails_alone(monkeypatch):
    import importlib
    from obsflood import cli
    real = importlib.import_module

    def broken(name, *args, **kwargs):
        if name == "obsflood.chips.cli":
            raise OSError("libcudnn.so.9: cannot open shared object file")
        return real(name, *args, **kwargs)
    monkeypatch.setattr(cli.importlib, "import_module", broken)
    assert cli.main(["prepare", "chips"]) == 1
    with pytest.raises(SystemExit) as exc:
        cli.main(["prepare", "paths", "--help"])
    assert exc.value.code == 0




def test_the_machine_paths_template_names_the_weights_the_mainline_reads():
    """The paper architecture requests ResNet-50 assets, independently of the archived model registry."""
    import yaml
    from obsflood.config import WEIGHT_KEYS, load_config
    from obsflood.runtime import weights_needed
    raw = yaml.safe_load(open("configs/local_paths.example.yaml", encoding="utf-8"))
    assets = raw["paths"]["official_assets"]
    assert "resnet50_imagenet" in assets
    assert "explore_root" not in raw["paths"]["obsflood"]
    cfg = load_config("configs/r12.yaml")
    assert WEIGHT_KEYS["resnet50"] == "resnet50_imagenet"
    assert weights_needed(cfg) == ({"resnet50_imagenet"}, {})
    assert weights_needed({"learn": {"arch": {"encoder": "resnet50", "pretrained": True}}}) == \
        ({"resnet50_imagenet"}, {})
    assert weights_needed({"r12": {"base": {"arch": "unet_r50"}},
                           "models": {"unused_registry_entry": {"encoder": "terramind_v1_large"}}}) == (set(), {})


def test_lenient_jsonl_skips_interleaved_lines(tmp_path):
    from obsflood.io import read_jsonl_lenient
    path = tmp_path / "errors.jsonl"
    path.write_text('{"a": 1}\n{"b": 2{"c": 3}\n\n[1, 2]\n{"d": 4}\n', encoding="utf-8")
    records, bad = read_jsonl_lenient(path)
    assert records == [{"a": 1}, {"d": 4}] and bad == 2
    assert read_jsonl_lenient(tmp_path / "missing.jsonl") == ([], 0)
