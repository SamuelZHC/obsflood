"""The shared layer (obsflood/core): run context, stage engine, folds, design, audit, scoring, thresholds, paired
comparisons and architectures, and the chip-set build helpers the 'chips' command calls."""


from __future__ import annotations


import argparse


import ast


from pathlib import Path


import numpy as np


import pytest


import torch


from obsflood.chips import format as fmt


from obsflood.chips import synthetic


from obsflood.config import ConfigError, load_config


from obsflood.core import archs, audit, design, folds


from obsflood.core import score as SC


from obsflood.core.engine import Engine, ok_result, stage_state


from obsflood.core.run import DataProblem, MissingInput, Run, file_stamp, reference_rows, set_stamp


REPO = Path(__file__).resolve().parents[1]


SMALL = {"size": 40, "chips_per_event": 4, "dev_events": 6, "target_events": 3, "ref_events": 6, "bench_events": 3,
         "dry_share": 0.25}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return synthetic.build_world(tmp_path_factory.mktemp("core_world"), SMALL)


def make_run(tmp_path, cls=Run, **overrides) -> Run:
    cfg = load_config("configs/core.yaml", [f"{k}={v}" for k, v in overrides.items()])
    return cls.build(cfg, profile="quick", synthetic=True, runs_root=tmp_path, local_path=tmp_path / "absent.yaml")


def test_the_package_imports_no_archived_module():
    archived = {"pilot", "adapt", "bench", "diagnose", "dualfreq", "r7", "r8"}
    hits = []
    for path in sorted((REPO / "obsflood").rglob("*.py")):
        rel = path.relative_to(REPO).as_posix()
        package = rel.split("/")[:-1]                       # obsflood[/sub...]
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.ImportFrom):
                base = package[:len(package) - node.level + 1] if node.level else []
                parts = base + (node.module.split(".") if node.module else [])
                names = [parts] + [parts + [a.name] for a in node.names]
            elif isinstance(node, ast.Import):
                names = [a.name.split(".") for a in node.names]
            for parts in names:
                if len(parts) >= 2 and parts[0] == "obsflood" and parts[1] in archived:
                    hits.append(f"{rel}:{node.lineno}: {'.'.join(parts)}")
    assert not hits, hits
    # a checkout updated in place keeps the emptied folders (byte-code caches); only source files count
    assert not [d.name for d in (REPO / "obsflood").iterdir() if d.is_dir() and d.name in archived
                and any(d.rglob("*.py"))]
    # A clean public checkout has no local archive. Verify that it stays excluded.
    assert "/legacy/" in (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()


def test_run_overlays_profile_synthetic_and_set(tmp_path):
    class Round(Run):
        OVERLAY = "rx"
        DEFAULT_CONFIG = "configs/rx.yaml"

    cfg = load_config("configs/core.yaml")
    cfg["run"] = {"name": "rx"}
    cfg["rx"] = {"profile": "quick", "q": {"n": 5}, "folds": {"k": 4, "seed": 1},
                 "profiles": {"quick": {"rx": {"q": {"n": 2}}}, "full": {}},
                 "synthetic": {"config": {"rx": {"q": {"n": 1}}, "scoring": {"max_chips_per_event": 2}}}}
    r = Round.build(cfg, profile="quick", synthetic=True, runs_root=tmp_path, local_path=tmp_path / "absent.yaml",
                    overrides=["rx.q.m=7"])
    assert r.setting("q") == {"n": 1, "m": 7}                           # profile, then synthetic, then --set
    assert r.setting("folds") == {"k": 4, "seed": 1}                    # the round's key replaces the shared one
    assert r.setting("sets")["corpus"] == "syn_dev"                     # shared key, shared synthetic overlay
    assert r.setting("scoring")["max_chips_per_event"] == 2 and r.setting("absent", 3) == 3
    assert r.cfg["learn"]["arch"]["encoder"] == "resnet18"
    assert r.name == "rx_quick_synthetic" and r.out == tmp_path / "rx_quick_synthetic" / "pilot"
    assert r.stage_dir("q1") == r.out / "q1" and r.chips_root == tmp_path / "chips_synthetic"
    assert r.ledger.parent == tmp_path / "ledger_synthetic" and r.indicative and r.local is None and r.corpus is None
    assert r.device.type in ("cpu", "cuda") and len(r.digest) == 16
    assert r.recipe({"epochs": 3}, None, {"lr": 0.1}) == {**r.cfg["learn"]["recipe"], "epochs": 3, "lr": 0.1}
    full = Round.build(cfg, profile="full", synthetic=False, runs_root=tmp_path,
                       local_path=REPO / "configs" / "local_paths.example.yaml")
    assert full.setting("q") == {"n": 5} and full.name == "rx_full" and not full.indicative
    assert full.cfg["learn"]["arch"]["encoder"] == "resnet50" and full.setting("sets")["corpus"] == "corpus_dev"
    with pytest.raises(ConfigError):
        Round.build(cfg, profile="huge", synthetic=True, runs_root=tmp_path)
    with pytest.raises(ConfigError):                                    # machine paths are needed outside synthetic
        Round.build(cfg, synthetic=False, runs_root=tmp_path, local_path=tmp_path / "absent.yaml")
    with pytest.raises(ConfigError):
        Round.build(cfg, synthetic=True, local_path=tmp_path / "absent.yaml")       # no runs root at all
    # the global --config default means "the round's own file"; another file is taken as given
    assert Round.config_path(argparse.Namespace(config="configs/core.yaml")) == "configs/rx.yaml"
    assert Round.config_path(argparse.Namespace(config="other.yaml")) == "other.yaml"
    assert Run.config_path(argparse.Namespace(config=None)) == "configs/core.yaml"
    args = argparse.Namespace(config="configs/core.yaml", overrides=["folds.k=2"], profile=None, synthetic=True,
                              local_paths=str(tmp_path / "absent.yaml"), runs_root=str(tmp_path))
    r2 = Run.from_args(args)
    assert r2.profile == "quick" and r2.synthetic and r2.setting("folds")["k"] == 2
    assert Run.from_args(args, synthetic=True, profile="full").profile == "full"


def test_run_chip_sets_and_stamps(world, tmp_path):
    r = make_run(tmp_path)
    assert r.chipset("syn_dev") is None
    with pytest.raises(MissingInput):
        r.require_set("syn_dev")
    from obsflood.chips.build import chip_set_states, synthetic_world
    paths = synthetic_world(r)
    assert set(paths) == set(synthetic.SETS) and all(Path(p).parent == r.chips_root for p in paths.values())
    cs, ref = r.require_set("syn_dev"), r.require_set("syn_ref")
    states = chip_set_states(r)
    assert set(states) == set(synthetic.SETS) and states["syn_dev"][1] == len(cs)
    assert set_stamp(cs) != set_stamp(ref) and set_stamp(cs) == set_stamp(fmt.ChipSet(cs.path))
    assert file_stamp(cs.path / "set.json").split(":")[0] == str((cs.path / "set.json").stat().st_size)
    rows = r.reference_rows(ref)
    assert rows == reference_rows(r, ref) and rows and all(int(x["independent"]) for x in rows)
    r.cfg["references_independent_only"] = False
    assert len(r.reference_rows(ref)) == len(ref.select(labelled=True))


def test_set_matches_and_build_set_inputs(tmp_path):
    from types import SimpleNamespace
    from obsflood.chips.build import build_set, set_matches, wanted_settings
    r = make_run(tmp_path)
    want = wanted_settings(r, "bench", {"dataset": "kurosiwo"})
    assert want == {"caps": {"train": 0, "validation": 0, "test": 0}, "seed": 0, "allow_official_test": False}
    assert wanted_settings(r, "bench", {"dataset": "kurosiwo", "allow_official_test": True})["allow_official_test"]
    built = SimpleNamespace(info={"settings": {**want, "allow_official_test": True}})
    assert set_matches(built, want)                                     # opened test splits serve a closed request
    closed = SimpleNamespace(info={"settings": want})
    assert not set_matches(closed, {**want, "allow_official_test": True})
    assert not set_matches(closed, {**want, "caps": {"train": 5}})
    a = SimpleNamespace(info={"settings": {"external": {"workers": 2, "days": 30}, "root": "/x"}})
    assert set_matches(a, {"external": {"workers": 8, "days": 30}, "root": "/x"})   # worker counts aside
    with pytest.raises(MissingInput):
        build_set(r, "corpus", "corpus_dev", {})                        # no machine paths: no frozen corpus
    with pytest.raises(MissingInput):
        build_set(r, "bench", "bench_kurosiwo", {"dataset": "kurosiwo"})
    with pytest.raises(MissingInput):
        build_set(r, "external", "ref_ufo", {"dataset": "ufo"})
    with pytest.raises(ValueError):
        build_set(r, "other", "x", {})
    with pytest.raises(ValueError):
        wanted_settings(r, "other", {})


def make_engine(calls, **changes) -> Engine:
    def stage(name, result=None, raises=None):
        def run(r, out):
            calls.append(name)
            if raises is not None:
                raise raises
            (out / "note.txt").write_text(name, encoding="utf-8")
            return dict(result or {"status": "ok", "why": f"{name} ran"}, value=r.cfg["rx"][name]["n"])
        return run
    spec = dict(round=0, order=("env", "prep", "a", "b", "c", "report"),
                stages={"env": stage("env"), "prep": stage("prep", {"status": "ok", "why": "found", "stamp": "s1"}),
                        "a": stage("a", {"verdict": "pass", "why": "fine"}), "b": stage("b"), "c": stage("c")},
                needs={"prep": ("env",), "a": ("prep",), "b": ("a",), "c": ("env",)}, soft={"c": ("a",)},
                volatile=("prep",), revision={"a": 2},
                sections={"env": ("learn",), "prep": ("rx.prep",), "a": ("rx.a", "evidence"), "b": ("rx.b",),
                          "c": ("rx.c",)},
                checks={"a": "A", "b": "B"}, bring={"a": ("prep",)}, memo="ran", log_name="rx")
    spec.update(changes)
    return Engine(**spec)


@pytest.fixture()
def run0(tmp_path):
    r = make_run(tmp_path)
    r.cfg["rx"] = {s: {"n": 1} for s in ("env", "prep", "a", "b", "c")}
    return r


def fresh(r: Run) -> Run:
    """A new invocation on the same run folder (the per-invocation memo is empty)."""
    return Run(cfg=r.cfg, runs_root=r.runs_root, profile=r.profile, synthetic=r.synthetic, local=r.local)


def test_engine_runs_dependencies_and_reuses_an_unchanged_stage(run0):
    calls: list[str] = []
    eng = make_engine(calls)
    res = eng.run_stage(run0, "b")
    assert calls == ["env", "prep", "a", "b"] and res["status"] == "ok" and res["stage"] == "b" and res["check"] == "B"
    assert res["value"] == 1 and len(res["fingerprint"]) == 16 and res["minutes"] >= 0
    d = run0.stage_dir("b")
    assert (d / "DONE").is_file() and (d / "result.json").is_file() and (d / "note.txt").read_text() == "b"
    assert stage_state(run0, "b") == res == eng.stage_state(run0, "b") and ok_result(res)
    assert eng.run_stage(run0, "b") is res and calls == ["env", "prep", "a", "b"]       # once per invocation
    calls.clear()
    again = eng.run_stage(fresh(run0), "b")
    assert calls == ["prep"]                                  # only the volatile stage runs; the rest is reused
    assert again["fingerprint"] == res["fingerprint"] and again == res
    calls.clear()
    assert eng.run_stage(fresh(run0), "a", force=True)["verdict"] == "pass" and calls == ["prep", "a"]
    with pytest.raises(ValueError):
        eng.run_stage(run0, "report")
    with pytest.raises(ValueError):
        make_engine(calls, order=("env",))
    with pytest.raises(ValueError):
        make_engine(calls, needs={"a": ("nowhere",)})


def test_engine_reruns_on_a_changed_section_revision_stamp_or_identity(run0):
    calls: list[str] = []
    eng = make_engine(calls)
    first = {s: eng.run_stage(run0, s)["fingerprint"] for s in ("a", "b", "c")}
    calls.clear()
    r = fresh(run0)
    r.cfg["rx"]["b"]["n"] = 2                                 # b's own section: b alone runs again
    assert eng.run_stage(r, "b")["value"] == 2 and eng.run_stage(r, "c")["fingerprint"] == first["c"]
    assert calls == ["prep", "b"] and eng.stage_fingerprint(r, "a") == first["a"]
    calls.clear()
    r = fresh(run0)
    r.cfg["rx"]["a"]["n"] = 3                                 # an upstream section: a, then b and the soft reader c
    got = {s: eng.run_stage(r, s) for s in ("b", "c")}
    assert calls == ["prep", "a", "b", "c"] and got["b"]["fingerprint"] != first["b"]
    assert got["c"]["fingerprint"] != first["c"]
    calls.clear()
    r = fresh(run0)
    r.cfg["learn"]["device"] = "cpu"                          # env reads `learn`; everything follows
    eng.run(r, only=["b"])
    assert calls == ["env", "prep", "a", "b"]
    for change in ({"revision": {"a": 3}},                    # a bumped revision
                   {"stages": {**eng.stages, "prep": lambda r, out: {"status": "ok", "why": "new", "stamp": "s2"}}},
                   {"identity": lambda r, name: {"day": "tomorrow"} if name == "a" else {}},
                   {"round": 1}):
        calls.clear()
        other = make_engine(calls, **change)
        other.run_stage(fresh(run0), "a")
        assert "a" in calls, change
        calls.clear()
        other.run_stage(fresh(run0), "a")
        assert "a" not in calls, change                       # and it is stable afterwards


def test_engine_identity_includes_the_chip_sets_when_asked(run0):
    from obsflood.chips.build import synthetic_world
    calls: list[str] = []
    built: list[str] = []
    eng = make_engine(calls, sets=("c",), before={"c": lambda r: built.append("world") or synthetic_world(r)})
    fp = eng.run_stage(run0, "c")["fingerprint"]
    assert built == ["world"] and run0.chipset("syn_dev") is not None
    calls.clear()
    assert eng.run_stage(fresh(run0), "c")["fingerprint"] == fp and "c" not in calls
    info = fmt.read_json(run0.chips_root / "syn_ref" / "set.json")
    fmt.write_json(run0.chips_root / "syn_ref" / "set.json", {**info, "created": "later"})   # a rebuilt set
    assert eng.run_stage(fresh(run0), "c")["fingerprint"] != fp and calls[-1] == "c"
    assert eng.run_stage(fresh(run0), "b")["status"] == "ok" and eng.stage_fingerprint(run0, "b")   # b ignores sets


def test_engine_skips_on_missing_input_and_reports_errors(run0, caplog):
    calls: list[str] = []
    eng = make_engine(calls)
    stages = dict(eng.stages)

    def missing(r, out):
        calls.append("a")
        raise MissingInput("chip set corpus_dev not built")

    def broken(r, out):
        calls.append("c")
        raise RuntimeError("boom")

    def misread(r, out):
        raise DataProblem("band 3 missing")
    eng = make_engine(calls, stages={**stages, "a": missing, "c": broken})
    res = eng.run_stage(run0, "b")
    a = stage_state(run0, "a")
    assert a is None and not (run0.stage_dir("a") / "DONE").exists()
    stored = fmt.read_json(run0.stage_dir("a") / "result.json")
    assert stored["status"] == "skipped" and stored["why"] == "chip set corpus_dev not built" and stored["check"] == "A"
    assert res["status"] == "skipped" and "needs stage a" in res["why"] and "corpus_dev" in res["why"]
    assert not run0.stage_dir("b").exists() and calls == ["env", "prep", "a"] and not ok_result(res)
    with caplog.at_level("ERROR"):
        err = eng.run_stage(run0, "c")
    assert err["status"] == "error" and err["why"] == "RuntimeError: boom" and not ok_result(err)
    assert not (run0.stage_dir("c") / "DONE").exists() and stage_state(run0, "c") is None
    assert fmt.read_json(run0.stage_dir("c") / "result.json")["status"] == "error"
    bad = make_engine(calls, stages={**stages, "a": misread}).run_stage(fresh(run0), "a")
    assert bad == {**bad, "status": "error", "why": "data problem: band 3 missing"}
    calls.clear()
    assert make_engine(calls).run_stage(fresh(run0), "b")["status"] == "ok"       # the input arrived: it runs
    assert calls == ["prep", "a", "b"]


def test_an_interrupted_rerun_is_not_marked_done(run0):
    calls: list[str] = []
    eng = make_engine(calls)
    assert eng.run_stage(run0, "a")["verdict"] == "pass" and (run0.stage_dir("a") / "DONE").is_file()

    def interrupted(r, out):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        make_engine(calls, stages={**eng.stages, "a": interrupted}).run_stage(fresh(run0), "a", force=True)
    assert not (run0.stage_dir("a") / "DONE").exists() and stage_state(run0, "a") is None


def test_engine_runner_plan_only_budget_and_report(run0, monkeypatch):
    calls: list[str] = []
    eng = make_engine(calls)
    assert eng.plan() == ["env", "prep", "a", "b", "c"]
    assert eng.plan(["a", "c"]) == ["prep", "a", "c"]                    # a brings its data stage; order kept
    with pytest.raises(ValueError):
        eng.plan(["report"])
    assert eng.run(run0, only=["a"], dry_run=True) == {"dry_run": True, "stages": ["prep", "a"]} and not calls
    text = eng.describe(run0, eng.plan())
    assert "round-0 pilot plan (quick, synthetic)" in text and "to run" in text and "needs env,(a)" in text
    results = eng.run(run0, only=["a"])
    assert list(results) == ["prep", "a", "env"] and calls == ["env", "prep", "a"]
    assert "done: pass" in eng.describe(run0, ["a"]) and set(eng.finished(run0)) == {"env", "prep", "a"}
    calls.clear()
    payload = eng.run(fresh(run0), force=["b"], report=lambda r, res: {"n": len(res), "meta": eng.meta(r)})
    assert calls == ["prep", "b", "c"] and payload["n"] == 5
    assert payload["meta"] == {"round": 0, "profile": "quick", "synthetic": True, "run": run0.name,
                               "config_digest": run0.digest, "runs_root": str(run0.runs_root)}
    calls.clear()
    eng.run(fresh(run0), force=["all"])
    assert calls == ["env", "prep", "a", "b", "c"]
    calls.clear()
    # the budget is used up after the start. Only the engine's clock is replaced: the logging module reads
    # time.time as well (before Python 3.13), so patching the function itself would let it eat the first tick
    from types import SimpleNamespace
    clock = iter([0.0] + [7200.0] * 50)
    monkeypatch.setattr("obsflood.core.engine.time", SimpleNamespace(time=lambda: next(clock)))
    out = eng.run(fresh(run0), budget_hours=1.0, force=["all"])
    assert not calls and all(out[s]["status"] == "not_run" for s in eng.plan())


def test_groups_and_folds():
    g = folds.link_groups(["a", "b", "c", "d"], [("a", "c"), ("c", "d"), ("x", "a")])
    assert g == {"a": "a", "c": "a", "d": "a", "b": "b"}
    sizes = {f"g{i}": s for i, s in enumerate([50, 40, 30, 20, 10, 5, 5])}
    f = folds.assign_folds(sizes, 3, seed=1)
    assert set(f) == set(sizes) and set(f.values()) == {0, 1, 2}
    load = [sum(sizes[k] for k, v in f.items() if v == i) for i in range(3)]
    assert max(load) - min(load) <= 50 and f == folds.assign_folds(sizes, 3, seed=1)
    assert f == folds.assign_folds(dict(reversed(list(sizes.items()))), 3, seed=1)     # not the order given
    assert set(folds.assign_folds({"a": 1, "b": 2}, 5).values()) == {0, 1}          # k capped at the groups
    assert folds.assign_folds({}, 3) == {}
    ties = {f"t{i}": 10 for i in range(12)}                                          # ties: the seed decides
    assert folds.assign_folds(ties, 3, seed=0) == folds.assign_folds(ties, 3, seed=0)
    assert folds.assign_folds(ties, 3, seed=0) != folds.assign_folds(ties, 3, seed=1)
    assert sorted(list(folds.assign_folds(ties, 3, seed=5).values()).count(i) for i in range(3)) == [4, 4, 4]


def test_cap_rows_and_majority():
    rows = [{"chip_id": f"c{i}", "event": "e1" if i < 7 else "e2"} for i in range(10)]
    capped = folds.cap_rows(rows, 3, seed=0)
    assert sum(r["event"] == "e1" for r in capped) == 3 and sum(r["event"] == "e2" for r in capped) == 3
    assert [r["chip_id"] for r in capped] == [r["chip_id"] for r in rows if r in capped]   # order kept
    assert capped == folds.cap_rows(rows, 3, seed=0) == folds.cap_rows(list(reversed(rows)), 3, seed=0)[::-1]
    assert len(folds.cap_rows(rows, 0)) == 10 and len(folds.cap_rows(rows, 100)) == 10
    picks = {tuple(r["chip_id"] for r in folds.cap_rows(rows, 3, seed=s)) for s in range(8)}
    assert len(picks) > 1                                                             # the seed picks the chips
    assert folds.cap_rows(rows, 3)[0] is not rows[0]                                  # copies
    assert folds.majority(["b", "a", "b", "a"]) == "a" and folds.majority([]) == ""


def _chip(label, dvv, dvh, jrc=None):
    h, w = label.shape
    chip = {"label": label.astype(np.uint8), "valid": np.ones((h, w), np.uint8),
            "dprime": np.stack([dvv, dvh]).astype(np.float32), "archive_depth": np.full((h, w), 12, np.uint8),
            "meta": {"label_scheme": "water2", "chip_id": "c", "sar_channels": []}}
    if jrc is not None:
        chip["jrc"] = jrc.astype(np.uint8)
    return chip


def test_chip_record_counts_tiers_permanent_and_nonflood():
    label = np.zeros((4, 4), np.uint8)
    label[0, :] = 1
    dvv = np.zeros((4, 4))
    dvv[0, :2] = 3.0                                   # visible
    dvh = np.zeros((4, 4))
    dvh[0, 2] = 3.0                                    # weak (VH >= 2)
    jrc = np.zeros((4, 4))
    jrc[0, 3] = 90                                     # permanent
    pred = np.zeros((4, 4), bool)
    pred[0, 0] = pred[0, 3] = pred[3, 3] = True
    s = SC.settings({"max_chips_per_event": 4, "min_valid": 0.5})
    assert s == SC.DEFAULTS
    rec = SC.chip_record(_chip(label, dvv, dvh, jrc=jrc), pred, s)
    assert (rec["tp"], rec["fp"], rec["fn"], rec["tn"]) == (2, 1, 2, 11)
    assert (rec["w_visible"], rec["h_visible"], rec["w_weak"], rec["w_none"]) == (2, 1, 1, 0)
    assert (rec["w_permanent"], rec["h_permanent"], rec["nonflood_chips"]) == (1, 1, 0)
    r = SC.rates(rec)
    assert r["iou"] == pytest.approx(100 * 2 / 5) and r["rec_visible"] == pytest.approx(50.0)
    dry = SC.chip_record(_chip(np.zeros((4, 4)), dvv, dvh), pred, s)
    assert dry["nonflood_chips"] == 1 and dry["nonflood_fp"] == 3 and dry["nonflood_px"] == 16
    ev = SC.by_event([("e", rec), ("e", dry)])
    assert ev["e"]["chips"] == 2 and SC.nonflood_rate(ev.values())["rate"] == pytest.approx(3 / 16)
    cnt = {k: 0 for k in SC.COUNT_KEYS}                # an event without labelled water has no score
    none = SC.rates({**cnt, "fp": 7, "tn": 93})
    assert all(np.isnan(none[k]) for k in ("iou", "f1", "recall", "precision"))
    assert SC.rates({**cnt, "tp": 1, "tn": 9})["iou"] == pytest.approx(100.0)


def test_predict_chips_scores_a_network_on_whole_chips(world):
    cs = fmt.ChipSet(world["syn_dev"])
    rows = cs.select(split="val")[:3]
    channels = design.INPUTS["change"]
    from obsflood.learn import channels as ch
    torch.manual_seed(0)
    net, _ = archs.build("pixel", ch.expand(channels), 2)
    got = []

    def consume(row, chip, z):
        got.append((row["chip_id"], SC.chip_record(chip, z >= 0, SC.DEFAULTS)))
    SC.predict_chips(net, cs, rows, channels, torch.device("cpu"), workers=0, consume=consume)
    assert [g[0] for g in got] == [r["chip_id"] for r in rows]
    size = SMALL["size"] ** 2
    assert all(rec["chips"] == 1 and rec["tp"] + rec["fp"] + rec["fn"] + rec["tn"] <= size for _, rec in got)


def test_synthetic_world_groups_and_design(world, tmp_path):
    sets = {n: fmt.ChipSet(world[n]) for n in ("syn_dev", "syn_ref", "syn_target")}
    cs = sets["syn_dev"]
    alone = audit.linked_groups(cs)
    clusters = {str(x["cluster"]) for x in cs.rows}
    assert set(alone["groups"]) == clusters and alone["reference_groups"] == {} and alone["clusters"] == len(clusters)
    assert sum(alone["group_sizes"].values()) == len(cs.rows)
    got = audit.linked_groups(sets, {"corpus": "syn_dev", "references": ["syn_ref", "absent"],
                                     "audit_extra": ["syn_target"], "link_days": 10})
    assert got["groups"] == alone["groups"] and got["settings"] == {**audit.DEFAULTS, "link_days": 10}
    assert set(got["reference_groups"]) == {str(x["event"]) for x in sets["syn_ref"].rows}
    assert got["reference_events"] == SMALL["ref_events"] and set(got["located"]) == set(sets)
    assert got["kinds"]["corpus_duplicate"] == 0          # the synthetic events lie 10 km apart: every cluster alone
    assert set(got["groups"].values()) == clusters
    with pytest.raises(ValueError):
        audit.linked_groups(sets, {"link_day": 3})
    with pytest.raises(ValueError):
        audit.linked_groups(sets, {"corpus": "absent"})
    plan = design.design(cs, got["groups"], 3, 0, 2)
    assert plan["k"] == 3 and plan["groups"] == len(clusters) and len(plan["rows"]) == len(cs.select(labelled=True))
    for f in range(3):
        test_events = {r["event"] for r in plan["test"][f]}
        train_events = {r["event"] for r in plan["train"][f]}
        assert test_events and not (test_events & train_events)
        assert all(sum(r["event"] == e for r in plan["test"][f]) <= 2 for e in test_events)
    assert sorted(e for f in range(3) for e in {r["event"] for r in plan["test"][f]}) == sorted(plan["event_fold"])
    assert plan["test"] == design.design(cs, got["groups"], 3, 0, 2)["test"]                # deterministic
    assert set(plan["event_dataset"].values()) == {"synthetic_dev"}
    merged_groups = {r["cluster"]: "G" for r in cs.rows[:8]}        # merge the first clusters into one group
    merged = design.design(cs, merged_groups, 3, 0, 2)
    evs = {r["event"] for r in cs.rows[:8]}
    assert len({tuple(merged["event_fold"][e]) for e in evs}) == 1
    refs = design.design(sets["syn_ref"], got["reference_groups"], 5, 0, 0, rows=sets["syn_ref"].select(labelled=True))
    assert refs["k"] == 5 and sum(len(t) for t in refs["test"]) == len(refs["rows"])
    # the same through a run context: the shared `sets`, `audit`, `folds` and `scoring` settings
    r = make_run(tmp_path)
    synthetic.build_world(r.chips_root, SMALL)
    by_run = audit.run_groups(r)
    assert by_run["groups"] == got["groups"] and set(by_run["located"]) == {"syn_dev", "syn_ref", "syn_target"}
    p = design.run_design(r, r.require_set("syn_dev"), by_run["groups"])
    assert p["k"] == 3 and max(sum(x["event"] == e for x in t) for t in p["test"] for e in p["event_fold"]) <= 4


def test_input_rows_keeps_inputs_most_chips_carry(world, tmp_path):
    cs = fmt.ChipSet(world["syn_dev"])
    kept, usable, cov = design.input_rows(cs, cs.rows, ["post", "change", "terrain"], 0.95)
    assert kept == ["post", "change", "terrain"] and len(usable) == len(cs.rows) and cov["terrain"] == 1.0
    w = fmt.open_writer(tmp_path, "mixed", "test", {})            # a third of the chips without HAND and slope
    for i in range(6):
        c = cs.load(cs.rows[i])
        meta = c.pop("meta")
        if i % 3 == 0:
            c.pop("hand")
            c.pop("slope")
        w.add(c, meta)
    mixed = w.close({})
    kept, usable, cov = design.input_rows(mixed, mixed.rows, ["post", "change", "terrain"], 0.95)
    assert kept == ["post", "change"] and len(usable) == 6 and cov["terrain"] == pytest.approx(4 / 6)
    kept, usable, _ = design.input_rows(mixed, mixed.rows, ["post", "terrain"], 0.5)
    assert kept == ["post", "terrain"] and len(usable) == 4                     # same chips for every input
    meta = {"sar_channels": ["post_vv", "post_vh"], "optical_bands": ["B03"]}
    assert design.channel_names_ok(meta, ["post_vv", "post_vh", "hand"])
    assert not design.channel_names_ok(meta, ["pre_vv"]) and not design.channel_names_ok(meta, ["mndwi"])


def test_overlaps_and_parse_day():
    assert audit.overlap_fraction((0, 0, 1, 1), (2, 2, 3, 3)) == 0.0
    assert audit.overlap_fraction((0, 0, 2, 2), (1, 0, 3, 2)) == pytest.approx(0.5)
    assert audit.overlap_fraction((0, 0, 4, 4), (1, 1, 2, 2)) == pytest.approx(1.0)      # of the smaller box
    assert audit.parse_day("2020-01-05T10:00:00Z").day == 5 and audit.parse_day("") is None
    assert audit.parse_day("not a date") is None
    index = [{"set": "s", "cluster": "a", "box": (0.0, 0.0, 0.1, 0.1), "day": audit.parse_day("2020-01-01")},
             {"set": "s", "cluster": "b", "box": (0.05, 0.0, 0.15, 0.1), "day": audit.parse_day("2020-01-11")},
             {"set": "s", "cluster": "a", "box": (0.05, 0.0, 0.15, 0.1), "day": None},     # same cluster as the first
             {"set": "s", "cluster": "c", "box": None, "day": None},
             {"set": "s", "cluster": "d", "box": (5.0, 5.0, 5.1, 5.1), "day": None}]
    pairs = audit.overlapping_pairs(index, 0.05, 0.1)
    assert [(i, j) for i, j, _ in pairs] == [(0, 1), (1, 2)] and pairs[0][2] == pytest.approx(0.5)
    assert audit.overlapping_pairs(index, 0.05, 0.6) == [(1, 2, pytest.approx(1.0))]
    assert audit.gap_days(index[0], index[1]) == 10.0 and audit.gap_days(index[0], index[2]) is None


def test_linked_groups_link_undated_and_reference_duplicates(tmp_path):
    pytest.importorskip("pyproj")                                    # footprints need the chip grids in lon-lat

    def chipset(name, specs):
        w = fmt.open_writer(tmp_path, name, "test", {})
        for cid, ds, ev, day, x0, split in specs:
            w.add({"sar": np.zeros((1, 32, 32), np.float16), "valid": np.ones((32, 32), np.uint8),
                   "label": np.zeros((32, 32), np.uint8)},
                  {"split": split, "sar_channels": ["post_vv"], "label_scheme": "water2", "dataset": ds,
                   "chip_id": cid, "event": ev, "cluster": ev, "post_time": day, "independent": True,
                   "grid": {"crs": "EPSG:32633", "transform": [10.0, 0.0, x0, 0.0, -10.0, 4.6e6], "width": 32,
                            "height": 32}})
        return w.close({})
    corpus = chipset("corpus", [("a", "d1", "ea", "", 500000.0, "train"), ("b", "d2", "eb", "", 500050.0, "train"),
                                ("c", "d1", "ec", "2020-01-01", 600000.0, "train"),
                                ("d", "d2", "ed", "2020-01-09", 600100.0, "val"),
                                ("e", "d1", "ee", "2022-06-01", 600100.0, "train")])
    ref1 = chipset("refone", [("r1", "fp", "fp:x", "2021-05-01", 700000.0, "reference"),
                              ("r3", "fp", "fp:z", "2020-01-03", 600050.0, "reference")])
    ref2 = chipset("reftwo", [("r2", "ufo", "ufo:y", "2021-05-03", 700100.0, "reference")])
    got = audit.linked_groups({"corpus": corpus, "refone": ref1, "reftwo": ref2},
                              {"references": ["refone", "reftwo"]})
    g, k = got["groups"], got["kinds"]
    assert k["corpus_undated"] == 1 and g["ea"] == g["eb"]
    assert k["corpus_duplicate"] == 1 and k["corpus_duplicate_cross_dataset"] == 1 and k["split_leaks"] == 1
    assert g["ec"] == g["ed"] != g["ee"] and g["ec"] != g["ea"] and k["corpus_same_place_other_time"] == 2
    assert got["label_pairs"] == [["corpus", "c", "corpus", "d"]] and got["group_sizes"] == {"ea": 2, "ec": 2, "ee": 1}
    assert k["reference_duplicate"] == 1 and got["reference_groups"]["fp:x"] == got["reference_groups"]["ufo:y"]
    assert got["reference_groups"]["fp:z"] == "fp:z" and k["pairs_with_extra_sets"] == 0
    assert got["reference_hits"] == {"refone": {"fp:z": ["r3"]}} and k["reference_vs_corpus_duplicate"] == 2
    idx = audit.chip_index(corpus, "corpus")
    assert idx[0]["box"] and idx[0]["day"] is None and idx[2]["day"].year == 2020 and idx[3]["split"] == "val"
    far = audit.linked_groups(corpus, {"link_days": 3})
    assert far["groups"]["ec"] != far["groups"]["ed"] and far["kinds"]["corpus_duplicate"] == 0


def _crossed(rng, noise=0.5):
    rows = []
    for e in range(8):
        ds = "A" if e < 4 else "B"
        for a, ea in (("x", 0.0), ("y", 3.0), ("z", 1.0)):
            for i, ei in (("p", 0.0), ("q", 2.0)):
                rows.append({"event": f"e{e}", "dataset": ds, "arch": a, "input": i, "seed": 0,
                             "iou": 50 + 6 * e + (5 if ds == "B" else 0) + ea + ei + noise * rng.standard_normal()})
    return rows


@pytest.mark.parametrize("name", ["pixel", "local", "unet_r18", "vit"])
def test_architectures_keep_any_size(name):
    torch.manual_seed(0)
    net, prov = archs.build(name, ["post_vv", "post_vh", "dprime_vv"], 2)
    net.eval()
    with torch.no_grad():
        out = net({"x": torch.randn(2, 3, 45, 37)})["logits"]
    assert out.shape == (2, 2, 45, 37) and torch.isfinite(out).all() and prov["parameters"] > 0


def test_imagenet_architecture_needs_weights():
    ok, why = archs.available("unet_r50_imagenet", None)
    assert not ok and "ImageNet" in why
    with pytest.raises(archs.ArchUnavailable):
        archs.build("unet_r50_imagenet", ["post_vv"], 2, None)
    with pytest.raises(ConfigError):
        archs.build("absent", ["post_vv"], 2)
    assert archs.available("vit") == (True, "") and not archs.available("absent")[0]
    assert archs.LocalNet.receptive_field() == 31 and archs.receptive_field("local") == "31 px"
    pe = archs.sincos_2d(3, 4, 8, "cpu", torch.float32)
    assert pe.shape == (12, 8) and not torch.allclose(pe[0], pe[1])
