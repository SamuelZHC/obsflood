"""Required corpus guards: ingest/split/freeze never touch labels; the build never decodes T1/QUARANTINE labels;
the role truth table; folds are cluster-disjoint, CAL lies inside the training clusters, LODO, salt and pilot caps."""
from __future__ import annotations

from collections import Counter

import pytest

import corpus_fakes as fakes
from obsflood.config import ConfigError
from obsflood.corpus import build as build_mod
from obsflood.corpus.clusters import cluster_rows
from obsflood.corpus.ingest import run_ingest
from obsflood.corpus.split import (assign_folds, assign_roles, cluster_roles, dev_composition, make_part,
                                   pilot_scope, run_freeze, run_split, run_verify)
from obsflood.freeze import load_freeze
from obsflood.io import read_csv, read_json
from obsflood.store import LabelGuard, TileStore


def _no_labels(monkeypatch) -> list:
    """Every label-store access raises; any other store access is recorded (none is expected before the build)."""
    touched = []
    original_read, original_write = TileStore.read, TileStore.write

    def read(self, tile, layer, *args, **kwargs):
        if layer == "labels":
            raise AssertionError(f"labels read of {tile}")
        touched.append(("read", tile, layer))
        return original_read(self, tile, layer, *args, **kwargs)

    def write(self, tile, layer, *args, **kwargs):
        if layer == "labels":
            raise AssertionError(f"labels written for {tile}")
        touched.append(("write", tile, layer))
        return original_write(self, tile, layer, *args, **kwargs)

    def check(self, tile, purpose="read"):
        raise AssertionError(f"label guard consulted for {tile} ({purpose})")

    monkeypatch.setattr(TileStore, "read", read)
    monkeypatch.setattr(TileStore, "write", write)
    monkeypatch.setattr(LabelGuard, "check", check)
    return touched


def _prepared(tmp_path, monkeypatch, **attrs):
    ctx = fakes.make_world(tmp_path, monkeypatch, **attrs)
    out = run_ingest(ctx)
    assert not out["errors"] and not out["unit_errors"]
    run_split(ctx)
    run_freeze(ctx)
    return ctx


# ------------------------------------------------------------------ guard 1
def test_ingest_split_freeze_never_read_labels(tmp_path, monkeypatch):
    ctx = fakes.make_world(tmp_path, monkeypatch, labels_raise=True, inputs_raise=True)
    touched = _no_labels(monkeypatch)
    out = run_ingest(ctx)
    assert not out["errors"]
    run_split(ctx)
    fid = run_freeze(ctx)
    assert run_verify(ctx) == 0
    assert touched == [] and sum(fakes.CALLS["load_labels"].values()) == 0
    assert sum(fakes.CALLS["load_inputs"].values()) == 0
    manifest = (tmp_path / "corpus" / "manifest" / "manifest.csv").read_text()
    assert "pflood" not in manifest                      # label statistics a reader offers never enter the manifest
    kuro_events = sum(1 for spec in fakes.WORLD if spec[0] == "kurosiwo")
    assert out["reports"]["kurosiwo"]["dropped_columns"] == {"pflood": kuro_events}
    assert load_freeze(tmp_path / "corpus").freeze_id == fid
    assert not (tmp_path / "corpus" / "tiles").exists()


# ------------------------------------------------------------------ guard 2
def test_build_never_decodes_sealed_or_quarantined_labels(tmp_path, monkeypatch):
    ctx = _prepared(tmp_path, monkeypatch)
    freeze = ctx.freeze
    roles = freeze.roles
    sealed = [t for t, r in roles.items() if r in ("T1", "QUARANTINE")]
    assert {roles[t] for t in sealed} == {"T1", "QUARANTINE"}
    out = build_mod.run_build(ctx, "dev", workers=0)
    assert out["failed"] == 0
    store = TileStore(tmp_path / "corpus")
    for tile in sealed:
        assert fakes.CALLS["load_labels"][tile] == 0 and fakes.CALLS["load_inputs"][tile] == 0
        assert not store.has(tile, "labels") and not store.has(tile, "native")
    readable = [t for t, r in roles.items() if r in ("DEV", "COMPARE", "XSENSOR")]
    for tile in readable:
        assert store.has(tile, "native") and store.has(tile, "labels")
        assert fakes.CALLS["load_labels"][tile] == 1
    assert out["built"] == len(readable)
    # resume: nothing left to do, no reader call
    calls = sum(fakes.CALLS["load_labels"].values())
    again = build_mod.run_build(ctx, "dev", workers=0)
    assert again["built"] == 0 and again["already"] == len(readable)
    assert sum(fakes.CALLS["load_labels"].values()) == calls
    # T1 inputs only with labels=False; QUARANTINE never
    with pytest.raises(ConfigError):
        build_mod.run_build(ctx, "dev", roles=("T1",), workers=0)
    with pytest.raises(ConfigError):
        build_mod.run_build(ctx, "dev", roles=("QUARANTINE",), labels=False, workers=0)
    t1 = [t for t, r in roles.items() if r == "T1"]
    out = build_mod.run_build(ctx, "dev", roles=("T1",), labels=False, workers=0)
    assert out["built"] == len(t1) and out["failed"] == 0
    assert all(store.has(t, "native") and not store.has(t, "labels") for t in t1)
    assert all(fakes.CALLS["load_labels"][t] == 0 for t in sealed)
    # the worker refuses a sealed label task before the reader is asked, even when handed one directly
    build_mod._set_state({"local": ctx.local, "cfg": ctx.cfg, "sealed": None, "root": str(tmp_path / "corpus"),
                          "roles": dict(roles), "access_log": str(tmp_path / "corpus" / "access" / "log.jsonl")})
    try:
        result = build_mod.build_tile({"row": dict(freeze.manifest_by_id[t1[0]]), "role": "T1", "native": False,
                                       "labels": True})
    finally:
        build_mod._WORKER.clear()
    assert result["status"] == "error" and result["error"].startswith("SealedAccessError")
    assert fakes.CALLS["load_labels"][t1[0]] == 0 and not (tmp_path / "corpus" / "access").exists()


# ------------------------------------------------------------------ guard 3
TRUTH = [
    # (exposures, expected roles)
    (["sealed", "open", "sealed_if_independent", "read", "comparability", "xsensor"],
     ["T1", "T1", "T1", "QUARANTINE", "QUARANTINE", "QUARANTINE"]),
    (["sealed"], ["T1"]),
    (["sealed_if_independent", "open"], ["T1", "T1"]),
    (["sealed_if_independent", "open", "xsensor"], ["T1", "T1", "QUARANTINE"]),
    (["sealed_if_independent", "read"], ["QUARANTINE", "DEV"]),
    (["sealed_if_independent", "comparability", "open"], ["QUARANTINE", "COMPARE", "DEV"]),
    (["read", "open"], ["DEV", "DEV"]),
    (["read", "comparability", "xsensor"], ["DEV", "COMPARE", "XSENSOR"]),
    (["comparability"], ["COMPARE"]),
    (["xsensor"], ["XSENSOR"]),
    (["open"], ["DEV"]),
]


@pytest.mark.parametrize("exposures,expected", TRUTH)
def test_role_truth_table(exposures, expected):
    members = [(f"t{i}", e, False) for i, e in enumerate(exposures)]
    decided = cluster_roles(members)
    assert [decided[f"t{i}"][0] for i in range(len(exposures))] == expected


def test_role_truth_table_excluded_and_unknown():
    decided = cluster_roles([("a", "sealed", True), ("b", "read", False), ("c", "open", False)])
    assert decided == {"a": ("EXCLUDED", "bad metadata"), "b": ("QUARANTINE", "read member of a sealed cluster"),
                       "c": ("T1", "sealed cluster")}       # an excluded sealed row still seals its cluster
    decided = cluster_roles([("a", "sealed_if_independent", False), ("b", "read", True)])
    assert decided["a"][0] == "QUARANTINE"                    # an excluded read row still counts as read
    with pytest.raises(ValueError):
        cluster_roles([("a", "unheard", False)])


def test_roles_of_the_synthetic_world_follow_exposure_and_links(tmp_path, monkeypatch):
    ctx = _prepared(tmp_path, monkeypatch)
    freeze = ctx.freeze
    rows = freeze.manifest
    by_event = {}
    for row in rows:
        by_event.setdefault(row["event_id"], set()).add(freeze.roles[row["tile_id"]])
    expected = {
        "kurosiwo:205": {"T1"}, "impactmesh:EMSR205": {"T1"},          # TEST + name-only twin (emsr edge)
        "kurosiwo:277": {"T1"}, "kurosiwo:273": {"QUARANTINE"},        # registered link to a TEST event
        "kurosiwo:118": {"DEV"}, "impactmesh:EMSR118": {"DEV"},        # identity-gated open next to read
        "geoid:EMSR858": {"T1"}, "geoid:EMSR901": {"T1"},              # reserved, GEOID-X test part
        "geoid:EMSR857": {"DEV"}, "geoid:EMSR162": {"DEV"}, "geoid:EMSR900": {"DEV"},
        "sen1floods11:Bolivia": {"COMPARE"}, "sen1floods11:Spain": {"DEV", "COMPARE"},
        "gf_floodnet:China": {"XSENSOR"}, "c2sms:aaaa": {"DEV"},
    }
    for event, roles in expected.items():
        assert by_event[event] == roles, event
    split = freeze.split
    linked = [c for c, e in split["clusters"].items() if e["links"]]
    assert len(linked) == 1 and split["clusters"][linked[0]]["edges"].get("link") == 1
    exposure = {r["event_id"]: r["exposure"] for r in rows}
    assert exposure["impactmesh:EMSR205"] == "sealed" and exposure["impactmesh:EMSR118"] == "open"
    assert exposure["geoid:EMSR900"] == "open" and exposure["sen1floods11:Bolivia"] == "comparability"


# ------------------------------------------------------------------ guard 4
def _many_rows(n_events: int = 60, seed: int = 0) -> list[dict]:
    import numpy as np
    rng = np.random.default_rng(seed)
    datasets = ["kurosiwo", "impactmesh", "geoid", "c2sms"]
    places = [(10, 45), (100, 20), (-90, 35), (30, -10), (-60, -15), (140, -30)]
    rows = []
    for e in range(n_events):
        dataset = datasets[e % 4]
        lon, lat = places[e % len(places)]
        lon, lat = lon + rng.uniform(-8, 8), lat + rng.uniform(-4, 4)
        n = int(rng.integers(2, 9))
        exposure = "sealed" if e % 17 == 0 else "read"
        for k in range(n):
            x0, y0 = lon + 0.004 * k, lat
            rows.append({"tile_id": f"{dataset}/e{e:03d}_{k}", "dataset": dataset, "event_id": f"{dataset}:{e}",
                         "emsr": "", "aoi": "", "s1_products": "", "minlon": x0, "minlat": y0, "maxlon": x0 + 0.003,
                         "maxlat": y0 + 0.003, "post_date": f"2020-{1 + e % 12:02d}-01", "exposure": exposure,
                         "note": "", "part": "", "continent": __import__("obsflood.geo", fromlist=["x"]).continent_of(
                             lon, lat)})
    return rows


def _split(rows, salt="s1", k=4, fraction=0.2):
    clusters = cluster_rows(rows, {"distance_km": 10.0, "days": 30})
    roles, _ = assign_roles(rows, clusters)
    comp = dev_composition(rows, roles, clusters)
    fparams = {"cal_fraction": fraction, "cal_max_fraction": 2 * fraction, "salt": salt}
    folds = assign_folds(comp, k, salt)
    parts = {f: make_part([c for c, g in folds.items() if g == f], comp, comp, fparams, f"fold{f}") for f in range(k)}
    return clusters, roles, comp, folds, parts


def test_folds_are_cluster_disjoint_with_cal_inside_training(tmp_path):
    rows = _many_rows()
    clusters, roles, comp, folds, parts = _split(rows)
    assert set(folds) == set(comp) and set(folds.values()) == {0, 1, 2, 3}
    for f, part in parts.items():
        test, cal, train = set(part["test"]), set(part["cal"]), set(part["train"])
        assert not test & cal and not test & train and not cal & train
        assert test | cal | train == set(comp)
        assert all(folds[c] != f for c in cal)                     # CAL inside the training clusters
        assert cal, f"fold {f} has no CAL"
        # every dataset of the training pool reaches its CAL share
        pool = Counter()
        have = Counter()
        for c in cal | train:
            pool.update(comp[c]["datasets"])
        for c in cal:
            have.update(comp[c]["datasets"])
        assert all(have[d] >= 0.2 * pool[d] for d in pool)
    # tile level: a cluster's tiles all sit in one fold, no tile in two folds' tests
    seen = {}
    for row in rows:
        if roles[row["tile_id"]] == "DEV":
            seen.setdefault(clusters.of[row["tile_id"]], set()).add(folds[clusters.of[row["tile_id"]]])
    assert all(len(v) == 1 for v in seen.values())
    # deterministic under the salt; another salt draws another split
    assert _split(rows)[3] == folds and _split(rows)[4] == parts
    assert _split(rows, salt="s2")[3] != folds


def test_lodo_and_pilot_caps_in_the_split_record(tmp_path, monkeypatch):
    ctx = _prepared(tmp_path, monkeypatch)
    freeze = ctx.freeze
    split = freeze.split
    dataset_of_cluster = {c: set(e["datasets"]) for c, e in split["clusters"].items()}
    dev_clusters = {c for c, e in split["clusters"].items() if e["roles"].get("DEV")}
    for dataset, part in split["lodo"].items():
        assert part["test"] and all(dataset in dataset_of_cluster[c] for c in part["test"])
        assert not any(dataset in dataset_of_cluster[c] and split["clusters"][c]["roles"].get("DEV")
                       for c in part["train"] + part["cal"])
        assert set(part["test"]) | set(part["cal"]) | set(part["train"]) == dev_clusters
        partition = freeze.partition(f"lodo-{dataset}")
        assert partition["test"] and all(t.startswith(dataset + "/") for t in partition["test"])
    assert set(split["lodo"]) == {"kurosiwo", "impactmesh", "geoid"}
    # pilot caps: per event <= 2, per dataset <= max_tiles, DEV (or sen1 COMPARE) only, prerequisites respected
    rows = {r["tile_id"]: r for r in freeze.manifest}
    pilot = freeze.pilot
    per_event = Counter(rows[t]["event_id"] for t in pilot if freeze.roles[t] == "DEV")
    assert per_event and max(per_event.values()) <= 2
    per_dataset = Counter(rows[t]["dataset"] for t in pilot if freeze.roles[t] == "DEV")
    caps = {"kurosiwo": 5, "impactmesh": 4, "geoid": 4, "c2sms": 2, "sen1floods11": 2}
    assert all(per_dataset[d] <= caps.get(d, 0) for d in per_dataset)
    assert {freeze.roles[t] for t in pilot} <= {"DEV", "COMPARE"}
    compare = {t for t, r in freeze.roles.items() if r == "COMPARE" and t.startswith("sen1floods11/")}
    assert compare and compare <= pilot
    assert not any(rows[t]["event_id"] == "geoid:EMSR900" for t in pilot)    # labels not on disk
    assert not any(rows[t]["dataset"] == "gf_floodnet" for t in pilot)
    # the pilot rule is reproducible from the frozen manifest
    again, _ = pilot_scope(freeze.manifest, freeze.roles, ctx.cfg)
    assert again == pilot
    record = read_json(tmp_path / "corpus" / "manifest" / "split.json")
    assert record["pilot"]["rule"]["folds_checked"].keys() == {"0", "1"}
    split_rows = read_csv(tmp_path / "corpus" / "manifest" / "split.csv")
    assert all(int(r["fold"]) == -1 for r in split_rows if r["role"] != "DEV")
