"""Stage `preflight` (check C0; docs/dev/R14_SPEC.md section 4) on a hand-built world: the counts follow the fixture,
no guard check and no guarded layer is asked for, no fabricated identifier reaches the outputs or the log, the
arithmetic of the burned-area lists, and the parts that are not available."""
from __future__ import annotations

import contextlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import scope_fixtures as SF
from helpers import freeze_from, manifest_row
from obsflood import store as store_mod
from obsflood.chips import format as fmt
from obsflood.config import load_config
from obsflood.io import read_csv, save_npz, write_json
from obsflood.measure import seal as S
from obsflood.r12 import preflight as PF
from obsflood.r12.core import R12
from obsflood.store import LabelGuard, TileStore

# one more development tile: a Kuro Siwo tile outside the pilot in the cluster of a sealed GEOID tile
TILES = {**SF.TILES, "kurosiwo/k55_0": ("kurosiwo:55", "EMSR55", "clu_echo", "DEV", 0, False, "sar_expert")}
RECORD = sorted(SF.CLUSTER_RULE)                       # two impactmesh tiles of one cluster, one geoid tile
TILE_A, TILE_B, TILE_G = "impactmesh/EMSR13_0", "impactmesh/EMSR13_1", "geoid/EMSR23-a_0"
FIRE = {"train": ["EMSR700_1_32TQM_x0_y0", "EMSR700_1_32TQM_x1_y0", "EMSR701_2_32TQM_x0_y0"],
        "val": ["EMSR702_1_33TUG_x0_y0"],
        "test": ["EMSR700_1_32TQM_x2_y0", "EMSR810_1_31TCJ_x0_y0", "EMSR810_1_31TCJ_x1_y0", "EMSR810_2_31TCJ_x0_y1",
                 "EMSR811_1_30TXK_x0_y0"],
        "test_holdout": ["EMSR810_1_31TCJ_x0_y0", "EMSR810_1_31TCJ_x1_y0", "EMSR810_2_31TCJ_x0_y1",
                         "EMSR811_1_30TXK_x0_y0"]}


def fabricated_ids() -> set:
    ids = set()
    for tile, v in TILES.items():
        ids |= {tile, tile.split("/", 1)[1], v[0], v[2]}
        if v[1]:
            ids.add(v[1])
    ids |= {"EMSR810", "EMSR811", "EMSR700", "EMSR701", "EMSR702"} | {p for ps in FIRE.values() for p in ps}
    return {i for i in ids if len(i) >= 4}


def grid(x0: float, size: int) -> dict:
    return {"crs": "EPSG:32632", "transform": [10.0, 0.0, x0, 0.0, -10.0, 5000000.0], "width": size, "height": size}


def build_corpus(root: Path, cfg, *, record: bool = True):
    corpus = root / "corpus"
    rows, roles, clusters, folds, pilot = [], {}, {}, {}, set()
    for tile, (event, emsr, cluster, role, fold, in_pilot, source) in TILES.items():
        rows.append(manifest_row(tile, event=event, emsr=emsr, label_source=source,
                                 exposure="sealed" if role == "T1" else "read"))
        roles[tile], clusters[tile], folds[tile] = role, cluster, fold
        if in_pilot:
            pilot.add(tile)
    dev = sorted({clusters[t] for t in TILES if roles[t] == "DEV"})
    split = {"params": {}, "lodo": {}, "loro": {},
             "folds": {str(k): {"test": sorted(test), "cal": [], "train": sorted(set(dev) - set(test))}
                       for k, test in SF.FOLD_TEST.items()}}
    freeze = freeze_from(corpus, rows, roles, clusters=clusters, folds=folds, pilot=pilot, split_json=split)
    if record:
        rec = S.scope_record(freeze, RECORD, {"unit": "cluster", "folds": [0], "datasets": ["geoid", "impactmesh"]})
        write_json(corpus / "access" / "measurement_seal.json", rec)
    store = TileStore(corpus, guard=LabelGuard.from_freeze(corpus, freeze, cfg=cfg))
    post = np.zeros((2, 4, 4), np.float16)
    # tile A: every layer, 600 px (four windows of 256); tile B: unified only, 64 px; the geoid tile: unified without
    # a pre image and without the offset, 300 px, and a labels file that must never be opened
    save_npz(store.tile_dir(TILE_A) / "unified.npz", {"post": post, "pre": post},
             meta={"grid": grid(500000.0, 600), "post_offset_days": 1.0})
    save_npz(store.tile_dir(TILE_B) / "unified.npz", {"post": post, "pre": post},
             meta={"grid": grid(520000.0, 64), "post_offset_days": 0.0})
    save_npz(store.tile_dir(TILE_G) / "unified.npz", {"post": post}, meta={"grid": grid(600000.0, 300)})
    for tile, layers in ((TILE_A, ("native", "terrain", "landcover", "derived")), (TILE_G, ("native", "labels"))):
        for layer in layers:
            (store.tile_dir(tile) / f"{layer}.npz").write_bytes(b"not an archive: the preflight must not open it")
    (corpus / "access").mkdir(parents=True, exist_ok=True)           # the access log: three lines, one not JSON
    (corpus / "access" / "label_reads.jsonl").write_text(
        json.dumps({"tile": TILE_A, "layer": "cemsref", "purpose": "x"}) + "\n"
        + json.dumps({"tile": "kurosiwo/k31_0", "layer": "labels", "purpose": "x"}) + "\nnot json\n", encoding="utf-8")
    return store, freeze


def build_chips(chips: Path) -> None:
    arrays = {"sar": np.zeros((2, 8, 8), np.float16), "valid": np.ones((8, 8), np.uint8)}
    w = fmt.open_writer(chips, "corpus_dev", "corpus", {})
    for chip, dataset, event, cluster, x0, when in (
            ("kurosiwo__k55_0__r0c0", "kurosiwo", "kurosiwo:55", "clu_echo", 700000.0, "2021-05-01"),   # far away
            ("kurosiwo__k31_0__r0c0", "kurosiwo", "kurosiwo:31", "clu_golf", 500000.0, "2021-05-10"),   # on tile A
            ("kurosiwo__k30_0__r0c0", "kurosiwo", "kurosiwo:30", "clu_hotel", 600000.0, "2021-05-03"),  # on the geoid tile
            ("c2sms__c1_0__r0c0", "c2sms", "c2sms:c1", "clu_india", 520000.0, "")):                     # on tile B, undated
        w.add(arrays, {"dataset": dataset, "chip_id": chip, "event": event, "cluster": cluster, "split": "train",
                       "sar_channels": ["post_vv", "post_vh"], "post_time": when, "grid": grid(x0, 256)})
    w.close()
    w = fmt.open_writer(chips, "fire_s1", "impactmesh_fire",
                        {"settings": {}, "splits": ["train", "val"], "dataset": "impactmesh_fire"})
    for i, event in enumerate(("impactmesh_fire:EMSR700", "impactmesh_fire:EMSR701")):
        w.add(arrays, {"dataset": "impactmesh_fire", "chip_id": f"impactmesh_fire__f{i}", "event": event,
                       "cluster": event, "split": "train", "sar_channels": ["post_vv", "post_vh"]})
    w.close()


def build_fire(root: Path, lists=FIRE) -> Path:
    (root / "split").mkdir(parents=True)
    for name, ids in lists.items():
        (root / "split" / f"impactmesh_fire_{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    (root / "test").mkdir()
    (root / "test" / "S1RTC.tar").write_bytes(b"12345")              # the MASK archive is absent
    return root


def build_run(tmp_path: Path, *, record: bool = True, fire: bool = True) -> R12:
    cfg = load_config("configs/r12.yaml", list(SF.SEAL))
    extra = {"chips_root": str(tmp_path / "chips")}
    if fire:
        extra["impactmesh_fire"] = str(build_fire(tmp_path / "fire"))
    r = R12(cfg=cfg, runs_root=tmp_path / "runs", profile="full", synthetic=False,
            local=SimpleNamespace(extra=extra, cache_root=tmp_path / "cache"))
    r.__dict__["corpus"] = build_corpus(tmp_path, cfg, record=record)
    build_chips(tmp_path / "chips")
    write_json(r.stage_dir("groups") / "groups.json",
               {"groups": {c: c for c in ("clu_echo", "clu_golf", "clu_hotel", "clu_india")}})
    base = r.stage_dir("base")
    write_json(base / "design.json", {"k": 3, "arch": "unet_r18", "events": {
        "kurosiwo:55": {"group": "clu_echo", "fold": 1}, "kurosiwo:31": {"group": "clu_golf", "fold": 2},
        "kurosiwo:30": {"group": "clu_hotel", "fold": 0}, "a reference": {"group": "ref", "fold": -1}}})
    for f in (0, 1):                                                 # the model of fold 2 is missing
        (base / "models" / f"hold_{f}").mkdir(parents=True)
        (base / "models" / f"hold_{f}" / "model.pt").write_bytes(b"x")
    write_json(r.stage_dir("calib") / "folds.json", {"k": 3, "folds": {
        "0": {"cuts": {"geoid": 0.5, "kurosiwo": 0.0}, "cut_global": 0.0},
        "1": {"cuts": {"geoid": 0.0}, "cut_global": 0.0}, "2": {"cuts": {}, "cut_global": 0.0}}})
    return r


class Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(record.getMessage())


@contextlib.contextmanager
def watched(monkeypatch):
    """Record every guard check and every layer read; refuse any session."""
    calls = {"check": [], "read": []}
    real_read = TileStore.read
    monkeypatch.setattr(LabelGuard, "check", lambda self, tile, purpose="read": calls["check"].append(("labels", tile)))
    monkeypatch.setattr(LabelGuard, "check_measure",
                        lambda self, tile, layer, purpose="read": calls["check"].append((layer, tile)))

    def read(self, tile, layer, keys=None, *, purpose="read"):
        calls["read"].append((layer, None if keys is None else tuple(keys)))
        return real_read(self, tile, layer, keys, purpose=purpose)
    monkeypatch.setattr(TileStore, "read", read)

    def refuse(*a, **k):
        raise AssertionError("the preflight must not build or open a session")
    monkeypatch.setattr(S.MeasurementSession, "__init__", refuse)
    monkeypatch.setattr(store_mod, "measurement_session", refuse)
    handler = Capture()
    logger = logging.getLogger("obsflood")
    logger.addHandler(handler)
    try:
        yield calls, handler
    finally:
        logger.removeHandler(handler)


def count(rows, part, item, group=None):
    hit = [x for x in rows if x["part"] == part and x["item"] == item and (group is None or x["group"] == group)]
    assert len(hit) == 1, (part, item, group, [x["group"] for x in hit])
    return hit[0]["count"]


@pytest.mark.parametrize("with_filter", [True, False])
def test_counts_follow_the_fixture_and_nothing_guarded_is_asked_for(tmp_path, monkeypatch, caplog, with_filter):
    r = build_run(tmp_path)
    out = r.stage_dir("preflight")
    out.mkdir(parents=True)
    if not with_filter:                                # the outputs hold no identifier even without the log filter
        @contextlib.contextmanager
        def plain(ids=(), codes=()):
            yield S.Redactor()
        monkeypatch.setattr(S, "redacted", plain)
    with watched(monkeypatch) as (calls, handler), caplog.at_level(logging.DEBUG):
        res = PF.run(r, out)
    rows = res["inventory"]
    assert res["checks"] == {"C0": {"verdict": "reported", "why": res["why"]}} and res["verdict"] == "reported"
    assert all(res["parts"][p] == "reported" for p in PF.PARTS), res["parts"]
    assert [tuple(x) for x in read_csv(out / "inventory.csv")][0] == PF.COLUMNS
    assert len(read_csv(out / "inventory.csv")) == len(rows)

    # nothing guarded: no guard check at all, only metadata reads of the unified layer
    assert calls["check"] == []
    assert calls["read"] and set(calls["read"]) == {("unified", ())}

    # the seal
    assert count(rows, "seal", "tiles of the scope record", "impactmesh") == 2
    assert count(rows, "seal", "tiles of the scope record", "geoid") == 1
    assert count(rows, "seal", "tiles of the scope record", "all datasets") == 3
    assert count(rows, "seal", "dataset-events", "all datasets") == 2
    assert count(rows, "seal", "dependency clusters", "all datasets") == 2
    assert count(rows, "seal", "record: unit", "cluster") == 1
    assert count(rows, "seal", "record of the current freeze") == 1
    assert count(rows, "seal", "record tiles by frozen role", "DEV") == 3
    assert count(rows, "seal", "record has an exclusion rule") == 0
    assert count(rows, "seal", "record freezes the raw label identities") == 0
    assert count(rows, "seal", "protected tiles outside the record (refused always; the guard's own count)") == \
        len(SF.EVENT_RULE | SF.CLUSTER_RULE) - 3

    # layers and the chip estimate (600 px: four windows; 64 px and 300 px: one each)
    assert count(rows, "layers", "tiles with the layer unified", "impactmesh") == 2
    assert count(rows, "layers", "tiles with the layer native", "impactmesh") == 1
    assert count(rows, "layers", "tiles with the layer terrain", "geoid") == 0
    assert count(rows, "layers", "tiles with native and unified", "geoid") == 1
    assert count(rows, "layers", "unified with a pre image", "impactmesh") == 2
    assert count(rows, "layers", "unified with a pre image", "geoid") == 0
    assert count(rows, "layers", "unified with post_offset_days", "geoid") == 0
    label_item = "tiles with a labels layer on disk (existence only; never opened)"
    assert count(rows, "layers", label_item, "geoid") == 1 and count(rows, "layers", label_item, "all datasets") == 1
    assert count(rows, "layers", "chip estimate: chips of all sealed tiles") == 6
    assert count(rows, "layers", "chip estimate: events with a chip") == 2

    # links: by cluster the geoid cluster is tied to fold 1; by place tile A meets a chip of fold 2, tile B an
    # undated chip of a group outside the design, the geoid tile a chip of fold 0
    assert count(rows, "links", "sealed clusters that also have development chips", "corpus_dev") == 1
    assert count(rows, "links", "sealed tiles in those clusters", "corpus_dev") == 1
    assert count(rows, "links", "sealed events that also have development chips", "corpus_dev") == 0
    note = "min_overlap 0.1, link_days 30"
    assert count(rows, "links", "sealed tiles overlapping a development chip within link_days", note) == 2
    assert count(rows, "links", "sealed tiles overlapping a development chip, no date on a side (counted as linked)",
                 note) == 1
    expected = {"by cluster": (1, 1, 0, 0), "by place": (0, 2, 0, 0), "either route": (0, 1, 1, 0)}
    for route, numbers in expected.items():
        got = tuple(count(rows, "links", f"sealed clusters, {route}: {what}", "flood") for what in PF.OUTCOMES)
        assert got == numbers, (route, got)
    assert count(rows, "links", "sealed clusters tied to fold 2 alone", "flood") == 1
    assert count(rows, "links", "their dataset-events, fold 2", "flood") == 1
    assert count(rows, "links", "sealed clusters linked to several groups", "flood") == 2
    assert count(rows, "links", "fold assignment", "flood_s1: no design.json") == PF.NOT_COUNTED

    # the earlier read and the access log
    assert count(rows, "read", "marker READ_STARTED of an earlier registered read") == 0
    assert count(rows, "read", "access log: lines") == 3 and count(rows, "read", "access log: lines that are not JSON") == 1
    assert count(rows, "read", "access log: lines for the record's tiles") == 1
    assert count(rows, "read", "access log: of those, the labels layer") == 0

    # label sources and cuts
    assert count(rows, "sources", "sealed tiles by manifest label_source", "impactmesh: cems_mixed") == 2
    assert count(rows, "sources", "folds that name the sealed dataset as a source", "flood: geoid") == 2
    assert count(rows, "sources", "folds with a cut of its own for it (differs from the global cut)", "flood: geoid") == 1
    assert count(rows, "sources", "folds that name the sealed dataset as a source", "flood: impactmesh") == 0

    # burned area
    assert count(rows, "fire", "patches listed", "test") == 5 and count(rows, "fire", "activations listed", "test") == 3
    assert count(rows, "fire", "test activations in neither train nor val (unseen)") == 2
    assert count(rows, "fire", "their patches") == 4
    assert count(rows, "fire", "unseen activations equal the activations of the hold-out list") == 1
    assert count(rows, "fire", "archive of the test part on disk", "test/S1RTC.tar") == 1
    assert count(rows, "fire", "its size (bytes; not opened)", "test/S1RTC.tar") == 5
    assert count(rows, "fire", "archive of the test part on disk", "test/MASK.tar") == 0
    assert count(rows, "fire", "development chip set built from the test part", "fire_s1: parts train val") == 0
    assert count(rows, "fire", "unseen activations among its events (must be 0)", "fire_s1") == 0
    assert count(rows, "fire", "ledger records of the test part") == 0

    # models: two of three outer models of the primary flood scope
    assert count(rows, "models", "outer fold models on disk", "flood") == 2
    assert count(rows, "models", "architecture recorded in the design", "flood: unet_r18") == 1
    assert count(rows, "models", "design.json on disk", "fire") == 0
    assert res["why"].startswith("floods: 3 sealed tiles, 2 dataset-events, 2 clusters")
    assert count(rows, "confirmation", "floods: clusters several folds", "primary scope") == 1
    assert len(res["open_decisions"]) == len(PF.DECISIONS) >= 3

    # no fabricated identifier anywhere: the files, the result, the log
    text = "\n".join([(out / "inventory.csv").read_text(encoding="utf-8"), json.dumps(res), caplog.text,
                      "\n".join(handler.lines)])
    assert "preflight: seal" in text and "open decision" in text
    leaked = sorted(i for i in fabricated_ids() if i in text)
    assert not leaked, leaked
    assert not (r.ledger.exists() or (tmp_path / "corpus" / "access" / "measurement_read").exists())


def test_fire_arithmetic_on_fabricated_lists():
    f = PF.fire_arithmetic(FIRE)
    assert {e.split(":")[1] for e in f["unseen"]} == {"EMSR810", "EMSR811"}
    assert len(f["patches"]) == 4 and sorted(f["per_event"].values()) == [1, 3]
    assert f["unseen"] == f["holdout_events"] and set(f["patches"]) == f["holdout_patches"]
    other = {**FIRE, "val": FIRE["val"] + ["EMSR811_1_30TXK_x5_y5"]}          # one activation now seen in val
    g = PF.fire_arithmetic(other)
    assert {e.split(":")[1] for e in g["unseen"]} == {"EMSR810"} and len(g["patches"]) == 3
    assert g["unseen"] != g["holdout_events"] and len(g["holdout_events"] - g["unseen"]) == 1


def test_a_differing_hold_out_list_is_counted_not_named(tmp_path, monkeypatch):
    r = build_run(tmp_path, fire=False)
    lists = {**FIRE, "val": FIRE["val"] + ["EMSR811_1_30TXK_x5_y5"]}
    r.local.extra["impactmesh_fire"] = str(build_fire(tmp_path / "fire", lists))
    out = tmp_path / "out"
    out.mkdir()
    with watched(monkeypatch) as (calls, handler):
        res = PF.run(r, out)
    rows = res["inventory"]
    assert count(rows, "fire", "unseen activations equal the activations of the hold-out list") == 0
    assert count(rows, "fire", "hold-out activations that are not unseen") == 1
    assert "differs" in res["why"] and "EMSR8" not in json.dumps(res) + "\n".join(handler.lines)


def test_guarded_layers_are_refused_by_name_and_unknown_settings_raise(tmp_path, monkeypatch):
    r = build_run(tmp_path, fire=False)
    store, _ = r.corpus
    for layer in ("labels", "cems", "cems_eo", "cemsref"):
        with pytest.raises(ValueError):
            PF.layer_exists(store, TILE_G, layer)
    assert PF.layer_exists(store, TILE_G, "native") and not PF.layer_exists(store, TILE_B, "native")
    out = tmp_path / "out"
    out.mkdir()
    r.cfg["r12"]["preflight"] = {"layers": ["unified", "labels"]}
    with watched(monkeypatch) as (calls, _):
        res = PF.run(r, out)
    assert res["parts"]["layers"] == "not available: the part failed (ValueError)" and calls["check"] == []
    assert res["parts"]["seal"] == "reported" and res["parts"]["fire"].startswith("not available: paths.obsflood")
    r.cfg["r12"]["preflight"] = {"no_such_key": 1}
    with pytest.raises(ValueError):
        PF.run(r, out)


def test_parts_are_not_available_without_a_record_a_corpus_or_a_download(tmp_path, monkeypatch):
    r = build_run(tmp_path, record=False)
    out = tmp_path / "out"
    out.mkdir()
    with watched(monkeypatch) as (calls, _):
        res = PF.run(r, out)
    assert res["parts"]["seal"].startswith("not available: no scope record")
    assert all(res["parts"][p].startswith("not available") for p in ("layers", "links", "read", "sources"))
    assert res["parts"]["fire"] == "reported" and res["parts"]["models"] == "reported" and calls == {"check": [], "read": []}
    assert count(res["inventory"], "confirmation", "floods") == PF.NOT_AVAILABLE

    syn = R12.build(load_config("configs/r12.yaml", []), profile="full", synthetic=True, runs_root=tmp_path / "syn")
    # a machine whose paths name the real download (the server): a synthetic run must still not read it
    monkeypatch.setattr(syn, "path", lambda key: tmp_path if key == "impactmesh_fire" else None)
    out = tmp_path / "out_syn"
    out.mkdir()
    res = PF.run(syn, out)
    assert res["verdict"] == "indicative_reported" and res["checks"]["C0"]["verdict"] == "indicative_reported"
    assert res["parts"]["seal"] == "not available: synthetic mode has no sealed corpus"
    assert res["parts"]["fire"].startswith("not available: synthetic mode") and res["parts"]["models"] == "reported"
    assert (out / "inventory.csv").is_file() and "nothing protected was read" in res["why"]
