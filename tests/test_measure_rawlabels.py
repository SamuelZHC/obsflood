"""Production source admission on synthetic raw archives, including an unsupported third dataset."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from helpers import freeze_from
from readers_fixtures import (IM_DEV_TIMES, geoid_cfg, local_paths, make_geoid_heldout,
                              make_im_hf, make_kuro_archive)
from obsflood.corpus.build import labels_layer, native_layer
from obsflood.corpus.readers import GeoidReader, ImpactMeshReader, KuroSiwoReader, SealedCodes
from obsflood.measure import rawlabels, seal
from obsflood.store import LabelGuard, SealedAccessError, TileStore


@pytest.fixture
def raw_pilot(tmp_path, monkeypatch):
    """Real raster/tar reader paths; only reader construction is injected to use temporary raw roots."""
    cfg = geoid_cfg(geoid_main=False)
    cfg["measure"] = {"seal": {"datasets": ["geoid", "impactmesh"], "label_source": "readers"}}
    table = make_kuro_archive(tmp_path / "kuro")
    geoid = make_geoid_heldout(tmp_path / "geoid", codes=("EMSR857",), sealed=())
    pid = "EMSR700_1_33TWL_x500005_y4800005"
    im = make_im_hf(tmp_path / "im", {"train": [pid], "val": [], "test": [], "holdout": []},
                    {"EMSR700": IM_DEV_TIMES})
    local = local_paths(tmp_path, {"kurosiwo": tmp_path / "raw.tortilla", "geoid_flood": geoid,
                                   "impactmesh_hf": im})
    readers = {"kurosiwo": KuroSiwoReader(local, cfg, SealedCodes.defaults(), table=table),
               "geoid": GeoidReader(local, cfg, SealedCodes.defaults()),
               "impactmesh": ImpactMeshReader(local, cfg, SealedCodes.defaults())}
    rows = [next(iter(reader.discover())) for reader in readers.values()]
    tiles = {row["dataset"]: row["tile_id"] for row in rows}
    freeze = freeze_from(local.corpus_root, rows, {row["tile_id"]: "DEV" for row in rows},
                         pilot=set(tiles.values()))
    store = TileStore(local.corpus_root, guard=LabelGuard.from_freeze(local.corpus_root, freeze))
    for row in rows:
        if row["dataset"] == "kurosiwo":
            continue
        reader = readers[row["dataset"]]
        native = reader.load_inputs(row)
        arrays, meta = native_layer(native, native.grid, row)
        store.write(row["tile_id"], "native", arrays, meta)
        labels = reader.load_labels(row, store.guard)
        arrays, meta = labels_layer(labels, native.grid, native.grid)
        store.write(row["tile_id"], "labels", arrays, meta)
    context = SimpleNamespace(cfg=cfg, freeze=freeze, local=local, corpus_root=local.corpus_root)
    monkeypatch.setattr(rawlabels.ReaderSources, "reader", lambda self, dataset: readers[dataset])
    return context, readers, tiles, store, table


def test_production_rehearsal_checks_confirmation_readers_without_claiming_kuro(raw_pilot):
    ctx, _, tiles, store, table = raw_pilot
    before = {t: store.path(t, "labels").read_bytes() for d, t in tiles.items() if d != "kurosiwo"}
    reads_before = list(table.reads)
    report = seal.pilot_raw_reader_check(ctx, list(tiles.values()))
    assert report["status"] == "passed" and report["checked"] == report["tiles"] == 2
    assert report["input_tiles"] == 3 and report["outside_scope_tiles"] == 1
    assert report["by_dataset"]["kurosiwo"]["status"] == "not_applicable"
    assert report["by_dataset"]["kurosiwo"]["checked"] == 0
    assert all(report["by_dataset"][d]["status"] == "passed" for d in ("geoid", "impactmesh"))
    assert table.reads == reads_before
    assert {t: store.path(t, "labels").read_bytes() for t in before} == before


def test_requested_unsupported_reader_fails_and_preserves_supported_results(raw_pilot):
    ctx, _, tiles, _, _ = raw_pilot
    ctx.cfg["measure"]["seal"]["datasets"].append("kurosiwo")
    report = seal.pilot_raw_reader_check(ctx, list(tiles.values()))
    assert report["status"] == "failed" and report["checked"] == 2
    assert report["errors"] == {"UnsupportedLabelSourceError": 1}
    assert report["by_dataset"]["kurosiwo"]["status"] == "failed"
    assert all(report["by_dataset"][d]["status"] == "passed" for d in ("geoid", "impactmesh"))
    sources = rawlabels.ReaderSources(ctx)
    with pytest.raises(rawlabels.UnsupportedLabelSourceError) as caught:
        sources.identity(tiles["kurosiwo"])
    assert tiles["kurosiwo"] not in str(caught.value)


def test_required_dataset_without_any_pilot_sample_cannot_pass(raw_pilot):
    ctx, _, tiles, _, _ = raw_pilot
    report = seal.pilot_raw_reader_check(ctx, [tiles["geoid"], tiles["kurosiwo"]])
    assert report["status"] == "not_assessed" and report["checked"] == 1
    assert report["by_dataset"]["impactmesh"]["status"] == "not_assessed"
    assert report["by_dataset"]["impactmesh"]["tiles"] == 0


def test_reader_error_is_not_missing_and_does_not_erase_other_dataset(raw_pilot, monkeypatch):
    ctx, readers, tiles, _, _ = raw_pilot
    def broken(_row):
        raise RuntimeError("raw reader internal error")
    monkeypatch.setattr(readers["impactmesh"], "raw_label_source", broken)
    report = seal.pilot_raw_reader_check(ctx, list(tiles.values()))
    assert report["status"] == "failed" and report["checked"] == 1 and report["missing"] == 0
    assert report["errors"] == {"RuntimeError": 1}
    assert report["by_dataset"]["geoid"]["status"] == "passed"


def test_nonpilot_and_guard_denial_are_still_hard_refusals(raw_pilot, monkeypatch):
    ctx, readers, tiles, _, _ = raw_pilot
    with pytest.raises(SealedAccessError, match="restricted to the exposed pilot"):
        seal.pilot_raw_reader_check(ctx, [*tiles.values(), "geoid/not-pilot"])
    def denied(_row, _guard):
        raise SealedAccessError("guard refused")
    monkeypatch.setattr(readers["geoid"], "load_labels", denied)
    with pytest.raises(SealedAccessError, match="guard refused"):
        seal.pilot_raw_reader_check(ctx, list(tiles.values()))


def test_changed_stored_label_is_a_mismatch(raw_pilot):
    ctx, _, tiles, store, _ = raw_pilot
    tile = tiles["geoid"]
    saved = store.read(tile, "labels")
    meta = saved.pop("meta")
    saved["label"] = saved["label"].copy()
    saved["label"][0, 0] = 0 if saved["label"][0, 0] != 0 else 1
    store.write(tile, "labels", saved, meta)
    report = seal.pilot_raw_reader_check(ctx, list(tiles.values()))
    assert report["status"] == "failed" and report["mismatched"] == 1
    assert report["by_dataset"]["geoid"]["status"] == "failed"
    assert report["by_dataset"]["impactmesh"]["status"] == "passed"


def test_empty_decoded_arrays_cannot_vacuously_pass(raw_pilot, monkeypatch):
    ctx, _, tiles, _, _ = raw_pilot
    original = rawlabels.ReaderSources.decode
    def empty_one(self, tile, store):
        arrays, meta = original(self, tile, store)
        return ({}, meta) if tile == tiles["geoid"] else (arrays, meta)
    monkeypatch.setattr(rawlabels.ReaderSources, "decode", empty_one)
    report = seal.pilot_raw_reader_check(ctx, list(tiles.values()))
    assert report["status"] == "failed" and report["mismatched"] == 1
    assert report["by_dataset"]["geoid"]["status"] == "failed"
    assert report["by_dataset"]["impactmesh"]["status"] == "passed"
