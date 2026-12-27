"""Production source admission on synthetic raw archives, including an unsupported third dataset."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from helpers import freeze_from
from readers_fixtures import (IM_DEV_TIMES, geoid_cfg, local_paths, make_geoid_heldout,
                              make_im_hf, make_kuro_archive)
from obsflood.corpus.build import labels_layer, native_layer
from obsflood.corpus.readers import GeoidReader, ImpactMeshReader, KuroSiwoReader, SealedCodes
from obsflood.measure import common, rawlabels, seal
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


def test_pilot_readers_decode_expected_layers_without_touching_other_datasets(raw_pilot):
    ctx, _, tiles, store, table = raw_pilot
    pilot = common.pilot_tiles(ctx.freeze, ctx.cfg["measure"]["seal"]["datasets"])
    assert set(pilot) == {tiles["geoid"], tiles["impactmesh"]}
    before = {t: store.path(t, "labels").read_bytes() for t in pilot}
    reads_before = list(table.reads)
    sources = rawlabels.make(ctx)
    found, missing, failures = sources.identities(pilot)
    assert set(found) == set(pilot) and not missing and not failures
    summary = rawlabels.summary(sources.kind, found)
    assert summary["tiles"] == 2 and summary["bytes"] > 0
    assert set(summary["by_dataset"]) == {"geoid", "impactmesh"}
    for tile in pilot:
        arrays, meta = sources.decode(tile, store)
        saved = store.read(tile, "labels")
        saved_meta = saved.pop("meta")
        assert meta["label_source"] == saved_meta["label_source"]
        assert arrays.keys() == saved.keys() and arrays["label"].size > 0
        for key, array in arrays.items():
            np.testing.assert_array_equal(array, saved[key])
    assert table.reads == reads_before
    assert {t: store.path(t, "labels").read_bytes() for t in pilot} == before


def test_requested_unsupported_reader_fails_and_preserves_supported_results(raw_pilot):
    ctx, _, tiles, _, _ = raw_pilot
    sources = rawlabels.make(ctx)
    found, missing, failures = sources.identities(tiles.values())
    assert set(found) == {tiles["geoid"], tiles["impactmesh"]}
    assert missing == {tiles["kurosiwo"]}
    assert failures == {"UnsupportedLabelSourceError": 1}
    with pytest.raises(rawlabels.UnsupportedLabelSourceError) as caught:
        sources.identity(tiles["kurosiwo"])
    assert tiles["kurosiwo"] not in str(caught.value)


def test_missing_raw_source_is_excluded_even_when_a_cached_label_exists(raw_pilot, monkeypatch):
    ctx, readers, tiles, store, _ = raw_pilot
    monkeypatch.setattr(readers["impactmesh"], "raw_label_source", lambda row: None)
    pilot = common.pilot_tiles(ctx.freeze, ctx.cfg["measure"]["seal"]["datasets"])
    assert store.has(tiles["impactmesh"], "labels")
    found, missing, failures = rawlabels.make(ctx).identities(pilot)
    assert set(found) == {tiles["geoid"]} and missing == {tiles["impactmesh"]} and not failures
    kept, excluded = seal.without_inputs(ctx, pilot, layers=["native"], label_source=True)
    assert kept == [tiles["geoid"]]
    assert excluded["tiles"] == excluded["by_dataset"]["impactmesh"] == excluded["by_reason"][seal.NO_SOURCE] == 1


def test_reader_error_is_recorded_separately_from_missing_files(raw_pilot, monkeypatch):
    ctx, readers, tiles, _, _ = raw_pilot

    def broken(_row):
        raise RuntimeError("raw reader internal error")

    monkeypatch.setattr(readers["impactmesh"], "raw_label_source", broken)
    pilot = common.pilot_tiles(ctx.freeze, ctx.cfg["measure"]["seal"]["datasets"])
    found, missing, failures = rawlabels.make(ctx).identities(pilot)
    assert set(found) == {tiles["geoid"]} and missing == {tiles["impactmesh"]}
    assert failures == {"RuntimeError": 1}


def test_unlisted_or_protected_tiles_cannot_be_decoded(raw_pilot, monkeypatch):
    ctx, readers, tiles, store, _ = raw_pilot
    sources = rawlabels.make(ctx)
    with pytest.raises(rawlabels.LabelSourceError, match="frozen manifest"):
        sources.decode("geoid/unknown", store)
    tile = tiles["geoid"]
    guard = LabelGuard(ctx.freeze.roles, measure_protected={tile})
    protected = TileStore(ctx.corpus_root, guard=guard)
    monkeypatch.setattr(readers["geoid"], "_decode_labels", lambda row: pytest.fail("opened a protected label"))
    with pytest.raises(SealedAccessError):
        sources.decode(tile, protected)


def test_raw_decode_does_not_reuse_a_changed_stored_label(raw_pilot):
    ctx, _, tiles, store, _ = raw_pilot
    tile = tiles["geoid"]
    saved = store.read(tile, "labels")
    meta = saved.pop("meta")
    original = saved["label"].copy()
    saved["label"][0, 0] = 0 if saved["label"][0, 0] != 0 else 1
    store.write(tile, "labels", saved, meta)
    arrays, _ = rawlabels.make(ctx).decode(tile, store)
    np.testing.assert_array_equal(arrays["label"], original)
    assert np.count_nonzero(arrays["label"] != store.read(tile, "labels")["label"]) == 1


def test_empty_decoded_grid_is_rejected(raw_pilot, monkeypatch):
    ctx, readers, tiles, store, _ = raw_pilot
    reader = readers["geoid"]
    decode = reader._decode_labels

    def empty(row):
        labels = decode(row)
        labels.label = labels.label[:0]
        return labels

    monkeypatch.setattr(reader, "_decode_labels", empty)
    with pytest.raises(ValueError, match="native grid shape"):
        rawlabels.make(ctx).decode(tiles["geoid"], store)
