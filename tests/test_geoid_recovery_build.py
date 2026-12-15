"""A GEOID source recovery cannot silently combine new inputs with an old layer's different provenance."""
from copy import deepcopy

import numpy as np
import pytest
from rasterio.transform import Affine

from obsflood.corpus import build
from obsflood.corpus.readers.geoid import GeoidReader, window_grid
from obsflood.corpus.readers.base import SealedCodes
from obsflood.geo import canonical_grid
from obsflood.store import LabelGuard, SealedAccessError, TileStore
from readers_fixtures import (geoid_cfg, local_paths, make_geoid_heldout, make_geoid_main,
                              write_geoid_tile)


@pytest.fixture
def recovery(tmp_path, monkeypatch):
    heldout = make_geoid_heldout(tmp_path / "data" / "geoid-flood-heldout")
    main = make_geoid_main(tmp_path)
    local = local_paths(tmp_path, {"geoid_flood": heldout, "geoid_x": main["main"]},
                        geoidx_split=str(main["split"]), geoid_catalog=str(main["catalogue"]))
    write_geoid_tile(main["main"] / "train" / "EMSR700-1", "EMSR700-1-0",
                     Affine(10, 0, 699600, 0, -10, 5700300), np.random.default_rng(8), labels=False)
    reader = GeoidReader(local, geoid_cfg(), SealedCodes.defaults())
    row = next(r for r in reader.discover() if r["native_id"] == "EMSR700-1-c0_r0c0")
    source, window, checks = reader.locate(row)
    assert "catalogue_recovery" in checks and source.tile == "EMSR700-1-5"
    tile = row["tile_id"]
    store = TileStore(tmp_path / "corpus", guard=LabelGuard({tile: "DEV"}))
    native_grid = window_grid(source.grid, window).to_grid()
    canon = canonical_grid(native_grid)
    native = reader.load_inputs(row)
    native_arrays, native_meta = build.native_layer(native, canon, row)
    labels = reader.load_labels(row, store.guard)
    label_arrays, label_meta = build.labels_layer(labels, native_grid, canon)
    label_meta.update(grid=canon.to_dict(), native_grid=native_grid.to_dict(), source_window=list(window))
    monkeypatch.setitem(build._WORKER, "store", store)
    monkeypatch.setattr(build, "_reader_for", lambda dataset: reader)
    return reader, row, store, (native_arrays, native_meta), (label_arrays, label_meta)


def task(row, *, native, labels):
    return {"row": row, "role": "DEV", "native": native, "labels": labels}


def forbid_pixels(reader, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("pixels must not be decoded before the source-consistency refusal")
    monkeypatch.setattr(reader, "load_inputs", forbidden)
    monkeypatch.setattr(reader, "load_labels", forbidden)


@pytest.mark.parametrize("change", ["label_source", "unknown_grid", "grid", "window"])
def test_existing_labels_refuse_mismatched_or_unknown_recovery_before_writes(recovery, monkeypatch, change):
    reader, row, store, _, (arrays, original) = recovery
    meta = deepcopy(original)
    if change == "label_source":
        meta["reader_meta"]["files"]["label"] = "old/source/EMSR700-1-0_label.tif"
    elif change == "unknown_grid":
        meta.pop("native_grid")
    elif change == "grid":
        meta["grid"]["transform"][2] += 10
    else:
        meta["source_window"][0] += 1
    store.write(row["tile_id"], "labels", arrays, meta)
    before = store.path(row["tile_id"], "labels").read_bytes()
    forbid_pixels(reader, monkeypatch)
    result = build.build_tile(task(row, native=True, labels=False))
    assert result["status"] == "error" and result["stage"] == "source provenance"
    assert "GEOID source recovery conflicts" in result["error"]
    assert not result["layers"] and result["load_labels"] == 0
    assert not store.has(row["tile_id"], "native")
    assert store.path(row["tile_id"], "labels").read_bytes() == before


def test_matching_existing_labels_allow_missing_native_only_repair(recovery, monkeypatch):
    reader, row, store, _, (arrays, meta) = recovery
    store.write(row["tile_id"], "labels", arrays, meta)
    before = store.path(row["tile_id"], "labels").read_bytes()
    monkeypatch.setattr(reader, "load_labels", lambda *a: pytest.fail("existing labels must not be decoded"))
    result = build.build_tile(task(row, native=True, labels=False))
    assert result["status"] == "ok" and result["layers"] == ["native"]
    assert store.path(row["tile_id"], "labels").read_bytes() == before
    assert build.check_geoid_recovery_sources(reader, row, store)["status"] == "matched"


def test_matching_existing_native_allows_label_resume_and_records_geometry(recovery, monkeypatch):
    reader, row, store, (arrays, meta), _ = recovery
    store.write(row["tile_id"], "native", arrays, meta)
    before = store.path(row["tile_id"], "native").read_bytes()
    monkeypatch.setattr(reader, "load_inputs", lambda *a: pytest.fail("existing native must not be decoded"))
    result = build.build_tile(task(row, native=False, labels=True))
    assert result["status"] == "ok" and result["layers"] == ["labels"]
    assert store.path(row["tile_id"], "native").read_bytes() == before
    labels_meta = store.read(row["tile_id"], "labels", keys=[])["meta"]
    assert labels_meta["grid"] == meta["grid"] and labels_meta["native_grid"] == meta["native_grid"]
    assert labels_meta["source_window"] == meta["notes"]["window"]
    assert build.check_geoid_recovery_sources(reader, row, store)["status"] == "matched"


@pytest.mark.parametrize("change", ["post_source", "pre_source", "native_grid", "source_tile", "window", "date"])
def test_existing_native_conflict_refused_before_label_decode(recovery, monkeypatch, change):
    reader, row, store, (arrays, original), _ = recovery
    meta = deepcopy(original)
    if change == "post_source":
        meta["files"]["post"] = ["another/post.tif"]
    elif change == "pre_source":
        meta["files"]["pre"][0] = "another/pre.tif"
    elif change == "native_grid":
        meta["native_grid"]["transform"][2] += 10
    elif change == "source_tile":
        meta["notes"]["tile"] = "EMSR700-1-0"
    elif change == "window":
        meta["notes"]["window"][0] += 1
    else:
        meta["post_date"] = "1900-01-01"
    store.write(row["tile_id"], "native", arrays, meta)
    before = store.path(row["tile_id"], "native").read_bytes()
    forbid_pixels(reader, monkeypatch)
    result = build.build_tile(task(row, native=False, labels=True))
    assert result["status"] == "error" and result["stage"] == "source provenance"
    assert "GEOID source recovery conflicts" in result["error"]
    assert store.path(row["tile_id"], "native").read_bytes() == before
    assert not store.has(row["tile_id"], "labels")


def test_checks_use_guarded_metadata_only_and_refuse_sealed_labels(recovery, monkeypatch):
    reader, row, store, (native_arrays, native_meta), (label_arrays, label_meta) = recovery
    store.write(row["tile_id"], "native", native_arrays, native_meta)
    store.write(row["tile_id"], "labels", label_arrays, label_meta)
    read = store.read
    calls = []
    def metadata_only(tile, layer, keys=None, **kwargs):
        assert keys == []
        calls.append(layer)
        return read(tile, layer, keys=keys, **kwargs)
    monkeypatch.setattr(store, "read", metadata_only)
    forbid_pixels(reader, monkeypatch)
    assert build.check_geoid_recovery_sources(reader, row, store)["status"] == "matched"
    assert calls == ["native", "labels"]
    calls.clear()
    store.guard = LabelGuard({row["tile_id"]: "T1"})
    monkeypatch.setattr(reader, "label_path", lambda *a, **k: pytest.fail("protected path lookup"))
    with pytest.raises(SealedAccessError):
        build.check_geoid_recovery_sources(reader, row, store)
    assert calls == ["native"]


def test_original_passing_locations_keep_existing_resume_behaviour(recovery, monkeypatch):
    reader, row, store, _, (arrays, _) = recovery
    store.write(row["tile_id"], "labels", arrays, {})
    source, window, _ = reader.locate(row)
    monkeypatch.setattr(reader, "locate", lambda row: (source, window, {}))
    monkeypatch.setattr(store, "read", lambda *a, **k: pytest.fail("ordinary location layer reinspection"))
    assert build.check_geoid_recovery_sources(reader, row, store)["status"] == "not_applicable"
