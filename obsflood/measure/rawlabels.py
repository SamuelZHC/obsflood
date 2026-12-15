"""The raw label sources of the measurement seal's tiles: a label-free identity before the registered read, the decoding
only inside it (docs/dev/MAINLINE_SPEC.md section 3.9, SEAL part).

Nothing of the new events' labels is opened before the registration is externally timestamped: the scope record
freezes the identity of every sealed tile's raw label file (identity: its name - the path relative to the dataset's
raw root, or its archive member - and its size, found by the dataset reader's own path logic: stat calls and member
indexes, no label file opened) as counts and one digest (summary: {source, tiles, bytes, by_dataset, sha256}); the
one-time read checks the same identities against that digest before READ_STARTED, then decodes every sealed tile's
labels inside its MeasurementSession (decode: the store's guard decides before anything is opened; the guard logs the
covered access) and uses only what it decoded there. A labels layer that exists from earlier rounds is never trusted.

Sources (measure.seal.label_source):
  readers    the corpus readers (obsflood.corpus.readers: Reader.raw_label_source, Reader.load_labels; GEOID label
             rasters, ImpactMesh MASK members), the production source
  synthetic  <corpus_root>/raw_labels/<dataset>/<key>/labels.npz: the raw label stand-in of synthetic worlds and tests
             (write_synthetic: a copy of a labels layer, which the caller then removes from the store)
  store      the labels layer in the store, read through the guard: the pilot rehearsal's stand-in only (pilot tiles
             under a temporary seal); never a configured source

Sealed ids: entries (tile -> identity) are never written or logged; summary holds counts and the digest only.
"""
from __future__ import annotations

import hashlib
import json
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

KINDS = ("readers", "synthetic")
RAW_FOLDER = "raw_labels"
DECODE = "decode"                 # purpose prefix of the guarded decode (guard.check: decode:<source>)


class LabelSourceError(RuntimeError):
    """A raw label source that cannot be looked up or decoded (counts only in its message)."""


class UnsupportedLabelSourceError(LabelSourceError):
    """The production reader cannot identify its raw label dependencies without decoding them."""


def kind_of(cfg: Mapping | None) -> str:
    """measure.seal.label_source (default 'readers'); a value outside KINDS raises ConfigError."""
    from ..config import ConfigError
    from . import common as C
    kind = str(C.setting(cfg or {}, "seal.label_source", "readers") or "readers")
    if kind not in KINDS:
        raise ConfigError(f"measure.seal.label_source must be one of {KINDS}, got {kind!r}")
    return kind


def digest(entries: Mapping[str, tuple[str, int]]) -> str:
    """sha256 of the sorted (tile, name, bytes) triples: the frozen identity of the raw label files."""
    rows = sorted([str(t), str(v[0]), int(v[1])] for t, v in entries.items())
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


def summary(kind: str, entries: Mapping[str, tuple[str, int]]) -> dict:
    """The record's 'label_sources' field: {source, tiles, bytes, by_dataset {dataset: {tiles, bytes}}, sha256}
    (counts and the digest only)."""
    from ..schema import dataset_of
    by: dict[str, dict] = {}
    for tile, (_name, size) in entries.items():
        node = by.setdefault(dataset_of(tile), {"tiles": 0, "bytes": 0})
        node["tiles"] += 1
        node["bytes"] += int(size)
    return {"source": kind, "tiles": len(entries), "bytes": sum(int(v[1]) for v in entries.values()),
            "by_dataset": dict(sorted(by.items())), "sha256": digest(entries)}


class LabelSources:
    """identity(tile) -> (name, bytes) | None (label-free) and decode(tile, store) -> (arrays, meta) (guarded).
    parallel: whether lookups and decodes may run on threads (the corpus readers keep per-reader caches: no)."""

    kind = ""
    parallel = True

    def __init__(self, ctx):
        self.ctx = ctx

    def identity(self, tile: str) -> tuple[str, int] | None:
        raise NotImplementedError

    def decode(self, tile: str, store) -> tuple[dict, dict]:
        raise NotImplementedError

    def identities(self, tiles: Iterable[str], *, workers: int = 8, log=None) -> tuple[dict, set, Counter]:
        """({tile: (name, bytes)}, tiles without a source, failed lookups by error type; a failed lookup counts as
        no source). Label-free; counts only in logs."""
        from . import common as C
        tiles = sorted({str(t) for t in tiles})
        failures = C.Failures(keep=0, name=lambda _t: "a sealed tile")
        workers = max(1, int(workers or 1)) if self.parallel else 1
        done = dict(C.parallel_map(self.identity, tiles, workers=workers, desc="raw label sources",
                                   unit="tile", failures=failures, log=log))
        found = {t: (str(v[0]), int(v[1])) for t, v in done.items() if v is not None}
        missing = set(tiles) - set(found)
        return found, missing, Counter(failures.counts)


def _check(store, tile: str, kind: str) -> None:
    """The store's guard decides before anything of the tile's labels is opened (a covered access is logged)."""
    from ..store import SealedAccessError
    guard = getattr(store, "guard", None)
    if guard is None:
        raise SealedAccessError("label decoding needs a LabelGuard (the registered read's session)")
    guard.check(tile, f"{DECODE}:{kind}")


class ReaderSources(LabelSources):
    """The corpus readers (production)."""

    kind = "readers"
    parallel = False

    def __init__(self, ctx):
        super().__init__(ctx)
        self._readers: dict[str, Any] = {}
        self._lock = threading.Lock()

    def _row(self, tile: str) -> dict:
        row = self.ctx.freeze.manifest_by_id.get(tile)
        if row is None:
            raise LabelSourceError("a sealed tile is not in the frozen manifest")
        return dict(row)

    def reader(self, dataset: str):
        with self._lock:
            if dataset not in self._readers:
                from ..corpus.exposure import ExposureRules
                from ..corpus.readers import make_reader
                freeze = self.ctx.freeze
                from ..config import get
                main = dataset == "geoid" and bool(get(self.ctx.cfg, "corpus.geoid_main", True))
                rules = ExposureRules.load(freeze.directory / "exposure.yaml", self.ctx.local, geoid_main=main,
                                           cfg=self.ctx.cfg, freeze=freeze)
                self._readers[dataset] = make_reader(dataset, self.ctx.local, self.ctx.cfg, rules.sealed_codes)
            return self._readers[dataset]

    def identity(self, tile: str) -> tuple[str, int] | None:
        row = self._row(tile)
        try:
            return self.reader(row["dataset"]).raw_label_source(row)
        except NotImplementedError:
            # An unsupported reader is an explicit source failure, never a missing file or a store fallback.
            # Keep raw paths and tile ids out of the exception used by scope and rehearsal summaries.
            raise UnsupportedLabelSourceError("production reader has no label-free raw source identity") from None

    def decode(self, tile: str, store) -> tuple[dict, dict]:
        from ..corpus.build import labels_layer
        from ..geo import Grid
        row = self._row(tile)
        reader = self.reader(row["dataset"])
        labels = reader.load_labels(row, store.guard)            # guard.check first (decode:<dataset>), then opened
        meta = store.read(tile, "native", keys=[])["meta"]
        canon, native_grid = Grid.from_dict(meta["grid"]), Grid.from_dict(meta["native_grid"])
        return labels_layer(labels, native_grid, canon)


class SyntheticSources(LabelSources):
    """<corpus_root>/raw_labels/<dataset>/<key>/labels.npz (synthetic worlds and tests)."""

    kind = "synthetic"

    def path(self, tile: str) -> Path:
        dataset, key = str(tile).split("/", 1)
        return Path(self.ctx.corpus_root) / RAW_FOLDER / dataset / key / "labels.npz"

    def identity(self, tile: str) -> tuple[str, int] | None:
        path = self.path(tile)
        if not path.is_file():
            return None
        return str(path.relative_to(Path(self.ctx.corpus_root) / RAW_FOLDER)), int(path.stat().st_size)

    def decode(self, tile: str, store) -> tuple[dict, dict]:
        from ..io import load_npz
        _check(store, tile, self.kind)
        data = load_npz(self.path(tile))
        meta = dict(data.pop("meta", None) or {})
        return {k: v for k, v in data.items()}, meta


class StoreSources(LabelSources):
    """The labels layer in the store, read through the guard (the pilot rehearsal's stand-in only)."""

    kind = "store"

    def identity(self, tile: str) -> tuple[str, int] | None:
        from ..store import TileStore
        path = TileStore(self.ctx.corpus_root).path(tile, "labels")
        if not path.is_file():
            return None
        return f"{tile.split('/', 1)[0]}/labels.npz", int(path.stat().st_size)

    def decode(self, tile: str, store) -> tuple[dict, dict]:
        data = store.read(tile, "labels", purpose=f"{DECODE}:{self.kind}")     # the guard decides first
        meta = dict(data.pop("meta", None) or {})
        return {k: v for k, v in data.items()}, meta


def make(ctx, kind: str | None = None) -> LabelSources:
    """The label sources of `kind` (default measure.seal.label_source of ctx's config)."""
    kind = kind or kind_of(ctx.cfg)
    if kind == "readers":
        return ReaderSources(ctx)
    if kind == "synthetic":
        return SyntheticSources(ctx)
    if kind == "store":
        return StoreSources(ctx)
    raise LabelSourceError(f"unknown label source {kind!r}")


def write_synthetic(corpus_root: str | Path, tile: str, arrays: Mapping, meta: Mapping | None = None) -> Path:
    """A synthetic raw label file (the SyntheticSources layout) of `tile`."""
    from ..io import save_npz
    dataset, key = str(tile).split("/", 1)
    path = Path(corpus_root) / RAW_FOLDER / dataset / key / "labels.npz"
    save_npz(path, dict(arrays), meta=dict(meta or {}), compress=True)
    return path


def move_to_raw(corpus_root: str | Path, tiles: Iterable[str]) -> int:
    """Move the labels layers of `tiles` out of the store into synthetic raw label files (synthetic worlds: what a
    raw label file is before the registered read decodes it); returns how many were moved. File operations only:
    nothing is decoded."""
    import shutil

    from ..store import TileStore
    store = TileStore(corpus_root)
    n = 0
    for tile in tiles:
        layer = store.path(tile, "labels")
        if not layer.is_file():
            continue
        dataset, key = str(tile).split("/", 1)
        target = Path(corpus_root) / RAW_FOLDER / dataset / key / "labels.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(layer), str(target))
        n += 1
    return n
