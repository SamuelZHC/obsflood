"""Confirmation label-access guard, scope records and redacted sessions.

The paper registration and one-time read are implemented in obsflood.r12.confirm.
Historical measurement estimands and their independent execution pipeline have
been retired; the shared access checks retain their original implementations.
"""


from __future__ import annotations


import contextlib


import hashlib


import json


import logging


import math


import os


import re


import shutil


import tempfile


import threading


import time


import uuid


from collections import Counter


from dataclasses import dataclass


from datetime import datetime


from pathlib import Path


from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence


from ..store import MEASURE_SEAL_FILE, SealedAccessError


from . import common as C


STAGE = "seal"


SCHEMA = "obsflood.measurement_seal"


REPORT_SCHEMA = "obsflood.measurement_read.final_report"


READ_FOLDER = "measurement_read"


READ_STARTED, READ_DONE, FINAL_REPORT = "READ_STARTED", "READ_DONE", "final_report.json"


CEMS_FOLDER = "cems"                           # <access>/measurement_read/cems/<code>/: the isolated CEMS fetch


FETCH_STATE = "fetch.json"                     # <access>/measurement_read/fetch.json: the last fetch (counts only)


PURPOSE = "measure:seal"                       # label reads of the sealed read (common.read_label / LabelCache)


FETCH_PURPOSE = "fetch:measure"                # the CEMS packages fetched for the seal codes (access log)


REGISTERED = ("K1", "K2", "K3", "S1", "S2", "S3", "D1")


DEFAULT_FAMILIES = {"primary": {"alpha": 0.025, "items": ["K1", "K2", "K3"]},
                    "secondary": {"alpha": 0.025, "items": ["S1", "S2", "S3"]}}


CONFIG_SECTIONS = ("measure", "labels.cems", "inputs.s1", "labels.dprime", "labels.reference_water", "data.chain",
                   "labels.derive", "inputs.evidence")


TIMESTAMP_KINDS = ("osf", "zenodo", "git-tag", "rfc3161")


REGISTRATION_FIELDS = ("doc_sha256", "config_sha256", "commit", "scope_sha256", "external_timestamp",
                       "registered_at")


MIN_COVERAGE = 1.0                             # measure.seal.min_coverage: ready share per dataset of an endpoint


PREFLIGHT_LAYERS = ("native", "labels", "unified", "derived", "observe", "evidence", "cems", "cemsref")


DECISIONS = "DECISIONS.jsonl"


EXCLUSION_RULE = "without_inputs"              # the record's 'excluded' rule (measure seal scope --drop-without-inputs)


INPUT_LAYERS = ("native", "unified")           # a confirmation tile lacking one of them can never be read


DROPPED = "measurement seal scope record written without the confirmation tiles lacking input layers"


INHERITED = "the exclusion rule of the scope record in place, applied again"


COMPUTED, NOT_COMPUTABLE, NOT_CONFIRMABLE = "computed", "NOT_COMPUTABLE", "NOT_CONFIRMABLE"


PASS, FAIL = "PASS", "FAIL"


TIMESTAMP_NOTE = ("the external timestamp ({kind}) is recorded, not verified: that it exists and predates the read "
                  "is checked by a person; this code checks the hashes, the commit and the fields only")


HEX64 = re.compile(r"^[0-9a-f]{64}$")


COMMIT = re.compile(r"^[0-9a-f]{40}(\+dirty)?$")


CODE_ID = re.compile(r"^[0-9a-f]{16,64}$")


OUTPUTS = ("scope.json", "rehearsal_synthetic.json", "rehearsal_pilot.json")


REHEARSAL_TILES = 240                          # measure.seal.rehearsal_tiles: pilot rehearsal subset size (tiles)


REHEARSAL_SALT = "obsflood-seal-rehearsal"     # measure.seal.rehearsal_salt


SYNTHETIC_WORLD = {"events": 12, "tiles_per_event": 2, "size": 48, "seed": 7}


SYNTHETIC_MEASURE = {"min_clusters": 2, "min_px": 5, "bootstrap": {"repeats": 199},
                     "seal": {"label_source": "synthetic"}}       # raw label stand-ins: <corpus>/raw_labels


SEALED_TEXT = "<sealed>"


class SealError(RuntimeError):
    """A refused step of the measurement seal (nothing of the sealed tiles was read by the refused step)."""


class ScopeError(SealedAccessError):
    """A scope record that cannot be read as one (the guard fails closed: never an empty seal)."""


def _log(log=None):
    from ..console import get_logger
    return log or get_logger("measure")


@dataclass(frozen=True)
class Scope:
    """A loaded scope record (load_scope)."""
    tiles: frozenset
    codes: frozenset
    clusters: frozenset
    sha256: str
    freeze_id: str = ""
    unit: str = ""
    folds: tuple = ()
    datasets: tuple = ()
    created: str = ""
    registration: Any = None
    path: str = ""
    excluded: Any = None                     # the record's 'excluded' block (exclusion rule and counts) or None
    label_sources: Any = None                # the record's frozen raw label identities (counts, digest) or None

    def __len__(self) -> int:
        return len(self.tiles)

    def counts(self) -> dict:
        from ..schema import dataset_of
        by = Counter(dataset_of(t) for t in self.tiles)
        out = {"tiles": len(self.tiles), "clusters": len(self.clusters), "codes": len(self.codes),
               "by_dataset": dict(sorted(by.items()))}
        if self.excluded is not None:
            out["excluded"] = self.excluded["tiles"]
        return out


def digest(codes: Iterable[str], tiles: Iterable[str]) -> str:
    """sha256 of the sorted codes and tiles (the rule of obsflood/reserve.py)."""
    text = json.dumps({"codes": sorted(codes), "tiles": sorted(tiles)}, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def access_dir(corpus_root: str | Path, access_root: str | Path | None = None) -> Path:
    return Path(access_root) if access_root is not None else Path(corpus_root) / "access"


def scope_path(corpus_root: str | Path, access_root: str | Path | None = None) -> Path:
    """<corpus_root>/access/measurement_seal.json (or the record of `access_root`)."""
    return access_dir(corpus_root, access_root) / MEASURE_SEAL_FILE


def read_folder(corpus_root: str | Path, access_root: str | Path | None = None) -> Path:
    """<access>/measurement_read: READ_STARTED, READ_DONE and final_report.json of the one read."""
    return access_dir(corpus_root, access_root) / READ_FOLDER


def _strings(record: Mapping, key: str, path: Path) -> list[str]:
    value = record.get(key)
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ScopeError(f"{path}: '{key}' must be a list of non-empty strings")
    return value


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _exclusion(record: Mapping, path: Path) -> dict | None:
    """The record's optional 'excluded' block, checked (ScopeError when malformed: fail closed); None when the field
    is absent or null. Its layers are label-free layers of the store; by_dataset and by_reason each sum to tiles."""
    from ..store import LAYERS, MEASURE_LAYERS
    block = record.get("excluded")
    if block is None:
        return None
    if not isinstance(block, Mapping):
        raise ScopeError(f"{path}: 'excluded' must be a mapping or null")
    problems = []
    if block.get("rule") != EXCLUSION_RULE:
        problems.append(f"rule must be {EXCLUSION_RULE!r}")
    layers = block.get("layers")
    if not isinstance(layers, list) or not layers or len(set(map(str, layers))) != len(layers) or \
            not all(isinstance(v, str) and v in LAYERS and v not in MEASURE_LAYERS for v in layers):
        problems.append("layers must be a list of distinct label-free store layers")
    tiles = block.get("tiles")
    if not _count(tiles):
        problems.append("tiles must be a count")
    for key in ("by_dataset", "by_reason"):
        part = block.get(key)
        if not isinstance(part, Mapping) or not all(isinstance(k, str) and _count(v) for k, v in part.items()):
            problems.append(f"{key} must map names to counts")
        elif _count(tiles) and sum(part.values()) != tiles:
            problems.append(f"{key} does not sum to tiles")
    if problems:
        raise ScopeError(f"{path}: malformed 'excluded' field ({'; '.join(problems)})")
    if not isinstance(block.get("label_source", False), bool):
        raise ScopeError(f"{path}: malformed 'excluded' field (label_source must be true or false)")
    return {"rule": EXCLUSION_RULE, "layers": list(layers), "label_source": bool(block.get("label_source", False)),
            "tiles": int(tiles), "by_dataset": dict(block["by_dataset"]), "by_reason": dict(block["by_reason"])}


def _label_sources(record: Mapping, path: Path) -> dict | None:
    """The record's optional 'label_sources' field (rawlabels.summary: source, tiles, bytes, by_dataset, sha256),
    checked (ScopeError when malformed: fail closed); None when absent or null."""
    block = record.get("label_sources")
    if block is None:
        return None
    ok = (isinstance(block, Mapping) and isinstance(block.get("source"), str) and _count(block.get("tiles"))
          and _count(block.get("bytes")) and isinstance(block.get("sha256"), str) and HEX64.match(block["sha256"])
          and isinstance(block.get("by_dataset"), Mapping)
          and all(isinstance(v, Mapping) and _count(v.get("tiles")) and _count(v.get("bytes"))
                  for v in block["by_dataset"].values())
          and sum(v["tiles"] for v in block["by_dataset"].values()) == block["tiles"])
    if not ok:
        raise ScopeError(f"{path}: malformed 'label_sources' field (source, tiles, bytes, by_dataset, sha256)")
    return {"source": block["source"], "tiles": int(block["tiles"]), "bytes": int(block["bytes"]),
            "by_dataset": {str(k): dict(v) for k, v in block["by_dataset"].items()}, "sha256": block["sha256"]}


def load_scope(corpus_root: str | Path | None = None, *, path: str | Path | None = None,
               access_root: str | Path | None = None) -> Scope | None:
    """The scope record of a corpus (or the file `path`); None when there is none. ScopeError when it cannot be read,
    has another schema, lacks a field or its sha256 does not match its codes and tiles (fail closed)."""
    if path is None:
        if corpus_root is None and access_root is None:
            return None
        path = scope_path(corpus_root or ".", access_root)
    path = Path(path)
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ScopeError(f"{path}: unreadable scope record ({type(error).__name__})") from None
    if not isinstance(record, Mapping):
        raise ScopeError(f"{path}: the scope record is not a mapping")
    if record.get("schema") != SCHEMA:
        raise ScopeError(f"{path}: schema {record.get('schema')!r}, expected {SCHEMA!r}")
    tiles, codes = _strings(record, "tiles", path), _strings(record, "codes", path)
    clusters = record.get("clusters")
    if not isinstance(clusters, list):
        raise ScopeError(f"{path}: 'clusters' must be a list")
    if len(set(tiles)) != len(tiles):
        raise ScopeError(f"{path}: a tile is listed twice")
    sha = record.get("sha256")
    if not isinstance(sha, str) or sha != digest(codes, tiles):
        raise ScopeError(f"{path}: sha256 does not match its codes and tiles (edited by hand?)")
    folds = record.get("folds") or []
    datasets = record.get("datasets") or []
    if not isinstance(folds, list) or not isinstance(datasets, list):
        raise ScopeError(f"{path}: 'folds' and 'datasets' must be lists")
    excluded = _exclusion(record, path)
    sources = _label_sources(record, path)
    if sources is not None and sources["tiles"] != len(tiles):
        raise ScopeError(f"{path}: 'label_sources' counts {sources['tiles']} tile(s), the record lists {len(tiles)}")
    return Scope(tiles=frozenset(tiles), codes=frozenset(codes), clusters=frozenset(str(c) for c in clusters),
                 sha256=sha, freeze_id=str(record.get("freeze_id") or ""), unit=str(record.get("unit") or ""),
                 folds=tuple(folds), datasets=tuple(str(d) for d in datasets), created=str(record.get("created") or ""),
                 registration=record.get("registration"), path=str(path), excluded=excluded,
                 label_sources=sources)


def tile_codes(freeze, tiles: Iterable[str]) -> set[str]:
    """The EMSR codes the manifest rows of `tiles` name (labels.cems._row_codes: emsr, event_id, aoi, native_id)."""
    from ..labels.cems import _row_codes
    out: set[str] = set()
    for tile in tiles:
        out |= _row_codes(freeze.manifest_by_id.get(tile) or {})
    return out


def scope_record(freeze, tiles: Iterable[str], settings: Mapping) -> dict:
    """The scope record of `tiles` (settings: measure.seal {unit, folds, datasets})."""
    from ..io import now_iso
    tiles = sorted({str(t) for t in tiles})
    codes = sorted(tile_codes(freeze, tiles), key=lambda c: (len(c), c))
    clusters = sorted({C.cluster_of(freeze, t) for t in tiles})
    return {"schema": SCHEMA, "freeze_id": str(getattr(freeze, "freeze_id", "") or ""),
            "unit": str(settings.get("unit") or ""), "folds": list(settings.get("folds") or []),
            "datasets": list(settings.get("datasets") or []), "tiles": tiles, "clusters": clusters, "codes": codes,
            "sha256": digest(codes, tiles), "created": now_iso(), "registration": None}


def exclusion_rule(excluded: Mapping | None) -> tuple | None:
    """(rule, layers) of an 'excluded' block (a record's or a Scope's), None without one: what a comparison of two
    records checks (the counts follow from the tiles and the store)."""
    if not excluded:
        return None
    return (str(excluded.get("rule") or ""), tuple(str(v) for v in excluded.get("layers") or ()),
            bool(excluded.get("label_source")))


def _same(old: Scope, record: Mapping) -> bool:
    return (old.sha256 == record["sha256"] and old.freeze_id == record["freeze_id"] and old.unit == record["unit"]
            and list(old.folds) == list(record["folds"]) and list(old.datasets) == list(record["datasets"])
            and exclusion_rule(old.excluded) == exclusion_rule(record.get("excluded")))


def write_scope_record(path: str | Path, record: Mapping, *, force: bool = False,
                       corpus_root: str | Path | None = None) -> str:
    """Write `record` atomically at `path`: 'written' (none there), 'kept' (the same record is there), 'replaced'
    (force over a different or malformed record; the decision goes to corpus_root/DECISIONS.jsonl). SealError when a
    different record exists and not force, or when the read has started."""
    from ..io import append_jsonl, now_iso, write_json
    path = Path(path)
    started = [m for m in (READ_STARTED, READ_DONE) if (path.parent / READ_FOLDER / m).exists()]
    status = "written"
    if path.is_file():
        try:
            old = load_scope(path=path)
        except ScopeError as error:
            if not force:
                raise SealError(f"a malformed scope record is in place ({error}); force=True replaces it") from None
            old = None
        if old is not None and _same(old, record):
            return "kept"
        if started:
            raise SealError("the measurement read has started: the scope record is never replaced")
        if not force:
            raise SealError("a different scope record exists (other tiles, codes, freeze, settings or exclusion rule); "
                            "refusing to overwrite it (force=True replaces it, recorded in DECISIONS.jsonl)")
        status = "replaced"
        if corpus_root is not None:
            append_jsonl(Path(corpus_root) / "DECISIONS.jsonl",
                         {"date": now_iso(), "decision": "measurement seal scope record replaced",
                          "reason": "force", "tiles": len(record["tiles"]), "codes": len(record["codes"])})
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, dict(record))                                    # atomic (io.atomic_write_text)
    return status


def confirmation_tiles(ctx, unit: str | None = None) -> list[str]:
    """The confirmation tiles of measure.seal (obsflood.measure.scope.confirmation_tiles), sorted. Sealed ids:
    callers never write or log them."""
    from .scope import confirmation_tiles as computed
    return computed(ctx, unit)


def labels_coverage(ctx, tiles: Iterable[str]) -> dict:
    """Of `tiles`, those with a 'labels' layer (store.has: the file's presence only, nothing is opened): {tiles,
    labels, missing, by_dataset {dataset: {tiles, labels}}}. Informational only: a labels layer of a sealed tile (built
    in an earlier round) is never read; the one-time read decodes every sealed tile's labels again in its session.
    Counts only."""
    from ..schema import dataset_of
    from ..store import TileStore
    store = TileStore(ctx.corpus_root, guard=None)
    by: dict[str, dict] = {}
    for tile in tiles:
        node = by.setdefault(dataset_of(tile), {"tiles": 0, "labels": 0})
        node["tiles"] += 1
        node["labels"] += int(store.has(tile, "labels"))
    n, k = sum(v["tiles"] for v in by.values()), sum(v["labels"] for v in by.values())
    return {"tiles": n, "labels": k, "missing": n - k, "by_dataset": dict(sorted(by.items()))}


NO_LABEL_SOURCE = ("{missing} of {tiles} confirmation tile(s){after} have no raw label source ({by}; looked up by the "
                   "dataset readers' own path logic: file presence and size, nothing opened): the one-time read could "
                   "never decode them, so the record is not written. Fetch their raw label files (e.g. 'corpus "
                   "fetch-geoid --scope dev --confirmation-set'), or, when they can never be had, 'measure seal scope "
                   "--drop-without-inputs REASON' writes the record without them (label-free, the decision recorded); "
                   "then 'mainline run --force seal'")


NO_SOURCE = "no label source"


def _reason(layer: str) -> str:
    return f"no {layer} layer"


def _filter(ctx, tiles: Iterable[str], layers: Sequence[str], label_source: bool, datasets: Sequence[str] = (), *,
            sources=None, workers: int = 8, log=None) -> tuple[list[str], dict, dict | None]:
    """(kept, excluded block, {kept tile: raw label identity} or None): the exclusion rule 'without_inputs' - kept
    are the tiles holding every layer of `layers` (store.has: the files' presence only) and, with `label_source`, a
    raw label source (rawlabels: the readers' path logic, file presence and size; nothing opened). The block counts
    the others by dataset and by the first requirement they miss. Label-free; sealed ids never logged."""
    from ..schema import dataset_of
    from ..store import TileStore
    store = TileStore(ctx.corpus_root, guard=None)
    layers = [str(v) for v in layers]
    by_dataset = {str(d): 0 for d in datasets}
    by_reason = {_reason(layer): 0 for layer in layers}
    if label_source:
        by_reason[NO_SOURCE] = 0
    layered = []
    for tile in sorted({str(t) for t in tiles}):
        dataset = dataset_of(tile)
        by_dataset.setdefault(dataset, 0)
        lacking = next((layer for layer in layers if not store.has(tile, layer)), None)
        if lacking is None:
            layered.append(tile)
            continue
        by_dataset[dataset] += 1
        by_reason[_reason(lacking)] += 1
    found = None
    kept = layered
    if label_source:
        from . import rawlabels
        sources = sources or rawlabels.make(ctx)
        found, missing, _failed = sources.identities(layered, workers=workers, log=log)
        kept = [t for t in layered if t in found]
        for tile in missing:
            by_dataset[dataset_of(tile)] += 1
            by_reason[NO_SOURCE] += 1
    block = {"rule": EXCLUSION_RULE, "layers": layers, "label_source": bool(label_source),
             "tiles": sum(by_reason.values()), "by_dataset": dict(sorted(by_dataset.items())), "by_reason": by_reason}
    return kept, block, found


def without_inputs(ctx, tiles: Iterable[str], layers: Sequence[str] = INPUT_LAYERS,
                   datasets: Sequence[str] = (), *, label_source: bool = True, sources=None, workers: int = 8,
                   log=None) -> tuple[list[str], dict]:
    """(kept, excluded) of `tiles` under the exclusion rule 'without_inputs' (_filter): kept are the tiles holding
    every layer of `layers` and (label_source) a raw label source; excluded is the record's 'excluded' block of the
    others (counts only): {rule, layers, label_source, tiles, by_dataset {dataset: n} (`datasets` and every dataset
    of `tiles`, zeros included), by_reason {'no <layer> layer': n, 'no label source': n} (the first requirement a
    tile misses)}. Sealed ids: callers never write or log `kept`."""
    kept, block, _found = _filter(ctx, tiles, layers, label_source, datasets, sources=sources, workers=workers,
                                  log=log)
    return kept, block


def apply_exclusion(ctx, tiles: Iterable[str], excluded: Mapping | None, datasets: Sequence[str] = (), *,
                    sources=None, workers: int = 8, log=None) -> tuple[list[str], dict | None]:
    """(sorted tiles, None) without an exclusion rule; else without_inputs with the rule's layers and label-source
    requirement (`excluded`: a record's 'excluded' block): the rule applied to the current store and raw label
    sources, with its current counts."""
    if not excluded:
        return sorted({str(t) for t in tiles}), None
    return without_inputs(ctx, tiles, excluded.get("layers") or INPUT_LAYERS, datasets,
                          label_source=bool(excluded.get("label_source")), sources=sources, workers=workers, log=log)


def expected_record(ctx, settings: Mapping, excluded: Mapping | None = None, *, sources=None,
                    workers: int = 8) -> dict:
    """The scope record the computed confirmation set gives under `settings` (measure.seal), with the exclusion rule
    of `excluded` (a record's 'excluded' block, or None) applied to the current store and raw label sources: what a
    written record is compared with (status, the seal stage, write_scope, obsflood.measure.scope.written_scope). Its
    'excluded' block holds the current counts."""
    tiles, block = apply_exclusion(ctx, confirmation_tiles(ctx, settings["unit"]), excluded, settings["datasets"],
                                   sources=sources, workers=workers)
    record = scope_record(ctx.freeze, tiles, settings)
    if block is not None:
        record["excluded"] = block
    return record


def left_out_tiles(freeze, scope: "Scope | None") -> frozenset:
    """The tiles the exclusion rule of a scope record left out: the computed confirmation candidates under the
    record's own unit, folds and datasets (obsflood.measure.scope.confirmation_sets on `freeze`: the frozen split and
    manifest only, label-free; no store, no config) minus the record's tiles; empty without an exclusion rule. They
    share events and clusters with the sealed tiles, so they stay sealed: the guard refuses their labels and CEMS
    reference layers whatever session is open, their codes are denied, and the one-time read never touches them.
    ScopeError when they cannot be computed (no freeze, a unit that is not a seal unit, a split that cannot be read):
    fail closed. Sealed ids: never printed."""
    if scope is None or scope.excluded is None:
        return frozenset()
    from .scope import SEAL_UNITS, confirmation_sets
    where = scope.path or "the scope record"
    if scope.unit not in SEAL_UNITS:
        raise ScopeError(f"{where}: a record with an exclusion rule needs unit {' or '.join(SEAL_UNITS)}, got "
                         f"{scope.unit!r}")
    if freeze is None:
        raise ScopeError(f"{where}: the tiles its exclusion rule left out cannot be computed without the frozen "
                         "manifest (fail closed)")
    try:
        settings = {"unit": scope.unit, "folds": sorted({int(f) for f in scope.folds}),
                    "datasets": sorted(str(d) for d in scope.datasets)}
        sets = confirmation_sets(freeze, settings)
    except Exception as error:  # noqa: BLE001 - fail closed, counts only
        raise ScopeError(f"{where}: the tiles its exclusion rule left out cannot be computed "
                         f"({type(error).__name__}; fail closed)") from None
    return frozenset(sets[scope.unit]) - scope.tiles


def write_scope(ctx, *, force: bool = False, access_root: str | Path | None = None,
                drop_without_inputs: str | None = None, workers: int = 8, log=None, sources=None) -> dict:
    """Write the scope record of the computed confirmation set (atomic; refuses to overwrite a different record
    unless force). No labels layer is needed (nothing of the new events is decoded before the registered read): the
    record freezes the identity of every listed tile's raw label file instead ('label_sources': counts and the digest
    of rawlabels.summary; the sources of measure.seal.label_source, `sources` for the rehearsals). A new record is
    refused (SealError, nothing written) while a tile it would list has no raw label source.

    drop_without_inputs (a non-empty reason): the exclusion rule 'without_inputs' - the computed confirmation tiles
    lacking a 'native' or a 'unified' layer (store.has) or a raw label source (presence and size only) are left out of
    the record, whose 'excluded' field holds the rule and the counts (by dataset, by reason; the field is written
    even when no tile is left out) and the decision with the reason and the counts goes to DECISIONS.jsonl. Label-
    free. Without it, the exclusion rule of a record in place is applied again (an unchanged record is 'kept'). The
    tiles left out stay protected (store.LabelGuard: never read, their codes denied). Returns counts only: {status,
    tiles, clusters, codes, events, by_dataset, sha256, unit, folds, datasets, freeze_id, label_sources, excluded
    (with a rule)}."""
    from . import rawlabels
    from .scope import seal_settings
    settings = seal_settings(ctx.cfg)
    freeze = ctx.freeze
    path = scope_path(ctx.corpus_root, access_root)
    drop = None
    if drop_without_inputs is not None:
        drop = str(drop_without_inputs).strip()
        if not drop:
            raise SealError("--drop-without-inputs needs a REASON (recorded in DECISIONS.jsonl); nothing was written")
    try:
        old = load_scope(path=path)
    except ScopeError:
        old = None
    rule = {"rule": EXCLUSION_RULE, "layers": list(INPUT_LAYERS), "label_source": True} if drop else \
        (old.excluded if old is not None else None)
    sources = sources or rawlabels.make(ctx)
    candidates = confirmation_tiles(ctx, settings["unit"])
    excluded = None
    found = None
    if rule is not None:
        tiles, excluded, found = _filter(ctx, candidates, rule.get("layers") or INPUT_LAYERS,
                                         bool(rule.get("label_source")), settings["datasets"], sources=sources,
                                         workers=workers, log=log)
    else:
        tiles = list(candidates)
    if found is None:
        found, missing, _failed = sources.identities(tiles, workers=workers, log=log)
    else:
        missing = set()
    if missing:
        from ..schema import dataset_of
        by = ", ".join(f"{d} {n}" for d, n in sorted(Counter(dataset_of(t) for t in missing).items()))
        after = "" if excluded is None else \
            f" (of {len(candidates)}, after the exclusion rule left out {excluded['tiles']})"
        raise SealError(NO_LABEL_SOURCE.format(missing=len(missing), tiles=len(tiles), by=by, after=after))
    record = scope_record(freeze, tiles, settings)
    if excluded is not None:
        record["excluded"] = excluded
    record["label_sources"] = rawlabels.summary(sources.kind, {t: found[t] for t in tiles})
    status = write_scope_record(path, record, force=force, corpus_root=ctx.corpus_root)
    decisions = decisions_path(ctx.corpus_root, access_root)
    if status != "kept" and excluded is not None:
        record_decision(decisions, DROPPED, drop or INHERITED, rule=EXCLUSION_RULE, layers=list(excluded["layers"]),
                        label_source=bool(excluded.get("label_source")), candidates=len(candidates),
                        tiles=len(tiles), excluded=excluded["tiles"], by_dataset=excluded["by_dataset"],
                        by_reason=excluded["by_reason"], freeze_id=record["freeze_id"], sha256=record["sha256"])
    out = {"status": status, **_record_counts(freeze, record), "label_sources": record["label_sources"]}
    if status == "kept" and old is not None:
        frozen = (old.label_sources or {}).get("sha256")
        out["label_sources_unchanged"] = frozen == record["label_sources"]["sha256"]
    if excluded is not None:
        out["excluded"] = excluded
    return out


def _record_counts(freeze, record: Mapping) -> dict:
    from .scope import populations
    pops = populations(freeze, record["tiles"], record.get("datasets") or ())
    return {"tiles": len(record["tiles"]), "clusters": len(record["clusters"]), "codes": len(record["codes"]),
            "events": pops["total"]["events"], "by_dataset": {d: v for d, v in pops.items() if d != "total"},
            "sha256": record["sha256"], "unit": record.get("unit"), "folds": record.get("folds"),
            "datasets": record.get("datasets"), "freeze_id": record.get("freeze_id")}


def scope_populations(ctx) -> tuple[dict | None, str]:
    """({datasets, block {dataset: {tiles, events, clusters, codes}, total}, excluded} of the written scope record of
    the measurement seal (counts only), '') when there is one; (None, '') without one (or without a corpus root);
    (None, why) when it cannot be read or counted (a malformed record: the guard fails closed; the callers fall back
    to the computed set, noted). The confirmation-set sizes of the plasmode targets and of the registration draft:
    the record is the confirmation set (after any recorded exclusion), not the computed set."""
    try:
        root = ctx.corpus_root
    except Exception:  # noqa: BLE001 - no local paths: no record to read
        return None, ""
    if root is None:
        return None, ""
    try:
        from .scope import populations
        scope = load_scope(root)
        if scope is None:
            return None, ""
        datasets = [str(d) for d in scope.datasets]
        block = populations(ctx.freeze, sorted(scope.tiles), datasets)
    except Exception as error:  # noqa: BLE001 - reported, the computed set is used
        return None, f"the scope record cannot be counted ({type(error).__name__}: {str(error)[:160]})"
    return {"datasets": datasets, "block": block,
            "excluded": scope.excluded["tiles"] if scope.excluded is not None else None}, ""


def scope_tiles(ctx) -> list[str]:
    """The sealed tiles: those of the written scope record, else the computed confirmation set (sorted)."""
    scope = load_scope(ctx.corpus_root)
    if scope is not None:
        return sorted(scope.tiles)
    return confirmation_tiles(ctx)


def other_access(corpus_root: str | Path, access_root: str | Path | None) -> bool:
    """True when `access_root` is an access folder other than <corpus_root>/access (the rehearsals)."""
    if access_root is None:
        return False
    return Path(access_root).expanduser().resolve() != (Path(corpus_root).expanduser() / "access").resolve()


def refuse_own_seal(ctx, scope: "Scope", access_root: str | Path | None, what: str) -> None:
    """Another access folder never reaches the corpus's own measurement seal: SealError when `scope` (a record of
    another access folder) lists a tile of <corpus_root>/access/measurement_seal.json (or one its exclusion rule left
    out) or, for the fetch, a code found only on its tiles. The one-time read (READ_STARTED / READ_DONE) and its
    access log live in the corpus's own access folder, so a read or fetch of the real seal through a copied record
    would bypass both. A malformed corpus record raises ScopeError (fail closed). Counts only."""
    root = Path(ctx.corpus_root)
    if not other_access(root, access_root):
        return
    own = load_scope(root)
    if own is None:
        return
    tiles = (own.tiles | left_out_tiles(ctx.freeze, own)) & scope.tiles     # its left-out tiles are sealed too
    codes: set = set()
    if what == "fetched":
        codes = set(scope.codes) & denied_codes(root, ctx.freeze)
    if tiles or codes:
        state = read_state(root)
        parts = [f"{len(tiles)} tile(s)"] + ([f"{len(codes)} sealed-only code(s)"] if codes else [])
        raise SealError(f"this scope record (another access folder) holds {' and '.join(parts)} of the corpus's own "
                        "measurement seal; those are read once, only through <corpus_root>/access ("
                        + ("its read has started" if state["started"] or state["done"] else "its one-time read")
                        + f"); nothing was {what}")


def read_state(corpus_root: str | Path, access_root: str | Path | None = None) -> dict:
    folder = read_folder(corpus_root, access_root)
    return {"started": (folder / READ_STARTED).exists(), "done": (folder / READ_DONE).exists(),
            "report": (folder / FINAL_REPORT).exists()}


def status(ctx) -> dict:
    """Counts of the measurement seal (no id): the scope record (present, sha256, its freeze, tiles, clusters, codes
    per dataset, its 'excluded' counts and frozen 'label_sources'), whether it matches the computed confirmation set
    (with the record's exclusion rule applied to the current store and raw label sources: 'expected', and that
    rule's current counts 'excluded_now'), the labels layers present from earlier rounds ('labels_layers': never
    read) and the read state."""
    from .scope import seal_settings
    out: dict[str, Any] = {"record": "absent", "path": str(scope_path(ctx.corpus_root))}
    try:
        scope = load_scope(ctx.corpus_root)
    except ScopeError as error:
        return {**out, "record": "malformed", "error": str(error), "read": read_state(ctx.corpus_root)}
    freeze = ctx.freeze
    settings = seal_settings(ctx.cfg)
    computed = scope_record(freeze, confirmation_tiles(ctx, settings["unit"]), settings)
    out["computed"] = _record_counts(freeze, computed)
    if scope is not None:
        expected = computed
        if scope.excluded is not None:
            expected = expected_record(ctx, settings, scope.excluded)
            out.update(expected=_record_counts(freeze, expected), excluded=dict(scope.excluded),
                       excluded_now=expected["excluded"])
        record = {"tiles": sorted(scope.tiles), "clusters": sorted(scope.clusters), "codes": sorted(scope.codes),
                  "sha256": scope.sha256, "unit": scope.unit, "folds": list(scope.folds),
                  "datasets": list(scope.datasets), "freeze_id": scope.freeze_id}
        out.update(record="present", **_record_counts(freeze, record), created=scope.created,
                   freeze_matches=scope.freeze_id == freeze.freeze_id, matches_computed=_same(scope, expected))
    if scope is not None:
        out["label_sources"] = scope.label_sources or "not frozen (write the record again before registration)"
    out["labels_layers"] = labels_coverage(ctx, scope.tiles if scope is not None else computed["tiles"])
    out["read"] = read_state(ctx.corpus_root)
    return out


class MeasurementSession:
    """The one registered read: covers the sealed tiles of a verified registration. The store's guard lets their
    labels and CEMS layers through and logs every access with session_id and registration_sha256."""

    roles = frozenset({"DEV"})

    def __init__(self, tiles: Iterable[str], registration: "Registration", session_id: str | None = None):
        if registration is None or not str(getattr(registration, "sha256", "") or ""):
            raise SealError("a measurement session needs a verified registration")
        self._tiles = frozenset(str(t) for t in tiles)
        self.registration = registration
        self.registration_sha256 = str(registration.sha256)
        self.scope_sha256 = str(registration.scope_sha256)
        self.session_id = session_id or f"measure-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"

    def covers(self, tile: str) -> bool:
        return str(tile) in self._tiles

    def __len__(self) -> int:
        return len(self._tiles)


_DENIED: dict[tuple, tuple] = {}


_DENIED_LOCK = threading.Lock()


def denied_codes(corpus_root: str | Path | None, freeze, *, access_root: str | Path | None = None,
                 cfg: Mapping | None = None) -> set[str]:
    """EMSR codes the measurement seal denies (labels.cems.deny_list adds them, so CodeGate refuses them): those of
    every tile it protects - the scope record's tiles (the record's codes and labels.cems._row_codes of their
    manifest rows), the tiles its exclusion rule left out (left_out_tiles) and, for the corpus's own seal, the
    computed confirmation candidates at all times, with or without a record (store.protected_candidates of the freeze
    under the seal defaults and measure.seal of `cfg`) - minus the codes of pilot tiles (docs/dev/MAINLINE_SPEC.md
    3.9: codes shared with pilot tiles stay allowed for the pilot; a code a non-pilot DEV tile shares with the seal,
    e.g. a Kuro Siwo tile of a sealed cluster, stays denied, so labels.cems never fetches or rasterises the
    confirmation activation for it). While a measurement session of this very scope (a verified registration) is
    open for the corpus, only the codes of protected tiles outside the record that no record tile holds stay denied
    (the session covers the record's tiles only). Another access folder (`access_root`, the rehearsals): that
    record's codes only. A malformed record, or a protected set that cannot be computed, raise (the deny-list fails
    closed). Never printed."""
    from ..store import active_measurement_session, protected_candidates
    scope = load_scope(corpus_root, access_root=access_root) if (corpus_root or access_root) else None
    own = corpus_root is not None and not other_access(corpus_root, access_root)
    protected = protected_candidates(freeze, cfg) if own else frozenset()
    if scope is None and not protected:
        return set()
    record = frozenset(scope.tiles) if scope is not None else frozenset()
    settings = tuple((tuple(x["folds"]), tuple(x["datasets"])) for x in _seal_keys(cfg)) if own else ()
    key = (scope.sha256 if scope is not None else "", str(getattr(freeze, "freeze_id", "") or ""),
           exclusion_rule(scope.excluded) if scope is not None else None, scope.unit if scope is not None else "",
           tuple(scope.folds) if scope is not None else (), tuple(scope.datasets) if scope is not None else (),
           own, settings)
    with _DENIED_LOCK:
        cached = _DENIED.get(key) if key[1] else None
    if cached is None:
        from ..labels.cems import normalise_code
        always = (protected | left_out_tiles(freeze, scope)) - record     # raises ScopeError: fail closed
        codes: set[str] = set()
        for raw in (scope.codes if scope is not None else ()):
            try:
                codes.add(normalise_code(raw))
            except ValueError:
                continue
        codes |= tile_codes(freeze, [t for t in record if t in freeze.manifest_by_id])
        always_codes = tile_codes(freeze, [t for t in always if t in freeze.manifest_by_id])
        elsewhere = tile_codes(freeze, [t for t in freeze.tiles(None, "pilot") if t not in record and t not in always])
        cached = (frozenset((codes | always_codes) - elsewhere), frozenset(always_codes - codes - elsewhere))
        if key[1]:
            with _DENIED_LOCK:
                _DENIED[key] = cached
    session = active_measurement_session(corpus_root) if corpus_root is not None else None
    if scope is not None and session is not None and getattr(session, "scope_sha256", None) == scope.sha256 and \
            str(getattr(session, "registration_sha256", "") or ""):
        return set(cached[1])
    return set(cached[0])


def _seal_keys(cfg: Mapping | None) -> list[dict]:
    from ..store import _seal_settings_of
    return _seal_settings_of(cfg)


def measurement_config(cfg: Mapping) -> dict:
    """The sections of the config the registration fixes (CONFIG_SECTIONS: measure, labels.cems, inputs.s1,
    labels.dprime, labels.reference_water, data.chain, labels.derive, inputs.evidence; None for a missing one)."""
    from ..config import get
    return {section: get(cfg, section, None) for section in CONFIG_SECTIONS}


def config_sha256(cfg: Mapping) -> str:
    from ..io import dumps
    return hashlib.sha256(dumps(measurement_config(cfg), indent=None, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Registration:
    """A verified registration (verify_registration). sha256: of the registration file itself."""
    path: str
    sha256: str
    doc_sha256: str
    config_sha256: str
    commit: str
    scope_sha256: str
    timestamp: dict
    registered_at: str
    doc_checked: bool = False
    notes: tuple = ()
    code_id: str = ""
    synthetic: bool = False

    def summary(self) -> dict:
        return {"registration_sha256": self.sha256, "doc_sha256": self.doc_sha256, "doc_checked": self.doc_checked,
                "config_sha256": self.config_sha256, "commit": self.commit, "code_id": self.code_id or None,
                "scope_sha256": self.scope_sha256,
                "external_timestamp": {"kind": self.timestamp.get("kind"), "value": self.timestamp.get("value"),
                                       "token_sha256": self.timestamp.get("token_sha256"), "verified": False},
                "registered_at": self.registered_at, "synthetic": self.synthetic, "notes": list(self.notes)}


SYNTHETIC_TIMESTAMP = "synthetic rehearsal (no external timestamp)"


def seal_commit(repo: str | Path | None = None) -> str | None:
    """The commit the seal binds: HEAD of the checkout `repo` (default the obsflood checkout), with '+dirty' when a
    tracked file changed or an untracked, not ignored Python file lies under obsflood/ (code that would run but is
    in no commit; common.git_commit ignores untracked files); None outside a git checkout or without a commit."""
    import subprocess
    root = Path(repo) if repo is not None else C.REPO_ROOT

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True,
                              timeout=30).stdout
    try:
        head = git("rev-parse", "HEAD").strip()
        tracked = git("status", "--porcelain", "--untracked-files=no").strip()
        loose = [p for p in git("ls-files", "-z", "--others", "--exclude-standard", "--", "obsflood").split("\0")
                 if p.endswith(".py")]
    except (OSError, subprocess.SubprocessError):
        return None
    if not head:
        return None
    return head + ("+dirty" if tracked or loose else "")


def secrets_of(freeze, tiles: Iterable[str], codes: Iterable[str] = ()) -> tuple[set[str], set[str]]:
    """(ids, codes) to keep out of every log line: tile ids and keys, event ids and cluster ids of `tiles`, and the
    EMSR codes (numbers) of `codes` and of their manifest rows."""
    ids: set[str] = set()
    tiles = [str(t) for t in tiles]
    for tile in tiles:
        ids.add(tile)
        key = tile.split("/", 1)[-1]
        if len(key) >= 4:
            ids.add(key)
        row = freeze.manifest_by_id.get(tile) or {}
        if row.get("event_id"):
            ids.add(str(row["event_id"]))
        cluster = str(freeze.cluster_of.get(tile) or "")
        if len(cluster) >= 3:
            ids.add(cluster)
    numbers = set()
    for code in set(codes) | tile_codes(freeze, [t for t in tiles if t in freeze.manifest_by_id]):
        m = re.search(r"(\d+)$", str(code))
        if m:
            numbers.add(str(int(m.group(1))))
    return ids, numbers


class Redactor(logging.Filter):
    """A logging filter replacing sealed ids and EMSR codes in every record by '<sealed>' (it never drops one)."""

    def __init__(self, ids: Iterable[str] = (), codes: Iterable[str] = ()):
        super().__init__()
        ids = sorted({str(i) for i in ids if str(i)}, key=len, reverse=True)
        codes = sorted({str(int(c)) for c in codes if str(c).isdigit()}, key=len, reverse=True)
        self.ids = re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(re.escape(i) for i in ids) + r")(?![A-Za-z0-9_])") \
            if ids else None
        self.codes = re.compile(r"(?<![A-Za-z0-9])EMSR[_ ]?0*(?:" + "|".join(codes) + r")(?!\d)", re.IGNORECASE) \
            if codes else None

    def sub(self, text: str) -> str:
        text = str(text)
        if self.ids is not None:                     # whole ids first (a tile id may hold a code)
            text = self.ids.sub(SEALED_TEXT, text)
        if self.codes is not None:
            text = self.codes.sub(SEALED_TEXT, text)
        return text

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
            clean = self.sub(message)
            if clean != message:
                record.msg, record.args = clean, None
        except Exception:  # noqa: BLE001 - logging must never raise
            pass
        return True


@contextlib.contextmanager
def redacted(ids: Iterable[str] = (), codes: Iterable[str] = ()) -> Iterator[Redactor]:
    """Every handler of the 'obsflood' and the root logger passes its records through a Redactor for the block."""
    from ..console import get_logger
    get_logger()
    filt = Redactor(ids, codes)
    handlers = list(dict.fromkeys(logging.getLogger("obsflood").handlers + logging.getLogger().handlers))
    for handler in handlers:
        handler.addFilter(filt)
    try:
        yield filt
    finally:
        for handler in handlers:
            handler.removeFilter(filt)


def decisions_path(corpus_root: str | Path, access_root: str | Path | None = None) -> Path:
    """DECISIONS.jsonl of a read: <corpus_root>/DECISIONS.jsonl, or next to another access folder (rehearsals)."""
    return access_dir(corpus_root, access_root).parent / DECISIONS


def record_decision(path: str | Path, decision: str, reason: str, **extra: Any) -> None:
    """One line in DECISIONS.jsonl (counts and dataset names only, never a sealed id)."""
    from ..io import append_jsonl, now_iso
    append_jsonl(path, {"date": now_iso(), "decision": decision, "reason": str(reason), **extra})
