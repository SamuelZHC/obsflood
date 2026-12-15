"""The frozen manifest: written once before any label is read, verified by SHA-256 on every later read.

Layout (corpus_root/frozen/<freeze_id>/, read-only once written; corpus_root/frozen/CURRENT names the active one):
    manifest.csv   metadata of every tile (schema.MANIFEST_COLUMNS); no label-derived column
    split.csv      tile_id, cluster, role, fold (-1 outside DEV), pilot (1 = in the pilot scope)
    split.json     parameters, salt, clusters, folds (test/cal/train cluster lists), lodo, loro, pilot rule, counts
    exposure.yaml  the exposure record the roles came from
    freeze.json    {"freeze_id", "files": {name: sha256}, "created", "commit", "params", "supersedes"}
freeze_id = the first 12 hex digits of sha256 over the sorted "name sha256" lines. A new freeze never overwrites
an old one; replacing CURRENT needs a reason, appended to corpus_root/DECISIONS.jsonl.

The measurement seal's scope record (corpus_root/access/measurement_seal.json, written by obsflood.measure.seal) is
loaded here for the store's guard: load_measure_seal returns None without a record and raises on a malformed one
(fail closed); Freeze.measure_seal reads it as it is on disk at each access.
"""
from __future__ import annotations

import os
import shutil
import stat
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Mapping

from .io import append_jsonl, git_commit, now_iso, read_csv, read_json, sha256_bytes, sha256_file, write_json
from .schema import MAIN_DATASETS

FROZEN_FILES = ("manifest.csv", "split.csv", "split.json", "exposure.yaml")
REPO_ROOT = Path(__file__).resolve().parents[1]


class FreezeError(RuntimeError):
    """The freeze is missing, changed on disk, or would be overwritten."""


MEASURE_SEAL_FILE = "measurement_seal.json"


def measure_seal_path(corpus_root: str | Path) -> Path:
    """<corpus_root>/access/measurement_seal.json: the scope record of the measurement seal."""
    return Path(corpus_root) / "access" / MEASURE_SEAL_FILE


def load_measure_seal(corpus_root: str | Path | None = None, *, path: str | Path | None = None):
    """The measurement seal's scope record (obsflood.measure.seal.Scope) of a corpus, or of the record file `path`;
    None when there is none. A malformed record or one whose sha256 does not match its codes and tiles raises
    obsflood.measure.seal.ScopeError (fail closed: never an empty seal)."""
    from .measure.seal import load_scope
    if path is None:
        if corpus_root is None:
            return None
        path = measure_seal_path(corpus_root)
    return load_scope(corpus_root, path=path)


def freeze_id_of(hashes: Mapping[str, str]) -> str:
    text = "".join(f"{name} {hashes[name]}\n" for name in sorted(hashes))
    return sha256_bytes(text.encode("utf-8"))[:12]


def frozen_root(corpus_root: str | Path) -> Path:
    return Path(corpus_root) / "frozen"


def current_id(corpus_root: str | Path) -> str | None:
    path = frozen_root(corpus_root) / "CURRENT"
    return path.read_text(encoding="utf-8").strip() if path.is_file() else None


def write_freeze(corpus_root: str | Path, sources: Mapping[str, str | Path], params: Mapping, *,
                 supersede_reason: str | None = None) -> str:
    """Copy the four files into frozen/<id>/, make them read-only, write freeze.json and CURRENT."""
    missing = [n for n in FROZEN_FILES if n not in sources]
    if missing:
        raise FreezeError(f"freeze needs {missing}")
    hashes = {name: sha256_file(sources[name]) for name in FROZEN_FILES}
    fid = freeze_id_of(hashes)
    root = frozen_root(corpus_root)
    target = root / fid
    previous = current_id(corpus_root)
    if previous and previous != fid and not supersede_reason:
        raise FreezeError(f"freeze {previous} is current; a new freeze ({fid}) needs --supersede '<reason>' "
                          "(recorded in DECISIONS.jsonl)")
    if target.is_dir():
        load_freeze(corpus_root, fid)                       # identical content: verify and reuse
    else:
        tmp = root / f".{fid}.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        for name in FROZEN_FILES:
            shutil.copyfile(sources[name], tmp / name)
        record = {"freeze_id": fid, "files": hashes, "created": now_iso(), "commit": git_commit(REPO_ROOT),
                  "params": dict(params), "supersedes": previous if previous != fid else None}
        write_json(tmp / "freeze.json", record)
        for path in tmp.iterdir():
            os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.replace(tmp, target)
    if previous != fid:
        if previous:
            append_jsonl(Path(corpus_root) / "DECISIONS.jsonl",
                         {"date": now_iso(), "decision": f"freeze {fid} replaces {previous}",
                          "reason": supersede_reason})
        (root / "CURRENT").write_text(fid + "\n", encoding="utf-8")
    return fid


@dataclass
class Freeze:
    freeze_id: str
    directory: Path
    record: dict = field(default_factory=dict)
    reserve: object = None                                      # round-3 reserve (obsflood/reserve.py)

    @cached_property
    def reserve_buffer(self) -> tuple[frozenset, dict]:
        """(buffer tiles, counts by reason) of an active reserve (obsflood.reserve.buffer_tiles)."""
        if self.reserve is None or not self.reserve.active:
            return frozenset(), {}
        from .reserve import buffer_tiles
        return buffer_tiles(self.manifest, self.roles, self.reserve, self.pilot)

    @cached_property
    def reserved(self) -> frozenset:
        """Tiles of an active round-3 reserve and its buffer: in no scope, labels refused."""
        if self.reserve is None or not self.reserve.active:
            return frozenset()
        return frozenset(self.reserve.tiles) | self.reserve_buffer[0]

    @property
    def measure_seal(self):
        """The measurement seal's scope record of this freeze's corpus (load_measure_seal: None without one; a
        malformed one raises), read as it is on disk now."""
        return load_measure_seal(self.directory.parents[1])

    @cached_property
    def manifest(self) -> list[dict]:
        return read_csv(self.directory / "manifest.csv")

    @cached_property
    def manifest_by_id(self) -> dict[str, dict]:
        return {r["tile_id"]: r for r in self.manifest}

    @cached_property
    def split_rows(self) -> list[dict]:
        return read_csv(self.directory / "split.csv")

    @cached_property
    def split(self) -> dict:
        return read_json(self.directory / "split.json")

    @cached_property
    def roles(self) -> dict[str, str]:
        return {r["tile_id"]: r["role"] for r in self.split_rows}

    @cached_property
    def cluster_of(self) -> dict[str, str]:
        return {r["tile_id"]: r["cluster"] for r in self.split_rows}

    @cached_property
    def pilot(self) -> set[str]:
        return {r["tile_id"] for r in self.split_rows if str(r.get("pilot", "0")) == "1"}

    def tiles(self, role: str | None = "DEV", scope: str = "dev") -> list[str]:
        """Tiles of a role (None: all) within a scope: 'pilot' (the pilot subset) or 'dev'/'all' (everything). The
        tiles of an active round-3 reserve belong to no scope: every stage that selects tiles through this method
        (build, inputs, labels, qa, folds, evaluation, pilot / study) leaves them out until the reserve is released."""
        out = [t for t, r in self.roles.items() if (role is None or r == role) and t not in self.reserved]
        if scope == "pilot":
            out = [t for t in out if t in self.pilot]
        elif scope not in ("dev", "all"):
            raise FreezeError(f"unknown scope {scope!r} (pilot, dev, all)")
        return sorted(out)

    def splits(self) -> list[str]:
        """Names of every evaluation split: f0..f4, lodo-<dataset>, loro-<continent>."""
        names = [f"f{k}" for k in sorted(self.split.get("folds", {}), key=int)]
        names += [f"lodo-{d}" for d in self.split.get("lodo", {})]
        names += [f"loro-{c}" for c in self.split.get("loro", {})]
        return names

    def partition(self, name: str, scope: str = "dev") -> dict[str, list[str]]:
        """{'train', 'cal', 'test'} tile lists of split `name` ('f0', 'lodo-kurosiwo', 'loro-Europe'), DEV tiles
        only, restricted to `scope`. LODO tests evaluate only the held-out dataset's tiles."""
        if name.startswith("f") and name[1:].isdigit():
            spec = self.split["folds"][name[1:]]
            only = None
        elif name.startswith("lodo-"):
            spec = self.split["lodo"][name[5:]]
            only = name[5:]
        elif name.startswith("loro-"):
            spec = self.split["loro"][name[5:]]
            only = None
        else:
            raise FreezeError(f"unknown split {name!r}")
        allowed = set(self.tiles("DEV", scope))
        clusters = {part: set(spec[part]) for part in ("train", "cal", "test")}
        out: dict[str, list[str]] = {"train": [], "cal": [], "test": []}
        for tile in sorted(allowed):
            c = self.cluster_of[tile]
            for part in ("train", "cal", "test"):
                if c in clusters[part]:
                    if part == "test" and only and not tile.startswith(only + "/"):
                        continue
                    out[part].append(tile)
        return out

    def lodo_datasets(self) -> list[str]:
        return [d for d in MAIN_DATASETS if d in self.split.get("lodo", {})]


def load_freeze(corpus_root: str | Path, freeze_id: str | None = None, *, verify: bool = True) -> Freeze:
    fid = freeze_id or current_id(corpus_root)
    if not fid:
        raise FreezeError(f"no frozen manifest under {frozen_root(corpus_root)}; run "
                          "'python -m obsflood prepare corpus split' and 'python -m obsflood prepare corpus freeze' first")
    directory = frozen_root(corpus_root) / fid
    if not (directory / "freeze.json").is_file():
        raise FreezeError(f"{directory}: no freeze.json")
    record = read_json(directory / "freeze.json")
    if verify:
        for name, digest in record["files"].items():
            path = directory / name
            if not path.is_file() or sha256_file(path) != digest:
                raise FreezeError(f"frozen file {path} is missing or changed (expected sha256 {digest[:12]}...)")
        if freeze_id_of(record["files"]) != fid:
            raise FreezeError(f"{directory}: freeze id does not match its files")
    from .reserve import load_reserve
    reserve = load_reserve(corpus_root)                 # a tampered reserve fails here, closed
    return Freeze(fid, directory, record, reserve)
