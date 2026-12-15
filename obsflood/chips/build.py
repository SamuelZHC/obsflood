"""Building chip sets from a run context (core.run.Run): the corpus tiles, the official benchmarks on their official
splits and the independent 3 m references; the 'chips' command and the pilot rounds call these functions.

    build_set         build one set of kind corpus | bench | external
    wanted_settings   the settings a set of that kind would be built with now
    set_matches       whether a built set was built with those settings
    chip_set_states   (created, chips) of every complete set under the chips root (part of a stage's identity)
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

from ..config import get
from ..core.run import MissingInput, Run

KINDS = ("corpus", "bench", "external")


def _allow_test(item: Mapping) -> bool:
    """Whether the official test splits may be decoded: the item's `allow_official_test` (default: closed)."""
    return bool(item.get("allow_official_test", False))


def wanted_settings(r: Run, kind: str, item: Mapping) -> dict:
    """The settings a chip set of `kind` would be built with now (compared with its set.json)."""
    if kind == "corpus":
        from . import corpus
        return {"corpus": corpus.settings(get(r.cfg, "chips.corpus", {}))}
    if kind == "bench":
        dataset = str(item["dataset"])
        return {"caps": dict(get(r.cfg, f"chips.bench.{dataset}.caps", {}) or {}), "seed": 0,
                "allow_official_test": _allow_test(item)}
    if kind == "external":
        from . import external
        dataset = str(item["dataset"])
        root = r.local.raw_root(dataset, required=False) if r.local is not None else None
        return {"external": external.settings(get(r.cfg, "chips.external", {})), "root": str(root)}
    raise ValueError(f"chips: unknown kind {kind!r} (known {KINDS})")


def set_matches(cs, wanted: Mapping) -> bool:
    """True when the set was built with `wanted` (worker counts aside; a set whose official test splits were opened
    also serves a request without them)."""
    import json

    def norm(d):
        d = json.loads(json.dumps(d, default=str))
        if isinstance(d.get("external"), dict):
            d["external"].pop("workers", None)
        return d
    have, want = norm(dict(cs.info.get("settings") or {})), norm(dict(wanted))
    if "allow_official_test" in want:
        if want["allow_official_test"] and not have.get("allow_official_test"):
            return False
        have.pop("allow_official_test", None)
        want.pop("allow_official_test", None)
    return json.dumps(have, sort_keys=True) == json.dumps(want, sort_keys=True)


def build_set(r: Run, kind: str, name: str, item: Mapping, *, force: bool = False) -> dict:
    """Build the chip set `name` of `kind` under the chips root: {'status': 'built', 'chips', 'splits'}. `item`
    holds `dataset` (bench, external) and `allow_official_test` (bench). MissingInput names what is not there
    (no frozen corpus, no raw dataset)."""
    from . import format as fmt
    if kind == "corpus":
        if r.corpus is None:
            raise MissingInput("no frozen corpus (configs/local_paths.yaml corpus_root with a freeze): "
                               + r.extra.get("corpus_error", "unknown reason"))
        store, freeze = r.corpus
        from . import corpus
        cs = corpus.build(store, freeze, r.cfg, r.chips_root, name, cache_root=r.local.cache_root, force=force)
    elif kind == "bench":
        dataset = str(item["dataset"])
        if r.local is None or r.local.raw_root(dataset, required=False) is None:
            raise MissingInput(f"paths.raw_datasets has no {dataset}")
        from . import bench
        from ..corpus.readers import make_reader
        reader = make_reader(dataset, r.local, r.cfg)
        cs = bench.build(dataset, reader, r.chips_root, name, caps=get(r.cfg, f"chips.bench.{dataset}.caps", {}),
                         allow_test=_allow_test(item), runs_root=r.runs_root, config_digest=r.digest, force=force,
                         cfg=r.cfg)
    elif kind == "external":
        dataset = str(item["dataset"])
        root = r.local.raw_root(dataset, required=False) if r.local is not None else None
        if root is None or not Path(root).exists():
            raise MissingInput(f"paths.raw_datasets.{dataset} is not configured or does not exist")
        from . import external
        s = external.settings(get(r.cfg, "chips.external", {}))
        freeze = r.corpus[1] if r.corpus is not None else None
        if freeze is None and s["require_corpus"]:
            raise MissingInput("the independence rule of the references needs the frozen corpus ("
                               + r.extra.get("corpus_error", "no corpus") + "); set chips.external.require_corpus: "
                               "false to build them unchecked")
        if force:
            import shutil
            shutil.rmtree(r.chips_root / name, ignore_errors=True)
        cs = external.build(dataset, root, r.chips_root, name, r.cfg, cache_root=r.local.cache_root,
                            runs_root=r.runs_root, freeze=freeze, config_digest=r.digest)
    else:
        raise ValueError(f"chips: unknown kind {kind!r} (known {KINDS})")
    assert isinstance(cs, fmt.ChipSet)
    return {"status": "built", "chips": len(cs), "splits": cs.info.get("splits")}


def chip_set_states(r: Run) -> dict:
    """{set name: (created, chips)} of every complete chip set: a rebuilt or new set changes the stages reading it."""
    from ..io import is_done, read_json
    out = {}
    if r.chips_root.is_dir():
        for d in sorted(p for p in r.chips_root.iterdir() if p.is_dir() and is_done(p)):
            try:
                info = read_json(d / "set.json")
                out[d.name] = [info.get("created"), info.get("chips")]
            except (OSError, ValueError):
                out[d.name] = ["unreadable", 0]
    return out


def synthetic_world(r: Run, *, force: bool = False) -> dict:
    """Build (or reuse) the synthetic world of the run under its chips root with the setting `synthetic.world`:
    {set name: path}."""
    from .synthetic import build_world
    return build_world(r.chips_root, r.setting("synthetic.world", {}) or {}, force=force)
