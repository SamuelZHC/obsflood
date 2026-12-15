"""Event data of round 12: the chips of an event with their labels, the hazard logits of every view and, when asked
for, the network inputs and the backscatter.

Files (written by the stage `base` of a scope):

    <base>/design.json            events: name -> {source, fold, group, set, chips: [chip ids], boxes: [...]}
    <base>/views/<chip_id>.npz    z (V, H, W) float16: view 0 is the outer view (the model that held the chip's fold
                                  out), view 1 + j the inner view of the j-th other fold (ascending)

Reference events (no fold of their own) carry fold -1; their only view is the fold-0 model (view 0).

A *view* is what makes every later number honest. The outer view of a chip comes from a model that never saw the
chip's event: it is what a user would get for a new event. The inner view `inner_index(f, g, k)` of a chip of fold f
comes from a model that saw neither fold f nor fold g: it is what anything trained "on the training events of outer
fold g" (thresholds, temperatures, priors, the error model, the interval calibration) must be given, so that its inputs
are out-of-sample logits exactly like those it will meet on an event of fold g.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..io import load_npz, read_json, save_npz
from ..learn import channels as ch
from ..learn import data as LD
from .core import IGNORE, DataProblem, MissingInput

Z_LIMIT = 30.0
KM_PER_DEG = 111.32


def inner_index(fold: int, other: int, k: int) -> int:
    """The view index (>= 1) of the inner model that held out `fold` and `other` (other != fold)."""
    if other == fold or not (0 <= other < k and 0 <= fold < k):
        raise ValueError(f"no inner view of fold {fold} with fold {other} of {k}")
    return 1 + (other if other < fold else other - 1)


def save_views(path: Path, z: np.ndarray) -> None:
    z = np.clip(np.asarray(z, np.float32), -Z_LIMIT, Z_LIMIT)
    if z.ndim != 3 or not np.isfinite(z).all():
        raise DataProblem(f"{path.name}: views must be finite (V, H, W), got shape {z.shape}")
    save_npz(path, {"z": z.astype(np.float16)})


def centres_km(boxes: np.ndarray) -> np.ndarray:
    """(n, 2) chip centres in kilometres on a local equirectangular plane."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    lon, lat = 0.5 * (b[:, 0] + b[:, 2]), 0.5 * (b[:, 1] + b[:, 3])
    lat0 = float(np.mean(lat)) if lat.size else 0.0
    return np.c_[(lon - np.mean(lon)) * KM_PER_DEG * np.cos(np.radians(lat0)), (lat - lat0) * KM_PER_DEG]


@dataclass
class Event:
    name: str
    source: str
    fold: int
    group: str
    set: str
    chips: list
    boxes: np.ndarray                      # (n, 4) lon / lat boxes (nan when a chip has no footprint)
    day: int | None = None                 # ordinal day of the post image (median over the chips), when dated

    @classmethod
    def from_json(cls, name: str, raw: Mapping) -> "Event":
        boxes = np.array([[np.nan] * 4 if b is None else b for b in raw["boxes"]], np.float64).reshape(-1, 4)
        return cls(name, str(raw["source"]), int(raw["fold"]), str(raw.get("group", name)), str(raw["set"]),
                   [str(c) for c in raw["chips"]], boxes, None if raw.get("day") is None else int(raw["day"]))

    def to_json(self) -> dict:
        return {"source": self.source, "fold": self.fold, "group": self.group, "set": self.set, "chips": self.chips,
                "day": self.day,
                "boxes": [None if not np.isfinite(b).all() else [float(v) for v in b] for b in self.boxes]}

    @property
    def located(self) -> bool:
        return bool(len(self.boxes) and np.isfinite(self.boxes).all())


@dataclass
class Arrays:
    """The arrays of an event, one entry per chip (in the order of Event.chips)."""
    event: Event
    labels: list                           # (H, W) uint8: 0 background, 1 hazard, 255 unknown
    z: list                                # (V, H, W) float32 raw hazard logits of the views
    alt: list = field(default_factory=list)      # second label set where every chip carries one, else []
    inputs: list = field(default_factory=list)   # (C, H, W) float32 network inputs (normalised), when asked for
    sar: list = field(default_factory=list)      # (C, H, W) float32 dB (post VV, VH first), when asked for

    @property
    def has_hazard(self) -> np.ndarray:
        return np.array([bool((lab == 1).any()) for lab in self.labels])

    def __len__(self) -> int:
        return len(self.labels)


class Store:
    """Reads the design and the arrays of events. `sets`: {set name: ChipSet}."""

    def __init__(self, sets: Mapping, base_dir: Path):
        self.sets, self.base = dict(sets), Path(base_dir)
        path = self.base / "design.json"
        if not path.is_file():
            raise MissingInput(f"{path} missing: run the stage that trains the base models first")
        raw = read_json(path)
        self.k = int(raw["k"])
        self.channels = [str(c) for c in raw.get("channels") or []]
        self.fold_labels = [str(x) for x in raw.get("fold_labels") or []]
        self.protocol = str(raw.get("protocol") or "groups")
        self.events = {name: Event.from_json(name, e) for name, e in raw["events"].items()}

    def names(self, *, corpus: bool | None = None, source: str | None = None, fold: int | None = None) -> list[str]:
        """Event names, sorted; `corpus=True`: events with a fold, `corpus=False`: reference events."""
        return sorted(n for n, e in self.events.items()
                      if (corpus is None or (e.fold >= 0) == corpus)
                      and (source is None or e.source == source) and (fold is None or e.fold == fold))

    def load(self, name: str, *, inputs: bool = False, sar: bool = False) -> Arrays:
        ev = self.events[name]
        cs = self.sets.get(ev.set)
        if cs is None:
            raise MissingInput(f"chip set {ev.set!r} of event {name} is not available")
        out = Arrays(ev, [], [])
        alts = []
        keys = ["label", "valid", "label_alt"]
        if inputs:
            keys += sorted(ch.arrays_needed(self.channels))
        if sar and "sar" not in keys:
            keys.append("sar")
        for cid in ev.chips:
            chip = cs.load(cid, keys)                      # only the arrays asked for are decompressed
            lab = LD.target(chip, "water2")
            vp = self.base / "views" / f"{cid}.npz"
            if not vp.is_file():
                raise MissingInput(f"{vp} missing: the base stage did not export chip {cid}")
            z = load_npz(vp, ["z"])["z"].astype(np.float32)
            if z.shape[-2:] != lab.shape:
                raise DataProblem(f"chip {cid}: views {z.shape} do not match the label {lab.shape}")
            out.labels.append(lab)
            out.z.append(z)
            alts.append(LD.target(chip, "water2", "label_alt") if "label_alt" in chip else None)
            if inputs:
                x = np.nan_to_num(ch.build(chip, self.channels), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                out.inputs.append(x)
            if sar:
                out.sar.append(np.asarray(chip["sar"], np.float32))
        out.alt = alts if alts and all(a is not None for a in alts) else []
        return out


def store_of(r, scope) -> Store:
    """The store of a scope: its corpus set and the reference sets that are built."""
    sets = {}
    for n in (scope.corpus,) + tuple(scope.references):
        cs = r.chipset(str(n))
        if cs is not None:
            sets[str(n)] = cs
    return Store(sets, r.stage_dir(scope.base))


def labelled(lab: np.ndarray) -> np.ndarray:
    return lab != IGNORE


def is_ready(r, scope) -> bool:
    return (r.stage_dir(scope.base) / "design.json").is_file() and (r.stage_dir(scope.calib) / "folds.json").is_file()


def ready_scopes(r) -> list:
    """The primary scopes whose base models and calibration are finished (floods first). The analysis stages loop
    over these; a hazard that is not ready is left out and named in the log by the caller."""
    return [s for s in r.scopes() if is_ready(r, s)]


def ready_variants(r) -> list:
    """Every enabled scope (primary and variant) whose base models and calibration are finished."""
    return [s for s in r.variants() if is_ready(r, s)]
