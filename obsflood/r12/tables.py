"""Stage `tables`: the event table of every scope that is ready (docs/dev/R12_SPEC.md section 4).

An event table holds, for every event of a scope with at least one labelled pixel, what the interval methods of the
stage `intervals` need and nothing they must not see:

    per event                 fold, linked group, label source, day, chips, scored pixels N, hazard pixels A
    per event and reading     reading 0 is the target reading (the outer view with the numbers of the event's own
                              fold: what a user gets for an unseen event); reading events.inner_index(fold, g, k) is
                              the event read as a training event of outer fold g. For each: the predicted area
                              P = sum of p, the ambiguity mass sum of p (1 - p), the area of the hard map (u >= 0),
                              the pixels with |u| < 1, and the spread of the predicted hazard share over the chips
    per event                 the areas of the view members (every raw view under the cut and temperature of the
                              event's own fold) and of the flip members (primary scopes), and the spread of the log
                              areas of the view members
    per chip and reading      scored pixels, hazard pixels and predicted area (for the chip-level baseline)

Every descriptor but A is free of labels given the scored pixels: it is what a user of the map can compute. A is
used only as the response of the calibration events and as the truth of the tested ones.

The table of a scope is rebuilt when its design, its calibration or the settings change (the stamp of units.Units).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ..console import get_logger, log_table, progress
from ..io import load_npz, read_json, save_npz, write_json
from . import base as B
from . import calib as CB
from . import decide as D
from . import events as E
from . import units as U
from .core import DataProblem, MissingInput, R12

log = get_logger("r12")
DEFAULTS: dict = {}
QUICK: dict = {}
SYNTHETIC: dict = {}
REVISION = 1


@dataclass
class Table:
    """The event table of one scope (see the module docstring); E events, R = k readings, V view members."""
    scope: str
    hazard: str
    variant: str
    protocol: str
    k: int
    fold_labels: list
    names: list
    fold: np.ndarray                       # (E,) -1 for reference events
    group: list
    source: list
    day: np.ndarray                        # (E,) ordinal day, nan when undated
    chips: np.ndarray                      # (E,)
    pixels: np.ndarray                     # (E,)
    true: np.ndarray                       # (E,)
    pred: np.ndarray                       # (E, R), nan where a reading does not exist
    spq: np.ndarray
    hard: np.ndarray
    margin: np.ndarray
    chip_sd: np.ndarray
    members: np.ndarray                    # (E, V) areas of the view members (nan where an event has fewer views)
    views_sd: np.ndarray                   # (E,) sd of log(member area + eps) over the view members
    flips: np.ndarray                      # (E, 4) areas of the flip members (nan without them)
    chip_ptr: np.ndarray                   # (E + 1,) offsets into the chip arrays
    chip_n: np.ndarray                     # (chips,)
    chip_n1: np.ndarray
    chip_sp: np.ndarray                    # (R, chips)

    ARRAYS = ("fold", "day", "chips", "pixels", "true", "pred", "spq", "hard", "margin", "chip_sd", "members",
              "views_sd", "flips", "chip_ptr", "chip_n", "chip_n1", "chip_sp")
    META = ("scope", "hazard", "variant", "protocol", "k", "fold_labels", "names", "group", "source")

    def __len__(self) -> int:
        return len(self.names)

    @property
    def corpus(self) -> np.ndarray:
        return self.fold >= 0

    def reading(self, fold: int) -> np.ndarray:
        """(E,) the column of every event when it is read for outer fold `fold`: 0 (target) for the events of the
        fold and for reference events, the inner view for the others."""
        col = np.zeros(len(self), np.int64)
        for i, f in enumerate(self.fold):
            if f >= 0 and int(f) != int(fold):
                col[i] = E.inner_index(int(f), int(fold), self.k)
        return col

    def take(self, name: str, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        return getattr(self, name)[np.asarray(rows), np.asarray(cols)]

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        save_npz(folder / "table.npz", {k: getattr(self, k) for k in self.ARRAYS})
        write_json(folder / "table.json", {k: getattr(self, k) for k in self.META})

    @classmethod
    def load(cls, folder: Path) -> "Table":
        folder = Path(folder)
        if not (folder / "table.npz").is_file() or not (folder / "table.json").is_file():
            raise MissingInput(f"{folder} holds no event table: run the stage tables first")
        arrays = load_npz(folder / "table.npz")
        arrays.pop("meta", None)
        return cls(**read_json(folder / "table.json"), **arrays)


def describe(rd: U.Reading) -> dict:
    """The label-free descriptors of one reading of an event (pixels are the scored, labelled pixels)."""
    total = rd.total.astype(np.float64)                     # (C, bins)
    centres = U.FINE.centres
    share = np.divide(rd.sp, rd.n, out=np.zeros_like(rd.sp, dtype=np.float64), where=rd.n > 0)
    has = rd.n > 0
    return {"pred": float(rd.sp.sum()), "spq": float(rd.spq.sum()), "hard": float(total[:, U.FINE.zero:].sum()),
            "margin": float(total[:, np.abs(centres) < 1.0].sum()),
            "chip_sd": float(share[has].std()) if int(has.sum()) > 1 else 0.0}


def flip_areas(base_dir: Path, ev: E.Event, view: CB.View, n_flips: int = len(B.FLIPS)) -> np.ndarray:
    """(flips,) predicted area of the event under each flip member, from the logit histograms of the base stage."""
    weights = D.sigmoid((B.tta_centres() - view.cut) / view.temperature)
    out = np.zeros(n_flips)
    for cid in ev.chips:
        path = Path(base_dir) / "tta" / f"{cid}.npz"
        if not path.is_file():
            return np.full(n_flips, np.nan)
        h = load_npz(path, ["h"])["h"].astype(np.float64)
        if h.shape != (n_flips, weights.size):
            raise DataProblem(f"{path}: flip histograms of shape {h.shape}")
        out += h @ weights
    return out


def build(r: R12, scope, out: Path) -> Table:
    store = E.store_of(r, scope)
    cal = CB.Calib.load(r.stage_dir(scope.calib))
    un = U.Units.build(r, scope, store, cal, out / "units" / scope.name, stage="tables")
    k = store.k
    design = read_json(r.stage_dir(scope.base) / "design.json")
    with_flips = bool(design.get("tta"))
    rows, chips = [], {"n": [], "n1": [], "sp": []}
    views = 0
    for name in progress(store.names(), desc=f"tables ({scope.name}): events", unit="event"):
        eu = un.load(name)
        ev = eu.event
        t = eu.target()
        if t.pixels <= 0:                                   # an event without a labelled pixel has no area to predict
            continue
        per = {key: np.full(k, np.nan) for key in ("pred", "spq", "hard", "margin", "chip_sd")}
        sp = np.full((k, len(t.n)), np.nan)
        readings = [(0, t)] + ([(E.inner_index(ev.fold, g, k), eu.training(g)) for g in range(k) if g != ev.fold]
                               if ev.fold >= 0 else [])
        for col, rd in readings:
            for key, value in describe(rd).items():
                per[key][col] = value
            sp[col] = rd.sp
        members = np.asarray(t.sp_views, np.float64).sum(0)
        views = max(views, members.size)
        flips = flip_areas(r.stage_dir(scope.base), ev, cal.target(ev)) if with_flips and ev.fold >= 0 \
            else np.full(len(B.FLIPS), np.nan)
        rows.append({"name": name, "fold": ev.fold, "group": ev.group, "source": ev.source,
                     "day": np.nan if ev.day is None else float(ev.day), "chips": len(t.n), "pixels": t.pixels,
                     "true": t.true, **per, "members": members, "flips": flips,
                     "views_sd": float(np.log(members + U.EPS_PIXELS).std(ddof=1)) if members.size > 1 else 0.0})
        chips["n"].append(t.n); chips["n1"].append(t.n1); chips["sp"].append(sp)
    if not rows:
        raise DataProblem(f"{scope.name}: no event with a labelled pixel")
    col = lambda key: np.array([x[key] for x in rows], np.float64)
    mem = np.full((len(rows), views), np.nan)
    for i, x in enumerate(rows):
        mem[i, : x["members"].size] = x["members"]
    table = Table(scope.name, scope.hazard, scope.variant, store.protocol, k, list(store.fold_labels),
                  [x["name"] for x in rows], col("fold").astype(np.int64), [x["group"] for x in rows],
                  [x["source"] for x in rows], col("day"), col("chips"), col("pixels"), col("true"),
                  *(np.stack([x[key] for x in rows]) for key in ("pred", "spq", "hard", "margin", "chip_sd")),
                  mem, col("views_sd"), np.stack([x["flips"] for x in rows]),
                  np.concatenate([[0], np.cumsum([len(v) for v in chips["n"]])]).astype(np.int64),
                  np.concatenate(chips["n"]), np.concatenate(chips["n1"]), np.concatenate(chips["sp"], axis=1))
    table.save(out / scope.name)
    return table


def available(r: R12, hazard: str | None = None) -> list:
    """The scopes whose event table is written (primary scopes first), optionally of one hazard."""
    folder = r.stage_dir("tables")
    return [s for s in r.variants() if (folder / s.name / "table.json").is_file()
            and (hazard is None or s.hazard == hazard)]


def run(r: R12, out: Path) -> dict:
    r.stage_settings("tables", DEFAULTS)
    ready = E.ready_variants(r)
    absent = [s.name for s in r.variants() if s.name not in {x.name for x in ready}]
    if absent:
        log.warning(f"tables: scopes without finished base models and calibration (left out): {absent}")
    if not any(s.name == r.scopes()[0].name for s in ready):
        raise MissingInput("the primary flood scope is not ready: run the stages base and calib first")
    done, failed, rows = {}, {}, []
    for scope in ready:
        try:
            t = build(r, scope, out)
        except Exception as exc:  # noqa: BLE001 - a variant scope must not cost the tables of the others
            if scope.name == r.scopes()[0].name:
                raise
            import traceback
            log.error(f"tables ({scope.name}) failed; the other scopes are kept:\n"
                      + "".join(traceback.format_exception(exc))[-2000:])
            failed[scope.name] = f"{type(exc).__name__}: {exc}"[:300]
            for f in ("table.json", "table.npz"):
                (out / scope.name / f).unlink(missing_ok=True)
            continue
        c = t.corpus
        per_fold = [int((t.fold == f).sum()) for f in range(t.k)]
        done[scope.name] = {"events": int(c.sum()), "reference_events": int((~c).sum()), "folds": t.k,
                            "events_per_fold": per_fold, "without_hazard": int((t.true[c] <= 0).sum()),
                            "flip_members": bool(np.isfinite(t.flips[c]).all()) if c.any() else False,
                            "digest": hashlib.sha256(np.nan_to_num(t.pred).tobytes() + t.true.tobytes()
                                                     + np.nan_to_num(t.members).tobytes()).hexdigest()[:16]}
        rows.append({"scope": scope.name, "hazard": scope.hazard, "variant": scope.variant, "folds": t.k,
                     "events": int(c.sum()), "events per fold": str(per_fold), "reference events": int((~c).sum()),
                     "without hazard": done[scope.name]["without_hazard"],
                     "median predicted share": float(np.median(t.pred[c, 0] / t.pixels[c])),
                     "median labelled share": float(np.median(t.true[c] / t.pixels[c]))})
    for stale in (p for p in out.iterdir() if p.is_dir() and p.name != "units" and p.name not in done):
        for f in ("table.json", "table.npz"):                # a scope that is no longer ready keeps no stale table
            (stale / f).unlink(missing_ok=True)
    log_table("tables: event tables", rows, max_width=140)
    from ..io import write_csv
    write_csv(out / "tables.csv", rows)
    return {"status": "done", "why": f"event tables of {len(done)} scopes: {', '.join(done)}"
                                     + (f"; failed: {failed}" if failed else "")
                                     + (f"; not ready: {absent}" if absent else ""),
            "scopes": done, "failed": failed, "not_ready": absent,
            "stamp": str(sorted((n, v["events"], v["folds"], v["digest"]) for n, v in done.items()))}
