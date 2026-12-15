"""Shared pieces of the interval stages (docs/dev/R12_SPEC.md, section 4): the units whose hazard area is certified, the
compact summaries of their scored pixels, and the small statistics every stage of the line uses.

Units. The target of an event is its hazard area A = (hazard pixels among the scored, labelled pixels) x pixel area;
the map's prediction is the sum of the calibrated probabilities x pixel area. A sub-event unit is a group of
`block_chips` neighbouring chips, built deterministically from the chip boxes by recursive bisection along the longer
side of the group (chip order when an event has no boxes); groups with fewer than `min_unit_chips` chips are dropped.

Summaries. A chip of an event is read through a *view* (events.py, calib.py): the outer view with the numbers of the
event's own fold (`target`: what a user gets for an unseen event) and, for every other outer fold g, the inner view
with the numbers of fold g (`training`: what anything fitted "on the training events of fold g" must be given). For
each reading a chip is reduced to

    hist      labelled pixels by label and by bin of the centred logit u (480 bins of width 0.05 on [-12, 12]; u = 0 is
              a bin edge, so the base map u >= 0 is exact; values beyond the limits fall in the end bins)
    n, n1     labelled pixels and hazard pixels
    sp, spq   exact sums of p = sigmoid(u) and of p (1 - p)
    boff,     the maximum-likelihood offset (weak Normal prior, sd 5) of each block of `field_block_px` pixels and its
    bvar      Laplace variance (nan for a block without labelled pixels)
    sp_views  (target reading only) the sum of sigmoid((z_v - cut) / T) for every raw view v, with the cut and the
              temperature of the event's own fold: the members of the ensemble of gate B1

The histograms make every later operation of the line an operation on small arrays: the area under an offset, the
log-loss of an offset, a threshold's counts. Nothing in a summary depends on a number fitted with the event itself:
the cut and the temperature of a reading come from `Calib`, which never saw the event's labels through that view.

Relative widths are taken relative to the point prediction a user holds (predicted area + eps); eps is one pixel, so
that an event without hazard in its labels has a finite score log(0 + eps) - log(prediction + eps).
"""
from __future__ import annotations

import hashlib
import math
import re
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy import stats as st

from ..console import get_logger, progress
from ..io import load_npz, read_json_or, save_npz, sha256_file, write_json
from . import decide as D
from ..learn import data as LD
from . import events as E
from .core import IGNORE, DataProblem, MissingInput

log = get_logger("r12")
OFFSET_LIMIT = 12.0
FIELD_BLOCK_M = 320.0                  # block size of the within-chip offsets kept in the summaries
EPS_PIXELS = 1.0                       # eps of the log-area score, in pixels


# ------------------------------------------------------------------------------------------- hazards and events
def over_hazards(r, stage: str, work: Callable, write: Callable) -> tuple[dict, dict, list]:
    """Run a stage hazard by hazard so that a later hazard can never cost the results of an earlier one.

    `work(scope)` computes one hazard and returns its numbers; `write(done)` writes every output of the stage (CSV,
    figures, JSON) for the hazards finished so far, {hazard name: numbers}. Floods come first and are written before
    burned area starts. An error in the first hazard of the round (floods) is never caught. An error in a later
    hazard is logged with its traceback and recorded; the outputs are then written again from the hazards that did
    finish. Returns (done, failed {hazard name: reason}, labels of the hazards that are not ready)."""
    scopes = E.ready_scopes(r)
    missing = [sc.label for sc in r.scopes() if sc.name not in {x.name for x in scopes}]
    if missing:
        log.warning(f"{stage}: {', '.join(missing)} not ready (base models or calibration unfinished): left out")
    if not scopes:
        raise DataProblem(f"{stage}: no hazard is ready")
    primary = r.scopes()[0].name
    done: dict = {}
    failed: dict = {}
    for scope in scopes:
        if scope.name == primary:
            done[scope.name] = work(scope)
            write(done)
            continue
        try:
            done[scope.name] = work(scope)
            write(done)
        except Exception as exc:  # noqa: BLE001 - a later hazard must not discard the hazards already finished
            log.error(f"{stage} ({scope.name}) failed; the results of {', '.join(k for k in done if k != scope.name) or 'no hazard'} "
                      f"are kept:\n" + "".join(traceback.format_exception(exc))[-3000:])
            failed[scope.name] = f"{type(exc).__name__}: {exc}"[:400]
            done.pop(scope.name, None)
            if done:
                write(done)
    if not done:
        raise DataProblem(f"{stage}: no hazard finished ({failed})")
    return done, failed, missing


def gate_state(r, states: Mapping[str, bool | None], failed: Mapping[str, str], missing: Sequence[str]) -> tuple:
    """(passed, note) of a gate judged per hazard: fail when any judged hazard fails; otherwise undetermined when a
    hazard of the round is not ready or failed (a gate cannot pass on floods alone) or when a hazard is itself
    undetermined; pass only when every hazard of the round passes."""
    note = ""
    if failed or missing or any(sc.name not in states for sc in r.scopes()):
        absent = list(missing) + [f"{k} (failed: {v})" for k, v in failed.items()]
        note = f"not judged on {', '.join(absent) or 'every hazard'}: the gate needs every hazard of the round"
    if any(v is False for v in states.values()):
        return False, note
    if note or not states or any(v is None for v in states.values()):
        return None, note
    return True, note


def load_event(store: E.Store, name: str) -> E.Arrays:
    """The labels and the view logits of an event, and nothing else: only the label arrays of a chip file and the
    logits of its views are decompressed (events.Store.load reads every array of the chip)."""
    ev = store.events[name]
    cs = store.sets.get(ev.set)
    if cs is None:
        raise MissingInput(f"chip set {ev.set!r} of event {name} is not available")
    out = E.Arrays(ev, [], [])
    for cid in ev.chips:
        lab = LD.target(cs.load(cid, keys=["label", "valid"]), "water2")
        path = store.base / "views" / f"{cid}.npz"
        if not path.is_file():
            raise MissingInput(f"{path} missing: the base stage did not export chip {cid}")
        z = load_npz(path, ["z"])["z"].astype(np.float32)
        if z.shape[-2:] != lab.shape:
            raise DataProblem(f"chip {cid}: views {z.shape} do not match the label {lab.shape}")
        out.labels.append(lab)
        out.z.append(z)
    return out


# ------------------------------------------------------------------------------------------- binned logits
@dataclass(frozen=True)
class Bins:
    """Equal-width bins of the centred logit on [-limit, limit]; `per_unit` bins per logit unit (both integers, so
    that 0 is an exact bin edge)."""
    limit: int
    per_unit: int

    @property
    def n(self) -> int:
        return 2 * self.limit * self.per_unit

    @property
    def zero(self) -> int:
        """Index of the first bin of the base map (u >= 0)."""
        return self.limit * self.per_unit

    @property
    def centres(self) -> np.ndarray:
        return -float(self.limit) + (np.arange(self.n) + 0.5) / self.per_unit

    def index(self, u: np.ndarray) -> np.ndarray:
        i = np.floor((np.asarray(u, np.float64) + self.limit) * self.per_unit)
        return np.clip(i, 0, self.n - 1).astype(np.int64)


FINE = Bins(12, 20)
COARSE = Bins(10, 10)
TABLE_OFFSETS = np.linspace(-8.0, 8.0, 65)     # offsets at which the area of a chip is tabulated


def block_hist(u: np.ndarray, lab: np.ndarray, bins: Bins, block: int) -> np.ndarray:
    """(rows of blocks, columns of blocks, 2, bins) counts of the labelled pixels of a chip by block of `block`
    pixels (the last row and column of blocks may be smaller), label and logit bin."""
    h, w = lab.shape
    by, bx = np.arange(h) // block, np.arange(w) // block
    nby, nbx = int(by[-1]) + 1, int(bx[-1]) + 1
    keep = lab != IGNORE
    blk = (by[:, None] * nbx + bx[None, :])[keep]
    idx = (blk * 2 + (lab[keep] == 1)) * bins.n + bins.index(u[keep])
    return np.bincount(idx, minlength=nby * nbx * 2 * bins.n).reshape(nby, nbx, 2, bins.n)


def coarsen(h: np.ndarray, factor: int) -> np.ndarray:
    """Blocks merged `factor` x `factor` (the first two axes of a block histogram)."""
    if factor == 1:
        return h
    h = np.add.reduceat(h, np.arange(0, h.shape[0], factor), axis=0)
    return np.add.reduceat(h, np.arange(0, h.shape[1], factor), axis=1)


def fit_offset_hist(h: np.ndarray, centres: np.ndarray, *, sd: float | np.ndarray = 5.0, mean: float = 0.0,
                    iters: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """(offset, Laplace variance) maximising the likelihood of sigmoid(u + a) for binned data h (..., 2, bins) under
    a Normal(mean, sd) prior, for every leading index at once. Damped Newton on a concave objective (steps clipped
    to 2, offsets to +-12 around the mean); a set without data returns the prior."""
    h0 = np.asarray(h[..., 0, :], np.float64)
    h1 = np.asarray(h[..., 1, :], np.float64)
    n, s1 = h0 + h1, h1.sum(-1)
    prec = 1.0 / np.square(np.broadcast_to(np.asarray(sd, np.float64), s1.shape))
    a = np.full(s1.shape, float(mean))
    for _ in range(iters):
        p = D.sigmoid(centres + a[..., None])
        grad = s1 - (n * p).sum(-1) - (a - mean) * prec
        hess = (n * p * (1.0 - p)).sum(-1) + prec
        step = np.clip(grad / hess, -2.0, 2.0)
        a = np.clip(a + step, mean - OFFSET_LIMIT, mean + OFFSET_LIMIT)
        if not step.size or float(np.max(np.abs(step))) < 1e-6:
            break
    p = D.sigmoid(centres + a[..., None])
    return a, 1.0 / ((n * p * (1.0 - p)).sum(-1) + prec)


def logloss_hist(h: np.ndarray, centres: np.ndarray, a: np.ndarray | float = 0.0) -> np.ndarray:
    """Summed log-loss (nats) of sigmoid(u + a) on binned data h (..., 2, bins), for every leading index."""
    s = centres + np.asarray(a, np.float64)[..., None]
    return (h[..., 1, :] * np.logaddexp(0.0, -s) + h[..., 0, :] * np.logaddexp(0.0, s)).sum(-1)


def field_block_px(size: int, pixel_m: float) -> int:
    """Block size (pixels) of the within-chip offsets of a chip whose shorter side has `size` pixels: 320 m, halved
    until that side holds at least three blocks. Chips of one event may differ in size; each gets its own."""
    block = max(1, int(round(FIELD_BLOCK_M / float(pixel_m))))
    while block > 1 and block > size // 3:
        block //= 2
    return block


# ------------------------------------------------------------------------------------------- the summaries
@dataclass
class Reading:
    """One event read through one view; arrays have one entry per chip (in the order of Event.chips)."""
    event: E.Event
    used_fold: int                         # the outer fold whose cut and temperature were used
    kind: str                              # "target" or "training"
    hist: np.ndarray                       # (C, 2, bins) uint32
    n: np.ndarray                          # (C,) labelled pixels
    n1: np.ndarray                         # (C,) hazard pixels
    sp: np.ndarray                         # (C,) sum of p
    spq: np.ndarray                        # (C,) sum of p (1 - p)
    boff: np.ndarray                       # (C, blocks) block offsets (nan: no data)
    bvar: np.ndarray                       # (C, blocks) their Laplace variances
    sp_views: np.ndarray | None = None     # (C, V) ensemble members (target reading)

    @property
    def pred(self) -> float:
        """Predicted hazard area of the event, in pixels."""
        return float(self.sp.sum())

    @property
    def true(self) -> float:
        """Hazard area of the event in its labels, in pixels."""
        return float(self.n1.sum())

    @property
    def pixels(self) -> float:
        return float(self.n.sum())

    @property
    def total(self) -> np.ndarray:
        """(C, bins) labelled pixels of each chip by logit bin."""
        return self.hist.sum(1)

    def tables(self) -> np.ndarray:
        """(C, offsets) expected hazard pixels of each chip when its logits are shifted by TABLE_OFFSETS."""
        return self.total.astype(np.float64) @ D.sigmoid(FINE.centres[:, None] + TABLE_OFFSETS[None, :])

    def offsets(self) -> tuple[np.ndarray, np.ndarray]:
        """(offset, Laplace variance) of every chip: the maximum-likelihood offset a of sigmoid(u + a) on the chip's
        labelled pixels (weak Normal prior, sd 5). At the maximum the sum of sigmoid(u + a) equals the number of
        hazard pixels, so this is the shift at which the chip's predicted area matches its labelled area."""
        return fit_offset_hist(self.hist, FINE.centres)


class EventUnits:
    """The summaries of every reading of one event."""

    def __init__(self, event: E.Event, k: int, arrays: Mapping[str, np.ndarray]):
        self.event, self.k, self.arrays = event, int(k), arrays

    def _reading(self, i: int, used_fold: int, kind: str) -> Reading:
        a = self.arrays
        return Reading(self.event, used_fold, kind, a["hist"][i], a["n"], a["n1"], a["sp"][i], a["spq"][i],
                       a["boff"][i], a["bvar"][i], a["sp_views"] if kind == "target" else None)

    def target(self) -> Reading:
        return self._reading(0, max(self.event.fold, 0), "target")

    def training(self, g: int) -> Reading:
        """The event as a training event of outer fold g (g is not the event's fold)."""
        if self.event.fold < 0:
            raise ValueError(f"{self.event.name} is a reference event: it has no training reading")
        return self._reading(E.inner_index(self.event.fold, g, self.k), g, "training")


def readings_of(ev: E.Event, cal, k: int, what: str = "all") -> list:
    """The views an event is summarised through: the target reading first, then (what == 'all', corpus events) the
    training reading of every other outer fold in ascending order, i.e. at index events.inner_index(fold, g, k)."""
    views = [cal.target(ev)]
    if what == "all" and ev.fold >= 0:
        views += [cal.training(ev, g) for g in range(k) if g != ev.fold]
    return views


def summarise(a: E.Arrays, views: Sequence, pixel_m: float) -> dict:
    """The summary arrays of an event for the given views (see the module docstring). Every chip is summarised at its
    own size: the block grid follows the chip's shape, and the block arrays are padded with nan to the largest number
    of blocks among the chips of the event."""
    c = len(a)
    if c == 0:
        raise DataProblem(f"event {a.event.name} has no chip")
    blocks = [field_block_px(min(lab.shape), pixel_m) for lab in a.labels]
    nb = max((-(-lab.shape[0] // b)) * (-(-lab.shape[1] // b)) for lab, b in zip(a.labels, blocks))
    r = len(views)
    out = {"hist": np.zeros((r, c, 2, FINE.n), np.uint32), "n": np.zeros(c), "n1": np.zeros(c),
           "sp": np.zeros((r, c)), "spq": np.zeros((r, c)),
           "boff": np.full((r, c, nb), np.nan, np.float32), "bvar": np.full((r, c, nb), np.nan, np.float32),
           "sp_views": np.zeros((c, a.z[0].shape[0]))}
    centres = FINE.centres
    for ci, (lab, z) in enumerate(zip(a.labels, a.z)):
        if z.shape[0] != a.z[0].shape[0]:
            raise DataProblem(f"event {a.event.name}: chips with {z.shape[0]} and {a.z[0].shape[0]} views")
        keep = lab != IGNORE
        out["n"][ci], out["n1"][ci] = int(keep.sum()), int((lab == 1).sum())
        target = views[0]
        zk = z[:, keep].astype(np.float64)
        out["sp_views"][ci] = D.sigmoid((zk - target.cut) / target.temperature).sum(1)
        for ri, view in enumerate(views):
            u = view.u(z)
            p = D.sigmoid(u[keep])
            out["sp"][ri, ci], out["spq"][ri, ci] = p.sum(), (p * (1.0 - p)).sum()
            bh = block_hist(u, lab, FINE, blocks[ci]).reshape(-1, 2, FINE.n)
            out["hist"][ri, ci] = bh.sum(0)
            has = bh.sum((1, 2)) > 0
            off, var = fit_offset_hist(bh[has], centres)
            out["boff"][ri, ci, np.flatnonzero(has)] = off
            out["bvar"][ri, ci, np.flatnonzero(has)] = var
    return out


def _file_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name) + "_" + hashlib.sha256(name.encode()).hexdigest()[:8] + ".npz"


class Units:
    """The on-disk summaries of the events of one hazard (`build` writes them, `open` reads them)."""

    def __init__(self, folder: Path, store: E.Store):
        self.folder, self.store = Path(folder), store

    @staticmethod
    def _stamp(r, scope, store: E.Store, names: Sequence[str], what: str) -> dict:
        return {"calib": sha256_file(r.stage_dir(scope.calib) / "folds.json"),
                "design": sha256_file(r.stage_dir(scope.base) / "design.json"), "events": len(names), "what": what,
                "block_m": FIELD_BLOCK_M, "pixel_m": r.pixel_m, "bins": [FINE.limit, FINE.per_unit],
                "arrays": ["bvar", "boff", "hist", "n", "n1", "sp", "sp_views", "spq"]}

    @classmethod
    def build(cls, r, scope, store: E.Store, cal, folder: Path, *, what: str = "all", stage: str = "") -> "Units":
        """Summarise every event of the scope (corpus and reference events) into `folder`, reusing the files of an
        earlier run when the calibration, the design and the settings are unchanged."""
        folder = Path(folder)
        names = store.names()
        if not names:
            raise DataProblem(f"{scope.name}: the design holds no event")
        stamp = cls._stamp(r, scope, store, names, what)
        fresh = read_json_or(folder / "stamp.json", None) == stamp
        folder.mkdir(parents=True, exist_ok=True)
        todo = [n for n in names if not (fresh and (folder / _file_name(n)).is_file())]
        if todo:
            (folder / "stamp.json").unlink(missing_ok=True)
        for name in progress(todo, desc=f"{stage} ({scope.name}): summarising chips", unit="event"):
            a = load_event(store, name)
            save_npz(folder / _file_name(name), summarise(a, readings_of(a.event, cal, store.k, what), r.pixel_m))
        write_json(folder / "stamp.json", stamp)
        if not todo:
            log.info(f"{stage} ({scope.name}): reusing the chip summaries of {len(names)} events in {folder}")
        return cls(folder, store)

    @classmethod
    def open(cls, r, scope, store: E.Store, folder: Path) -> "Units":
        """The summaries written by an upstream stage; MissingInput when they are absent or stale."""
        folder = Path(folder)
        stamp = read_json_or(folder / "stamp.json", None)
        if stamp is None:
            raise MissingInput(f"{folder} holds no chip summaries: run the stage that writes them (naive or tables) first")
        if stamp != cls._stamp(r, scope, store, store.names(), "all"):
            raise MissingInput(f"the chip summaries in {folder} were built from another calibration or design: run "
                               "the stage that writes them (naive or tables) again")
        return cls(folder, store)

    def load(self, name: str) -> EventUnits:
        path = self.folder / _file_name(name)
        if not path.is_file():
            raise MissingInput(f"{path} missing: the chip summaries of event {name} were not written")
        arrays = load_npz(path)
        arrays.pop("meta", None)
        return EventUnits(self.store.events[name], self.store.k, arrays)


# ------------------------------------------------------------------------------------------- sub-event units
def unit_groups(boxes: np.ndarray, n_chips: int, block_chips: int, min_unit_chips: int = 1) -> list:
    """Chip indices of the sub-event units of an event: groups of `block_chips` neighbouring chips.

    With chip boxes the chips are bisected recursively along the longer side of their centres (the cut leaves a
    multiple of `block_chips` on the first side), which gives compact groups on a regular layout and is deterministic;
    without boxes consecutive chips are grouped. Groups smaller than `min_unit_chips` are dropped."""
    size = max(1, int(block_chips))
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    located = len(boxes) == n_chips and n_chips > 0 and bool(np.isfinite(boxes).all())
    xy = np.round(E.centres_km(boxes), 2) if located else np.c_[np.arange(n_chips, dtype=float), np.zeros(n_chips)]

    def bisect(idx: np.ndarray) -> list:
        if idx.size <= size:
            return [np.sort(idx)]
        span = xy[idx].max(0) - xy[idx].min(0)
        axis = int(span[1] > span[0])
        order = idx[np.lexsort((idx, xy[idx, 1 - axis], xy[idx, axis]))]
        cut = size * math.ceil(math.ceil(idx.size / size) / 2)
        return bisect(order[:cut]) + bisect(order[cut:])

    return [g for g in bisect(np.arange(n_chips))] if n_chips else []


def principal_order(boxes: np.ndarray) -> np.ndarray:
    """Chip indices sorted along the principal axis of the chip centres, with a fixed orientation (ties and
    degenerate layouts by index), so that "one end of the event" is deterministic."""
    xy = E.centres_km(boxes)
    if len(xy) < 2:
        return np.arange(len(xy))
    c = xy - xy.mean(0)
    axis = np.linalg.svd(c, full_matrices=False)[2][0]
    if axis[int(np.argmax(np.abs(axis)))] < 0:
        axis = -axis
    return np.lexsort((np.arange(len(xy)), np.round(c @ axis, 6)))


def kept_units(groups: Sequence[np.ndarray], min_unit_chips: int) -> list:
    return [g for g in groups if g.size >= max(1, int(min_unit_chips))]


def units_of(ev: E.Event, block_chips: int, min_unit_chips: int) -> list:
    return kept_units(unit_groups(ev.boxes, len(ev.chips), block_chips), min_unit_chips)


# ------------------------------------------------------------------------------------------- intervals
def log_score(true, pred, eps: float = EPS_PIXELS):
    """log(true area + eps) - log(predicted area + eps)."""
    return np.log(np.asarray(true, np.float64) + eps) - np.log(np.asarray(pred, np.float64) + eps)


def conformal_quantile(scores, level: float) -> float:
    """The split-conformal quantile of n calibration scores: the ceil((n + 1) level)-th smallest, i.e. the empirical
    quantile at ceil((n + 1) level) / n; +inf when that rank exceeds n (too few scores for the level)."""
    s = np.sort(np.asarray(scores, np.float64).ravel())
    if not np.isfinite(s).all():
        raise ValueError("conformal scores must be finite")
    rank = math.ceil((s.size + 1) * float(level) - 1e-12)
    return float(s[rank - 1]) if 1 <= rank <= s.size else float("inf")


def two_tailed_quantiles(scores, level: float) -> tuple[float, float]:
    """(lower, upper) conformal quantiles of signed scores, (1 - level) / 2 in each tail: the
    floor((n + 1) (1 - level) / 2)-th and the ceil((n + 1) (1 + level) / 2)-th smallest (-inf / +inf when the rank
    falls outside 1..n)."""
    s = np.sort(np.asarray(scores, np.float64).ravel())
    lo_rank = math.floor((s.size + 1) * (1.0 - level) / 2.0 + 1e-12)
    hi_rank = math.ceil((s.size + 1) * (1.0 + level) / 2.0 - 1e-12)
    return (float(s[lo_rank - 1]) if lo_rank >= 1 else float("-inf"),
            float(s[hi_rank - 1]) if hi_rank <= s.size else float("inf"))


def log_interval(pred, lower, upper, total, eps: float = EPS_PIXELS) -> tuple[np.ndarray, np.ndarray]:
    """The area interval [(pred + eps) exp(lower) - eps, (pred + eps) exp(upper) - eps] clipped to [0, total]:
    `lower` and `upper` are bounds on the score log(true + eps) - log(pred + eps)."""
    pred, total = np.asarray(pred, np.float64), np.asarray(total, np.float64)
    with np.errstate(over="ignore"):
        lo = (pred + eps) * np.exp(np.asarray(lower, np.float64)) - eps
        hi = (pred + eps) * np.exp(np.asarray(upper, np.float64)) - eps
    return np.clip(lo, 0.0, total), np.clip(np.nan_to_num(hi, posinf=np.inf), 0.0, total)


def covers(lo, hi, truth) -> np.ndarray:
    """Whether [lo, hi] holds the truth (with a rounding tolerance of one millionth of a pixel)."""
    lo, hi, truth = (np.asarray(v, np.float64) for v in (lo, hi, truth))
    return (lo <= truth + 1e-6) & (truth <= hi + 1e-6)


def relative_width(lo, hi, pred, eps: float = EPS_PIXELS) -> np.ndarray:
    """(hi - lo) / (pred + eps): the width of an interval relative to the point prediction."""
    return (np.asarray(hi, np.float64) - np.asarray(lo, np.float64)) / (np.asarray(pred, np.float64) + eps)


def wilson(k: float, n: float, conf: float = 0.95) -> tuple[float, float]:
    """Wilson score interval of a proportion k / n."""
    if n <= 0:
        return float("nan"), float("nan")
    z = float(st.norm.ppf(0.5 + conf / 2.0))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def coverage(covered) -> dict:
    """{'coverage', 'lo', 'hi', 'n'} of a 0/1 vector over events, with the Wilson 95 % interval."""
    c = np.asarray(covered, bool).ravel()
    lo, hi = wilson(int(c.sum()), c.size)
    return {"coverage": float(c.mean()) if c.size else float("nan"), "lo": lo, "hi": hi, "n": int(c.size)}


def median(x) -> float:
    x = np.asarray(x, np.float64).ravel()
    x = x[~np.isnan(x)]
    return float(np.median(x)) if x.size else float("nan")


def band(level: float, tolerance: float = 0.05) -> tuple[float, float]:
    """The coverage band of the gates: 85 to 95 % at the nominal 90 %, i.e. level -+ 5 points."""
    return float(level) - tolerance, float(level) + tolerance


def in_band(cov: float, level: float, tolerance: float = 0.05) -> bool:
    lo, hi = band(level, tolerance)
    return bool(np.isfinite(cov) and lo - 1e-9 <= cov <= hi + 1e-9)


def assert_cross_fitted(store: E.Store, calibration: Sequence[str], fold: int, tested: Sequence[str] = ()) -> None:
    """The cross-fitting rule of the contract as a run-time check: every calibration event is a corpus event of
    another fold than `fold`, every tested event belongs to `fold`, and no linked group is on both sides."""
    bad = [n for n in calibration if store.events[n].fold == fold or store.events[n].fold < 0]
    if bad:
        raise AssertionError(f"fold {fold}: {len(bad)} calibration events are not training events of the fold")
    wrong = [n for n in tested if store.events[n].fold != fold]
    if wrong:
        raise AssertionError(f"fold {fold}: {len(wrong)} tested events belong to another fold")
    shared = {store.events[n].group for n in calibration} & {store.events[n].group for n in tested}
    if shared or set(calibration) & set(tested):
        raise AssertionError(f"fold {fold}: {len(shared)} linked groups are on both sides of the calibration")


# ------------------------------------------------------------------------------------------- the error model
def interp_tables(tables: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Expected hazard pixels of chips whose logits are shifted by d (..., C): linear interpolation in the tables
    (C, offsets) of Reading.tables (offsets beyond the grid take its end values)."""
    g0, step = float(TABLE_OFFSETS[0]), float(TABLE_OFFSETS[1] - TABLE_OFFSETS[0])
    pos = np.clip((np.asarray(d, np.float64) - g0) / step, 0.0, len(TABLE_OFFSETS) - 1 - 1e-9)
    i = np.floor(pos).astype(np.int64)
    frac = pos - i
    c = np.broadcast_to(np.arange(tables.shape[0]), pos.shape)
    return tables[c, i] * (1.0 - frac) + tables[c, i + 1] * frac


@dataclass(frozen=True)
class Components:
    """The fitted error model logit P(y = 1) = u + a_event + b_chip + s(x). `event` and `chip` are the variances of
    the event effect (around `mean`) and of the chip effect, on the scale of the chips' area-matching offsets
    (Reading.offsets), so the chip effect includes what the within-chip field s does to the area of a whole chip.
    `block` is the variance of the mean of s over a block of `field_block_px` pixels around the chip's offset; it
    describes the field below the chip and is not needed for the area of units made of whole chips."""
    event: float
    chip: float
    block: float
    mean: float = 0.0

    def to_json(self) -> dict:
        return {"event": self.event, "chip": self.chip, "block": self.block, "mean": self.mean}


def simulate_chip_areas(tables: np.ndarray, comp: Components, rng: np.random.Generator, draws: int) -> np.ndarray:
    """(draws, C) hazard pixels of each chip under the error model: one event effect per draw (Normal around the
    model's mean offset), one chip effect per chip and draw, and the area of each chip read from its tabulated
    response to the total shift. The offsets the components were fitted on reproduce the labelled area exactly, so
    the label noise is already in the components and is not added again."""
    c = tables.shape[0]
    a = comp.mean + rng.normal(0.0, math.sqrt(max(comp.event, 0.0)), size=(draws, 1))
    b = rng.normal(0.0, math.sqrt(max(comp.chip, 0.0)), size=(draws, c))
    return interp_tables(tables, a + b)


def log_area_sd(chip_areas: np.ndarray, groups: Sequence[np.ndarray] | None = None, eps: float = EPS_PIXELS,
                floor: float = 1e-3):
    """Standard deviation over draws of log(area + eps): of the event (groups None) or of each group of chips."""
    if groups is None:
        return max(float(np.std(np.log(chip_areas.sum(1) + eps), ddof=1)), floor)
    return np.array([max(float(np.std(np.log(chip_areas[:, g].sum(1) + eps), ddof=1)), floor) for g in groups])


def event_chip_components(off: np.ndarray, var: np.ndarray, event: np.ndarray) -> tuple[float, float, float]:
    """(event variance, chip variance, mean) of chip offsets nested in events, by the method of moments with
    unweighted means: the pooled variance of the offsets within events estimates chip + v, with v the mean
    sampling (Laplace) variance of the offsets, which is subtracted; the variance of the event means estimates
    event + (chip + v) / n_e averaged over events, which is subtracted in turn. nan where a level has no degree of
    freedom; estimates may be negative."""
    off, var = np.asarray(off, np.float64), np.asarray(var, np.float64)
    _, eidx = np.unique(event, return_inverse=True)
    n = np.bincount(eidx).astype(np.float64)
    mean = np.bincount(eidx, off) / n
    dfw = float((n - 1.0).sum())
    if dfw <= 0 or n.size < 2:
        return float("nan"), float("nan"), float(np.mean(mean)) if n.size else float("nan")
    msw = float(np.bincount(eidx, (off - mean[eidx]) ** 2).sum()) / dfw
    return float(np.var(mean, ddof=1) - np.mean(msw / n)), msw - float(var.mean()), float(np.mean(mean))


def nested_stats(off: np.ndarray, var: np.ndarray, chip: np.ndarray, event: np.ndarray) -> dict:
    """Per-event sufficient statistics of the nested analysis of variance of block offsets (see nested_components).
    `off`, `var`: offsets and their sampling variances; `chip`, `event`: integer ids of each offset."""
    off, var = np.asarray(off, np.float64), np.asarray(var, np.float64)
    _, cidx = np.unique(np.c_[event, chip], axis=0, return_inverse=True)
    cidx = cidx.ravel()
    m = np.bincount(cidx).astype(np.float64)
    cmean = np.bincount(cidx, off) / m
    ssw_chip = np.bincount(cidx, (off - cmean[cidx]) ** 2)
    cev = np.zeros(m.size, np.int64)
    cev[cidx] = np.asarray(event, np.int64)
    events, eidx = np.unique(cev, return_inverse=True)
    n = np.bincount(eidx).astype(np.float64)
    emean = np.bincount(eidx, cmean) / n
    return {"events": events, "mean": emean, "chips": n,
            "ssw": np.bincount(eidx, ssw_chip), "dfw": np.bincount(eidx, m - 1.0),
            "sv": np.bincount(np.searchsorted(events, np.asarray(event, np.int64)), var, minlength=events.size),
            "blocks": np.bincount(eidx, m), "ssc": np.bincount(eidx, (cmean - emean[eidx]) ** 2),
            "inv_m": np.bincount(eidx, 1.0 / m)}


def nested_components(s: Mapping[str, np.ndarray], idx: np.ndarray | None = None) -> Components:
    """Method-of-moments variance components of offsets nested as block within chip within event, from the
    statistics of `nested_stats` (optionally of a resample `idx` of the events).

    With m_c blocks in chip c and n_e chips in event e, and unweighted means at each level:

        MSW = sum (a - chip mean)^2 / sum (m_c - 1)                       estimates  block + v
        sum_c (chip mean - event mean)^2 over events                      has mean   sum_e (n_e - 1) chip
                                                                                     + MSW sum_e (n_e - 1) / n_e sum_c 1 / m_c
        variance of the event means                                       estimates  event + mean_e[chip / n_e
                                                                                     + MSW sum_c (1 / m_c) / n_e^2]

    where v is the mean sampling (Laplace) variance of the fitted offsets. The raw variances are corrected for the
    sampling variance of the offsets in two places: v is subtracted from MSW to give the block component, and the
    chip and event levels subtract MSW (block + v) divided by the number of blocks behind each mean, so the noise of
    the fits is never counted as a chip or an event effect. Estimates may be negative (reported as they are; users
    clip at zero)."""
    pick = (lambda x: x) if idx is None else (lambda x: x[idx])
    ssw, dfw, sv, blocks = (pick(s[k]).sum() for k in ("ssw", "dfw", "sv", "blocks"))
    n, mean, ssc, inv_m = (pick(s[k]) for k in ("chips", "mean", "ssc", "inv_m"))
    nan = float("nan")
    msw = ssw / dfw if dfw > 0 else nan
    block = msw - sv / blocks if dfw > 0 else nan
    dfc = (n - 1.0).sum()
    chip = (ssc.sum() - msw * ((n - 1.0) / n * inv_m).sum()) / dfc if dfc > 0 and dfw > 0 else nan
    if n.size > 1 and np.isfinite(chip):
        event = float(np.var(mean, ddof=1)) - float(np.mean(chip / n + msw * inv_m / n ** 2))
    else:
        event = nan
    return Components(float(event), float(chip), float(block), float(np.mean(mean)) if n.size else nan)


def usable_blocks(off: np.ndarray, var: np.ndarray, max_var: float) -> np.ndarray:
    """Blocks (or chips) whose offset is identified: finite and with a Laplace variance of at most `max_var` (a set
    of one class far from the threshold has a flat likelihood; its offset is the prior, not a measurement)."""
    return np.isfinite(off) & np.isfinite(var) & (var <= float(max_var))
