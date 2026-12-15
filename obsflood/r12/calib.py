"""Stage `calib` (and `fcalib` for burned area): what is estimated on training events and applied to unseen ones.

For every outer fold f, from the *inner* views of the events of the other folds (models that saw neither those events
nor fold f):

    cut[source]    the single threshold on the raw logit that maximises the mean event IoU of the training events of
                   a label source (the global cut for a source with fewer than `min_source_events` events)
    temperature    T minimising the log-loss of sigmoid((z - cut) / T) on a pixel sample of the training events
                   (`temperature_pixels` per event, drawn from the `max_pixels` kept for the cuts)
    chip prior     mean and standard deviation, over training chips, of the offset a_c that maximises the likelihood
                   of sigmoid(u + a_c) on the chip (u the centred, tempered logit), split into the part between
                   events and the part between chips of one event

Everything downstream works on the *centred logit* u = (z - cut) / T of a `View`: u >= 0 is the base map at its
source threshold, sigmoid(u) its calibrated probability. `Calib.target(event)` gives the view of an unseen event
(outer view, its own fold's numbers); `Calib.training(event, g)` the view of an event used as a training event of
outer fold g (inner view, fold g's numbers).

The stage also reports, on the outer views of the held-out events, what these numbers are worth: the mean event IoU
at the 0.5 decision, at the source cut and at the expected-IoU cut of the calibrated probabilities, and the reliability of the calibrated probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..console import get_logger, log_table, progress
from ..io import read_json, write_csv, write_json
from . import contrast as CT
from . import decide as D
from . import events as E
from . import viz
from .core import IGNORE, DataProblem, MissingInput, R12, Scope, flood_scope, fmt_ci, rng_for

log = get_logger("r12")
DEFAULTS = {"max_pixels": 200000, "temperature_pixels": 20000, "min_source_events": 3, "chip_step": 2, "chip_points": 4000,
            "chips_per_event": 24, "offset_prior_sd": 5.0, "min_class_pixels": 20}
QUICK = {"chips_per_event": 12}
SYNTHETIC = {"max_pixels": 20000, "temperature_pixels": 5000, "chip_step": 1, "chip_points": 800, "chips_per_event": 8, "min_class_pixels": 5}
OFFSET_LIMIT = 12.0


@dataclass(frozen=True)
class View:
    """How to read the logits of one event: which view, and the cut and temperature estimated without the event."""
    view: int
    cut: float
    temperature: float
    fold: int

    def u(self, z: np.ndarray) -> np.ndarray:
        """Centred, tempered logit (H, W) of a chip's views (V, H, W)."""
        if not 0 <= self.view < z.shape[0]:
            raise DataProblem(f"view {self.view} missing (the chip has {z.shape[0]})")
        return (z[self.view].astype(np.float32) - np.float32(self.cut)) / np.float32(self.temperature)


@dataclass(frozen=True)
class FoldCal:
    cuts: Mapping[str, float]
    cut_global: float
    temperature: float
    prior: float
    chip_mean: float
    chip_sd: float
    event_sd: float
    within_sd: float
    events: int

    def cut(self, source: str) -> float:
        return float(self.cuts.get(source, self.cut_global))


class Calib:
    def __init__(self, k: int, folds: Mapping[int, FoldCal]):
        self.k, self.folds = int(k), dict(folds)

    @classmethod
    def load(cls, folder: Path) -> "Calib":
        path = Path(folder) / "folds.json"
        if not path.is_file():
            raise MissingInput(f"{path} missing: run the calibration stage first")
        raw = read_json(path)
        return cls(int(raw["k"]), {int(f): FoldCal(**v) for f, v in raw["folds"].items()})

    def target(self, ev: E.Event) -> View:
        """The view of an unseen event: its outer view with the numbers of its own fold. A reference event (no fold)
        is read with the fold-0 model and that fold's global cut."""
        if ev.fold < 0:
            fc = self.folds[0]
            return View(0, fc.cut_global, fc.temperature, 0)
        fc = self.folds[ev.fold]
        return View(0, fc.cut(ev.source), fc.temperature, ev.fold)

    def training(self, ev: E.Event, g: int) -> View:
        """The view of a corpus event as a training event of outer fold g (g != its own fold)."""
        fc = self.folds[g]
        return View(E.inner_index(ev.fold, g, self.k), fc.cut(ev.source), fc.temperature, g)


# ------------------------------------------------------------------------------------------- small numerics
def fit_offset(u: np.ndarray, y: np.ndarray, mean: float = 0.0, sd: float = 5.0, weight: np.ndarray | None = None,
               iters: int = 50) -> tuple[float, float]:
    """(a, variance) of the posterior mode of the offset a in sigmoid(u + a) for 0/1 labels y, under a Normal
    (mean, sd) prior; `weight` are optional non-negative observation weights. Damped Newton on a concave objective;
    the variance is the inverse curvature at the mode (Laplace). Without observations it returns the prior."""
    u = np.asarray(u, np.float64).ravel()
    y = (np.asarray(y).ravel() > 0).astype(np.float64)
    w = np.ones_like(u) if weight is None else np.asarray(weight, np.float64).ravel()
    var0 = float(sd) ** 2
    if u.size == 0:
        return float(mean), var0
    a = float(mean)
    for _ in range(iters):
        p = D.sigmoid(u + a)
        grad = float(np.sum(w * (y - p))) - (a - mean) / var0
        hess = float(np.sum(w * p * (1.0 - p))) + 1.0 / var0
        step = float(np.clip(grad / hess, -2.0, 2.0))
        a = float(np.clip(a + step, mean - OFFSET_LIMIT, mean + OFFSET_LIMIT))
        if abs(step) < 1e-7:
            break
    p = D.sigmoid(u + a)
    return a, 1.0 / (float(np.sum(w * p * (1.0 - p))) + 1.0 / var0)


def flat(a: E.Arrays, view: int, max_pixels: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """(raw z, y) of the labelled pixels of an event in one view; at most `max_pixels` of them (uniform)."""
    zs, ys = [], []
    for lab, z in zip(a.labels, a.z):
        keep = lab != IGNORE
        zs.append(z[view][keep])
        ys.append(lab[keep])
    z = np.concatenate(zs) if zs else np.zeros(0, np.float32)
    y = np.concatenate(ys) if ys else np.zeros(0, np.uint8)
    if max_pixels and z.size > max_pixels:
        idx = rng.choice(z.size, max_pixels, replace=False)
        z, y = z[idx], y[idx]
    return z.astype(np.float64), y


def nested_sd(values: Sequence[float], groups: Sequence[str]) -> tuple[float, float]:
    """(sd between group means, pooled sd within groups) of values in groups (groups of one count for the first)."""
    v = np.asarray(values, np.float64)
    g = np.asarray(groups)
    means, within, dof = [], 0.0, 0
    for name in np.unique(g):
        x = v[g == name]
        means.append(x.mean())
        within += float(((x - x.mean()) ** 2).sum())
        dof += x.size - 1
    between = float(np.std(means, ddof=1)) if len(means) > 1 else 0.0
    return between, float(np.sqrt(within / dof)) if dof > 0 else 0.0


# ------------------------------------------------------------------------------------------- the stage
def run(r: R12, out: Path, scope: Scope | None = None) -> dict:
    scope = scope or flood_scope(r)
    s = r.stage_settings("calib", DEFAULTS)
    store = E.store_of(r, scope)
    k, seed = store.k, r.seed
    corpus = store.names(corpus=True)
    if len(corpus) < 2 * k:
        raise DataProblem(f"{scope.name}: {len(corpus)} corpus events for {k} folds")
    counts: dict[tuple, D.EventCounts] = {}
    samples: dict[tuple, tuple] = {}
    for name in progress(corpus, desc=f"calib ({scope.name}): training views", unit="event"):
        ev = store.events[name]
        a = store.load(name)
        for f in range(k):
            if f == ev.fold:
                continue
            z, y = flat(a, E.inner_index(ev.fold, f, k), int(s["max_pixels"]), rng_for(seed, "calib", name, f))
            counts[(name, f)] = D.EventCounts(z.astype(np.float32), y)
            keep = rng_for(seed, "calib_t", name, f).choice(z.size, min(int(s["temperature_pixels"]), z.size),
                                                            replace=False)
            samples[(name, f)] = (z[keep].astype(np.float32), y[keep])
    folds: dict[int, dict] = {}
    sources = sorted({store.events[n].source for n in corpus})
    for f in range(k):
        names = [n for n in corpus if store.events[n].fold != f]
        cut_global, _ = D.mean_event_iou_cut([counts[(n, f)] for n in names])
        cuts = {}
        for src in sources:
            own = [counts[(n, f)] for n in names if store.events[n].source == src and counts[(n, f)].pos.size]
            cuts[src] = D.mean_event_iou_cut(own)[0] if len(own) >= int(s["min_source_events"]) else cut_global
        zc = np.concatenate([samples[(n, f)][0].astype(np.float64) - cuts[store.events[n].source] for n in names])
        yc = np.concatenate([samples[(n, f)][1] for n in names])
        folds[f] = {"cuts": cuts, "cut_global": float(cut_global), "temperature": D.fit_temperature(zc, yc),
                    "prior": float(np.mean(yc > 0)), "events": len(names)}
    del counts, samples

    # ---- the chip prior: offsets of training chips, read exactly as a training chip of fold f is read later
    offsets: dict[int, list] = {f: [] for f in range(k)}
    step, n_pts, cap = int(s["chip_step"]), int(s["chip_points"]), int(s["chips_per_event"])
    need = int(s["min_class_pixels"])
    for name in progress(corpus, desc=f"calib ({scope.name}): chip offsets", unit="event"):
        ev = store.events[name]
        a = store.load(name)
        for f in range(k):
            if f == ev.fold:
                continue
            fc = folds[f]
            view = View(E.inner_index(ev.fold, f, k), fc["cuts"][ev.source], fc["temperature"], f)
            rng = rng_for(seed, "chip_prior", name, f)
            taken = 0
            for c in rng.permutation(len(a)):
                lab = a.labels[c][::step, ::step]
                keep = lab != IGNORE
                y = lab[keep]
                if min(int((y == 1).sum()), int((y == 0).sum())) < need:
                    continue
                u = view.u(a.z[c])[::step, ::step][keep]
                if u.size > n_pts:
                    idx = rng.choice(u.size, n_pts, replace=False)
                    u, y = u[idx], y[idx]
                off, _ = fit_offset(u, y, 0.0, float(s["offset_prior_sd"]))
                offsets[f].append((name, off))
                taken += 1
                if taken >= cap:
                    break
    for f in range(k):
        if len(offsets[f]) < 4:
            raise DataProblem(f"{scope.name}, fold {f}: {len(offsets[f])} training chips with both classes")
        vals = [o for _, o in offsets[f]]
        between, within = nested_sd(vals, [n for n, _ in offsets[f]])
        folds[f].update({"chip_mean": float(np.mean(vals)), "chip_sd": float(np.std(vals, ddof=1)),
                         "event_sd": between, "within_sd": within})
    write_json(out / "folds.json", {"k": k, "scope": scope.name, "folds": {str(f): v for f, v in folds.items()}})
    cal = Calib.load(out)

    # ---- what the numbers are worth on the held-out events (outer views)
    rows, rel = [], {"raw": ([], []), "calibrated": ([], [])}
    for name in progress(corpus, desc=f"calib ({scope.name}): held-out events", unit="event"):
        ev = store.events[name]
        a = store.load(name)
        view = cal.target(ev)
        keep = [lab != IGNORE for lab in a.labels]
        y = np.concatenate([lab[m] for lab, m in zip(a.labels, keep)])
        if not (y == 1).any():
            continue
        z = np.concatenate([zz[0][m] for zz, m in zip(a.z, keep)]).astype(np.float64)
        u = (z - view.cut) / view.temperature
        p = D.sigmoid(u)
        t_e, _ = D.expected_iou_cut(p)
        rows.append({"event": name, "source": ev.source, "fold": ev.fold, "pixels": int(y.size),
                     "hazard_share": float(y.mean()), "iou_half": 100 * D.iou_at(z, y, 0.0),
                     "iou_source": 100 * D.iou_at(u, y, 0.0), "iou_expected": 100 * D.iou_at(p, y, t_e),
                     "iou_oracle": 100 * D.best_iou_cut(z, y)[1], "ece_raw": D.calibration_error(D.sigmoid(z), y),
                     "ece_calibrated": D.calibration_error(p, y)})
        idx = rng_for(seed, "reliability", name).choice(y.size, min(2000, y.size), replace=False)
        rel["raw"][0].append(D.sigmoid(z[idx])); rel["raw"][1].append(y[idx])
        rel["calibrated"][0].append(p[idx]); rel["calibrated"][1].append(y[idx])
    write_csv(out / "events.csv", rows)
    col = lambda key: {x["event"]: x[key] for x in rows}
    contrasts = {"source cut - 0.5 decision": CT.paired(col("iou_source"), col("iou_half"), **r.boot),
                 "expected-IoU cut - source cut": CT.paired(col("iou_expected"), col("iou_source"), **r.boot),
                 "expected-IoU cut - 0.5 decision": CT.paired(col("iou_expected"), col("iou_half"), **r.boot),
                 "event oracle cut - source cut (on the scored pixels: not transferable)":
                     CT.paired(col("iou_oracle"), col("iou_source"), **r.boot)}
    log_table(f"calib ({scope.name}): per fold, from the inner views of the training events", [
        {"fold": f, "events": v["events"], "global cut": v["cut_global"], "temperature": v["temperature"],
         "hazard share": v["prior"], "chip offset mean": v["chip_mean"], "sd": v["chip_sd"],
         "sd between events": v["event_sd"], "sd within an event": v["within_sd"]} for f, v in folds.items()],
              max_width=140)
    log_table(f"calib ({scope.name}): source cuts (raw logit)", [
        {"fold": f, **{src: v["cuts"][src] for src in sources}} for f, v in folds.items()], max_width=140)
    log_table(f"calib ({scope.name}): mean event IoU of the held-out events, outer views (points; 95 % event-bootstrap "
              "intervals)", [{"contrast": name, "events": c["n"], "difference": fmt_ci(c)} for name, c in contrasts.items()]
              + [{"contrast": f"level: {key}", "events": len(rows), "difference": f"{np.mean([x[key] for x in rows]):.2f}"}
                 for key in ("iou_half", "iou_source", "iou_expected")], max_width=140)
    viz.paired_forest({name.split(" (")[0]: c for name, c in contrasts.items()}, out / "decision_rules",
                      xlabel="paired difference of the mean event IoU (points)",
                      title=f"Decision rules without labels of the event: {scope.label}")
    curves = {}
    for key, (ps, ys) in rel.items():
        if ps:
            curves[key] = viz.reliability_bins(np.concatenate(ps), np.concatenate(ys))
    if curves:
        viz.reliability(curves, out / "reliability", title=f"Reliability on held-out events: {scope.label}")
    viz.histogram({f"fold {f}": [o for _, o in offsets[f]] for f in range(k)}, out / "chip_offsets",
                  xlabel="offset of a training chip (logit units)", ylabel="chips",
                  title=f"Chip offsets of training events: {scope.label}")
    mean = lambda key: float(np.mean([v[key] for v in folds.values()]))
    return {"status": "done",
            "why": f"{scope.name}: {k} folds; temperature {mean('temperature'):.2f}; chip offset sd {mean('chip_sd'):.2f} "
                   f"(between events {mean('event_sd'):.2f}, within {mean('within_sd'):.2f}); held-out mean event IoU "
                   f"{np.mean([x['iou_source'] for x in rows]):.1f} at the source cut, expected-IoU cut minus source cut "
                   f"{fmt_ci(contrasts['expected-IoU cut - source cut'])}",
            "contrasts": contrasts, "events": len(rows),
            "iou": {key: float(np.mean([x[key] for x in rows])) for key in ("iou_half", "iou_source", "iou_expected")},
            "stamp": str(sorted((f, round(v["temperature"], 4), round(v["cut_global"], 4)) for f, v in folds.items()))}
