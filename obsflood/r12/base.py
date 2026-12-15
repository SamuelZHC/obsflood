"""Stage `base` of a scope: the fold models and the hazard logits of every view (docs/dev/R12_SPEC.md section 2).

With k folds the stage trains k outer models (each holds one fold out) and k (k - 1) / 2 inner models (each holds two
folds out), all with one recipe and one seed, and writes for every scored chip the logits of its outer view and of
its k - 1 inner views. Reference chips are predicted by the fold-0 outer model.

What differs between the scopes of the round (core.variant_scope): the training seed (`r12.seed` + the scope's seed;
the folds do not change with it), the architecture, and the fold protocol (protocols.py). The primary scopes also
write, for every scored chip, the histograms of the outer model's logits under the four flips of the chip
(`tta/<chip>.npz`): the members of the test-time-augmentation interval of the baseline ladder.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from ..console import get_logger, log_table, progress
from ..core import archs, audit, design as DS, score as SC
from ..core.run import file_stamp, set_stamp
from ..io import read_json, write_csv, write_json
from ..learn import channels as ch
from ..learn import data as LD
from ..learn import train as T
from . import decide as D
from . import events as E
from . import protocols as PR
from . import viz
from .core import IGNORE, DataProblem, MissingInput, R12, Scope, flood_scope

log = get_logger("r12")
REVISION = 1


def model_name(held: Sequence[int]) -> str:
    return "hold_" + "_".join(str(int(f)) for f in sorted(held))


TTA_LIMIT, TTA_PER_UNIT = 30, 20                     # histogram of raw logits: [-30, 30] in bins of 0.05
FLIPS = ((), (-1,), (-2,), (-2, -1))                  # the members: as is, left-right, up-down, both


def tta_centres() -> np.ndarray:
    return (np.arange(2 * TTA_LIMIT * TTA_PER_UNIT) + 0.5) / TTA_PER_UNIT - TTA_LIMIT


def tta_hist(z: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Counts of the logits z[keep] in the bins of `tta_centres` (values beyond the limits fall in the end bins)."""
    n = 2 * TTA_LIMIT * TTA_PER_UNIT
    idx = np.clip(np.floor((np.asarray(z, np.float64)[keep] + TTA_LIMIT) * TTA_PER_UNIT), 0, n - 1).astype(np.int64)
    return np.bincount(idx, minlength=n).astype(np.uint32)


class Flipped(torch.nn.Module):
    """A network applied to the flipped input, its logits flipped back."""

    def __init__(self, net, dims):
        super().__init__()
        self.net, self.dims = net, tuple(dims)

    def forward(self, batch):
        if not self.dims:
            return self.net(batch)
        out = self.net({**batch, "x": torch.flip(batch["x"], self.dims)})
        return {**out, "logits": torch.flip(out["logits"], self.dims)}


def _arch(r: R12, s: Mapping, scope: Scope) -> str:
    name = str(scope.arch or s.get("arch", "unet_r50_imagenet"))
    ok, why = archs.available(name, r.local)
    if ok:
        return name
    if name == "unet_r50_imagenet":
        log.warning(f"base: {why}; training unet_r50 from scratch instead (the contract asks for ImageNet weights)")
        return "unet_r50"
    raise MissingInput(f"architecture {name} unavailable: {why}")


def _train(r: R12, cs, rows: Sequence[Mapping], channels, arch: str, out: Path, scope: Scope):
    rec = T.Recipe.from_mapping(r.recipe(dict(scope.recipe)), seed=int(r.setting("seed", 0)) + int(scope.seed))
    if not (out / "model.pt").is_file():
        torch.manual_seed(rec.seed)                        # the initial weights follow the training seed too
    net, prov = archs.build(arch, channels, 2, r.local)
    ds = LD.ChipDataset(cs, rows, channels, "water2", crop=rec.crop or None, train=True, seed=rec.seed)
    summary = T.fit(net, ds, None, rec, out, device=r.device, extra={"network": {**prov, "data": set_stamp(cs)}})
    return net, summary


def _predict(net, cs, rows, channels, r: R12, workers: int, desc: str) -> dict:
    got: dict[str, np.ndarray] = {}
    bar = progress(total=len(rows), desc=desc, unit="chip", leave=False)

    def consume(row, chip, z):
        got[str(row["chip_id"])] = np.asarray(z, np.float32)
        bar.update(1)
    try:
        SC.predict_chips(net, cs, rows, channels, r.device, workers=workers, consume=consume)
    finally:
        bar.close()
    return got


def plan(r: R12, groups: Mapping[str, str], scope: Scope) -> dict:
    """The corpus design of the scope: the chips carrying the inputs, the folds, the scored chips."""
    s = dict(r.setting("base", {}) or {})
    cs = r.require_set(scope.corpus)
    inputs = str(s.get("inputs", "change"))
    rows = cs.select(labelled=True)
    kept, rows, coverage = DS.input_rows(cs, rows, [inputs], float(s.get("min_coverage", 0.5)))
    if inputs not in kept:
        raise DataProblem(f"only {coverage.get(inputs, 0):.0%} of the labelled chips of {cs.name} carry the inputs "
                          f"{inputs!r} (r12.base.min_coverage)")
    cap = int((r.setting("scoring", {}) or {}).get("max_chips_per_event", 0) or 0)
    fset = dict(r.setting("folds", {}) or {})
    index = {x["chip_id"]: x for x in audit.chip_index(cs, cs.name)}
    proto = protocol(r, scope, rows, groups, index)
    if proto.get("drop"):
        rows = [x for x in rows if group_of(x, groups) not in proto["drop"]]
    d = DS.design(cs, groups, int(scope.k), int(fset.get("seed", 0)), cap, rows,
                  balance=str(fset.get("balance", "events")), assign=proto.get("assign"))
    if d["k"] < 3:
        raise DataProblem(f"{cs.name}: {d['groups']} linked groups give {d['k']} folds; inner views need at least 3")
    return {"chipset": cs, "design": d, "channels": ch.expand(DS.INPUTS[inputs]), "coverage": coverage[inputs],
            "index": index, "protocol": proto}


def group_of(row: Mapping, groups: Mapping[str, str]) -> str:
    return str(groups.get(str(row["cluster"]), str(row["cluster"])))


def event_number(name: str) -> int:
    digits = "".join(c for c in str(name) if c.isdigit())
    return int(digits) if digits else 0


def tags(r: R12, rows: Sequence[Mapping], index: Mapping) -> tuple[dict, dict]:
    """({event: label source}, {event: ordinal day or None}) of the events of `rows`. On a synthetic world with
    `r12.variants.synthetic_tags` both are derived from the event number (three sources in turn, one day per event):
    the world carries one label source and no date, and the source and time scopes are to run on it."""
    by_event: dict[str, list] = {}
    for x in rows:
        by_event.setdefault(str(x["event"]), []).append(x)
    if r.synthetic and bool(r.variant_settings()["synthetic_tags"]):
        return ({e: f"source_{event_number(e) % 3}" for e in by_event},
                {e: 730000 + 30 * event_number(e) for e in by_event})
    source = {e: PR.majority([str(x["dataset"]) for x in v]) for e, v in by_event.items()}
    day = {e: PR.median_day([index[str(x["chip_id"])]["day"] for x in v if str(x["chip_id"]) in index])
           for e, v in by_event.items()}
    return source, day


def protocol(r: R12, scope: Scope, rows: Sequence[Mapping], groups: Mapping[str, str], index: Mapping) -> dict:
    """The fold assignment of the scope's protocol ({} for the balanced folds over linked groups), with the label
    source and the day of every event."""
    source, day = tags(r, rows, index)
    out: dict = {"name": scope.protocol, "event_source": source, "event_day": day}
    if scope.protocol == "groups":
        return out
    v = r.variant_settings()
    members: dict[str, set] = {}
    for x in rows:
        members.setdefault(group_of(x, groups), set()).add(str(x["event"]))
    if scope.protocol == "source":
        got = PR.by_source({g: [source[e] for e in sorted(m)] for g, m in members.items()},
                           int(v["source_max_folds"]), int(v["source_min_events"]))
    elif scope.protocol == "time":
        gday = {}
        for g, m in members.items():
            d = [day[e] for e in m if day[e] is not None]
            gday[g] = int(np.median(d)) if d else None
        got = PR.by_time(gday, {g: len(m) for g, m in members.items()}, int(v["time_folds"]))
        got["drop"] = set(got["undated_groups"])
    else:
        raise DataProblem(f"unknown fold protocol {scope.protocol!r}")
    return {**out, **got}


def run(r: R12, out: Path, scope: Scope | None = None) -> dict:
    scope = scope or flood_scope(r)
    s = dict(r.setting("base", {}) or {})
    gdir = r.stage_dir(scope.groups)
    if not (gdir / "groups.json").is_file():
        raise MissingInput(f"the stage {scope.groups} has no groups.json")
    groups = read_json(gdir / "groups.json")
    p = plan(r, groups.get("groups") or {}, scope)
    cs, d, channels, proto = p["chipset"], p["design"], p["channels"], p["protocol"]
    k = d["k"]
    arch = _arch(r, s, scope)
    if proto.get("labels"):
        log.info(f"base ({scope.name}): folds by {scope.protocol}: {proto['events']}"
                 + (f"; {len(proto.get('drop') or ())} linked groups without a date left out" if scope.protocol == "time" else "")
                 + (f"; {proto.get('events_of_another_source', 0)} events sit in a linked group of another source"
                    if scope.protocol == "source" else ""))
    workers = int(s.get("score_workers", 4))
    views = out / "views"
    views.mkdir(parents=True, exist_ok=True)
    held_sets = [(f,) for f in range(k)] + list(combinations(range(k), 2))
    row_fold = {str(x["chip_id"]): f for f in range(k) for x in d["test"][f]}
    all_fold = {}
    for f in range(k):
        test_events = {str(x["event"]) for x in d["test"][f]}
        for x in d["rows"]:
            if str(x["event"]) in test_events:
                all_fold[str(x["chip_id"])] = f
    per_fold = [len({str(x["event"]) for x in d["test"][f]}) for f in range(k)]
    log.info(f"base ({scope.name}): {cs.name}: {len(d['rows'])} chips of {len(d['event_fold'])} events in {k} folds "
             f"(events per fold {per_fold}); {len(held_sets)} models ({arch}, training seed "
             f"{int(r.setting('seed', 0)) + int(scope.seed)}, inputs {channels}); {len(row_fold)} scored chips")

    # ---- train every model (finished ones are reloaded by learn.train.fit)
    summaries, curves = {}, {}
    nets = {}
    for i, held in enumerate(held_sets):
        name = model_name(held)
        log.info(f"base ({scope.name}): model {i + 1}/{len(held_sets)} {name}")
        rows = [x for x in d["rows"] if all_fold[str(x["chip_id"])] not in held]
        if not rows:
            raise DataProblem(f"model {name}: no training chips")
        net, summary = _train(r, cs, rows, channels, arch, out / "models" / name, scope)
        nets[name] = None                                  # reloaded when predicting, one fold at a time
        summaries[name] = {"train_chips": summary["train_chips"], "minutes": round(summary["minutes"], 2),
                           "final_loss": summary["history"][-1]["train_loss"],
                           "stamp": f"{summary['fingerprint']}|{file_stamp(out / 'models' / name / 'model.pt')}"}
        curves[name] = {"loss": [h["train_loss"] for h in summary["history"]],
                        "grad_norm": [h.get("grad_norm", float("nan")) for h in summary["history"]]}
        del net
    viz.model_curves(curves, out / "training_curves", title=f"Base models ({scope.label}): training loss and gradient norm")

    # ---- views of the scored chips, fold by fold
    def load(name):
        net, _ = archs.build(arch, channels, 2, r.local)
        return T.load_model(net, out / "models" / name)
    ident = T.fingerprint({"models": {n: v["stamp"] for n, v in summaries.items()}, "revision": REVISION,
                           "chips": sorted(row_fold)})
    state = read_json(views / "state.json") if (views / "state.json").is_file() else {}
    if state.get("identity") != ident:
        for f in range(k):
            rows = d["test"][f]
            names = [model_name((f,))] + [model_name((f, g)) for g in range(k) if g != f]
            stack = {str(x["chip_id"]): [] for x in rows}
            for name in names:
                got = _predict(load(name), cs, rows, channels, r, workers, f"views fold {f} {name}")
                for cid, z in got.items():
                    stack[cid].append(z)
            for cid, zs in stack.items():
                if len(zs) != k:
                    raise DataProblem(f"chip {cid}: {len(zs)} of {k} views predicted")
                E.save_views(views / f"{cid}.npz", np.stack(zs))
        write_json(views / "state.json", {"identity": ident})
    else:
        log.info(f"base ({scope.name}): views of the corpus chips reused")

    # ---- test-time augmentation: the outer model under the four flips, as histograms over the labelled pixels
    tta = bool(s.get("tta", True)) and scope.variant == "main"
    if tta:
        tdir = out / "tta"
        tdir.mkdir(parents=True, exist_ok=True)
        tstate = read_json(tdir / "state.json") if (tdir / "state.json").is_file() else {}
        if tstate.get("identity") != ident:
            for f in range(k):
                rows = d["test"][f]
                hists = {str(x["chip_id"]): [] for x in rows}
                keeps: dict[str, np.ndarray] = {}
                net = load(model_name((f,)))
                for dims in FLIPS:
                    got = _predict(Flipped(net, dims), cs, rows, channels, r, workers,
                                   f"flips fold {f} {'x'.join(str(v) for v in dims) or 'none'}")
                    for cid, z in got.items():
                        if cid not in keeps:
                            keeps[cid] = LD.target(cs.load(cid, ["label", "valid"]), "water2") != IGNORE
                        hists[cid].append(tta_hist(z, keeps[cid]))
                for cid, hs in hists.items():
                    from ..io import save_npz
                    save_npz(tdir / f"{cid}.npz", {"h": np.stack(hs)})
            write_json(tdir / "state.json", {"identity": ident, "flips": [list(v) for v in FLIPS]})
        else:
            log.info(f"base ({scope.name}): flip histograms reused")

    # ---- reference chips: the fold-0 outer model
    ref_events: dict[str, dict] = {}
    cap = int((r.setting("scoring", {}) or {}).get("max_chips_per_event", 0) or 0)
    seed = int((r.setting("folds", {}) or {}).get("seed", 0))
    for ref_name in scope.references:
        rcs = r.chipset(str(ref_name))
        if rcs is None:
            log.warning(f"base: reference set {ref_name} is not built; its events are left out")
            continue
        rows = [x for x in r.reference_rows(rcs)]
        kept, rows, _ = DS.input_rows(rcs, rows, [str(s.get("inputs", "change"))], 0.0) if rows else ([], [], {})
        from ..core.folds import cap_rows
        rows = cap_rows(rows, cap, seed)
        if not rows:
            log.warning(f"base: reference set {ref_name}: no chip carries the inputs")
            continue
        rid = T.fingerprint({"model": summaries[model_name((0,))]["stamp"], "set": set_stamp(rcs),
                             "chips": sorted(str(x["chip_id"]) for x in rows), "revision": REVISION})
        mark = views / f"ref_{ref_name}.json"
        if not (mark.is_file() and read_json(mark).get("identity") == rid):
            got = _predict(load(model_name((0,))), rcs, rows, channels, r, workers, f"views {ref_name}")
            for cid, z in got.items():
                E.save_views(views / f"{cid}.npz", z[None])
            write_json(mark, {"identity": rid})
        index = {x["chip_id"]: x for x in audit.chip_index(rcs, str(ref_name))}
        ref_groups = groups.get("reference_groups") or {}
        for x in rows:
            e = str(x["event"])
            ev = ref_events.setdefault(e, {"source": str(ref_name), "fold": -1, "group": ref_groups.get(e, e),
                                           "set": str(ref_name), "chips": [], "boxes": []})
            ev["chips"].append(str(x["chip_id"]))
            ev["boxes"].append(index[str(x["chip_id"])]["box"])

    # ---- the design file
    index = p["index"]
    events: dict[str, dict] = {}
    for f in range(k):
        for x in d["test"][f]:
            e = str(x["event"])
            ev = events.setdefault(e, {"source": proto["event_source"].get(e, d["event_dataset"][e]), "fold": f,
                                       "group": d["event_group"][e], "set": cs.name, "chips": [], "boxes": [],
                                       "day": proto["event_day"].get(e)})
            if ev["fold"] != f:
                raise DataProblem(f"event {e} is scored in folds {ev['fold']} and {f}")
            ev["chips"].append(str(x["chip_id"]))
            ev["boxes"].append(index[str(x["chip_id"])]["box"])
    overlap = sorted(set(events) & set(ref_events))
    if overlap:
        raise DataProblem(f"events named in the corpus and in a reference set: {overlap[:5]}")
    write_json(out / "design.json", {"k": k, "corpus": cs.name, "channels": channels, "arch": arch,
                                     "scope": scope.name, "hazard": scope.hazard, "variant": scope.variant,
                                     "seed": int(r.setting("seed", 0)) + int(scope.seed), "protocol": scope.protocol,
                                     "fold_labels": list(proto.get("labels") or []), "tta": tta,
                                     "events": {**events, **ref_events}})

    # ---- a first look: event IoU at z >= 0, outer against inner views
    store = E.Store({cs.name: cs}, out)
    rows_out = []
    for e in progress(sorted(events), desc="base scores", unit="event", leave=False):
        a = store.load(e)
        y = np.concatenate([lab.ravel() for lab in a.labels])
        known = y != IGNORE
        z = np.concatenate([zz.reshape(zz.shape[0], -1) for zz in a.z], axis=1)[:, known]
        y = y[known]
        if not (y == 1).any():                             # no hazard among the scored pixels: IoU is undefined
            continue
        outer = D.iou_at(z[0], y, 0.0)
        inner = float(np.nanmean([D.iou_at(z[v], y, 0.0) for v in range(1, z.shape[0])]))
        rows_out.append({"event": e, "source": events[e]["source"], "fold": events[e]["fold"],
                         "chips": len(a.labels), "water_share": float(y.mean()) if y.size else float("nan"),
                         "iou_outer": 100 * outer, "iou_inner": 100 * inner})
    write_csv(out / "events.csv", rows_out)
    write_csv(out / "models.csv", [{"model": n, **{k_: v for k_, v in m.items() if k_ != "stamp"}}
                                   for n, m in summaries.items()])
    io, ii = (np.array([x[key] for x in rows_out], float) for key in ("iou_outer", "iou_inner"))
    by_source = {}
    for x in rows_out:
        by_source.setdefault(x["source"], []).append(x["iou_outer"])
    log_table("base: mean event IoU at the 0.5 decision", [
        {"label source": src, "events": len(v), "IoU outer": float(np.nanmean(v))} for src, v in sorted(by_source.items())],
              max_width=110)
    viz.histogram({"outer view": io[np.isfinite(io)], "inner views": ii[np.isfinite(ii)]}, out / "event_iou",
                  xlabel="Event IoU at the 0.5 decision (points)", title="Base models: event IoU by view")
    return {"status": "done", "why": f"{len(held_sets)} models, {len(events)} corpus events and {len(ref_events)} "
                                     f"reference events with views; mean event IoU {np.nanmean(io):.1f} (outer), "
                                     f"{np.nanmean(ii):.1f} (inner) over the {len(rows_out)} events with hazard in "
                                     "their scored pixels",
            "models": len(held_sets), "k": k, "arch": arch, "events": len(events), "reference_events": len(ref_events),
            "iou_outer": float(np.nanmean(io)), "iou_inner": float(np.nanmean(ii)),
            "inner_minus_outer": float(np.nanmean(ii - io)), "input_coverage": p["coverage"],
            "events_per_fold": per_fold, "fold_labels": list(proto.get("labels") or []), "variant": scope.variant,
            "stamp": T.fingerprint({"views": ident, "events": sorted(events), "refs": sorted(ref_events)})}
