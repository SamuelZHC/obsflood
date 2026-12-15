"""Sensitivity checks added after the held-out read of round 14 (2026-12-09). Development events only.

    python -m obsflood r12 sens --profile full

This is not a stage of the engine: it runs no other stage, so it cannot make a finished stage run again, and it
writes below <run>/pilot/sens/ only (its own log included). It reads the finished stages `base`, `calib` and `tables`
of the flood scope and, for the counts and the scores of burned area, `fbase`, `fcalib` and the burned-area table. It
stops with the list of what is missing when a needed file is absent. No protected set is opened: the chip sets it
reads are those of the development events, as in the stages it reads from.

Parts (`--skip` leaves parts out):

    limit        per hazard: how many development events hold more chips than `r12.scoring.max_chips_per_event`
                 (the chips that carry the inputs, as the stage `base` counts them), and the share of the chips of
                 these events that was scored
    duplicates   chips of the scored set whose footprint repeats that of another scored chip: in all, and inside one
                 event
    score        per hazard: the event score log(A + 1) - log(P + 1) of the target reading by thirds of the predicted
                 share and by thirds of the predicted area (spread, quantiles, coverage of the two-sided interval,
                 misses below and above)
    dedup        floods: the event-level intervals and the stratified Wilson interval after dropping, inside every
                 event, the chips whose footprint repeats an earlier chip of that event
    global       floods: one decision threshold for all collections. The calibration is fitted again with
                 `r12.calib.min_source_events` so large that every label source takes the global cut (the fallback
                 the stage `calib` has always had for a source with few events), the temperature is fitted on the
                 logits centred by that cut, the event table is rebuilt from the stored views, and the event-level
                 intervals and the stratified Wilson interval are computed with the functions of the stages
                 `intervals` and `design`

The arm `collection` (one threshold per collection: the configuration of the study) is recomputed from the stored
event table and chip summaries with the same functions, so that its numbers can be checked against the stages
`intervals` and `design` before the other arms are read.

Files: summary.csv and summary.md (one row per arm, interval and budget), events.csv (one row per development flood
event without its name: label source, fold, areas and, per arm, the interval and whether it holds), limit.csv,
duplicates.json, score.csv, global/calib (the calibration with one cut) and global/flood_gcut (its event table).
"""
from __future__ import annotations

import copy
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..console import add_log_file, get_logger, log_table, progress, remove_log_file
from ..io import read_csv, read_json, touch_done, write_csv, write_json
from . import assisted as A
from . import calib as CB
from . import design as DS
from . import events as E
from . import intervals as IV
from . import methods as M
from . import tables as TB
from . import units as U
from .core import MissingInput, R12, fire_scope, flood_scope

log = get_logger("r12")
PARTS = ("limit", "duplicates", "score", "dedup", "global")
BUDGETS = (50, 100)
EVENT_METHODS = (IV.TWO, IV.T, IV.SYM, IV.AD)
GLOBAL_MIN_EVENTS = 10 ** 9            # more events than any label source has: every source takes the global cut
THIRDS = ("smallest", "middle", "largest")


# ------------------------------------------------------------------------------------------- what must exist
def missing_inputs(r: R12, scope, *, table: bool = True) -> list[str]:
    need = [r.stage_dir(scope.base) / "design.json", r.stage_dir(scope.calib) / "folds.json"]
    if table:
        need += [r.stage_dir("tables") / scope.name / "table.npz", r.stage_dir("tables") / scope.name / "table.json",
                 r.stage_dir("tables") / "units" / scope.name / "stamp.json"]
    return [str(p) for p in need if not p.is_file()]


# ------------------------------------------------------------------------------------------- limit and duplicates
def limit_rows(r: R12, scope) -> dict:
    """Chips per development event against the limit of scored chips: the chips that carry the inputs, counted as
    the stage `base` counts them (core.design.input_rows), and the scored chips of the stored design."""
    from ..core import design as CD
    s = dict(r.setting("base", {}) or {})
    cap = int((r.setting("scoring", {}) or {}).get("max_chips_per_event", 0) or 0)
    cs = r.require_set(scope.corpus)
    inputs = str(s.get("inputs", "change"))
    rows = cs.select(labelled=True)
    kept, rows, _ = CD.input_rows(cs, rows, [inputs], float(s.get("min_coverage", 0.5)))
    if inputs not in kept:
        raise MissingInput(f"{cs.name}: the inputs {inputs!r} are not carried by enough chips")
    available = Counter(str(x["event"]) for x in rows)
    design = read_json(r.stage_dir(scope.base) / "design.json")
    scored = {n: len(e["chips"]) for n, e in design["events"].items() if int(e["fold"]) >= 0}
    absent = sorted(set(scored) - set(available))
    if absent:
        raise MissingInput(f"{scope.name}: {len(absent)} events of the stored design are not in the chip set {cs.name}")
    over = [n for n in scored if cap and available[n] > cap]
    capped = sum(scored[n] for n in over)
    return {"hazard": scope.hazard, "limit": cap, "events": len(scored), "chips_available": int(sum(available[n] for n in scored)),
            "chips_scored": int(sum(scored.values())), "events_above_limit": len(over),
            "chips_of_those_events": int(sum(available[n] for n in over)), "scored_of_those_events": int(capped),
            "median_chips_available": float(np.median([available[n] for n in scored])),
            "median_chips_scored": float(np.median(list(scored.values()))),
            "max_chips_available": int(max(available[n] for n in scored)),
            "events_scored_differently": int(sum(1 for n in scored if scored[n] != (min(available[n], cap) if cap else available[n])))}


def _box_key(box) -> tuple | None:
    b = np.asarray(box, np.float64)
    return tuple(np.round(b, 9).tolist()) if b.shape == (4,) and np.isfinite(b).all() else None


def duplicate_masks(store: E.Store, names: Sequence[str]) -> tuple[dict, dict]:
    """({event: (chips,) bool, True for a chip to keep}, counts). Inside an event a chip is dropped when its footprint
    repeats that of an earlier chip of the event; chips without a footprint are kept."""
    seen_all: Counter = Counter()
    keep, inside = {}, 0
    for name in names:
        ev = store.events[name]
        seen: set = set()
        mask = np.ones(len(ev.chips), bool)
        for i, box in enumerate(ev.boxes):
            key = _box_key(box)
            if key is None:
                continue
            seen_all[key] += 1
            if key in seen:
                mask[i] = False
                inside += 1
            seen.add(key)
        keep[name] = mask
    repeated = {k: v for k, v in seen_all.items() if v > 1}
    counts = {"scored_chips": int(sum(len(store.events[n].chips) for n in names)),
              "chips_with_footprint": int(sum(seen_all.values())),
              "footprints_repeated": len(repeated), "chips_with_a_repeated_footprint": int(sum(repeated.values())),
              "repeats_inside_one_event": int(inside),
              "events_with_a_repeat_inside": int(sum(1 for m in keep.values() if not m.all()))}
    return keep, counts


# ------------------------------------------------------------------------------------------- the arms
def dedup_table(table: TB.Table, keep: Mapping[str, np.ndarray]) -> TB.Table:
    """The event table with the dropped chips taken out of the areas of every reading. Only what the intervals
    without a model read is recomputed (pred, true, pixels, chips and the chip arrays); the descriptors of the
    adaptive interval are left as they were, so that interval is not reported for this arm."""
    pred, true, pixels, chips = table.pred.copy(), table.true.copy(), table.pixels.copy(), table.chips.copy()
    ptr, n, n1, sp = [0], [], [], []
    for i, name in enumerate(table.names):
        a, b = int(table.chip_ptr[i]), int(table.chip_ptr[i + 1])
        m = np.asarray(keep.get(name, np.ones(b - a, bool)), bool)
        if m.size != b - a:
            raise ValueError(f"event {i}: {m.size} footprints for {b - a} chips of the table")
        part = table.chip_sp[:, a:b][:, m]
        n.append(table.chip_n[a:b][m]); n1.append(table.chip_n1[a:b][m]); sp.append(part)
        ptr.append(ptr[-1] + int(m.sum()))
        true[i], pixels[i], chips[i] = n1[-1].sum(), n[-1].sum(), int(m.sum())
        cols = np.isfinite(table.pred[i])
        pred[i, cols] = part[cols].sum(1)
    return replace(table, pred=pred, true=true, pixels=pixels, chips=chips, chip_ptr=np.array(ptr, np.int64),
                   chip_n=np.concatenate(n), chip_n1=np.concatenate(n1), chip_sp=np.concatenate(sp, axis=1))


def subset_reading(rd: U.Reading, keep: np.ndarray) -> U.Reading:
    m = np.asarray(keep, bool)
    return replace(rd, hist=rd.hist[m], n=rd.n[m], n1=rd.n1[m], sp=rd.sp[m], spq=rd.spq[m], boff=rd.boff[m],
                   bvar=rd.bvar[m], sp_views=None if rd.sp_views is None else rd.sp_views[m])


def event_level(table: TB.Table, s: Mapping, level: float, seed: int) -> list:
    """The rows of the stage `intervals` at the main level for the corpus events (candidates only)."""
    rows = IV.run_table(table, s, level, [level], seed, extras=False)["rows"]
    return [x for x in rows if x["set"] == "corpus" and x["method"] in EVENT_METHODS]


def wilson_rows(un: U.Units, names: Sequence[str], level: float, s: Mapping, seed: int, desc: str,
                keep: Mapping[str, np.ndarray] | None = None) -> list:
    """The rows of the stage `design` (stratified Wilson and the Wald interval of the same samples) at BUDGETS."""
    rows = []
    for name in progress(names, desc=desc, unit="event", leave=False):
        rd = un.load(name).target()
        if keep is not None:
            rd = subset_reading(rd, keep[name])
        if rd.pixels <= 0:
            continue
        # the key of the generator is the primary scope in every arm: arms differ by the map, not by the seed
        for x in DS.event_rows(A.frame(rd), list(BUDGETS), int(s["draws"]), level, bool(s["fpc"]), seed, ("flood",)):
            if x["estimator"] in (DS.WILSON, DS.NORMAL):
                rows.append(x)
    return rows


def summarise_arm(arm: str, ev_rows: Sequence[Mapping], pt_rows: Sequence[Mapping], boot: Mapping,
                  adaptive: bool = True) -> list:
    out = []
    for m in EVENT_METHODS:
        part = [x for x in ev_rows if x["method"] == m]
        if not part or (m == IV.AD and not adaptive):
            continue
        c = M.summarise([x["covered"] for x in part], [x["rel_width"] for x in part])
        ter = IV.tercile_of(np.array([x["pred_share"] for x in part]))
        cov = np.array([x["covered"] for x in part], float)
        out.append({"arm": arm, "interval": m, "n": 0, "events": c["events"], "covered_events": int(cov.sum()),
                    "coverage": c["coverage"], "lo": c["lo"], "hi": c["hi"], "interval_of_coverage": "Wilson, events",
                    "half_width": 0.5 * c["width"],
                    **{f"coverage, {t} third of the predicted share": float(cov[ter == i].mean()) if (ter == i).any() else float("nan")
                       for i, t in enumerate(THIRDS)}})
    for x in A.summarise(pt_rows, boot):
        out.append({"arm": arm, "interval": x["estimator"], "n": x["n"], "events": x["events"], "covered_events": "",
                    "coverage": x["coverage"], "lo": x["lo"], "hi": x["hi"], "interval_of_coverage": "bootstrap, events",
                    "half_width": x["half_width"],
                    **{f"coverage, {t} third of the predicted share": x[f"coverage, {name} tercile"]
                       for t, name in zip(THIRDS, IV.TERCILES)}})
    return out


# ------------------------------------------------------------------------------------------- the score by thirds
def score_rows(hazard: str, ev_rows: Sequence[Mapping]) -> list:
    part = [x for x in ev_rows if x["method"] == IV.TWO]
    if not part:
        return []
    true, pred, pixels = (np.array([x[k] for x in part], np.float64) for k in ("true", "pred", "pixels"))
    lo, hi = (np.array([x[k] for x in part], np.float64) for k in ("lo", "hi"))
    cov = np.array([x["covered"] for x in part], bool)
    s = M.score(true, pred, 1.0)
    out = []
    for by, values in (("predicted share", pred / np.maximum(pixels, 1.0)), ("predicted area", pred)):
        ter = IV.tercile_of(values)
        for i, name in enumerate(THIRDS + ("all",)):
            m = np.ones(len(part), bool) if name == "all" else ter == i
            if not m.any():
                continue
            q = lambda p: float(np.quantile(s[m], p))
            out.append({"hazard": hazard, "by": by, "third": name, "events": int(m.sum()), "covered": int(cov[m].sum()),
                        "coverage": float(cov[m].mean()), "score_q05": q(0.05), "score_q25": q(0.25),
                        "score_median": q(0.5), "score_q75": q(0.75), "score_q95": q(0.95),
                        "score_iqr": q(0.75) - q(0.25),
                        "missed_reference_below": int((~cov[m] & (true[m] < lo[m])).sum()),
                        "missed_reference_above": int((~cov[m] & (true[m] > hi[m])).sum()),
                        "smallest_value": float(values[m].min()), "largest_value": float(values[m].max())})
    return out


# ------------------------------------------------------------------------------------------- the run
def _event_table(store: E.Store, arms: Mapping[str, tuple]) -> list:
    """One row per development flood event, without its name: the arms side by side."""
    names = sorted({x["event"] for ev_rows, _ in arms.values() for x in ev_rows})
    out = []
    for i, name in enumerate(names):
        ev = store.events[name]
        row = {"event_number": i, "source": ev.source, "fold": ev.fold, "chips": len(ev.chips)}
        for arm, (ev_rows, pt_rows) in arms.items():
            two = next((x for x in ev_rows if x["event"] == name and x["method"] == IV.TWO), None)
            if two is not None:
                row.update({f"{arm}: pixels": two["pixels"], f"{arm}: reference": two["true"], f"{arm}: predicted": two["pred"],
                            f"{arm}: lower": two["lo"], f"{arm}: upper": two["hi"], f"{arm}: covered": int(two["covered"])})
            for x in pt_rows:
                if x["event"] == name and x["estimator"] == DS.WILSON:
                    row[f"{arm}: Wilson {x['n']} covered"] = x["covered"]
                    row[f"{arm}: Wilson {x['n']} half-width"] = x["half_width"]
        out.append(row)
    return out


def _mean_iou(path: Path) -> float:
    rows = read_csv(path) if path.is_file() else []
    vals = [float(x["iou_source"]) for x in rows if x.get("iou_source") not in (None, "")]
    return float(np.mean(vals)) if vals else float("nan")


def run(r: R12, out: Path, skip: Sequence[str] = ()) -> dict:
    start = time.time()
    skip = set(skip)
    unknown = sorted(skip - set(PARTS))
    if unknown:
        raise ValueError(f"r12 sens --skip: unknown parts {unknown} (known {list(PARTS)})")
    flood, fire = flood_scope(r), fire_scope(r)
    absent = missing_inputs(r, flood)
    if absent:
        raise MissingInput("the flood scope is not complete; missing:\n  " + "\n  ".join(absent))
    level = float((r.setting("units", {}) or {}).get("level", 0.9))
    s_iv = r.stage_settings("intervals", IV.DEFAULTS)
    s_ds = r.stage_settings("design", DS.DEFAULTS)
    result: dict = {"level": level, "parts": [p for p in PARTS if p not in skip], "budgets": list(BUDGETS),
                    "draws": int(s_ds["draws"])}
    store = E.store_of(r, flood)
    corpus = store.names(corpus=True)
    table = TB.Table.load(r.stage_dir("tables") / flood.name)
    units = U.Units.open(r, flood, store, r.stage_dir("tables") / "units" / flood.name)

    # ---- limit
    if "limit" not in skip:
        rows = []
        for scope in (flood, fire):
            if missing_inputs(r, scope, table=False):
                log.warning(f"sens: limit: {scope.name} has no finished base stage; left out")
                continue
            rows.append(limit_rows(r, scope))
        write_csv(out / "limit.csv", rows)
        log_table("sens: development events against the limit of scored chips", rows, max_width=160)
        result["limit"] = rows

    # ---- duplicates
    keep, dup = duplicate_masks(store, corpus)
    if "duplicates" not in skip:
        write_json(out / "duplicates.json", dup)
        log.info("sens: duplicate footprints among the scored flood chips: " + ", ".join(f"{k} {v}" for k, v in dup.items()))
        result["duplicates"] = dup

    # ---- the arm of the study, recomputed from the stored table and summaries
    arms: dict[str, tuple] = {}
    ev_rows = event_level(table, s_iv, level, r.seed)
    pt_rows = wilson_rows(units, corpus, level, s_ds, r.seed, "sens: collection cut, draws")
    arms["collection"] = (ev_rows, pt_rows)
    summary = summarise_arm("collection", ev_rows, pt_rows, r.boot)
    result["mean_event_iou"] = {"collection": _mean_iou(r.stage_dir(flood.calib) / "events.csv")}

    # ---- score by thirds
    if "score" not in skip:
        rows = score_rows("flood", ev_rows)
        if not missing_inputs(r, fire):
            ftable = TB.Table.load(r.stage_dir("tables") / fire.name)
            rows += score_rows("fire", event_level(ftable, s_iv, level, r.seed))
        else:
            log.warning("sens: score: the burned-area table is absent; floods only")
        write_csv(out / "score.csv", rows)
        log_table("sens: the event score by thirds (two-sided interval)", rows, max_width=200)
        result["score"] = rows

    # ---- duplicates removed inside every event
    if "dedup" not in skip:
        if dup["repeats_inside_one_event"] == 0:
            log.info("sens: dedup: no footprint repeats inside an event; the arm equals the arm of the study")
            result["dedup"] = "no repeat inside an event"
        else:
            d_ev = event_level(dedup_table(table, keep), s_iv, level, r.seed)
            d_pt = wilson_rows(units, corpus, level, s_ds, r.seed, "sens: duplicates removed, draws", keep)
            arms["no duplicates"] = (d_ev, d_pt)
            summary += summarise_arm("no duplicates", d_ev, d_pt, r.boot, adaptive=False)

    # ---- one threshold for all collections
    if "global" not in skip:
        cfg = copy.deepcopy(r.cfg)
        cfg.setdefault("r12", {})
        cfg["r12"]["calib"] = {**dict(cfg["r12"].get("calib") or {}), "min_source_events": GLOBAL_MIN_EVENTS}
        rg = replace(r, cfg=cfg, extra={})
        gdir = out / "global"
        scope = replace(flood, name="flood_gcut", calib=str(Path(out.name) / "global" / "calib"))
        if r.stage_dir(scope.calib) != gdir / "calib":
            raise RuntimeError(f"sens: the calibration folder {r.stage_dir(scope.calib)} is not {gdir / 'calib'}")
        (gdir / "calib").mkdir(parents=True, exist_ok=True)
        res = CB.run(rg, gdir / "calib", scope)
        folds = read_json(gdir / "calib" / "folds.json")["folds"]
        loose = [f for f, v in folds.items() if any(abs(c - v["cut_global"]) > 1e-12 for c in v["cuts"].values())]
        if loose:
            raise RuntimeError(f"sens: folds {loose} still hold a cut of their own: the global arm is not global")
        gtable = TB.build(r, scope, gdir)
        gunits = U.Units.open(r, scope, store, gdir / "units" / scope.name)
        g_ev = event_level(gtable, s_iv, level, r.seed)
        g_pt = wilson_rows(gunits, corpus, level, s_ds, r.seed, "sens: global cut, draws")
        arms["global"] = (g_ev, g_pt)
        summary += summarise_arm("global", g_ev, g_pt, r.boot)
        result["mean_event_iou"]["global"] = float((res.get("iou") or {}).get("iou_source", float("nan")))
        ref = read_json(r.stage_dir(flood.calib) / "folds.json")["folds"]
        cuts = [{"fold": f, "global cut": v["cut_global"], "temperature, global": v["temperature"],
                 "temperature, collection": ref[f]["temperature"],
                 **{f"cut of {src}": c for src, c in sorted(ref[f]["cuts"].items())}} for f, v in sorted(folds.items())]
        write_csv(out / "cuts.csv", cuts)
        log_table("sens: decision thresholds (raw logit) per fold", cuts, max_width=200)
        result["cuts"] = cuts

    write_csv(out / "summary.csv", summary)
    write_csv(out / "events.csv", _event_table(store, arms))
    lines = ["| arm | interval | n | events | coverage | 95 % interval | median half-width |", "|---|---|---|---|---|---|---|"]
    for x in summary:
        cov = f"{100 * x['coverage']:.1f}" + (f" ({x['covered_events']}/{x['events']})" if x["covered_events"] != "" else "")
        lines.append(f"| {x['arm']} | {x['interval']} | {x['n'] or '-'} | {x['events']} | {cov} | "
                     f"[{100 * x['lo']:.1f}, {100 * x['hi']:.1f}] | {x['half_width']:.3f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log_table("sens: development flood events, nominal level " + f"{level:.2f}", [
        {"arm": x["arm"], "interval": x["interval"], "n": x["n"], "events": x["events"],
         "coverage": x["coverage"], "lo": x["lo"], "hi": x["hi"], "half-width": x["half_width"]} for x in summary],
              max_width=200)
    log.info("sens: mean event IoU of the map at its cut: " + ", ".join(f"{k} {v:.2f}" for k, v in result["mean_event_iou"].items()))
    result.update({"status": "done", "summary": summary, "minutes": round((time.time() - start) / 60, 2),
                   "why": f"{len(arms)} arms on {len({x['event'] for x in ev_rows})} development flood events"})
    write_json(out / "result.json", result)
    touch_done(out, {"stage": "sens"})
    return result


def main(r: R12, skip: Sequence[str] = (), force: bool = False) -> int:
    out = r.stage_dir("sens")
    if (out / "DONE").is_file() and not force:
        print(f"{out} holds a finished result; --force computes it again (only this folder is written)")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    (out / "DONE").unlink(missing_ok=True)
    handler = add_log_file(out / "sens.log")
    try:
        res = run(r, out, skip)
    except MissingInput as exc:
        log.error(f"sens: stopped, nothing was computed: {exc}")
        return 1
    finally:
        remove_log_file(handler)
    log.info(f"sens: {res['why']}; {res['minutes']} minutes; files in {out}")
    return 0
