"""Stage `posthoc` (E1, exploratory; docs/dev/R15_SPEC.md section 4): where the label-free interval missed on the
confirmation events.

The confirmation read of round 14 (stage `confirm`) is finished and its verdicts stand: this stage changes none of
them and fits nothing. It opens no label; it reads the stored rows of the read, the chip metadata of the two
confirmation sets (which the read exposed) and the event table of the development events, and breaks the result of
check C1 (the two-sided interval, start one pixel) down by what is known about an event without its labels and by
its labelled share. Everything it reports is exploratory: a pattern found here was looked for after the result was
known, and no interval changed on its account can be called confirmed by these events.

Reported per hazard, as counts and means only (no event, cluster or tile name; the names of datasets and of label
sources are not event identifiers):

    by dataset, label source, outer fold, tercile of the predicted share      events, units, covered, coverage,
                                                                              median signed score
    direction of the misses          labelled area above the interval / below it
    units                            units with a miss; coverage with each unit left out in turn (lowest, highest)
    shift against the development    quantiles of the signed score log((A + 1) / (P + 1)) of the confirmation events
    events                           and of the development events read as tested events; the share of confirmation
                                     events outside the development 5 % to 95 % range, by side

The stored rows carry anonymous indices. An index is the rank of the event's name under a hash (confirm.anonymous),
so the names of the scored events of the chip set give the same indices again; when the counts do not agree the
stage reports that it cannot join them and stops.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..console import get_logger, log_table
from ..io import read_json, write_csv
from . import confirm as C
from . import tables as TB
from .core import MissingInput, R12

log = get_logger("r12")
DEFAULTS: dict = {}
QUICK: dict = {}
SYNTHETIC: dict = {}
COLUMNS = ("hazard", "table", "group", "events", "units", "covered", "coverage", "median score")


def score(true, pred) -> np.ndarray:
    return np.log((np.asarray(true, np.float64) + 1.0) / (np.asarray(pred, np.float64) + 1.0))


def attributes(r: R12, cs) -> dict:
    """{anonymous index: {'dataset', 'label_source'}} of the scored events of a confirmation set."""
    from ..core.folds import majority
    rows = C.scored_rows(r, cs)
    by_event: dict[str, list] = {}
    for x in rows:
        by_event.setdefault(str(x["event"]), []).append(x)
    order = sorted(by_event, key=lambda v: hashlib.sha256(str(v).encode()).hexdigest())
    out = {}
    for i, e in enumerate(order):
        chips = by_event[e]
        meta = cs.load(chips[0], [])["meta"]
        out[f"e{i:03d}"] = {"dataset": majority(str(x["dataset"]) for x in chips),
                            "label_source": str(meta.get("label_source") or "(empty)")}
    return out


def breakdown(hazard: str, table: str, rows: Sequence[Mapping], key) -> list:
    groups: dict[str, list] = {}
    for x in rows:
        groups.setdefault(str(key(x)), []).append(x)
    out = []
    for g in sorted(groups):
        sel = groups[g]
        out.append({"hazard": hazard, "table": table, "group": g, "events": len(sel),
                    "units": len({x["unit"] for x in sel}), "covered": int(sum(x["value"] for x in sel)),
                    "coverage": float(np.mean([x["value"] for x in sel])),
                    "median score": float(np.median([x["score"] for x in sel]))})
    return out


def analyse(r: R12, hazard: str, stored: Mapping, attrs: Mapping, dev_scores: np.ndarray) -> tuple[list, list]:
    """(breakdown rows, fact rows) of one hazard."""
    rows = [dict(x) for x in stored["rows"] if x["check"] == "C1" and x["method"] == C.TWO]
    for x in rows:
        x.update(attrs[x["event"]])
        x["score"] = float(score(x["true"], x["pred"]))
        x["share"] = x["pred"] / max(x["pixels"], 1.0)
    cuts = np.quantile([x["share"] for x in rows], [1 / 3, 2 / 3])
    names = ("lowest", "middle", "highest")
    out = breakdown(hazard, "all events", rows, lambda x: "all")
    out += breakdown(hazard, "dataset", rows, lambda x: x["dataset"])
    out += breakdown(hazard, "label source", rows, lambda x: x["label_source"])
    out += breakdown(hazard, "outer fold", rows, lambda x: f"fold {x['fold']}")
    out += breakdown(hazard, "tercile of the predicted share", rows,
                     lambda x: names[int(np.searchsorted(cuts, x["share"], side="right"))])
    out += breakdown(hazard, "hazard in the labels", rows, lambda x: "none" if x["true"] <= 0 else "some")
    missed = [x for x in rows if not x["value"]]
    unit_miss = Counter(x["unit"] for x in missed)
    unit_size = Counter(x["unit"] for x in rows)
    left_out = [float(np.mean([x["value"] for x in rows if x["unit"] != u])) for u in sorted(unit_size)]
    s = np.array([x["score"] for x in rows])
    lo, hi = (np.quantile(dev_scores, [0.05, 0.95]) if dev_scores.size else (np.nan, np.nan))
    q = lambda a, p: float(np.quantile(a, p)) if a.size else float("nan")
    facts = [("events", len(rows)), ("units", len(unit_size)), ("events not covered", len(missed)),
             ("misses with the labelled area above the interval (the map underestimates)", sum(1 for x in missed if x["score"] > 0)),
             ("misses with the labelled area below the interval (the map overestimates)", sum(1 for x in missed if x["score"] <= 0)),
             ("units with a miss", len(unit_miss)), ("most misses in one unit", max(unit_miss.values(), default=0)),
             ("events of the largest unit", max(unit_size.values())),
             ("coverage with one unit left out: lowest", min(left_out) if len(left_out) > 1 else float("nan")),
             ("coverage with one unit left out: highest", max(left_out) if len(left_out) > 1 else float("nan")),
             ("signed score, confirmation events: 5 % quantile", q(s, 0.05)), ("signed score, confirmation events: median", q(s, 0.5)),
             ("signed score, confirmation events: 95 % quantile", q(s, 0.95)),
             ("signed score, development events: 5 % quantile", float(lo)), ("signed score, development events: median", q(dev_scores, 0.5)),
             ("signed score, development events: 95 % quantile", float(hi)),
             ("confirmation events below the development 5 % quantile (share)", float(np.mean(s < lo))),
             ("confirmation events above the development 95 % quantile (share)", float(np.mean(s > hi))),
             ("median labelled share, confirmation events", float(np.median([x["true"] / max(x["pixels"], 1) for x in rows]))),
             ("median predicted share, confirmation events", float(np.median([x["share"] for x in rows])))]
    return out, [{"hazard": hazard, "item": k, "value": v} for k, v in facts]


def run(r: R12, out: Path) -> dict:
    r.stage_settings("posthoc", DEFAULTS)
    s = C.settings(r)
    home = C.folder(r)
    tables, facts, absent = [], [], {}
    for hazard in s["parts"]:
        if not (home / f"DONE_{hazard}.json").is_file():
            absent[hazard] = "the confirmation read of this part is not done"
            continue
        stored = read_json(home / f"rows_{hazard}.json")
        cs = r.chipset(str(stored["info"].get("set") or s["sets"][hazard]))
        if cs is None:
            absent[hazard] = "the confirmation chip set is not on disk"
            continue
        attrs = attributes(r, cs)
        events = {x["event"] for x in stored["rows"]}
        if set(attrs) != events:
            absent[hazard] = (f"{len(attrs)} scored events in the chip set against {len(events)} in the stored rows: "
                              "the anonymous indices cannot be joined")
            continue
        scope = C.scope_of(r, hazard)
        table = TB.Table.load(r.stage_dir("tables") / scope.name)
        dev = score(table.true[table.corpus], table.pred[table.corpus, 0])
        t, f = analyse(r, hazard, stored, attrs, dev)
        tables += t
        facts += f
    if not tables:
        raise MissingInput("no finished confirmation read to look at: " + "; ".join(f"{h}: {w}" for h, w in absent.items()))
    write_csv(out / "breakdown.csv", tables, COLUMNS)
    write_csv(out / "facts.csv", facts)
    for hazard in sorted({x["hazard"] for x in tables}):
        log_table(f"posthoc (exploratory): check C1 on the confirmation events, {hazard} (coverage of the two-sided "
                  "interval; score = log((labelled area + 1) / (predicted area + 1)))",
                  [{k: v for k, v in x.items() if k != "hazard"} for x in tables if x["hazard"] == hazard], max_width=60)
        log_table(f"posthoc (exploratory): {hazard}", [{"item": x["item"], "value": x["value"]} for x in facts
                                                       if x["hazard"] == hazard], max_width=90)
    fact = lambda h, item: next((x["value"] for x in facts if x["hazard"] == h and x["item"] == item), None)
    why = "exploratory, after the result was known; " + "; ".join(
        f"{h}: {fact(h, 'events not covered')} of {fact(h, 'events')} events missed in {fact(h, 'units with a miss')} "
        f"units, {fact(h, 'misses with the labelled area above the interval (the map underestimates)')} above and "
        f"{fact(h, 'misses with the labelled area below the interval (the map overestimates)')} below the interval"
        for h in sorted({x["hazard"] for x in facts})) + (f"; not available: {absent}" if absent else "")
    verdict = r.reported()
    return {"verdict": verdict, "why": why, "checks": {"E1": {"verdict": verdict, "why": why}}, "not_available": absent,
            "stamp": hashlib.sha256(json.dumps([tables, facts], sort_keys=True, default=str).encode()).hexdigest()[:16]}
