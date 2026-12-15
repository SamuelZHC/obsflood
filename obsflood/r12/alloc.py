"""Two checks added after the held-out read of round 14 (2026-12-09, after `sens`). Development events only.

    python -m obsflood r12 alloc --profile full

Like `sens`, this is not a stage of the engine: it runs no stage, so it cannot make a finished stage run again, and
it writes below <run>/pilot/alloc/ only (its own log included). It reads the event summaries of the finished stage
`tables` for the flood scope and, when they exist, for the burned-area scope. No protected set is opened, no model is
run, nothing is fitted. It stops with the list of what is missing when a needed file is absent.

Parts (`--skip` leaves one out):

    allocation   The study gives each of the two map strata half of the n reference points (`labels.allocate`).
                 Here the share of the points placed in the mapped-hazard stratum is varied: 0.50 (the study), 0.30,
                 0.15, and the share of that stratum among the scored pixels (proportional allocation). A stratum
                 keeps at least MIN_POINTS points when it holds that many pixels, and a stratum smaller than its
                 share is taken whole, the rest going to the other. Every event is drawn `r12.design.draws` times at
                 every budget; the stratified Wilson interval (the form of the study) and the Wald interval are
                 computed from the same samples with the functions of the stage `design`. The arm `equal` uses the
                 allocation and the generator of that stage, so that its numbers can be checked against it before
                 the other arms are read. Reported per hazard, allocation, interval and budget: mean draw coverage
                 with its bootstrap interval over events, the median half-width relative to the predicted area, the
                 share of events with fewer than three quarters of their draws covered, the coverage by thirds of
                 the predicted share and, against the arm `equal` on the same events, the median ratio of the
                 half-widths and the share of events whose interval is narrower.
    mass         The predicted area of an event is P = (1 - eta) A + phi (N - A), with A the reference area, N the
                 scored pixels, 1 - eta the mean probability of the map on reference-hazard pixels and phi its mean
                 probability on reference-background pixels. Both are read here from the histograms of the
                 calibrated logit by reference label that the stage `tables` stores (probabilities at the bin
                 centres). Reported per hazard, by thirds of the predicted share and for all events: the medians of
                 the reference share A / N, of phi, of 1 - eta and of the part of P that lies on reference
                 background, the median score log(A + 1) - log(P + 1), the coverage of the two-sided event-level
                 interval and its misses below and above; and the rank correlation of phi with the reference share
                 over the events. If phi does not fall with the reference share, the part of P on background does
                 not shrink with the hazard, which is the reading given for the misses of that interval on the
                 lower side.

Files: allocation.csv and mass.csv (the tables above), allocation_events.csv and mass_events.csv (one row per event
without its name), summary.md, result.json, alloc.log.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy import stats as st

from ..console import add_log_file, get_logger, log_table, progress, remove_log_file
from ..io import touch_done, write_csv, write_json
from . import assisted as A
from . import decide as D
from . import design as DS
from . import events as E
from . import intervals as IV
from . import labels as L
from . import methods as M
from . import sens as S
from . import tables as TB
from . import units as U
from .core import MissingInput, R12, fire_scope, flood_scope, rng_for

log = get_logger("r12")
PARTS = ("allocation", "mass")
BUDGETS = (50, 100)
MIN_POINTS = 2
EQUAL = "equal"
ALLOCATIONS = ((EQUAL, 0.5), ("0.30 in the mapped hazard", 0.30), ("0.15 in the mapped hazard", 0.15),
               ("proportional", None))
THIRDS = S.THIRDS


# ------------------------------------------------------------------------------------------- allocation
def take_for(n: int, sizes: Sequence[int], share: float | None) -> tuple[int, int]:
    """Points of the mapped-hazard stratum and of the rest for a budget of n: `share` of the points to the mapped
    hazard (None: its share of the pixels), at least MIN_POINTS in a stratum that holds that many pixels, a stratum
    smaller than its share taken whole and the rest given to the other."""
    n_map, n_rest = int(sizes[0]), int(sizes[1])
    n = min(int(n), n_map + n_rest)
    if share is None:
        share = n_map / max(n_map + n_rest, 1)
    first = int(round(n * float(share)))
    first = max(first, min(MIN_POINTS, n_map))                   # the mapped hazard keeps its minimum
    first = min(first, n_map, n - min(MIN_POINTS, n_rest, n))    # ... and leaves the minimum of the rest
    first = max(first, n - n_rest, 0)                            # the rest cannot take more than it holds
    return first, n - first


def draw_with(fr: A.Frame, take: Sequence[int], draws: int, rng: np.random.Generator) -> A.Points:
    """`assisted.draw` with the points per stratum given."""
    u, y, chip = [], [], []
    for h in (0, 1):
        cell = np.searchsorted(fr.cum[h], A.distinct(rng, fr.sizes[h], int(take[h]), draws), side="right")
        u.append(fr.cell_u[h][cell]); y.append(fr.cell_y[h][cell]); chip.append(fr.cell_chip[h][cell])
    return A.Points(np.concatenate(u, 1), np.concatenate(y, 1), np.concatenate(chip, 1).astype(np.int64),
                    (int(take[0]), int(take[1])))


def interval_rows(fr: A.Frame, n: int, pts: A.Points, level: float, fpc: bool) -> list:
    """The records of `design.event_rows` for the stratified Wilson and the Wald interval of one set of draws."""
    take, points = pts.take, int(sum(pts.take))
    y = [pts.y[:, : take[0]], pts.y[:, take[0]:]]
    hits = [v.sum(1) for v in y]
    est, lo, hi = DS.stratified_wilson(hits, take, fr.sizes, level, fpc=fpc)
    area = lambda v: np.clip(v * fr.pixels, 0.0, fr.pixels)
    rows = [A._row(fr, DS.WILSON, n, points, area(est), area(lo), area(hi))]
    est, lo, hi = L.stratified(y, fr.sizes, level)
    rows.append(A._row(fr, DS.NORMAL, n, points, est, np.clip(lo, 0.0, fr.pixels), np.clip(hi, 0.0, fr.pixels)))
    return [{**x, "points_mapped": int(take[0]), "points_rest": int(take[1])} for x in rows]


def allocation_rows(un: U.Units, names: Sequence[str], scope_name: str, level: float, s: Mapping, seed: int) -> list:
    rows = []
    draws, fpc = int(s["draws"]), bool(s["fpc"])
    for name in progress(names, desc=f"alloc ({scope_name}): draws", unit="event", leave=False):
        rd = un.load(name).target()
        if rd.pixels <= 0:
            continue
        fr = A.frame(rd)
        for n in BUDGETS:
            for label, share in ALLOCATIONS:
                if label == EQUAL:                             # the allocation and the generator of the stage design
                    pts = A.draw(fr, n, draws, rng_for(seed, "design", scope_name, fr.name, n))
                else:
                    pts = draw_with(fr, take_for(n, fr.sizes, share), draws,
                                    rng_for(seed, "alloc", scope_name, fr.name, n, label))
                rows += [{**x, "allocation": label, "mapped_share": fr.sizes[0] / max(fr.pixels, 1.0)}
                         for x in interval_rows(fr, n, pts, level, fpc)]
    return rows


def summarise_allocation(hazard: str, rows: Sequence[Mapping], boot: Mapping) -> list:
    out = []
    ref = {(x["event"], x["estimator"], x["n"]): x for x in rows if x["allocation"] == EQUAL}
    for label, _ in ALLOCATIONS:
        part = [x for x in rows if x["allocation"] == label]
        for x in A.summarise(part, boot):
            sel = [y for y in part if y["estimator"] == x["estimator"] and y["n"] == x["n"]]
            pair = [(y["half_width"], ref[(y["event"], y["estimator"], y["n"])]["half_width"]) for y in sel
                    if (y["event"], y["estimator"], y["n"]) in ref]
            ratio = np.array([a / b for a, b in pair if np.isfinite(a) and np.isfinite(b) and b > 0])
            out.append({"hazard": hazard, "allocation": label, "interval": x["estimator"], "n": x["n"],
                        "events": x["events"], "coverage": x["coverage"], "lo": x["lo"], "hi": x["hi"],
                        "half_width": x["half_width"], "events_below_three_quarters": x["events_below"],
                        **{f"coverage, {t} third of the predicted share": x[f"coverage, {name} tercile"]
                           for t, name in zip(THIRDS, IV.TERCILES)},
                        "mean points in the mapped hazard": float(np.mean([y["points_mapped"] for y in sel])),
                        "draws without an interval": x["no_interval"],
                        "median half-width relative to equal": float(np.median(ratio)) if ratio.size else float("nan"),
                        "events narrower than equal": float((ratio < 1.0).mean()) if ratio.size else float("nan")})
    return out


# ------------------------------------------------------------------------------------------- probability mass
def mass_of(rd: U.Reading) -> dict:
    """phi, 1 - eta and the parts of the predicted area of one reading, from its histograms (bin centres)."""
    hist = np.asarray(rd.hist, np.float64)                       # (chips, label 0 / 1, bins of the calibrated logit)
    p = D.sigmoid(U.FINE.centres)
    n0, n1 = float(hist[:, 0].sum()), float(hist[:, 1].sum())
    p0, p1 = float((hist[:, 0] * p).sum()), float((hist[:, 1] * p).sum())
    nan = float("nan")
    return {"pixels": n0 + n1, "true": n1, "pred": float(np.sum(rd.sp)), "pred_binned": p0 + p1,
            "phi": p0 / n0 if n0 > 0 else nan, "hit": p1 / n1 if n1 > 0 else nan,
            "background_part": p0 / (p0 + p1) if p0 + p1 > 0 else nan}


def mass_rows(hazard: str, un: U.Units, names: Sequence[str], ev_rows: Sequence[Mapping]) -> tuple[list, list]:
    """(table by thirds of the predicted share, one row per event without its name)."""
    two = {x["event"]: x for x in ev_rows if x["method"] == IV.TWO}
    events = []
    for name in progress(names, desc=f"alloc ({hazard}): probability mass", unit="event", leave=False):
        rd = un.load(name).target()
        if rd.pixels <= 0 or name not in two:
            continue
        m, t = mass_of(rd), two[name]
        events.append({"hazard": hazard, **m, "reference_share": m["true"] / m["pixels"],
                       "predicted_share": m["pred"] / m["pixels"],
                       "score": float(M.score(np.array([m["true"]]), np.array([m["pred"]]), 1.0)[0]),
                       "covered": int(bool(t["covered"])), "below": int(m["true"] < t["lo"] and not t["covered"]),
                       "above": int(m["true"] > t["hi"] and not t["covered"])})
    if not events:
        return [], []
    col = lambda key: np.array([x[key] for x in events], np.float64)
    ter = IV.tercile_of(col("predicted_share"))
    med = lambda v: float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")
    table = []
    for i, name in enumerate(THIRDS + ("all",)):
        m = np.ones(len(events), bool) if name == "all" else ter == i
        if not m.any():
            continue
        table.append({"hazard": hazard, "third of the predicted share": name, "events": int(m.sum()),
                      "median reference share": med(col("reference_share")[m]), "median phi": med(col("phi")[m]),
                      "median 1 - eta": med(col("hit")[m]),
                      "median part of P on reference background": med(col("background_part")[m]),
                      "median score": med(col("score")[m]), "coverage, two-sided": float(col("covered")[m].mean()),
                      "missed below": int(col("below")[m].sum()), "missed above": int(col("above")[m].sum()),
                      "median binned P over P": med((col("pred_binned") / np.maximum(col("pred"), 1e-9))[m])})
    ok = np.isfinite(col("phi")) & (col("true") > 0)
    rho = st.spearmanr(col("phi")[ok], col("reference_share")[ok]) if ok.sum() >= 3 else None
    table.append({"hazard": hazard, "third of the predicted share": "rank correlation of phi with the reference share",
                  "events": int(ok.sum()), "median phi": float(rho.statistic) if rho is not None else float("nan")})
    order = np.argsort(col("predicted_share"), kind="stable")
    return table, [{"event_number": j, **{k: v for k, v in events[i].items()}} for j, i in enumerate(order)]


# ------------------------------------------------------------------------------------------- the run
def run(r: R12, out: Path, skip: Sequence[str] = ()) -> dict:
    start = time.time()
    skip = set(skip)
    unknown = sorted(skip - set(PARTS))
    if unknown:
        raise ValueError(f"r12 alloc --skip: unknown parts {unknown} (known {list(PARTS)})")
    flood, fire = flood_scope(r), fire_scope(r)
    absent = S.missing_inputs(r, flood)
    if absent:
        raise MissingInput("the flood scope is not complete; missing:\n  " + "\n  ".join(absent))
    scopes = [flood]
    if S.missing_inputs(r, fire):
        log.warning("alloc: the burned-area scope is not complete; floods only")
    else:
        scopes.append(fire)
    level = float((r.setting("units", {}) or {}).get("level", 0.9))
    s_iv = r.stage_settings("intervals", IV.DEFAULTS)
    s_ds = r.stage_settings("design", DS.DEFAULTS)
    result: dict = {"level": level, "parts": [p for p in PARTS if p not in skip], "budgets": list(BUDGETS),
                    "draws": int(s_ds["draws"]), "allocations": [a for a, _ in ALLOCATIONS], "min_points": MIN_POINTS}
    alloc_table, alloc_events, mass_table, mass_events = [], [], [], []
    for scope in scopes:
        store = E.store_of(r, scope)
        names = store.names(corpus=True)
        units = U.Units.open(r, scope, store, r.stage_dir("tables") / "units" / scope.name)
        if "allocation" not in skip:
            rows = allocation_rows(units, names, scope.name, level, s_ds, r.seed)
            alloc_table += summarise_allocation(scope.hazard, rows, r.boot)
            number = {n: i for i, n in enumerate(sorted({x["event"] for x in rows}))}
            alloc_events += [{"hazard": scope.hazard, "event_number": number[x["event"]], "allocation": x["allocation"],
                              "interval": x["estimator"], "n": x["n"], "points_mapped": x["points_mapped"],
                              "points_rest": x["points_rest"], "mapped_share": x["mapped_share"],
                              "pred_share": x["pred_share"], "covered": x["covered"], "half_width": x["half_width"]}
                             for x in rows]
        if "mass" not in skip:
            table = TB.Table.load(r.stage_dir("tables") / scope.name)
            t, e = mass_rows(scope.hazard, units, names, S.event_level(table, s_iv, level, r.seed))
            mass_table += t
            mass_events += e
    lines = []
    if alloc_table:
        write_csv(out / "allocation.csv", alloc_table)
        write_csv(out / "allocation_events.csv", alloc_events)
        lines += ["| hazard | allocation | interval | n | events | coverage | 95 % interval | half-width | "
                  "events below 3/4 | half-width relative to equal | events narrower than equal |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for x in alloc_table:
            lines.append(f"| {x['hazard']} | {x['allocation']} | {x['interval']} | {x['n']} | {x['events']} | "
                         f"{100 * x['coverage']:.1f} | [{100 * x['lo']:.1f}, {100 * x['hi']:.1f}] | {x['half_width']:.3f} | "
                         f"{100 * x['events_below_three_quarters']:.1f} | {x['median half-width relative to equal']:.2f} | "
                         f"{100 * x['events narrower than equal']:.0f} |")
        log_table("alloc: allocation of the reference points, development events, nominal level " + f"{level:.2f}", [
            {"hazard": x["hazard"], "allocation": x["allocation"], "interval": x["interval"], "n": x["n"],
             "coverage": x["coverage"], "half-width": x["half_width"], "below 3/4": x["events_below_three_quarters"],
             "relative to equal": x["median half-width relative to equal"]} for x in alloc_table], max_width=200)
        result["allocation"] = alloc_table
    if mass_table:
        write_csv(out / "mass.csv", mass_table)
        write_csv(out / "mass_events.csv", mass_events)
        lines += ["", "| hazard | third of the predicted share | events | reference share | phi | 1 - eta | part of P on "
                  "background | score | coverage, two-sided | missed below | missed above |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        f = lambda v, d=3: "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"
        for x in mass_table:
            lines.append(f"| {x['hazard']} | {x['third of the predicted share']} | {x['events']} | "
                         f"{f(x.get('median reference share'), 4)} | {f(x.get('median phi'), 4)} | {f(x.get('median 1 - eta'))} | "
                         f"{f(x.get('median part of P on reference background'))} | {f(x.get('median score'), 2)} | "
                         f"{f(x.get('coverage, two-sided'))} | {x.get('missed below', '')} | {x.get('missed above', '')} |")
        log_table("alloc: probability mass of the map by reference label, development events", [
            {"hazard": x["hazard"], "third": x["third of the predicted share"], "events": x["events"],
             "reference share": x.get("median reference share"), "phi": x.get("median phi"),
             "1 - eta": x.get("median 1 - eta"), "background part": x.get("median part of P on reference background"),
             "score": x.get("median score"), "coverage": x.get("coverage, two-sided")} for x in mass_table],
                  max_width=200)
        result["mass"] = mass_table
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    result.update({"status": "done", "minutes": round((time.time() - start) / 60, 2),
                   "why": f"{len(scopes)} hazards; parts {', '.join(result['parts'])}"})
    write_json(out / "result.json", result)
    touch_done(out, {"stage": "alloc"})
    return result


def main(r: R12, skip: Sequence[str] = (), force: bool = False) -> int:
    out = r.stage_dir("alloc")
    if (out / "DONE").is_file() and not force:
        print(f"{out} holds a finished result; --force computes it again (only this folder is written)")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    (out / "DONE").unlink(missing_ok=True)
    handler = add_log_file(out / "alloc.log")
    try:
        res = run(r, out, skip)
    except MissingInput as exc:
        log.error(f"alloc: stopped, nothing was computed: {exc}")
        return 1
    finally:
        remove_log_file(handler)
    log.info(f"alloc: {res['why']}; {res['minutes']} minutes; files in {out}")
    return 0
