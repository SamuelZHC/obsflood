"""Stage `headroom` (D1): how much of the gain of a correction fitted with labels survives a spatial separation?

Two corrections of the base map of a held-out event (outer view): a threshold on the centred logit, scored by the
IoU pooled over the event's scored pixels, and an offset a in sigmoid(u + a), fitted by maximum likelihood (weak
Normal prior, sd `prior_sd`) and scored by the log-loss. Each is fitted on one part of the event and scored on a
disjoint part; every design scores every pixel of the event exactly once:

    same pixels              fitted and scored on all pixels of the event: the oracle of rounds 6 and 9 (ceiling)
    random pixels            a random half of the pixels of every chip against the other half, both directions
    checkerboard L           the blocks of one colour (side L) of every chip against the other colour, both directions
    half chips               one half of every chip against the other (left / right and top / bottom, averaged)
    random chips             a random half of the chips against the other half, both directions (`chip_draws` draws)
    one end / the other      the chips of one end along the principal axis of the chip centres against the other end
    same pixels, per chip    one parameter per chip, fitted on all pixels (ceiling of the per-chip designs)
    nearest chip             every chip takes the parameter fitted on its nearest chip (by chip boxes)

How the three known mistakes are avoided. (1) Only the two rows named "same pixels" use the scored pixels; they are
the ceilings and are labelled as such. (2) The score is always pooled over the event: the true and false positives
of all parts are summed before the IoU is taken; per-part IoU values are never averaged. A threshold fitted on a
part maximises the IoU of that part, which is the pooled score of the only pixels it is allowed to see; the per-chip
ceiling is the joint optimum of the pooled event IoU over one threshold per chip (found by Dinkelbach iterations on
tp - lambda fp), not the collection of per-chip optima. (3) Nothing here is a pass / fail rule.

Thresholds are searched on the bin edges of the logit histogram (width 0.1; the source cut u = 0 is an edge), the
same grid for every design. A part without hazard gives the threshold "predict nothing"; that is what its labels
support and it is scored as it is. Reported: the gain over the source cut (IoU points) and over no offset (log-loss,
millinats per pixel), paired over events (`contrast.paired`), and the share of the same-pixel gain as a ratio of sums
over events (`contrast.recovery`), each with a 95 % event-bootstrap interval. Events without hazard in their labels
have no IoU and are left out (counted).
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..console import get_logger, log_table, progress
from ..io import write_csv
from . import calib as CB
from . import contrast as CT
from . import events as E
from . import plots_area as PA
from . import units as U
from .core import IGNORE, DataProblem, R12, fmt_ci, rng_for

log = get_logger("r12")
DEFAULTS = {"blocks_m": [80.0, 160.0, 320.0, 640.0, 1280.0], "prior_sd": 5.0, "chip_draws": 4, "min_chips": 2}
QUICK: dict = {}
SYNTHETIC: dict = {}
BINS = U.COARSE


# ------------------------------------------------------------------------------------------- thresholds on histograms
def tails(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(tp, fp) of the cut "predict hazard from bin j on" for j = 0 .. bins (the last: predict nothing), for binned
    data h (..., 2, bins)."""
    pad = np.zeros(h.shape[:-2] + (1,))
    rev = lambda x: np.concatenate([np.cumsum(x[..., ::-1], -1)[..., ::-1], pad], -1)
    return rev(h[..., 1, :].astype(np.float64)), rev(h[..., 0, :].astype(np.float64))


def best_cut(h: np.ndarray) -> np.ndarray:
    """Index j of the cut with the highest IoU on binned data h (..., 2, bins); the highest such cut among ties,
    and "predict nothing" for a set without hazard."""
    tp, fp = tails(h)
    pos = tp[..., :1]
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(pos + fp > 0, tp / (pos + fp), 0.0)
    n = iou.shape[-1]
    return n - 1 - np.argmax(iou[..., ::-1], -1)


def counts_at(h: np.ndarray, j: np.ndarray) -> np.ndarray:
    """(tp, fp, fn) summed over the leading sets of h (P, 2, bins), each cut at its own index j (P,)."""
    tp, fp = tails(h)
    rows = np.arange(h.shape[0])
    t, f = tp[rows, j], fp[rows, j]
    return np.array([t.sum(), f.sum(), (tp[:, 0] - t).sum()])


def iou_points(c: np.ndarray) -> float:
    d = float(c.sum())
    return 100.0 * float(c[0]) / d if d > 0 else float("nan")


def joint_cuts(h: np.ndarray, iters: int = 50) -> np.ndarray:
    """One cut per set of h (P, 2, bins) maximising the IoU pooled over the sets: Dinkelbach iterations on
    sum tp - lambda (positives + sum fp), which separates into one search per set for a given lambda and converges
    to the optimum of the ratio."""
    tp, fp = tails(h)
    pos = float(tp[:, 0].sum())
    rows = np.arange(h.shape[0])
    lam, j = 0.0, np.full(h.shape[0], h.shape[-1])
    for _ in range(iters):
        n = tp.shape[-1]
        j = n - 1 - np.argmax((tp - lam * fp)[:, ::-1], -1)
        t, f = tp[rows, j].sum(), fp[rows, j].sum()
        new = t / (pos + f) if pos + f > 0 else 0.0
        if new <= lam + 1e-12:
            break
        lam = new
    return j


def transfer(fit: np.ndarray, score: np.ndarray, sd: float) -> tuple[np.ndarray, float]:
    """A threshold and an offset fitted on each set of `fit` (P, 2, bins) and applied to the matching set of `score`:
    (pooled tp / fp / fn of the thresholds, summed log-loss of the offsets)."""
    a, _ = U.fit_offset_hist(fit, BINS.centres, sd=sd)
    return counts_at(score, best_cut(fit)), float(U.logloss_hist(score, BINS.centres, a).sum())


def swap(parts: np.ndarray, sd: float) -> tuple[np.ndarray, float]:
    """Both directions of a two-part design: parts (2, 2, bins)."""
    return transfer(parts, parts[::-1], sd)


def halves_of(u: np.ndarray, lab: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(2, 2, bins) histograms of a random half of the labelled pixels of a chip and of the other half."""
    keep = lab != IGNORE
    side = rng.integers(0, 2, size=int(keep.sum()))
    idx = (side * 2 + (lab[keep] == 1)) * BINS.n + BINS.index(u[keep])
    return np.bincount(idx, minlength=4 * BINS.n).reshape(2, 2, BINS.n)


def event_designs(a: E.Arrays, view, blocks_px: Sequence[int], sd: float, rng: np.random.Generator,
                  chip_draws: int) -> dict:
    """{design: (IoU in points, summed log-loss)} of one event, plus 'pixels'. Designs that need chip boxes or a
    block size no chip can hold twice are absent. Chips may differ in size: each is cut at its own size, and a chip
    smaller than a block is one block of the first colour, so every pixel is still scored exactly once."""
    c = len(a)
    chip = np.zeros((c, 2, BINS.n))
    pix = np.zeros((2, 2, BINS.n))
    board = {b: np.zeros((2, 2, BINS.n)) for b in blocks_px}
    sides = [np.zeros((2, 2, BINS.n)), np.zeros((2, 2, BINS.n))]
    for ci in range(c):
        lab = a.labels[ci]
        u = view.u(a.z[ci])
        fine = U.block_hist(u, lab, BINS, blocks_px[0])
        chip[ci] = fine.sum((0, 1))
        pix += halves_of(u, lab, rng)
        for b in blocks_px:
            h = U.coarsen(fine, b // blocks_px[0])
            colour = np.add.outer(np.arange(h.shape[0]), np.arange(h.shape[1])) % 2
            board[b] += np.stack([h[colour == k].sum(0) for k in (0, 1)])
        for axis in (0, 1):
            first, second = np.split(fine, [fine.shape[axis] // 2], axis=axis)
            sides[axis] += np.stack([first.sum((0, 1)), second.sum((0, 1))])
    total = chip.sum(0)[None]
    out: dict = {"pixels": float(total.sum())}
    out["source cut"] = (iou_points(counts_at(total, np.array([BINS.zero]))),
                         float(U.logloss_hist(total, BINS.centres, 0.0).sum()))
    pack = lambda res: (iou_points(res[0]), res[1])
    out["same pixels"] = pack(transfer(total, total, sd))
    out["random pixels"] = pack(swap(pix, sd))
    for b in blocks_px:
        if board[b][1].sum() > 0:
            out[f"checkerboard {b}"] = pack(swap(board[b], sd))
    both = [swap(x, sd) for x in sides]
    out["half chips"] = (float(np.mean([iou_points(x[0]) for x in both])), float(np.mean([x[1] for x in both])))
    if c >= 2:
        draws = []
        for _ in range(int(chip_draws)):
            order = rng.permutation(c)
            parts = np.stack([chip[order[: c // 2]].sum(0), chip[order[c // 2:]].sum(0)])
            draws.append(swap(parts, sd))
        out["random chips"] = (float(np.mean([iou_points(x[0]) for x in draws])), float(np.mean([x[1] for x in draws])))
        a_own, _ = U.fit_offset_hist(chip, BINS.centres, sd=sd)
        out["same pixels, per chip"] = (iou_points(counts_at(chip, joint_cuts(chip))),
                                        float(U.logloss_hist(chip, BINS.centres, a_own).sum()))
        if a.event.located:
            order = U.principal_order(a.event.boxes)
            parts = np.stack([chip[order[: c // 2]].sum(0), chip[order[c // 2:]].sum(0)])
            out["one end / the other"] = pack(swap(parts, sd))
            dist = np.linalg.norm(E.centres_km(a.event.boxes)[:, None] - E.centres_km(a.event.boxes)[None], axis=-1)
            np.fill_diagonal(dist, np.inf)
            out["nearest chip"] = pack(transfer(chip[dist.argmin(1)], chip, sd))
    return out


def _rows(r: R12, scope, per_event: Mapping[str, Mapping], order: Sequence[str]) -> list:
    rows = []
    for design in order:
        ev = {e: v for e, v in per_event.items() if design in v}
        if not ev or design == "source cut":
            continue
        ceiling = "same pixels, per chip" if design == "nearest chip" else "same pixels"
        iou = {e: v[design][0] for e, v in ev.items()}
        iou0 = {e: v["source cut"][0] for e, v in ev.items()}
        gain = {e: 1000.0 * (v["source cut"][1] - v[design][1]) / v["pixels"] for e, v in ev.items()}
        g_iou = CT.paired(iou, iou0, **r.boot)
        g_ll = CT.bootstrap_mean(gain, **r.boot)
        s_iou = CT.recovery(iou, iou0, {e: v["same pixels"][0] for e, v in ev.items()}, **r.boot)
        zero = {e: 0.0 for e in ev}
        top = {e: 1000.0 * (v["source cut"][1] - v["same pixels"][1]) / v["pixels"] for e, v in ev.items()}
        s_ll = CT.recovery(gain, zero, top, **r.boot)
        row = {"hazard": scope.name, "separation": design, "events": g_iou["n"],
               "iou_gain": g_iou["estimate"], "iou_lo": g_iou["lo"], "iou_hi": g_iou["hi"],
               "iou_share": s_iou["estimate"], "iou_share_lo": s_iou["lo"], "iou_share_hi": s_iou["hi"],
               "logloss_gain": g_ll["estimate"], "logloss_lo": g_ll["lo"], "logloss_hi": g_ll["hi"],
               "logloss_share": s_ll["estimate"], "logloss_share_lo": s_ll["lo"], "logloss_share_hi": s_ll["hi"]}
        if ceiling != "same pixels" and all(ceiling in v for v in ev.values()):
            c_iou = CT.recovery(iou, iou0, {e: v[ceiling][0] for e, v in ev.items()}, **r.boot)
            c_ll = CT.recovery(gain, zero, {e: 1000.0 * (v["source cut"][1] - v[ceiling][1]) / v["pixels"]
                                            for e, v in ev.items()}, **r.boot)
            row.update({"iou_share_per_chip_ceiling": c_iou["estimate"], "logloss_share_per_chip_ceiling": c_ll["estimate"]})
        rows.append(row)
    return rows


def run(r: R12, out: Path) -> dict:
    s = r.stage_settings("headroom", DEFAULTS)
    blocks_px = sorted({int(round(float(b) / r.pixel_m)) for b in s["blocks_m"]})
    if any(b % blocks_px[0] for b in blocks_px):
        raise DataProblem(f"r12.headroom.blocks_m {s['blocks_m']} must be multiples of the smallest block")

    def work(scope) -> dict:
        store = E.store_of(r, scope)
        cal = CB.Calib.load(r.stage_dir(scope.calib))
        per_event, skipped, event_rows = {}, 0, []
        for name in progress(store.names(corpus=True), desc=f"headroom ({scope.name}): held-out events", unit="event"):
            a = U.load_event(store, name)
            if not a.has_hazard.any() or len(a) < int(s["min_chips"]):
                skipped += 1
                continue
            per_event[name] = event_designs(a, cal.target(a.event), blocks_px, float(s["prior_sd"]),
                                            rng_for(r.seed, "headroom", scope.name, name), int(s["chip_draws"]))
            event_rows += [{"hazard": scope.name, "event": name, "separation": k, "iou": v[0],
                            "logloss_mnat_per_pixel": 1000.0 * v[1] / per_event[name]["pixels"]}
                           for k, v in per_event[name].items() if k != "pixels"]
        if not per_event:
            raise DataProblem(f"{scope.name}: no event with hazard and at least {s['min_chips']} chips")
        order = (["same pixels", "random pixels"] + [f"checkerboard {b}" for b in blocks_px]
                 + ["half chips", "random chips", "one end / the other", "same pixels, per chip", "nearest chip"])
        part = _rows(r, scope, per_event, order)
        for x in part:
            if x["separation"].startswith("checkerboard"):
                x["separation"] = f"checkerboard {int(x['separation'].split()[1]) * r.pixel_m:.0f} m"
        info = {"events": len(per_event), "without_hazard_or_chips": skipped,
                "source_iou": float(np.mean([v["source cut"][0] for v in per_event.values()]))}
        ci = lambda x, k, lo, hi: fmt_ci({"estimate": x[k], "lo": x[lo], "hi": x[hi]})
        log_table(f"headroom ({scope.name}): gain of a threshold (pooled event IoU, points over the source cut, mean "
                  f"{info['source_iou']:.1f}) and of an offset (log-loss, millinats per pixel) fitted "
                  f"on one part of an event and scored on a disjoint part; {len(per_event)} held-out events with "
                  f"hazard, {skipped} left out; 95 % event-bootstrap intervals",
                  [{"separation": x["separation"], "events": x["events"],
                    "IoU gain": ci(x, "iou_gain", "iou_lo", "iou_hi"),
                    "share of same-pixel": ci(x, "iou_share", "iou_share_lo", "iou_share_hi"),
                    "log-loss gain": ci(x, "logloss_gain", "logloss_lo", "logloss_hi"),
                    "share of same-pixel ": ci(x, "logloss_share", "logloss_share_lo", "logloss_share_hi")}
                   for x in part], max_width=60)
        return {"rows": part, "event_rows": event_rows, "info": info}

    def write(done: Mapping[str, dict]) -> None:
        rows = [x for m in done.values() for x in m["rows"]]
        write_csv(out / "headroom.csv", rows)
        write_csv(out / "events.csv", [x for m in done.values() for x in m["event_rows"]])
        for key, lo, hi, label, stem in (
                ("iou_share", "iou_share_lo", "iou_share_hi", "share of the same-pixel IoU gain of a threshold", "share_threshold"),
                ("logloss_share", "logloss_share_lo", "logloss_share_hi",
                 "share of the same-pixel log-loss gain of an offset", "share_offset"),
                ("iou_gain", "iou_lo", "iou_hi", "gain of a transferred threshold (pooled event IoU, points)", "gain_threshold")):
            PA.dots(rows, out / stem, label="separation", value=key, lo=lo, hi=hi, series="hazard", xlabel=label,
                    title="Transferable headroom against the separation",
                    vlines={"": 0.0, "same pixels": 1.0} if "share" in key else {"": 0.0})

    done, failed, missing = U.over_hazards(r, "headroom", work, write)
    rows = [x for m in done.values() for x in m["rows"]]
    hazards = {n: m["info"] for n, m in done.items()}

    def line(name: str) -> str:
        get = lambda sep, key: next((x[key] for x in rows if x["hazard"] == name and x["separation"] == sep), float("nan"))
        return (f"{name} ({hazards[name]['events']} events): a threshold gains {get('same pixels', 'iou_gain'):.1f} "
                f"points on the same pixels; shares kept: random pixels {get('random pixels', 'iou_share'):.2f}, half "
                f"chips {get('half chips', 'iou_share'):.2f}, nearest chip {get('nearest chip', 'iou_share'):.2f}, "
                f"random chips {get('random chips', 'iou_share'):.2f}, other end {get('one end / the other', 'iou_share'):.2f}"
                f"; offset (log-loss): {get('random pixels', 'logloss_share'):.2f}, {get('half chips', 'logloss_share'):.2f}, "
                f"{get('nearest chip', 'logloss_share'):.2f}, {get('random chips', 'logloss_share'):.2f}, "
                f"{get('one end / the other', 'logloss_share'):.2f}")
    why = "; ".join(line(n) for n in hazards) + "".join(f"; {k} FAILED and is left out: {v}" for k, v in failed.items())
    return {"verdict": r.reported(), "why": why, "hazards": hazards, "rows": rows, "not_ready": missing, "failed": failed,
            "stamp": str([(k, v["events"]) for k, v in hazards.items()]) + str(sorted(failed))}
