"""Stage `scale` (gate B0): at which distance does the error of the base map stop carrying over?

All of it is measured on the held-out events through their outer view (the map a user would get), with the log-loss
as the score: it is proper and additive over pixels, so the best offset of a set of pixels is the optimum of the
pooled score of that set and gains can be summed over blocks, chips and events without changing what is optimised.

The checkerboard transfer. A chip is cut into square blocks of side L (80 to 1280 m). For every block the offset a
of sigmoid(u + a) is fitted by maximum likelihood on its edge neighbours, which are the adjacent blocks of the
other colour of the checkerboard, and applied to the block; every block is scored once, with an offset that never
saw its pixels. Four other offsets give the reference points (log-loss summed over the same pixels):

    base       no offset                                   chip_in    one offset per chip, fitted on the chip itself
    block_in   one offset per block, fitted on the block   colour     one offset fitted on all blocks of the other
                                                                      colour of the chip (carries the chip level only)

    share of the within-chip gain recovered at L = (colour - transfer) / (chip_in - block_in)
    share of the same-block gain recovered at L  = (base - transfer) / (base - block_in)

Chips of one event may differ in size: each chip is cut at its own size, a block size is measured on the chips that
hold it at least twice, and the within-chip share on the chips that hold more than two blocks per side. Both
shares are ratios of sums over events (event-bootstrap intervals). The first isolates what a local fit adds beyond
the chip level; it is not defined when a chip holds two blocks or fewer per side (the neighbours are then the whole
other colour). Two properties of the measurement are stated rather than hidden: the denominators are in-sample
gains, which include about half a nat of over-fitting per fitted offset, and offsets fitted on few pixels are noisy,
so the share is reduced at the smallest blocks whatever the range of the error; and "maximum likelihood" is the
posterior mode under a Normal prior, which keeps the offset of a one-class set finite. The table gives the weak
prior (sd `prior_sd`, practically the maximum likelihood) and the prior of the stage calib (the chip sd of the
event's fold, fitted without the event), under which a one-class neighbourhood moves the offset little.

Also reported: half a chip against the other half (left / right and top / bottom, averaged), the nearest chip by
chip boxes and the rest of the event against each chip, as shares of the chip's own in-sample gain; the nested
variance components of the block offset (units.nested_components, which documents the correction for the sampling
variance of the fitted offsets); and the empirical semivariogram of the calibration residual y - sigmoid(u) within
chips, at lags along the two image axes, per event and then averaged over events with an event-bootstrap band.

The planted check. The contract voids the measurement unless a planted scale is recovered. `planted_chips` builds
synthetic logits whose labels follow sigmoid(u + field) with a Gaussian field of known practical range (the
distance at which its correlation is 0.05); `planted_check` requires the share of the within-chip gain to reach
one half below the range and to fall to half its maximum at a block size between a quarter of the range and twice
the range, and to stay below that at every block of at least twice the range. The stage runs this on a small
planted problem with its own code path and settings; when it fails the result is void (verdict undetermined).
Chips are subsampled (`chips_per_event`, seeded) for the block measurements; the nearest-chip rows use all chips.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy import ndimage

from ..console import get_logger, log_table, progress
from ..io import write_csv, write_json
from . import calib as CB
from . import contrast as CT
from . import decide as D
from . import events as E
from . import plots_area as PA
from . import units as U
from .core import IGNORE, DataProblem, R12, fmt_ci, rng_for

log = get_logger("r12")
DEFAULTS = {"blocks_m": [80.0, 160.0, 320.0, 640.0, 1280.0], "chips_per_event": 12, "prior_sd": 5.0,
            "max_block_var": 1.0, "lags_m": [10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0, 1280.0],
            "plant": {"chips": 24, "size": 128, "range_m": 320.0, "field_sd": 1.0,
                      "blocks_m": [40.0, 80.0, 160.0, 320.0, 640.0]}}
QUICK = {"chips_per_event": 6}
SYNTHETIC = {"chips_per_event": 8, "plant": {"chips": 16, "size": 96, "range_m": 240.0, "field_sd": 1.0,
                                             "blocks_m": [30.0, 60.0, 120.0, 240.0, 480.0]}}
BINS = U.COARSE
KEYS = ("base", "chip_in", "block_in", "transfer", "colour")


# ------------------------------------------------------------------------------------------- the measurement
def chip_transfer(fine: np.ndarray, factors: Sequence[int], sd: float, component: int | None = None) -> dict:
    """The log-loss sums of one chip for every block size. `fine`: block histogram at the smallest block
    (units.block_hist); `factors`: block sizes as multiples of it. Returns {factor: {base, chip_in, block_in,
    transfer, colour, local}} (`local` False when the grid is too small for the within-chip share) and, under
    'offsets', the (offset, variance) of the blocks of the factor `component`."""
    centres = BINS.centres
    tot = fine.sum((0, 1))
    a_chip, _ = U.fit_offset_hist(tot, centres, sd=sd)
    base = float(U.logloss_hist(tot, centres, 0.0))
    chip_in = float(U.logloss_hist(tot, centres, a_chip))
    out: dict = {}
    for f in factors:
        h = U.coarsen(fine, int(f))
        gy, gx = h.shape[:2]
        if gy * gx < 2:
            continue
        a_in, v_in = U.fit_offset_hist(h, centres, sd=sd)
        nb = np.zeros_like(h)
        nb[1:] += h[:-1]
        nb[:-1] += h[1:]
        nb[:, 1:] += h[:, :-1]
        nb[:, :-1] += h[:, 1:]
        a_tr, _ = U.fit_offset_hist(nb, centres, sd=sd)
        colour = np.add.outer(np.arange(gy), np.arange(gx)) % 2
        a_col, _ = U.fit_offset_hist(np.stack([h[colour == c].sum(0) for c in (0, 1)]), centres, sd=sd)
        out[int(f)] = {"base": base, "chip_in": chip_in, "block_in": float(U.logloss_hist(h, centres, a_in).sum()),
                       "transfer": float(U.logloss_hist(h, centres, a_tr).sum()),
                       "colour": float(U.logloss_hist(h, centres, a_col[1 - colour]).sum()),
                       "local": bool(max(gy, gx) > 2)}
        if component is not None and int(f) == int(component):
            has = h.sum((2, 3)) > 0
            out["offsets"] = (a_in[has], v_in[has])
    return out


def half_transfer(fine: np.ndarray, sd: float) -> float:
    """Log-loss of a chip when each half is given the offset fitted on the other half (left / right and top /
    bottom, averaged)."""
    centres = BINS.centres
    total = 0.0
    for axis in (0, 1):
        cut = fine.shape[axis] // 2
        first, second = np.split(fine, [cut], axis=axis)
        h = np.stack([first.sum((0, 1)), second.sum((0, 1))])
        a, _ = U.fit_offset_hist(h, centres, sd=sd)
        total += float(U.logloss_hist(h, centres, a[::-1]).sum())
    return total / 2.0


def semivariogram(resid: np.ndarray, lags: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """(sum of squared differences, number of pairs) of a residual image (nan: unlabelled) at each lag, over the
    pairs separated by the lag along the rows and along the columns."""
    ss, cnt = np.zeros(len(lags)), np.zeros(len(lags))
    for i, h in enumerate(lags):
        for d in (resid[:, h:] - resid[:, :-h], resid[h:, :] - resid[:-h, :]):
            ok = np.isfinite(d)
            ss[i] += float(np.square(d[ok]).sum())
            cnt[i] += int(ok.sum())
    return ss, cnt


def shares(acc: Mapping, **boot) -> dict:
    """The two shares of one block size from per-event sums {event: {base, block_in, transfer, local_num,
    local_den, ...}}; the within-chip share uses the sums over the chips with more than two blocks per side."""
    zero = {e: 0.0 for e in acc}
    col = lambda a, b: {e: v[a] - v[b] for e, v in acc.items()}
    local = {e: v for e, v in acc.items() if v["local_den"] > 0}
    return {"within": CT.recovery({e: v["local_num"] for e, v in local.items()}, zero,
                                  {e: v["local_den"] for e, v in local.items()}, **boot),
            "total": CT.recovery(col("base", "transfer"), zero, col("base", "block_in"), **boot)}


# ------------------------------------------------------------------------------------------- the planted check
def planted_chips(rng: np.random.Generator, chips: int, size: int, range_px: float, field_sd: float, *,
                  chip_sd: float = 0.0, base_mean: float = -1.0, base_sd: float = 2.0) -> list:
    """Synthetic chips [(u, labels)] with a planted error field: u is white Normal(base_mean, base_sd) and the
    labels are Bernoulli(sigmoid(u + field + chip effect)). The field is white noise smoothed with a Gaussian kernel
    (periodic), scaled to standard deviation `field_sd`; its correlation at distance h is exp(-h^2 / (4 s^2)), and
    the kernel width s is set so that the correlation is 0.05 at `range_px` (the practical range). `range_px` = 0
    plants no field."""
    out = []
    sigma = float(range_px) / np.sqrt(4.0 * np.log(20.0))
    for _ in range(int(chips)):
        if range_px > 0:
            field = ndimage.gaussian_filter(rng.normal(size=(size, size)), sigma, mode="wrap")
            field *= field_sd / max(float(field.std()), 1e-12)
        else:
            field = np.zeros((size, size))
        u = rng.normal(base_mean, base_sd, size=(size, size))
        y = rng.random((size, size)) < D.sigmoid(u + field + rng.normal(0.0, chip_sd))
        out.append((u.astype(np.float32), y.astype(np.uint8)))
    return out


def transfer_curve(chips: Sequence[tuple], blocks_px: Sequence[int], sd: float = 5.0) -> dict:
    """{block size in pixels: share of the within-chip gain recovered} over a list of chips [(u, labels)], pooled."""
    blocks_px = sorted(int(b) for b in blocks_px)
    acc: dict = {}
    for u, lab in chips:
        fine = U.block_hist(u, lab, BINS, blocks_px[0])
        res = chip_transfer(fine, [b // blocks_px[0] for b in blocks_px], sd)
        for f, v in res.items():
            if v["local"]:
                a = acc.setdefault(f * blocks_px[0], dict.fromkeys(KEYS, 0.0))
                for key in KEYS:
                    a[key] += v[key]
    return {b: (a["colour"] - a["transfer"]) / (a["chip_in"] - a["block_in"]) for b, a in sorted(acc.items())
            if a["chip_in"] > a["block_in"]}


def half_length(curve: Mapping[float, float]) -> tuple[float, float]:
    """(largest share, block size at which the share falls to half of it) of a curve {block size: share}: the first
    crossing after the maximum, interpolated on the logarithm of the block size; inf when it never falls that far."""
    sizes = sorted(curve)
    if not sizes:
        return float("nan"), float("nan")
    vals = [curve[b] for b in sizes]
    top = int(np.argmax(vals))
    half = 0.5 * vals[top]
    for i in range(top + 1, len(sizes)):
        if vals[i] <= half:
            frac = (vals[i - 1] - half) / (vals[i - 1] - vals[i])
            return float(vals[top]), float(np.exp(np.log(sizes[i - 1]) + frac * np.log(sizes[i] / sizes[i - 1])))
    return float(vals[top]), float("inf")


def planted_check(curve: Mapping[float, float], planted_range: float) -> dict:
    """Whether a transfer curve recovers a planted range (module docstring): {recovered, top, half_length, why}."""
    top, length = half_length(curve)
    beyond = [b for b in curve if b >= 2.0 * planted_range]
    ok = bool(np.isfinite(top) and top >= 0.5 and planted_range / 4.0 <= length <= 2.0 * planted_range
              and all(curve[b] <= 0.5 * top for b in beyond))
    return {"recovered": ok, "top": top, "half_length": length, "range": float(planted_range),
            "curve": {str(k): float(v) for k, v in curve.items()},
            "why": f"largest share {top:.2f}, half of it reached at {length:.0f} for a planted range of "
                   f"{planted_range:.0f} (required: share >= 0.50, half length within a quarter to twice the range)"}


def self_check(r: R12, s: Mapping) -> dict:
    """The planted problem of the stage: lengths in metres through `r.pixel_m`."""
    p = dict(s["plant"])
    px = lambda m: int(round(float(m) / r.pixel_m))
    chips = planted_chips(rng_for(r.seed, "scale", "plant"), int(p["chips"]), int(p["size"]), px(p["range_m"]),
                          float(p["field_sd"]))
    curve = transfer_curve(chips, [px(b) for b in p["blocks_m"]], float(s["prior_sd"]))
    res = planted_check({b * r.pixel_m: v for b, v in curve.items()}, float(p["range_m"]))
    res["why"] = res["why"].replace(" for a planted", " m for a planted").replace(" (required", " m (required")
    return res


# ------------------------------------------------------------------------------------------- the stage
def event_measure(a: E.Arrays, view, sds: Mapping[str, float], s: Mapping, pixel_m: float,
                  rng: np.random.Generator) -> dict:
    """Every sum of the stage for one event. Chips are handled at their own size: a block size a chip cannot hold
    twice is skipped for that chip, the within-chip share uses the chips with more than two blocks per side, the
    component block is `units.field_block_px` of the chip (left out when it is not a multiple of the smallest
    block), and a lag is measured on the chips longer than it."""
    blocks_px = sorted({int(round(float(b) / pixel_m)) for b in s["blocks_m"]})
    lags = sorted({int(round(float(m) / pixel_m)) for m in s["lags_m"]})
    factors = [b // blocks_px[0] for b in blocks_px]
    chosen = set(np.sort(rng.permutation(len(a))[: int(s["chips_per_event"])]).tolist())
    out = {"blocks": {p: {} for p in sds}, "half": {p: {"half": 0.0, "base": 0.0, "chip_in": 0.0} for p in sds},
           "chipwise": {}, "offsets": [], "component_px": set()}
    ss, cnt, rss, rdf = np.zeros(len(lags)), np.zeros(len(lags)), 0.0, 0
    chip_hist = np.zeros((len(a), 2, BINS.n))
    for c in range(len(a)):
        lab = a.labels[c]
        u = view.u(a.z[c])
        if c not in chosen:
            chip_hist[c] = U.block_hist(u, lab, BINS, max(lab.shape)).reshape(2, BINS.n)
            continue
        fine = U.block_hist(u, lab, BINS, blocks_px[0])
        chip_hist[c] = fine.sum((0, 1))
        if not chip_hist[c].sum():
            continue
        component = U.field_block_px(min(lab.shape), pixel_m)
        component = component // blocks_px[0] if component % blocks_px[0] == 0 else None
        for prior, sd in sds.items():
            res = chip_transfer(fine, factors, sd, component if prior == "weak" else None)
            if "offsets" in res:
                off, var = res.pop("offsets")
                keep = U.usable_blocks(off, var, float(s["max_block_var"]))
                out["offsets"].append((off[keep], var[keep], np.full(int(keep.sum()), c)))
                out["component_px"].add(component * blocks_px[0])
            for f, v in res.items():
                e = out["blocks"][prior].setdefault(f * blocks_px[0], dict.fromkeys(KEYS + ("local_num", "local_den", "pixels"), 0.0))
                for key in KEYS:
                    e[key] += v[key]
                if v["local"]:
                    e["local_num"] += v["colour"] - v["transfer"]
                    e["local_den"] += v["chip_in"] - v["block_in"]
                e["pixels"] += float(fine.sum())
            h = out["half"][prior]
            a_chip, _ = U.fit_offset_hist(chip_hist[c], BINS.centres, sd=sd)
            h["half"] += half_transfer(fine, sd)
            h["base"] += float(U.logloss_hist(chip_hist[c], BINS.centres, 0.0))
            h["chip_in"] += float(U.logloss_hist(chip_hist[c], BINS.centres, a_chip))
        resid = np.where(lab != IGNORE, (lab == 1) - D.sigmoid(u), np.nan)
        fit = [i for i, h in enumerate(lags) if h < min(lab.shape)]
        d_ss, d_cnt = semivariogram(resid, [lags[i] for i in fit])
        ss[fit] += d_ss
        cnt[fit] += d_cnt
        fin = resid[np.isfinite(resid)]
        if fin.size > 1:
            rss += float(np.square(fin - fin.mean()).sum())
            rdf += fin.size - 1
    out["gamma"] = {h: 0.5 * ss[i] / cnt[i] for i, h in enumerate(lags) if cnt[i] > 0}
    out["sill"] = rss / rdf if rdf > 0 else float("nan")
    # chip against chip, over all chips of the event (chip-level histograms)
    ev = a.event
    nearest = None
    if ev.located and len(a) > 1:
        dist = np.linalg.norm(E.centres_km(ev.boxes)[:, None] - E.centres_km(ev.boxes)[None], axis=-1)
        np.fill_diagonal(dist, np.inf)
        nearest = dist.argmin(1)
    out["located"] = nearest is not None
    centres = BINS.centres
    for prior, sd in sds.items():
        a_own, _ = U.fit_offset_hist(chip_hist, centres, sd=sd)
        row = {"base": float(U.logloss_hist(chip_hist, centres, 0.0).sum()),
               "chip_in": float(U.logloss_hist(chip_hist, centres, a_own).sum()), "pixels": float(chip_hist.sum())}
        if len(a) > 1:
            a_rest, _ = U.fit_offset_hist(chip_hist.sum(0)[None] - chip_hist, centres, sd=sd)
            row["rest"] = float(U.logloss_hist(chip_hist, centres, a_rest).sum())
        if nearest is not None:
            row["nearest"] = float(U.logloss_hist(chip_hist, centres, a_own[nearest]).sum())
        out["chipwise"][prior] = row
    return out


def _measure(r: R12, scope, s: Mapping, out: Path) -> dict:
    store = E.store_of(r, scope)
    cal = CB.Calib.load(r.stage_dir(scope.calib))
    names = store.names(corpus=True)
    blocks_px = sorted({int(round(float(b) / r.pixel_m)) for b in s["blocks_m"]})
    if any(b % blocks_px[0] for b in blocks_px) or blocks_px[0] < 1:
        raise DataProblem(f"r12.scale.blocks_m {s['blocks_m']} must be multiples of the smallest block")
    priors = ("weak", "calib")
    acc = {p: {} for p in priors}                 # prior -> block px -> event -> sums
    half = {p: {} for p in priors}                # prior -> event -> sums of the half-chip transfer
    chipwise = {p: {} for p in priors}            # prior -> event -> sums over all chips (nearest chip, rest)
    comp = {"off": [], "var": [], "chip": [], "event": []}
    gamma, sill, n_located, component_px = {}, {}, 0, set()
    for ei, name in enumerate(progress(names, desc=f"scale ({scope.name}): held-out events", unit="event")):
        a = U.load_event(store, name)
        view = cal.target(a.event)
        sds = {"weak": float(s["prior_sd"]), "calib": float(cal.folds[view.fold].chip_sd)}
        m = event_measure(a, view, sds, s, r.pixel_m, rng_for(r.seed, "scale", scope.name, name))
        for prior in priors:
            for b, v in m["blocks"][prior].items():
                acc[prior].setdefault(b, {})[name] = v
            if m["half"][prior]["base"] > 0:
                half[prior][name] = m["half"][prior]
            chipwise[prior][name] = m["chipwise"][prior]
        for off, var, chip in m["offsets"]:
            comp["off"].append(off); comp["var"].append(var); comp["chip"].append(chip)
            comp["event"].append(np.full(off.size, ei))
        component_px |= m["component_px"]
        if m["gamma"] and np.isfinite(m["sill"]):
            gamma[name], sill[name] = m["gamma"], m["sill"]
        n_located += int(m["located"])

    rows = []
    for prior in priors:
        for b in blocks_px:
            ev_acc = acc[prior].get(b, {})
            if not ev_acc:
                continue
            sh = shares(ev_acc, **r.boot)
            local = sh["within"]["n"] > 0
            gain = CT.bootstrap_mean({e: 1000.0 * (v["base"] - v["transfer"]) / max(v["pixels"], 1.0)
                                      for e, v in ev_acc.items()}, **r.boot)
            rows.append({"hazard": scope.name, "prior": prior, "separation": "checkerboard", "block_m": b * r.pixel_m,
                         "events": len(ev_acc), "events_within": sh["within"]["n"],
                         "share_within": sh["within"]["estimate"] if local else float("nan"),
                         "within_lo": sh["within"]["lo"] if local else float("nan"),
                         "within_hi": sh["within"]["hi"] if local else float("nan"),
                         "share_same_block": sh["total"]["estimate"], "same_lo": sh["total"]["lo"],
                         "same_hi": sh["total"]["hi"], "gain_mnat_per_pixel": gain["estimate"]})
        zero = {e: 0.0 for e in chipwise[prior]}
        for key, label, src in (("half", "half chip", half[prior]), ("nearest", "nearest chip", chipwise[prior]),
                                ("rest", "rest of the event", chipwise[prior])):
            have = {e: v for e, v in src.items() if key in v}
            if not have:
                continue
            c = CT.recovery({e: v["base"] - v[key] for e, v in have.items()}, zero,
                            {e: v["base"] - v["chip_in"] for e, v in have.items()}, **r.boot)
            rows.append({"hazard": scope.name, "prior": prior, "separation": label, "block_m": float("nan"),
                         "events": c["n"], "share_same_chip": c["estimate"], "chip_lo": c["lo"], "chip_hi": c["hi"]})
    if not comp["off"]:
        raise DataProblem(f"{scope.name}: no block offset could be fitted")
    stats = U.nested_stats(*(np.concatenate(comp[k]) for k in ("off", "var", "chip", "event")))
    point = U.nested_components(stats)
    rng = np.random.default_rng(r.seed)
    n_ev = stats["events"].size
    boots = np.array([[getattr(c, k) for k in ("event", "chip", "block")] for c in
                      (U.nested_components(stats, rng.integers(0, n_ev, n_ev)) for _ in range(r.n_boot))])
    comp_rows = []
    block_m = " or ".join(f"{b * r.pixel_m:.0f}" for b in sorted(component_px)) + " m"
    for i, key in enumerate(("event", "chip", "block")):
        lo, hi = np.nanquantile(boots[:, i], [0.025, 0.975]) if np.isfinite(boots[:, i]).any() else (np.nan, np.nan)
        comp_rows.append({"hazard": scope.name, "level": {"event": "event", "chip": "chip within event",
                                                           "block": f"block ({block_m}) within chip"}[key],
                          "variance": getattr(point, key), "lo": float(lo), "hi": float(hi),
                          "sd": float(np.sqrt(max(getattr(point, key), 0.0))), "events": int(n_ev),
                          "blocks": int(stats["blocks"].sum())})
    vario_rows = []
    lags_seen = sorted({h for g in gamma.values() for h in g})
    for h in lags_seen:
        c = CT.bootstrap_mean({e: g[h] for e, g in gamma.items() if h in g}, **r.boot)
        vario_rows.append({"hazard": scope.name, "lag_m": h * r.pixel_m, "semivariance": c["estimate"], "lo": c["lo"],
                           "hi": c["hi"], "events": c["n"]})
    sill_mean = float(np.mean(list(sill.values()))) if sill else float("nan")
    reach = next((v["lag_m"] for v in vario_rows if v["semivariance"] >= 0.95 * sill_mean), float("inf"))
    return {"rows": rows, "components": comp_rows, "variogram": vario_rows, "sill": sill_mean, "reach_m": reach,
            "events": len(names), "located": n_located, "component_m": [b * r.pixel_m for b in sorted(component_px)],
            "point": point.to_json()}


def run(r: R12, out: Path) -> dict:
    s = r.stage_settings("scale", DEFAULTS)
    check = self_check(r, s)
    log.info(f"scale: planted check {'passed' if check['recovered'] else 'FAILED'}: {check['why']}")
    write_json(out / "planted_check.json", check)
    PA.curves([{"series": "planted problem", "block_m": float(b), "share_within": v} for b, v in check["curve"].items()],
              out / "planted_check", x="block_m", y="share_within", series="series", logx=True,
              xlabel="block size (m)", ylabel="share of the within-chip gain recovered",
              vlines={"planted range": check["range"]}, title="Planted check of the scale measurement")

    def work(scope) -> dict:
        m = _measure(r, scope, s, out)
        show = [{"prior": x["prior"], "separation": x["separation"],
                 "block (m)": "-" if not np.isfinite(x["block_m"]) else f"{x['block_m']:.0f}", "events": x["events"],
                 "within-chip share": fmt_ci({"estimate": x.get("share_within"), "lo": x.get("within_lo"),
                                              "hi": x.get("within_hi")}) if "share_within" in x else "-",
                 "same-block share": fmt_ci({"estimate": x.get("share_same_block"), "lo": x.get("same_lo"),
                                             "hi": x.get("same_hi")}) if "share_same_block" in x else "-",
                 "same-chip share": fmt_ci({"estimate": x.get("share_same_chip"), "lo": x.get("chip_lo"),
                                            "hi": x.get("chip_hi")}) if "share_same_chip" in x else "-"}
                for x in m["rows"]]
        log_table(f"scale ({scope.name}): share of the in-sample log-loss gain of a local offset recovered from "
                  f"neighbouring pixels, {m['events']} held-out events (95 % event-bootstrap intervals)", show, max_width=60)
        log_table(f"scale ({scope.name}): variance components of the block offset (logit units squared; sampling "
                  "variance of the fits removed)", m["components"], max_width=60)
        log_table(f"scale ({scope.name}): semivariogram of y - sigmoid(u) within chips; variance within chips "
                  f"{m['sill']:.4f}, 95 % of it reached at {m['reach_m']:.0f} m", m["variogram"], floatfmt=".4f")
        return m

    def write(done: Mapping[str, dict]) -> None:
        rows = [x for m in done.values() for x in m["rows"]]
        vario = [x for m in done.values() for x in m["variogram"]]
        write_csv(out / "transfer.csv", rows)
        write_csv(out / "components.csv", [x for m in done.values() for x in m["components"]])
        for kind, y, lo, hi, label in (("within", "share_within", "within_lo", "within_hi",
                                        "share of the within-chip gain recovered"),
                                       ("same_block", "share_same_block", "same_lo", "same_hi",
                                        "share of the same-block gain recovered")):
            pts = [{**x, "series": f"{x['hazard']}, {x['prior']} prior"} for x in rows
                   if x["separation"] == "checkerboard" and np.isfinite(x.get(y, np.nan))]
            if pts:
                PA.curves(pts, out / f"transfer_{kind}", x="block_m", y=y, lo=lo, hi=hi, series="series", logx=True,
                          xlabel="block size (m)", ylabel=label, hlines={"": 0.0},
                          title="Checkerboard transfer of a local offset (held-out events)")
        if vario:
            PA.curves([{**x, "series": x["hazard"]} for x in vario], out / "variogram", x="lag_m", y="semivariance",
                      lo="lo", hi="hi", series="series", logx=True, xlabel="lag within a chip (m)",
                      ylabel="semivariance of y - sigmoid(u)",
                      hlines={f"variance within chips ({k})": m["sill"] for k, m in done.items()},
                      title="Semivariogram of the calibration residual")

    done, failed, missing = U.over_hazards(r, "scale", work, write)
    hazards = {n: {k: m[k] for k in ("events", "located", "sill", "reach_m", "component_m", "point")} for n, m in done.items()}
    rows = [x for m in done.values() for x in m["rows"]]

    def best(name: str) -> str:
        pts = [x for x in rows if x["hazard"] == name and x["prior"] == "weak" and x["separation"] == "checkerboard"
               and np.isfinite(x.get("share_within", np.nan))]
        if not pts:
            return f"{name}: no block size with a defined within-chip share"
        return (f"{name}: within-chip share " + ", ".join(f"{x['share_within']:.2f} at {x['block_m']:.0f} m" for x in pts)
                + f"; block sd {np.sqrt(max(hazards[name]['point']['block'], 0)):.2f}, chip sd "
                  f"{np.sqrt(max(hazards[name]['point']['chip'], 0)):.2f}, event sd "
                  f"{np.sqrt(max(hazards[name]['point']['event'], 0)):.2f}")
    why = "; ".join(best(n) for n in hazards) + f". Planted check: {check['why']}"
    why += "".join(f"; {k} FAILED and is left out: {v}" for k, v in failed.items())
    if not check["recovered"]:
        why = "VOID, the planted scale was not recovered. " + why
    return {"verdict": r.reported() if check["recovered"] else r.verdict(None), "why": why, "void": not check["recovered"],
            "planted": check, "hazards": hazards, "transfer": rows,
            "components": [x for m in done.values() for x in m["components"]],
            "variogram": [x for m in done.values() for x in m["variogram"]], "not_ready": missing, "failed": failed,
            "stamp": f"{check['recovered']}|{[(k, v['events']) for k, v in hazards.items()]}|{sorted(failed)}"}
