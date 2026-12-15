"""Stage `budget` (gate M6): do the variance components of the error explain the width of the event-level intervals?

The error model of the stage `mixed`, logit P(y = 1) = u + a_event + b_chip + s(x), did not make the intervals
sharper in round 11. Here it is used as the explanation of their width: if the spread of the log-area score
s = log((A + 1) / (P + 1)) over unseen events is what the three variance components predict, the width of an
event-level interval is accounted for by an event effect that no number of chips averages out.

Cross-fitting is that of `mixed`: for every outer fold f the components are fitted on the training events of f read
through their inner views for f (`mixed.fit_components` on all of them: no conformal half is needed here), and
applied to the events of f read through their outer view (`units.assert_cross_fitted` refuses anything else).

The models. All of them carry the fitted mean offset; they differ in the variances.

    independent pixels        no offset at all: A is a sum of independent Bernoulli(p); by the delta method the sd of
                              log(A + 1) is sqrt(sum p (1 - p)) / (P + 1)
    block                     the field below the chip only. The fitted `block` variance is that of the offset of one
                              block of 320 m around its chip's offset. To first order the area-matching offset of a
                              chip whose blocks j are shifted by independent s_j is sum w_j s_j / sum w_j, with w_j
                              the ambiguity mass sum p (1 - p) of block j, so the block component moves chip c like
                              a chip effect of variance block x f_c, f_c = sum w_j^2 / (sum w_j)^2 (`block_factors`;
                              w_j is read from the Laplace variance of the block's offset). The chip variance below
                              is measured on whole chips and bounds it: the model uses min(chip, block x f_c), the
                              part of the chip variance the block component accounts for, so the ladder is nested.
                              Where block x f_c exceeds the chip variance the blocks of a chip are not independent
                              draws with the fitted variance; the table of components reports how often
    block + chip              a chip effect with the fitted `chip` variance. That variance is fitted on the
                              area-matching offsets of whole chips, so it already holds what the block component
                              does to a chip (units.Components); the block part is not added a second time
    block + chip + event      the full model, i.e. exactly the simulation of `mixed.predictive_sd`
                              (`units.simulate_chip_areas`): one event effect per draw on top of the chip effects

Every model with an offset is simulated with the same standard Normal draws (one per draw for the event, one per
draw and chip), the area of each chip read from its tabulated response to the total shift; a unit's simulated score
is log(simulated area + 1) - log(P + 1). Per unit and model this gives the predictive variance V and the predictive
mean m of the score.

Making predicted and observed comparable. `units.simulate_chip_areas` draws the event effect around the fitted mean
offset `Components.mean`, so the simulated scores are not centred on zero: their mean m is the shift of the log
area that the mean offset causes in this unit, and it differs between units because their maps respond differently
to the same offset. The standard deviation over draws ignores m. The observed scores have the matching non-zero
mean, which has to be removed with numbers of the training events only: the observed score of a held-out unit is
centred by c, the mean score of the usable training units of the same size of its fold (training readings). The
model's counterpart of c is m_train, the mean of m over those same training units, so the model's counterpart of the
centred score s - c is (simulated score) - m_train, whose mean square is V + (m - m_train)^2. Hence

    observed spread   = sqrt( mean over held-out units of (s - c)^2 )
    predicted spread  = sqrt( mean over held-out units of V + (m - m_train)^2 )

Both are root mean squares about a centre taken from the training events, the first of the data and the second of
the model; under the model they have the same expectation (up to the sampling error of the two training means), and
an error in the level of the fitted mean offset cancels to first order in m - m_train. The second term is the spread
of the predictive means between units; the table reports the predicted spread without it as well ("variance only"),
so its size is visible. The independent-pixel model has m = 0 for every unit. The robust comparison needs no centre:
1.4826 x the median absolute deviation of s - c about its median, against the median over units of sqrt(V).

Usable units. A held-out event (or unit) enters when it has labelled pixels, hazard in its labels (A > 0) and a
positive prediction; the same rule selects the training units behind the centres. The log-Normal error model cannot
produce an event without hazard, and its score log(1 / (P + 1)) measures the predicted area, not an error of the
map. Every exclusion is counted and reported. This is a selection on the outcome and is stated with the result.

The three analyses, per primary hazard:

  1. Predictive check (gate M6). Whole held-out events: predicted against observed spread for the four models, with
     a percentile interval of the ratio from a bootstrap over linked groups of held-out events (the components and
     the centres are kept fixed, so it is the uncertainty of the held-out sample only). The gate needs
     |predicted / observed - 1| <= 0.20 for the full model on both hazards.
  2. Scaling law. The same two spreads for units of 1, 2, 4, ... neighbouring chips (`units.unit_groups`, full
     groups only) and for the whole event: the chip and block parts average out as the unit grows, the event part
     does not, so the width has a floor.
  3. Shares. Whole events: the share of the predictive variance carried by a component is 1 - (variance with the
     component removed) / (variance of the full model), the variances summed over the events. Removing the event
     component leaves "block + chip"; removing the block part lowers the chip variance of chip c to
     max(chip - block x f_c, 0); removing the chip effect beyond the block part leaves min(chip, block x f_c).
     The remainder to one is what the nonlinear response of the area does not let one attribute.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..console import get_logger, log_table, progress
from ..io import write_csv
from . import events as E
from . import mixed as MX
from . import plots_area as PA
from . import units as U
from . import viz
from .core import DataProblem, R12, rng_for

log = get_logger("r12")
DEFAULTS = {"draws": 1000,                       # simulation draws per reading
            "unit_sizes": [1, 2, 4, 8, 16, 32],  # chips per sub-event unit of the scaling law
            "max_chip_var": MX.DEFAULTS["max_chip_var"],     # the two caps of mixed.fit_components
            "max_block_var": MX.DEFAULTS["max_block_var"],
            "min_events": 20,                    # usable held-out events a hazard needs to be judged
            "min_units": 20}                     # units a point of the scaling law needs to be reported
QUICK = {"draws": 400}
SYNTHETIC = {"draws": 300, "unit_sizes": [1, 2, 4, 8], "min_events": 4, "min_units": 4}
GATE = {"tolerance": 0.20}                       # contract, section 6: predicted within 20 % of observed
PIXELS = "independent pixels"
BLOCK, CHIP, FULL = "block", "block + chip", "block + chip + event"
NESTED = (BLOCK, CHIP, FULL)                     # the simulated models of the ladder, smallest first
LADDER = (PIXELS,) + NESTED
NO_BLOCK, NO_CHIP = "without the block part", "without the chip effect beyond blocks"
REMOVED = {"event": CHIP, "chip beyond blocks": NO_CHIP, "block within chip": NO_BLOCK}   # component -> model without it
EVENT = "event"                                  # the label of the whole-event unit
PRIOR_PRECISION = 1.0 / 25.0                     # the Normal(0, 5) prior of units.fit_offset_hist


# ------------------------------------------------------------------------------------------- pieces
def judge(predicted: float, observed: float, tolerance: float = GATE["tolerance"]) -> bool | None:
    """Gate M6 for one hazard: True when |predicted / observed - 1| <= tolerance, False when it is larger, None when
    the ratio does not exist (a spread that is not finite, or no observed spread)."""
    if not (np.isfinite(predicted) and np.isfinite(observed)) or observed <= 0:
        return None
    return bool(abs(predicted / observed - 1.0) <= tolerance + 1e-12)


def block_factors(rd: U.Reading) -> np.ndarray:
    """(C,) the factor f_c that turns the block variance into the variance of a chip's area-matching offset:
    sum w_j^2 / (sum w_j)^2 over the blocks j of the chip, w_j the ambiguity mass sum p (1 - p) of the block,
    recovered from the Laplace variance of its offset (1 / variance - prior precision). 1 / f_c is the effective
    number of independent blocks behind the chip's area. A chip none of whose blocks carries ambiguity mass gets 0:
    its area does not respond to an offset of any block."""
    var = np.asarray(rd.bvar, np.float64)
    w = np.zeros_like(var)
    ok = np.isfinite(var) & (var > 0)
    w[ok] = np.maximum(1.0 / var[ok] - PRIOR_PRECISION, 0.0)
    total = w.sum(1)
    return np.divide((w * w).sum(1), total * total, out=np.zeros(len(total)), where=total > 0)


def model_sds(comp: U.Components, factors: np.ndarray) -> dict:
    """{model: (sd of the event effect, (C,) sd of the chip effect)} of every simulated model (module docstring):
    the ladder block / block + chip / block + chip + event, and the two models with one part of the chip variance
    removed that the shares need. The block part of chip c is min(chip, block x f_c)."""
    chip = np.full(len(factors), max(comp.chip, 0.0))
    block = np.minimum(chip, max(comp.block, 0.0) * np.asarray(factors, np.float64))
    event = math.sqrt(max(comp.event, 0.0))
    return {BLOCK: (0.0, np.sqrt(block)), CHIP: (0.0, np.sqrt(chip)), FULL: (event, np.sqrt(chip)),
            NO_BLOCK: (event, np.sqrt(chip - block)), NO_CHIP: (event, np.sqrt(block))}


def unit_index(ev: E.Event, n_chips: int, sizes: Sequence[int]) -> dict:
    """{unit label: (units, chips per unit) chip indices}: for every size m the full groups of m neighbouring chips
    of `units.unit_groups` (incomplete groups are left out; a size with no full group is absent), and the whole
    event under the label 'event'."""
    out: dict = {}
    for m in sizes:
        full = [g for g in U.unit_groups(ev.boxes, n_chips, int(m), min_unit_chips=int(m)) if g.size == int(m)]
        if full:
            out[int(m)] = np.stack(full)
    out[EVENT] = np.arange(n_chips)[None, :]
    return out


def reading_budget(rd: U.Reading, comp: U.Components, groups: Mapping, rng: np.random.Generator, draws: int,
                   models: Sequence[str] = NESTED) -> dict:
    """One reading under the fitted components: {unit label: arrays with one entry per unit}.

        true, pred, pixels   hazard pixels, predicted pixels and labelled pixels of the unit
        score                log((true + 1) / (pred + 1))
        var_pixels           the delta-method variance of the independent-pixel model, sum p (1 - p) / (pred + 1)^2
        mean, var            {model: predictive mean and variance (over the draws, ddof 1) of the simulated score}

    All models share the standard Normal draws (event effect first, then the chip effects, the order of
    units.simulate_chip_areas, which the full model reproduces draw for draw from the same generator)."""
    tables = rd.tables()
    c = tables.shape[0]
    z_event = rng.normal(0.0, 1.0, size=(draws, 1))
    z_chip = rng.normal(0.0, 1.0, size=(draws, c))
    sds = model_sds(comp, block_factors(rd))
    areas = {m: U.interp_tables(tables, comp.mean + sds[m][0] * z_event + sds[m][1][None, :] * z_chip) for m in models}
    out = {}
    for label, idx in groups.items():
        pred = rd.sp[idx].sum(1)
        true = rd.n1[idx].sum(1)
        base = np.log(pred + U.EPS_PIXELS)
        sim = {m: np.log(a[:, idx].sum(2) + U.EPS_PIXELS) - base[None, :] for m, a in areas.items()}
        out[label] = {"true": true, "pred": pred, "pixels": rd.n[idx].sum(1), "score": U.log_score(true, pred),
                      "var_pixels": rd.spq[idx].sum(1) / np.square(pred + U.EPS_PIXELS),
                      "mean": {m: v.mean(0) for m, v in sim.items()},
                      "var": {m: v.var(0, ddof=1) for m, v in sim.items()}}
    return out


def usable(stats: Mapping) -> np.ndarray:
    """The units that enter the comparison: labelled pixels, hazard in the labels and a positive prediction."""
    return (stats["pixels"] > 0) & (stats["true"] > 0) & (stats["pred"] > 0)


def centres(training: Sequence[Mapping], models: Sequence[str] = NESTED) -> dict:
    """The centres of one fold: {unit label: {'units', 'score': mean score of the usable training units,
    model: mean of their predictive means}} from the `reading_budget` of every training reading. A unit size
    without a usable training unit is absent."""
    out = {}
    for label in dict.fromkeys(k for st in training for k in st):
        parts = [(st[label], usable(st[label])) for st in training if label in st]
        n = int(sum(int(keep.sum()) for _, keep in parts))
        if n == 0:
            continue
        out[label] = {"units": n, "score": float(sum(st["score"][keep].sum() for st, keep in parts)) / n,
                      **{m: float(sum(st["mean"][m][keep].sum() for st, keep in parts)) / n for m in models}}
    return out


def centred(stats: Mapping, centre: Mapping) -> dict:
    """The usable units of one held-out unit size against the centres of their fold (module docstring):
    {'index': their positions, 'score', 'true', 'pred', 'resid': score - centre,
     'var': {model: V} for every simulated model, 'square': {model: V + (m - m_train)^2} for the models the centres
     hold}; the independent-pixel model has m = m_train = 0."""
    keep = usable(stats)
    out = {"index": np.flatnonzero(keep), "score": stats["score"][keep], "true": stats["true"][keep],
           "pred": stats["pred"][keep], "resid": stats["score"][keep] - centre["score"],
           "var": {PIXELS: stats["var_pixels"][keep]}, "square": {PIXELS: stats["var_pixels"][keep]}}
    for m, v in stats["var"].items():
        out["var"][m] = v[keep]
        if m in centre:
            out["square"][m] = v[keep] + np.square(stats["mean"][m][keep] - centre[m])
    return out


def robust_sd(x) -> float:
    """1.4826 x the median absolute deviation about the median (the sd of a Normal sample); nan for no value."""
    x = np.asarray(x, np.float64).ravel()
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else float("nan")


def spread(resid, square: Mapping, var: Mapping) -> dict:
    """Observed and predicted spread of a set of units: {'units', 'observed': sqrt(mean resid^2),
    'observed_robust': robust sd of resid, 'models': {model: {'predicted': sqrt(mean square),
    'variance_only': sqrt(mean V), 'median_sd': median sqrt(V), 'ratio', 'ratio_robust'}}}; nan for an empty set."""
    resid = np.asarray(resid, np.float64)
    nan = float("nan")
    n = int(resid.size)
    obs = float(np.sqrt(np.mean(resid * resid))) if n else nan
    rob = robust_sd(resid)
    ratio = lambda a, b: float(a / b) if np.isfinite(a) and np.isfinite(b) and b > 0 else nan
    models = {}
    for m, sq in square.items():
        pred = float(np.sqrt(np.mean(sq))) if n else nan
        med = float(np.median(np.sqrt(var[m]))) if n else nan
        models[m] = {"predicted": pred, "variance_only": float(np.sqrt(np.mean(var[m]))) if n else nan,
                     "median_sd": med, "ratio": ratio(pred, obs), "ratio_robust": ratio(med, rob)}
    return {"units": n, "observed": obs, "observed_robust": rob, "models": models}


def ratio_interval(square, resid, groups: Sequence, rng: np.random.Generator, n_boot: int,
                   conf: float = 0.90) -> tuple[float, float]:
    """Percentile interval of predicted / observed = sqrt(sum square / sum resid^2) under a bootstrap of the linked
    groups of the held-out events (components and centres fixed); (nan, nan) with fewer than two groups."""
    _, gi = np.unique(np.asarray([str(g) for g in groups]), return_inverse=True)
    n = int(gi.max()) + 1 if gi.size else 0
    if n < 2 or n_boot < 1:
        return float("nan"), float("nan")
    num = np.bincount(gi, np.asarray(square, np.float64), minlength=n)
    den = np.bincount(gi, np.square(np.asarray(resid, np.float64)), minlength=n)
    pick = rng.integers(0, n, size=(int(n_boot), n))
    top, bottom = num[pick].sum(1), den[pick].sum(1)
    ok = bottom > 0
    if not ok.any():
        return float("nan"), float("nan")
    lo, hi = np.quantile(np.sqrt(top[ok] / bottom[ok]), [(1.0 - conf) / 2.0, (1.0 + conf) / 2.0])
    return float(lo), float(hi)


def shares(var: Mapping) -> dict:
    """The share of the predictive variance of whole events carried by each component, from {model: (events,)
    predictive variances}: {component: {'share': 1 - sum V(without it) / sum V(full), 'lo', 'hi': the quartiles of
    the same quantity event by event}}, and under 'not attributed' the remainder of the pooled shares to one."""
    full = np.asarray(var[FULL], np.float64)
    out = {}
    for comp, model in REMOVED.items():
        less = np.asarray(var[model], np.float64)
        ok = full > 0
        per = 1.0 - less[ok] / full[ok]
        lo, hi = (float(v) for v in np.quantile(per, [0.25, 0.75])) if per.size else (float("nan"),) * 2
        out[comp] = {"share": float(1.0 - less.sum() / full.sum()) if full.sum() > 0 else float("nan"),
                     "lo": lo, "hi": hi}
    rest = 1.0 - sum(v["share"] for v in out.values())
    out["not attributed"] = {"share": float(rest), "lo": float("nan"), "hi": float("nan")}
    return out


def scaling_figure(rows: Sequence[Mapping], stem, *, title: str = "") -> list:
    """Spread of the log-area score against the size of the unit, one curve per series (the models and the observed
    spread); rows {'series', 'chips', 'spread', 'unit'}. The sub-event units are joined by a line; the whole event
    is drawn as an open marker at the median number of chips of an event, marked by a dotted vertical line. Both
    axes are logarithmic. The rows are written to <stem>.csv."""
    plt = viz._plt()
    write_csv(Path(stem).with_suffix(".csv"), rows)
    fig, ax = plt.subplots(figsize=(3.9, 2.8))
    ok = [x for x in rows if np.isfinite(x["spread"]) and x["spread"] > 0]
    names = list(dict.fromkeys(str(x["series"]) for x in rows))
    whole = sorted({float(x["chips"]) for x in ok if x["unit"] == EVENT})
    for i, name in enumerate(names):
        observed = name.startswith("observed")
        col = "0.1" if observed else viz.PALETTE[i % len(viz.PALETTE)]
        mark = viz.MARKERS[i % len(viz.MARKERS)]
        pts = sorted((x for x in ok if str(x["series"]) == name and x["unit"] != EVENT), key=lambda x: x["chips"])
        ax.plot([x["chips"] for x in pts], [x["spread"] for x in pts], color=col, marker=mark,
                ls="--" if observed else "-", lw=1.6 if observed else 1.2, label=name)
        for x in ok:
            if str(x["series"]) == name and x["unit"] == EVENT:
                ax.plot([x["chips"]], [x["spread"]], color=col, marker=mark, ms=6.5, mfc="white", mew=1.3, ls="none",
                        zorder=4)
    for v in whole:
        ax.axvline(v, color="0.35", lw=0.8, ls=":", label=f"whole event (open markers; median {v:g} chips)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    sizes = sorted({float(x["chips"]) for x in ok if x["unit"] != EVENT})
    if sizes:
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{t:g}" for t in sizes])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlim(min(sizes + whole) / 1.25, max(sizes + whole) * 1.25)
    PA._log_ticks(ax, x=False)
    ax.set_xlabel("chips in the unit")
    ax.set_ylabel("spread of the log-area score")
    if title:
        ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    return viz.save(fig, stem)


def ratio_figure(rows: Sequence[Mapping], stem, *, tolerance: float, title: str = "") -> list:
    """Predicted / observed spread of whole events, one line per model and one colour per hazard, with the bootstrap
    interval as a bar, on a logarithmic axis; the band of gate M6 is shaded. Rows {'model', 'hazard', 'ratio', 'lo',
    'hi'}; they are written to <stem>.csv."""
    plt = viz._plt()
    write_csv(Path(stem).with_suffix(".csv"), rows)
    models = list(dict.fromkeys(str(x["model"]) for x in rows))
    hazards = list(dict.fromkeys(str(x["hazard"]) for x in rows))
    fig, ax = plt.subplots(figsize=(3.9, 0.8 + 0.3 * max(len(models), 1)))
    ax.axvspan(1.0 - tolerance, 1.0 + tolerance, color="0.85", lw=0, label=f"gate M6: within {tolerance:.0%}")
    ax.axvline(1.0, color="0.3", lw=0.8)
    for j, name in enumerate(hazards):
        pts = [x for x in rows if str(x["hazard"]) == name and np.isfinite(x["ratio"]) and x["ratio"] > 0]
        if not pts:
            continue
        ys = np.array([len(models) - 1 - models.index(str(x["model"])) for x in pts]) \
            - (j - (len(hazards) - 1) / 2) * 0.5 / len(hazards)
        est = np.array([x["ratio"] for x in pts])
        col = viz.PALETTE[j % len(viz.PALETTE)]
        ax.errorbar(est, ys, xerr=viz.whiskers(est, [x["lo"] for x in pts], [x["hi"] for x in pts]), fmt="none",
                    ecolor=col, elinewidth=1.1)
        ax.plot(est, ys, viz.MARKERS[j % len(viz.MARKERS)], color=col, label=name)
    ax.set_xscale("log")
    PA._log_ticks(ax, y=False)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models[::-1])
    ax.set_ylim(-0.6, len(models) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("predicted / observed spread of the log-area score\n(whole held-out events; 90 % bootstrap interval)")
    if title:
        ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    return viz.save(fig, stem)


# ------------------------------------------------------------------------------------------- one hazard
def _scope(r: R12, scope, s: Mapping) -> dict:
    """The three analyses of one hazard (module docstring): the held-out rows of every unit size, the components
    per fold and the counts of everything left out."""
    store = E.store_of(r, scope)
    un = U.Units.open(r, scope, store, r.stage_dir("tables") / "units" / scope.name)
    k, draws = store.k, int(s["draws"])
    sizes = sorted({int(m) for m in s["unit_sizes"]})
    if not sizes or sizes[0] < 1:
        raise ValueError(f"r12.budget.unit_sizes must be positive integers, got {s['unit_sizes']}")
    loaded, unlabelled = {}, 0
    for name in progress(store.names(corpus=True), desc=f"budget ({scope.name}): reading the chip summaries", unit="event"):
        eu = un.load(name)
        if eu.target().pixels <= 0:                      # no labelled pixel: no area (left out as in the stage mixed)
            unlabelled += 1
            continue
        loaded[name] = eu
    corpus = list(loaded)
    groups = {n: unit_index(loaded[n].event, len(loaded[n].event.chips), sizes) for n in corpus}
    labels = sizes + [EVENT]
    held = {lab: [] for lab in labels}                   # per unit size: one entry per held-out event with usable units
    left = {lab: {"without hazard in the labels": 0, "no usable training unit of the fold": 0} for lab in labels}
    comps, comp_rows = {}, []
    with progress(total=len(corpus) * k, desc=f"budget ({scope.name}): simulating the readings", unit="reading") as bar:
        for f in range(k):
            train = [n for n in corpus if store.events[n].fold != f]
            tested = [n for n in corpus if store.events[n].fold == f]
            U.assert_cross_fitted(store, train, f, tested)
            comp, info = MX.fit_components([loaded[n].training(f) for n in train], float(s["max_chip_var"]),
                                           float(s["max_block_var"]))
            comps[str(f)] = {**info, "training_events": len(train), "tested_events": len(tested)}
            carried = np.concatenate([comp.block * block_factors(loaded[n].target()) for n in tested]) if tested \
                else np.zeros(0)
            comp_rows.append({"hazard": scope.name, "fold": f, "training events": len(train), "chips": info["chips"],
                              "blocks": info["blocks"], **{f"{key} (raw)": v for key, v in info["raw"].items()},
                              **{f"{key} (used)": v for key, v in info["used"].items()},
                              "block x f (median over held-out chips)": U.median(carried),
                              "held-out chips with block x f above chip": int((carried > comp.chip).sum()),
                              "held-out chips": int(carried.size)})
            training = []
            for n in train:
                training.append(reading_budget(loaded[n].training(f), comp, groups[n],
                                               rng_for(r.seed, "budget", scope.name, f, n, "training"), draws))
                bar.update(1)
            centre = centres(training)
            del training
            for n in tested:
                rd = loaded[n].target()
                stats = reading_budget(rd, comp, groups[n], rng_for(r.seed, "budget", scope.name, f, n, "target"),
                                       draws, models=NESTED + (NO_BLOCK, NO_CHIP))
                bar.update(1)
                for lab, st in stats.items():
                    keep = usable(st)
                    left[lab]["without hazard in the labels"] += int((~keep).sum())
                    if not keep.any():
                        continue
                    if lab not in centre:
                        left[lab]["no usable training unit of the fold"] += int(keep.sum())
                        continue
                    c = centred(st, centre[lab])
                    held[lab].append({"event": n, "fold": f, "group": rd.event.group, "source": rd.event.source,
                                      "chips": len(rd.n), "centre": centre[lab]["score"], **c})
    return {"held": held, "left": left, "unlabelled": unlabelled, "components": comps, "component_rows": comp_rows,
            "labels": labels, "corpus": len(corpus)}


def _pool(entries: Sequence[Mapping], key: str, model: str | None = None) -> np.ndarray:
    """The values of every unit of a list of held-out entries, concatenated (of one model for 'square' and 'var')."""
    parts = [np.atleast_1d(e[key] if model is None else e[key][model]) for e in entries]
    return np.concatenate(parts) if parts else np.zeros(0)


def _summarise(r: R12, scope, m: dict, s: Mapping) -> dict:
    """Tables of one hazard from the held-out rows of `_scope`: the predictive check, the scaling law, the shares."""
    name = scope.name
    events = m["held"][EVENT]
    n_events = len(events)
    if n_events == 0:
        raise DataProblem(f"budget ({name}): no held-out event with hazard in its labels")
    resid = _pool(events, "resid")
    link = [e["group"] for e in events]
    whole = spread(resid, {mod: _pool(events, "square", mod) for mod in LADDER},
                   {mod: _pool(events, "var", mod) for mod in LADDER})
    check = []
    for mod in LADDER:
        v = whole["models"][mod]
        lo, hi = ratio_interval(_pool(events, "square", mod), resid, link,
                                rng_for(r.seed, "budget", "bootstrap", name, mod), r.n_boot)
        check.append({"hazard": name, "model": mod, "events": n_events, "predicted sd": v["predicted"],
                      "observed sd": whole["observed"], "predicted / observed": v["ratio"], "ratio lo": lo,
                      "ratio hi": hi, "predicted sd (variance only)": v["variance_only"],
                      "median predictive sd": v["median_sd"], "robust observed sd": whole["observed_robust"],
                      "robust ratio": v["ratio_robust"]})
    full = whole["models"][FULL]
    enough = n_events >= int(s["min_events"])
    state = judge(full["predicted"], whole["observed"]) if enough else None
    median_chips = float(np.median([e["chips"] for e in events]))
    scaling, curve = [], []
    for lab in m["labels"]:
        part = m["held"][lab]
        res = _pool(part, "resid")
        sp = spread(res, {mod: _pool(part, "square", mod) for mod in LADDER},
                    {mod: _pool(part, "var", mod) for mod in LADDER})
        shown = sp["units"] >= int(s["min_units"]) or lab == EVENT
        row = {"hazard": name, "unit": lab if lab == EVENT else f"{lab} chips" if lab > 1 else "1 chip",
               "chips": median_chips if lab == EVENT else float(lab), "units": sp["units"], "events": len(part),
               "left out: no hazard": m["left"][lab]["without hazard in the labels"],
               "left out: no training unit": m["left"][lab]["no usable training unit of the fold"],
               "reported": bool(shown), "observed": sp["observed"], "observed (robust)": sp["observed_robust"],
               **{mod: sp["models"][mod]["predicted"] for mod in LADDER},
               **{f"{mod} (median sd)": sp["models"][mod]["median_sd"] for mod in LADDER}}
        scaling.append(row)
        if shown and sp["units"] > 0:
            x = {"hazard": name, "unit": EVENT if lab == EVENT else "units", "chips": row["chips"], "units": sp["units"]}
            curve += [{**x, "series": mod, "spread": sp["models"][mod]["predicted"]} for mod in LADDER]
            curve.append({**x, "series": "observed", "spread": sp["observed"]})
    sh = shares({mod: _pool(events, "var", mod) for mod in (FULL,) + tuple(REMOVED.values())})
    share_rows = [{"hazard": name, "component": comp, "share": v["share"], "lo": v["lo"], "hi": v["hi"],
                   "events": n_events} for comp, v in sh.items()]
    event_rows = [{"hazard": name, "event": e["event"], "fold": e["fold"], "source": e["source"], "chips": e["chips"],
                   "true": float(e["true"][0]), "pred": float(e["pred"][0]), "score": float(e["score"][0]),
                   "training centre": e["centre"], "centred score": float(e["resid"][0]),
                   **{f"sd, {mod}": float(np.sqrt(e["var"][mod][0])) for mod in LADDER},
                   **{f"root mean square, {mod}": float(np.sqrt(e["square"][mod][0])) for mod in LADDER}}
                  for e in events]
    unit_rows = [{"hazard": name, "event": e["event"], "fold": e["fold"], "chips": lab, "unit": int(u),
                  "true": float(e["true"][i]), "pred": float(e["pred"][i]), "centred score": float(e["resid"][i]),
                  **{f"sd, {mod}": float(np.sqrt(e["var"][mod][i])) for mod in LADDER}}
                 for lab in m["labels"] if lab != EVENT for e in m["held"][lab] for i, u in enumerate(e["index"])]
    return {"check": check, "scaling": scaling, "curve": curve, "shares": share_rows, "event_rows": event_rows,
            "unit_rows": unit_rows, "state": state, "median_chips": median_chips,
            "info": {"events": n_events, "corpus_events": m["corpus"], "without_labelled_pixel": m["unlabelled"],
                     "without_hazard": m["left"][EVENT]["without hazard in the labels"],
                     "without_training_centre": m["left"][EVENT]["no usable training unit of the fold"],
                     "judged": bool(enough), "observed": whole["observed"], "observed_robust": whole["observed_robust"],
                     "predicted": {mod: whole["models"][mod]["predicted"] for mod in LADDER},
                     "variance_only": {mod: whole["models"][mod]["variance_only"] for mod in LADDER},
                     "ratio": {mod: whole["models"][mod]["ratio"] for mod in LADDER},
                     "ratio_interval": {x["model"]: [x["ratio lo"], x["ratio hi"]] for x in check},
                     "ratio_robust": {mod: whole["models"][mod]["ratio_robust"] for mod in LADDER},
                     "shares": {comp: v["share"] for comp, v in sh.items()}, "median_chips": median_chips,
                     "pass": state}}


def run(r: R12, out: Path) -> dict:
    """The stage: the three analyses for every primary hazard that is ready, their tables and figures, gate M6."""
    s = r.stage_settings("budget", DEFAULTS)
    tol = GATE["tolerance"]

    def work(scope) -> dict:
        raw = _scope(r, scope, s)
        m = {**_summarise(r, scope, raw, s), "components": raw["components"], "component_rows": raw["component_rows"]}
        info = m["info"]
        log.info(f"budget ({scope.name}): {info['events']} held-out events compared, of {info['corpus_events']} with "
                 f"a labelled pixel; left out: {info['without_hazard']} without hazard in their labels, "
                 f"{info['without_training_centre']} without a training centre, {info['without_labelled_pixel']} "
                 "without a labelled pixel")
        if not info["judged"]:
            log.warning(f"budget ({scope.name}): {info['events']} usable held-out events, fewer than "
                        f"r12.budget.min_events = {s['min_events']}: the gate is not judged on this hazard")
        log_table(f"budget ({scope.name}): variance components per fold (all training events of the fold, inner "
                  "views; logit units squared; negative raw estimates are used as zero; the last two columns: the block variance "
                  "carried to the area-matching offset of a held-out chip, which the chip variance bounds)",
                  [{"fold": x["fold"], "training events": x["training events"], "chips": x["chips"],
                    "blocks": x["blocks"], "event": x["event (raw)"], "chip": x["chip (raw)"],
                    "block within chip": x["block (raw)"], "mean offset": x["mean (raw)"],
                    "block at chip level (median block x f)": x["block x f (median over held-out chips)"],
                    "chips where it exceeds chip": f"{x['held-out chips with block x f above chip']} of "
                                                   f"{x['held-out chips']}"} for x in m["component_rows"]],
                  max_width=44)
        show = lambda rows, drop: [{key: v for key, v in x.items() if key not in drop} for x in rows]
        log_table(f"budget ({scope.name}): predictive check on whole held-out events: spread of the centred log-area "
                  f"score, predicted against observed (gate M6: the full model within {tol:.0%}; ratio with the 90 % "
                  "bootstrap interval over linked groups)", show(m["check"], ("hazard", "events")), max_width=30)
        log_table(f"budget ({scope.name}): scaling law: observed and predicted spread by size of the unit (the event "
                  f"at its median size, {m['median_chips']:g} chips)",
                  show(m["scaling"], ("hazard", "chips") + tuple(f"{mod} (median sd)" for mod in LADDER)), max_width=30)
        log_table(f"budget ({scope.name}): share of the predictive variance of the log area of whole events "
                  "(pooled over events; quartiles of the event-wise shares)", show(m["shares"], ("hazard", "events")))
        return m

    def write(done: Mapping[str, dict]) -> None:
        every = lambda key: [x for m in done.values() for x in m[key]]
        write_csv(out / "components.csv", every("component_rows"))
        write_csv(out / "check.csv", every("check"))
        write_csv(out / "scaling.csv", every("scaling"))
        write_csv(out / "shares.csv", every("shares"))
        write_csv(out / "events.csv", every("event_rows"))
        write_csv(out / "units.csv", every("unit_rows"))
        for name, m in done.items():
            if m["curve"]:
                scaling_figure(m["curve"], out / f"scaling_{name}",
                               title=f"Spread against unit size: {r_label(r, name)}")
        ratio_figure([{"model": x["model"], "hazard": x["hazard"], "ratio": x["predicted / observed"],
                       "lo": x["ratio lo"], "hi": x["ratio hi"]} for x in every("check")], out / "check_ratio",
                     tolerance=tol, title="Do the components predict the spread?")
        PA.dots([{"label": x["component"], "series": x["hazard"], "value": x["share"], "lo": x["lo"], "hi": x["hi"]}
                 for x in every("shares")], out / "share_dots", label="label", value="value", lo="lo", hi="hi",
                series="series", xlabel="share of the predictive variance of the log area (whole events)",
                title="What carries the width")

    done, failed, missing = U.over_hazards(r, "budget", work, write)
    hazards = {n: m["info"] for n, m in done.items()}
    passed, note = U.gate_state(r, {n: h["pass"] for n, h in hazards.items()}, failed, missing)
    word = lambda v: "not judged" if v is None else "yes" if v else "no"
    why = "; ".join(
        f"{n}: predicted sd {h['predicted'][FULL]:.3f} against observed {h['observed']:.3f} over {h['events']} "
        f"held-out events (ratio {h['ratio'][FULL]:.2f} [{h['ratio_interval'][FULL][0]:.2f}, "
        f"{h['ratio_interval'][FULL][1]:.2f}], needs {1 - tol:.2f} to {1 + tol:.2f}: {word(h['pass'])}; robust ratio "
        f"{h['ratio_robust'][FULL]:.2f}); ratios of the nested models: "
        + ", ".join(f"{mod} {h['ratio'][mod]:.2f}" for mod in LADDER[:-1])
        + "; shares of the variance: " + ", ".join(f"{c} {round(v, 2) + 0.0:.0%}" for c, v in h["shares"].items())
        + f"; left out {h['without_hazard']} events without hazard in their labels" for n, h in hazards.items())
    why += f"; {note}" if note else ""
    verdict = r.verdict(passed, min(h["events"] for h in hazards.values()))
    log_table("budget: gate", [{"gate": "M6", "verdict": verdict, "why": why}], max_width=200)
    return {"verdict": verdict, "why": why,
            "checks": {"M6": {"verdict": verdict, "why": why, "by_hazard": {n: h["pass"] for n, h in hazards.items()}}},
            "gate": GATE, "hazards": hazards, "components": {n: m["components"] for n, m in done.items()},
            "not_ready": missing, "failed": failed,
            "stamp": str([(n, h["events"], round(h["predicted"][FULL], 5), round(h["observed"], 5))
                          for n, h in hazards.items()]) + str(sorted(failed))}


def r_label(r: R12, name: str) -> str:
    """The label of a primary scope ('floods', 'burned area') from its name."""
    return next((sc.label for sc in r.scopes() if sc.name == name), name)
