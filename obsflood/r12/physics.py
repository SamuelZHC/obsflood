"""Stage `physics` (check R8, reported; docs/dev/R14_SPEC.md section 3): event-level covariates of the scene and of
the acquisition, built from what the chip sets and the label-free tile metadata already hold, and the regression of
the event error on them. Nothing here is a gate; every number is reported.

No label is opened. A chip is read through `read_chip` with the keys of CHIP_KEYS only (`sar`, `valid` and the
optional scene layers); `label`, `label_alt` and `label_frac` are never requested, and a chip that came back with one
of them stops the stage. The targets come from the event table and the chip summaries of the stage `tables`.

Events: the held-out corpus events of the two primary scopes (floods, burned area). The second architecture reads
the same chips, so it shares the covariates and has its own targets.

Covariates of a chip (it *carries* a covariate when the value below is a number)

    backscatter before the event   pixels: `valid`, and pre VV and pre VH inside the physical range of
                                   learn.channels.SAR_DB_RANGE (channel names from the metadata `sar_channels`); at
                                   least `min_pixels` of them. Median and spread (inter-quartile range) of VV, of VH
                                   and of VH - VV, in dB
    change                         the same pixels with the post image also inside the range: median and spread of
                                   post - pre in VV and in VH, and the share of these pixels whose VV fell by more
                                   than `strong_decrease_db`
    acquisition                    floods: days from the nominal date to the pass (metadata `lag_hours` / 24), the
                                   median of `archive_depth` over valid pixels. Burned area (metadata `times`): hours
                                   from the `event` image to the `post_event` image, days from the `pre_event` image
                                   to the `event` image. Both: the local solar hour of the post image (UTC hour +
                                   longitude / 15) when the time stamp carries a time of day (a date, or midnight
                                   exactly, does not) and the chip has a footprint
    acquisition, pass              floods only, from the metadata of the processed radar layer (`unified`) of the tile
                                   behind the chip (chip metadata `source = "corpus:<tile>"`): orbit direction,
                                   platform, how the pass was matched (categories); local solar hour of the pass,
                                   days from the nominal date to the pass, depth of the archive. Read as metadata
                                   only (`TileStore.read(tile, "unified", keys=[])`), through the store of the run so
                                   that its guard decides first: a tile the guard does not allow, or that the
                                   measurement seal protects, is not opened and is counted. Without a corpus root
                                   (synthetic runs, another machine) the group is skipped with a counted reason. The
                                   relative orbit is written to covariates.csv (the most frequent one of the event)
                                   but takes no part in a fit: it is a label with up to 175 values
    land cover                     `worldcover` where present: shares of the pixels with a class (0 = no data
                                   excluded, at least `min_pixels`): tree cover (10), shrub and grass (20, 30),
                                   cropland (40), built-up (50), bare (60), permanent water (80), wetland (90, 95)
    terrain                        `hand`, `slope` where present: medians over the finite pixels (at least
                                   `min_pixels`); `geom`: the shares of all pixels with the layover bit and with the
                                   shadow bit
    water occurrence               `jrc` where present: the share of the pixels with a value (255 = none) whose
                                   occurrence is at least `permanent_jrc` per cent
    position                       absolute latitude of the event centre, season (sine and cosine; explain.season),
                                   continent of the event centre (obsflood.geo.continent_of), from the chip boxes of
                                   the design and the day of the event table

Event value: over the chips of the event that carry the covariate, the MEAN of a share (every name in SHARES), the
MEDIAN of every other number (medians, spreads, days, hours, depths), the most frequent category (ties: the first in
alphabetical order). An event *has* a covariate when at least half of its chips carry it (`min_chip_share`);
covariates.csv gives the value of every event with at least one such chip and, per group, the smallest carried
share of its covariates. Nothing is imputed.

Fits (ridge of round 12, `explain.cv_r2`: folds of whole linked groups, bootstrap interval over linked groups). Per
scope (primary and second architecture) and target:

    event score         s = log((A + 1) / (P + 1)) of the target reading
    absolute score      |s|
    mean chip offset    the mean of the area-matching offsets of the event's chips that are identified
                        (`units.usable_blocks` with `max_chip_var`, as the stage explain selects them); an event
                        without one is left out of the fits of this target and counted

and per covariate set, on the events that have every covariate of the set, three fits on the same events:

    base                label source, size, predicted share (the always-available columns of the stage explain)
    set                 the covariates of the set alone
    base + set          both; the difference to `base` is what the set adds

The folds depend on the linked groups, the scope and the target only, so the three fits of a set, and the fits of
two sets on the same events, are scored on the same folds.

Sets: each group, and `all available groups`: the groups that at least `all_share` of the hazard's events have
(named in the row). Inside a group a covariate that fewer than `group_share` of the events of the group's
best-covered covariate have is left out of its fits (coverage.csv says so), so that one rarely filled field does
not empty the group. A category becomes one column per value. A set on fewer than `min_fit_events` events is
reported as not made. Standardised coefficients are written for every `base + set` fit.

Incidence angle is not stored by the processing chain (it uses a constant) and is not derived here.
"""
from __future__ import annotations

import datetime
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..console import get_logger, log_table, progress
from ..geo import continent_of
from ..io import write_csv
from ..learn.channels import SAR_DB_RANGE
from ..schema import GEOM_LAYOVER, GEOM_SHADOW
from . import events as E
from . import explain as XP
from . import plots_area as PA
from . import tables as TB
from . import units as U
from .core import DataProblem, MissingInput, R12, hashed_subset, rng_for
from .viz import PALETTE, _plt, save

log = get_logger("r12")
DEFAULTS = {"max_chips_per_event": 0,        # 0: every scored chip of the design; else a seeded subset per event
            "min_pixels": 100,               # pixels a chip needs for a statistic of a layer
            "strong_decrease_db": 3.0,       # a strong decrease: VV fell by more than this
            "permanent_jrc": 50,             # occurrence (per cent) from which a pixel counts as permanent water
            "min_chip_share": 0.5,           # an event has a covariate when this share of its chips carries it
            "group_share": 0.5,              # a covariate enters its group's fits with this share of the best one
            "all_share": 0.8,                # a group enters `all available groups` with this share of the events
            "max_chip_var": XP.DEFAULTS["max_chip_var"],
            "cv_folds": 5, "min_fit_events": 12, "workers": 4}
QUICK: dict = {}
SYNTHETIC = {"cv_folds": 3, "min_fit_events": 6, "workers": 0}

CHIP_KEYS = ("sar", "valid", "archive_depth", "geom", "worldcover", "hand", "slope", "jrc")
LABEL_KEYS = frozenset({"label", "label_alt", "label_frac"})
NO_INCIDENCE = "incidence angle is not stored by the processing chain (it uses a constant) and is not derived"

WORLDCOVER = {"tree cover share": (10,), "shrub and grass share": (20, 30), "cropland share": (40,),
              "built-up share": (50,), "bare share": (60,), "permanent water share": (80,),
              "wetland share": (90, 95)}
BACKSCATTER = ("pre VV median (dB)", "pre VV spread (dB)", "pre VH median (dB)", "pre VH spread (dB)",
               "pre VH - VV median (dB)", "pre VH - VV spread (dB)")
CHANGE = ("change VV median (dB)", "change VV spread (dB)", "change VH median (dB)", "change VH spread (dB)",
          "strong VV decrease share")
LAG_DAYS, DEPTH, POST_HOUR = "days from the nominal date to the pass", "archive depth", "local hour of the post image"
EVENT_TO_POST, PRE_TO_EVENT = "hours from the event image to the post image", "days from the pre image to the event image"
ORBIT, PLATFORM, MATCH = "orbit direction", "platform", "post match"
PASS_HOUR, PASS_DAYS, PASS_DEPTH = "local hour of the pass", "days from the nominal date to the pass (tile)", \
    "archive depth (tile)"
RELATIVE_ORBIT = "relative orbit"
LATITUDE, SEASON_SIN, SEASON_COS, CONTINENT = "absolute latitude", "season (sine)", "season (cosine)", "continent"
JRC = "JRC permanent-water share"
PASS_GROUP = "acquisition, pass"
GROUPS = {"backscatter before the event": BACKSCATTER,
          "change": CHANGE,
          "acquisition": (LAG_DAYS, DEPTH, EVENT_TO_POST, PRE_TO_EVENT, POST_HOUR),
          PASS_GROUP: (ORBIT, PLATFORM, MATCH, PASS_HOUR, PASS_DAYS, PASS_DEPTH),
          "land cover": tuple(WORLDCOVER),
          "terrain": ("HAND median (m)", "slope median (degrees)", "layover share", "shadow share"),
          "water occurrence": (JRC,),
          "position": (LATITUDE, SEASON_SIN, SEASON_COS, CONTINENT)}
CATEGORIES = (ORBIT, PLATFORM, MATCH, CONTINENT)
SHARES = frozenset(WORLDCOVER) | {"strong VV decrease share", "layover share", "shadow share", JRC}
DESCRIPTIVE = (RELATIVE_ORBIT,)                      # written to covariates.csv, in no fit
EVENT_LEVEL = GROUPS["position"]                     # from the design and the event table, not from a chip
TARGETS = ("event score", "absolute score", "mean chip offset")
ALL = "all available groups"
BASE = XP.BASE


# ------------------------------------------------------------------------------------------- one chip
def read_chip(chipset, chip_id: str) -> dict:
    """The arrays of CHIP_KEYS a chip holds, with its metadata. No label array is asked for, and none may come
    back."""
    if LABEL_KEYS & set(CHIP_KEYS):
        raise AssertionError("physics: a label array among the chip keys")
    chip = chipset.load(chip_id, list(CHIP_KEYS))
    opened = LABEL_KEYS & set(chip)
    if opened:
        raise AssertionError(f"physics: the chip loader returned label arrays {sorted(opened)}")
    return chip


def _quartiles(x: np.ndarray) -> tuple[float, float]:
    """(median, inter-quartile range) of a non-empty 1-D array."""
    q25, q50, q75 = np.percentile(x, [25.0, 50.0, 75.0])
    return float(q50), float(q75 - q25)


def _physical(x: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.isfinite(x) & (x >= SAR_DB_RANGE[0]) & (x <= SAR_DB_RANGE[1])


def parse_instant(text) -> tuple[datetime.datetime | None, bool]:
    """(UTC instant, whether the stamp carries a time of day) of an ISO time stamp; (None, False) when unreadable. A
    date alone, or midnight exactly, carries no time of day."""
    t = str(text or "").strip()
    if len(t) < 10:
        return None, False
    try:
        d = datetime.datetime.fromisoformat(t.replace("Z", "+00:00"))
    except ValueError:
        try:
            d = datetime.datetime.fromisoformat(t[:10])
        except ValueError:
            return None, False
    if d.tzinfo is None:
        d = d.replace(tzinfo=datetime.timezone.utc)
    d = d.astimezone(datetime.timezone.utc)
    return d, bool(len(t) > 10 and d.time() != datetime.time(0, 0))


def local_hour(instant: datetime.datetime, lon: float) -> float:
    """Local solar hour in [0, 24) of a UTC instant at a longitude."""
    return float((instant.hour + instant.minute / 60.0 + instant.second / 3600.0 + float(lon) / 15.0) % 24.0)


def box_lon(box) -> float:
    b = np.asarray(box, np.float64).ravel()
    return float(0.5 * (b[0] + b[2])) if b.size == 4 and np.isfinite(b).all() else float("nan")


def time_covariates(meta: Mapping, lon: float) -> dict:
    """The acquisition covariates the metadata of a chip allows (module docstring)."""
    out: dict = {}
    lag = meta.get("lag_hours")
    if isinstance(lag, (int, float)) and not isinstance(lag, bool) and math.isfinite(float(lag)):
        out[LAG_DAYS] = float(lag) / 24.0
    times = meta.get("times") if isinstance(meta.get("times"), Mapping) else {}
    stamp = {k: parse_instant(times.get(k)) for k in ("pre_event", "event", "post_event")}
    if stamp["event"][0] is not None and stamp["post_event"][0] is not None \
            and stamp["event"][1] and stamp["post_event"][1]:
        out[EVENT_TO_POST] = (stamp["post_event"][0] - stamp["event"][0]).total_seconds() / 3600.0
    if stamp["event"][0] is not None and stamp["pre_event"][0] is not None:
        out[PRE_TO_EVENT] = (stamp["event"][0] - stamp["pre_event"][0]).total_seconds() / 86400.0
    post, timed = parse_instant(meta.get("post_time"))
    if post is not None and timed and math.isfinite(lon):
        out[POST_HOUR] = local_hour(post, lon)
    return out


def chip_covariates(chip: Mapping, s: Mapping, lon: float = float("nan")) -> dict:
    """{covariate: value} of one chip: only the covariates the chip carries (module docstring)."""
    meta = chip.get("meta") or {}
    need = int(s["min_pixels"])
    out = time_covariates(meta, lon)
    valid = np.asarray(chip["valid"]).astype(bool) if "valid" in chip else None
    names = [str(n) for n in meta.get("sar_channels") or []]
    if "sar" in chip and valid is not None and {"pre_vv", "pre_vh"} <= set(names):
        sar = np.asarray(chip["sar"], np.float32)
        pv, ph = sar[names.index("pre_vv")], sar[names.index("pre_vh")]
        ok = valid & _physical(pv) & _physical(ph)
        if int(ok.sum()) >= need:
            a, b = pv[ok].astype(np.float64), ph[ok].astype(np.float64)
            for key, x in (("pre VV", a), ("pre VH", b), ("pre VH - VV", b - a)):
                out[f"{key} median (dB)"], out[f"{key} spread (dB)"] = _quartiles(x)
        if {"post_vv", "post_vh"} <= set(names):
            qv, qh = sar[names.index("post_vv")], sar[names.index("post_vh")]
            both = ok & _physical(qv) & _physical(qh)
            if int(both.sum()) >= need:
                dv = qv[both].astype(np.float64) - pv[both].astype(np.float64)
                dh = qh[both].astype(np.float64) - ph[both].astype(np.float64)
                out["change VV median (dB)"], out["change VV spread (dB)"] = _quartiles(dv)
                out["change VH median (dB)"], out["change VH spread (dB)"] = _quartiles(dh)
                out["strong VV decrease share"] = float(np.mean(dv < -float(s["strong_decrease_db"])))
    if "archive_depth" in chip and valid is not None and int(valid.sum()) >= need:
        out[DEPTH] = float(np.median(np.asarray(chip["archive_depth"])[valid]))
    if "worldcover" in chip:
        wc = np.asarray(chip["worldcover"])
        known = wc != 0
        n = int(known.sum())
        if n >= need:
            for name, codes in WORLDCOVER.items():
                out[name] = float(np.isin(wc[known], codes).sum()) / n
    for key, name in (("hand", "HAND median (m)"), ("slope", "slope median (degrees)")):
        if key in chip:
            x = np.asarray(chip[key], np.float32)
            x = x[np.isfinite(x)]
            if x.size >= need:
                out[name] = float(np.median(x))
    if "geom" in chip:
        g = np.asarray(chip["geom"])
        if g.size:
            out["layover share"] = float(np.mean((g & GEOM_LAYOVER) > 0))
            out["shadow share"] = float(np.mean((g & GEOM_SHADOW) > 0))
    if "jrc" in chip:
        j = np.asarray(chip["jrc"])
        known = j != 255
        n = int(known.sum())
        if n >= need:
            out[JRC] = float((j[known] >= int(s["permanent_jrc"])).sum()) / n
    return out


# ------------------------------------------------------------------------------------------- the tile behind a chip
def tile_of(meta: Mapping) -> str | None:
    """The corpus tile a chip was cut from (metadata `source = "corpus:<tile>"`), or None."""
    source = str(meta.get("source") or "")
    tile = source[len("corpus:"):] if source.startswith("corpus:") else ""
    return tile if "/" in tile else None


def pass_covariates(meta: Mapping, lon: float = float("nan")) -> dict:
    """The acquisition covariates in the metadata of a `unified` layer (numbers and categories)."""
    out: dict = {}
    post = meta.get("post_pass") if isinstance(meta.get("post_pass"), Mapping) else {}
    orbit = meta.get("orbit") if isinstance(meta.get("orbit"), Mapping) else {}
    pick = lambda key: next((v for v in (meta.get(key), orbit.get(key), post.get(key)) if v not in (None, "")), None)
    state = str(pick("orbit_state") or "").lower()
    if state in ("ascending", "descending"):
        out[ORBIT] = state
    platform = str(pick("platform") or "").upper()
    if platform and platform != "UNKNOWN":
        out[PLATFORM] = platform
    if meta.get("post_match"):
        out[MATCH] = str(meta["post_match"])
    for key, name in (("post_offset_days", PASS_DAYS), ("archive_depth", PASS_DEPTH)):
        v = meta.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            out[name] = float(v)
    rel = pick("relative_orbit")
    if isinstance(rel, (int, float)) and not isinstance(rel, bool) and math.isfinite(float(rel)):
        out[RELATIVE_ORBIT] = str(int(rel))
    instant, timed = parse_instant(post.get("datetime"))
    if instant is not None and timed and math.isfinite(lon):
        out[PASS_HOUR] = local_hour(instant, lon)
    return out


class Passes:
    """The `unified` metadata of the tiles behind chips, through the store of the run. Counts why a chip got none;
    never keeps or reports a tile identifier beyond its own cache."""

    def __init__(self, r: R12, hazard: str):
        self.counts: Counter = Counter()
        self.cache: dict = {}
        self.store, self.reason = None, ""
        if hazard != "flood":
            self.reason = "the chips of this hazard are not cut from corpus tiles"
        elif r.synthetic:
            self.reason = "synthetic run: no corpus"
        else:
            corpus = r.corpus
            if corpus is None:
                self.reason = "no corpus root with a frozen manifest on this machine"
            else:
                self.store = corpus[0]

    def meta(self, tile: str) -> dict | None:
        if tile in self.cache:
            return self.cache[tile]
        store, out, why = self.store, None, ""
        guard = getattr(store, "guard", None)
        try:
            if guard is None:
                why = "no label guard on the store"
            elif not guard.allowed(tile) or guard.is_measure_sealed(tile):
                why = "tile withheld by the guard"
            elif not store.has(tile, "unified"):
                why = "tile without the processed radar layer"
            else:
                out = dict(store.read(tile, "unified", keys=[], purpose="r14_physics").get("meta") or {})
        except Exception as exc:  # noqa: BLE001 - counted by type; a tile is never named
            out, why = None, f"unreadable ({type(exc).__name__})"
        self.cache[tile] = out
        self.counts["tiles read" if out is not None else f"tiles: {why}"] += 1
        return out

    def of_chip(self, meta: Mapping, lon: float) -> dict:
        if self.store is None:
            self.counts[f"chips skipped: {self.reason}"] += 1
            return {}
        tile = tile_of(meta)
        if tile is None:
            self.counts["chips whose source is not a corpus tile"] += 1
            return {}
        m = self.meta(tile)
        if m is None:
            self.counts["chips of a tile that was not read"] += 1
            return {}
        self.counts["chips with pass metadata"] += 1
        return pass_covariates(m, lon)


# ------------------------------------------------------------------------------------------- one event
def aggregate(per_chip: Sequence[Mapping], n_chips: int) -> tuple[dict, dict]:
    """({covariate: event value}, {covariate: share of the chips carrying it}) by the rules of the module
    docstring: mean of a share, median of another number, the most frequent category."""
    values, share = {}, {}
    names = sorted({k for c in per_chip for k in c})
    for name in names:
        got = [c[name] for c in per_chip if name in c]
        share[name] = len(got) / max(int(n_chips), 1)
        if isinstance(got[0], str):
            top = Counter(got).most_common()
            values[name] = sorted(k for k, n in top if n == top[0][1])[0]
        elif name in SHARES:
            values[name] = float(np.mean(got))
        else:
            values[name] = float(np.median(got))
    return values, share


class Covariates:
    """The covariates of the events of one hazard: `value[name]` (E,) floats (nan: none) or a list of categories
    (None: none), `share[name]` (E,) share of the event's chips carrying it."""

    def __init__(self, names: Sequence[str]):
        self.names = list(names)
        self.value: dict = {}
        self.share: dict = {}
        self.chips = np.zeros(len(self.names), np.int64)
        self.chips_with: Counter = Counter()

    def _column(self, name: str):
        if name not in self.value:
            n = len(self.names)
            self.value[name] = [None] * n if name in CATEGORIES + DESCRIPTIVE else np.full(n, np.nan)
            self.share[name] = np.zeros(n)
        return self.value[name]

    def put(self, i: int, values: Mapping, share: Mapping, chips: int) -> None:
        self.chips[i] = int(chips)
        for name, v in values.items():
            self._column(name)[i] = v
            self.share[name][i] = float(share[name])
            self.chips_with[name] += int(round(float(share[name]) * int(chips)))

    def put_event(self, name: str, column, has) -> None:
        """A covariate known per event (position): carried by every chip of the events that have it."""
        self.value[name] = column
        self.share[name] = np.asarray(has, np.float64)
        self.chips_with[name] = int(self.chips[np.asarray(has, bool)].sum())

    def has(self, name: str, min_share: float) -> np.ndarray:
        """(E,) events that have the covariate: carried by at least `min_share` of their chips."""
        if name not in self.value:
            return np.zeros(len(self.names), bool)
        v = self.value[name]
        known = np.array([x is not None for x in v]) if isinstance(v, list) else np.isfinite(v)
        return known & (self.share[name] >= float(min_share) - 1e-12)

    def group_plan(self, group: str, s: Mapping) -> tuple[list, list, np.ndarray]:
        """(covariates in the fits of the group, covariates left out, (E,) events that have all the kept ones)."""
        counts = {c: int(self.has(c, s["min_chip_share"]).sum()) for c in GROUPS[group]}
        best = max(counts.values(), default=0)
        kept = [c for c in GROUPS[group] if counts[c] > 0 and counts[c] >= float(s["group_share"]) * best]
        mask = np.ones(len(self.names), bool) if kept else np.zeros(len(self.names), bool)
        for c in kept:
            mask &= self.has(c, s["min_chip_share"])
        return kept, [c for c in GROUPS[group] if c not in kept], mask

    def columns(self, names: Sequence[str], mask: np.ndarray) -> tuple[np.ndarray, list]:
        """(design matrix of the events of `mask`, column names): a number is one column, a category one column per
        value it takes on these events."""
        idx = np.flatnonzero(mask)
        cols, out = [], []
        for name in names:
            v = self.value[name]
            if isinstance(v, list):
                got = [v[i] for i in idx]
                for level in sorted(set(got)):
                    cols.append(np.array([x == level for x in got], np.float64))
                    out.append(f"{name}: {level}")
            else:
                cols.append(np.asarray(v, np.float64)[idx])
                out.append(name)
        return (np.column_stack(cols) if cols else np.zeros((idx.size, 0))), out


def event_chips(ev: E.Event, cap: int, seed: int) -> list:
    """Indices of the chips of an event that are read: all of them, or a seeded subset of `cap`."""
    if cap <= 0 or len(ev.chips) <= cap:
        return list(range(len(ev.chips)))
    keep = set(hashed_subset(ev.chips, cap, seed))
    return [i for i, c in enumerate(ev.chips) if c in keep]


def hazard_covariates(r: R12, scope, table: TB.Table, store: E.Store, s: Mapping) -> tuple[Covariates, Passes]:
    """The covariates of the held-out corpus events of a primary scope (the rows of `table` with a fold)."""
    idx = np.flatnonzero(table.corpus)
    names = [table.names[i] for i in idx]
    cov = Covariates(names)
    passes = Passes(r, scope.hazard)
    workers = int(s["workers"])
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None

    def one(job):
        cs, cid, lon = job
        chip = read_chip(cs, cid)
        return chip_covariates(chip, s, lon), dict(chip.get("meta") or {})

    try:
        for i, name in enumerate(progress(names, desc=f"physics ({scope.name}): chip covariates", unit="event")):
            ev = store.events[name]
            cs = store.sets.get(ev.set)
            if cs is None:
                raise MissingInput(f"chip set {ev.set!r} of event {name} is not available")
            picked = event_chips(ev, int(s["max_chips_per_event"]), r.seed)
            jobs = [(cs, ev.chips[j], box_lon(ev.boxes[j])) for j in picked]
            results = list(pool.map(one, jobs)) if pool is not None else [one(j) for j in jobs]
            per_chip = []
            for (values, meta), job in zip(results, jobs):       # the tile metadata: in order, on this thread
                values.update(passes.of_chip(meta, job[2]))
                per_chip.append(values)
            cov.put(i, *aggregate(per_chip, len(jobs)), len(jobs))
    finally:
        if pool is not None:
            pool.shutdown()
    lat = np.array([XP.centre_latitude(store.events[n].boxes) for n in names])
    lon = np.array([float(np.nanmean([box_lon(b) for b in store.events[n].boxes])) if np.isfinite(lat[k]) else np.nan
                    for k, n in enumerate(names)])
    sin, cos = XP.season(table.day[idx], lat)
    cov.put_event(LATITUDE, np.abs(lat), np.isfinite(lat))
    cov.put_event(SEASON_SIN, sin, np.isfinite(sin))
    cov.put_event(SEASON_COS, cos, np.isfinite(cos))
    cov.put_event(CONTINENT, [continent_of(lon[k], lat[k]) if np.isfinite(lat[k]) else None for k in range(len(names))],
                  np.isfinite(lat))
    return cov, passes


def coverage_rows(cov: Covariates, hazard: str, s: Mapping) -> list:
    """One row per group and per covariate: events that have it (at least half of their chips), chips with it."""
    rows, events, chips = [], len(cov.names), int(cov.chips.sum())
    for group in GROUPS:
        kept, left, mask = cov.group_plan(group, s)
        rows.append({"hazard": hazard, "group": group, "covariate": "(every covariate in its fits)", "events": events,
                     "events with it": int(mask.sum()), "share of events": float(mask.mean()) if events else float("nan"),
                     "chips": chips, "chips with it": min((cov.chips_with[c] for c in kept), default=0),
                     "in the fits": bool(kept)})
        for c in GROUPS[group]:
            has = cov.has(c, s["min_chip_share"])
            rows.append({"hazard": hazard, "group": group, "covariate": c, "events": events,
                         "events with it": int(has.sum()), "share of events": float(has.mean()) if events else float("nan"),
                         "chips": chips, "chips with it": int(cov.chips_with[c]), "in the fits": c in kept})
    return rows


def covariate_rows(cov: Covariates, hazard: str, s: Mapping) -> list:
    """One row per event: its name, hazard, the chips read, every covariate, and per group the smallest share of the
    chips carrying one of its covariates."""
    rows = []
    for i, name in enumerate(cov.names):
        row = {"event": name, "hazard": hazard, "chips read": int(cov.chips[i])}
        for group, members in GROUPS.items():
            for c in members + (DESCRIPTIVE if group == PASS_GROUP else ()):
                v = cov.value[c][i] if c in cov.value else None
                row[c] = ("" if v is None else v) if (c in CATEGORIES + DESCRIPTIVE) else \
                    (float("nan") if v is None else float(v))
            kept = cov.group_plan(group, s)[0]
            row[f"chips carrying: {group}"] = min((float(cov.share[c][i]) for c in kept), default=0.0)
        rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------- the fits
def fit_sets(cov: Covariates, s: Mapping) -> list:
    """[(set name, covariates, (E,) events that have them all)]: every group, then all available groups."""
    out, wide, joint = [], [], np.ones(len(cov.names), bool)
    for group in GROUPS:
        kept, _, mask = cov.group_plan(group, s)
        out.append((group, kept, mask))
        if kept and len(cov.names) and float(mask.mean()) >= float(s["all_share"]):
            wide.append(group)
            joint &= mask
    names = [c for g in wide for c in cov.group_plan(g, s)[0]]
    label = f"{ALL} ({', '.join(wide)})" if wide else f"{ALL} (none)"
    out.append((label, names, joint if wide else np.zeros(len(cov.names), bool)))
    return out


def physics_fits(cov: Covariates, base: Mapping[str, np.ndarray], y: np.ndarray, groups: Sequence[str], s: Mapping,
                 rng_of, n_boot: int, *key) -> tuple[list, list]:
    """(fit rows, coefficient rows) of one target: per covariate set, on the events that have the target and every
    covariate of the set, the fits `base`, `set` and `base + set` (module docstring)."""
    y = np.asarray(y, np.float64)
    base_names = list(base)
    fits, coefs = [], []
    nan = float("nan")
    for label, names, mask in fit_sets(cov, s):
        mask = mask & np.isfinite(y)
        n = int(mask.sum())
        x_set, set_cols = cov.columns(names, mask) if names else (np.zeros((n, 0)), [])
        x_base = np.column_stack([np.asarray(base[c], np.float64)[mask] for c in base_names]) if base_names \
            else np.zeros((n, 0))
        g = [gr for gr, keep in zip(groups, mask) if keep]
        made = bool(names) and n >= int(s["min_fit_events"]) and len(set(g)) >= 2
        for kind, x, cols in (("base", x_base, base_names), ("set", x_set, set_cols),
                              ("base + set", np.column_stack([x_base, x_set]), base_names + set_cols)):
            row = {"set": label, "covariates": kind, "events": n, "columns": len(cols), "fitted": made}
            if not made:
                fits.append({**row, "cross-validated R2": nan, "lo": nan, "hi": nan, "folds": 0,
                             "sd of the target": nan})
                continue
            m = XP.cv_r2(x, y[mask], g, int(s["cv_folds"]), rng_of(label, kind), n_boot, *key)   # one set of folds
            fits.append({**row, "cross-validated R2": m["r2"], "lo": m["lo"], "hi": m["hi"], "folds": m["folds"],
                         "sd of the target": float(np.std(y[mask]))})
            if kind == "base + set":
                for c, v in zip(cols, XP.standardised(x, y[mask])):
                    coefs.append({"set": label, "events": n, "columns": len(cols), "covariate": c,
                                  "in the set": c in set_cols, "standardised coefficient": float(v)})
    return fits, coefs


def mean_offsets(r: R12, scope, store: E.Store, names: Sequence[str], max_var: float) -> tuple[np.ndarray, dict]:
    """((E,) mean of the identified chip offsets of the target reading, nan without one; counts)."""
    un = U.Units.open(r, scope, store, r.stage_dir("tables") / "units" / scope.name)
    out = np.full(len(names), np.nan)
    counts = {"chips": 0, "chips not identified": 0, "events without an identified chip": 0}
    for i, name in enumerate(progress(names, desc=f"physics ({scope.name}): chip offsets", unit="event")):
        off, var = un.load(name).target().offsets()
        keep = U.usable_blocks(off, var, max_var)
        counts["chips"] += int(keep.size)
        counts["chips not identified"] += int((~keep).sum())
        if keep.any():
            out[i] = float(np.mean(off[keep]))
        else:
            counts["events without an identified chip"] += 1
    return out, counts


def scope_targets(r: R12, scope, names: Sequence[str], s: Mapping) -> dict:
    """The targets, the base columns and the linked groups of the events `names` in the table of a scope."""
    table = TB.Table.load(r.stage_dir("tables") / scope.name)
    where = {n: i for i, n in enumerate(table.names)}
    missing = [n for n in names if n not in where]
    if missing:
        raise DataProblem(f"physics ({scope.name}): {len(missing)} events of the primary scope are not in its table")
    idx = np.array([where[n] for n in names], np.int64)
    store = E.store_of(r, scope)
    lat = np.array([XP.centre_latitude(store.events[n].boxes) for n in names])
    base = XP.covariates([table.source[i] for i in idx], table.day[idx], lat, table.pixels[idx], table.chips[idx],
                         table.pred[idx, 0])
    base = {k: v for k, v in base.items() if k not in (LATITUDE, SEASON_SIN, SEASON_COS)}
    score = U.log_score(table.true[idx], table.pred[idx, 0])
    out = {"base": base, "groups": [table.group[i] for i in idx],
           "targets": {"event score": score, "absolute score": np.abs(score)}, "counts": {}}
    try:
        out["targets"]["mean chip offset"], out["counts"] = mean_offsets(r, scope, store, names,
                                                                         float(s["max_chip_var"]))
    except MissingInput as exc:
        log.warning(f"physics ({scope.name}): no chip summaries, the target 'mean chip offset' is left out ({exc})")
        out["counts"] = {"mean chip offset": "not available"}
    return out


# ------------------------------------------------------------------------------------------- figures
def scatter_panels(panels: Sequence[Mapping], stem, *, ylabel: str, title: str = "") -> list:
    """One panel per covariate: the target against the covariate (numbers: points; a category column: 0 / 1)."""
    plt = _plt()
    rows = [{"panel": p["label"], "x": float(a), "y": float(b)} for p in panels for a, b in zip(p["x"], p["y"])]
    write_csv(Path(stem).with_suffix(".csv"), rows)
    n = max(len(panels), 1)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.5), squeeze=False)
    for j, ax in enumerate(axes[0]):
        if j >= len(panels):
            ax.set_axis_off()
            continue
        p = panels[j]
        ax.plot(p["x"], p["y"], "o", color=PALETTE[j % len(PALETTE)], alpha=0.6, mec="none")
        ax.axhline(0.0, color="0.4", lw=0.6)
        ax.set_xlabel(p["label"])
        if j == 0:
            ax.set_ylabel(ylabel)
        ax.set_title(p.get("note", ""))
    if title:
        fig.suptitle(title)
    return save(fig, stem)


def strongest(cov: Covariates, coefs: Sequence[Mapping], label: str, y: np.ndarray, s: Mapping, top: int = 3) -> list:
    """The panels of the `top` covariates of the set `label` with the largest absolute coefficients."""
    rows = sorted((c for c in coefs if c["set"] == label and c["in the set"]),
                  key=lambda c: -abs(c["standardised coefficient"]))[:top]
    if not rows:
        return []
    found = [x for x in fit_sets(cov, s) if x[0] == label]
    names, mask = found[0][1], found[0][2] & np.isfinite(y)
    x, cols = cov.columns(names, mask)
    return [{"label": c["covariate"], "x": x[:, cols.index(c["covariate"])], "y": np.asarray(y)[mask],
             "note": f"coefficient {c['standardised coefficient']:+.2f}"} for c in rows if c["covariate"] in cols]


# ------------------------------------------------------------------------------------------- the stage
def run(r: R12, out: Path) -> dict:
    s = r.stage_settings("physics", DEFAULTS)
    available = TB.available(r)
    primary = [sc for sc in available if sc.variant == "main"]
    if not primary:
        raise MissingInput("the stage tables holds no event table of a primary scope: run it first")
    cov_rows, coverage, fits, coefs = [], [], [], []
    summary, skipped, failed, figures = {}, {}, {}, []
    for sc in primary:
        table = TB.Table.load(r.stage_dir("tables") / sc.name)
        if not table.corpus.any():
            raise DataProblem(f"physics ({sc.name}): the event table holds no corpus event")
        cov, passes = hazard_covariates(r, sc, table, E.store_of(r, sc), s)
        cov_rows += covariate_rows(cov, sc.name, s)
        rows = coverage_rows(cov, sc.name, s)
        coverage += rows
        pass_counts = dict(sorted(passes.counts.items()))
        log.info(f"physics ({sc.name}): {len(cov.names)} held-out corpus events, {int(cov.chips.sum())} chips read "
                 f"(no label array); pass metadata of the tiles: {pass_counts or 'none'}")
        groups = [x for x in rows if x["covariate"].startswith("(")]
        skipped[sc.name] = [x["group"] for x in groups if not x["events with it"]]
        summary[sc.name] = {"events": len(cov.names), "chips": int(cov.chips.sum()), "pass metadata": pass_counts,
                            "coverage": {x["group"]: x["events with it"] for x in groups}, "targets": {}}
        for scope in [x for x in available if x.hazard == sc.hazard and x.variant in ("main", "arch")]:
            try:
                t = scope_targets(r, scope, cov.names, s)
                for target in TARGETS:
                    if target not in t["targets"]:
                        continue
                    f, c = physics_fits(cov, t["base"], t["targets"][target], t["groups"], s,
                                        lambda *what, _sc=scope.name, _t=target: rng_for(r.seed, "physics", _sc, _t, *what),
                                        r.n_boot, r.seed, scope.name, target)
                    head = {"scope": scope.name, "hazard": sc.name, "variant": scope.variant, "target": target}
                    fits += [{**head, **x} for x in f]
                    coefs += [{**head, **x} for x in c]
                    if scope.name == sc.name and target == "event score":
                        wide = next((x["set"] for x in f if x["set"].startswith(ALL) and x["fitted"]), None)
                        panels = strongest(cov, c, wide, t["targets"][target], s) if wide else []
                        if panels:
                            figures += scatter_panels(
                                panels, out / f"scatter_{sc.name}", ylabel="event score log((A + 1) / (P + 1))",
                                title=f"{sc.label}: the three covariates with the largest coefficients")
                summary[sc.name]["targets"][scope.name] = t["counts"]
            except Exception as exc:  # noqa: BLE001 - the second architecture must not cost the primary scope
                if scope.name == sc.name:
                    raise
                import traceback
                log.error(f"physics ({scope.name}) failed; the primary scope is kept:\n"
                          + "".join(traceback.format_exception(exc))[-2000:])
                failed[scope.name] = f"{type(exc).__name__}: {exc}"[:300]

    write_csv(out / "covariates.csv", cov_rows)
    write_csv(out / "coverage.csv", coverage)
    write_csv(out / "fits.csv", fits)
    write_csv(out / "coefficients.csv", coefs)
    log_table("physics: coverage of the covariate groups (an event has a group when at least "
              f"{float(s['min_chip_share']):.0%} of its chips carry every covariate in its fits)",
              [{k: v for k, v in x.items() if k != "covariate"} for x in coverage if x["covariate"].startswith("(")],
              max_width=34)
    left = [x for x in coverage if not x["covariate"].startswith("(") and not x["in the fits"]]
    if left:
        log_table("physics: covariates left out of the fits of their group (too few events have them)",
                  [{k: x[k] for k in ("hazard", "group", "covariate", "events", "events with it")} for x in left],
                  max_width=46)
    main = [x for x in fits if x["variant"] == "main"]
    log_table("physics: cross-validated R2 of the event score, primary scopes (ridge; folds of linked groups; 95 % "
              "bootstrap interval over linked groups; base = " + BASE + ", fitted on the same events)",
              [{k: v for k, v in x.items() if k not in ("scope", "variant", "target")} for x in main
               if x["target"] == "event score"], max_width=60)
    log_table("physics: cross-validated R2 of the other targets and of the second architecture (covariates of the "
              "set alone, and with the base)",
              [{k: v for k, v in x.items() if k not in ("hazard", "variant")} for x in fits
               if x["covariates"] != "base" and x["fitted"] and not (x["variant"] == "main" and x["target"] == "event score")],
              max_width=60)
    drawn = [x for x in main if x["target"] == "event score" and x["fitted"] and x["covariates"] != "base + set"]
    if drawn:
        figures += PA.dots([{"label": f"{x['set'].split(' (')[0]} ({x['events']})" if x["covariates"] == "set"
                             else f"{x['set'].split(' (')[0]}: base ({x['events']})", "series": x["hazard"],
                             "value": x["cross-validated R2"], "lo": x["lo"], "hi": x["hi"]} for x in drawn],
                           out / "r2_dots", label="label", value="value", lo="lo", hi="hi", series="series",
                           vlines={"": 0.0}, xlabel="cross-validated R2 of the event score\n(95 % bootstrap interval "
                           "over linked groups; events in brackets)", title="What the covariate groups explain")
    largest = []
    for sc in primary:
        mine = [x for x in coefs if x["scope"] == sc.name and x["target"] == "event score"]
        wide = [x for x in mine if x["set"].startswith(ALL)] or mine
        top = max((x["columns"] for x in wide), default=0)
        largest += [x for x in wide if x["columns"] == top]
    if largest:
        log_table("physics: standardised coefficients of the largest fit of the event score (base + set)",
                  [{k: x[k] for k in ("hazard", "set", "events", "covariate", "standardised coefficient")}
                   for x in largest], max_width=60)
        figures += PA.dots([{"label": x["covariate"], "series": x["hazard"], "value": x["standardised coefficient"],
                             "lo": x["standardised coefficient"], "hi": x["standardised coefficient"]} for x in largest],
                           out / "coefficients_dots", label="label", value="value", lo="lo", hi="hi", series="series",
                           vlines={"": 0.0}, xlabel="standardised ridge coefficient (largest fit of the event score)",
                           title="Covariates and the event score")

    f2 = lambda v: "nan" if v is None or not np.isfinite(v) else f"{v:.2f}"
    parts = []
    for sc in primary:
        mine = [x for x in main if x["hazard"] == sc.name and x["target"] == "event score" and x["fitted"]]
        text = f"{sc.name}: {summary[sc.name]['events']} events, {summary[sc.name]['chips']} chips"
        alone = [x for x in mine if x["covariates"] == "set"]
        if alone:
            best = max(alone, key=lambda x: x["cross-validated R2"] if np.isfinite(x["cross-validated R2"]) else -9.0)
            text += (f"; best set alone: {best['set']} ({best['events']} events) R2 {f2(best['cross-validated R2'])} "
                     f"[{f2(best['lo'])}, {f2(best['hi'])}]")
        wide = [x for x in mine if x["set"].startswith(ALL)]
        if wide:
            get = lambda kind: next(x for x in wide if x["covariates"] == kind)
            text += (f"; {wide[0]['set']}, {wide[0]['events']} events: base {f2(get('base')['cross-validated R2'])}, "
                     f"with the set {f2(get('base + set')['cross-validated R2'])} "
                     f"[{f2(get('base + set')['lo'])}, {f2(get('base + set')['hi'])}]")
        if not mine:
            text += "; too few covered events for a fit"
        if skipped[sc.name]:
            text += f"; groups no event has: {skipped[sc.name]}"
        why_pass = [k for k in summary[sc.name]["pass metadata"] if k.startswith("chips skipped")]
        if why_pass:
            text += f"; {PASS_GROUP}: {why_pass[0].split(': ', 1)[1]}"
        parts.append(text)
    why = "; ".join(parts) + f"; {NO_INCIDENCE}"
    if failed:
        why += f"; failed on {sorted(failed)}"
    verdict = r.reported()
    log_table("physics: check", [{"check": "R8", "verdict": verdict, "why": why}], max_width=240)
    return {"verdict": verdict, "why": why, "checks": {"R8": {"verdict": verdict, "why": why}},
            "summary": summary, "groups_without_events": skipped, "failed": failed, "figures": figures,
            "label_arrays_opened": 0, "incidence": NO_INCIDENCE,
            "stamp": str([(x["scope"], x["target"], x["set"], x["covariates"], x["events"],
                           None if not np.isfinite(x["cross-validated R2"]) else round(x["cross-validated R2"], 5))
                          for x in fits]) + str(sorted(failed))}
