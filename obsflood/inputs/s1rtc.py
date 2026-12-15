"""The Sentinel-1 RTC chain on each tile grid: post pass, same-orbit pre and archive -> 'unified' (and 'placebo').

Per fetch group (one event, one block of at most 50 km; batch.py) one STAC search of `sentinel-1-rtc` over the union
footprint and [earliest post - archive span - 2 d, latest post + 13 d]. Items become passes: items of one platform,
relative orbit and orbit state less than 10 minutes apart (adjacent frames of one acquisition). Per tile:

post   a pass covering the tile (item geometries sampled at 5 x 5 points of the tile box) whose date is within
       post_window_days of the dataset's post date: post_match 'exact' (same day) or 'window'; the nearest wins, then
       the better covering one, then the one nearest the acquisition instant (the one start stamped in s1_products,
       else the note post_time: ImpactMesh t2 time, GEOID post file-name time). An approximate post
       date d (Kuro Siwo flood_date, GEOID event_time, a catalogue date) takes the first pass on or after d (up to
       d + 12) covering the tile, post_match 'first_after'; a pass of d - 1 (UTC dates) is only a fallback when no
       pass of [d, d + 12] covers the tile, post_match 'before_date'. Within each of the two groups a pass covering
       at least min_coverage of the tile comes first. Up to three candidates are read until one has valid pixels.
pre    the latest same-orbit pass (relative orbit and orbit state; platforms A/B/C share them) dated at most
       post - archive_gap_days, read like the post (10 m).
archive same-orbit passes in [post - archive_months, post - archive_gap_days], one per date. The statistics use up to
       stats_frames dates spread evenly (the latest always included); archive_frames of those are stored (uint8,
       store.quantise_db). Archive frames are read at archive_resolution_m (20 m) onto the 2x coarser grid, from the
       COG's internal overview of that resolution when present (inputs.s1.archive_use_overview).

Reads: per item and polarisation (vv, vh) a WarpedVRT window read, bilinear on linear power (gamma0 RTC), items of a
pass mosaicked first-valid in time order; valid = finite and > 0. Smoothing in linear power before dB: boxcar
labels.dprime.smooth_px on the 10 m post (stored as post_smooth beside the unsmoothed post) and 3x3 on the 20 m
archive frames. Statistics in dB over the frames valid in both polarisations: nanmean, nanstd, q10, q50, q90;
stats_depth = number of such frames per pixel.

A deterministic subset of DEV tiles also gets the archive of another relative orbit over the same span -> 'placebo'.
The subset is the first placebo_orbit_tiles DEV tiles of the frozen scope in salted order (placebo_selection), drawn
before any --datasets / --limit / native-layer filter, so it does not depend on how the fetch was invoked; a run
fetches the placebos of the selected tiles it covers. The other orbit is the one with most dates covering at least
min_coverage of the tile, then the best mean coverage, then most dates; a placebo whose statistics are valid on less
than min_coverage of the archive grid is not written (reason other_orbit_partial).

Resume: every layer records the digest of the settings that shaped it (meta['settings_fp'], S1Settings.fingerprint:
post matching, archive span and gap, frame counts, resolution, smoothing, min_archive_frames and the rules of the
chain). A layer whose digest differs from the current settings, or that has none, is rebuilt (counted as 'stale');
a placebo is also rebuilt with its unified layer or when it belongs to another post pass. The group DONE marker
records the digests too. Failures with a final reason (no_post_date, no_post_pass, no_coverage) are recorded and the
group still gets its DONE marker; transient failures (search, read) leave the group to be retried by the next run.
"""
from __future__ import annotations

import math
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from ..config import ConfigError, get
from ..console import banner, get_logger, human_time, log_table, stage
from ..geo import Grid
from ..io import dumps, now_iso, read_jsonl_lenient, sha256_bytes, write_json
from ..schema import dataset_of
from ..store import ARCHIVE_DB_RANGE, quantise_db
from .batch import (SCOPE_ROLES, FetchGroup, Outcome, TileInfo, errors_path, make_groups, note_items, run_groups,
                    salted_order, scope_tiles, summarise, tile_infos, union_box)
from .read import HandleCache, Opener, SourceMissing, coarse_grid, mosaic_first_valid, positive, read_onto_grid
from .stac import PC_STAC, box_polygon, datetime_range

log = get_logger("inputs")

POLS = ("vv", "vh")
ORBIT_STATES = ("ascending", "descending")
APPROXIMATE_SOURCES = frozenset({"flood_date", "event_time", "catalogue", "unknown"})
STAMP = re.compile(r"(?<!\d)(\d{8}T\d{6})(?!\d)")
FINAL_REASONS = ("no_post_date", "no_post_pass", "no_coverage")
DEPTH_BINS = ("<6", "6-11", ">=12")
SEARCH_LIMIT = 250
STATS_NAMES = ("mean", "std", "q10", "q50", "q90")
DB_FLOOR_POWER = 1e-6
POST_MATCHES = ("exact", "window", "first_after", "before_date")
# the selection rules of the chain, part of the settings digest: a layer built under other rules is rebuilt
CHAIN_RULES = {"unified": "post: approximate dates take a covering pass on or after d first, d - 1 only as fallback; "
                           "same-day passes ranked by the instant of s1_products or of the note post_time",
               "placebo": "other orbit: most dates covering min_coverage, then mean coverage, then most dates"}


# ------------------------------------------------------------------ settings
def _pair(value: Any, name: str) -> tuple[int, int]:
    try:
        lo, hi = (int(v) for v in value)
    except (TypeError, ValueError):
        raise ConfigError(f"{name} must be two integers [lo, hi], got {value!r}") from None
    if lo > hi:
        raise ConfigError(f"{name}: lo {lo} > hi {hi}")
    return lo, hi


@dataclass(frozen=True)
class S1Settings:
    """Parameters of the chain (config inputs.s1.*, labels.dprime.smooth_px, inputs.fetch.*)."""
    stac_url: str = PC_STAC
    collection: str = "sentinel-1-rtc"
    post_window_days: tuple[int, int] = (-1, 1)
    approx_post_days: tuple[int, int] = (-1, 12)
    archive_months: float = 24.0
    archive_gap_days: int = 30
    archive_frames: int = 12
    stats_frames: int = 24
    archive_res_m: float = 20.0
    same_orbit: bool = True
    min_archive_frames: int = 12
    smooth_px: int = 5
    archive_smooth_px: int = 3
    pass_gap_minutes: float = 10.0
    min_coverage: float = 0.5
    post_candidates: int = 3
    block_km: float = 50.0
    placebo_orbit_tiles: int = 0
    placebo_salt: str = "obsflood-placebo-orbit"
    read_attempts: int = 4
    workers: int = 8
    archive_use_overview: bool = True

    @classmethod
    def from_config(cls, cfg: Mapping) -> "S1Settings":
        s = "inputs.s1."
        settings = cls(
            stac_url=str(get(cfg, "inputs.stac_url", PC_STAC)),
            collection=str(get(cfg, s + "collection", "sentinel-1-rtc")),
            post_window_days=_pair(get(cfg, s + "post_window_days", [-1, 1]), s + "post_window_days"),
            approx_post_days=_pair(get(cfg, s + "approx_post_days", [-1, 12]), s + "approx_post_days"),
            archive_months=float(get(cfg, s + "archive_months", 24)),
            archive_gap_days=int(get(cfg, s + "archive_gap_days", 30)),
            archive_frames=int(get(cfg, s + "archive_frames", 12)),
            stats_frames=int(get(cfg, s + "stats_frames", 24)),
            archive_res_m=float(get(cfg, s + "archive_resolution_m", 20)),
            same_orbit=bool(get(cfg, s + "same_orbit", True)),
            min_archive_frames=int(get(cfg, s + "min_archive_frames", 12)),
            smooth_px=int(get(cfg, "labels.dprime.smooth_px", 5)),
            archive_smooth_px=int(get(cfg, s + "archive_smooth_px", 3)),
            pass_gap_minutes=float(get(cfg, s + "pass_gap_minutes", 10)),
            min_coverage=float(get(cfg, s + "min_coverage", 0.5)),
            post_candidates=int(get(cfg, s + "post_candidates", 3)),
            block_km=float(get(cfg, s + "group_block_km", 50)),
            placebo_orbit_tiles=int(get(cfg, s + "placebo_orbit_tiles", 0) or 0),
            placebo_salt=str(get(cfg, s + "placebo_salt", "obsflood-placebo-orbit")),
            read_attempts=int(get(cfg, "inputs.fetch.retries", 4)),
            workers=int(get(cfg, "inputs.fetch.workers", 8)),
            archive_use_overview=bool(get(cfg, s + "archive_use_overview", True)),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.archive_months <= 0 or self.archive_gap_days < 0:
            raise ConfigError("inputs.s1.archive_months must be > 0 and archive_gap_days >= 0")
        if self.archive_span_days <= self.archive_gap_days:
            raise ConfigError("inputs.s1: the archive span must be longer than the archive gap")
        if self.archive_frames < 0 or self.stats_frames < 1:
            raise ConfigError("inputs.s1.archive_frames must be >= 0 and stats_frames >= 1")
        if self.archive_res_m <= 0 or self.smooth_px < 1 or self.archive_smooth_px < 1:
            raise ConfigError("inputs.s1: archive_resolution_m > 0, smoothing windows >= 1 pixel")
        if not 0.0 <= self.min_coverage <= 1.0:
            raise ConfigError("inputs.s1.min_coverage must be in [0, 1]")
        if self.post_candidates < 1 or self.read_attempts < 1:
            raise ConfigError("inputs.s1.post_candidates and inputs.fetch.retries must be >= 1")

    @property
    def archive_span_days(self) -> int:
        return int(round(self.archive_months * 365.25 / 12.0))

    def layer_settings(self, kind: str = "unified") -> dict:
        """The settings that shape a 'unified' or 'placebo' layer (post matching, archive span, frames, resolution,
        smoothing, the shallow-archive rule and the chain's selection rules); not the endpoint, workers or retries."""
        if kind not in CHAIN_RULES:
            raise ValueError(f"unknown layer kind {kind!r} (known: {sorted(CHAIN_RULES)})")
        return {"kind": kind, "rules": CHAIN_RULES[kind], "collection": self.collection,
                "post_window_days": list(self.post_window_days), "approx_post_days": list(self.approx_post_days),
                "min_coverage": self.min_coverage, "pass_gap_minutes": self.pass_gap_minutes,
                "archive_span_days": self.archive_span_days, "archive_gap_days": self.archive_gap_days,
                "same_orbit": self.same_orbit, "archive_frames": self.archive_frames,
                "stats_frames": self.stats_frames, "archive_res_m": self.archive_res_m,
                "archive_use_overview": self.archive_use_overview, "smooth_px": self.smooth_px,
                "archive_smooth_px": self.archive_smooth_px, "min_archive_frames": self.min_archive_frames}

    def fingerprint(self, kind: str = "unified") -> str:
        """A short digest of layer_settings(kind), stored as meta['settings_fp'] of the layers it built."""
        text = dumps(self.layer_settings(kind), indent=None, sort_keys=True)
        return sha256_bytes(text.encode("utf-8"))[:16]


# ------------------------------------------------------------------ items and passes
def parse_time(value: Any) -> datetime | None:
    """A timezone-aware UTC datetime from an ISO text ('Z', offsets, up to nanoseconds); None when unreadable."""
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00").replace("z", "+00:00")
    match = re.match(r"^(.*?T\d{2}:\d{2}:\d{2})(\.\d+)?(.*)$", text)
    if match:
        frac = (match.group(2) or "")[:7]
        text = match.group(1) + frac + match.group(3)
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc)


def iso_z(stamp: datetime) -> str:
    return stamp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class Item:
    id: str
    when: datetime
    platform: str
    relative_orbit: int
    orbit_state: str
    hrefs: dict
    geometry: dict | None = None
    bbox: tuple | None = None


def normalise_item(feature: Mapping) -> tuple[Item | None, str]:
    """(Item, '') or (None, reason) for a STAC feature of sentinel-1-rtc."""
    props = feature.get("properties") or {}
    item_id = str(feature.get("id") or "")
    if not item_id:
        return None, "no_id"
    when = parse_time(props.get("datetime") or props.get("start_datetime"))
    if when is None:
        return None, "no_datetime"
    orbit = props.get("sat:relative_orbit")
    try:
        orbit = int(orbit)
    except (TypeError, ValueError):
        return None, "no_relative_orbit"
    state = str(props.get("sat:orbit_state") or "").lower()
    if state not in ORBIT_STATES:
        return None, "no_orbit_state"
    mode = props.get("sar:instrument_mode")
    if mode and str(mode).upper() != "IW":
        return None, "not_iw"
    assets = feature.get("assets") or {}
    hrefs = {}
    for pol in POLS:
        asset = assets.get(pol) or assets.get(pol.upper())
        if isinstance(asset, Mapping) and asset.get("href"):
            hrefs[pol] = str(asset["href"])
    if len(hrefs) != len(POLS):
        return None, "not_dual_pol_vv_vh"
    bbox = feature.get("bbox")
    try:
        bbox = tuple(float(v) for v in bbox[:4]) if isinstance(bbox, (list, tuple)) and len(bbox) >= 4 else None
    except (TypeError, ValueError):
        bbox = None                                   # a malformed bbox: the geometry still decides coverage
    geometry = feature.get("geometry") if isinstance(feature.get("geometry"), Mapping) else None
    platform = str(props.get("platform") or props.get("constellation") or "unknown").upper()
    return Item(item_id, when, platform, orbit, state, hrefs, geometry, bbox), ""


def normalise_items(features: Iterable[Mapping]) -> tuple[list[Item], Counter]:
    items, dropped = [], Counter()
    for feature in features:
        item, reason = normalise_item(feature)
        if item is None:
            dropped[reason] += 1
        else:
            items.append(item)
    return items, dropped


@dataclass
class Pass:
    """One acquisition: items of one platform, relative orbit and orbit state, consecutive items < gap apart."""
    platform: str
    relative_orbit: int
    orbit_state: str
    items: list[Item]

    @property
    def start(self) -> datetime:
        return self.items[0].when

    @property
    def end(self) -> datetime:
        return self.items[-1].when

    @property
    def date(self) -> date:
        return self.start.date()

    @property
    def orbit_key(self) -> tuple[int, str]:
        return self.relative_orbit, self.orbit_state

    @property
    def pass_id(self) -> str:
        return f"{self.platform}_{self.orbit_state[:3].upper()}_{self.relative_orbit:03d}_{self.start:%Y%m%dT%H%M%S}"

    def record(self, coverage: float | None = None) -> dict:
        out = {"id": self.pass_id, "datetime": iso_z(self.start), "date": self.date.isoformat(),
               "platform": self.platform, "relative_orbit": self.relative_orbit, "orbit_state": self.orbit_state,
               "items": [i.id for i in self.items]}
        if coverage is not None:
            out["coverage"] = round(float(coverage), 4)
        return out


def group_passes(items: Iterable[Item], gap_minutes: float = 10.0) -> list[Pass]:
    """Passes from items, sorted by (start, pass id)."""
    by_key: dict[tuple, list[Item]] = {}
    for item in items:
        by_key.setdefault((item.platform, item.relative_orbit, item.orbit_state), []).append(item)
    gap = timedelta(minutes=float(gap_minutes))
    passes: list[Pass] = []
    for (platform, orbit, state), members in by_key.items():
        members = sorted(members, key=lambda i: (i.when, i.id))
        current = [members[0]]
        for item in members[1:]:
            if item.when - current[-1].when < gap:
                current.append(item)
            else:
                passes.append(Pass(platform, orbit, state, current))
                current = [item]
        passes.append(Pass(platform, orbit, state, current))
    return sorted(passes, key=lambda p: (p.start, p.pass_id))


# ------------------------------------------------------------------ coverage (item geometry vs tile box)
def sample_points(box: Sequence[float], n: int = 5) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = (float(v) for v in box)
    t = (np.arange(n) + 0.5) / n
    xs, ys = np.meshgrid(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
    return xs.ravel(), ys.ravel()


def _ring_contains(ring: Sequence[Sequence[float]], xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Even-odd ray casting of points against one closed or open ring."""
    pts = np.asarray([p[:2] for p in ring], float)
    inside = np.zeros(xs.shape, bool)
    if len(pts) < 3:
        return inside
    x1, y1 = pts[:, 0], pts[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    for a, b, c, d in zip(x1, y1, x2, y2, strict=True):
        crosses = (b > ys) != (d > ys)
        with np.errstate(divide="ignore", invalid="ignore"):
            xcross = a + (ys - b) * (c - a) / (d - b)
        inside ^= crosses & (xs < xcross)
    return inside


def geometry_contains(geometry: Mapping | None, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Points inside a GeoJSON Polygon or MultiPolygon (holes respected)."""
    out = np.zeros(xs.shape, bool)
    if not isinstance(geometry, Mapping):
        return out
    kind = geometry.get("type")
    coords = geometry.get("coordinates") or []
    polygons = [coords] if kind == "Polygon" else coords if kind == "MultiPolygon" else []
    for polygon in polygons:
        if not polygon:
            continue
        inside = _ring_contains(polygon[0], xs, ys)
        for hole in polygon[1:]:
            inside &= ~_ring_contains(hole, xs, ys)
        out |= inside
    return out


def footprint_coverage(box: Sequence[float], footprints: Iterable[tuple[Mapping | None, Sequence[float] | None]],
                       n: int = 5) -> float:
    """Share of n x n sample points of a lon/lat box inside any footprint (GeoJSON geometry, else its bbox)."""
    xs, ys = sample_points(box, n)
    hit = np.zeros(xs.shape, bool)
    for geometry, bbox in footprints:
        if isinstance(geometry, Mapping):
            hit |= geometry_contains(geometry, xs, ys)
        elif bbox is not None and len(bbox) >= 4:
            bx0, by0, bx1, by1 = (float(v) for v in bbox[:4])
            hit |= (xs >= bx0) & (xs <= bx1) & (ys >= by0) & (ys <= by1)
    return float(hit.mean())


def coverage(box: Sequence[float], items: Iterable[Item], n: int = 5) -> float:
    """Share of the tile box covered by the items of a pass (see footprint_coverage)."""
    return footprint_coverage(box, [(i.geometry, i.bbox) for i in items], n)


def boxes_overlap(a: Sequence[float] | None, b: Sequence[float]) -> bool:
    if a is None:
        return True
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


# ------------------------------------------------------------------ post date anchor and pass matching
@dataclass(frozen=True)
class Anchor:
    day: date
    instant: datetime | None
    approximate: bool
    source: str


def post_anchor(row: Mapping) -> Anchor | None:
    """The post date of a manifest row: day, optional instant and whether it is approximate (note post_date_source
    flood_date / event_time / catalogue / unknown, without an instant).

    The instant is, in this order: the one acquisition start stamped in s1_products; the note's post_time (ImpactMesh
    t2 time, GEOID post file-name time) when it is not midnight and falls on the post date; a timestamp in post_date.
    With an instant, the pass nearest it wins among the passes of the post day (another orbit may pass that day)."""
    text = str(row.get("post_date") or "").strip()
    notes = note_items(str(row.get("note") or ""))
    day = None
    if text:
        try:
            day = date.fromisoformat(text[:10])
        except ValueError:
            day = None
    instant = None
    starts = set()                                    # the first stamp of a product name is its start time
    for product in str(row.get("s1_products") or "").split(";"):
        found = STAMP.findall(product)
        if found:
            starts.add(found[0])
    stamps = sorted(starts)
    if len(stamps) == 1:
        instant = datetime.strptime(stamps[0], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
    if instant is None:
        noted = parse_time(notes.get("post_time"))
        if noted is not None and noted.time() != datetime.min.time() and (day is None or noted.date() == day):
            instant = noted
    if len(text) > 10 and "T" in text and instant is None:
        parsed = parse_time(text)
        if parsed is not None and parsed.time() != datetime.min.time():
            instant = parsed
    if day is None and instant is not None:
        day = instant.date()
    if day is None:
        return None
    source = notes.get("post_date_source", "")
    approximate = source in APPROXIMATE_SOURCES and instant is None
    return Anchor(day, instant, approximate, source or ("s1_product" if instant else ""))


@dataclass
class Candidate:
    pass_: Pass
    match: str
    coverage: float
    offset_days: int


def rank_post(passes: Sequence[Pass], anchor: Anchor, coverage_of: Callable[[Pass], float],
              settings: S1Settings) -> list[Candidate]:
    """Post pass candidates of a tile, best first (see the module docstring).

    Approximate date d: passes covering the tile in approx_post_days of d; those on or after d ('first_after') come
    before those before d ('before_date', a fallback only); within each group the passes covering at least
    min_coverage first, then the earliest."""
    out = []
    if anchor.approximate:
        lo, hi = settings.approx_post_days
        for p in passes:
            offset = (p.date - anchor.day).days
            if lo <= offset <= hi:
                c = coverage_of(p)
                if c > 0:
                    out.append(Candidate(p, "first_after" if offset >= 0 else "before_date", c, offset))
        return sorted(out, key=lambda k: (k.offset_days < 0, k.coverage < settings.min_coverage, k.pass_.start,
                                          -k.coverage, k.pass_.pass_id))
    lo, hi = settings.post_window_days
    for p in passes:
        offset = (p.date - anchor.day).days
        if lo <= offset <= hi:
            c = coverage_of(p)
            if c > 0:
                out.append(Candidate(p, "exact" if offset == 0 else "window", c, offset))

    def key(cand: Candidate):
        seconds = abs((cand.pass_.start - anchor.instant).total_seconds()) if anchor.instant else 0.0
        return (abs(cand.offset_days), cand.coverage < settings.min_coverage, seconds, -cand.coverage,
                cand.pass_.start, cand.pass_.pass_id)

    return sorted(out, key=key)


def archive_passes(passes: Sequence[Pass], post: Pass, coverage_of: Callable[[Pass], float], settings: S1Settings,
                   *, orbit_key: tuple[int, str] | None = None) -> list[Pass]:
    """Passes of the orbit (default the post's; any orbit when same_orbit is off) dated in
    [post - archive span, post - gap], one per date (best coverage, then earliest), oldest first."""
    first = post.date - timedelta(days=settings.archive_span_days)
    last = post.date - timedelta(days=settings.archive_gap_days)
    key = orbit_key if orbit_key is not None else (post.orbit_key if settings.same_orbit else None)
    best: dict[date, tuple[Pass, float]] = {}
    for p in passes:
        if p is post or p.pass_id == post.pass_id or not first <= p.date <= last:
            continue
        if key is not None and p.orbit_key != key:
            continue
        c = coverage_of(p)
        if c <= 0:
            continue
        held = best.get(p.date)
        if held is None or (-c, p.start, p.pass_id) < (-held[1], held[0].start, held[0].pass_id):
            best[p.date] = (p, c)
    return [best[d][0] for d in sorted(best)]


def other_orbit_archive(passes: Sequence[Pass], post: Pass, coverage_of: Callable[[Pass], float],
                        settings: S1Settings) -> tuple[tuple[int, str] | None, list[Pass]]:
    """The archive of a relative orbit other than the post's over the same span: the orbit with most dates covering
    at least min_coverage of the tile, then the best mean coverage (2 decimals), then most dates, then the smaller
    (orbit, state). An orbit that only grazes the tile is used only when no other orbit covers it better.
    (None, []) when no other orbit covers the tile."""
    keys = sorted({p.orbit_key for p in passes if p.relative_orbit != post.relative_orbit})
    best_key, best, best_rank = None, [], None
    for key in keys:
        found = archive_passes(passes, post, coverage_of, settings, orbit_key=key)
        if not found:
            continue
        covs = [coverage_of(p) for p in found]
        rank = (-sum(c >= settings.min_coverage for c in covs), -round(sum(covs) / len(covs), 2), -len(found), key)
        if best_rank is None or rank < best_rank:
            best_key, best, best_rank = key, found, rank
    return best_key, best


def spread_indices(n: int, k: int) -> list[int]:
    """k indices of range(n) spread evenly, the first and the last (latest) always included; all when k >= n."""
    n, k = int(n), int(k)
    if n <= 0 or k <= 0:
        return []
    if k >= n:
        return list(range(n))
    if k == 1:
        return [n - 1]
    step = (n - 1) / (k - 1)
    return sorted({int(math.floor(i * step + 0.5)) for i in range(k)})


# ------------------------------------------------------------------ radiometry
def boxcar_power(power: np.ndarray, size: int) -> np.ndarray:
    """NaN-aware boxcar mean of linear power over size x size pixels (each image of the leading axes); the mean of
    the valid neighbours (edge windows shrink); NaN where the centre pixel is invalid."""
    from scipy.ndimage import uniform_filter
    power = np.asarray(power, np.float32)
    if size <= 1:
        return power.copy()
    valid = positive(power)
    window = (1,) * (power.ndim - 2) + (int(size), int(size))
    num = uniform_filter(np.where(valid, power, 0.0).astype(np.float64), size=window, mode="constant", cval=0.0)
    den = uniform_filter(valid.astype(np.float64), size=window, mode="constant", cval=0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(valid & (den > 0), num / np.where(den > 0, den, 1.0), np.nan)
    return out.astype(np.float32)


def power_to_db(power: np.ndarray) -> np.ndarray:
    """10 log10(max(P, 1e-6)) where P is valid linear power, NaN elsewhere."""
    power = np.asarray(power, np.float32)
    ok = positive(power)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(ok, 10.0 * np.log10(np.maximum(power, DB_FLOOR_POWER)), np.nan)
    return out.astype(np.float32)


def valid_quantiles(data: np.ndarray, depth: np.ndarray, qs: Sequence[float]) -> list[np.ndarray]:
    """Quantiles (numpy's default 'linear' method, as np.nanquantile) over axis 0 of data (T, ...) whose pixel p
    holds exactly depth[p] finite values and NaN otherwise; one (...) array per q. Vectorised: a sort along axis 0
    puts the valid values first, then each pixel interpolates between its two order statistics around
    q * (depth - 1). np.nanpercentile along an axis loops over the pixels in Python (seconds per tile, holding the
    GIL). Pixels with depth 0 get the first sorted value; the caller masks them."""
    srt = np.sort(np.asarray(data), axis=0)                       # NaN sort last
    last = np.maximum(np.asarray(depth).astype(np.intp), 1) - 1     # index of the largest valid value
    shape = (1,) + srt.shape[1:]
    out = []
    for q in qs:
        pos = last * float(q)
        lo = np.floor(pos).astype(np.intp)
        hi = np.minimum(lo + 1, last)
        t = pos - lo
        a = np.take_along_axis(srt, np.broadcast_to(lo, shape), axis=0)[0]
        b = np.take_along_axis(srt, np.broadcast_to(hi, shape), axis=0)[0]
        diff = b - a
        out.append(np.where(t >= 0.5, b - diff * (1.0 - t), a + diff * t))   # numpy's _lerp
    return out


def archive_stats(frames_db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(stats (5,2,h,w) float32 [mean, std, q10, q50, q90] dB, depth (h,w) uint8) over frames (T,2,h,w) dB; a frame
    counts at a pixel when both polarisations are valid there. NaN statistics where no frame is valid. The quantiles
    equal np.nanpercentile's (linear) but are computed vectorised (valid_quantiles)."""
    frames_db = np.asarray(frames_db, np.float32)
    if frames_db.ndim != 4 or frames_db.shape[1] != 2:
        raise ValueError(f"frames must be (T, 2, h, w), got {frames_db.shape}")
    t, _, h, w = frames_db.shape
    if t == 0:
        return np.full((5, 2, h, w), np.nan, np.float32), np.zeros((h, w), np.uint8)
    joint = np.isfinite(frames_db).all(axis=1)                    # (T, h, w)
    depth = joint.sum(axis=0)
    empty = depth == 0
    data = np.where(joint[:, None], frames_db, np.nan)
    data = np.where(empty[None, None], 0.0, data)                 # no all-NaN slice: no warnings, thread-safe
    mean = np.nanmean(data, axis=0)
    std = np.nanstd(data, axis=0)
    q10, q50, q90 = valid_quantiles(data, depth[None], (0.10, 0.50, 0.90))       # both polarisations: depth
    stats = np.stack([mean, std, q10, q50, q90]).astype(np.float32)
    stats[:, :, empty] = np.nan
    return stats, np.clip(depth, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ reads
@dataclass
class Network:
    """The network side of the chain, injectable for tests: search(stac_url, body) -> features, a signer with
    resign(href, force), an opener(href) -> dataset (default rasterio.open), sleep between retries."""
    search: Callable[[str, Mapping], list]
    signer: Any = None
    opener: Opener | None = None
    sleep: Callable[[float], None] = time.sleep
    env: Mapping[str, str] | None = None


def default_network(cfg: Mapping, cache_root: str | Path, *, refresh: bool = False) -> Network:
    """STAC search with the on-disk cache under cache_root/stac, Planetary Computer signing, GDAL options."""
    from .gdal_env import gdal_env
    from .sign import Signer
    from .stac import search
    timeout = float(get(cfg, "inputs.fetch.timeout_s", 120))
    cache = Path(cache_root) / "stac"

    def run_search(stac_url: str, body: Mapping) -> list:
        return search(stac_url, body, cache_dir=cache, timeout=timeout, refresh=refresh)

    return Network(search=run_search, signer=Signer(timeout=timeout),
                   env=gdal_env(get(cfg, "inputs.fetch.gdal_cache_mb", 512), low_speed_s=int(timeout)))


class PassReader:
    """Reads passes onto tile grids (one per worker group; handles shared by the group's tiles)."""

    def __init__(self, network: Network, settings: S1Settings, handles: HandleCache):
        self.network = network
        self.settings = settings
        self.handles = handles
        self.missing: Counter = Counter()

    def read(self, p: Pass, grid: Grid, box: Sequence[float], *, out_res: float | None = None) -> np.ndarray:
        """(2, H, W) linear power (NaN invalid) of a pass on `grid` (or its coarse grid), items first-valid."""
        resign = self.network.signer.resign if self.network.signer is not None else None
        layers = []
        for item in p.items:
            if not boxes_overlap(item.bbox, box):
                continue
            try:
                pols = [read_onto_grid(item.hrefs[pol], grid, resampling="bilinear", out_res=out_res,
                                       attempts=self.settings.read_attempts, resign=resign,
                                       handles=self.handles, sleep=self.network.sleep, env=self.network.env,
                                       use_overview=bool(out_res) and self.settings.archive_use_overview)
                        for pol in POLS]
            except SourceMissing:
                self.missing[item.id] += 1
                continue
            layers.append(np.stack(pols))
        target = coarse_grid(grid, out_res) if out_res else grid
        if not layers:
            return np.full((2,) + target.shape, np.nan, np.float32)
        mosaic, _ = mosaic_first_valid(layers, valid=positive)
        return mosaic


# ------------------------------------------------------------------ one tile
class FinalFailure(Exception):
    """A tile that cannot get the layer for a reason a rerun would not change (no post pass, no coverage)."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass
class ArchiveProduct:
    arrays: dict
    meta: dict
    depth: int


def read_archive(passes: Sequence[Pass], post: Pass, grid: Grid, box: Sequence[float], reader: PassReader,
                 settings: S1Settings, coverage_of: Callable[[Pass], float]) -> ArchiveProduct:
    """Archive frames and statistics (20 m) of the given archive passes (oldest first)."""
    n = len(passes)
    stats_idx = spread_indices(n, settings.stats_frames)
    if settings.archive_frames <= len(stats_idx):
        stored_idx = [stats_idx[j] for j in spread_indices(len(stats_idx), settings.archive_frames)]
    else:
        stored_idx = spread_indices(n, settings.archive_frames)
    coarse = coarse_grid(grid, settings.archive_res_m)
    frames: dict[int, np.ndarray] = {}
    empty: list[str] = []
    for index in sorted(set(stats_idx) | set(stored_idx)):
        power = reader.read(passes[index], grid, box, out_res=settings.archive_res_m)
        db = power_to_db(boxcar_power(power, settings.archive_smooth_px))
        if np.isfinite(db).all(axis=0).any():
            frames[index] = db
        else:
            empty.append(passes[index].pass_id)
    used_stats = [i for i in stats_idx if i in frames]
    used_stored = [i for i in stored_idx if i in frames]
    shape = (2,) + coarse.shape
    stack = np.stack([frames[i] for i in used_stats]) if used_stats else np.zeros((0,) + shape, np.float32)
    stats, depth = archive_stats(stack)
    stored = np.stack([frames[i] for i in used_stored]) if used_stored else np.zeros((0,) + shape, np.float32)
    days = np.array([(post.date - passes[i].date).days for i in used_stored], np.int16)
    arrays = {"archive": quantise_db(stored).reshape((len(used_stored),) + shape), "archive_days": days,
              "stats": stats.astype(np.float16), "stats_depth": depth}
    meta = {"archive_available": n, "archive_depth": len(used_stats), "archive_stored": len(used_stored),
            "depth_median": float(np.median(depth)) if depth.size else 0.0,
            "archive_passes": [passes[i].record(coverage_of(passes[i])) for i in used_stored],
            "stats_dates": [passes[i].date.isoformat() for i in used_stats],
            "archive_dates": [passes[i].date.isoformat() for i in used_stored],
            "empty_frames": empty, "archive_grid": coarse.to_dict(), "archive_res_m": settings.archive_res_m,
            "archive_read": ("internal overview not coarser than archive_res_m, bilinear" if
                             settings.archive_use_overview else "full resolution, bilinear"),
            "stats_names": list(STATS_NAMES), "archive_span": [
                (post.date - timedelta(days=settings.archive_span_days)).isoformat(),
                (post.date - timedelta(days=settings.archive_gap_days)).isoformat()],
            "quantisation": {"db_range": list(ARCHIVE_DB_RANGE), "nodata": 255}}
    return ArchiveProduct(arrays, meta, len(used_stats))


@dataclass
class TileProduct:
    unified: tuple[dict, dict] | None = None
    placebo: tuple[dict, dict] | None = None
    placebo_reason: str = ""
    info: dict = field(default_factory=dict)


def _coverage_cache(box: Sequence[float]) -> Callable[[Pass], float]:
    memo: dict[str, float] = {}

    def coverage_of(p: Pass) -> float:
        if p.pass_id not in memo:
            memo[p.pass_id] = coverage(box, p.items)
        return memo[p.pass_id]
    return coverage_of


def match_and_read_post(info: TileInfo, passes: Sequence[Pass], reader: PassReader, settings: S1Settings,
                        coverage_of: Callable[[Pass], float]) -> tuple[Candidate, np.ndarray, list[dict], Anchor]:
    anchor = post_anchor(info.row)
    if anchor is None:
        raise FinalFailure("no_post_date", "the manifest row has no post date")
    ranked = rank_post(passes, anchor, coverage_of, settings)
    tried = [{"id": c.pass_.pass_id, "match": c.match, "coverage": round(c.coverage, 4), "offset_days": c.offset_days}
             for c in ranked[: max(settings.post_candidates, 5)]]
    if not ranked:
        span = settings.approx_post_days if anchor.approximate else settings.post_window_days
        raise FinalFailure("no_post_pass", f"no pass covering the tile within {list(span)} days of {anchor.day}")
    for cand in ranked[: settings.post_candidates]:
        power = reader.read(cand.pass_, info.grid, info.box)
        if positive(power).all(axis=0).any():
            return cand, power, tried, anchor
    raise FinalFailure("no_coverage", f"{min(len(ranked), settings.post_candidates)} candidate pass(es) without "
                                      "valid pixels on the tile")


def build_tile(info: TileInfo, passes: Sequence[Pass], reader: PassReader, settings: S1Settings, *,
               unified: bool = True, placebo: bool = False, post_pass_id: str | None = None,
               group_id: str = "") -> TileProduct:
    """The 'unified' (and 'placebo') arrays and meta of one tile; raises FinalFailure for final reasons."""
    coverage_of = _coverage_cache(info.box)
    product = TileProduct()
    reader.missing.clear()                      # items whose assets are missing, per tile
    found = [p for p in passes if p.pass_id == post_pass_id] if (post_pass_id and not unified) else []
    if found:                                   # placebo only: the post pass recorded in the unified layer
        post = found[0]
    else:
        cand, post_power, tried, anchor = match_and_read_post(info, passes, reader, settings, coverage_of)
        post = cand.pass_
    if unified:
        archive = archive_passes(passes, post, coverage_of, settings)
        pre_pass, pre_power = None, None
        for candidate in list(reversed(archive))[:3]:
            power = reader.read(candidate, info.grid, info.box)
            if positive(power).all(axis=0).any():
                pre_pass, pre_power = candidate, power
                break
        if pre_power is None:
            pre_power = np.full((2,) + info.grid.shape, np.nan, np.float32)
        arch = read_archive(archive, post, info.grid, info.box, reader, settings, coverage_of)
        post_db = power_to_db(post_power)
        post_valid = positive(post_power).all(axis=0)
        smooth = power_to_db(boxcar_power(post_power, settings.smooth_px))
        arrays = {"post": post_db.astype(np.float16), "post_valid": post_valid.astype(np.uint8),
                  "post_smooth": smooth.astype(np.float16), "pre": power_to_db(pre_power).astype(np.float16),
                  **arch.arrays}
        flags = []
        if arch.depth < settings.min_archive_frames:
            flags.append("shallow_archive")
        if pre_pass is None:
            flags.append("no_pre")
        meta = {"tile": info.tile, "group": group_id, "grid": info.grid.to_dict(), "chain": "unified",
                "collection": settings.collection, "stac_url": settings.stac_url,
                "units": "dB = 10 log10(gamma0 RTC linear power)", "post_res_m": abs(info.grid.transform[0]),
                "post_date": anchor.day.isoformat(), "post_date_source": anchor.source,
                "post_date_approximate": bool(anchor.approximate),
                "post_match": cand.match, "post_offset_days": cand.offset_days,
                "post_pass": post.record(coverage_of(post)), "post_candidates": tried,
                "pre_pass": pre_pass.record(coverage_of(pre_pass)) if pre_pass else None,
                "orbit": {"relative_orbit": post.relative_orbit, "orbit_state": post.orbit_state,
                          "platform": post.platform},
                "relative_orbit": post.relative_orbit, "orbit_state": post.orbit_state,
                "pass_direction": post.orbit_state, "same_orbit": settings.same_orbit,
                "post_valid_fraction": float(post_valid.mean()) if post_valid.size else 0.0,
                "smoothing": {"post_smooth_px": settings.smooth_px, "archive_smooth_px": settings.archive_smooth_px,
                              "domain": "linear power (boxcar of valid neighbours) before dB",
                              "post": "unsmoothed; post_smooth holds the smoothed post"},
                "resampling": "bilinear on linear power; items of a pass first-valid in time order",
                "flags": flags, "min_archive_frames": settings.min_archive_frames,
                "settings_fp": settings.fingerprint("unified"), "settings": settings.layer_settings("unified"),
                "missing_items": sorted(reader.missing), "built": now_iso(), **arch.meta}
        product.unified = (arrays, meta)
        product.info.update(depth=arch.depth, post_match=cand.match,
                            orbit=f"{post.orbit_state[:3]}_{post.relative_orbit}")
    if placebo:
        key, other = other_orbit_archive(passes, post, coverage_of, settings)
        if not other:
            product.placebo_reason = "no_other_orbit"
        else:
            arch = read_archive(other, post, info.grid, info.box, reader, settings, coverage_of)
            depth = np.asarray(arch.arrays["stats_depth"])
            valid_fraction = float((depth > 0).mean()) if depth.size else 0.0
            if arch.depth == 0:
                product.placebo_reason = "other_orbit_empty"
            elif valid_fraction < settings.min_coverage:     # mostly no archive: not a wrong-orbit archive
                product.placebo_reason = "other_orbit_partial"
            else:
                meta = {"tile": info.tile, "group": group_id, "grid": info.grid.to_dict(), "placebo": "wrong_orbit",
                        "relative_orbit": key[0], "orbit_state": key[1], "post_pass": post.record(),
                        "post_relative_orbit": post.relative_orbit, "post_orbit_state": post.orbit_state,
                        "placebo_coverage": round(float(np.mean([coverage_of(p) for p in other])), 4),
                        "placebo_valid_fraction": round(valid_fraction, 4),
                        "collection": settings.collection, "built": now_iso(),
                        "settings_fp": settings.fingerprint("placebo"), "settings": settings.layer_settings("placebo"),
                        "smoothing": {"archive_smooth_px": settings.archive_smooth_px}, **arch.meta}
                product.placebo = (arch.arrays, meta)
        product.info["placebo"] = "written" if product.placebo else product.placebo_reason
    return product


# ------------------------------------------------------------------ one group
def search_body(settings: S1Settings, infos: Sequence[TileInfo], anchors: Sequence[Anchor]) -> dict:
    """The STAC search body of a group: union footprint, archive span before the earliest post date to the end of the
    latest post window."""
    box = union_box([i.box for i in infos], margin_deg=0.005)
    before = max(settings.archive_span_days, -settings.post_window_days[0], -settings.approx_post_days[0])
    first = min(a.day for a in anchors) - timedelta(days=before + 2)
    after = settings.post_window_days[1]
    if any(a.approximate for a in anchors):
        after = max(after, settings.approx_post_days[1])
    last = max(a.day for a in anchors) + timedelta(days=max(after, 0) + 1)
    return {"collections": [settings.collection], "intersects": box_polygon(box),
            "datetime": datetime_range(first, last), "limit": SEARCH_LIMIT}


def placebo_selection(freeze, scope: str, settings: S1Settings) -> set[str]:
    """The deterministic subset of DEV tiles that get a wrong-orbit archive: the first placebo_orbit_tiles DEV tiles
    of the frozen scope in salted order. It depends on the freeze, the scope and the settings only (never on a run's
    --datasets / --limit or on which tiles have a native layer yet); a run fetches the selected tiles it covers.
    Consumers of the 'placebo' layer use the same selection, so layers of other selections are ignored."""
    if settings.placebo_orbit_tiles <= 0:
        return set()
    dev = sorted(freeze.tiles("DEV", scope))
    return set(salted_order(dev, settings.placebo_salt)[: settings.placebo_orbit_tiles])


def selected_placebo_tiles(freeze, scope: str, cfg: Mapping) -> set[str]:
    """placebo_selection with the settings of a configuration (for the consumers of the 'placebo' layer)."""
    return placebo_selection(freeze, scope, S1Settings.from_config(cfg))


def placebo_usable(store, tile: str, selected: set[str] | frozenset[str]) -> bool:
    """Whether a consumer (the evaluation variant placebo_orbit) uses the tile's 'placebo' layer: the layer
    exists and either the tile is in the current selection (selected_placebo_tiles) or the layer records no
    selection (made outside this chain: the synthetic corpus, test worlds). A layer of the chain recording a
    selection that no longer holds the tile (another placebo_orbit_tiles, salt or scope) is a leftover and ignored."""
    if not store.has(tile, "placebo"):
        return False
    if tile in selected:
        return True
    meta = layer_meta(store, tile, "placebo")
    return meta is not None and "selection" not in meta and "settings_fp" not in meta


def layer_meta(store, tile: str, layer: str) -> dict | None:
    """The meta of a stored layer; None when absent, {} when unreadable (it is rebuilt)."""
    if not store.has(tile, layer):
        return None
    try:
        return dict(store.read(tile, layer, keys=[])["meta"] or {})
    except Exception:  # noqa: BLE001 - an unreadable layer counts as stale
        return {}


def stale_layers(store, tile: str, settings: S1Settings, *, placebo: bool) -> tuple[dict | None, list[str]]:
    """(unified meta or None, layers to rebuild because they exist but were built with other settings or for
    another post pass). A missing layer is not listed (it is simply built)."""
    unified = layer_meta(store, tile, "unified")
    stale = []
    if unified is not None and unified.get("settings_fp") != settings.fingerprint("unified"):
        stale.append("unified")
    if placebo:
        other = layer_meta(store, tile, "placebo")
        post_id = ((unified or {}).get("post_pass") or {}).get("id")
        if other is not None and (other.get("settings_fp") != settings.fingerprint("placebo")
                                  or ((other.get("post_pass") or {}).get("id")) != post_id):
            stale.append("placebo")
    return unified, stale


def process_group(group: FetchGroup, emit: Callable[[Outcome], None], stop: threading.Event, *,
                  infos: Mapping[str, TileInfo], store, settings: S1Settings, network: Network, force: bool,
                  placebo_tiles: set[str], placebo_scope: str = "") -> None:
    """Fetch every tile of one group; emits one Outcome per tile (see batch.run_groups). A layer is (re)built when
    it is missing, forced, or stale (built with other settings; a placebo also with its unified layer or when it
    belongs to another post pass)."""
    gid = group.group_id
    work: list[tuple[TileInfo, bool, bool, str | None, list[str]]] = []
    for tile in group.tiles:
        wants_p = tile in placebo_tiles
        unified, stale = (None, []) if force else stale_layers(store, tile, settings, placebo=wants_p)
        need_u = force or unified is None or "unified" in stale
        need_p = wants_p and (force or need_u or "placebo" in stale or not store.has(tile, "placebo"))
        if not need_u and not need_p:
            emit(Outcome(tile, gid, "skipped", "exists"))
            continue
        post_id = None if need_u else ((unified or {}).get("post_pass") or {}).get("id")
        work.append((infos[tile], need_u, need_p, post_id, stale))
    if not work:
        return

    def drop_stale(tile: str, layers: Sequence[str]) -> str:
        """Remove stale layers a rebuild could not replace (a final failure under the current settings); a placebo
        goes with its stale unified layer."""
        layers = list(layers) + (["placebo"] if "unified" in layers and "placebo" not in layers else [])
        gone = [layer for layer in layers if store.has(tile, layer)]
        for layer in gone:
            store.path(tile, layer).unlink(missing_ok=True)
        return f" (stale {', '.join(gone)} layer removed)" if gone else ""

    anchored = []
    for info, need_u, need_p, post_id, stale in work:
        anchor = post_anchor(info.row)
        if anchor is None:
            emit(Outcome(info.tile, gid, "final", "no_post_date",
                         "the manifest row has no post date" + drop_stale(info.tile, stale)))
        else:
            anchored.append((info, need_u, need_p, post_id, anchor, stale))
    if not anchored:
        return
    try:
        body = search_body(settings, [a[0] for a in anchored], [a[4] for a in anchored])
        features = network.search(settings.stac_url, body)
    except Exception as exc:  # noqa: BLE001 - the whole group waits for the next run
        for info, *_ in anchored:
            emit(Outcome(info.tile, gid, "error", "search", f"{type(exc).__name__}: {exc}"))
        return
    items, dropped = normalise_items(features)
    passes = group_passes(items, settings.pass_gap_minutes)
    selection = {"salt": settings.placebo_salt, "tiles": settings.placebo_orbit_tiles, "scope": placebo_scope}
    with HandleCache(network.opener) as handles:
        reader = PassReader(network, settings, handles)
        for info, need_u, need_p, post_id, _anchor, stale in anchored:
            if stop.is_set():
                return
            try:
                product = build_tile(info, passes, reader, settings, unified=need_u, placebo=need_p,
                                     post_pass_id=post_id, group_id=gid)
                if product.unified is not None:
                    arrays, meta = product.unified
                    meta["search"] = {"items": len(items), "dropped": dict(dropped), "passes": len(passes)}
                    store.write(info.tile, "unified", arrays, meta, purpose="inputs")
                if product.placebo is not None:
                    arrays, meta = product.placebo
                    meta["selection"] = selection
                    store.write(info.tile, "placebo", arrays, meta, purpose="inputs")
                elif store.has(info.tile, "placebo") and (need_p or product.unified is not None):
                    old = layer_meta(store, info.tile, "placebo") or {}
                    post_now = (product.unified or ({}, {}))[1].get("post_pass", {}).get("id")
                    if need_p or old.get("settings_fp") != settings.fingerprint("placebo") \
                            or (old.get("post_pass") or {}).get("id") != post_now:
                        store.path(info.tile, "placebo").unlink(missing_ok=True)     # older post pass / settings
                if stale:
                    product.info["stale"] = ",".join(stale)
                emit(Outcome(info.tile, gid, "ok", "", "", dict(product.info)))
            except FinalFailure as exc:
                emit(Outcome(info.tile, gid, "final", exc.reason, exc.detail + drop_stale(info.tile, stale)))
            except Exception as exc:  # noqa: BLE001 - recorded; the group stays without DONE
                emit(Outcome(info.tile, gid, "error", "read", f"{type(exc).__name__}: {exc}"))


# ------------------------------------------------------------------ the command
def _caches(cfg: Mapping, workers: int) -> str:
    from .gdal_env import cache_note
    block = get(cfg, "inputs.fetch.gdal_block_cache_mb", None)
    return cache_note(workers, None if block is None else int(block), get(cfg, "inputs.fetch.gdal_cache_mb", 512))


def depth_bin(depth: int) -> str:
    return DEPTH_BINS[0] if depth < 6 else DEPTH_BINS[1] if depth < 12 else DEPTH_BINS[2]


def run_s1(ctx, scope: str = "pilot", *, datasets: Iterable[str] | None = None,
           roles: Sequence[str] = SCOPE_ROLES, workers: int | None = None, force: bool = False,
           limit: int | None = None, network: Network | None = None, refresh_stac: bool = False,
           only: Iterable[str] | None = None) -> dict:
    """Fetch the RTC chain ('unified', 'placebo') of the scope's tiles. Returns a summary with 'failed' (tiles that
    failed in this run, final reasons included) and 'errors' (transient failures)."""
    cfg = ctx.cfg
    settings = S1Settings.from_config(cfg)
    freeze = ctx.freeze
    store = ctx.store
    root = Path(ctx.corpus_root)
    cache_root = Path(ctx.local.cache_root)
    tiles, missing = scope_tiles(freeze, store, scope, roles=roles, datasets=datasets, limit=limit, only=only)
    workers = int(workers if workers is not None else settings.workers)
    selected = placebo_selection(freeze, scope, settings)            # from the frozen scope, before any filter
    placebo_set = selected & set(tiles)
    fingerprints = {"unified": settings.fingerprint("unified"), "placebo": settings.fingerprint("placebo")}
    banner("inputs s1: Sentinel-1 RTC post, pre and archive on each tile grid -> 'unified' (+ 'placebo')", {
        "freeze": freeze.freeze_id, "scope": scope, "roles": ", ".join(roles),
        "tiles": f"{len(tiles)} with a native layer" + (f"; {sum(missing.values())} without (run corpus build)"
                                                         if missing else ""),
        "collection": f"{settings.collection} at {settings.stac_url}",
        "post": f"window {list(settings.post_window_days)} d; approximate dates d: first covering pass in "
                f"[d, d + {settings.approx_post_days[1]}], d {settings.approx_post_days[0]:+d} only as fallback",
        "archive": f"{settings.archive_months:g} months ({settings.archive_span_days} d) ending "
                   f"{settings.archive_gap_days} d before the post; stats {settings.stats_frames} frames, stored "
                   f"{settings.archive_frames}, {settings.archive_res_m:g} m",
        "smoothing": f"post {settings.smooth_px}x{settings.smooth_px}, archive "
                     f"{settings.archive_smooth_px}x{settings.archive_smooth_px} (linear power)",
        "placebo": f"{len(placebo_set)} in this run of the {len(selected)} selected DEV tiles of the scope "
                   f"(placebo_orbit_tiles {settings.placebo_orbit_tiles}; wrong-orbit archive)",
        "settings": f"digest unified {fingerprints['unified']}, placebo {fingerprints['placebo']} (layers built "
                    "with other settings are rebuilt)", "workers": workers, "caches": _caches(cfg, workers),
        "force": force,
        "cache": cache_root / "inputs" / "s1", "errors": errors_path(root, "inputs_s1")}, log)
    if missing:
        log.warning(f"{sum(missing.values())} scope tile(s) have no native layer yet and are left out: "
                    + ", ".join(f"{d} {n}" for d, n in sorted(missing.items())))
    started = time.monotonic()
    with stage("tile grids and fetch groups", log) as note:
        infos = tile_infos(freeze, store, tiles)
        groups = make_groups(infos, settings.block_km)
        note["summary"] = f"{len(tiles)} tiles in {len(groups)} groups"
    if network is None:
        network = default_network(cfg, cache_root, refresh=refresh_stac)

    def process(group: FetchGroup, emit, stop) -> None:
        process_group(group, emit, stop, infos=infos, store=store, settings=settings, network=network, force=force,
                      placebo_tiles=placebo_set, placebo_scope=scope)

    def done_valid(group: FetchGroup, record: dict) -> bool:
        if record.get("settings_fp") != fingerprints:          # built with other settings (or an older marker)
            return False
        known = set(record.get("tiles_ok") or []) | set(record.get("tiles_final") or {})
        if not set(group.tiles) <= known:
            return False
        none = set(record.get("placebo_none") or [])
        for tile in record.get("tiles_ok") or []:
            if tile in infos and not store.has(tile, "unified"):
                return False
            if tile in placebo_set and tile not in none and not store.has(tile, "placebo"):
                return False
        return True

    def done_info(group: FetchGroup, outcomes: list[Outcome]) -> dict:
        return {"settings_fp": fingerprints,
                "placebo_none": sorted(o.tile for o in outcomes if o.status == "ok"
                                       and o.info.get("placebo") not in (None, "written"))}

    with stage(f"fetch {len(tiles)} tiles in {len(groups)} groups", log) as note:
        outcomes = run_groups("inputs_s1", "s1", groups, process, workers=workers, cache_root=cache_root,
                              corpus_root=root, force=force, done_valid=done_valid, done_info=done_info,
                              roles=freeze.roles, ctx=ctx)
        counts = Counter(o.status for o in outcomes)
        note["summary"] = ", ".join(f"{counts[s]} {s}" for s in ("ok", "skipped", "final", "error"))
    summary = _report(outcomes, tiles, missing, store, root)
    log.info(f"layers in {root / 'tiles'}; {human_time(time.monotonic() - started)}"
             + (f"; failures in {errors_path(root, 'inputs_s1')}" if summary["failed"] else ""))
    return summary


def _report(outcomes: Sequence[Outcome], tiles: Sequence[str], missing: Counter, store, root: Path) -> dict:
    by = summarise(outcomes)
    stale = Counter(o.dataset for o in outcomes if o.status == "ok" and o.info.get("stale"))
    depth_hist: dict[str, Counter] = {}
    matches: dict[str, Counter] = {}
    placebo: Counter = Counter()
    for tile in tiles:
        if not store.has(tile, "unified"):
            continue
        try:
            meta = store.read(tile, "unified", keys=[])["meta"]
        except Exception:  # noqa: BLE001 - an unreadable layer counts as absent here
            continue
        dataset = dataset_of(tile)
        depth_hist.setdefault(dataset, Counter())[depth_bin(int(meta.get("archive_depth", 0)))] += 1
        matches.setdefault(dataset, Counter())[str(meta.get("post_match", "?"))] += 1
        placebo[dataset] += int(store.has(tile, "placebo"))
    rows = []
    for dataset in sorted({dataset_of(t) for t in tiles} | set(missing)):
        c = by.get(dataset, Counter())
        d = depth_hist.get(dataset, Counter())
        rows.append({"dataset": dataset, "tiles": sum(1 for t in tiles if dataset_of(t) == dataset),
                     "no native": missing.get(dataset, 0), "ok": c["ok"], "of which stale": stale[dataset],
                     "already": c["skipped"], "no post": c["final:no_post_date"] + c["final:no_post_pass"],
                     "no coverage": c["final:no_coverage"], "errors": c["error"],
                     "depth<6": d["<6"], "6-11": d["6-11"], ">=12": d[">=12"], "placebo": placebo[dataset]})
    if rows:
        log_table("inputs s1 summary (tiles; stale = rebuilt, built with other settings; archive depth = stats "
                  "frames with valid pixels)", rows, logger=log)
    match_rows = [{"dataset": d, **{k: m[k] for k in POST_MATCHES}} for d, m in sorted(matches.items())]
    if match_rows:
        log_table("post pass match", match_rows, logger=log)
    reasons = Counter((o.status, o.reason) for o in outcomes if o.status in ("final", "error"))
    if reasons:
        log_table("failures by reason", [{"status": s, "reason": r, "tiles": n} for (s, r), n in reasons.most_common()],
                  logger=log)
    failed = sum(1 for o in outcomes if o.status in ("final", "error"))
    errors = sum(1 for o in outcomes if o.status == "error")
    summary = {"finished": now_iso(), "tiles": len(tiles), "missing_native": sum(missing.values()),
               "ok": sum(1 for o in outcomes if o.status == "ok"),
               "skipped": sum(1 for o in outcomes if o.status == "skipped"), "stale": sum(stale.values()),
               "failed": failed, "errors": errors,
               "by_dataset": rows, "post_match": {d: dict(m) for d, m in matches.items()},
               "reasons": {f"{s}:{r}": n for (s, r), n in reasons.items()}}
    write_json(root / "build" / "inputs_s1_summary.json", summary)
    return summary


def last_errors(corpus_root: str | Path) -> list[dict]:
    """The error records of the latest inputs_s1 run."""
    records, _ = read_jsonl_lenient(errors_path(corpus_root, "inputs_s1"))
    if not records:
        return []
    last = max(r.get("run", "") for r in records)
    return [r for r in records if r.get("run", "") == last]
