"""A synthetic corpus for tests and smoke runs: a small world with the structure of the real one, split and frozen by
the real corpus code, with every store layer of its DEV and COMPARE tiles written directly.

World (deterministic from the seed). Each site is a flood plain at 10 m in the UTM zone of its centre (sites on six
continents, at least 39 km apart): a valley whose DEM rises away from a channel (micro-relief, a gentle downstream
slope), the channel and sometimes an oxbow lake (old water), a flood filling the valley below a water level (new
water), WorldCover patches (crops 40, grass 30, shrubs 20, tree cover 10, built-up 50, herbaceous wetland 90,
permanent water 80) and on some sites a steep forested ridge (layover and shadow in the terrain 'geom' bits).
Backscatter (dB VV / VH): the normal state by class (dry land about -10 / -16, trees -7 / -12.5, built-up -3 / -9,
water -20 / -26) plus a static texture; every acquisition adds a smooth temporal deviation (about 1.5 dB; wetland
inundated in some archive frames) and gamma speckle (4.4 looks). After the event open flood water is dark (-20.5 /
-26.5), wind-roughened flood water only a little (-12 / -20), flooded wetland dark from an already dark, variable
normal state (ambiguous d'), and flood under tree cover or in built-up areas is NOT darker (double bounce: hidden),
so observability decides what a SAR-only annotator can see. Old water is dark in every archive frame (reference
water R). Archive: 12 acquisitions every 12 days ending 30 days before the post pass, read on the 20 m archive grid
(2 x 2 mean and 3 x 3 boxcar in linear power), statistics over them, quantised frames; a few tiles have 6 frames
(short archive: obs excluded), a few lose a strip of one frame, a few lose post SAR at a swath edge, some carry a
wrong-orbit archive ('placebo'), some a DEM void.

Datasets and events. Development events (`events`) cycle kurosiwo, impactmesh, geoid, c2sms, kurosiwo, impactmesh,
geoid, sen1floods11; the first impactmesh event is the twin of the first kurosiwo event (same EMSR code and site,
grids shifted by 8 x 16 px; exposure 'open' like TRACE's identity-gated ImpactMesh codes). On top of them:
  kurosiwo official TEST event            sealed -> T1 (no layer written)
  kurosiwo train event linked to it       read, joined by the exposure record's link -> QUARANTINE (no layer)
  impactmesh twin of the TEST event       name-only code, sealed -> T1
  geoid held-out reserved activation      sealed -> T1
  sen1floods11 event of the official test split   comparability -> COMPARE (every layer)
Labels by protocol (schema codes, written through the LabelGuard; for a tile the measurement seal protects, a computed
confirmation candidate, a raw label file of obsflood.measure.rawlabels instead, and no cems layer): kurosiwo
sar_expert DON (old water; new water the SAR shows, a jittered edge; hidden flood called dry), impactmesh cems_mixed
DON (the CEMS map: observed flood, which includes part of the hidden flood, and hydrography; outside the product AOI
unknown), geoid optical_mixed DON (flood except under canopy; clouds unknown), c2sms s1_side DW (water dark in the
post) with label_alt (the S2 side: water except under canopy; clouds unknown), sen1floods11 hand DW (every water the
SAR shows). The 'cems' layer (codes 1 flood, 2 reference water, 3 AOI, 0 outside) exists for tiles with an EMSR code;
tables/provenance.csv lists its product per tile; tables/twins.csv comes from labels.twins.build_twins.

Pipeline: plan -> manifest rows (corpus.readers.base.manifest_row; exposure from the synthetic world's exposure
record <root>/exposure.yaml) -> manifest/ingest_<dataset>.csv -> corpus.ingest.merge_manifest -> corpus.split.run_split
(the configured folds, k = 3 in configs/smoke.yaml, with the fold salt that serves the study's folds best in a
world this small (fold_salt); pilot scope: every DEV tile, but one c2sms event when there are several) ->
corpus.split.run_freeze -> store layers -> labels.observability.derive_tile -> twins and provenance tables ->
<corpus_root>/synth.json (status 'building' until the end, then 'complete', or 'incomplete' when a tile failed:
build/synth_errors.jsonl). Also writes <root>/local_paths.yaml (corpus_root <root>/corpus, runs_root <root>/runs,
cache_root <root>/cache; no raw dataset and no weight file). A re-split of the synthetic corpus needs
--set corpus.exposure=<root>/exposure.yaml --set corpus.geoid_main=false. Module-level imports are the standard
library only (the 'synth' command is registered in obsflood/cli.py).

write_cems_packages(corpus_root, freeze, tiles, dest_root) writes synthetic CEMS vector packages (shapefile zips whose
polygons are the pixel runs of the tiles' 'cems' maps, so labels.cems rasterises them back exactly, and a source table
from tables/provenance.csv) as hand-placed packages under <dest_root>/<code>/manual/: the network's stand-in for the
measurement seal's isolated CEMS fetch in its synthetic rehearsal and tests.
"""
from __future__ import annotations

import datetime
import hashlib
import math
import shutil
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

DEFAULT_CONFIG = "configs/smoke.yaml"
GLOBAL_DEFAULT_CONFIG = "configs/core.yaml"            # the top-level --config default (cli.py)
MARKER = "synth.json"
CYCLE = ("kurosiwo", "impactmesh", "geoid", "c2sms", "kurosiwo", "impactmesh", "geoid", "sen1floods11")
LABEL_SOURCE = {"kurosiwo": "sar_expert", "impactmesh": "cems_mixed", "geoid": "optical_mixed", "c2sms": "s1_side",
                "sen1floods11": "hand"}
ASSERTS = {"kurosiwo": "DON", "impactmesh": "DON", "geoid": "DON", "c2sms": "DW", "sen1floods11": "DW"}
NATIVE_PRE = {"kurosiwo": 2, "impactmesh": 2, "geoid": 1, "c2sms": 0, "sen1floods11": 0}
NATIVE_OFFSET_DB = {"kurosiwo": 0.3, "impactmesh": 0.0, "geoid": -0.2, "c2sms": 0.1, "sen1floods11": -0.3}
ANCHORS = ((12.0, 45.5), (90.5, 24.0), (33.0, -14.0), (-90.5, 35.0), (-60.0, -16.0), (147.0, -30.0))
LOCATIONS = ("Ghana", "India", "Nigeria", "Pakistan", "Paraguay", "Somalia", "Spain", "Sri-Lanka", "USA", "Cambodia")
COMPARE_LOCATION = "Mekong"
# synthetic activation codes (outside the range of real CEMS activations)
KURO_TEST, KURO_LINKED, KURO_FIRST = 9001, 9002, 9100
IMPACTMESH_FIRST, GEOID_FIRST, GEOID_RESERVED = 9300, 9500, 9599
TWIN_OFFSET = (8, 16)                                  # rows, cols of a twin's tile layout in the site canvas
PAD = 6                                                # canvas margin (terrain stencils stay known at tile borders)
RES = 10.0
ARCHIVE_RES = 20.0
FRAMES, SHORT_FRAMES = 12, 6
ARCHIVE_STEP_DAYS, ARCHIVE_GAP_DAYS = 12, 30
LOOKS = 4.4
POST_SMOOTH_PX, ARCHIVE_SMOOTH_PX = 5, 3
NORMAL_DB = {10: (-7.0, -12.5), 20: (-9.0, -15.0), 30: (-11.0, -17.0), 40: (-10.0, -16.0), 50: (-3.0, -9.0),
             80: (-20.0, -26.0), 90: (-13.0, -19.0)}
OPEN_WATER_DB, WIND_WATER_DB, WET_WATER_DB = (-20.5, -26.5), (-12.0, -20.0), (-19.0, -25.0)
DOUBLE_BOUNCE_DB = {10: (1.5, 0.3), 50: (1.0, 0.5)}    # post change of flooded tree cover / built-up (not darker)
WRONG_ORBIT_DB = {10: (1.5, 1.0), 20: (0.5, 0.5), 30: (-0.5, -0.5), 40: (-1.0, -0.8), 50: (-2.5, -1.5), 80: (0.0, 0.0),
                  90: (-0.5, -0.5)}                    # the normal state seen from another relative orbit
PRODUCT_SOURCES = (("s1", "Sentinel-1", 0.02), ("optical", "Pleiades", 2.4), ("sar_other", "COSMO-SkyMed", 0.6),
                   ("optical", "SPOT-7", 6.0))         # sensor class, name, image time - post pass (days)
EVENT_KINDS = ("dev", "twin", "test", "linked", "twin_test", "reserved", "compare")


def _log():
    from .console import get_logger
    return get_logger("synth")


# ------------------------------------------------------------------ the plan
@dataclass
class SitePlan:
    index: int
    lon: float
    lat: float
    epsg: int
    x0: float                       # canvas top-left corner (UTM metres)
    y0: float
    height: int                     # canvas pixels, PAD included
    width: int
    orbit_state: str
    relative_orbit: int
    ridge: bool
    lake: bool
    void: bool
    aoi_cut: bool
    source: tuple                   # PRODUCT_SOURCES entry of the site's CEMS product
    events: list = field(default_factory=list)


@dataclass
class EventPlan:
    dataset: str
    event_id: str
    emsr: str
    kind: str                       # EVENT_KINDS
    official_split: str
    part: str
    site: int
    offset: tuple                   # (rows, cols) of the tile layout inside the site canvas (PAD excluded)
    post_date: str
    pass_date: str
    number: int
    aoi: str = ""
    tiles: list = field(default_factory=list)


@dataclass
class TilePlan:
    tile: str
    native_id: str
    event: EventPlan
    row0: int                       # top-left pixel in the site canvas (PAD included)
    col0: int
    grid: Any                       # obsflood.geo.Grid


@dataclass
class World:
    seed: int
    size: int
    tiles_per_event: int
    sites: list
    events: list
    archive_step_days: int = ARCHIVE_STEP_DAYS          # days between archive frames

    @property
    def tiles(self) -> list:
        return [t for e in self.events for t in e.tiles]

    def by_tile(self) -> dict:
        return {t.tile: t for t in self.tiles}

    def special(self) -> dict:
        """{kind: event id} of the events that are not plain development events (and the first twin)."""
        return {e.kind: e.event_id for e in self.events if e.kind != "dev"}


def salted(seed: int, *parts) -> int:
    text = "|".join(["obsflood-synth", str(seed), *map(str, parts)])
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def _layout(n: int) -> tuple[int, int]:
    cols = int(math.ceil(math.sqrt(n)))
    return int(math.ceil(n / cols)), cols


def _day(start: datetime.date, days: int) -> str:
    return (start + datetime.timedelta(days=int(days))).isoformat()


def plan_world(events: int = 10, tiles_per_event: int = 4, size: int = 64, seed: int = 0, *,
               archive_step_days: int = ARCHIVE_STEP_DAYS) -> World:
    """Sites, events and tiles of the synthetic world (module docstring); metadata only. `archive_step_days`: the
    days between archive frames (default 12: the archive spans 162 days; 36 spans 426 days, so a frame 330-400
    days before the post exists, Plan D's season-matched frame)."""
    from .config import ConfigError
    from .geo import Grid, transform_points, utm_epsg
    from .schema import tile_id
    if int(events) < 5:
        raise ConfigError(f"synth: events must be >= 5 (one development event per dataset), got {events}")
    if int(tiles_per_event) < 1:
        raise ConfigError(f"synth: tiles_per_event must be >= 1, got {tiles_per_event}")
    if int(size) < 32 or int(size) % 2:
        raise ConfigError(f"synth: size must be an even number >= 32 (pixels at 10 m), got {size}")
    if int(archive_step_days) < 1:
        raise ConfigError(f"synth: archive_step_days must be >= 1, got {archive_step_days}")
    events, tiles_per_event, size = int(events), int(tiles_per_event), int(size)
    start = datetime.date(2019, 1, 10)
    counts = {d: 0 for d in LABEL_SOURCE}
    plans: list[EventPlan] = []

    def add(dataset: str, kind: str, split: str, part: str, emsr: str, event_id: str, number: int,
            aoi: str = "") -> EventPlan:
        i = len(plans)
        post = _day(start, 41 * i + salted(seed, "date", i) % 9)
        plan = EventPlan(dataset, event_id, emsr, kind, split, part, -1, (0, 0), post, post, number, aoi)
        plans.append(plan)
        return plan

    # development events
    first_kuro = None
    for i in range(events):
        dataset = CYCLE[i % len(CYCLE)]
        n = counts[dataset]
        counts[dataset] += 1
        if dataset == "kurosiwo":
            act = KURO_FIRST + n
            plan = add(dataset, "dev", "val" if n % 3 == 2 else "train", "", f"EMSR{act}", f"kurosiwo:{act}", n,
                       aoi=f"{act}_1")
            first_kuro = first_kuro or plan
        elif dataset == "impactmesh":
            if n == 0 and first_kuro is not None:
                code = first_kuro.emsr
                plan = add(dataset, "twin", "train", "", code, f"impactmesh:{code}", n, aoi=f"{code}_1")
            else:
                code = f"EMSR{IMPACTMESH_FIRST + n}"
                plan = add(dataset, "dev", ("train", "val", "test")[n % 3], "", code, f"impactmesh:{code}", n,
                           aoi=f"{code}_1")
        elif dataset == "geoid":
            code = f"EMSR{GEOID_FIRST + n}"
            plan = add(dataset, "dev", "", "heldout", code, f"geoid:{code}", n, aoi=f"{code}-1")
        elif dataset == "c2sms":
            uid = hashlib.sha256(f"c2sms|{seed}|{n}".encode("utf-8")).hexdigest()[:8]
            plan = add(dataset, "dev", "", "", "", f"c2sms:{uid}", n)
        else:
            location = LOCATIONS[n % len(LOCATIONS)] + ("" if n < len(LOCATIONS) else f"-{n // len(LOCATIONS)}")
            plan = add(dataset, "dev", "train" if n % 2 == 0 else "valid", "", "", f"sen1floods11:{location}", n,
                       aoi=location)
    # special events
    test = add("kurosiwo", "test", "test", "", f"EMSR{KURO_TEST}", f"kurosiwo:{KURO_TEST}", counts["kurosiwo"],
               aoi=f"{KURO_TEST}_1")
    add("kurosiwo", "linked", "train", "", f"EMSR{KURO_LINKED}", f"kurosiwo:{KURO_LINKED}", counts["kurosiwo"] + 1,
        aoi=f"{KURO_LINKED}_1")
    add("impactmesh", "twin_test", "test", "", test.emsr, f"impactmesh:{test.emsr}", counts["impactmesh"],
        aoi=f"{test.emsr}_1")
    add("geoid", "reserved", "", "heldout", f"EMSR{GEOID_RESERVED}", f"geoid:EMSR{GEOID_RESERVED}",
        counts["geoid"], aoi=f"EMSR{GEOID_RESERVED}-1")
    add("sen1floods11", "compare", "test", "", "", f"sen1floods11:{COMPARE_LOCATION}", counts["sen1floods11"],
        aoi=COMPARE_LOCATION)
    for plan in plans:
        if plan.dataset == "impactmesh" and plan.kind in ("twin", "twin_test"):
            host = next(p for p in plans if p.dataset == "kurosiwo" and p.emsr == plan.emsr)
            plan.post_date = _day(datetime.date.fromisoformat(host.post_date), 1)
        if plan.dataset == "kurosiwo":               # Kuro Siwo dates the flood; the first pass after it is the post
            plan.pass_date = _day(datetime.date.fromisoformat(plan.post_date), 1)
        else:
            plan.pass_date = plan.post_date
    # sites: one per event, twins share their host's site
    rows, cols = _layout(tiles_per_event)
    sites: list[SitePlan] = []
    for plan in plans:
        if plan.kind in ("twin", "twin_test"):
            host = next(p for p in plans if p.dataset == "kurosiwo" and p.emsr == plan.emsr)
            plan.site, plan.offset = host.site, TWIN_OFFSET
            plan.pass_date = host.pass_date              # the same Sentinel-1 pass
            sites[host.site].events.append(plan)
            continue
        index = len(sites)
        lon0, lat0 = ANCHORS[index % len(ANCHORS)]
        lon, lat = lon0 + 0.5 * (index // len(ANCHORS)), lat0 + 0.2 * ((index // len(ANCHORS)) % 2)
        epsg = utm_epsg(lon, lat)
        x, y = transform_points("EPSG:4326", f"EPSG:{epsg}", [lon, lon], [lat, lat])   # (pyproj: not one point)
        twin = any(p.kind in ("twin", "twin_test") and p.emsr == plan.emsr and plan.dataset == "kurosiwo"
                   for p in plans)
        height = rows * size + (TWIN_OFFSET[0] if twin else 0) + 2 * PAD
        width = cols * size + (TWIN_OFFSET[1] if twin else 0) + 2 * PAD
        x0 = math.floor((float(x[0]) - width * RES / 2) / RES) * RES
        y0 = math.floor((float(y[0]) + height * RES / 2) / RES) * RES
        site = SitePlan(index, lon, lat, epsg, x0, y0, height, width,
                        "ascending" if index % 2 == 0 else "descending", 10 + (salted(seed, "orbit", index) % 160),
                        ridge=index % 4 == 2, lake=index % 3 == 0, void=index % 5 == 3, aoi_cut=index % 3 == 1,
                        source=PRODUCT_SOURCES[index % len(PRODUCT_SOURCES)])
        sites.append(site)
        plan.site = index
        site.events.append(plan)
    # tiles
    counter = 0
    for plan in plans:
        site = sites[plan.site]
        for k in range(tiles_per_event):
            r, c = divmod(k, cols)
            row0 = PAD + plan.offset[0] + r * size
            col0 = PAD + plan.offset[1] + c * size
            grid = Grid(f"EPSG:{site.epsg}", (RES, 0.0, site.x0 + col0 * RES, 0.0, -RES, site.y0 - row0 * RES),
                        size, size)
            if plan.dataset == "kurosiwo":
                counter += 1
                native = f"k{counter:05d}"
            elif plan.dataset == "impactmesh":
                native = f"{plan.emsr}_1_p{k:03d}"
            elif plan.dataset == "geoid":
                native = f"{plan.emsr}-1-{k}_r0c0"
            elif plan.dataset == "c2sms":
                native = f"{plan.event_id.split(':', 1)[1]}_{k:02d}"
            else:
                native = f"{plan.aoi}_{salted(seed, 'chip', plan.event_id, k) % 900000 + 100000}"
            plan.tiles.append(TilePlan(tile_id(plan.dataset, native), native, plan, row0, col0, grid))
    return World(seed, size, tiles_per_event, sites, plans, int(archive_step_days))


# ------------------------------------------------------------------ manifest rows and the exposure record
def manifest_rows(world: World) -> list[dict]:
    """Manifest rows (schema.MANIFEST_COLUMNS; exposure left '') of every tile of the world."""
    from .corpus.readers.base import format_note, manifest_row
    rows = []
    for plan in world.events:
        site = world.sites[plan.site]
        post = datetime.date.fromisoformat(plan.post_date)
        pre = [_day(post, -12 * (j + 1)) for j in range(NATIVE_PRE[plan.dataset])][::-1]
        note: dict = {}
        if plan.dataset == "kurosiwo":
            note = {"post_date_source": "flood_date", "flood_date": plan.post_date}
        elif plan.dataset == "geoid":
            note = {"tree": "heldout", "local_images": 1, "local_labels": 0 if plan.kind == "reserved" else 1,
                    "post_date_source": "file_name"}
        elif plan.dataset == "sen1floods11":
            note = {"post_date_source": "sen1_official_metadata"}
        note["synthetic"] = 1
        orbit = f"{'ASC' if site.orbit_state == 'ascending' else 'DSC'}_{site.relative_orbit}"
        for t in plan.tiles:
            rows.append(manifest_row(plan.dataset, t.native_id, grid=t.grid, res_m=RES, asserts=ASSERTS[plan.dataset],
                                     label_source=LABEL_SOURCE[plan.dataset], part=plan.part or plan.official_split,
                                     event_id=plan.event_id, emsr=plan.emsr, aoi=plan.aoi,
                                     official_split=plan.official_split, post_date=plan.post_date, pre_dates=pre,
                                     orbit=orbit, note=format_note(note)))
    return sorted(rows, key=lambda r: r["tile_id"])


def exposure_record(world: World) -> dict:
    """The exposure record of the synthetic world (same rule shapes as configs/exposure.yaml)."""
    kuro_codes = sorted({e.emsr for e in world.events if e.dataset == "kurosiwo"}, key=lambda c: int(c[4:]))
    test = [e for e in world.events if e.kind == "test"]
    linked = [e for e in world.events if e.kind == "linked"]
    geoid_read = sorted({e.emsr for e in world.events if e.dataset == "geoid" and e.kind == "dev"},
                        key=lambda c: int(c[4:]))
    reserved = sorted({e.emsr for e in world.events if e.kind == "reserved"})
    test_codes = sorted({e.emsr for e in test})
    return {
        "schema": "obsflood.exposure",
        "sets": {"kuro_test_events": sorted(e.event_id for e in test), "kuro_test_codes": test_codes,
                 "geoid_heldout_read": geoid_read, "geoid_reserved": reserved,
                 "impactmesh_identity_gated_codes": sorted(set(kuro_codes) | set(geoid_read) | set(reserved),
                                                           key=lambda c: int(c[4:])),
                 "impactmesh_name_only_codes": sorted(set(test_codes) | set(reserved), key=lambda c: int(c[4:]))},
        "datasets": {
            "kurosiwo": {"default": "read", "rules": [
                {"when": {"official_split": ["test"]}, "exposure": "sealed", "source": "synthetic official TEST"},
                {"when": {"event_in": "kuro_test_events"}, "exposure": "sealed", "source": "synthetic TEST events"}]},
            "impactmesh": {"default": "read", "rules": [
                {"when": {"emsr_in": "impactmesh_name_only_codes"}, "exposure": "sealed",
                 "source": "synthetic: codes of sealed events"},
                {"when": {"emsr_in": "impactmesh_identity_gated_codes"}, "exposure": "open",
                 "source": "synthetic: codes of other datasets' events"}]},
            "geoid": {"default": "open", "rules": [
                {"when": {"emsr_in": "geoid_reserved"}, "exposure": "sealed", "source": "synthetic reserved"},
                {"when": {"emsr_in": "geoid_heldout_read"}, "exposure": "read", "source": "synthetic read"},
                {"when": {"emsr_in": "kuro_test_codes"}, "exposure": "sealed", "source": "synthetic TEST codes"},
                {"when": {"part": ["heldout"]}, "exposure": "sealed", "source": "fail closed"}]},
            "c2sms": {"default": "read"},
            "sen1floods11": {"default": "read", "rules": [
                {"when": {"official_split": ["test", "bolivia"]}, "exposure": "comparability",
                 "source": "synthetic official test split"}]}},
        "links": [{"events": [a.event_id, b.event_id], "source": "synthetic registered dependence"}
                  for a, b in zip(linked, test)],
    }


def write_exposure(path: Path, world: World) -> Path:
    import yaml

    from .io import atomic_write_text
    header = ("# Exposure record of a synthetic world written by obsflood.synth (not the study's record): the same\n"
              "# rule shapes as configs/exposure.yaml over synthetic activation codes. Copied into\n"
              "# manifest/exposure.yaml by the split and frozen with it.\n")
    return atomic_write_text(path, header + yaml.safe_dump(exposure_record(world), sort_keys=False, width=110))


def write_local_paths(root: Path) -> Path:
    import yaml

    from .io import atomic_write_text
    paths = {"paths": {"obsflood": {name: (root / name.split("_")[0]).as_posix()
                                    for name in ("corpus_root", "runs_root", "cache_root")}}}
    header = "# Machine paths of a synthetic corpus (obsflood.synth): no raw dataset and no weight file.\n"
    return atomic_write_text(root / "local_paths.yaml", header + yaml.safe_dump(paths, sort_keys=False))


def pilot_overrides(world: World, cfg: Mapping, holdout: Mapping[str, int] | None = None) -> dict:
    """corpus.pilot of the synthetic split: every DEV tile, except one c2sms event when there are two or more, and
    `holdout` ({dataset: events}) development events of those datasets (their caps are lowered by as many events)."""
    from .config import get
    section = dict(get(cfg, "corpus.pilot", {}) or {})
    n = {d: sum(1 for e in world.events if e.dataset == d and e.kind in ("dev", "twin")) for d in LABEL_SOURCE}
    caps = {d: max(1, n[d]) * world.tiles_per_event for d in LABEL_SOURCE}
    if n["c2sms"] >= 2:
        caps["c2sms"] = (n["c2sms"] - 1) * world.tiles_per_event
    for dataset, events in (holdout or {}).items():
        caps[dataset] = max(0, n[dataset] - int(events)) * world.tiles_per_event
    section.update({"max_tiles_per_event": world.tiles_per_event, "max_tiles": caps, "require_local_labels": True,
                    "compare_datasets": ["sen1floods11"]})
    return section


# ------------------------------------------------------------------ physics
def _rng(seed: int, *parts):
    import numpy as np
    return np.random.default_rng(salted(seed, *parts))


def _smooth(rng, shape: Sequence[int], sigma: float):
    """A smooth random field with unit standard deviation."""
    import numpy as np
    from scipy.ndimage import gaussian_filter
    out = gaussian_filter(rng.standard_normal(tuple(shape)).astype(np.float32), sigma, mode="reflect")
    std = float(out.std())
    return (out / std if std > 0 else out).astype(np.float32)


def _disk(shape: Sequence[int], cy: float, cx: float, radius: float):
    import numpy as np
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= radius * radius


def _pick(rng, mask, fallback: tuple[float, float]) -> tuple[float, float]:
    import numpy as np
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return fallback
    i = int(rng.integers(0, len(rows)))
    return float(rows[i]), float(cols[i])


def speckle(db, rng, looks: float = LOOKS):
    """Multiplicative gamma speckle (mean 1 in linear power) added to dB values."""
    import numpy as np
    gamma = rng.gamma(looks, 1.0 / looks, size=np.shape(db))
    return (np.asarray(db, np.float32) + 10.0 * np.log10(np.maximum(gamma, 1e-6))).astype(np.float32)


def to_archive_grid(db):
    """(..., H, W) dB at 10 m -> (..., ceil(H/2), ceil(W/2)) dB at 20 m: mean of the valid linear power of each 2 x 2
    block (NaN where none is valid)."""
    import numpy as np
    db = np.asarray(db, np.float32)
    h, w = db.shape[-2:]
    hh, ww = math.ceil(h / 2), math.ceil(w / 2)
    power = np.full(db.shape[:-2] + (hh * 2, ww * 2), np.nan, np.float32)
    power[..., :h, :w] = np.power(10.0, db / 10.0)
    blocks = power.reshape(db.shape[:-2] + (hh, 2, ww, 2))
    valid = np.isfinite(blocks)
    total = np.where(valid, blocks, 0.0).sum(axis=(-3, -1))
    count = valid.sum(axis=(-3, -1))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(count > 0, 10.0 * np.log10(np.maximum(total / np.maximum(count, 1), 1e-6)), np.nan)
    return out.astype(np.float32)


def stats_of(frames_db):
    """(stats (5,2,h,w) [mean, std, q10, q50, q90], depth (h,w) uint8) of archive frames, as the input chain."""
    import numpy as np
    try:
        from .inputs.s1rtc import archive_stats
        return archive_stats(frames_db)
    except ImportError:                                 # the inputs package absent: the same rule here
        frames_db = np.asarray(frames_db, np.float32)
        joint = np.isfinite(frames_db).all(axis=1)
        depth = joint.sum(axis=0)
        data = np.where(joint[:, None], frames_db, np.nan)
        data = np.where((depth == 0)[None, None], 0.0, data)
        stats = np.stack([np.nanmean(data, 0), np.nanstd(data, 0), *np.nanpercentile(data, [10, 50, 90], 0)])
        stats[:, :, depth == 0] = np.nan
        return stats.astype(np.float32), np.clip(depth, 0, 255).astype(np.uint8)


def site_grid(site: SitePlan):
    from .geo import Grid
    return Grid(f"EPSG:{site.epsg}", (RES, 0.0, site.x0, 0.0, -RES, site.y0), site.width, site.height)


def site_world(site: SitePlan, seed: int, *, placebo: bool = False) -> dict:
    """Every field of one site on its canvas (module docstring): terrain, land cover, water classes, CEMS map,
    clouds, the normal state, 12 archive frames, the post (clean and speckled) and optionally wrong-orbit frames."""
    import numpy as np

    from .inputs.geometry import geometry_mask, slope_relief
    rng = _rng(seed, "site", site.index)
    shape = (site.height, site.width)
    yy, xx = np.mgrid[0: shape[0], 0: shape[1]].astype(np.float32)
    theta = float(rng.uniform(0.0, math.pi))
    cy = shape[0] / 2.0 + float(rng.uniform(-0.08, 0.08)) * shape[0]
    cx = shape[1] / 2.0 + float(rng.uniform(-0.08, 0.08)) * shape[1]
    along = (xx - cx) * math.cos(theta) + (yy - cy) * math.sin(theta)
    across = -(xx - cx) * math.sin(theta) + (yy - cy) * math.cos(theta)
    dist = np.abs(across)
    half = float(rng.uniform(7.0, 10.0))                                # a river 140-200 m wide
    beyond = np.maximum(dist - half, 0.0)                               # distance from the bank (px)
    base = float(rng.uniform(15.0, 250.0))
    bank = base + 0.005 * along                                         # bank level along the valley
    levee = 3.0 * np.exp(-((beyond - 2.0) / 2.0) ** 2) * (_smooth(rng, shape, 8) > -0.3)   # natural levees, breached
    dem = bank + 0.04 * beyond + 0.0015 * beyond ** 2 + levee + 0.3 * _smooth(rng, shape, 3) \
        + 0.5 * _smooth(rng, shape, 12)
    channel = dist < half
    dem = np.where(channel, bank - 2.0 + 0.1 * _smooth(rng, shape, 2), dem)
    old = channel.copy()
    if site.lake:                                                       # an oxbow lake beside the channel
        side = 1.0 if rng.random() < 0.5 else -1.0
        s = float(rng.uniform(-0.25, 0.25)) * min(shape)
        ly = cy + s * math.sin(theta) + side * (half + 14.0) * math.cos(theta)
        lx = cx + s * math.cos(theta) - side * (half + 14.0) * math.sin(theta)
        lake = _disk(shape, ly, lx, float(rng.uniform(5.0, 7.5)))
        dem = np.where(lake, np.minimum(dem, bank - 1.8), dem)
        old |= lake
    ridge = np.zeros(shape, bool)
    if site.ridge:                                                      # steep forested ridge far from the river
        corners = [(PAD + 14.0, PAD + 14.0), (PAD + 14.0, shape[1] - PAD - 14.0),
                   (shape[0] - PAD - 14.0, PAD + 14.0), (shape[0] - PAD - 14.0, shape[1] - PAD - 14.0)]
        far = max(corners, key=lambda p: abs(-(p[1] - cx) * math.sin(theta) + (p[0] - cy) * math.cos(theta)))
        bump = 140.0 * np.exp(-((xx - far[1]) / 6.0) ** 2 - ((yy - far[0]) / 16.0) ** 2)
        dem = dem + bump
        ridge = bump > 5.0
    level = float(rng.uniform(1.6, 2.4))
    flood = (dem < bank + level) & ~old & ~ridge
    hand = np.clip(dem - (bank - 2.0), 0.0, None)
    if site.void:                                                       # a DEM void (no terrain value)
        vy, vx = int(rng.integers(PAD + 4, shape[0] - PAD - 4)), int(rng.integers(PAD + 4, shape[1] - PAD - 4))
        dem[vy - 1: vy + 2, vx - 1: vx + 2] = np.nan
        hand[vy - 1: vy + 2, vx - 1: vx + 2] = np.nan
    # land cover
    wc = np.where(_smooth(rng, shape, 6) > 0, 40, 30).astype(np.uint8)
    wc[_smooth(rng, shape, 5) > 1.2] = 20
    trees = _smooth(rng, shape, 5) > 0.9
    ty, tx = _pick(rng, flood & (beyond > 7) & (beyond < 18), (cy, cx))
    trees |= _disk(shape, ty, tx, 7.0)                                  # a wood inside the flood (hidden water)
    wc[trees] = 10
    by, bx = _pick(rng, flood & (beyond > 12) & ~trees, (cy, cx))
    built = _disk(shape, by, bx, 6.0) & ~trees
    wc[built] = 50
    wet = (beyond >= 3) & (beyond < 10) & (_smooth(rng, shape, 4) > -0.2) & ~trees & ~built
    wc[wet] = 90
    wc[ridge] = 10
    wc[old] = 80
    open_land = np.isin(wc, (20, 30, 40))
    wy, wx = _pick(rng, flood & open_land & (beyond > 4), (cy, cx))
    wind = _disk(shape, wy, wx, 6.0)
    f_canopy, f_built, f_wet = flood & (wc == 10), flood & (wc == 50), flood & (wc == 90)
    f_wind = flood & wind & open_land
    f_open = flood & ~(f_canopy | f_built | f_wet | f_wind)
    # the CEMS map: observed flood (part of the hidden flood mapped from other sources), hydrography, AOI
    seen = _smooth(rng, shape, 6) > 0
    cems_flood = f_open | f_wind | f_wet | (f_canopy & seen) | (f_built & ~seen)
    cems = np.full(shape, 3, np.uint8)
    cems[old] = 2
    cems[cems_flood] = 1
    if site.aoi_cut:
        cems[across > np.quantile(across, 0.85)] = 0
    cloud = _smooth(rng, shape, 5) > 1.4
    # backscatter
    normal = np.zeros((2,) + shape, np.float32)
    for cls, (vv, vh) in NORMAL_DB.items():
        mask = wc == cls
        normal[0][mask], normal[1][mask] = vv, vh
    water_like = np.isin(wc, (80,))
    normal += (_smooth(rng, shape, 1.5) * np.where(water_like, 0.4, 1.0))[None]
    scale = np.where(old, 0.35, 1.0).astype(np.float32)
    pol = np.array([1.0, 0.8], np.float32)[:, None, None]

    def acquisition(base_state):
        dev = 1.5 * _smooth(rng, shape, 4) * scale + float(rng.normal(0.0, 0.4))
        return base_state + dev[None] * pol

    frames = np.empty((FRAMES, 2) + shape, np.float32)
    for k in range(FRAMES):
        frame = acquisition(normal)
        if rng.random() < 0.35:                                         # seasonal inundation of the wetland
            inundated = (wc == 90) & (_smooth(rng, shape, 4) > -0.3)
            for p in range(2):
                frame[p][inundated] = WET_WATER_DB[p] + rng.normal(0.0, 0.6, int(inundated.sum()))
        frames[k] = speckle(frame, rng)
    post_clean = acquisition(normal)
    for mask, values, sd in ((f_open, OPEN_WATER_DB, 0.6), (f_wind, WIND_WATER_DB, 0.8), (f_wet, WET_WATER_DB, 0.6)):
        for p in range(2):
            post_clean[p][mask] = values[p] + rng.normal(0.0, sd, int(mask.sum()))
    for cls, mask in ((10, f_canopy), (50, f_built)):
        for p in range(2):
            post_clean[p][mask] = post_clean[p][mask] + DOUBLE_BOUNCE_DB[cls][p]
    post = speckle(post_clean, rng)
    out = {"shape": shape, "dem": dem.astype(np.float32), "hand": hand.astype(np.float32), "worldcover": wc,
           "old": old, "flood": flood, "f_open": f_open, "f_wind": f_wind, "f_wet": f_wet, "f_canopy": f_canopy,
           "f_built": f_built, "cems": cems, "cloud": cloud, "frames": frames, "post_clean": post_clean,
           "post": post, "level": level, "ridge": ridge}
    grid = site_grid(site)
    out["slope"], out["relief"] = slope_relief(out["dem"], grid)
    out["geom"], out["geom_info"] = geometry_mask(out["dem"], grid, site.orbit_state)
    if placebo:                                                         # another relative orbit, same span
        prng = _rng(seed, "placebo", site.index)
        wrong = normal.copy()
        for cls, (dvv, dvh) in WRONG_ORBIT_DB.items():
            mask = wc == cls
            wrong[0][mask] += dvv
            wrong[1][mask] += dvh
        wrong += (_smooth(prng, shape, 1.5) * np.where(water_like, 0.4, 1.0))[None]
        other = np.empty_like(frames)
        for k in range(FRAMES):
            dev = 1.5 * _smooth(prng, shape, 4) * scale + float(prng.normal(0.0, 0.4))
            other[k] = speckle(wrong + dev[None] * pol, prng)
        out["placebo_frames"] = other
    return out


# ------------------------------------------------------------------ one tile's layers
@dataclass
class TileFlags:
    short_archive: bool = False
    swath_edge: bool = False
    native_nodata: bool = False
    frame_gap: bool = False
    placebo: bool = False

    def names(self) -> list[str]:
        return [k for k, v in self.__dict__.items() if v]


def tile_flags(tiles: Sequence[str], seed: int) -> dict[str, TileFlags]:
    """Deterministic per-tile imperfections over the written tiles (sorted): short archives (every 11th), swath
    edges (every 7th), native nodata corners (every 6th), archive frame gaps (every 5th), wrong-orbit archives (a
    salted half)."""
    out = {}
    for i, tile in enumerate(sorted(tiles)):
        out[tile] = TileFlags(short_archive=i % 11 == 5, swath_edge=i % 7 == 3, native_nodata=i % 6 == 1,
                              frame_gap=i % 5 == 2, placebo=salted(seed, "placebo", tile) % 2 == 0)
    return out


def _window(t: TilePlan, size: int):
    return slice(t.row0, t.row0 + size), slice(t.col0, t.col0 + size)


def _pass_time(t: TilePlan, site: SitePlan) -> str:
    clock = "17:42:10" if site.orbit_state == "ascending" else "05:31:44"
    return f"{t.event.pass_date}T{clock}Z"


def _archive(frames10, days: Sequence[int], flags_gap: bool, rng):
    """Quantised archive (K,2,h,w), days (K,), stats (5,2,h,w), depth (h,w) from 10 m frames (K,2,H,W)."""
    import numpy as np

    from .labels.observability import boxcar_db
    from .store import quantise_db
    frames10 = np.array(frames10, np.float32, copy=True)
    if flags_gap and frames10.shape[0] > 3:                             # a frame missing a strip (partial pass)
        width = frames10.shape[-1]
        c0 = int(rng.integers(0, max(1, width - width // 4)))
        frames10[2, :, :, c0: c0 + width // 4] = np.nan
    coarse = boxcar_db(to_archive_grid(frames10), ARCHIVE_SMOOTH_PX)
    stats, depth = stats_of(coarse)
    return quantise_db(coarse), np.asarray(days, np.int16), stats.astype(np.float16), depth


def tile_layers(world: World, t: TilePlan, fields: Mapping, flags: TileFlags) -> dict[str, tuple[dict, dict]]:
    """{layer: (arrays, meta)} of one DEV/COMPARE tile: native, unified, (placebo), terrain, landcover, cems (with an
    EMSR code). Labels and derived are written separately (guard; derive_tile)."""
    import numpy as np

    from .labels.observability import boxcar_db
    from .labels.cems import CEMS_NAMES
    from .labels.typed_reference import reference_identity
    from .io import now_iso
    size = world.size
    site = world.sites[t.event.site]
    rng = _rng(world.seed, "tile", t.tile)
    win = _window(t, size)
    grid = t.grid.to_dict()
    dataset = t.event.dataset
    pass_time = _pass_time(t, site)
    out: dict[str, tuple[dict, dict]] = {}
    # ---- native: the dataset's own SAR (other processing: own speckle, a calibration offset)
    native_valid = np.ones((size, size), bool)
    if flags.native_nodata:
        native_valid[: size // 8, -size // 8:] = False
    offset = NATIVE_OFFSET_DB[dataset]
    nat_post = speckle(fields["post_clean"][(slice(None),) + win] + offset, rng)
    nat_post[:, ~native_valid] = np.nan
    n_pre = NATIVE_PRE[dataset]
    nat_pre = np.stack([fields["frames"][FRAMES - n_pre + j][(slice(None),) + win] + offset
                        + rng.normal(0.0, 0.3, (2, size, size)) for j in range(n_pre)]) if n_pre else \
        np.zeros((0, 2, size, size), np.float32)
    post_day = datetime.date.fromisoformat(t.event.post_date)
    out["native"] = ({"post": nat_post.astype(np.float16), "pre": nat_pre.astype(np.float16),
                      "valid": native_valid.astype(np.uint8)},
                     {"grid": grid, "native_grid": grid, "dataset": dataset, "synthetic": True,
                      "dates": {"post": t.event.post_date, "pre": [_day(post_day, -12 * (n_pre - j))
                                                                   for j in range(n_pre)]},
                      "files": [], "checks": {"grid_offset_px": 0.0}, "built": now_iso()})
    # ---- unified: the Sentinel-1 RTC chain (post pass, latest archive frame as pre, archive at 20 m)
    post_valid = np.ones((size, size), bool)
    if flags.swath_edge:
        post_valid[:, -4:] = False
    post = fields["post"][(slice(None),) + win].copy()
    post[:, ~post_valid] = np.nan
    k_frames = SHORT_FRAMES if flags.short_archive else FRAMES
    days = [ARCHIVE_GAP_DAYS + world.archive_step_days * (k_frames - 1 - k) for k in range(k_frames)]
    frames10 = fields["frames"][FRAMES - k_frames:][(slice(None), slice(None)) + win]
    archive, archive_days, stats, depth = _archive(frames10, days, flags.frame_gap, rng)
    pass_day = datetime.date.fromisoformat(t.event.pass_date)
    archive_dates = [_day(pass_day, -d) for d in days]
    post_pass = {"id": f"S1A_{site.orbit_state[:3].upper()}_{site.relative_orbit}_{t.event.pass_date}",
                 "datetime": pass_time, "date": t.event.pass_date, "platform": "sentinel-1a",
                 "relative_orbit": site.relative_orbit, "orbit_state": site.orbit_state, "items": [], "coverage": 1.0}
    flags_meta = ["shallow_archive"] if k_frames < FRAMES else []
    out["unified"] = (
        {"post": post.astype(np.float16), "post_valid": post_valid.astype(np.uint8),
         "post_smooth": boxcar_db(post, POST_SMOOTH_PX).astype(np.float16),
         "pre": fields["frames"][FRAMES - 1][(slice(None),) + win].astype(np.float16),
         "archive": archive, "archive_days": archive_days, "stats": stats, "stats_depth": depth},
        {"grid": grid, "chain": "unified", "synthetic": True, "collection": "sentinel-1-rtc",
         "units": "dB = 10 log10(gamma0 RTC linear power)", "post_res_m": RES, "post_date": t.event.post_date,
         "post_date_source": "flood_date" if dataset == "kurosiwo" else "dataset",
         "post_date_approximate": dataset == "kurosiwo",
         "post_match": "first_after" if dataset == "kurosiwo" else "exact",
         "post_offset_days": (pass_day - post_day).days, "post_pass": post_pass, "pre_pass": None,
         "orbit": {"relative_orbit": site.relative_orbit, "orbit_state": site.orbit_state,
                   "platform": "sentinel-1a"},
         "relative_orbit": site.relative_orbit, "orbit_state": site.orbit_state,
         "pass_direction": site.orbit_state, "same_orbit": True,
         "post_valid_fraction": float(post_valid.mean()),
         "smoothing": {"post_smooth_px": POST_SMOOTH_PX, "archive_smooth_px": ARCHIVE_SMOOTH_PX,
                       "domain": "linear power (boxcar of valid neighbours) before dB",
                       "post": "unsmoothed; post_smooth holds the smoothed post"},
         "flags": flags_meta, "archive_available": k_frames,
         "archive_depth": k_frames, "archive_stored": k_frames, "archive_dates": archive_dates,
         "stats_dates": archive_dates, "archive_res_m": ARCHIVE_RES,
         "stats_names": ["mean", "std", "q10", "q50", "q90"],
         "depth_median": float(np.median(depth)), "quantisation": {"db_range": [-30.0, 5.0], "nodata": 255},
         "built": now_iso()})
    # ---- placebo: the archive of another relative orbit over the same span
    if flags.placebo and "placebo_frames" in fields:
        other = fields["placebo_frames"][FRAMES - k_frames:][(slice(None), slice(None)) + win]
        p_archive, p_days, p_stats, p_depth = _archive(other, [d + 3 for d in days], False, rng)
        wrong = site.relative_orbit + 73
        out["placebo"] = ({"archive": p_archive, "archive_days": p_days, "stats": p_stats, "stats_depth": p_depth},
                          {"grid": grid, "placebo": "wrong_orbit", "synthetic": True, "relative_orbit": wrong,
                           "orbit_state": "descending" if site.orbit_state == "ascending" else "ascending",
                           "post_pass": post_pass, "post_relative_orbit": site.relative_orbit,
                           "post_orbit_state": site.orbit_state, "collection": "sentinel-1-rtc",
                           "smoothing": {"archive_smooth_px": ARCHIVE_SMOOTH_PX}, "archive_res_m": ARCHIVE_RES,
                           "archive_depth": k_frames, "archive_stored": k_frames,
                           "archive_dates": [_day(pass_day, -(d + 3)) for d in days], "built": now_iso()})
    # ---- terrain and land cover
    dem = fields["dem"][win]
    out["terrain"] = ({"dem": dem.astype(np.float32), "slope": fields["slope"][win].astype(np.float16),
                       "relief": fields["relief"][win].astype(np.float16),
                       "hand": fields["hand"][win].astype(np.float16), "geom": fields["geom"][win].astype(np.uint8)},
                      {"grid": grid, "synthetic": True, "sources": {"dem": "synthetic valley", "hand": "synthetic"},
                       "known_fraction": {"dem": float(np.isfinite(dem).mean())},
                       "geometry": fields["geom_info"], "orbit_state": site.orbit_state, "built": now_iso()})
    out["landcover"] = ({"worldcover": fields["worldcover"][win].astype(np.uint8)},
                        {"grid": grid, "synthetic": True, "source": "synthetic WorldCover classes",
                         "built": now_iso()})
    # ---- cems: the activation's product rasterised on the tile (tiles with an EMSR code)
    if t.event.emsr:
        cems = fields["cems"][win].astype(np.uint8)
        sensor, name, delta = site.source
        out["cems"] = ({"cems": cems},
                       {"reference_identity": reference_identity(), "grid": grid, "emsr": t.event.emsr, "codes": CEMS_NAMES, "synthetic": True,
                        "products": [{"product": _product(t), "version": "1", "package": "synthetic",
                                      "product_px": int((cems > 0).sum()), "aoi_px": int((cems > 0).sum()),
                                      "flood_px": int((cems == 1).sum()), "hydro_px": int((cems == 2).sum()),
                                      "overlap_flood_hydro_px": 0, "has_aoi": True, "flood_classes": ["flood"]}],
                        "sensors": [sensor], "dates": [_image_time(pass_time, delta)], "delta_days": [delta],
                        "post": {"value": pass_time, "precision": "seconds"},
                        "rule": "pixel centre; 1 flood > 2 reference water > 3 AOI > 0 outside", "built": now_iso()})
    return out


def _product(t: TilePlan) -> str:
    return f"{t.event.emsr}_AOI01_DEL_PRODUCT"


def _image_time(pass_time: str, delta_days: float) -> str:
    stamp = datetime.datetime.strptime(pass_time, "%Y-%m-%dT%H:%M:%SZ") + datetime.timedelta(days=delta_days)
    return stamp.strftime("%Y-%m-%dT%H:%M:%SZ")


def tile_labels(t: TilePlan, fields: Mapping, size: int, native_valid, seed: int) -> tuple[dict, dict]:
    """(arrays, meta) of the labels layer of one tile by its dataset's protocol (module docstring)."""
    import numpy as np
    from scipy.ndimage import binary_erosion

    from .labels.interface import three_class
    win = _window(t, size)
    f = {k: np.asarray(fields[k][win]) for k in ("old", "flood", "f_open", "f_wind", "f_wet", "f_canopy", "f_built",
                                                    "cems", "cloud")}
    dataset = t.event.dataset
    invalid = ~np.asarray(native_valid, bool)
    alt = None
    if dataset == "kurosiwo":                       # SAR expert: what the SAR shows, a jittered flood edge
        flood = f["f_open"] | f["f_wet"] | f["f_wind"]
        edge = flood & ~binary_erosion(flood)
        flood = flood & ~(edge & (_rng(seed, "jitter", t.tile).random(flood.shape) < 0.3))
        label = three_class(f["old"] | flood, flood, invalid)
    elif dataset == "impactmesh":                   # the CEMS map (rasterised anew: a few edge pixels differ)
        flood = f["cems"] == 1
        edge = flood & ~binary_erosion(flood)
        flood = flood & ~(edge & (_rng(seed, "raster", t.tile).random(flood.shape) < 0.25))
        label = three_class(flood | (f["cems"] == 2), flood, (f["cems"] == 0) | invalid)
    elif dataset == "geoid":                        # optical: flood except under canopy; clouds unknown
        flood = f["f_open"] | f["f_wind"] | f["f_wet"] | f["f_built"]
        label = three_class(f["old"] | flood, flood, f["cloud"] | invalid)
    elif dataset == "c2sms":                        # S1 side: dark water; S2 side: water except under canopy
        label = three_class(f["old"] | f["f_open"] | f["f_wet"], None, invalid)
        alt = three_class(f["old"] | (f["flood"] & ~f["f_canopy"]), None, f["cloud"])
    else:                                           # hand labels on the SAR
        water = f["old"] | f["f_open"] | f["f_wet"] | f["f_wind"]
        label = three_class(water, None, invalid | np.roll(f["cloud"], 7, axis=1))
    arrays = {"label": label.astype(np.uint8)}
    if alt is not None:
        arrays["label_alt"] = alt.astype(np.uint8)
    counts = {str(int(k)): int(n) for k, n in zip(*np.unique(label, return_counts=True))}
    return arrays, {"asserts": ASSERTS[dataset], "label_source": LABEL_SOURCE[dataset], "synthetic": True,
                    "counts": counts}


def provenance_row(t: TilePlan, world: World, cems, settings: Mapping) -> dict:
    """The tables/provenance.csv row of a tile with a cems layer (labels.cems.PROVENANCE_COLUMNS)."""
    import numpy as np

    from .labels.cems import delta_days, provenance_class
    site = world.sites[t.event.site]
    sensor, name, delta = site.source
    post = {"value": _pass_time(t, site), "precision": "seconds"}
    image = {"value": _image_time(post["value"], delta), "precision": "seconds"}
    gap = delta_days(image, post)
    return {"tile_id": t.tile, "emsr": t.event.emsr, "product": _product(t), "version": "1", "sensor_class": sensor,
            "sensor_name": name, "image_time": image["value"], "precision": image["precision"],
            "post_time": post["value"], "post_precision": post["precision"],
            "delta_days": None if gap is None else round(gap, 4),
            "class": provenance_class(gap, settings["max_delta_days"], settings["near_days"]),
            "basis": "synthetic product", "flood_px": int((np.asarray(cems) == 1).sum()),
            "product_px": int((np.asarray(cems) > 0).sum())}


def study_folds(cfg: Mapping) -> list[int]:
    """The folds the config's study trains on: study.screen_folds (round-2 configs) and study.folds
    (configs/smoke.yaml: f0 and f1), else corpus.split.pilot_folds."""
    from .config import get
    from .corpus.split import pilot_folds
    folds = {int(f) for key in ("study.screen_folds", "study.folds") for f in (get(cfg, key, []) or [])}
    return sorted(folds) or pilot_folds(cfg)


def fold_salt(rows: Sequence[Mapping], cfg: Mapping, links: Iterable[tuple[str, str]], *,
              tries: int = 48) -> tuple[str, int]:
    """(salt, score): the corpus.folds.salt whose split serves the study's folds (study_folds) best in a world this
    small. Each candidate (the configured salt, then '<salt>-1', '<salt>-2', ...) is scored with the real split
    functions (clusters, roles, greedy folds, CAL) over those folds: per fold +1 per main dataset among its test
    tiles and among its training tiles, +2 when CAL is not empty, +1 when CAL holds a DON dataset. The first best
    candidate wins; the split itself is then made by corpus.split.run_split with that salt."""
    from .corpus.clusters import cluster_rows
    from .corpus.split import assign_folds, assign_roles, dev_composition, fold_params, make_part
    from .schema import MAIN_DATASETS
    params = fold_params(cfg)
    clusters = cluster_rows(rows, cfg, links)
    roles, _ = assign_roles(rows, clusters)
    comp = dev_composition(rows, roles, clusters)
    folds = [f for f in study_folds(cfg) if 0 <= f < params["k"]]
    main = [d for d in MAIN_DATASETS if any(e["datasets"].get(d) for e in comp.values())]
    don = set(main)
    best: tuple[int, str] | None = None
    ceiling = len(folds) * (2 * len(main) + 3)
    for i in range(max(1, int(tries))):
        salt = params["salt"] if i == 0 else f"{params['salt']}-{i}"
        if len(comp) < params["k"]:
            return salt, 0
        fold_of = assign_folds(comp, params["k"], salt, params["strata"])
        score = 0
        for f in folds:
            part = make_part([c for c, g in fold_of.items() if g == f], comp, comp, {**params, "salt": salt},
                             f"fold{f}")
            held = {name: {d for c in part[name] for d in comp[c]["datasets"]} for name in ("test", "cal", "train")}
            score += sum(d in held["test"] for d in main) + sum(d in held["train"] for d in main)
            score += (2 if part["cal"] else 0) + (1 if held["cal"] & don else 0)
        if best is None or score > best[0]:
            best = (score, salt)
        if score >= ceiling:
            break
    return best[1], best[0]


def holdout_check(world: World, rows: Sequence[Mapping], cfg: Mapping, links: Iterable[tuple[str, str]],
                  holdout: Mapping[str, int]) -> tuple[set[str], str]:
    """(held-out tiles, '' or why the split's pilot scope does not hold `holdout` out as new events): per dataset
    exactly that many development events outside the pilot, each a plain development event (not a twin) whose
    dependence cluster holds no pilot tile. Uses the real cluster, role and pilot functions."""
    from .corpus.clusters import cluster_rows
    from .corpus.split import assign_roles, pilot_scope
    links = list(links)
    clusters = cluster_rows(rows, cfg, links)
    roles, _ = assign_roles(rows, clusters)
    pilot, _ = pilot_scope(rows, roles, cfg)
    kind = {e.event_id: e.kind for e in world.events}
    pilot_clusters = {clusters.of[t] for t in pilot}
    held: set[str] = set()
    for dataset, events in sorted(holdout.items()):
        dev = {}
        for row in rows:
            if row["dataset"] == dataset and roles[row["tile_id"]] == "DEV":
                dev.setdefault(row["event_id"], []).append(row["tile_id"])
        out = {e: tiles for e, tiles in dev.items() if not set(tiles) & pilot}
        if len(out) != int(events):
            return set(), f"{dataset}: {len(out)} development event(s) outside the pilot, {events} wanted"
        for event, tiles in out.items():
            if kind.get(event) != "dev":
                return set(), f"{dataset}: a held-out event is a {kind.get(event)} event"
            if {clusters.of[t] for t in tiles} & pilot_clusters:
                return set(), f"{dataset}: a held-out event shares its cluster with pilot tiles"
            held.update(tiles)
    return held, ""


def pilot_salt(world: World, rows: Sequence[Mapping], cfg: Mapping, links: Iterable[tuple[str, str]],
               holdout: Mapping[str, int], *, tries: int = 48) -> tuple[str, set[str]]:
    """(corpus.pilot.salt, held-out tiles): the first salt (the configured one, then '<salt>-1', '<salt>-2', ...)
    whose pilot scope holds `holdout` out as new events (holdout_check). ConfigError when none of `tries` does."""
    from .config import ConfigError, deep_merge, get
    base = str(get(cfg, "corpus.pilot.salt", "obsflood-pilot") or "obsflood-pilot")
    links = list(links)
    why = ""
    for i in range(max(1, int(tries))):
        salt = base if i == 0 else f"{base}-{i}"
        held, why = holdout_check(world, rows, deep_merge(cfg, {"corpus": {"pilot": {"salt": salt}}}), links,
                                  holdout)
        if not why:
            return salt, held
    raise ConfigError(f"synth: no pilot salt of {tries} holds out {dict(holdout)} as new events ({why})")


# ------------------------------------------------------------------ the corpus
def _prepare_root(root: Path, force: bool) -> None:
    from .config import ConfigError
    corpus = root / "corpus"
    if corpus.exists() and any(corpus.iterdir()):
        if not force:
            raise ConfigError(f"{corpus} exists and is not empty; choose another --out or pass --force")
        if not (corpus / MARKER).is_file():
            raise ConfigError(f"{corpus} holds no {MARKER}: not a synthetic corpus, refusing to replace it")
        for name in ("corpus", "runs", "cache"):
            shutil.rmtree(root / name, ignore_errors=True)


def make_synthetic_corpus(root: str | Path, *, events: int = 10, tiles_per_event: int = 4, size: int = 64,
                          seed: int = 0, config: str | Path = DEFAULT_CONFIG, overrides: Sequence[str] = (),
                          force: bool = False, holdout: Mapping[str, int] | None = None,
                          holdout_labels: bool = False, archive_step_days: int = ARCHIVE_STEP_DAYS) -> dict:
    """Write a complete synthetic corpus under `root` (module docstring) and return a summary: root, corpus_root,
    local_paths, exposure, config, freeze_id, roles {role: tiles}, tiles, events, layers {layer: tiles}, twins,
    provenance, special {kind: event id}, flags {name: tiles}, seconds. The split uses `config` (default
    configs/smoke.yaml) with `overrides`, the synthetic exposure record and the synthetic pilot scope.

    holdout ({dataset: events}, default none): that many plain development events of each dataset stay out of the
    pilot (the pilot caps are lowered and corpus.pilot.salt is the first salt, pilot_salt, whose pilot leaves out
    only plain development events in clusters without a pilot tile): the new events of a measurement-seal world.
    Their tiles get the label-free layers only (native, unified, placebo, terrain, landcover, derived: no labels, no
    cems layer, no provenance row); the summary lists them ('holdout_tiles'). holdout_labels: their labels layer too
    (what 'corpus build --scope dev' writes before the seal's scope record; still no cems layer or provenance row).
    archive_step_days: plan_world."""
    from collections import Counter

    from .config import deep_merge, load_config
    from .console import banner, log_table, progress, stage
    from .corpus.exposure import ExposureRules
    from .corpus.ingest import ingest_path, merge_manifest, validate_row
    from .corpus.split import run_freeze, run_split
    from .freeze import load_freeze
    from .io import append_jsonl, now_iso, write_csv, write_json
    from .labels.cems import PROVENANCE_COLUMNS, cems_settings
    from .labels.twins import TWIN_COLUMNS, build_twins
    from .runtime import Context
    from .schema import MANIFEST_COLUMNS
    from .store import LabelGuard, TileStore

    log = _log()
    started = time.monotonic()
    root = Path(root).expanduser().resolve()
    world = plan_world(events, tiles_per_event, size, seed, archive_step_days=archive_step_days)
    holdout = {str(d): int(n) for d, n in (holdout or {}).items() if int(n) > 0}
    unknown = sorted(set(holdout) - set(LABEL_SOURCE))
    if unknown:
        from .config import ConfigError
        raise ConfigError(f"synth: holdout names unknown datasets {unknown}")
    corpus = root / "corpus"
    banner("synth: a synthetic corpus (manifest, real split and freeze, every store layer of DEV/COMPARE tiles)", {
        "root": root, "world": f"{len(world.sites)} sites, {len(world.events)} events, {len(world.tiles)} tiles of "
                                f"{size} x {size} px at 10 m, seed {seed}",
        "config": f"{config}" + (f" + {list(overrides)}" if overrides else ""),
        "outputs": f"{corpus} (manifest, frozen, tiles, tables), {root / 'local_paths.yaml'}, "
                   f"{root / 'exposure.yaml'}"}, log)
    cfg = load_config(config, list(overrides))
    _prepare_root(root, force)
    params = {"events": int(events), "tiles_per_event": int(tiles_per_event), "size": int(size), "seed": int(seed)}
    if holdout:
        params["holdout"] = dict(sorted(holdout.items()))
    if int(archive_step_days) != ARCHIVE_STEP_DAYS:
        params["archive_step_days"] = int(archive_step_days)
    write_json(corpus / MARKER, {"status": "building", "params": params, "started": now_iso()})
    local_file = write_local_paths(root)
    exposure_file = write_exposure(root / "exposure.yaml", world)
    cfg = deep_merge(cfg, {"corpus": {"exposure": str(exposure_file), "geoid_main": False,
                                      "pilot": pilot_overrides(world, cfg, holdout)}})
    ctx = Context(cfg=cfg, local_path=str(local_file))

    with stage("manifest", log) as note:
        rules = ExposureRules.load(exposure_file, ctx.local, geoid_main=False)
        rows = manifest_rows(world)
        for row in rows:
            row["exposure"] = rules.of(row)
            problems = validate_row(row, row["dataset"])[0]
            if problems:
                raise ValueError(f"synth: invalid manifest row {row['tile_id']}: {problems}")
        datasets = sorted({r["dataset"] for r in rows})
        for dataset in datasets:
            write_csv(ingest_path(corpus, dataset), [r for r in rows if r["dataset"] == dataset], MANIFEST_COLUMNS)
        merge_manifest(corpus, datasets)
        note["summary"] = f"{len(rows)} rows; exposure " + ", ".join(
            f"{k} {n}" for k, n in sorted(Counter(r["exposure"] for r in rows).items()))
    with stage("fold salt for a small world", log) as note:
        salt, score = fold_salt(rows, cfg, rules.links)
        cfg["corpus"].setdefault("folds", {})["salt"] = salt
        note["summary"] = f"corpus.folds.salt {salt} (score {score})"
    held: set[str] = set()
    if holdout:
        with stage("pilot salt holding out new events", log) as note:
            psalt, held = pilot_salt(world, rows, cfg, rules.links, holdout)
            cfg["corpus"]["pilot"]["salt"] = psalt
            note["summary"] = f"corpus.pilot.salt {psalt}; {len(held)} tile(s) of new events (label-free layers)"
    run_split(ctx)
    freeze_id = run_freeze(ctx)
    freeze = load_freeze(corpus, freeze_id)
    guard = LabelGuard.from_freeze(corpus, freeze)
    store = TileStore(corpus, guard=guard)
    plans = world.by_tile()
    written = sorted(t for t in plans if freeze.roles.get(t) in ("DEV", "COMPARE", "XSENSOR"))
    flags = tile_flags(written, seed)
    layers: Counter = Counter()
    provenance: list[dict] = []
    settings = cems_settings(cfg)
    by_site: dict[int, list[str]] = {}
    for tile in written:
        by_site.setdefault(plans[tile].event.site, []).append(tile)
    errors_file = corpus / "build" / "synth_errors.jsonl"
    failed: list[str] = []

    def fail(tile: str, exc: Exception) -> None:
        failed.append(tile)
        append_jsonl(errors_file, {"time": now_iso(), "tile": tile, "error": f"{type(exc).__name__}: {exc}"[:2000],
                                   "trace": "".join(traceback.format_exception(exc))[-3000:]})
        if len(failed) <= 20:
            log.warning(f"{tile}: {type(exc).__name__}: {exc}")

    with stage(f"store layers of {len(written)} DEV/COMPARE tiles", log) as note:
        bar = progress(total=len(written), desc="synth tiles", unit="tile")
        try:
            for index in sorted(by_site):
                tiles = by_site[index]
                try:
                    fields = site_world(world.sites[index], seed, placebo=any(flags[t].placebo for t in tiles))
                except Exception as exc:  # noqa: BLE001 - a site's failure is recorded for each of its tiles
                    for tile in tiles:
                        fail(tile, exc)
                        bar.update(1)
                    continue
                for tile in tiles:
                    try:
                        provenance += write_tile(store, world, plans[tile], fields, flags[tile], cfg, settings, layers,
                                                 label_free=tile in held, labels=holdout_labels or tile not in held,
                                                 protected=guard.is_measure_sealed(tile))
                    except Exception as exc:  # noqa: BLE001 - one tile failing never stops the job
                        fail(tile, exc)
                    bar.update(1)
                del fields
        finally:
            bar.close()
        note["summary"] = ", ".join(f"{k} {n}" for k, n in sorted(layers.items())) + f"; {len(failed)} failed"
    with stage("tables: twins and provenance", log) as note:
        twins = build_twins(freeze, store, scope="dev", cfg=cfg)
        write_csv(corpus / "tables" / "twins.csv", twins, TWIN_COLUMNS)
        write_csv(corpus / "tables" / "provenance.csv", provenance, PROVENANCE_COLUMNS)
        note["summary"] = f"{len(twins)} twin pairs, {len(provenance)} provenance rows"
    roles = Counter(freeze.roles.values())
    flag_counts = Counter(name for tile in written for name in flags[tile].names())
    summary = {"root": str(root), "corpus_root": str(corpus), "local_paths": str(local_file),
               "exposure": str(exposure_file), "config": str(config), "overrides": list(overrides),
               "freeze_id": freeze_id, "roles": dict(sorted(roles.items())), "tiles": len(world.tiles),
               "events": len(world.events), "sites": len(world.sites), "written": len(written),
               "layers": dict(sorted(layers.items())), "twins": len(twins), "provenance": len(provenance),
               "special": world.special(), "flags": dict(sorted(flag_counts.items())),
               "params": params,
               "pilot_tiles": len(freeze.pilot), "splits": freeze.splits(), "fold_salt": salt,
               "failed": len(failed), "errors": str(errors_file) if failed else "",
               "holdout_tiles": sorted(held), "seconds": round(time.monotonic() - started, 2)}
    record = {"status": "complete" if not failed else "incomplete", **summary}
    record["world"] = [{"event": e.event_id, "dataset": e.dataset, "kind": e.kind, "emsr": e.emsr,
                        "official_split": e.official_split, "part": e.part, "site": e.site,
                        "post_date": e.post_date, "pass_date": e.pass_date, "tiles": [t.tile for t in e.tiles]}
                       for e in world.events]
    record["sites"] = [{"site": s.index, "lon": s.lon, "lat": s.lat, "epsg": s.epsg, "orbit_state": s.orbit_state,
                        "ridge": s.ridge, "lake": s.lake, "void": s.void, "aoi_cut": s.aoi_cut,
                        "product_sensor": s.source[0]} for s in world.sites]
    record["tile_flags"] = {t: flags[t].names() for t in written if flags[t].names()}
    write_json(corpus / MARKER, record)
    log_table("synthetic corpus: roles (tiles)", [{"role": r, "tiles": n} for r, n in sorted(roles.items())],
              logger=log)
    log_table("synthetic corpus: layers written", [{"layer": k, "tiles": n} for k, n in sorted(layers.items())]
              + [{"layer": "tables/twins.csv", "tiles": len(twins)},
                 {"layer": "tables/provenance.csv", "tiles": len(provenance)}], logger=log)
    log.info(f"synthetic corpus ready in {summary['seconds']} s: freeze {freeze_id} under {corpus}; machine paths "
             f"{local_file}" + (f"; {len(failed)} tile(s) failed, see {errors_file}" if failed else ""))
    return summary


def s1_fingerprints(cfg: Mapping) -> dict[str, str]:
    """{'unified': fp, 'placebo': fp}: the inputs.s1 settings fingerprints (inputs.s1rtc.S1Settings) the real fetch
    stores as meta['settings_fp'], so the synthetic S1 layers are current under the corpus config (preflight and
    'inputs fetch' call a layer without it stale and would rebuild it); {} when the config holds no valid inputs.s1."""
    from .inputs.s1rtc import S1Settings
    try:
        settings = S1Settings.from_config(cfg)
        return {kind: settings.fingerprint(kind) for kind in ("unified", "placebo")}
    except Exception:  # noqa: BLE001 - a config without valid S1 settings: layers without the stamp (stale)
        return {}


def write_tile(store, world: World, plan: TilePlan, fields: Mapping, flags: TileFlags, cfg: Mapping,
               settings: Mapping, layers, *, label_free: bool = False, labels: bool | None = None,
               protected: bool = False) -> list[dict]:
    """Every layer of one DEV/COMPARE tile (labels through the store's guard, derived by
    labels.observability.derive_tile); returns its provenance rows and counts the layers in `layers`. label_free: the
    label-free layers only (no cems layer, no provenance row and, unless `labels`, no labels: a new event of a
    holdout). protected: a tile the measurement seal protects (a computed confirmation candidate): its labels are
    written as a raw label file (obsflood.measure.rawlabels, the synthetic layout: what a real corpus holds of the
    new events before the registered read decodes them) and it gets no cems layer."""
    from .labels.observability import derive_tile
    tile = plan.tile
    products = tile_layers(world, plan, fields, flags)
    if label_free or protected:
        products.pop("cems", None)
    stamps = s1_fingerprints(cfg)
    for layer in ("native", "unified", "placebo", "terrain", "landcover", "cems"):
        if layer in products:
            arrays, meta = products[layer]
            if layer in stamps:
                meta = dict(meta, settings_fp=stamps[layer])
            store.write(tile, layer, arrays, meta, purpose="synth")
            layers[layer] += 1
    if (not label_free) if labels is None else labels:
        arrays, meta = tile_labels(plan, fields, world.size, products["native"][0]["valid"], world.seed)
        if protected:
            from .measure.rawlabels import write_synthetic
            write_synthetic(store.root, tile, arrays, meta)
            layers["raw_labels"] += 1
        else:
            store.write(tile, "labels", arrays, meta, purpose="synth")
            layers["labels"] += 1
    derive_tile(store, tile, cfg)
    layers["derived"] += 1
    if "cems" not in products:
        return []
    return [provenance_row(plan, world, products["cems"][0]["cems"], settings)]


def next_commands(summary: Mapping, config: str = DEFAULT_CONFIG) -> list[str]:
    base = f"python -m obsflood --local-paths {summary['local_paths']} --config {config}"
    return [f"{base} corpus verify",
            f"{base} qa run --scope pilot",
            f"{base} chips corpus --name synth_dev --scope pilot",
            f"{base} pilot run --synthetic --profile quick --dry-run"]


# ------------------------------------------------------------------ the 'synth' command
def add_parser(sub, name: str, help_text: str) -> None:
    p = sub.add_parser(name, help=help_text, description=(
        "Write a small synthetic corpus (manifest of five datasets with sealed, quarantined and comparability "
        "events; the real split and freeze; every store layer of the DEV/COMPARE tiles; twins and provenance "
        "tables) and its machine paths file DIR/local_paths.yaml. The split uses configs/smoke.yaml unless "
        "--config names another file."))
    p.add_argument("--out", required=True, metavar="DIR", help="output folder (corpus/, local_paths.yaml, ...)")
    p.add_argument("--events", type=int, default=10, help="development events (default 10)")
    p.add_argument("--tiles-per-event", type=int, default=4, help="tiles per event (default 4)")
    p.add_argument("--size", type=int, default=64, help="tile size in pixels at 10 m (default 64)")
    p.add_argument("--seed", type=int, default=0, help="world seed (default 0)")
    p.add_argument("--force", action="store_true", help="replace a synthetic corpus already in DIR")
    p.set_defaults(func=run)


def run(args) -> int:
    config = getattr(args, "config", None) or DEFAULT_CONFIG
    if config == GLOBAL_DEFAULT_CONFIG:
        config = DEFAULT_CONFIG
    summary = make_synthetic_corpus(args.out, events=args.events, tiles_per_event=args.tiles_per_event,
                                    size=args.size, seed=args.seed, config=config,
                                    overrides=getattr(args, "overrides", []) or [], force=args.force)
    log = _log()
    if summary["failed"]:
        log.error(f"{summary['failed']} tile(s) failed ({summary['errors']}); the corpus is incomplete")
        return 1
    log.info("next:")
    for line in next_commands(summary, config):
        log.info(f"  {line}")
    return 0


# ------------------------------------------------------------------ synthetic CEMS vector packages
SYNTH_REVISION = "r1"


def _dbf_bytes(fields: Sequence[tuple], records: Sequence[Mapping]) -> bytes:
    """A dBASE III table (fields: (name, type C | N, length, decimals))."""
    import struct
    head_len = 32 + 32 * len(fields) + 1
    size = 1 + sum(f[2] for f in fields)
    out = bytearray(struct.pack("<BBBBIHH20x", 3, 124, 1, 1, len(records), head_len, size))
    for name, kind, length, decimals in fields:
        out += struct.pack("<11sc4xBB14x", name.encode("ascii"), kind.encode("ascii"), length, decimals)
    out += b"\r"
    for record in records:
        out += b" "
        for name, kind, length, decimals in fields:
            value = record.get(name)
            text = "" if value is None else (f"{value:.{decimals}f}" if decimals else str(int(value))) \
                if kind == "N" else str(value)
            raw = text.encode("utf-8")[:length]
            out += raw.rjust(length) if kind == "N" else raw.ljust(length)
    out += b"\x1a"
    return bytes(out)


def _shp_bytes(shapes: Sequence[Sequence[Sequence[tuple[float, float]]]]) -> tuple[bytes, bytes]:
    """(.shp, .shx) of polygon shapes (each a list of closed clockwise rings)."""
    import struct

    def content(rings) -> bytes:
        points = [p for ring in rings for p in ring]
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        parts, start = [], 0
        for ring in rings:
            parts.append(start)
            start += len(ring)
        body = struct.pack("<i4d2i", 5, min(xs), min(ys), max(xs), max(ys), len(rings), len(points))
        body += struct.pack(f"<{len(parts)}i", *parts)
        return body + struct.pack(f"<{2 * len(points)}d", *[v for p in points for v in p])
    contents = [content(s) for s in shapes]
    points = [p for s in shapes for ring in s for p in ring] or [(0.0, 0.0)]
    bbox = (min(p[0] for p in points), min(p[1] for p in points), max(p[0] for p in points),
            max(p[1] for p in points))

    def header(total: int) -> bytes:
        return struct.pack(">7i", 9994, 0, 0, 0, 0, 0, total // 2) + struct.pack("<2i", 1000, 5) + \
            struct.pack("<4d", *bbox) + struct.pack("<4d", 0, 0, 0, 0)
    shp, shx, offset = bytearray(), bytearray(), 100
    for number, body in enumerate(contents, 1):
        shp += struct.pack(">2i", number, len(body) // 2) + body
        shx += struct.pack(">2i", offset // 2, len(body) // 2)
        offset += 8 + len(body)
    return header(100 + len(shp)) + bytes(shp), header(100 + len(shx)) + bytes(shx)


def _run_boxes(mask, grid) -> list[list[list[tuple[float, float]]]]:
    """One clockwise box polygon per horizontal run of True pixels of `mask` on `grid` (exact pixel edges, so the
    rasteriser's pixel-centre rule burns exactly the mask)."""
    import numpy as np
    a, _, c, _, e, f = grid.transform[:6]
    shapes = []
    for r in range(mask.shape[0]):
        row = np.concatenate([[False], np.asarray(mask[r], bool), [False]])
        edges = np.flatnonzero(row[1:] != row[:-1])
        for c0, c1 in zip(edges[::2], edges[1::2]):
            x0, x1 = c + c0 * a, c + c1 * a
            y0, y1 = f + r * e, f + (r + 1) * e
            ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
            shapes.append([ring])
    return shapes


def write_cems_packages(corpus_root: str | Path, freeze, tiles: Iterable[str], dest_root: str | Path) -> dict:
    """Synthetic CEMS vector packages of `tiles` (the measurement seal's rehearsal and tests: the stand-in for the
    network): per EMSR code (manifest emsr) and CRS one delineation product <code>_AOI<nn>_DEL_PRODUCT (revision
    r1) whose area of interest, observed-event ('Flooded area', source 1) and hydrography polygons are the pixel runs
    of the tiles' stored 'cems' maps (codes 3 / 1 / 2) and whose source table names the Sentinel-1 image of the
    tile's tables/provenance.csv row, zipped into <dest_root>/<code>/manual/ (the hand-placed packages labels.cems
    reads offline). Reads the 'cems' layers through a guardless store: call it before a measurement scope record
    lists the tiles. Returns {code: packages written}."""
    import io
    import zipfile
    from collections import defaultdict

    import numpy as np

    from .io import read_csv
    from .labels.cems import normalise_code
    from .store import TileStore
    store = TileStore(corpus_root)
    prov_path = Path(corpus_root) / "tables" / "provenance.csv"
    provenance = {r["tile_id"]: r for r in read_csv(prov_path)} if prov_path.is_file() else {}
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for tile in sorted({str(t) for t in tiles}):
        raw = str((freeze.manifest_by_id.get(tile) or {}).get("emsr") or "").strip()
        if not raw or not store.has(tile, "cems"):
            continue
        try:
            code = normalise_code(raw)
        except ValueError:
            continue
        grid = store.grid(tile)
        from .labels.typed_reference import read_reference
        groups[(code, grid.crs)].append((tile, grid, np.asarray(read_reference(store, tile, "cems", ["cems"])["cems"])))
    written: dict[str, int] = defaultdict(int)
    for (code, crs), members in sorted(groups.items()):
        from rasterio.crs import CRS
        written[code] += 1
        prefix = f"{code}_AOI{written[code]:02d}_DEL_PRODUCT"
        layers: dict[str, tuple[list, list, list]] = {
            "areaOfInterestA": ([("name", "C", 20, 0)], [], []),
            "observedEventA": ([("notation", "C", 30, 0), ("or_src_id", "N", 5, 0)], [], []),
            "hydrographyA": ([("obj_type", "C", 20, 0)], [], [])}
        for _tile, grid, cems in members:
            for name, mask, record in (("areaOfInterestA", cems > 0, {"name": f"AOI{written[code]:02d}"}),
                                       ("observedEventA", cems == 1, {"notation": "Flooded area", "or_src_id": 1}),
                                       ("hydrographyA", cems == 2, {"obj_type": "River"})):
                boxes = _run_boxes(mask, grid)
                layers[name][1].extend([record] * len(boxes))
                layers[name][2].extend(boxes)
        row = provenance.get(members[0][0]) or {}
        stamp = str(row.get("image_time") or "")
        try:
            when = datetime.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            when = None
        folder = f"{prefix}_VECTORS"
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            wkt = CRS.from_string(crs).to_wkt()
            for name, (fields, records, shapes) in layers.items():
                if not shapes:
                    continue
                stem = f"{folder}/{prefix}_{name}_{SYNTH_REVISION}"
                shp, shx = _shp_bytes(shapes)
                z.writestr(stem + ".shp", shp)
                z.writestr(stem + ".shx", shx)
                z.writestr(stem + ".dbf", _dbf_bytes(fields, records))
                z.writestr(stem + ".prj", wkt)
            if when is not None:
                z.writestr(f"{folder}/{prefix}_source_{SYNTH_REVISION}.dbf", _dbf_bytes(
                    [("src_id", "N", 5, 0), ("source_nam", "C", 30, 0), ("src_date", "C", 10, 0),
                     ("source_tm", "C", 8, 0), ("eventphase", "C", 20, 0)],
                    [{"src_id": 1, "source_nam": str(row.get("sensor_name") or "Sentinel-1A"),
                      "src_date": when.strftime("%d/%m/%Y"), "source_tm": when.strftime("%H:%M:%S"),
                      "eventphase": "Post-event"}]))
        target = Path(dest_root) / code / "manual"
        target.mkdir(parents=True, exist_ok=True)
        (target / f"{prefix}_{SYNTH_REVISION}_VECTORS.zip").write_bytes(buffer.getvalue())
    return dict(written)
