"""Shared vocabularies: label codes, observability strata, manifest columns, roles and exposure states.

Every package imports these names; no package defines its own codes.
"""
from __future__ import annotations

import re

# ------------------------------------------------------------------ labels (labels/interface.py maps every dataset)
DRY, OLD, NEW, WATER, UNKNOWN = 0, 1, 2, 3, 255        # D, O, N; W = water of unasserted age (O or N); U = no label
LABEL_NAMES = {DRY: "D", OLD: "O", NEW: "N", WATER: "W", UNKNOWN: "U"}
# What a dataset's labels assert: 'DON' (dry / old water / new water) or 'DW' (dry / water, age unasserted)
ASSERTS = ("DON", "DW")
# The partial-label sets of the 3-class head (D, O, N): a pixel's loss is -log sum_{c in set} p_c
LABEL_SETS = {DRY: (0,), OLD: (1,), NEW: (2,), WATER: (1, 2)}

# ------------------------------------------------------------------ evaluation targets (evaluate/hist.py)
# W  : water now (O, N or W) vs dry; every dataset; score p_O + p_N
# N  : new water vs dry or old water; datasets asserting DON; score p_N
# NR : water outside the declared reference water R vs the rest; every dataset; score (p_O + p_N) * (1 - R)
TARGETS = ("W", "N", "NR")

# ------------------------------------------------------------------ observability strata (labels/observability.py)
OBS_VISIBLE, OBS_AMBIGUOUS, OBS_HIDDEN, OBS_EXCLUDED = 0, 1, 2, 3
OBS_NAMES = {OBS_VISIBLE: "visible", OBS_AMBIGUOUS: "ambiguous", OBS_HIDDEN: "hidden", OBS_EXCLUDED: "excluded"}
DPRIME_VISIBLE, DPRIME_HIDDEN = 2.0, 1.0                # d' >= 2 visible, 1 <= d' < 2 ambiguous, d' < 1 hidden
COVER_OTHER, COVER_CANOPY, COVER_BUILT, COVER_UNKNOWN = 0, 1, 2, 3
COVER_NAMES = {COVER_OTHER: "open", COVER_CANOPY: "canopy", COVER_BUILT: "built", COVER_UNKNOWN: "unknown"}
WORLDCOVER_CANOPY = (10, 95)                             # tree cover, mangroves
WORLDCOVER_BUILT = (50,)
HAND_BINS_M = (1.0, 5.0, 15.0)                           # <1, 1-5, 5-15, >=15 m
SLOPE_BINS_DEG = (2.0, 8.0)                              # <2, 2-8, >=8 degrees
GEOM_LAYOVER, GEOM_SHADOW = 1, 2                         # bit flags of the geometry mask

# ------------------------------------------------------------------ datasets, roles and exposure
DATASETS = ("kurosiwo", "impactmesh", "geoid", "c2sms", "sen1floods11", "gf_floodnet")
MAIN_DATASETS = ("kurosiwo", "impactmesh", "geoid")      # DON benchmarks; LODO runs over these
AUX_DATASETS = ("c2sms", "sen1floods11")                 # all-water labels (DW)
ROLES = ("DEV", "T1", "QUARANTINE", "COMPARE", "XSENSOR", "EXCLUDED")
# DEV        training, selection, ablations, LODO (labels may be read)
# T1         sealed confirmatory test (labels never decoded before the one sealed read)
# QUARANTINE read members of T1 clusters and unread members that may not be tested; never used
# COMPARE    official comparability views already read (Sen1Floods11 test and Bolivia): reported apart, no training
# XSENSOR    cross-sensor check (GF-FloodNet): never training, never confirmatory
# EXCLUDED   unusable (no footprint, no date, broken files); listed with the reason
LABEL_READABLE_ROLES = ("DEV", "COMPARE", "XSENSOR")
EXPOSURE = ("read", "sealed", "sealed_if_independent", "open", "comparability", "xsensor")
# read                  labels were read before (any role but T1 possible)
# sealed                never read and reserved for T1: Kuro Siwo official TEST, GEOID held-out reserved activations
# sealed_if_independent never read; T1 when its cluster holds no read member, else QUARANTINE (GEOID main-tree test)
# open                  never read, free for development (GEOID main-tree development activations)
# comparability         read official test views kept for literature comparison only (role COMPARE)
# xsensor               cross-sensor data (role XSENSOR)

# ------------------------------------------------------------------ manifest columns (corpus/ingest.py writes them)
MANIFEST_COLUMNS = (
    "tile_id",          # '<dataset>/<key>', unique, filesystem-safe
    "dataset",          # one of DATASETS
    "part",             # dataset part: official split or tree (e.g. train/val/test, heldout/main, dev/holdout)
    "native_id",        # identifier inside the raw dataset
    "event_id",         # '<dataset>:<native event>' (Kuro actid, ImpactMesh activation, GEOID activation, ...)
    "emsr",             # CEMS activation code 'EMSR123', or ''
    "aoi",              # native AOI or scene key, or ''
    "official_split",   # the dataset's own split name, or ''
    "crs",              # native CRS ('EPSG:3857')
    "transform",        # native affine, six numbers joined by ';'
    "width", "height",  # native pixels
    "res_m",            # nominal ground resolution (m)
    "minlon", "minlat", "maxlon", "maxlat",   # footprint box (EPSG:4326)
    "lon", "lat",       # footprint centre
    "continent",        # geo.continent_of(lon, lat)
    "post_date",        # ISO date of the post-event SAR (dataset metadata), or ''
    "pre_dates",        # ISO dates of the dataset's pre-event SAR joined by ';'
    "s1_products",      # Sentinel-1 product identifiers joined by ';' (when the dataset names them)
    "orbit",            # relative orbit and pass ('ASC_88'), or ''
    "asserts",          # 'DON' or 'DW'
    "label_source",     # protocol of the labels: sar_expert, cems_mixed, optical, hand_s1, s2_side, ...
    "exposure",         # one of EXPOSURE
    "note",             # free text (why a tile is EXCLUDED, ...)
)
SPLIT_COLUMNS = ("tile_id", "cluster", "role", "fold", "pilot")
SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_key(text: str, limit: int = 160) -> str:
    """A filesystem-safe key (also used inside tile ids)."""
    return SAFE.sub("_", str(text)).strip("_")[:limit] or "_"


def tile_id(dataset: str, native_key: str) -> str:
    if dataset not in DATASETS and dataset != "t2":
        raise ValueError(f"unknown dataset {dataset!r}")
    return f"{dataset}/{safe_key(native_key)}"


def dataset_of(tile: str) -> str:
    return tile.split("/", 1)[0]
