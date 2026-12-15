"""GEOID-Flood: the held-out tree (AOI folders on disk) and the main tree (rows of the tile catalogue, matched to the
locally extracted images by footprint).

Rules (dossier geoid; TRACE-Flood prepare/sources.py, prepare/geoidx.py, ledger/label.py):
- held-out tree raw_root('geoid_heldout'): AOI folders EMSR<n>-<aoi> with s1grd/ (linear power, 0 = no data),
  label/ and validity/; tiles of 1024 px cut into 512 px sub-tiles <tile>_r<i>c<j> (remainders dropped); a tile
  with pre-event files but no post-event file is listed EXCLUDED (note EXCLUDED=no_post_file, grid from its latest
  pre header), never a reader error: the raw data cannot be fixed and the freeze refuses unread units;
- sealed activations (reserved EMSR858/861/864/866/868/870, the GEOID-X test part, Kuro TEST codes): metadata from
  file names and the post SAR file HEADER only; their label and validity files are never opened (nor looked up);
- main tree: one catalogue row = one 1024 px tile -> four 512 px sub-tiles EMSR<n>-<aoi>-c<k>_r<i>c<j>, k = rank of
  the row within (code, aoi) ordered by (maxlat desc, minlon asc) of its geometry box; the catalogue is read with
  column projection, identifiers first (event_id, tile_id): a row's code decides whether any other column is read
  (held-out codes: none, they come from the held-out tree; sealed codes: geometry, utm_crs, event_time, cluster_id;
  others: also the delineation times); crs = utm_crs; local images in AOI folders EMSR<n>-<aoi>/<layer>/ at any
  depth below raw_root('geoid_main') (e.g. [geoid-flood/]<split>/EMSR<n>-<aoi>/; the split is the train / val / test
  folder above the AOI, '' without one) are matched by footprint at discovery (note local_images / local_labels) and
  again at load time, where the matched quadrant is checked against the catalogue sub-tile in the image's CRS
  (catalogue_agreement: centre offset <= match_max_offset_px in the same CRS; near a UTM zone boundary, where the
  catalogue utm_crs differs from the image's, the quadrant must cover match_window_share of the sub-tile). Only when
  this selection fails geometry may the recorded discovery source be tried, with the same quadrant, unchanged
  thresholds and matching acquisition provenance; passing selections are never changed. post_date = the matched image's post SAR file-name date (note post_date_source=file_name, post_time = its
  file-name instant, event_time = the catalogue day), as for the held-out tree; the catalogue event_time day (note
  post_date_source=event_time, approximate) only when no local image is matched (the catalogue has no SAR date);
- GEOID-X test codes from obsflood.corpus.exposure.geoidx_test (the one source for ingest, split, build and this
  reader): the split record when paths.obsflood.geoidx_split is configured (split_sha256 verified), else derived from
  the freeze in use; never printed; unknown (no freeze, no record) is a ConfigError unless corpus.geoid_main is false.
  A catalogue activation the freeze does not hold is treated as sealed (identifiers and sealed columns only) and its
  rows cannot be decided without the record;
- labels {0: D, 1: O, 2: N, 255: U}, validity > 0 (else U); asserts DON, label_source optical_mixed.
"""
from __future__ import annotations

import csv
import math
import os
import re
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from ...config import ConfigError, get, resolve
from ...geo import Grid, transform_points
from ..exposure import geoidx_test
from ...schema import DRY, NEW, OLD, UNKNOWN
from .base import (GEOID_HELDOUT, NativeInputs, NativeLabels, Reader, emsr_code, footprint_of, parse_note,
                   row_grid)
from .dates import file_date, file_timestamp
from .rasters import (HeaderGrid, _same_crs, check_stack, decode_labels, fraction, power_to_db, raster_grid,
                      read_band, read_codes, read_raster, window_grid)

LABEL_CODES = {0: DRY, 1: OLD, 2: NEW, 255: UNKNOWN}
GEOID_ROLE = re.compile(r"_(pre|post)(?:_|$)", re.IGNORECASE)
AOI_DIR = re.compile(r"^EMSR\d+-\d+$")
TILE_NAME = re.compile(r"^EMSR\d+-\d+-\d+$")
KEY = re.compile(r"^(?P<tile>(?P<code>EMSR\d+)-(?P<aoi>\d+)-(?P<cat>c)?(?P<k>\d+))_r(?P<r>\d+)c(?P<c>\d+)$")
MAIN_SPLITS = ("train", "val", "test")
CATALOG_IDS = ("event_id", "tile_id")
CATALOG_META = ("geometry", "utm_crs", "event_time", "cluster_id")
CATALOG_LABEL_TIMES = ("delineation_time_post", "delineation_time_pre")      # read for unsealed rows only
TILE_PX = 1024
RES_M = 10.0
CODE = re.compile(r"EMSR(\d+)")
DAY = (re.compile(r"(\d{4})-(\d{2})-(\d{2})"), re.compile(r"(\d{4})/(\d{2})/(\d{2})"),
       re.compile(r"(\d{4})(\d{2})(\d{2})(?!\d)"))


# ------------------------------------------------------------------ identifier and date parsers (geoidx.py)
def code_of(value: Any) -> str | None:
    """EMSR<n> (no leading zeros) of the activation an identifier names; None without a code; ValueError when it
    names two different ones."""
    found = {int(m) for m in CODE.findall(str(value if value is not None else ""))}
    if len(found) > 1:
        raise ValueError(f"an identifier names {len(found)} different activation codes")
    return f"EMSR{found.pop()}" if found else None


def row_code(row: Mapping) -> str | None:
    """The activation code of a catalogue row from its identifiers only: event_id, else tile_id."""
    code = code_of(row.get("event_id"))
    tile = code_of(row.get("tile_id"))
    if code is not None and tile is not None and tile != code:
        raise ValueError("a row whose tile_id names another activation than its event_id")
    return code if code is not None else tile


def shape_of(text: str) -> str:
    """The shape of a cell for an error message, never its content."""
    return re.sub(r"[A-Za-z]", "a", re.sub(r"\d", "9", str(text)[:40]))


def day_of(value: Any, what: str) -> date | None:
    """The calendar date of a date or timestamp value; None when missing; ValueError (shape only) otherwise."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    if text.lower() in ("", "nan", "nat", "none", "null"):
        return None
    for pattern in DAY:
        match = pattern.match(text)
        if match:
            try:
                return date(*map(int, match.groups()))
            except ValueError:
                break
    raise ValueError(f"{what}: a value shaped {shape_of(text)!r} is not a date")


def cluster_of(value: Any) -> str | None:
    """A catalogue cluster_id as text (an integral float as its integer); None when missing."""
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if value.is_integer():
            return str(int(value))
    text = str(value).strip()
    if text.lower() in ("", "nan", "none", "null"):
        return None
    if re.fullmatch(r"-?\d+\.0+", text):
        return text.split(".")[0]
    return text


def aoi_id(value: Any) -> str:
    """A catalogue tile_id as an AOI number ('01', '1.0' -> '1'); other text unchanged (stripped)."""
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number.is_integer() and number >= 0 else text


# ------------------------------------------------------------------ geometry (WKB / WKT without shapely)
def _wkb_points(buf: bytes, offset: int, xs: list, ys: list, depth: int = 0) -> int:
    if depth > 8:
        raise ValueError("WKB geometry nested too deeply")
    order = buf[offset]
    if order not in (0, 1):
        raise ValueError(f"WKB byte order {order} is neither 0 nor 1")
    end = "<" if order == 1 else ">"
    (kind,) = struct.unpack_from(end + "I", buf, offset + 1)
    offset += 5
    dims = 2 + bool(kind & 0x80000000) + bool(kind & 0x40000000)            # extended Z / M flags
    if kind & 0x20000000:                                                    # extended SRID
        offset += 4
    base = kind & 0x0FFFFFFF
    if base >= 1000:                                                         # ISO: 1000 Z, 2000 M, 3000 ZM
        dims = 2 + {0: 0, 1: 1, 2: 1, 3: 2}.get(base // 1000, 0)
        base %= 1000

    def points(count: int, at: int) -> int:
        values = struct.unpack_from(end + "d" * (count * dims), buf, at)
        xs.extend(values[0::dims])
        ys.extend(values[1::dims])
        return at + 8 * count * dims
    if base == 1:
        return points(1, offset)
    if base == 2:
        (n,) = struct.unpack_from(end + "I", buf, offset)
        return points(n, offset + 4)
    if base == 3:
        (rings,) = struct.unpack_from(end + "I", buf, offset)
        offset += 4
        for _ in range(rings):
            (n,) = struct.unpack_from(end + "I", buf, offset)
            offset = points(n, offset + 4)
        return offset
    if base in (4, 5, 6, 7):
        (parts,) = struct.unpack_from(end + "I", buf, offset)
        offset += 4
        for _ in range(parts):
            offset = _wkb_points(buf, offset, xs, ys, depth + 1)
        return offset
    raise ValueError(f"WKB geometry type {base} is not supported")


def geometry_points(value: Any) -> tuple[list[float], list[float]] | None:
    """The finite lon/lat vertices of a WKB (bytes or hex) or WKT / EWKT geometry; None when missing or empty;
    ValueError when unreadable or outside lon/lat bounds."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    xs: list[float] = []
    ys: list[float] = []
    if isinstance(value, (bytes, bytearray, memoryview)):
        buf = bytes(value)
        if not buf:
            return None
        try:
            _wkb_points(buf, 0, xs, ys)
        except struct.error as error:
            raise ValueError(f"a WKB geometry is truncated ({error})") from error
    else:
        text = str(value).strip()
        if not text or text.lower() in ("nan", "none", "null"):
            return None
        if re.fullmatch(r"(?:[0-9A-Fa-f]{2})+", text):
            return geometry_points(bytes.fromhex(text))
        body = text.split(";", 1)[1] if text.upper().startswith("SRID=") else text
        if not re.match(r"[A-Za-z]", body):
            raise ValueError(f"a catalogue geometry is neither WKB nor WKT (shaped {shape_of(body)!r})")
        if re.search(r"\bEMPTY\b", body, re.IGNORECASE) and "(" not in body:
            return None
        for chunk in re.split(r"[(),]", body):
            tokens = chunk.split()
            if not tokens or re.match(r"[A-Za-z]", tokens[0]):
                continue
            if len(tokens) < 2:
                raise ValueError("a WKT coordinate has fewer than two values")
            try:
                xs.append(float(tokens[0]))
                ys.append(float(tokens[1]))
            except ValueError as error:
                raise ValueError("a WKT coordinate is not numeric") from error
    pts = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    if not pts:
        return None
    px, py = [p[0] for p in pts], [p[1] for p in pts]
    if min(px) < -180.0 - 1e-9 or max(px) > 180.0 + 1e-9 or min(py) < -90.0 - 1e-9 or max(py) > 90.0 + 1e-9:
        raise ValueError("a catalogue geometry lies outside lon/lat bounds (the footprints must be EPSG:4326)")
    return px, py


def geometry_box(value: Any) -> tuple[float, float, float, float] | None:
    """The lon/lat bounding box of a catalogue geometry (None when missing or empty)."""
    points = geometry_points(value)
    if points is None:
        return None
    xs, ys = points
    return min(xs), min(ys), max(xs), max(ys)


def crs_text(value: Any) -> str:
    """'EPSG:<n>' of a utm_crs cell (32632, '32632', 'EPSG:32632', a WKT)."""
    text = str(value if value is not None else "").strip()
    if not text or text.lower() in ("nan", "none", "null"):
        raise ValueError("catalogue row without utm_crs")
    if re.fullmatch(r"\d+(\.0+)?", text):
        return f"EPSG:{int(float(text))}"
    from ...geo import crs_string
    return crs_string(text)


def box_overlap(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection area of two lon/lat boxes in degrees squared scaled by cos(latitude)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return float(w * h * math.cos(math.radians((max(a[1], b[1]) + min(a[3], b[3])) / 2.0)))


def box_area(a: Sequence[float]) -> float:
    """The cos(latitude)-scaled area of a lon/lat box (degrees squared)."""
    return box_overlap(a, a)


# ------------------------------------------------------------------ the catalogue (identifiers first)
def _require(path: Path, present, columns) -> None:
    missing = [c for c in columns if c not in set(present)]
    if missing:
        raise ValueError(f"{path}: missing catalogue column(s) {missing}")


def read_catalogue(path: Path, decide: Callable[[str], str]) -> tuple[list[dict], dict]:
    """Rows of the GEOID tile catalogue, identifiers first: `decide(code)` -> 'skip' | 'sealed' | 'open' is called
    on every row's code before any other column is read; sealed rows get CATALOG_META only, open rows also the
    delineation times. Parquet through pyarrow (column projection, then `take` of the kept rows); without pyarrow
    a CSV export beside it (same stem) or a CSV path. Returns (rows with "code" and "row", counts)."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError:
            pq = None
        if pq is not None:
            return _read_parquet(path, decide, pq)
        sibling = path.with_suffix(".csv")
        if not sibling.is_file():
            raise ConfigError(f"{path}: reading the GEOID catalogue needs pyarrow (pip install pyarrow==17.0.0) or "
                              f"a CSV export of its columns at {sibling}")
        path = sibling
    if not path.is_file():
        raise ConfigError(f"{path}: the GEOID tile catalogue is missing (paths.obsflood.geoid_catalog)")
    return _read_csv(path, decide)


def _decision(ids: Mapping, decide: Callable[[str], str], counts: Counter) -> tuple[str | None, str]:
    try:
        code = row_code(ids)
    except ValueError:
        counts["conflicting_codes"] += 1
        return None, "skip"
    if code is None:
        counts["uncoded"] += 1
        return None, "skip"
    status = decide(code)
    if status not in ("skip", "sealed", "open"):
        raise ValueError(f"catalogue decision {status!r} (expected skip, sealed or open)")
    counts[status] += 1
    return code, status


def _read_parquet(path: Path, decide, pq) -> tuple[list[dict], dict]:
    names = set(pq.read_schema(path).names)
    _require(path, names, (*CATALOG_IDS, *CATALOG_META))
    ids = pq.read_table(path, columns=list(CATALOG_IDS)).to_pylist()
    counts: Counter = Counter()
    decided = [_decision(r, decide, counts) for r in ids]
    keep = [i for i, (_, status) in enumerate(decided) if status != "skip"]
    meta = pq.read_table(path, columns=list(CATALOG_META)).take(keep).to_pylist() if keep else []
    opened = [i for i in keep if decided[i][1] == "open"]
    times_cols = [c for c in CATALOG_LABEL_TIMES if c in names]
    times = pq.read_table(path, columns=times_cols).take(opened).to_pylist() if opened and times_cols else []
    by_row = dict(zip(opened, times))
    rows = []
    for i, values in zip(keep, meta):
        code, status = decided[i]
        rows.append({"row": i, "code": code, "status": status, "tile_id": ids[i].get("tile_id"),
                     **{c: values.get(c) for c in CATALOG_META}, **by_row.get(i, {})})
    return rows, {"rows": len(ids), **dict(counts)}


def _read_csv(path: Path, decide) -> tuple[list[dict], dict]:
    rows, counts, total = [], Counter(), 0
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        _require(path, reader.fieldnames or (), (*CATALOG_IDS, *CATALOG_META))
        times_cols = [c for c in CATALOG_LABEL_TIMES if c in (reader.fieldnames or ())]
        for i, raw in enumerate(reader):
            total += 1
            code, status = _decision({k: raw.get(k) for k in CATALOG_IDS}, decide, counts)
            if status == "skip":
                continue
            row = {"row": i, "code": code, "status": status, "tile_id": raw.get("tile_id"),
                   **{c: raw.get(c) for c in CATALOG_META}}
            if status == "open":
                row.update({c: raw.get(c) for c in times_cols})
            rows.append(row)
    return rows, {"rows": total, **dict(counts)}


# ------------------------------------------------------------------ local images
def _tokens(path: Path) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", path.stem.lower()) if t}


def tile_of(path: Path, layer: str) -> str | None:
    """The tile name of a SAR file <tile>_<layer>_<pre|post>_<date>.tif, None when it has no role."""
    match = GEOID_ROLE.search(path.stem)
    if match is None:
        return None
    head = path.stem[:match.start()]
    suffix = f"_{layer}"
    return head[: -len(suffix)] if head.lower().endswith(suffix.lower()) else head


def geoid_sar(files: Sequence[Path]) -> dict[str, list[tuple[str, list[Path]]]]:
    """{'pre': [(date, [paths])...], 'post': [...]} sorted by date; one path per date holds VV and VH, or two
    single-polarisation files (tokens vv / vh) are grouped by date."""
    groups: dict = {"pre": {}, "post": {}}
    for f in files:
        match = GEOID_ROLE.search(f.stem)
        if match:
            groups[match.group(1).lower()].setdefault(file_date(f.stem) or "", []).append(f)
    out = {}
    for role, by_date in groups.items():
        ordered = []
        for when, paths in sorted(by_date.items()):
            vv = sorted(p for p in paths if "vv" in _tokens(p))
            vh = sorted(p for p in paths if "vh" in _tokens(p))
            ordered.append((when, vv + vh if vv and vh else sorted(paths)[:1]))
        out[role] = ordered
    return out


@dataclass
class LocalTile:
    """One GEOID image tile on disk (post SAR header only): its sub-tiles are windows of its grid. A tile without a
    post-event file (post empty, post_date '') is never returned by local_tiles(); its grid comes from the latest
    pre-event header and its rows are listed EXCLUDED (no_post_file)."""
    tile: str
    aoi_dir: Path
    split: str                          # '' (held-out tree) or train / val / test (main tree folder)
    post: list[Path]
    pre: list[tuple[str, list[Path]]]   # (date, paths), oldest first, all before the post date
    post_date: str
    grid: HeaderGrid
    notes: dict = field(default_factory=dict)

    @property
    def lonlat(self) -> tuple[float, float, float, float]:
        return footprint_of(self.grid.to_grid())

    @property
    def post_time(self) -> str:
        """'YYYY-MM-DDThh:mm:ss' of the post SAR acquisition from its file name ('' when the name gives the day
        only, or an instant of another day)."""
        stamp = file_timestamp(self.post[0].stem) if self.post else None
        return stamp if stamp and stamp[:10] == self.post_date else ""


def catalogue_agreement(window: HeaderGrid, catalogue: Grid, samples: int = 9) -> tuple[float, float]:
    """(offset_px, share) of a matched image window against its catalogue sub-tile, in the image's CRS.

    offset_px: distance between the two centres in image pixels; share: fraction of samples x samples points spread
    over the catalogue sub-tile that fall inside the window. The catalogue grid is built in the catalogue's utm_crs,
    the image in its own CRS; near a UTM zone boundary the two differ (and are rotated by the meridian convergence),
    so the catalogue points are projected into the image CRS first. Comparing raw origins across two CRSs measured
    the distance between the zones (hundreds of km)."""
    def to_world(transform, rows, cols):
        a, b, c, d, e, f = transform[:6]
        return c + a * cols + b * rows, f + d * cols + e * rows

    height, width = window.shape
    steps = (np.arange(samples) + 0.5) / samples
    rows, cols = np.meshgrid(steps * catalogue.height, steps * catalogue.width, indexing="ij")
    xs, ys = to_world(catalogue.transform, np.append(rows.ravel(), catalogue.height / 2),
                      np.append(cols.ravel(), catalogue.width / 2))
    xs, ys = transform_points(catalogue.crs, window.crs, xs, ys)
    a, b, c, d, e, f = window.transform[:6]
    det = a * e - b * d
    col = (e * (xs - c) - b * (ys - f)) / det           # world -> image pixel (inverse affine)
    row = (a * (ys - f) - d * (xs - c)) / det
    inside = (col[:-1] >= 0) & (col[:-1] <= width) & (row[:-1] >= 0) & (row[:-1] <= height)
    offset = float(math.hypot(col[-1] - width / 2, row[-1] - height / 2))
    return offset, float(inside.mean())


def aoi_key(name: str) -> str:
    """'EMSR<n>-<aoi>' without leading zeros ('EMSR0857-01' -> 'EMSR857-1'): AOI folders are looked up by it."""
    code, _, number = str(name).partition("-")
    return f"{emsr_code(code)}-{int(number)}"


def aoi_dirs(root: Path) -> list[Path]:
    """AOI folders (EMSR<n>-<aoi>) at any depth below root (an AOI folder is not searched further)."""
    out: list[Path] = []
    for dirpath, dirnames, _ in os.walk(root):
        keep = []
        for name in sorted(dirnames):
            if AOI_DIR.match(name):
                out.append(Path(dirpath) / name)
            else:
                keep.append(name)
        dirnames[:] = keep
    return sorted(out)


class MissingPost(Exception):
    """A tile whose SAR folder has pre-event files but no post-event file (it carries the pre-only LocalTile)."""

    def __init__(self, tile: LocalTile):
        super().__init__(f"{tile.tile}: no post-event file")
        self.tile = tile


class GeoidReader(Reader):
    """GEOID-Flood held-out and main trees (module docstring)."""
    dataset = "geoid"
    asserts = "DON"
    label_source = "optical_mixed"

    def __init__(self, local, cfg=None, sealed=None):
        super().__init__(local, cfg, sealed)
        self._main_test_loaded = False
        self._geoidx = None                                  # exposure.GeoidxTest once loaded
        self._tiles: dict[Path, list[LocalTile]] = {}
        self._no_post: dict[Path, list[LocalTile]] = {}
        self._heldout_aois: dict[str, Path] | None = None
        self._main_aois: dict[str, list[tuple[str, Path]]] | None = None

    # -------------------------------------------------------------- configuration
    @property
    def sub(self) -> int:
        return int(self.option("subtile", 512))

    @property
    def layer(self) -> str:
        return str(self.option("sar_layer", "s1grd"))

    @property
    def main_enabled(self) -> bool:
        return bool(get(self.cfg, "corpus.geoid_main", True))

    def _extra(self, key: str) -> Path | None:
        value = (self.local.extra or {}).get(key)
        return resolve(value) if value else None

    @property
    def heldout_root(self) -> Path:
        return Path(self.local.raw_root("geoid_heldout"))

    @property
    def main_root(self) -> Path | None:
        root = self.local.raw_root("geoid_main", required=False)
        return Path(root) if root else None

    def geoid_root(self) -> Path | None:
        for base in (self.local.raw_root("geoid_heldout", required=False), self.main_root):
            if base is None:
                continue
            for parent in Path(base).parents:
                if parent.name == "data":
                    return parent.parent
        base = self.local.raw_root("geoid_heldout", required=False)
        return Path(base).parent.parent if base else None

    def catalogue_path(self) -> Path:
        path = self._extra("geoid_catalog")
        if path is None:
            root = self.geoid_root()
            if root is None:
                raise ConfigError("GEOID main tree: set paths.obsflood.geoid_catalog (no GEOID root to derive it)")
            path = root / "meta" / "geoid-flood" / "tile_catalog.parquet"
        return path

    def main_test_codes(self) -> frozenset[str]:
        """The GEOID-X test part (exposure.geoidx_test: the configured split record, else the freeze in use; loaded
        once, merged into self.sealed). Unknown is a ConfigError unless corpus.geoid_main is false."""
        if not self._main_test_loaded:
            try:
                self._geoidx = geoidx_test(self.local, self.cfg)
            except ConfigError:
                if self.main_enabled:
                    raise
                self._geoidx = None                     # held-out tree only: no GEOID-X code can occur
            codes = self._geoidx.codes if self._geoidx is not None else frozenset()
            self.sealed = self.sealed.with_geoid_main_test(self.sealed.geoid_main_test | codes)
            self._main_test_loaded = True
        return self.sealed.geoid_main_test

    def main_code_known(self, code: str) -> bool:
        """Whether the GEOID-X membership of a main-tree activation is decided (always with a split record; with a
        freeze-derived part only for the activations that freeze holds)."""
        self.main_test_codes()
        return self._geoidx is None or self._geoidx.knows(code)

    # -------------------------------------------------------------- local tiles
    def local_tiles(self, aoi: Path, split: str = "") -> list[LocalTile]:
        """Image tiles of one AOI folder from SAR file names and post headers (cached). Never touches label/ or
        validity/."""
        if aoi in self._tiles:
            return self._tiles[aoi]
        sealed = self.sealed.geoid_sealed(code_of(aoi.name) or "EMSR0")
        sar_dir = aoi / self.layer
        files = sorted(p for p in sar_dir.iterdir() if p.suffix.lower() in (".tif", ".tiff")) \
            if sar_dir.is_dir() else []
        by_tile: dict[str, list[Path]] = defaultdict(list)
        for path in files:
            name = tile_of(path, self.layer)
            if name:
                by_tile[name].append(path)
        out, no_post = [], []
        for name, mine in sorted(by_tile.items()):
            try:
                out.append(self._local_tile(aoi, split, name, mine))
            except MissingPost as missing:                   # the raw data have no post image: listed EXCLUDED
                no_post.append(missing.tile)
            except Exception as error:  # noqa: BLE001 - per-tile failure: recorded
                self.record_error(f"{aoi.name}/{name}", error, sealed=sealed)
        self._tiles[aoi] = out
        self._no_post[aoi] = no_post
        return out

    def no_post_tiles(self, aoi: Path, split: str = "") -> list[LocalTile]:
        """Tiles of an AOI folder with pre-event files but no post-event file (grid from the latest pre header)."""
        self.local_tiles(aoi, split)
        return self._no_post.get(aoi, [])

    def _local_tile(self, aoi: Path, split: str, name: str, files: list[Path]) -> LocalTile:
        if not TILE_NAME.match(name):
            raise ValueError(f"tile name {name!r} is not <EMSR>-<aoi>-<k>")
        sar = geoid_sar(files)
        if not sar["post"]:
            dated = [(d, paths) for d, paths in sar["pre"] if d]
            if not dated:
                raise FileNotFoundError(f"no post-event {self.layer} file (and no dated pre-event file)")
            grid = raster_grid(dated[-1][1][0])               # the latest pre SAR HEADER only
            if grid is None:
                raise ValueError("no post-event file, and the pre-event SAR has no georeference")
            raise MissingPost(LocalTile(name, aoi, split, [], dated, "", grid, {"EXCLUDED": "no_post_file"}))
        post_date, post = sar["post"][0]
        if not post_date:
            raise ValueError("undated post-event file (expected <tile>_<layer>_post_<YYYYMMDD...>.tif)")
        pre = [(d, paths) for d, paths in sar["pre"] if d and d < post_date]
        notes = {"pre_dropped": len(sar["pre"]) - len(pre)} if len(pre) != len(sar["pre"]) else {}
        grid = raster_grid(post[0])                        # the post SAR HEADER only
        if grid is None:
            raise ValueError("post-event SAR without georeference")
        return LocalTile(name, aoi, split, post, pre, post_date, grid, notes)

    def heldout_aois(self) -> dict[str, Path]:
        """Normalised AOI name -> folder of the held-out tree (an AOI listed twice is refused)."""
        if self._heldout_aois is None:
            found = aoi_dirs(self.heldout_root)
            names = Counter(aoi_key(p.name) for p in found)
            twice = sorted(n for n, k in names.items() if k > 1)
            if twice:
                raise ValueError(f"GEOID held-out tree: {len(twice)} AOI folder(s) appear twice under "
                                 f"{self.heldout_root}")
            self._heldout_aois = {aoi_key(p.name): p for p in found}
        return self._heldout_aois

    def main_aois(self) -> dict[str, list[tuple[str, Path]]]:
        """AOI name -> [(split, path)] of the extracted main tree (empty without raw_root('geoid_main')).

        AOI folders (EMSR<n>-<aoi>) holding the SAR layer folder (<aoi>/<layer>/) are found at any depth below the
        root, so <root>/<split>/<aoi>, <root>/geoid-flood/<split>/<aoi> and a tree without split folders all work;
        the split is the train / val / test folder above the AOI ('' when there is none). AOI folders without the
        SAR layer (e.g. labels only) are counted in main_tree_layout() but hold no image."""
        if self._main_aois is None:
            out: dict[str, list[tuple[str, Path]]] = defaultdict(list)
            root = self.main_root
            named = 0
            if root is not None and root.is_dir():
                for aoi in aoi_dirs(root):
                    named += 1
                    if not (aoi / self.layer).is_dir():
                        continue
                    above = aoi.relative_to(root).parts[:-1]
                    split = next((part for part in reversed(above) if part in MAIN_SPLITS), "")
                    out[aoi_key(aoi.name)].append((split, aoi))
            self._main_aois = dict(out)
            self._main_named = named
        return self._main_aois

    def main_tree_layout(self) -> str:
        """One line on what the main-tree root holds (for the ingest log)."""
        aois = self.main_aois()
        root = self.main_root
        named = getattr(self, "_main_named", 0)
        if root is None:
            return "no raw_root('geoid_main') configured"
        if not root.is_dir():
            return f"{root} does not exist"
        splits = Counter(split or "(none)" for found in aois.values() for split, _ in found)
        text = (f"{len(aois)} AOI folder(s) with a '{self.layer}/' folder under {root}"
                + (f" (splits: {', '.join(f'{k} {v}' for k, v in sorted(splits.items()))})" if splits else ""))
        if named > sum(len(v) for v in aois.values()):
            text += f"; {named - sum(len(v) for v in aois.values())} AOI-named folder(s) without '{self.layer}/'"
        if not named:
            top = sorted(p.name for p in root.iterdir())[:8] if root.is_dir() else []
            text += f"; no folder named EMSR<n>-<aoi> at any depth (top level: {', '.join(top) or 'empty'})"
        return text

    def subtiles(self, grid: HeaderGrid) -> list[tuple[int, int]]:
        """(row, col) indices of the sub-tiles of an image grid (remainders dropped)."""
        h, w = grid.shape
        return [(r, c) for r in range(h // self.sub) for c in range(w // self.sub)]

    def label_path(self, tile: LocalTile, *, access_checked: bool = False) -> Path | None:
        """The label raster of a tile (existence only). A sealed code is refused unless the caller already passed
        check_label_access (the one sealed read inside a SealedSession)."""
        if not access_checked and self.sealed.geoid_sealed(code_of(tile.tile) or "EMSR0"):
            raise PermissionError("label lookup of a sealed GEOID activation refused")
        name = f"{tile.tile}_label.tif"
        folders = [tile.aoi_dir / "label"]
        labels_root = self._extra("geoid_labels_root")
        if labels_root is not None and tile.split:
            folders += [labels_root / "geoid-flood" / tile.split / tile.aoi_dir.name / "label",
                        labels_root / tile.split / tile.aoi_dir.name / "label",
                        labels_root / tile.aoi_dir.name / "label"]
        for folder in folders:
            if (folder / name).is_file():
                return folder / name
        return None

    def raw_label_source(self, row: Mapping) -> tuple[str, int] | None:
        """(label raster path relative to its raw root, bytes) of a row's sub-tile, None without one (locate: main rows
        are matched to their local image by image headers; label_path: existence only; no label raster is opened)."""
        self.check_row(row)
        try:
            tile, _window, _checks = self.locate(row)
        except FileNotFoundError:
            return None
        path = self.label_path(tile)
        if path is None:
            return None
        name = path.name
        for base in (self.local.raw_root("geoid_heldout", required=False), self.main_root,
                     self._extra("geoid_labels_root")):
            if base is None:
                continue
            try:
                name = str(Path(path).resolve().relative_to(Path(base).resolve()))
                break
            except ValueError:
                continue
        return name, int(path.stat().st_size)

    @staticmethod
    def validity_path(tile: LocalTile) -> Path | None:
        """The validity raster of an unsealed tile, or None (never called for a sealed code)."""
        folder = tile.aoi_dir / "validity"
        found = sorted(folder.glob(f"{tile.tile}_*.tif")) if folder.is_dir() else []
        return found[0] if found else None

    # -------------------------------------------------------------- discovery
    def size_hint(self) -> int | None:
        return None

    def prepare_workers(self, rows: Sequence[Mapping], *, inputs: bool = True, labels: bool = False,
                        sealed_inputs: bool = False) -> None:
        """Load the GEOID-X test part once (main-tree rows), before the workers start."""
        if any(str(r.get("part", "")) == "main" for r in rows):
            self.main_test_codes()

    def discover(self) -> Iterator[dict]:
        """Held-out rows, then main-tree rows (corpus.geoid_main); sealed codes are known before any folder is listed.
"""
        self.main_test_codes()                       # sealed codes known before any folder is listed
        yield from self._discover_heldout()
        if self.main_enabled:
            yield from self._discover_main()
        else:
            self.log.info("geoid: main tree skipped (corpus.geoid_main: false)")

    def _discover_heldout(self) -> Iterator[dict]:
        aois = self.heldout_aois()
        if not aois:
            raise FileNotFoundError(f"GEOID held-out tree: no AOI folder (EMSR<n>-<aoi>) under {self.heldout_root}")
        total = sealed_rows = excluded = 0
        for name, aoi in sorted(aois.items()):
            code = code_of(name)
            sealed = self.sealed.geoid_sealed(code)
            for tile in self.no_post_tiles(aoi):
                note = {"tree": "heldout", "local_images": 0, "local_labels": 0, "post_date_source": "none",
                        "sealed": "header_only" if sealed else "", "EXCLUDED": "no_post_file"}
                for r, c in self.subtiles(tile.grid):
                    total += 1
                    excluded += 1
                    sealed_rows += sealed
                    yield self._row(f"{tile.tile}_r{r}c{c}", tile, r, c, code=code, aoi=name, part="heldout",
                                    note=note)
            for tile in self.local_tiles(aoi):
                local_labels = 0 if sealed else int(self.label_path(tile) is not None)
                note = {"tree": "heldout", "local_images": 1, "local_labels": local_labels,
                        "post_date_source": "file_name", "post_time": tile.post_time,
                        "sealed": "header_only" if sealed else ""}
                for r, c in self.subtiles(tile.grid):
                    total += 1
                    sealed_rows += sealed
                    yield self._row(f"{tile.tile}_r{r}c{c}", tile, r, c, code=code, aoi=name, part="heldout",
                                    note=note)
        self.log.info(f"geoid: held-out tree {len(aois)} AOIs, {total} sub-tiles ({sealed_rows} sealed: names and "
                      "SAR headers only)" + (f"; {excluded} sub-tile(s) of tiles without a post-event file listed "
                                              "EXCLUDED (no_post_file)" if excluded else ""))

    def _row(self, key: str, tile: LocalTile, r: int, c: int, *, code: str, aoi: str, part: str,
             note: Mapping) -> dict:
        grid = window_grid(tile.grid, (r * self.sub, c * self.sub, self.sub, self.sub)).to_grid()
        return self.row(key, grid=grid, part=part, event_id=f"geoid:{code}", emsr=code, aoi=aoi,
                        post_date=tile.post_date, pre_dates=[d for d, _ in tile.pre], note=dict(note))

    def _discover_main(self) -> Iterator[dict]:
        path = self.catalogue_path()

        def decide(code: str) -> str:
            if code in GEOID_HELDOUT:
                return "skip"                        # the held-out tree is their source
            if self.sealed.geoid_sealed(code) or not self.main_code_known(code):
                return "sealed"                      # unknown GEOID-X membership: metadata only (fail closed)
            return "open"
        rows, counts = read_catalogue(path, decide)
        self.log.info(f"geoid: catalogue {path.name}: {counts.get('rows', 0)} rows, {counts.get('open', 0)} open, "
                      f"{counts.get('sealed', 0)} sealed (metadata only), {counts.get('skip', 0)} skipped (held-out "
                      f"codes or uncoded: {counts.get('uncoded', 0) + counts.get('conflicting_codes', 0)})")
        if self.main_aois():
            self.log.info(f"geoid: main-tree images: {self.main_tree_layout()}")
        else:
            self.log.warning(f"geoid: no extracted main-tree images (local_images = 0): {self.main_tree_layout()}")
        groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for row in rows:
            sealed = row["status"] == "sealed"
            try:
                row["aoi"] = aoi_id(row.get("tile_id"))
                row["box"] = geometry_box(row.get("geometry"))
                if row["box"] is None:
                    raise ValueError("catalogue row without geometry")
                if not re.fullmatch(r"\d+", row["aoi"]):
                    raise ValueError(f"catalogue tile_id shaped {shape_of(row['aoi'])!r} is not an AOI number")
            except Exception as error:  # noqa: BLE001 - per-row failure: recorded
                self.record_error(f"catalogue row {row['row']}", error, sealed=sealed)
                continue
            groups[(row["code"], row["aoi"])].append(row)
        emitted = with_images = with_labels = 0
        for (code, aoi), members in sorted(groups.items(), key=lambda kv: (int(kv[0][0][4:]), int(kv[0][1]))):
            members.sort(key=lambda m: (-m["box"][3], m["box"][0], m["box"][1], m["box"][2], m["row"]))
            for k, member in enumerate(members):
                sealed = member["status"] == "sealed"
                try:
                    out = list(self._main_rows(code, aoi, k, member, sealed))
                except Exception as error:  # noqa: BLE001 - per-row failure: recorded
                    self.record_error(f"{code}-{aoi}-c{k}", error, sealed=sealed)
                    continue
                emitted += len(out)
                if out and not sealed:
                    flags = parse_note(out[0].get("note"))
                    with_images += len(out) * (flags.get("local_images") == "1")
                    with_labels += len(out) * (flags.get("local_labels") == "1")
                yield from out
        self.log.info(f"geoid: main tree {len(groups)} AOIs, {emitted} sub-tiles; unsealed sub-tiles with local "
                      f"images {with_images}, with local labels too {with_labels} (the pilot needs both)")

    def _catalogue_grid(self, member: Mapping) -> tuple[Grid, bool]:
        """The 10 m grid of a catalogue tile: its geometry vertices projected to utm_crs, snapped to 10 m (exactly
        corpus.geoid.tile_px = 1024 px when within 2 %)."""
        crs = crs_text(member.get("utm_crs"))
        xs, ys = geometry_points(member.get("geometry"))
        px, py = transform_points("EPSG:4326", crs, xs, ys)
        x0, x1 = round(float(px.min()) / RES_M) * RES_M, round(float(px.max()) / RES_M) * RES_M
        y0, y1 = round(float(py.min()) / RES_M) * RES_M, round(float(py.max()) / RES_M) * RES_M
        width, height = int(round((x1 - x0) / RES_M)), int(round((y1 - y0) / RES_M))
        size = int(self.option("tile_px", TILE_PX))
        exact = abs(width - size) <= 0.02 * size and abs(height - size) <= 0.02 * size
        if exact:
            width = height = size
            x1, y0 = x0 + size * RES_M, y1 - size * RES_M
        if width < self.sub or height < self.sub:
            raise ValueError(f"catalogue tile of {width} x {height} px is smaller than one sub-tile")
        return Grid(crs, (RES_M, 0.0, x0, 0.0, -RES_M, y1), width, height), not exact

    def _main_rows(self, code: str, aoi: str, k: int, member: Mapping, sealed: bool) -> Iterator[dict]:
        grid, approx = self._catalogue_grid(member)
        day = day_of(member.get("event_time"), "event_time")
        local = self.match_local(code, aoi, footprint_of(grid))
        local_labels = 0 if sealed or local is None else int(self.label_path(local) is not None)
        if local is not None:               # the matched image names its post SAR acquisition (file name)
            post_date, source, pre_dates = local.post_date, "file_name", [d for d, _ in local.pre]
        else:                               # the catalogue only: event_time, an approximate anchor
            post_date, source, pre_dates = day.isoformat() if day else "", "event_time" if day else "unknown", []
        note = {"tree": "main", "local_images": int(local is not None), "local_labels": local_labels,
                "local_tile": local.tile if local is not None else "", "local_split": local.split if local else "",
                "post_date_source": source, "post_time": local.post_time if local is not None else "",
                "event_time": day.isoformat() if day else "", "grid": "approx" if approx else "",
                "geoid_cluster": cluster_of(member.get("cluster_id")) or ""}
        if not sealed:
            label_day = day_of(member.get("delineation_time_post"), "delineation_time_post")
            note["delineation_post"] = label_day.isoformat() if label_day else ""
        header_grid = HeaderGrid.of(grid)
        for r, c in self.subtiles(header_grid):
            sub = window_grid(header_grid, (r * self.sub, c * self.sub, self.sub, self.sub)).to_grid()
            yield self.row(f"{code}-{aoi}-c{k}_r{r}c{c}", grid=sub, part="main", event_id=f"geoid:{code}",
                           emsr=code, aoi=f"{code}-{aoi}", post_date=post_date, pre_dates=pre_dates, note=note)

    def match_local(self, code: str, aoi: str, box: Sequence[float], *, minimum: float | None = None
                    ) -> LocalTile | None:
        """The local main-tree image tile covering `box` best (share of the box covered >= corpus.geoid.match_share,
        default 0.5), or None."""
        name = aoi_key(f"{code}-{aoi}")
        found = self.main_aois().get(name, [])
        if len(found) > 1:
            raise ValueError(f"AOI {name if not self.sealed.geoid_sealed(code) else '<sealed>'} appears under "
                             f"{len(found)} split folders of the main tree")
        if not found:
            return None
        split, folder = found[0]
        minimum = float(self.option("match_share", 0.5) if minimum is None else minimum)
        area = box_area(box)
        best, share = None, 0.0
        for tile in self.local_tiles(folder, split):
            covered = box_overlap(box, tile.lonlat) / area if area > 0 else 0.0
            if covered > share:
                best, share = tile, covered
        return best if share >= minimum else None

    # -------------------------------------------------------------- one tile
    def _main_location_checks(self, row: Mapping, tile: LocalTile, window) -> dict:
        """Validate one fixed source/window; no source search and no raster pixels."""
        h, w = tile.grid.shape
        if window[0] + window[2] > h or window[1] + window[3] > w:
            raise ValueError(f"{row['tile_id']}: window {window} outside the {h} x {w} image")
        grid = row_grid(row)
        offset, share = catalogue_agreement(window_grid(tile.grid, window), grid)
        if not math.isfinite(offset) or not math.isfinite(share):
            raise ValueError(f"{row['tile_id']}: non-finite catalogue/source geometry; refusing")
        checks = {"catalogue_offset_px": offset, "catalogue_share": share}
        limit = float(self.option("match_max_offset_px", 32))
        if _same_crs(grid.crs, tile.grid.crs):
            if offset > limit:
                raise ValueError(f"{row['tile_id']}: matched image quadrant lies {offset:.1f} px from the "
                                 f"catalogue tile (limit {limit}); refusing")
        else:
            checks["catalogue_crs"] = f"{grid.crs} (image {tile.grid.crs})"
            minimum = float(self.option("match_window_share", 0.5))
            if share < minimum:
                raise ValueError(f"{row['tile_id']}: the matched image quadrant ({tile.grid.crs}) covers "
                                 f"{share:.2f} of the catalogue sub-tile ({grid.crs}; minimum {minimum}); "
                                 "refusing")
        return checks

    def _recorded_provenance(self, row: Mapping, tile: LocalTile) -> tuple[bool, str]:
        """Whether a header-only source agrees with the frozen discovery identity and acquisition metadata."""
        note = parse_note(row.get("note"))
        key = KEY.match(str(row.get("native_id") or ""))
        if key is None or not key.group("cat"):
            return False, "not a catalogue sub-tile"
        name = note.get("local_tile", "")
        expected_aoi = aoi_key(f"{key.group('code')}-{key.group('aoi')}")
        if not TILE_NAME.fullmatch(name) or aoi_key(name.rsplit("-", 1)[0]) != expected_aoi:
            return False, "recorded source missing or outside the row AOI"
        if tile.tile != name or aoi_key(tile.aoi_dir.name) != expected_aoi:
            return False, "source is not the recorded source in the same AOI"
        if tile.split != note.get("local_split", ""):
            return False, "source split differs from the recorded split"
        if note.get("post_date_source") != "file_name" or not row.get("post_date"):
            return False, "recorded post acquisition is not an explicit source-file date"
        if tile.post_date != str(row["post_date"]):
            return False, "post acquisition date differs from the recorded date"
        if note.get("post_time") and tile.post_time != note["post_time"]:
            return False, "post acquisition time differs from the recorded time"
        before = row.get("pre_dates", "")
        dates = list(before) if isinstance(before, (tuple, list)) else [d for d in str(before or "").split(";") if d]
        if [d for d, _ in tile.pre] != dates:
            return False, "pre acquisition dates differ from the recorded dates"
        return True, "frozen source, AOI, split and acquisition metadata agree"

    def _recorded_recovery(self, row: Mapping, rejected: LocalTile, window) -> tuple[LocalTile, dict] | None:
        """Try only the frozen parent source after a failed selection; never change the window or thresholds."""
        note = parse_note(row.get("note"))
        name = note.get("local_tile", "")
        if not name or name == rejected.tile:
            return None
        key = KEY.match(str(row.get("native_id") or ""))
        aoi = aoi_key(f"{key.group('code')}-{key.group('aoi')}")
        folders = self.main_aois().get(aoi, [])
        if len(folders) != 1:
            return None
        split, folder = folders[0]
        found = [tile for tile in self.local_tiles(folder, split) if tile.tile == name]
        if len(found) != 1 or not self._recorded_provenance(row, found[0])[0]:
            return None
        try:
            checks = self._main_location_checks(row, found[0], window)
        except ValueError:
            return None
        checks["catalogue_recovery"] = {"rule": "frozen_parent_source_same_window",
                                          "from_source": rejected.tile, "to_source": found[0].tile}
        return found[0], checks

    def diagnose_location(self, row: Mapping) -> dict:
        """Report source/quadrant geometry from SAR headers only; does not build layers or inspect labels.

        The caller must enforce its development scope before invoking this API. Other quadrants are diagnostic
        information only: locate() can recover only the recorded source with the original ordinal window.
        """
        self.check_row(row)
        key = KEY.match(str(row.get("native_id") or ""))
        if key is None or not key.group("cat"):
            raise ValueError("location diagnostics require a GEOID catalogue sub-tile")
        if not self.main_enabled:
            raise ValueError("GEOID main tree disabled (corpus.geoid_main: false)")
        note, candidates = parse_note(row.get("note")), []
        result = {"recorded_local_tile": note.get("local_tile", ""), "legacy_selected_tile": None,
                  "catalogue_grid": row_grid(row).to_dict(), "candidates": candidates, "reader_errors": [],
                  "thresholds": {"match_share": float(self.option("match_share", .5)),
                                 "match_max_offset_px": float(self.option("match_max_offset_px", 32)),
                                 "match_window_share": float(self.option("match_window_share", .5))},
                  "share_estimator": {"samples_per_axis": 9, "points": 81,
                                      "method": "regular 9x9 interior sample centres projected to source CRS; not exact polygon area"}}
        code, aoi = key.group("code"), key.group("aoi")
        wanted = (int(key.group("r")), int(key.group("c")))
        name = aoi_key(f"{code}-{aoi}")
        try:
            folders = self.main_aois().get(name, [])
            if len(folders) > 1:
                raise ValueError(f"AOI {name} appears under {len(folders)} split folders of the main tree")
            grid = row_grid(row)
            legacy = self.match_local(code, aoi, footprint_of(grid))
            result["legacy_selected_tile"] = legacy.tile if legacy else None
            for split, folder in folders:
                for tile in self.local_tiles(folder, split):
                    provenance, reason = self._recorded_provenance(row, tile)
                    quadrants = set(self.subtiles(tile.grid)) | {wanted}
                    for r, c in sorted(quadrants):
                        window = (r * self.sub, c * self.sub, self.sub, self.sub)
                        entry = {"source_tile": tile.tile, "post_date": tile.post_date,
                                 "post_time": tile.post_time, "pre_dates": [d for d, _ in tile.pre],
                                 "source_crs": tile.grid.crs, "source_grid": tile.grid.to_grid().to_dict(),
                                 "split": tile.split, "r": r, "c": c,
                                 "same_ordinal": (r, c) == wanted, "source_provenance": provenance,
                                 "provenance_reason": reason, "offset_px": None, "share": None,
                                 "passes_geometry": False}
                        try:
                            offset, share = catalogue_agreement(window_grid(tile.grid, window), grid)
                            entry.update(offset_px=offset if math.isfinite(offset) else None,
                                         share=share if math.isfinite(share) else None)
                            self._main_location_checks(row, tile, window)
                            entry["passes_geometry"] = True
                        except Exception as error:  # noqa: BLE001 - diagnostic records header/geometry failure
                            entry["error"] = f"{type(error).__name__}: {error}"
                        candidates.append(entry)
            tile, window, checks = self.locate(row)
            result["location"] = {"status": "ok", "selected_tile": tile.tile,
                                  "window": list(window), "checks": checks}
        except Exception as error:  # noqa: BLE001 - diagnostics must explain a normal locate refusal
            result["location"] = {"status": "refused", "error": f"{type(error).__name__}: {error}"}
        result["reader_errors"] = [dict(e) for e in self.errors if str(e.get("unit", "")).startswith(name + "/")]
        return result

    def locate(self, row: Mapping) -> tuple[LocalTile, tuple[int, int, int, int], dict]:
        """(image tile, pixel window, checks) of a row's sub-tile; main rows are matched to local images again."""
        key = KEY.match(str(row.get("native_id") or ""))
        if key is None:
            raise ValueError(f"{row.get('tile_id')}: not a GEOID sub-tile key")
        r, c = int(key.group("r")), int(key.group("c"))
        window = (r * self.sub, c * self.sub, self.sub, self.sub)
        checks: dict = {}
        if key.group("cat"):
            if not self.main_enabled:
                raise ValueError(f"{row['tile_id']}: GEOID main tree disabled (corpus.geoid_main: false)")
            grid = row_grid(row)
            tile = self.match_local(key.group("code"), key.group("aoi"), footprint_of(grid))
            if tile is None:
                raise FileNotFoundError(f"{row['tile_id']}: no extracted main-tree image covers this sub-tile "
                                        f"(raw_root geoid_main {self.main_root})")
            try:
                checks = self._main_location_checks(row, tile, window)
            except ValueError:
                recovered = self._recorded_recovery(row, tile, window)
                if recovered is None:
                    raise
                tile, checks = recovered
        else:
            aoi = self.heldout_aois().get(aoi_key(f"{key.group('code')}-{key.group('aoi')}"))
            tiles = {t.tile: t for t in self.local_tiles(aoi)} if aoi is not None else {}
            tile = tiles.get(key.group("tile"))
            if tile is None:
                raise FileNotFoundError(f"{row['tile_id']}: tile not found in the held-out tree")
        h, w = tile.grid.shape
        if window[0] + window[2] > h or window[1] + window[3] > w:
            raise ValueError(f"{row['tile_id']}: window {window} outside the {h} x {w} image")
        return tile, window, checks

    def _stream(self, paths: Sequence[Path], window, reference: HeaderGrid, where: str, role: str,
                checks: dict) -> tuple[np.ndarray, np.ndarray]:
        rasters = [read_raster(p, window=window) for p in paths]
        check_stack(where, reference, [r.grid for r in rasters], role, checks)
        data = np.concatenate([r.data for r in rasters], -1)
        if data.shape[-1] < 2:
            raise ValueError(f"{where}: {role} holds one polarisation only ({[p.name for p in paths]})")
        data = data[..., :2]
        valid = np.logical_and.reduce([r.explicit_valid for r in rasters]) & np.isfinite(data).all(-1) \
            & (data > 0).all(-1)
        cap = self.option("sar_max_linear", None)
        if cap is not None:
            above = valid & ~(data <= float(cap)).all(-1)
            checks[f"{role}_above_cap_px"] = int(above.sum())
            valid &= ~above
        return power_to_db(np.moveaxis(data, -1, 0), valid), valid

    def load_inputs(self, row: Mapping) -> NativeInputs:
        """Post and pre SAR (linear power -> dB) through the sub-tile window; never labels or validity."""
        where = self.check_row(row)
        tile, window, checks = self.locate(row)
        reference = window_grid(tile.grid, window)
        post, post_valid = self._stream(tile.post, window, reference, where, "post", checks)
        pre, dates = [], []
        for when, paths in tile.pre:
            data, _ = self._stream(paths, window, reference, where, "pre", checks)
            pre.append(data)
            dates.append(when)
        size = self.sub
        meta = {"files": {"post": [str(p) for p in tile.post], "pre": [str(p) for _, ps in tile.pre for p in ps]},
                "checks": checks, "notes": {"tile": tile.tile, "window": list(window), "units": "linear_power_to_db",
                                            **tile.notes},
                "valid_fraction": fraction(post_valid)}
        return NativeInputs(grid=reference.to_grid(), post=post,
                            pre=np.stack(pre) if pre else np.zeros((0, 2, size, size), np.float32),
                            post_date=tile.post_date, pre_dates=dates, extra={}, meta=meta)

    # -------------------------------------------------------------- labels
    def sealed_reason(self, row: Mapping) -> str | None:
        """Reserved, GEOID-X test and Kuro TEST codes; main rows whose GEOID-X membership is unknown (no freeze, no
        split record, or an activation the freeze does not hold) or with the main tree off."""
        key = KEY.match(str(row.get("native_id") or ""))
        if key is None:
            return "not a GEOID sub-tile key"
        main = bool(key.group("cat"))
        try:
            self.main_test_codes()
        except ConfigError:
            if main:
                return "GEOID-X test part unknown (no freeze, no split record): the test part cannot be excluded"
        if self.sealed.geoid_sealed(key.group("code")):
            return "GEOID sealed activation (reserved, GEOID-X test or Kuro TEST)"
        if main and not self.main_code_known(key.group("code")):
            return "GEOID activation outside the freeze: its GEOID-X membership is unknown"
        if main and not self.main_enabled:
            return "GEOID main tree disabled (corpus.geoid_main: false)"
        return None

    def _decode_labels(self, row: Mapping) -> NativeLabels:
        where = str(row["tile_id"])
        tile, window, checks = self.locate(row)
        label_path = self.label_path(tile, access_checked=True)       # load_labels checked access first
        if label_path is None:
            raise FileNotFoundError(f"{where}: no label raster for tile {tile.tile}")
        reference = tile.grid
        label_grid = raster_grid(label_path)
        if label_grid is None:
            raise ValueError(f"{where}: label raster without georeference")
        check_stack(where, reference, [label_grid], "label", checks)
        raw = read_codes(label_path, window=window)
        label, counts = decode_labels(raw, self.label_codes(LABEL_CODES), f"geoid/{where}")
        validity_path = self.validity_path(tile)
        invalid = 0
        if validity_path is not None:
            validity_grid = raster_grid(validity_path)
            if validity_grid is None:
                raise ValueError(f"{where}: validity raster without georeference")
            check_stack(where, reference, [validity_grid], "validity", checks)
            bad = read_band(validity_path, window=window) <= 0
            invalid = int(bad.sum())
            label[bad] = UNKNOWN
        return NativeLabels(label=label, label_alt=None, asserts=self.asserts, label_source=self.label_source,
                            meta={"code_counts": counts, "checks": checks, "invalid_pixels": invalid,
                                  "files": {"label": str(label_path),
                                            "validity": str(validity_path) if validity_path else ""}})
