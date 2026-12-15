"""The reader contract: native inputs and labels of one tile, the sealed-code record and the base class of every
dataset reader.

A reader turns one raw archive into (a) manifest rows (`discover`, metadata only, never a label), (b) the native SAR
of one tile (`load_inputs`) and (c) its native labels (`load_labels`). Labels are decoded only after the label guard
of the frozen manifest allowed the tile (`guard.check` runs before any label file is opened) and never for a sealed
row (Kuro Siwo official TEST, GEOID reserved activations, the GEOID-X test part, ImpactMesh tiles of name-only codes),
even when the guard would allow it: the only exception is the one sealed read (a SealedSession covering the tile).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

from ...config import LocalPaths, get
from ...console import get_logger
from ...geo import Grid, continent_of, transform_bounds
from ...native import raise_if_environment
from ...schema import ASSERTS, DRY, MANIFEST_COLUMNS, NEW, OLD, UNKNOWN, WATER, dataset_of, tile_id
from ...store import SealedAccessError

# ------------------------------------------------------------------ facts (label-free metadata)
# Kuro Siwo official TEST activations (actid -> catalogue ref_date). Source: TRACE-Flood
# configs/datasets/kurosiwo_events.csv (official_role test; Kuro Siwo catalogue, MIT, commit 4347ed1).
KURO_TEST_ACTIVATIONS = {"1111013": "2017-05-03", "205": "2017-05-24", "277": "2018-03-27", "321": "2018-10-06",
                         "1111007": "2019-09-17", "411": "2019-11-23", "445": "2020-06-26", "1111002": "2020-09-14",
                         "561": "2022-01-24", "562": "2022-01-29"}
# GEOID-Flood held-out activations. Source: TRACE-Flood prepare/sources.py GEOID_RESERVED and geoidx.py
# GEOID_DEVELOPMENT (reserved: never read; development: exposed).
GEOID_RESERVED = ("EMSR858", "EMSR861", "EMSR864", "EMSR866", "EMSR868", "EMSR870")
GEOID_HELDOUT_OPEN = ("EMSR857", "EMSR865", "EMSR871")
GEOID_HELDOUT = tuple(sorted(GEOID_RESERVED + GEOID_HELDOUT_OPEN))
CEMS_CODE_LIMIT = 1_000_000              # Kuro Siwo actids >= 1e6 are not CEMS activation codes
_CODE = re.compile(r"^(?:EMSR)?0*(\d+)$", re.IGNORECASE)


def emsr_code(value: Any) -> str:
    """'EMSR<n>' (leading zeros dropped) of 'EMSR0151', '151' or 151; ValueError for anything else."""
    text = str(value).strip()
    if isinstance(value, float) and value.is_integer():
        text = str(int(value))
    match = _CODE.match(text)
    if not match:
        raise ValueError(f"not an activation code: {text[:24]!r}")
    return f"EMSR{int(match.group(1))}"


def _codes(values: Iterable[Any] | None) -> frozenset[str]:
    return frozenset(emsr_code(v) for v in (values or ()))


@dataclass(frozen=True)
class SealedCodes:
    """What stays sealed, decided from identifiers alone (exposure.yaml is the authority; `defaults()` holds the
    registered facts above).

    kuro_test_split       Kuro Siwo rows whose official split equals it are sealed (inputs only, never labels)
    kuro_test_codes       EMSR codes of the Kuro TEST activations (other datasets annotate the same events)
    impactmesh_name_only  ImpactMesh activations whose tiles get metadata from their NAME only (no tar member opened)
    geoid_reserved        GEOID held-out reserved activations (header-only metadata, labels and validity never opened)
    geoid_main_test       the GEOID-X test part (exposure.geoidx_test: split record or freeze; never printed)
    name_only_dates       optional ISO post date per name-only code (catalogue dates from exposure.yaml)
    """
    kuro_test_split: str = "test"
    kuro_test_codes: frozenset = frozenset()
    impactmesh_name_only: frozenset = frozenset()
    geoid_reserved: frozenset = frozenset(GEOID_RESERVED)
    geoid_main_test: frozenset = frozenset()
    name_only_dates: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        split = str(self.kuro_test_split or "").strip().lower()
        if not split:
            raise ValueError("SealedCodes.kuro_test_split must name the sealed official split")
        object.__setattr__(self, "kuro_test_split", split)
        for name in ("kuro_test_codes", "impactmesh_name_only", "geoid_reserved", "geoid_main_test"):
            object.__setattr__(self, name, _codes(getattr(self, name)))
        object.__setattr__(self, "name_only_dates",
                           {emsr_code(k): str(v or "")[:10] for k, v in dict(self.name_only_dates or {}).items()})

    @classmethod
    def defaults(cls) -> "SealedCodes":
        """The registered facts: Kuro TEST codes (actid < 1e6) and the GEOID reserved codes are name-only in
        ImpactMesh; their catalogue dates date the name-only rows."""
        kuro = {f"EMSR{a}": d for a, d in KURO_TEST_ACTIVATIONS.items() if int(a) < CEMS_CODE_LIMIT}
        return cls(kuro_test_codes=frozenset(kuro), impactmesh_name_only=frozenset(kuro) | frozenset(GEOID_RESERVED),
                   name_only_dates=kuro)

    @classmethod
    def from_mapping(cls, data: Mapping | None) -> "SealedCodes":
        """From a plain mapping (e.g. a block of exposure.yaml); missing keys keep `defaults()`."""
        base = cls.defaults()
        data = dict(data or {})
        unknown = sorted(set(data) - {"kuro_test_split", "kuro_test_codes", "impactmesh_name_only",
                                       "geoid_reserved", "geoid_main_test", "name_only_dates"})
        if unknown:
            raise ValueError(f"SealedCodes: unknown keys {unknown}")
        return replace(base, **data)

    def is_kuro_test(self, split: Any) -> bool:
        """Whether a Kuro Siwo official split value is the sealed one (case and spaces ignored)."""
        return str(split if split is not None else "").strip().lower() == self.kuro_test_split

    def im_name_only(self, code: str) -> bool:
        """Whether ImpactMesh tiles of this activation get metadata from their names only."""
        return emsr_code(code) in self.impactmesh_name_only

    def geoid_sealed(self, code: str) -> bool:
        """A GEOID activation whose labels and validity are never opened: reserved, GEOID-X test, Kuro TEST."""
        code = emsr_code(code)
        return code in self.geoid_reserved or code in self.geoid_main_test or code in self.kuro_test_codes

    def with_geoid_main_test(self, codes: Iterable[str]) -> "SealedCodes":
        """A copy whose GEOID-X test part is `codes`."""
        return replace(self, geoid_main_test=frozenset(codes))

    def describe(self) -> dict:
        """Counts only (sealed lists are never printed)."""
        return {"kuro_test_split": self.kuro_test_split, "kuro_test_codes": len(self.kuro_test_codes),
                "impactmesh_name_only": len(self.impactmesh_name_only), "geoid_reserved": len(self.geoid_reserved),
                "geoid_main_test": len(self.geoid_main_test), "name_only_dates": len(self.name_only_dates)}


# ------------------------------------------------------------------ native arrays
DON_CODES = frozenset({DRY, OLD, NEW, WATER, UNKNOWN})
DW_CODES = frozenset({DRY, WATER, UNKNOWN})


@dataclass
class NativeInputs:
    """The native SAR of one tile, as read (never resampled)."""
    grid: Grid                    # native grid of the arrays below
    post: np.ndarray              # (2,H,W) float32 dB [VV,VH], NaN invalid
    pre: np.ndarray               # (P,2,H,W) float32 dB (P may be 0), NaN invalid, oldest first
    post_date: str                # ISO date or ''
    pre_dates: list[str]          # one ISO date (or '') per pre acquisition
    extra: dict[str, np.ndarray] = field(default_factory=dict)   # 'dem' (H,W) m NaN invalid; 'post2' (2,H,W)
    meta: dict = field(default_factory=dict)                     # files, checks (grid offsets), notes

    def __post_init__(self) -> None:
        h, w = self.grid.shape
        self.post = np.asarray(self.post, np.float32)
        if self.post.shape != (2, h, w):
            raise ValueError(f"NativeInputs.post of shape {self.post.shape}, expected {(2, h, w)}")
        pre = np.asarray(self.pre, np.float32)
        self.pre = pre.reshape(0, 2, h, w) if pre.size == 0 else pre
        if self.pre.ndim != 4 or self.pre.shape[1:] != (2, h, w):
            raise ValueError(f"NativeInputs.pre of shape {self.pre.shape}, expected (P, 2, {h}, {w})")
        self.pre_dates = [str(d or "") for d in self.pre_dates]
        if len(self.pre_dates) != self.pre.shape[0]:
            raise ValueError(f"NativeInputs: {len(self.pre_dates)} pre dates for {self.pre.shape[0]} pre images")
        for key, value in self.extra.items():
            if np.asarray(value).shape[-2:] != (h, w):
                raise ValueError(f"NativeInputs.extra[{key!r}] of shape {np.asarray(value).shape} off the grid")

    @property
    def valid(self) -> np.ndarray:
        """Post-event validity (both polarisations finite)."""
        return np.isfinite(self.post).all(axis=0)


@dataclass
class NativeLabels:
    """The native labels of one tile in schema codes (DRY 0, OLD 1, NEW 2, WATER 3, UNKNOWN 255)."""
    label: np.ndarray             # (H,W) uint8 schema codes
    label_alt: np.ndarray | None  # C2S-MS S2-side water labels (DRY/WATER/UNKNOWN), else None
    asserts: str                  # 'DON' | 'DW'
    label_source: str
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.asserts not in ASSERTS:
            raise ValueError(f"NativeLabels.asserts {self.asserts!r} not in {ASSERTS}")
        allowed = DON_CODES if self.asserts == "DON" else DW_CODES
        self.label = _schema_codes(self.label, allowed, "label")
        if self.label_alt is not None:
            self.label_alt = _schema_codes(self.label_alt, DW_CODES, "label_alt")
            if self.label_alt.shape != self.label.shape:
                raise ValueError(f"label_alt of shape {self.label_alt.shape} differs from label {self.label.shape}")


def _schema_codes(array: np.ndarray, allowed: frozenset, name: str) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim != 2:
        raise ValueError(f"NativeLabels.{name} must be (H, W), got {array.shape}")
    if array.dtype != np.uint8:
        raise ValueError(f"NativeLabels.{name} must be uint8 schema codes, got {array.dtype}")
    bad = sorted(set(np.unique(array).tolist()) - set(allowed))
    if bad:
        raise ValueError(f"NativeLabels.{name} holds codes {bad} outside {sorted(allowed)}")
    return array


# ------------------------------------------------------------------ manifest row helpers
def format_transform(transform: Sequence[float]) -> str:
    """Six affine numbers (a, b, c, d, e, f) joined by ';' (schema column 'transform')."""
    values = [float(v) for v in tuple(transform)[:6]]
    if len(values) != 6 or not all(math.isfinite(v) for v in values):
        raise ValueError(f"transform {transform!r} is not six finite numbers")
    return ";".join(repr(v) for v in values)


def parse_transform(text: Any) -> tuple[float, ...]:
    """Six affine numbers from the manifest text (or a sequence)."""
    if isinstance(text, (list, tuple)):
        values = [float(v) for v in text]
    else:
        values = [float(v) for v in str(text).split(";") if v.strip()]
    if len(values) != 6:
        raise ValueError(f"transform {text!r}: expected six numbers joined by ';'")
    return tuple(values)


def row_grid(row: Mapping) -> Grid:
    """The native grid a manifest row records (crs, transform, width, height)."""
    return Grid(str(row["crs"]), parse_transform(row["transform"]), int(float(row["width"])),
                int(float(row["height"])))


_NOTE_SEPARATORS = re.compile(r"[;=,\s]+")


def format_note(items: Mapping[str, Any]) -> str:
    """'key=value;key=value' (keys sorted, empty values left out). Separators inside values (';', '=', ',' and
    white space) become '_', so ingest.note_flags reads every item back. A key 'EXCLUDED' marks an unusable row."""
    parts = []
    for key in sorted(items):
        value = items[key]
        if value is None or value == "":
            continue
        if not re.fullmatch(r"[A-Za-z0-9_.:-]+", str(key)):
            raise ValueError(f"note key {key!r} must be a plain word")
        text = _NOTE_SEPARATORS.sub("_", str(value)).strip("_") or "_"
        parts.append(f"{key}={text}")
    return ";".join(parts)


def parse_note(text: Any) -> dict[str, str]:
    """The items of a note written by format_note (a bare word maps to '')."""
    out = {}
    for part in str(text or "").split(";"):
        if "=" in part:
            key, value = part.split("=", 1)
            out[key.strip()] = value.strip()
        elif part.strip():
            out[part.strip()] = ""
    return out


def iso_day(value: Any) -> str:
    """'YYYY-MM-DD' of an ISO date or timestamp ('' when missing or not a date)."""
    import datetime
    text = str(value).strip() if value is not None else ""
    if text.lower() in ("", "nan", "nat", "none", "null"):
        return ""
    try:
        return datetime.date.fromisoformat(text[:10]).isoformat()
    except ValueError:
        return ""


def ground_resolution_m(grid: Grid) -> float:
    """Nominal ground pixel size in metres: Web Mercator units scaled by cos(latitude); degrees at 111.32 km."""
    from pyproj import CRS
    crs = CRS.from_user_input(grid.crs)
    rx, ry = grid.res
    if crs.is_geographic:
        lat = (grid.bounds[1] + grid.bounds[3]) / 2.0
        return float(math.sqrt(rx * math.cos(math.radians(lat)) * ry) * 111320.0)
    if crs.to_epsg() in (3857, 900913):
        _, lat0, _, lat1 = grid.lonlat_bounds()
        return float(math.sqrt(rx * ry) * math.cos(math.radians((lat0 + lat1) / 2.0)))
    return float(math.sqrt(rx * ry))


def lonlat_fields(box: Sequence[float]) -> dict:
    """minlon/minlat/maxlon/maxlat, centre and continent of a lon/lat box."""
    x0, y0, x1, y1 = (float(v) for v in box)
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or x1 < x0 or y1 < y0:
        raise ValueError(f"footprint {box!r} is not a finite lon/lat box")
    lon, lat = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    return {"minlon": x0, "minlat": y0, "maxlon": x1, "maxlat": y1, "lon": lon, "lat": lat,
            "continent": continent_of(lon, lat)}


def footprint_of(grid: Grid) -> tuple[float, float, float, float]:
    """The lon/lat box (minlon, minlat, maxlon, maxlat) of a grid."""
    if grid.crs.upper() in ("EPSG:4326", "OGC:CRS84"):
        return grid.bounds
    return transform_bounds(grid.crs, "EPSG:4326", grid.bounds)


def manifest_row(dataset: str, native_id: str, *, grid: Grid, footprint: Sequence[float] | None = None,
                 res_m: float | None = None, asserts: str, label_source: str, **values: Any) -> dict:
    """A complete manifest row (every schema.MANIFEST_COLUMNS key; exposure left '' for ingest)."""
    unknown = sorted(set(values) - set(MANIFEST_COLUMNS))
    if unknown:
        raise ValueError(f"manifest_row: unknown columns {unknown}")
    row = {c: "" for c in MANIFEST_COLUMNS}
    row.update({k: ("" if v is None else v) for k, v in values.items()})
    row.update({"tile_id": tile_id(dataset, native_id), "dataset": dataset, "native_id": native_id,
                "crs": grid.crs, "transform": format_transform(grid.transform), "width": int(grid.width),
                "height": int(grid.height), "asserts": asserts, "label_source": label_source, "exposure": ""})
    row["res_m"] = round(float(res_m if res_m is not None else ground_resolution_m(grid)), 4)
    row.update(lonlat_fields(footprint if footprint is not None else footprint_of(grid)))
    for key in ("pre_dates", "s1_products"):
        if isinstance(row[key], (list, tuple)):
            row[key] = ";".join(str(v) for v in row[key] if v)
    if isinstance(row["note"], Mapping):
        row["note"] = format_note(row["note"])
    return row


# ------------------------------------------------------------------ the base class
class Reader:
    """One raw archive. Subclasses set `dataset`, `asserts`, `label_source` and implement `discover`, `load_inputs`
    and `_decode_labels` (and `sealed_reason` when the dataset has sealed rows)."""
    dataset: str = ""
    asserts: str = "DON"
    label_source: str = ""

    def __init__(self, local: LocalPaths, cfg: Mapping | None = None, sealed: SealedCodes | None = None):
        if not self.dataset:
            raise TypeError("Reader subclasses must set `dataset`")
        self.local = local
        self.cfg = dict(cfg or {})
        self.sealed = sealed if sealed is not None else SealedCodes.defaults()
        if not isinstance(self.sealed, SealedCodes):
            raise TypeError(f"sealed must be a SealedCodes, got {type(self.sealed).__name__}")
        self.errors: list[dict] = []          # per-unit discovery failures: {"unit", "error"} (sealed units redacted)
        self.log = get_logger(f"corpus.readers.{self.dataset}")

    # -------------------------------------------------------------- the contract
    def discover(self) -> Iterator[dict]:
        """Manifest rows (schema.MANIFEST_COLUMNS), metadata only; per-unit failures land in `self.errors`."""
        raise NotImplementedError

    def size_hint(self) -> int | None:
        """The number of units `discover` walks when it is known cheaply (progress bars), else None."""
        return None

    def prepare_workers(self, rows: Sequence[Mapping], *, inputs: bool = True, labels: bool = False,
                        sealed_inputs: bool = False) -> None:
        """Work done once in the main process before a build's worker pool starts (on-disk caches, record
        checks), so the workers find it done; nothing by default. Never decodes a label."""

    def load_inputs(self, row: Mapping) -> "NativeInputs":
        """The native SAR of one tile (never labels; sealed rows included unless the dataset forbids it)."""
        raise NotImplementedError

    def load_labels(self, row: Mapping, guard) -> "NativeLabels":
        """The native labels of one tile: the guard decides first, then the sealed rules (defence in depth)."""
        self.check_label_access(row, guard)
        return self._decode_labels(row)

    def _decode_labels(self, row: Mapping) -> "NativeLabels":
        raise NotImplementedError

    def raw_label_source(self, row: Mapping) -> tuple[str, int] | None:
        """(name, bytes) of the tile's raw label file - its path relative to the dataset's raw root, or its archive
        member - found by the reader's own path logic; None without one. Existence and size only: no label file is
        opened or decoded (the measurement seal freezes these identities before the registered read decodes them)."""
        raise NotImplementedError(f"{self.dataset}: no raw label source lookup")

    def sealed_reason(self, row: Mapping) -> str | None:
        """Why this row's labels are sealed whatever the guard says (None when they are not)."""
        return None

    # -------------------------------------------------------------- helpers
    def option(self, key: str, default: Any = None) -> Any:
        """corpus.<dataset>.<key> of the study config."""
        return get(self.cfg, f"corpus.{self.dataset}.{key}", default)

    def label_codes(self, default: Mapping[int, int]) -> dict[int, int]:
        """The raw-code -> schema-code table (overridable by corpus.<dataset>.label_codes; values are checked)."""
        table = self.option("label_codes", None) or default
        out = {int(k): int(v) for k, v in dict(table).items()}
        allowed = DON_CODES if self.asserts == "DON" else DW_CODES
        bad = sorted(set(out.values()) - set(allowed))
        if bad:
            raise ValueError(f"{self.dataset}: label code table maps to {bad}, outside {sorted(allowed)}")
        return out

    def check_row(self, row: Mapping) -> str:
        """The tile id of a row of this dataset, checked against its native id (a mislabelled row is refused)."""
        if row.get("dataset") and row["dataset"] != self.dataset:
            raise ValueError(f"{row.get('tile_id')}: a {row['dataset']} row given to the {self.dataset} reader")
        native = str(row.get("native_id") or "")
        if not native:
            raise ValueError(f"{row.get('tile_id')}: row without native_id")
        tile = str(row.get("tile_id") or "")
        if tile != tile_id(self.dataset, native) or dataset_of(tile) != self.dataset:
            raise SealedAccessError(f"{tile}: tile id does not match native id {native!r} of {self.dataset}; refused")
        return tile

    def check_label_access(self, row: Mapping, guard) -> None:
        """guard.check before anything is opened; then the dataset's sealed rules, which only a SealedSession that
        covers the tile may pass (the one sealed read)."""
        tile = self.check_row(row)
        if guard is None:
            raise SealedAccessError(f"{tile}: label decoding needs a LabelGuard built from the frozen manifest")
        guard.check(tile, f"decode:{self.dataset}")
        reason = self.sealed_reason(row)
        if reason and not _session_covers(guard, tile):
            raise SealedAccessError(f"{tile}: {reason}; its labels are never decoded outside the sealed read")

    def record_error(self, unit: str, error: BaseException, *, sealed: bool = False) -> None:
        """Log and keep one discovery failure; a sealed unit is reported without its name or message. An environment
        failure (a library that cannot load) is raised instead: it would repeat for every unit (obsflood/native.py)."""
        raise_if_environment(error, self.dataset if sealed else f"{self.dataset} {unit}")
        if sealed:
            entry = {"unit": "<sealed>", "error": type(error).__name__}
        else:
            entry = {"unit": str(unit), "error": f"{type(error).__name__}: {error}"[:400]}
        self.errors.append(entry)
        self.log.warning(f"{self.dataset}: skipped {entry['unit']}: {entry['error']}")

    def row(self, native_id: str, *, grid: Grid, **values: Any) -> dict:
        """A complete manifest row of this reader's dataset (manifest_row)."""
        return manifest_row(self.dataset, native_id, grid=grid, asserts=self.asserts,
                            label_source=self.label_source, **values)


def _session_covers(guard, tile: str) -> bool:
    session = getattr(guard, "session", None)
    if session is None:
        return False
    role = getattr(guard, "roles", {}).get(tile)
    return role in tuple(getattr(session, "roles", ())) and bool(session.covers(tile))


def nan_where(data: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """float32 copy with NaN outside `valid` (valid broadcast over leading axes)."""
    out = np.asarray(data, np.float32).copy()
    out[..., ~np.asarray(valid, bool)] = np.nan
    return out
