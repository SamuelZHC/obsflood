"""Kuro Siwo (GEO-Bench-2 tortilla, read through tacoreader 0.5.x).

Rules (dossier kuro; TRACE-Flood prepare/sources.py, sidecars.py, inspect_kurosiwo.py):
- the label-statistic columns `pflood` and `pwater` are dropped right after the table is loaded and never read;
- `tortilla:data_split` is read first and normalised; a missing column or a value outside train / validation / test
  stops discovery (fail closed);
- official TEST rows are metadata only: footprint from row-level geometry columns when present, else the HEADER of
  the `post_event` part (the only part path resolved); `mask` and `invalid_data` of a TEST row are never resolved,
  in discovery or in load_inputs (their SAR validity then comes from the SAR itself: finite and > 0);
- event `kurosiwo:<actid>`, emsr `EMSR<actid>` for actid < 1e6, aoi `<actid>_<aoiid>`, native id
  `k<tortilla:id:05d>`; post date = flood_date (day) unless the row records an acquisition date (none does on the
  real archive), noted as post_date_source;
- inputs: post / pre_event_1 / pre_event_2 linear power -> dB (10 log10 max(P, 1e-6)), valid where invalid_data == 1,
  finite and > 0; pre order pre_event_1 then pre_event_2 (registered archive order) unless dates say otherwise;
  `dem` part as extra['dem'];
- labels: mask codes {0: D, 1: O, 2: N, 3: U}; invalid_data != 1 -> U; TEST refused (defence in depth).
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np

from ...geo import Grid
from ...schema import DRY, NEW, OLD, UNKNOWN
from .base import CEMS_CODE_LIMIT, NativeInputs, NativeLabels, Reader, iso_day, parse_note
from .dates import known_date
from .rasters import (HeaderGrid, check_stack, decode_labels, fraction, header, power_to_db, read_band, read_dem,
                      read_raster)

KUROSIWO_PARTS = ("pre_event_1", "pre_event_2", "post_event", "mask", "invalid_data")
SAR_PARTS = ("post_event", "pre_event_1", "pre_event_2")
DEM_PART = "dem"
LABEL_COLUMNS = ("pflood", "pwater")          # label statistics: dropped, never read
SPLIT_COLUMN = "tortilla:data_split"
SPLITS = ("train", "validation", "test")
MASK_CODES = {0: DRY, 1: OLD, 2: NEW, 3: UNKNOWN}
GEOMETRY_COLUMNS = ("stac:geotransform", "stac:crs", "stac:raster_shape")
ROLES = ("post_event", "pre_event_1", "pre_event_2")


def load_table(path: Path):
    """The tortilla table (tacoreader imported lazily; Kuro Siwo needs tacoreader 0.5.x)."""
    try:
        import tacoreader
    except ImportError as error:
        raise ImportError("Kuro Siwo needs tacoreader 0.5.x: pip install 'tacoreader==0.5.6'") from error
    if not Path(path).exists():
        raise FileNotFoundError(f"Kuro Siwo tortilla {path} not found (paths.raw_datasets.kurosiwo)")
    return tacoreader.load(str(path))


def table_columns(table) -> list[str]:
    """Column names of the tortilla table (pandas columns, else the keys of every row)."""
    columns = getattr(table, "columns", None)
    if columns is not None:
        return [str(c) for c in columns]
    seen: dict[str, None] = {}
    for i in range(len(table)):
        seen.update(dict.fromkeys(str(k) for k in table.iloc[i].keys()))
    return list(seen)


def drop_label_columns(table):
    """Drop pflood / pwater in place (the table object, and its read() method, stay the same)."""
    present = [c for c in LABEL_COLUMNS if c in table_columns(table)]
    if not present:
        return table
    drop = getattr(table, "drop", None)
    if drop is None:
        raise ValueError(f"Kuro Siwo table holds label columns {present} and cannot drop them; refusing")
    try:
        result = drop(columns=present, inplace=True)
    except TypeError:
        result = drop(columns=present)
    table = table if result is None else result
    left = [c for c in LABEL_COLUMNS if c in table_columns(table)]
    if left:
        raise ValueError(f"Kuro Siwo table still holds label columns {left} after dropping them; refusing")
    return table


def column_values(table, name: str) -> list:
    """One column as a list (pandas indexing, else row by row)."""
    try:
        values = table[name]
        return list(values)
    except (TypeError, KeyError, IndexError, AttributeError):
        return [table.iloc[i].get(name) for i in range(len(table))]


def normalise_split(value: Any, where: str) -> str:
    """'train' | 'validation' | 'test'; anything else (missing included) stops discovery (fail closed)."""
    text = "" if value is None or (isinstance(value, float) and math.isnan(value)) else str(value).strip().lower()
    if text not in SPLITS:
        raise ValueError(f"{where}: {SPLIT_COLUMN} value {text[:20]!r} is not one of {SPLITS}; refusing (a sealed "
                         "TEST row could hide behind it)")
    return text


def integer_text(value: Any, what: str) -> str:
    """'497' from 497, 497.0 or '497'; ValueError for a non-integral value."""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    try:
        number = float(str(value).strip())
    except ValueError as error:
        raise ValueError(f"Kuro Siwo {what} {str(value)[:20]!r} is not an integer") from error
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError(f"Kuro Siwo {what} {str(value)[:20]!r} is not an integer")
    return str(int(number))


def aoi_text(value: Any) -> str:
    """The AOI id as text ('01' stays '01'; an integral float loses its '.0')."""
    text = str(value).strip() if value is not None else ""
    if re.fullmatch(r"-?\d+\.0+", text):
        text = text.split(".")[0]
    if not text or text.lower() in ("nan", "none"):
        raise ValueError("Kuro Siwo row without aoiid")
    return text


def sample_id(value: Any) -> str:
    """The native id 'k<tortilla:id:05d>'."""
    return f"k{int(integer_text(value, 'tortilla:id')):05d}"


def acquisition_dates(row, parts=None) -> tuple[dict, dict]:
    """Explicitly recorded acquisition dates per role (sample columns, then part metadata); '' when none."""
    dates, provenance = {}, {}
    for role in ROLES:
        for key in (f"{role}_date", f"{role}_acquisition_date", f"{role}_sensing_date", f"date_{role}"):
            when = known_date(row.get(key))
            if when:
                dates[role], provenance[role] = when, f"sample_metadata:{key}"
                break
        if role not in dates and parts is not None:
            for number in range(len(parts)):
                part = parts.iloc[number]
                if str(part.get("tortilla:id", "")) != role:
                    continue
                for key in ("acquisition_date", "sensing_date", "date"):
                    when = known_date(part.get(key))
                    if when:
                        dates[role], provenance[role] = when, f"part_metadata:{key}"
                        break
        dates.setdefault(role, "")
        provenance.setdefault(role, "unknown")
    return dates, provenance


def _numbers(value: Any) -> list[float] | None:
    if value is None:
        return None
    if isinstance(value, str):
        found = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", value)
        return [float(v) for v in found] if found else None
    try:
        return [float(v) for v in np.asarray(value, dtype=float).ravel()]
    except (TypeError, ValueError):
        return None


def row_geometry(row) -> Grid | None:
    """The sample grid from row-level stac columns (GDAL geotransform or affine, crs, raster shape), else None."""
    crs = row.get("stac:crs")
    gt, shape = _numbers(row.get("stac:geotransform")), _numbers(row.get("stac:raster_shape"))
    if crs is None or not str(crs).strip() or str(crs).lower() == "nan" or gt is None or shape is None:
        return None
    if len(gt) != 6 or len(shape) < 2:
        return None
    if gt[1] > 0 and gt[2] == 0 and gt[4] == 0 and gt[5] < 0:          # GDAL (c, a, b, f, d, e)
        transform = (gt[1], gt[2], gt[0], gt[4], gt[5], gt[3])
    elif gt[0] > 0 and gt[1] == 0 and gt[3] == 0 and gt[4] < 0:        # affine (a, b, c, d, e, f)
        transform = tuple(gt)
    else:
        return None
    height, width = int(shape[-2]), int(shape[-1])
    if height <= 0 or width <= 0:
        return None
    from ...geo import crs_string
    return Grid(crs_string(str(crs).strip()), transform, width, height)


def part_paths(parts, wanted) -> tuple[dict[str, str], list[str]]:
    """({name: path} of the wanted parts only, every part name). Paths of other parts are never resolved."""
    names, paths = [], {}
    for j in range(len(parts)):
        name = str(parts.iloc[j]["tortilla:id"])
        names.append(name)
        if name in wanted:
            if name in paths:
                raise ValueError(f"Kuro Siwo sample: part {name!r} listed twice")
            paths[name] = str(parts.read(j))
    return paths, names


class KuroSiwoReader(Reader):
    """Kuro Siwo GEO-Bench-2 tortilla (module docstring); `table` injects a tacoreader-like table."""
    dataset = "kurosiwo"
    asserts = "DON"
    label_source = "sar_expert"

    def __init__(self, local, cfg=None, sealed=None, *, table=None):
        super().__init__(local, cfg, sealed)
        self._table = drop_label_columns(table) if table is not None else None
        self._splits: list[str] | None = None
        self._positions: dict[str, int] | None = None

    # -------------------------------------------------------------- table
    @property
    def path(self) -> Path:
        return Path(self.local.raw_root("kurosiwo"))

    @property
    def table(self):
        """The tortilla table, loaded once, label columns dropped."""
        if self._table is None:
            self.log.info(f"kurosiwo: loading the tortilla table {self.path}")
            self._table = drop_label_columns(load_table(self.path))
        return self._table

    def splits(self) -> list[str]:
        """Normalised official split of every row, read before any other column (fail closed)."""
        if self._splits is None:
            table = self.table
            if SPLIT_COLUMN not in table_columns(table):
                raise ValueError(f"Kuro Siwo table without {SPLIT_COLUMN}; refusing (TEST rows cannot be told apart)")
            values = column_values(table, SPLIT_COLUMN)
            self._splits = [normalise_split(v, f"Kuro Siwo row {i}") for i, v in enumerate(values)]
        return self._splits

    def positions(self) -> dict[str, int]:
        """Native id -> row position (duplicates refused)."""
        if self._positions is None:
            out: dict[str, int] = {}
            for i, value in enumerate(column_values(self.table, "tortilla:id")):
                sid = sample_id(value)
                if sid in out:
                    raise ValueError(f"Kuro Siwo table: duplicate sample {sid}")
                out[sid] = i
            self._positions = out
        return self._positions

    def position(self, row: Mapping) -> int:
        """The row position of a manifest row (KeyError when the sample is not in the table)."""
        native = str(row.get("native_id") or "")
        index = self.positions().get(native)
        if index is None:
            raise KeyError(f"{row.get('tile_id')}: sample {native!r} not in the Kuro Siwo table")
        return index

    def size_hint(self) -> int | None:
        return len(self.table)

    # -------------------------------------------------------------- discovery
    def discover(self) -> Iterator[dict]:
        """One row per sample; TEST rows metadata only (module docstring)."""
        table = self.table
        splits = self.splits()
        if not len(table):
            raise FileNotFoundError(f"Kuro Siwo: no samples in {self.path}")
        sealed = 0
        for i in range(len(table)):
            test = self.sealed.is_kuro_test(splits[i])
            sealed += test
            try:
                row = self._discover_row(i, splits[i], test)
            except Exception as error:  # noqa: BLE001 - per-sample failure: recorded, discovery continues
                self.record_error(f"row {i}", error)
                continue
            yield row
        self.log.info(f"kurosiwo: {len(table)} samples ({sealed} official TEST: metadata only)")

    def _discover_row(self, i: int, split: str, test: bool) -> dict:
        table = self.table
        r = table.iloc[i]
        sid = sample_id(r.get("tortilla:id"))
        act = integer_text(r.get("actid"), "actid")
        aoi = aoi_text(r.get("aoiid"))
        grid = row_geometry(r)
        parts = None
        if not test:
            # part NAMES only: every required part must exist (no path of a label part is resolved)
            parts = table.read(i)
            _, names = part_paths(parts, ())
            missing = [p for p in KUROSIWO_PARTS if p not in names]
            if missing:
                raise ValueError(f"Kuro Siwo sample {sid}: missing parts {missing}")
        footprint_source = "row_geometry"
        if grid is None:
            parts = parts if parts is not None else table.read(i)
            paths, _ = part_paths(parts, ("post_event",))       # the only part a TEST row ever resolves
            if "post_event" not in paths:
                raise ValueError(f"Kuro Siwo sample {sid}: no post_event part")
            grid = header(paths["post_event"])["grid"].to_grid()
            footprint_source = "post_header"
        dates, sources = acquisition_dates(r, parts)
        flood_day = iso_day(r.get("flood_date"))
        post_date = dates["post_event"] or flood_day
        post_source = sources["post_event"] if dates["post_event"] else ("flood_date" if flood_day else "unknown")
        pre = self.pre_order(dates)
        note = {"post_date_source": post_source, "footprint_source": footprint_source, "flood_date": flood_day,
                "sealed": "official_test_metadata_only" if test else ""}
        return self.row(sid, grid=grid, part=split, event_id=f"kurosiwo:{act}",
                        emsr=f"EMSR{act}" if int(act) < CEMS_CODE_LIMIT else "", aoi=f"{act}_{aoi}",
                        official_split=split, post_date=post_date, pre_dates=[dates[k] for k in pre if dates[k]],
                        note=note)

    @staticmethod
    def pre_order(dates: Mapping[str, str]) -> list[str]:
        """Oldest first: by recorded dates when both are known, else the registered archive order (pre_event_2 is
        the later acquisition)."""
        first, second = dates.get("pre_event_1", ""), dates.get("pre_event_2", "")
        if first and second and second < first:
            return ["pre_event_2", "pre_event_1"]
        return ["pre_event_1", "pre_event_2"]

    # -------------------------------------------------------------- inputs
    def load_inputs(self, row: Mapping) -> NativeInputs:
        """Post and two pre images in dB, validity from invalid_data (from the SAR alone on TEST rows)."""
        tile = self.check_row(row)
        i = self.position(row)
        test = self.sealed.is_kuro_test(self.splits()[i]) or self.sealed.is_kuro_test(row.get("official_split"))
        wanted = SAR_PARTS + (DEM_PART,) + (() if test else ("invalid_data",))
        parts = self.table.read(i)
        paths, _ = part_paths(parts, wanted)
        missing = [p for p in SAR_PARTS if p not in paths]
        if missing:
            raise ValueError(f"{tile}: missing SAR parts {missing}")
        checks: dict = {}
        post = read_raster(paths["post_event"])
        reference = post.grid
        if not reference.crs or reference.transform is None:
            raise ValueError(f"{tile}: post_event part without georeference")
        grid = reference.to_grid()
        if test or "invalid_data" not in paths:
            usable = np.ones(post.shape, bool)
            validity_source = "sar_only" if test else "sar_only_no_invalid_data_part"
        else:
            usable = self._invalid_data(paths["invalid_data"], reference, tile, checks)
            validity_source = "invalid_data"
        streams, fractions = {}, {}
        for role in SAR_PARTS:
            raster = post if role == "post_event" else read_raster(paths[role])
            if role != "post_event":
                check_stack(tile, reference, [raster.grid], role, checks)
            data = np.moveaxis(raster.data, -1, 0)
            if data.shape[0] != 2:
                raise ValueError(f"{tile}: {role} holds {data.shape[0]} bands, expected 2 (VV, VH)")
            valid = usable & np.isfinite(data).all(0) & (data > 0).all(0)
            streams[role] = power_to_db(data, valid)
            fractions[role] = fraction(valid)
        dates, _ = acquisition_dates(self.table.iloc[i], parts)
        order = self.pre_order(dates)
        extra = {}
        if DEM_PART in paths:
            dem, dem_grid = read_dem(paths[DEM_PART])
            check_stack(tile, reference, [dem_grid], "dem", checks)
            extra["dem"] = dem
        meta = {"files": {k: v for k, v in paths.items()}, "checks": checks,
                "notes": {"validity_source": validity_source, "pre_order": order, "units": "linear_power_to_db",
                          "post_date_source": parse_note(row.get("note")).get("post_date_source", "")},
                "valid_fraction": fractions, "band_descriptions": post.descriptions}
        return NativeInputs(grid=grid, post=streams["post_event"], pre=np.stack([streams[k] for k in order]),
                            post_date=str(row.get("post_date") or ""), pre_dates=[dates[k] for k in order],
                            extra=extra, meta=meta)

    @staticmethod
    def _invalid_data(path: str, reference: HeaderGrid, where: str, checks: dict) -> np.ndarray:
        grid = header(path)["grid"]
        check_stack(where, reference, [grid], "invalid_data", checks)
        return read_band(path) == 1

    # -------------------------------------------------------------- labels
    def sealed_reason(self, row: Mapping) -> str | None:
        """Official TEST rows, by the manifest row and by the table's own split."""
        if self.sealed.is_kuro_test(row.get("official_split")):
            return "Kuro Siwo official TEST"
        index = self.positions().get(str(row.get("native_id") or ""))
        if index is None:
            return "sample not in the Kuro Siwo table (its split cannot be verified)"
        if self.sealed.is_kuro_test(self.splits()[index]):
            return "Kuro Siwo official TEST (table split)"
        return None

    def _decode_labels(self, row: Mapping) -> NativeLabels:
        tile = str(row["tile_id"])
        i = self.position(row)
        paths, _ = part_paths(self.table.read(i), ("post_event", "mask", "invalid_data"))
        missing = [p for p in ("post_event", "mask", "invalid_data") if p not in paths]
        if missing:
            raise ValueError(f"{tile}: missing parts {missing}")
        checks: dict = {}
        reference = header(paths["post_event"])["grid"]
        mask_grid = header(paths["mask"])["grid"]
        check_stack(tile, reference, [mask_grid], "mask", checks)
        usable = self._invalid_data(paths["invalid_data"], reference, tile, checks)
        raw = read_band(paths["mask"])
        if np.issubdtype(raw.dtype, np.floating) and not np.equal(raw, np.round(raw)).all():
            raise ValueError(f"{tile}: mask holds non-integer values")
        label, counts = decode_labels(raw.astype(np.int64), self.label_codes(MASK_CODES), f"kurosiwo/{tile}")
        label[~usable] = UNKNOWN
        return NativeLabels(label=label, label_alt=None, asserts=self.asserts, label_source=self.label_source,
                            meta={"code_counts": counts, "files": {k: paths[k] for k in ("mask", "invalid_data")},
                                  "checks": checks, "invalid_pixels": int((~usable).sum())})
