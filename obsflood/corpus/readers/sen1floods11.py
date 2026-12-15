"""Sen1Floods11 (hand-labelled subset, Sen1Floods11/v1.1).

Layout (dossier geoid 5; TRACE-Flood prepare/sources.py, prepare/dates.py): HandLabeled/{S1Hand,S2Hand,LabelHand}/
<Location>_<id>_<Layer>.tif under the raw root. Event `sen1floods11:<Location>`; S1Hand bands VV, VH already in dB
(NaN no-data); labels {-1: U, 0: D, 1: W, 255: U}, asserts DW, label_source hand. Post date from the official
metadata GeoJSON (pinned SHA-256; paths.obsflood.sen1_metadata, else <raw root>/Sen1Floods11_Metadata.geojson where
the official bucket keeps it: gs://sen1floods11/v1.1/Sen1Floods11_Metadata.geojson, also
https://storage.googleapis.com/sen1floods11/v1.1/Sen1Floods11_Metadata.geojson) by location, else (file absent, with a
warning naming that source) from the STAC catalogue by chip, else ''. Official split from
splits/flood_handlabeled/flood_{train,valid,test}_data.csv and flood_bolivia_data.csv (shipped without a header
row; first column, layer suffixes stripped) as official_split train / valid / test / bolivia; a chip listed twice is
refused.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator, Mapping

import numpy as np

from ...config import ConfigError, resolve
from ...schema import DRY, UNKNOWN, WATER, safe_key
from .base import NativeInputs, NativeLabels, Reader
from .dates import SEN1_METADATA_NAME, SEN1_METADATA_SHA256, SEN1_METADATA_URL, event_key, load_sen1_metadata, \
    sen1_catalog_dates
from .rasters import check_stack, decode_labels, fraction, raster_grid, read_codes, read_raster

LAYERS = {"sar": "S1Hand", "optical": "S2Hand", "label": "LabelHand"}
KNOWN_LAYERS = ("S1Hand", "S2Hand", "LabelHand", "JRCWaterHand", "S1OtsuLabelHand", "S1Weak", "S2IndexLabelWeak",
                "S1OtsuLabelWeak", "S2Weak", "S1", "S2")
SPLIT_FILES = {"train": "flood_train_data.csv", "valid": "flood_valid_data.csv", "test": "flood_test_data.csv",
               "bolivia": "flood_bolivia_data.csv"}
SPLIT_DIR = ("splits", "flood_handlabeled")
LIST_HEADERS = {"sample_id", "id", "name", "chip", "file", "filename"}
LABEL_CODES = {-1: UNKNOWN, 0: DRY, 1: WATER, 255: UNKNOWN}


def chip_of(entry: str) -> str:
    """The chip key of a list entry ('Bolivia_103757_S1Hand.tif' -> 'Bolivia_103757')."""
    stem = Path(entry.strip()).stem
    for layer in sorted(KNOWN_LAYERS, key=len, reverse=True):
        stem = re.sub(rf"[_-]{re.escape(layer)}$", "", stem, flags=re.IGNORECASE)
    return stem


def read_split_list(path: Path) -> list[str]:
    """Chip keys of one official list (no header row; the first row is a header only when it names one)."""
    out = []
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for index, line in enumerate(lines):
        first = line.split(",")[0].strip()
        if index == 0 and first.lower() in LIST_HEADERS:
            continue
        key = chip_of(first)
        if key:
            out.append(key)
    return out


def read_official_splits(root: Path) -> dict[str, str]:
    """chip key -> train | valid | test | bolivia. Each list at <root>/splits/flood_handlabeled/<file>, else the
    first match of its file name below root; a missing list raises FileNotFoundError, a chip in two lists
    ValueError."""
    out: dict[str, str] = {}
    for split, name in SPLIT_FILES.items():
        path = Path(root).joinpath(*SPLIT_DIR, name)
        if not path.is_file():
            matches = sorted(Path(root).rglob(name))
            if not matches:
                raise FileNotFoundError(f"Sen1Floods11 official list {name} not found under {root}")
            path = matches[0]
        for key in read_split_list(path):
            if key in out and out[key] != split:
                raise ValueError(f"Sen1Floods11 chip {key} listed in both {out[key]} and {split}")
            out[key] = split
    return out


class Sen1Floods11Reader(Reader):
    """Sen1Floods11 hand-labelled chips (module docstring)."""
    dataset = "sen1floods11"
    asserts = "DW"
    label_source = "hand"

    def __init__(self, local, cfg=None, sealed=None):
        super().__init__(local, cfg, sealed)
        self._chips: dict[str, dict] | None = None

    @property
    def root(self) -> Path:
        return Path(self.local.raw_root("sen1floods11"))

    def metadata_path(self) -> Path:
        """The official metadata GeoJSON: paths.obsflood.sen1_metadata, else <raw root>/Sen1Floods11_Metadata.geojson
        (the official bucket's layout)."""
        value = (self.local.extra or {}).get("sen1_metadata")
        return resolve(value) if value else self.root / SEN1_METADATA_NAME

    def chips(self) -> dict[str, dict[str, Path]]:
        """chip key -> {sar, label[, optical]} of the hand-labelled subset (file names only)."""
        if self._chips is None:
            groups: dict[str, dict[str, Path]] = {}
            for path in sorted(self.root.rglob("*")):
                if path.suffix.lower() not in (".tif", ".tiff") or "hand" not in path.as_posix().lower():
                    continue
                for role, layer in LAYERS.items():
                    if path.stem.endswith("_" + layer):
                        key = path.stem[: -len(layer) - 1]
                        if role in groups.setdefault(key, {}):
                            raise RuntimeError(f"Sen1Floods11: duplicate {layer} for {key}")
                        groups[key][role] = path
            self._chips = {k: v for k, v in sorted(groups.items()) if {"sar", "label"} <= set(v)}
            if not self._chips:
                raise FileNotFoundError(f"Sen1Floods11: no S1Hand / LabelHand pairs under {self.root}")
        return self._chips

    def size_hint(self) -> int | None:
        return len(self.chips())

    def discover(self) -> Iterator[dict]:
        """One row per chip with official split and post date (official metadata, else STAC, else '')."""
        chips = self.chips()
        try:
            splits = read_official_splits(self.root)
        except FileNotFoundError as error:
            if self.option("require_splits", True):
                raise ConfigError(f"{error}; the official test and Bolivia views decide the COMPARE role (set "
                                  "corpus.sen1floods11.require_splits: false to ingest without them)") from error
            self.log.warning(f"sen1floods11: {error}; official_split left empty")
            splits = {}
        unknown = sorted(set(splits) - set(chips))
        if unknown:
            self.log.warning(f"sen1floods11: {len(unknown)} listed chip(s) absent on disk (first {unknown[:3]})")
        official, record = load_sen1_metadata(self.metadata_path())
        if record.get("status") == "missing":
            self.log.warning(f"sen1floods11: official metadata {record.get('path')} not found (set "
                             f"paths.obsflood.sen1_metadata); dates fall back to the STAC catalogue. Official file: "
                             f"{SEN1_METADATA_URL} (SHA-256 {SEN1_METADATA_SHA256[:12]}...)")
        stac = {} if official else sen1_catalog_dates(self.root)
        self.log.info(f"sen1floods11: {len(chips)} chips; dates from "
                      f"{'official metadata' if official else 'STAC catalogue' if stac else 'nowhere'} "
                      f"({record.get('status')}); {len(splits)} chips in the official lists")
        for key, files in chips.items():
            try:
                location = key.split("_")[0]
                grid = raster_grid(files["sar"])
                if grid is None:
                    raise ValueError("S1Hand without georeference")
                post = official.get(event_key(location), "") or stac.get(key, "")
                source = ("sen1_official_metadata" if official.get(event_key(location)) else
                          "stac" if stac.get(key) else "unknown")
                yield self.row(safe_key(key), grid=grid.to_grid(), part=splits.get(key, ""),
                               event_id=f"sen1floods11:{location}", emsr="", aoi=location,
                               official_split=splits.get(key, ""), post_date=post,
                               note={"post_date_source": source})
            except Exception as error:  # noqa: BLE001 - per-chip failure: recorded, discovery continues
                self.record_error(key, error)

    def _files(self, row: Mapping) -> dict[str, Path]:
        native = str(row["native_id"])
        keys = {safe_key(k): k for k in self.chips()}
        files = self.chips().get(keys.get(native, native))
        if files is None:
            raise KeyError(f"{row.get('tile_id')}: chip {native} not found under {self.root}")
        return files

    def load_inputs(self, row: Mapping) -> NativeInputs:
        """S1Hand VV, VH as stored (dB), NaN where invalid; no pre image."""
        tile = self.check_row(row)
        files = self._files(row)
        sar = read_raster(files["sar"], [0, 1])
        grid = sar.grid.to_grid()
        post = np.moveaxis(sar.data, -1, 0).copy()
        post[:, ~sar.explicit_valid] = np.nan
        return NativeInputs(grid=grid, post=post, pre=np.zeros((0, 2, *grid.shape), np.float32),
                            post_date=str(row.get("post_date") or ""), pre_dates=[],
                            meta={"files": {"sar": str(files["sar"])}, "checks": {},
                                  "notes": {"units": "db", "tile": tile},
                                  "valid_fraction": fraction(sar.explicit_valid)})

    def _decode_labels(self, row: Mapping) -> NativeLabels:
        tile = str(row["tile_id"])
        files = self._files(row)
        checks: dict = {}
        reference, label_grid = raster_grid(files["sar"]), raster_grid(files["label"])
        if reference is not None and label_grid is not None:
            check_stack(tile, reference, [label_grid], "label", checks)
        label, counts = decode_labels(read_codes(files["label"]), self.label_codes(LABEL_CODES),
                                      f"sen1floods11/{tile}")
        return NativeLabels(label=label, label_alt=None, asserts=self.asserts, label_source=self.label_source,
                            meta={"code_counts": counts, "checks": checks, "files": {"label": str(files["label"])}})
