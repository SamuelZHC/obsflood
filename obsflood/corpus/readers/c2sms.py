"""C2S-MS Floods: paired Sentinel-1 / Sentinel-2 chips per event (uuid folders).

Layout (dossier geoid 4; TRACE-Flood prepare/sources.py discover_c2sms): <root>/[chips|ms-dataset-chips]/<event
uuid>/s1/<chip>/{VV,VH,LabelWater}.tif and .../s2/<chip>/{B01..B12,LabelCloud[,LabelWater]}.tif, chips paired by
the trailing <i>-<j> key of their folder names. Event `c2sms:<uuid>`, no CEMS code; post date = the S1 chip date;
SAR values are dB (corpus.c2sms.sar_scale: db | linear_power); validity = explicit mask, finite, and not in an
all-zero region touching the border. Labels assert dry / water only (DW): label = S1-side LabelWater {0: D, 1: W};
label_alt = the S2-side LabelWater when the archive has one (paired within one pixel, nearest-resampled to the S1
grid); label_source s1_side.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator, Mapping

import numpy as np

from ...schema import DRY, WATER, safe_key
from .base import NativeInputs, NativeLabels, Reader
from .dates import file_date
from .rasters import (Raster, check_pairing, check_stack, decode_labels, footprint_outside, fraction, power_to_db,
                      raster_grid, read_codes, read_raster, resample_to)

RASTER = (".tif", ".tiff", ".png")
FORMAT_RANK = {".tif": 0, ".tiff": 1, ".png": 2}     # one asset in several formats: keep the GeoTIFF
LABEL_TOKENS = {"label", "labelwater", "labelcloud", "water", "cloud", "mask"}
WATER_CODES = {0: DRY, 1: WATER}


def _tokens(path: Path) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", path.stem.lower()) if t}


def alias(files, aliases, *, label: bool | None) -> Path | None:
    """The one file whose name tokens hold an alias (label files told apart by their tokens); ambiguous -> error."""
    wanted = {a.lower() for a in aliases}
    hits = [p for p in files if (label is None or bool(_tokens(p) & LABEL_TOKENS) == label) and (_tokens(p) & wanted)]
    by_stem: dict = {}
    for p in sorted(hits, key=lambda p: FORMAT_RANK.get(p.suffix.lower(), len(FORMAT_RANK))):
        by_stem.setdefault((p.parent, p.stem.lower()), p)
    hits = list(by_stem.values())
    if len(hits) > 1:
        raise RuntimeError(f"ambiguous asset for {sorted(wanted)}: {[h.name for h in hits]}")
    return hits[0] if hits else None


def chip_key(name: str) -> str:
    """The trailing '<i>-<j>' of a chip folder name (S1 and S2 chips pair on it), else the lowered stem."""
    match = re.search(r"((?:\d{1,8})(?:-\d{1,8})+)$", Path(name).stem)
    return match.group(1) if match else Path(name).stem.lower()


def product_of(chip: str, key: str) -> str:
    """The Sentinel-1 product named by a chip folder (its name without the trailing _<key>), when it names one."""
    stem = re.sub(rf"[_-]{re.escape(key)}$", "", chip)
    return stem if stem.upper().startswith("S1") else ""


class C2SMSReader(Reader):
    """C2S-MS chips: S1 VV/VH in dB, S1-side water labels, S2-side water labels as label_alt."""
    dataset = "c2sms"
    asserts = "DW"
    label_source = "s1_side"

    def __init__(self, local, cfg=None, sealed=None):
        super().__init__(local, cfg, sealed)
        self._chips: dict[str, dict] | None = None

    @property
    def root(self) -> Path:
        return Path(self.local.raw_root("c2sms"))

    def base(self) -> Path:
        """The folder holding the event uuid folders (corpus.c2sms.chips_dir, default auto)."""
        chips = self.option("chips_dir", "auto")
        candidates = [self.root / chips] if chips != "auto" else [self.root / "chips", self.root / "ms-dataset-chips",
                                                                    self.root]
        for candidate in candidates:
            if candidate.is_dir() and any(p.is_dir() for p in candidate.rglob("s1")):
                return candidate
        raise FileNotFoundError(f"C2S-MS: no s1/ chip folders under {self.root}")

    def chips(self) -> dict[str, dict]:
        """native id -> {event, s1 chip dir, s2 chip dir or None, key}: folder names only."""
        if self._chips is None:
            out: dict[str, dict] = {}
            for s1_root in sorted(p for p in self.base().rglob("s1") if p.is_dir()):
                event = s1_root.parent.name
                s2_root = s1_root.parent / "s2"
                s2 = {chip_key(c.name): c for c in s2_root.iterdir() if c.is_dir()} if s2_root.is_dir() else {}
                for chip in sorted(c for c in s1_root.iterdir() if c.is_dir()):
                    key = chip_key(chip.name)
                    native = safe_key(f"{event[:8]}_{key}")
                    if native in out:
                        raise ValueError(f"C2S-MS: two chips share the id {native} ({out[native]['s1']}, {chip})")
                    out[native] = {"event": event, "s1": chip, "s2": s2.get(key), "key": key}
            self._chips = out
        return self._chips

    def size_hint(self) -> int | None:
        return len(self.chips())

    def files(self, native: str) -> dict:
        """VV, VH, S1-side LabelWater and (when present) S2-side LabelWater of one chip (names only)."""
        chip = self.chips().get(native)
        if chip is None:
            raise KeyError(f"c2sms/{native}: no such chip under {self.root}")
        s1_files = sorted(p for p in chip["s1"].rglob("*") if p.suffix.lower() in RASTER)
        s2_files = sorted(p for p in chip["s2"].rglob("*") if p.suffix.lower() in RASTER) if chip["s2"] else []
        files = {"vv": alias(s1_files, ["vv"], label=False), "vh": alias(s1_files, ["vh"], label=False),
                 "label": alias(s1_files, ["labelwater", "water"], label=True),
                 "label_alt": alias(s2_files, ["labelwater", "water"], label=True) if s2_files else None,
                 "s1_names": [p.name for p in s1_files], "s2_names": [p.name for p in s2_files]}
        if not (files["vv"] and files["vh"] and files["label"]):
            raise FileNotFoundError(f"C2S-MS chip {chip['s1']}: VV, VH and LabelWater are required")
        return files

    # -------------------------------------------------------------- discovery
    def discover(self) -> Iterator[dict]:
        """One row per S1 chip: grid from the VV header, post date from the chip name."""
        for native, chip in self.chips().items():
            try:
                files = self.files(native)
                grid = raster_grid(files["vv"])
                if grid is None:
                    raise ValueError("VV chip without georeference")
                post = file_date(chip["s1"].name, *files["s1_names"]) or ""
                note = {"post_date_source": "s1_chip_name" if post else "unknown",
                        "s2_date": file_date(chip["s2"].name, *files["s2_names"]) if chip["s2"] else "",
                        "label_alt": int(files["label_alt"] is not None)}
                product = product_of(chip["s1"].name, chip["key"])
                yield self.row(native, grid=grid.to_grid(), part="", event_id=f"c2sms:{chip['event']}", emsr="",
                               aoi=chip["event"], post_date=post, s1_products=[product], note=note)
            except Exception as error:  # noqa: BLE001 - per-chip failure: recorded, discovery continues
                self.record_error(native, error)

    # -------------------------------------------------------------- inputs
    def load_inputs(self, row: Mapping) -> NativeInputs:
        """VV and VH (dB, or linear power converted with corpus.c2sms.sar_scale), no pre image."""
        tile = self.check_row(row)
        files = self.files(str(row["native_id"]))
        vv, vh = read_raster(files["vv"], [0]), read_raster(files["vh"], [0])
        checks: dict = {}
        check_stack(tile, vv.grid, [vh.grid], "sar_polarisation", checks)
        data = np.concatenate([vv.data, vh.data], -1)
        raster = Raster(data, vv.explicit_valid & vh.explicit_valid, vv.crs, vv.transform)
        valid = raster.explicit_valid & ~footprint_outside(data)
        scale = str(self.option("sar_scale", "db"))
        if scale == "db":
            post = np.moveaxis(data, -1, 0).copy()
            post[:, ~valid] = np.nan
        elif scale == "linear_power":
            valid &= (data > 0).all(-1)
            post = power_to_db(np.moveaxis(data, -1, 0), valid)
        else:
            raise ValueError(f"corpus.c2sms.sar_scale {scale!r}: expected db or linear_power")
        grid = raster.grid.to_grid()
        return NativeInputs(grid=grid, post=post, pre=np.zeros((0, 2, *grid.shape), np.float32),
                            post_date=str(row.get("post_date") or ""), pre_dates=[],
                            meta={"files": {"vv": str(files["vv"]), "vh": str(files["vh"])}, "checks": checks,
                                  "notes": {"sar_scale": scale}, "valid_fraction": fraction(valid)})

    # -------------------------------------------------------------- labels
    def _decode_labels(self, row: Mapping) -> NativeLabels:
        tile = str(row["tile_id"])
        files = self.files(str(row["native_id"]))
        reference = raster_grid(files["vv"])
        codes = self.label_codes(WATER_CODES)
        checks: dict = {}
        raw = read_codes(files["label"])
        label_grid = raster_grid(files["label"])
        if reference is not None and label_grid is not None:
            check_stack(tile, reference, [label_grid], "label", checks)
        elif reference is not None and raw.shape != reference.shape:
            raise ValueError(f"{tile}: LabelWater of shape {raw.shape} without georeference differs from the SAR")
        label, counts = decode_labels(raw, codes, f"c2sms/{tile}")
        label_alt, alt_counts = None, {}
        if files["label_alt"] is not None:
            alt_raw = read_codes(files["label_alt"])
            alt_grid = raster_grid(files["label_alt"])
            if reference is not None and alt_grid is not None:
                check_pairing(tile, reference, alt_grid, "label_alt", checks)
            label_alt, alt_counts = decode_labels(alt_raw, codes, f"c2sms/{tile} (S2 side)")
            label_alt = resample_to(label_alt, label.shape, nearest=True)
        return NativeLabels(label=label, label_alt=label_alt, asserts=self.asserts, label_source=self.label_source,
                            meta={"code_counts": counts, "alt_code_counts": alt_counts, "checks": checks,
                                  "files": {"label": str(files["label"]),
                                            "label_alt": str(files["label_alt"] or "")}})
