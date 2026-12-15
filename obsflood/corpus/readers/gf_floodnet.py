"""GF-FloodNet (optional cross-sensor check: Gaofen-2 optical + Gaofen-3 SAR).

Layout (dossier geoid 6; TRACE-Flood prepare/sources.py, prepare/dates.py): <root>/images/<stem>.tif (5 bands: GF-2
blue, green, red, NIR, then GF-3 SAR as normalised DN) and <root>/annotations/<stem>.tif; stem
<scene>_<row>_<col>. Event `gf_floodnet:<flood_group>` from the events table (paths.obsflood.gf_events, default
the copy in this repository, configs/datasets/gf_floodnet_events.csv: GF_EVENTS_SOURCE, SHA-256 GF_EVENTS_SHA256),
else the conservative country group. Dates: the events table (empty on the release), else a GeoTIFF date tag, else ''.

The SAR is single-channel normalised DN, not dB: post[0] holds it as stored and post[1] is NaN (meta notes
sar_units=dn, sensor=GF-3); extra['optical'] holds the four GF-2 bands. Only border-connected all-zero SAR is
no-data (calm water quantised to DN 0 stays valid). Labels are inverted: {1: W, 255: D, 0: U}; asserts DW.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator, Mapping

import numpy as np

from ...config import CONFIG_DIR, resolve
from ...schema import DRY, UNKNOWN, WATER, safe_key
from .base import NativeInputs, NativeLabels, Reader
from .dates import gf_default_group, load_gf_events, scene_key, tag_date
from .rasters import (check_stack, decode_labels, footprint_outside, fraction, header, raster_grid, read_codes,
                      read_raster)

RASTER = (".tif", ".tiff")
GF_STEM = re.compile(r"^(?P<scene>.+_.+?)_(?P<row>\d+)_(?P<col>\d+)$")
OPTICAL_BANDS = (0, 1, 2, 3)
SAR_BAND = 4
LABEL_CODES = {1: WATER, 255: DRY, 0: UNKNOWN}
# The flood-group table (scene_id, flood_group, event_date, date_source), copied byte for byte from the GitHub
# repository samuelzhc/trace-flood, commit 0b184c5b35cf, path configs/datasets/gf_floodnet_events.csv (git blob
# 356bf9be66de); tests/test_readers_aux.py checks the SHA-256.
GF_EVENTS = CONFIG_DIR / "datasets" / "gf_floodnet_events.csv"
GF_EVENTS_SOURCE = "github.com/samuelzhc/trace-flood@0b184c5b35cf:configs/datasets/gf_floodnet_events.csv"
GF_EVENTS_SHA256 = "3aa7111d9120ddb4a2c2c34b5363f7f9acce5d83cecd395d88a21e027b250438"


class GFFloodNetReader(Reader):
    """GF-FloodNet tiles (module docstring): GF-3 DN as post[0], GF-2 bands as extra['optical']."""
    dataset = "gf_floodnet"
    asserts = "DW"
    label_source = "gf_annotation"

    def __init__(self, local, cfg=None, sealed=None):
        super().__init__(local, cfg, sealed)
        self._pairs: dict[str, dict] | None = None

    @property
    def root(self) -> Path:
        return Path(self.local.raw_root("gf_floodnet"))

    def events_path(self) -> Path:
        """The events table: paths.obsflood.gf_events, else the repository copy (GF_EVENTS)."""
        value = (self.local.extra or {}).get("gf_events")
        return resolve(value) if value else GF_EVENTS

    def pairs(self) -> dict[str, dict]:
        """native id -> {image, label, stem, scene} (file names only); unmatched images are skipped."""
        if self._pairs is None:
            images_dir, labels_dir = str(self.option("images_dir", "images")), str(self.option("annotations_dir",
                                                                                                "annotations"))
            root = self.root
            if not (root / images_dir).is_dir():
                nested = [p for p in sorted(root.iterdir()) if (p / images_dir).is_dir()] if root.is_dir() else []
                if not nested:
                    raise FileNotFoundError(f"GF-FloodNet: {root / images_dir} not found")
                root = nested[0]
            labels = {p.stem: p for p in (root / labels_dir).iterdir() if p.suffix.lower() in RASTER} \
                if (root / labels_dir).is_dir() else {}
            out: dict[str, dict] = {}
            for path in sorted(p for p in (root / images_dir).iterdir() if p.suffix.lower() in RASTER):
                if path.stem not in labels:
                    continue
                match = GF_STEM.match(path.stem)
                native = safe_key(path.stem)
                if native in out:
                    raise ValueError(f"GF-FloodNet: two images share the id {native}")
                out[native] = {"image": path, "label": labels[path.stem], "stem": path.stem,
                               "scene": match.group("scene") if match else path.stem}
            self._pairs = out
        return self._pairs

    def size_hint(self) -> int | None:
        return len(self.pairs())

    def discover(self) -> Iterator[dict]:
        """One row per image with an annotation; event = flood group, post date from the table or a date tag."""
        path = self.events_path()
        events = load_gf_events(path) if path.is_file() else {}
        if not events:
            self.log.warning(f"gf_floodnet: no events table ({path}); scenes fall back to country groups")
        for native, pair in self.pairs().items():
            try:
                info = header(pair["image"])
                grid = info["grid"]
                if not grid.crs or grid.transform is None:
                    raise ValueError("image without georeference")
                event = events.get(scene_key(pair["scene"]))
                group = event["flood_group"] if event else gf_default_group(pair["scene"])
                post = (event or {}).get("event_date") or tag_date(info["tags"]) or ""
                source = ("events_table" if (event or {}).get("event_date") else "geotiff_tag" if post else "unknown")
                yield self.row(native, grid=grid.to_grid(), part="", event_id=f"gf_floodnet:{safe_key(group)}",
                               emsr="", aoi=safe_key(scene_key(pair["scene"])), post_date=post,
                               note={"post_date_source": source, "group_source": "events_table" if event else
                                     "country_prefix", "sensor": "GF-3"})
            except Exception as error:  # noqa: BLE001 - per-image failure: recorded, discovery continues
                self.record_error(native, error)

    def _pair(self, row: Mapping) -> dict:
        pair = self.pairs().get(str(row["native_id"]))
        if pair is None:
            raise KeyError(f"{row.get('tile_id')}: image not found under {self.root}")
        return pair

    def load_inputs(self, row: Mapping) -> NativeInputs:
        """post = [GF-3 DN, NaN]; extra['optical'] = GF-2 blue, green, red, NIR; no pre image."""
        tile = self.check_row(row)
        pair = self._pair(row)
        image = read_raster(pair["image"])
        if image.data.shape[-1] <= SAR_BAND:
            raise ValueError(f"{tile}: {image.data.shape[-1]} bands, expected 5 (GF-2 B, G, R, NIR, GF-3 SAR)")
        grid = image.grid.to_grid()
        sar = image.data[..., SAR_BAND]
        valid = image.explicit_valid & ~footprint_outside(sar[..., None])
        post = np.full((2, *grid.shape), np.nan, np.float32)
        post[0][valid] = sar[valid]
        optical = np.moveaxis(image.data[..., list(OPTICAL_BANDS)], -1, 0).copy()
        optical[:, ~image.explicit_valid] = np.nan
        return NativeInputs(grid=grid, post=post, pre=np.zeros((0, 2, *grid.shape), np.float32),
                            post_date=str(row.get("post_date") or ""), pre_dates=[], extra={"optical": optical},
                            meta={"files": {"image": str(pair["image"])}, "checks": {},
                                  "notes": {"sar_units": "dn", "sensor": "GF-3", "post_channels": "sar_dn,nan",
                                            "optical_bands": "blue,green,red,nir"},
                                  "valid_fraction": fraction(valid)})

    def _decode_labels(self, row: Mapping) -> NativeLabels:
        tile = str(row["tile_id"])
        pair = self._pair(row)
        checks: dict = {}
        reference, label_grid = raster_grid(pair["image"]), raster_grid(pair["label"])
        if reference is not None and label_grid is not None:
            check_stack(tile, reference, [label_grid], "label", checks)
        label, counts = decode_labels(read_codes(pair["label"]), self.label_codes(LABEL_CODES), f"gf_floodnet/{tile}")
        return NativeLabels(label=label, label_alt=None, asserts=self.asserts, label_source=self.label_source,
                            meta={"code_counts": counts, "checks": checks, "files": {"label": str(pair["label"])}})
