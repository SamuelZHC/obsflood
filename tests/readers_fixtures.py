"""Synthetic raw archives for the reader tests (ports of TRACE-Flood tests/synthetic.py, tests/test_kurosiwo.py and
tests/test_prepare_external.py builders): a fake tortilla table, zarr-zip S1RTC stores inside uncompressed tars, GEOID
held-out and main trees (sealed activations hold non-TIFF label/validity bytes, so any open fails), C2S-MS chips,
Sen1Floods11 hand-labelled chips with the official lists, GF-FloodNet tiles, a fake pyarrow and an open recorder."""
from __future__ import annotations

import itertools
import json
import sys
import tarfile
import types
import zipfile
import zlib
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine

from obsflood.config import LocalPaths
from obsflood.io import dumps, sha256_bytes

SEALED_BYTES = b"sealed: never opened"
INAT = np.iinfo(np.int64).min


def write_tif(path: Path, array, transform, crs, dtype="float32", nodata=None, tags=None) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(array)
    arr = arr if arr.ndim == 3 else arr[None]
    profile = dict(driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0], dtype=dtype,
                   crs=crs, transform=transform)
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr.astype(dtype))
        if tags:
            dst.update_tags(**tags)
    return str(path)


def sealed_file(path: Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(SEALED_BYTES)
    return str(path)


def local_paths(base: Path, raw: dict, **extra) -> LocalPaths:
    return LocalPaths(source=Path(base) / "local_paths.yaml", raw={k: Path(v) for k, v in raw.items()}, weights={},
                      corpus_root=Path(base) / "corpus", runs_root=Path(base) / "runs",
                      cache_root=Path(base) / "cache", extra=dict(extra))


class OpenRecorder:
    """Records every path rasterio opens (monkeypatched rasterio.open)."""

    def __init__(self, monkeypatch):
        self.paths: list[str] = []
        original = rasterio.open

        def spy(path, *args, **kwargs):
            self.paths.append(str(path))
            return original(path, *args, **kwargs)
        monkeypatch.setattr(rasterio, "open", spy)

    def any(self, *needles: str) -> list[str]:
        return [p for p in self.paths if any(n in p for n in needles)]


# ------------------------------------------------------------------ Kuro Siwo (fake tortilla table)
class _Row(dict):
    pass


class _Parts:
    def __init__(self, files, log, index, meta=None):
        self.files = list(files.items())
        self.iloc = [_Row({"tortilla:id": name, **(meta or {}).get(name, {})}) for name, _ in self.files]
        self._log, self._index = log, index

    def __len__(self):
        return len(self.files)

    def read(self, j):
        self._log.append((self._index, self.files[j][0]))
        return self.files[j][1]


class FakeTable:
    """The slice of the tacoreader table API the reader uses: len, iloc[i] (.get), columns, [column], drop(inplace),
    read(i) -> parts (iloc[j]['tortilla:id'], read(j) -> path). `reads` logs read(i); `resolved` logs (i, part)."""

    def __init__(self, rows, parts, part_meta=None):
        self.rows, self.parts = [dict(r) for r in rows], parts
        self.part_meta = part_meta or {}
        self.reads: list[int] = []
        self.resolved: list[tuple[int, str]] = []
        self.dropped: list[str] = []
        self._refresh()

    def _refresh(self):
        self.iloc = [_Row(r) for r in self.rows]

    @property
    def columns(self):
        seen: dict = {}
        for r in self.rows:
            seen.update(dict.fromkeys(r))
        return list(seen)

    def __getitem__(self, name):
        return [r.get(name) for r in self.rows]

    def __len__(self):
        return len(self.rows)

    def drop(self, columns, inplace=False):
        assert inplace
        for r in self.rows:
            for c in columns:
                r.pop(c, None)
        self.dropped.extend(columns)
        self._refresh()

    def read(self, i):
        self.reads.append(i)
        return _Parts(self.parts[i], self.resolved, i, self.part_meta.get(i))


KURO_SIZE = 32


def _kuro_tif(path, data, dtype, x0):
    return write_tif(path, data, Affine(10.0, 0.0, x0, 0.0, -10.0, 6711895.0), "EPSG:3857", dtype, nodata=0)


def make_kuro_archive(base: Path, n: int = 4, *, splits=None, actids=None, geometry_rows=(), dates_rows=()):
    """n samples of 32 px in EPSG:3857: mask rows 0-7 permanent water (1), 8-15 flood (2), 16-17 no data (3); SAR no
    data on the last two rows (invalid_data 0, SAR 0). TEST rows hold non-TIFF mask / invalid_data bytes."""
    rng = np.random.default_rng(0)
    splits = splits or ["train", "train", "validation", "test"][:n]
    actids = actids or [497, 497, 1111009, 277][:n]
    rows, parts = [], []
    for i in range(n):
        folder = Path(base) / f"s{i}"
        mask = np.zeros((KURO_SIZE, KURO_SIZE), np.uint8)
        mask[:8], mask[8:16], mask[16:18] = 1, 2, 3
        invalid = np.ones((KURO_SIZE, KURO_SIZE), np.uint8)
        invalid[-2:] = 0
        post = rng.uniform(0.02, 0.3, (2, KURO_SIZE, KURO_SIZE)).astype(np.float32)
        post[:, -2:] = 0
        x0 = 751515.0 + 5000.0 * i
        test = splits[i] == "test"
        files = {"pre_event_1": _kuro_tif(folder / "pre1.tif", post * 1.1, "float32", x0),
                 "pre_event_2": _kuro_tif(folder / "pre2.tif", post * 0.9, "float32", x0),
                 "post_event": _kuro_tif(folder / "post.tif", post, "float32", x0),
                 "dem": _kuro_tif(folder / "dem.tif", np.full((KURO_SIZE, KURO_SIZE), 50.0), "float32", x0),
                 "mask": sealed_file(folder / "mask.tif") if test else
                 _kuro_tif(folder / "mask.tif", mask, "uint8", x0),
                 "invalid_data": sealed_file(folder / "invalid.tif") if test else
                 _kuro_tif(folder / "invalid.tif", invalid, "uint8", x0)}
        row = {"tortilla:id": str(i), "tortilla:data_split": splits[i], "tortilla:offset": 100 * i,
               "tortilla:length": 90, "actid": actids[i], "aoiid": "01", "flood_date": "2021-02-01 12:00:00",
               "pflood": 25.0, "pwater": 25.0}
        if i in geometry_rows:
            row.update({"stac:crs": "EPSG:3857", "stac:geotransform": [x0, 10.0, 0.0, 6711895.0, 0.0, -10.0],
                        "stac:raster_shape": [KURO_SIZE, KURO_SIZE]})
        if i in dates_rows:
            row.update({"post_event_date": "2021-02-04", "pre_event_1_date": "2021-01-17",
                        "pre_event_2_date": "2021-01-05"})
        rows.append(row)
        parts.append(files)
    return FakeTable(rows, parts)


# ------------------------------------------------------------------ ImpactMesh (zarr format 2 zips in tars)
IM_SIZE = 256
IM_DEV_TIMES = ["2021-04-20T05:00:00", "2021-05-20T05:00:00", "2021-06-01T05:00:00", "2021-06-15T05:00:00"]


def _encode(name, data, *, compressor, chunks=None, fill_value=None, attrs=None):
    data = np.asarray(data)
    chunks = tuple(chunks or data.shape)
    meta = {"zarr_format": 2, "shape": list(data.shape), "chunks": list(chunks), "dtype": data.dtype.str,
            "compressor": {"id": "zlib", "level": 1} if compressor == "zlib" else None, "fill_value": fill_value,
            "order": "C", "filters": None}
    files = {}
    for index in itertools.product(*[range(-(-s // c)) for s, c in zip(data.shape, chunks)]):
        block = np.zeros(chunks, data.dtype)
        part = tuple(slice(i * c, min((i + 1) * c, s)) for i, c, s in zip(index, chunks, data.shape))
        block[tuple(slice(0, p.stop - p.start) for p in part)] = data[part]
        raw = block.tobytes(order="C")
        files[f"{name}/" + (".".join(map(str, index)) if data.shape else "0")] = \
            zlib.compress(raw, 1) if compressor == "zlib" else raw
    return meta, dict(attrs or {}), files


def write_store(path: Path, bands, times, *, band_names=("VV", "VH"), x=None, y=None, epsg=None, compressor="zlib",
                consolidated=True, chunks=None, time_array=True):
    """A zarr format 2 S1RTC store zipped as ImpactMesh ships it (time as CF seconds, NaT as the int64 minimum)."""
    from pyproj import CRS
    seconds = np.asarray([INAT if not t else int(np.datetime64(t, "s").astype(np.int64)) for t in times], np.int64)
    arrays = {"bands": _encode("bands", np.asarray(bands, np.float32), compressor=compressor, chunks=chunks,
                               fill_value="NaN", attrs={"_ARRAY_DIMENSIONS": ["time", "band", "y", "x"]}),
              "band": _encode("band", np.asarray(band_names), compressor=compressor,
                              attrs={"_ARRAY_DIMENSIONS": ["band"]})}
    if time_array:
        arrays["time"] = _encode("time", seconds, compressor=compressor, attrs={
            "units": "seconds since 1970-01-01 00:00:00", "calendar": "proleptic_gregorian", "_FillValue": int(INAT)})
    if x is not None:
        arrays["x"] = _encode("x", np.asarray(x, np.float64), compressor=compressor)
        arrays["y"] = _encode("y", np.asarray(y, np.float64), compressor=compressor)
    if epsg is not None:
        wkt = CRS.from_epsg(epsg).to_wkt()
        arrays["spatial_ref"] = _encode("spatial_ref", np.asarray(0, np.int64), compressor=None,
                                        attrs={"crs_wkt": wkt, "spatial_ref": wkt})
    root = {"datetime": ";".join(t or "NaT" for t in times), "center_lat": 0.0, "center_lon": 0.0}
    metadata = {".zgroup": {"zarr_format": 2}, ".zattrs": root}
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for name, (meta, attrs, files) in arrays.items():
            metadata[f"{name}/.zarray"], metadata[f"{name}/.zattrs"] = meta, attrs
            for key, raw in files.items():
                z.writestr(key, raw)
        if consolidated:
            z.writestr(".zmetadata", json.dumps({"zarr_consolidated_format": 1, "metadata": metadata}))
        else:
            for key, value in metadata.items():
                z.writestr(key, json.dumps(value))
    return path


def make_im_tile(root: Path, pid: str, times, *, seed=0, mask_code=None, band_names=("VV", "VH"), shift_m=0.0,
                 epsg=None, duplicate_bands=False):
    """S1RTC store, MASK and DEM of one patch in <root>/<MOD>/: permanent water rows 0-39, flood rows 100-139 (dark
    from t2 on), ignore (-1) on the last 4 rows; NaN, -9999 and one implausible value at t2."""
    from obsflood.corpus.readers import impactmesh as im
    p = im.parse_patch_id(pid)
    epsg = epsg or im.resolve_epsg(pid)
    rng = np.random.default_rng(seed)
    transform = Affine(10.0, 0.0, p["x"] - 5.0, 0.0, -10.0, p["y"] + 5.0)
    mask = np.zeros((IM_SIZE, IM_SIZE), np.int16)
    mask[:40], mask[100:140], mask[-4:] = 1, 2, -1
    if mask_code is not None:
        mask[50, 50] = mask_code
    bands = np.empty((4, 2, IM_SIZE, IM_SIZE), np.float32)
    for t in range(4):
        bands[t, 0] = rng.normal(-9.0, 1.0, (IM_SIZE, IM_SIZE))
        bands[t, 1] = rng.normal(-16.0, 1.0, (IM_SIZE, IM_SIZE))
        bands[t, :, :40] -= 12.0
        if t >= 2:
            bands[t, :, 100:140] -= 10.0
    if duplicate_bands:
        bands[0] = bands[1]
    bands[2, :, 0, :5] = np.nan
    bands[2, 1, 1, :5] = im.NODATA
    bands[2, 0, 2, 0] = 55.0
    x = p["x"] + shift_m + 10.0 * np.arange(IM_SIZE)
    y = p["y"] - 10.0 * np.arange(IM_SIZE)
    write_store(root / "S1RTC" / f"{pid}{im.IM_SUFFIX['S1RTC']}", bands, times, band_names=band_names, x=x, y=y,
                epsg=epsg)
    write_tif(root / "MASK" / f"{pid}{im.IM_SUFFIX['MASK']}", mask, transform, f"EPSG:{epsg}", "int16")
    dem = np.full((IM_SIZE, IM_SIZE), 120.0, np.float32)
    dem[0, 0] = -9999.0
    write_tif(root / "DEM" / f"{pid}{im.IM_SUFFIX['DEM']}", dem, transform, f"EPSG:{epsg}", "float32")
    return bands


def make_im_hf(base: Path, splits: dict, times: dict, *, sealed=(), tile_kwargs=None) -> Path:
    """<hf>/split/*.txt and <hf>/<split>/{S1RTC,DEM,MASK}.tar (holdout members in the test tars); members of
    `sealed` ids hold bytes no reader could decode."""
    from obsflood.corpus.readers import impactmesh as im
    hf, staging = Path(base) / "hf", Path(base) / "staging"
    for split, ids in splits.items():
        path = hf / im.IM_SPLIT_FILES[split]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"{i}\n" for i in ids))
    for n, pid in enumerate(sorted({p for ids in splits.values() for p in ids})):
        if pid in sealed:
            for mod in ("S1RTC", "DEM", "MASK"):
                sealed_file(staging / mod / f"{pid}{im.IM_SUFFIX[mod]}")
        else:
            make_im_tile(staging, pid, times[im.event_of(pid)], seed=n, **(tile_kwargs or {}).get(pid, {}))
    member_split = {}
    for split in ("train", "val", "test"):
        for pid in splits.get(split, []):
            member_split[pid] = split
    for split in ("train", "val", "test"):
        (hf / split).mkdir(parents=True, exist_ok=True)
        for mod in ("S1RTC", "DEM", "MASK"):
            with tarfile.open(hf / split / f"{mod}.tar", "w") as tar:
                info = tarfile.TarInfo(mod)
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
                for pid in sorted(p for p, s in member_split.items() if s == split):
                    tar.add(staging / mod / f"{pid}{im.IM_SUFFIX[mod]}", arcname=f"{mod}/{pid}{im.IM_SUFFIX[mod]}")
    return hf


# ------------------------------------------------------------------ GEOID-Flood
GEOID_CRS = "EPSG:32632"
GEOID_TILE = 128            # tests run with corpus.geoid.tile_px = 128 and subtile = 64
GEOID_SUB = 64


def geoid_cfg(**extra) -> dict:
    return {"corpus": {"geoid": {"subtile": GEOID_SUB, "tile_px": GEOID_TILE}, **extra}}


def write_geoid_tile(aoi: Path, tile: str, transform, rng, *, sealed: bool = False, labels: bool = True,
                     size: int = GEOID_TILE, label_root: Path | None = None) -> None:
    """One GEOID tile: two dated pre and one post s1grd scene (2 bands, linear power), label and validity; a sealed
    tile's label and validity are non-TIFF bytes."""
    label = np.zeros((size, size), np.uint8)
    label[: size // 5] = 1
    label[size // 2: size // 2 + size // 5, 4:size - 4] = 2
    label[-3:] = 255
    water = (label == 1) | (label == 2)
    for role, when in (("pre", "20230901T101010"), ("pre", "20230910T101010"), ("post", "20230920T101010")):
        sar = rng.uniform(0.05, 0.3, (2, size, size)).astype(np.float32)
        sar[:, (label == 1) if role == "pre" else water] *= 0.05
        write_tif(aoi / "s1grd" / f"{tile}_s1grd_{role}_{when}.tif", sar, transform, GEOID_CRS)
    valid = np.ones((size, size), np.uint8)
    valid[:, :2] = 0
    label_dir = (label_root or aoi) / "label"
    if sealed:
        sealed_file(label_dir / f"{tile}_label.tif")
        sealed_file(aoi / "validity" / f"{tile}_validity.tif")
        return
    if labels:
        write_tif(label_dir / f"{tile}_label.tif", label, transform, GEOID_CRS, "uint8")
    write_tif(aoi / "validity" / f"{tile}_validity.tif", valid, transform, GEOID_CRS, "uint8")


def make_geoid_heldout(root: Path, codes=("EMSR857", "EMSR858"), *, sealed=("EMSR858",), seed=0) -> Path:
    rng = np.random.default_rng(seed)
    for e, code in enumerate(codes):
        aoi = Path(root) / f"{code}-1"
        transform = Affine(10.0, 0, 600000 + e * 20000, 0, -10.0, 5600000)
        write_geoid_tile(aoi, f"{code}-1-0", transform, rng, sealed=code in sealed)
    return Path(root)


def _lonlat_ring(transform, size: int) -> str:
    from pyproj import Transformer
    tr = Transformer.from_crs(GEOID_CRS, "EPSG:4326", always_xy=True)
    a, _, c, _, e, f = transform[:6]
    corners = [(c, f), (c + a * size, f), (c + a * size, f + e * size), (c, f + e * size), (c, f)]
    pts = [tr.transform(x, y) for x, y in corners]
    return "POLYGON ((" + ", ".join(f"{x:.9f} {y:.9f}" for x, y in pts) + "))"


def make_geoid_main(base: Path, *, seed=1) -> dict:
    """A main tree: catalogue CSV (with label-derived columns that must never be read), local images under
    <main>/<split>/EMSR<n>-<aoi>/, a GEOID-X split record. EMSR700: dev (2 tiles, catalogue order differs from the
    file numbering); EMSR701: GEOID-X test (images on disk, sealed label/validity); EMSR702: open, no local images;
    EMSR858 (reserved) and an uncoded row appear in the catalogue and are skipped."""
    rng = np.random.default_rng(seed)
    main = Path(base) / "geoid-x" / "geoid-flood"
    rows = []
    north = Affine(10.0, 0, 700000, 0, -10.0, 5700000)
    south = Affine(10.0, 0, 700000, 0, -10.0, 5700000 - GEOID_TILE * 10)
    aoi = main / "train" / "EMSR700-1"
    write_geoid_tile(aoi, "EMSR700-1-5", north, rng)          # rank c0 (north)
    write_geoid_tile(aoi, "EMSR700-1-2", south, rng)          # rank c1
    test_tr = Affine(10.0, 0, 760000, 0, -10.0, 5700000)
    write_geoid_tile(main / "test" / "EMSR701-3", "EMSR701-3-0", test_tr, rng, sealed=True)
    other = Affine(10.0, 0, 800000, 0, -10.0, 5700000)
    for code, aoi_number, transform in (("EMSR700", "1", south), ("EMSR700", "01", north), ("EMSR701", "3", test_tr),
                                        ("EMSR702", "2", other), ("EMSR858", "1", other), ("", "7", other)):
        rows.append({"event_id": code, "tile_id": aoi_number, "bbox_id": "b", "geometry": _lonlat_ring(transform,
                                                                                                       GEOID_TILE),
                     "utm_crs": "32632", "delineation_time_post": "2023-09-21T10:00:00",
                     "delineation_time_pre": "2023-08-01", "is_valid": "True", "event_time": "2023-09-19T00:00:00",
                     "invalid_pixel_frac": "0.1", "cluster_id": "3.0", "positive_proportion": "0.42"})
    catalogue = Path(base) / "meta" / "geoid-flood" / "tile_catalog.csv"
    catalogue.parent.mkdir(parents=True, exist_ok=True)
    with catalogue.open("w", encoding="utf-8") as stream:
        columns = list(rows[0])
        stream.write(",".join(columns) + "\n")
        for row in rows:
            stream.write(",".join(f'"{row[c]}"' for c in columns) + "\n")
    dev = ["EMSR162", "EMSR235", "EMSR319", "EMSR349", "EMSR431", "EMSR483", "EMSR775", "EMSR776"]   # exposure.yaml
    split = {"schema": "trace.a35.geoidx_split", "dev": dev, "test": ["EMSR701"],
             "units": {c: c for c in dev + ["EMSR701"]}, "rule": "synthetic", "inputs": {}}
    split["split_sha256"] = sha256_bytes(dumps(split, indent=None, sort_keys=True).encode("utf-8"))
    split_path = Path(base) / "records" / "geoidx_split.json"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(split), encoding="utf-8")
    return {"main": main, "catalogue": catalogue, "split": split_path, "rows": rows}


class FakeParquet:
    """pyarrow.parquet over a list of dicts: read_schema(path).names, read_table(path, columns).take(i).to_pylist();
    `calls` records the columns of every read_table."""

    def __init__(self, rows):
        self.rows, self.calls = rows, []
        outer = self

        class Table:
            def __init__(self, data):
                self.data = data

            def take(self, indices):
                return Table([self.data[i] for i in indices])

            def to_pylist(self):
                return [dict(r) for r in self.data]

        class Schema:
            names = list(rows[0]) if rows else []

        self._table, self._schema = Table, Schema
        self.outer = outer

    def read_schema(self, path):
        return self._schema()

    def read_table(self, path, columns=None):
        self.calls.append(list(columns))
        return self._table([{c: r.get(c) for c in columns} for r in self.rows])


def install_fake_pyarrow(monkeypatch, rows) -> FakeParquet:
    fake = FakeParquet(rows)
    pq = types.ModuleType("pyarrow.parquet")
    pq.read_schema, pq.read_table = fake.read_schema, fake.read_table
    pa = types.ModuleType("pyarrow")
    pa.parquet = pq
    monkeypatch.setitem(sys.modules, "pyarrow", pa)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", pq)
    return fake


# ------------------------------------------------------------------ C2S-MS, Sen1Floods11, GF-FloodNet
AUX_SIZE = 32
AUX_CRS = "EPSG:32633"


def aux_transform(event: int, k: int):
    return Affine(10.0, 0, 500000 + event * 10000 + k * AUX_SIZE * 15.0, 0, -10.0, 5000000 + event * 10000)


def _water(rng):
    w = np.zeros((AUX_SIZE, AUX_SIZE), np.uint8)
    r, c = rng.integers(2, AUX_SIZE - 14, 2)
    w[r:r + 10, c:c + 12] = 1
    return w


def make_c2sms(root: Path, *, events: int = 2, chips: int = 2, seed=0) -> Path:
    """<root>/chips/<uuid>/{s1,s2}/<chip>/: VV, VH (dB), LabelWater (+ a PNG copy); S2 bands and LabelCloud; an
    S2-side LabelWater on chip 0 of every event. Chip 1 of event 0 has a zero border on its first 3 columns."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    for e in range(events):
        event = f"{e:02d}aa{e:04d}-0000-4000-8000-00000000000{e}"
        for k in range(chips):
            water = _water(rng)
            tr = aux_transform(e, k)
            s1 = Path(root) / "chips" / event / "s1" / f"S1A_IW_GRDH_20200{e + 1}10T000000_{k}-0"
            s2 = Path(root) / "chips" / event / "s2" / f"S2A_MSIL1C_20200{e + 1}11T000000_{k}-0"
            sar = rng.normal(-9, 1.5, (2, AUX_SIZE, AUX_SIZE)).astype(np.float32)
            sar[:, water == 1] -= 9
            if e == 0 and k == 1:
                sar[:, :, :3] = 0
            write_tif(s1 / "VV.tif", sar[0], tr, AUX_CRS)
            write_tif(s1 / "VH.tif", sar[1], tr, AUX_CRS)
            write_tif(s1 / "LabelWater.tif", water, tr, AUX_CRS, "uint8")
            Image.fromarray(water * 255).save(s1 / "LabelWater.png")
            for name in ("B02", "B03", "B04", "B08"):
                write_tif(s2 / f"{name}.tif", rng.uniform(100, 3000, (AUX_SIZE, AUX_SIZE)), tr, AUX_CRS, "uint16")
            write_tif(s2 / "LabelCloud.tif", np.zeros((AUX_SIZE, AUX_SIZE)), tr, AUX_CRS, "uint8")
            if k == 0:
                alt = water.copy()
                alt[:2] = 1 - alt[:2]
                write_tif(s2 / "LabelWater.tif", alt, tr, AUX_CRS, "uint8")
    return Path(root)


SEN1_EVENTS = ("Bolivia", "Ghana", "India", "Spain")


def make_sen1(root: Path, *, seed=0, splits=True) -> Path:
    """<root> = Sen1Floods11/v1.1 tree: HandLabeled/{S1Hand,S2Hand,LabelHand}/<Loc>_<id>_<Layer>.tif (S1 in dB, NaN
    no data; labels int16 with -1), STAC items, and the official lists (no header row) incl. Bolivia."""
    rng = np.random.default_rng(seed)
    base = Path(root) / "data" / "flood_events" / "HandLabeled"
    catalog = Path(root) / "catalog" / "sen1floods11_hand_labeled_source"
    keys = {}
    for e, name in enumerate(SEN1_EVENTS):
        for k in range(2):
            water = _water(rng)
            tr = aux_transform(e, k)
            key = f"{name}_{100 + k}"
            sar = rng.normal(-12, 2, (2, AUX_SIZE, AUX_SIZE)).astype(np.float32)
            sar[:, water == 1] -= 8
            sar[:, 0, :4] = np.nan
            write_tif(base / "S1Hand" / f"{key}_S1Hand.tif", sar, tr, AUX_CRS)
            write_tif(base / "S2Hand" / f"{key}_S2Hand.tif", rng.uniform(0, 3000, (13, AUX_SIZE, AUX_SIZE)), tr,
                      AUX_CRS, "uint16")
            label = water.astype(np.int16)
            label[-2:, :] = -1
            write_tif(base / "LabelHand" / f"{key}_LabelHand.tif", label, tr, AUX_CRS, "int16")
            item = {"type": "Feature", "id": key, "properties": {"datetime": f"2019-0{e + 3}-15T00:00:00Z"}}
            (catalog / key).mkdir(parents=True, exist_ok=True)
            (catalog / key / f"{key}.json").write_text(json.dumps(item))
            keys[key] = name
    if splits:
        lists = Path(root) / "splits" / "flood_handlabeled"
        lists.mkdir(parents=True, exist_ok=True)

        def write(name, chips):
            (lists / name).write_text("".join(f"{c}_S1Hand.tif,{c}_LabelHand.tif\n" for c in chips))
        write("flood_train_data.csv", ["Ghana_100", "Ghana_101", "India_100"])
        write("flood_valid_data.csv", ["India_101"])
        write("flood_test_data.csv", ["Spain_100", "Spain_101"])
        write("flood_bolivia_data.csv", ["Bolivia_100", "Bolivia_101"])
    return Path(root)


def make_gf(root: Path, *, seed=0) -> Path:
    """<root>/images/<scene>_<r>_<c>.tif (B, G, R, NIR, SAR DN; calm water at DN 0 inside) and annotations with the
    inverted codes (1 water, 255 dry, 0 unscored on the first row)."""
    rng = np.random.default_rng(seed)
    for e, scene in enumerate(("Russia_013", "Russia Presoy_008", "China_072")):
        water = _water(rng)
        tr = aux_transform(e, 0)
        optical = rng.uniform(1, 255, (4, AUX_SIZE, AUX_SIZE))
        sar = rng.uniform(20, 200, (1, AUX_SIZE, AUX_SIZE))
        sar[0][water == 1] = 0
        sar[0, :, :2] = 0
        write_tif(Path(root) / "images" / f"{scene}_0_0.tif", np.concatenate([optical, sar]), tr, AUX_CRS,
                  tags={"ACQUISITION_DATE": f"2020-0{e + 4}-20"})
        code = np.where(water == 1, 1, 255).astype(np.uint8)
        code[0, :] = 0
        write_tif(Path(root) / "annotations" / f"{scene}_0_0.tif", code, tr, AUX_CRS, "uint8")
    return Path(root)
