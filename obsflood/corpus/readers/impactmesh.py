"""ImpactMesh-Flood (the Hugging Face tree: split lists and uncompressed tars per split and modality).

Rules (dossier impactmesh; TRACE-Flood prepare/impactmesh.py):
- every id of the train / val / test lists is a tile; official_split train / val / test / holdout (holdout ids are a
  subset of test and keep the tar split 'test' as `part`); event `impactmesh:EMSR<n>`, aoi `EMSR<n>_<aoi>`;
- tar members are indexed once from their headers (safe-name checks) and the index (offset of the data, size) is
  cached in cache_root/impactmesh/<split>_<MOD>.json; members are then read by seek (os.pread windows for the zarr
  zips, GDAL /vsisubfile paths for the GeoTIFFs), never through a tarfile scan;
- tiles of name-only activations (SealedCodes.impactmesh_name_only: Kuro TEST and GEOID reserved codes) get their
  metadata from the NAME only (footprint = name_bounds in the zone resolve_epsg finds; post date from the catalogue
  dates of SealedCodes.name_only_dates, else ''): none of their tar members is opened before the sealed stage; then
  S1RTC and DEM only for the label-free T1 build of 'seal predict-t1' (a reader with sealed_inputs set, by
  corpus.build.run_build(sealed_inputs=True)), and the MASK only inside the one sealed read (load_labels after
  check_label_access passed with a covering SealedSession);
- other tiles: times from the S1RTC zarr metadata (t2 = post, t1 and t0 = pre, t3 = post2; the t2 instant is kept as
  note post_time for the same-day pass choice of inputs.s1rtc), grid from the zarr x/y pixel centres in the resolved
  UTM zone (the MASK is a label and is not opened for metadata);
- inputs: S1RTC dB (4, 2, 256, 256) checked as TRACE did (float bands in dB, no CF packing or masking, NaN fill, VV/VH
  order, t2 known, times ascending); valid = finite, != -9999 and inside (-60, 40) dB; pre = [t0, t1] without NaT
  timesteps and without t0 when it duplicates t1 (same instant or equal bands); post2 = t3; dem from the DEM tif;
- labels: MASK codes {-1: U, 0: D, 1: O, 2: N}.
"""
from __future__ import annotations

import functools
import io
import itertools
import json
import os
import re
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

import numpy as np

from ...geo import Grid, transform_bounds, transform_points
from ...io import read_json_or, sha256_file, write_json
from ...schema import DRY, NEW, OLD, UNKNOWN
from ...store import SealedAccessError
from .base import NativeInputs, NativeLabels, Reader, iso_day, parse_transform
from .rasters import HeaderGrid, check_stack, decode_labels, fraction, header, read_codes, read_dem

IM_SPLITS = ("train", "val", "test")
IM_SPLIT_FILES = {"train": "split/impactmesh_flood_train.txt", "val": "split/impactmesh_flood_val.txt",
                  "test": "split/impactmesh_flood_test.txt", "holdout": "split/impactmesh_flood_test_holdout.txt"}
# third-party copies of the lists (dossier impactmesh 2): a mismatch means a revised dataset (logged, not refused)
IM_REFERENCE = {"train": (19448, "f7b0d7b9650171b97ac65a1d1543c504cd46855ac221c2864e78d4d38a871038"),
                "val": (2171, "895f8b931d62be04d50eae9139905b383cca0fc818a2dbe270f4cb769ed9f5a8"),
                "test": (2959, "a73188e0226896dfc24f77f9b191c7ffc3d90be23991473dfe47cec3e7fb8ab9"),
                "holdout": (562, "8d095b68b271fbe6e7735175d265fb6e3d27634405a31a3ced61cf6b09cbab64")}
IM_SUFFIX = {"S2L2A": "_S2L2A.zarr.zip", "S1RTC": "_S1RTC.zarr.zip", "DEM": "_DEM.tif", "MASK": "_annotation_flood.tif"}
IM_TIMESTEPS = ("pre_month", "pre_event", "event", "post_event")
T_PRE_MONTH, T_PRE_EVENT, T_EVENT, T_POST_EVENT = 0, 1, 2, 3
IM_PATCH = re.compile(r"^EMSR(?P<emsr>\d+)_(?P<aoi>\d+)_(?P<mgrs>(?P<zone>\d{2})(?P<band>[C-HJ-NP-X])"
                      r"(?P<sq>[A-HJ-NP-Z]{2}))_x(?P<x>\d+)_y(?P<y>\d+)$")
IM_TILE_PX, IM_RES_M, IM_PAD_M = 256, 10.0, 2560.0
MGRS_COLUMNS = ("ABCDEFGH", "JKLMNPQR", "STUVWXYZ")      # 100 km column letters by (zone - 1) % 3
MGRS_BANDS = "CDEFGHJKLMNPQRSTUVWX"                      # 8 degree latitude bands from -80 (X spans 72-84)
S2_TILE_M = 109800.0
ZONE_TOLERANCE_M = IM_TILE_PX * IM_RES_M                 # one patch beyond the S2 tile edge
BAND_TOLERANCE_DEG = 1.5
NODATA = -9999.0
DB_RANGE = (-60.0, 40.0)
YEARS = (2014, 2027)
MASK_CODES = {-1: UNKNOWN, 0: DRY, 1: OLD, 2: NEW}
CRS_RULE = ("utm zone resolved from the MGRS square: the name zone or a neighbour, either hemisphere in bands M and "
            "N (exactly one candidate)")


# ------------------------------------------------------------------ names
def parse_patch_id(pid: str) -> dict:
    """The fields of an ImpactMesh patch id (EMSR<n>_<aoi>_<MGRS>_x<x>_y<y>); ValueError off the grammar."""
    match = IM_PATCH.match(str(pid))
    if match is None:
        raise ValueError(f"ImpactMesh patch id {str(pid)[:60]!r} does not match the registered grammar")
    zone, band = int(match.group("zone")), match.group("band")
    emsr = int(match.group("emsr"))
    if not 1 <= zone <= 60:
        raise ValueError(f"ImpactMesh patch id {pid!r}: UTM zone {zone} outside 1-60")
    return {"emsr": emsr, "event": f"EMSR{emsr}", "aoi": int(match.group("aoi")), "mgrs": match.group("mgrs"),
            "zone": zone, "band": band, "square": match.group("sq"),
            "mgrs_epsg": (32600 if band >= "N" else 32700) + zone,
            "x": int(match.group("x")), "y": int(match.group("y"))}


def event_of(pid: str) -> str:
    """The CEMS activation 'EMSR<n>' of a patch id."""
    return parse_patch_id(pid)["event"]


def group_of(pid: str) -> str:
    """The event-AOI group 'EMSR<n>_<aoi>' of a patch id."""
    p = parse_patch_id(pid)
    return f"{p['event']}_{p['aoi']}"


def _neighbours(zone: int) -> tuple[int, int, int]:
    return zone, zone % 60 + 1, (zone - 2) % 60 + 1                    # the name zone, east, west (60 <-> 1)


def _project(src: str, dst: str, xs: list, ys: list) -> tuple[np.ndarray, np.ndarray]:
    """geo.transform_points for any count (pyproj reads a one-element array as a scalar point: padded)."""
    if len(xs) == 1:
        px, py = transform_points(src, dst, [xs[0], xs[0]], [ys[0], ys[0]])
        return px[:1], py[:1]
    return transform_points(src, dst, xs, ys)


def resolve_epsgs(ids: Iterable[str], *, strict: bool = True) -> dict[str, int | None]:
    """{patch id: EPSG of the UTM zone its x / y and data use}, from the names alone (CRS_RULE): the patch centre read
    in a candidate zone must fall inside the S2 tile of the MGRS square (easting) and inside its latitude band.
    strict: ValueError naming the patches without exactly one candidate; else those map to None."""
    half = IM_TILE_PX * IM_RES_M / 2.0
    parsed = {pid: parse_patch_id(pid) for pid in dict.fromkeys(ids)}
    hits: dict[str, list[int]] = {pid: [] for pid in parsed}
    jobs = defaultdict(list)                              # (candidate EPSG, MGRS EPSG) -> patch ids
    for pid, p in parsed.items():
        if p["square"][0] not in MGRS_COLUMNS[(p["zone"] - 1) % 3]:
            continue                                      # a column letter outside the zone's set: no candidate
        bases = {p["mgrs_epsg"] - p["zone"]} | ({32600, 32700} if p["band"] in "MN" else set())
        for base in sorted(bases):
            for zone in _neighbours(p["zone"]):
                jobs[(base + zone, p["mgrs_epsg"])].append(pid)
    for (candidate, mgrs_epsg), pids in sorted(jobs.items()):
        cx = [parsed[q]["x"] - IM_RES_M / 2.0 + half for q in pids]          # patch centre from the top-left
        cy = [parsed[q]["y"] + IM_RES_M / 2.0 - half for q in pids]          # pixel centre the name gives
        ex, _ = _project(f"EPSG:{candidate}", f"EPSG:{mgrs_epsg}", cx, cy)
        _, lat = _project(f"EPSG:{candidate}", "EPSG:4326", cx, cy)
        for q, e, phi in zip(pids, ex.tolist(), lat.tolist()):
            p = parsed[q]
            start = 100000.0 * (MGRS_COLUMNS[(p["zone"] - 1) % 3].index(p["square"][0]) + 1)
            band = MGRS_BANDS.index(p["band"])
            south, north = -80.0 + 8.0 * band, (84.0 if p["band"] == "X" else -72.0 + 8.0 * band)
            if start - ZONE_TOLERANCE_M <= e <= start + S2_TILE_M + ZONE_TOLERANCE_M \
                    and south - BAND_TOLERANCE_DEG <= phi <= north + BAND_TOLERANCE_DEG:
                hits[q].append(candidate)
    bad = {pid: c for pid, c in hits.items() if len(c) != 1}
    if bad and strict:
        first = sorted(bad)[:5]
        raise ValueError(f"ImpactMesh: the UTM zone of {len(bad)} patch(es) is not resolved from the name ("
                         f"{CRS_RULE}; first {[(q, bad[q]) for q in first]}); refusing")
    return {pid: (c[0] if len(c) == 1 else None) for pid, c in hits.items()}


@functools.lru_cache(maxsize=65536)
def resolve_epsg(pid: str) -> int:
    """resolve_epsgs for one patch (strict; cached)."""
    return int(resolve_epsgs([pid])[pid])


def name_grid(pid: str, epsg: int) -> Grid:
    """The 256 px grid the name implies: (x, y) read as the top-left pixel centre."""
    p = parse_patch_id(pid)
    return Grid(f"EPSG:{int(epsg)}", (IM_RES_M, 0.0, p["x"] - IM_RES_M / 2.0, 0.0, -IM_RES_M, p["y"] + IM_RES_M / 2.0),
                IM_TILE_PX, IM_TILE_PX)


def name_bounds(pid: str, *, epsg: int | None = None, size_px: int = IM_TILE_PX, res_m: float = IM_RES_M,
                pad_m: float = IM_PAD_M) -> tuple[str, list[float]]:
    """(CRS, [x0, y0, x1, y1]) from the name alone, padded by one tile on every side, so the box holds the tile
    whichever point of it the name refers to."""
    p = parse_patch_id(pid)
    x0, y1 = p["x"] - res_m / 2.0, p["y"] + res_m / 2.0
    x1, y0 = x0 + size_px * res_m, y1 - size_px * res_m
    return f"EPSG:{epsg if epsg is not None else resolve_epsg(pid)}", [x0 - pad_m, y0 - pad_m, x1 + pad_m, y1 + pad_m]


def crs_resolution(epsgs: Mapping[str, int]) -> dict:
    """Counts of resolved zones against the names' MGRS zones (name_zone, east/west neighbour, other hemisphere)."""
    counts = {"name_zone": 0, "east_neighbour": 0, "west_neighbour": 0, "other_hemisphere": 0}
    events: dict[str, int] = defaultdict(int)
    for pid, epsg in epsgs.items():
        if epsg is None:
            continue
        p = parse_patch_id(pid)
        zone = int(epsg) % 100
        kind = "name_zone" if zone == p["zone"] else "east_neighbour" if zone == p["zone"] % 60 + 1 \
            else "west_neighbour"
        counts[kind] += 1
        flipped = int(epsg) // 100 != p["mgrs_epsg"] // 100
        counts["other_hemisphere"] += int(flipped)
        if kind != "name_zone" or flipped:
            events[p["event"]] += 1
    return {"rule": CRS_RULE, "tiles": sum(e is not None for e in epsgs.values()), **counts,
            "neighbour_zone_events": dict(sorted(events.items()))}


# ------------------------------------------------------------------ split lists
def _read_ids(path: Path) -> list[str]:
    ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    bad = [i for i in ids if not IM_PATCH.match(i)]
    if bad:
        raise ValueError(f"{path}: {len(bad)} line(s) are not ImpactMesh patch ids (first {bad[:3]})")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate patch ids")
    return ids


def read_split_lists(hf_root: Path) -> dict:
    """{"ids": {train, val, test, holdout: [ids]}, "sha256", "reference_match", "warnings"}. Strict: the grammar on
    every line, unique ids, train / val / test pairwise disjoint, holdout inside test; a holdout event that also
    holds other tiles is a warning (recorded), not a refusal."""
    root = Path(hf_root)
    ids, sha, match, warnings = {}, {}, {}, []
    for split, rel in IM_SPLIT_FILES.items():
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"ImpactMesh split list {path} missing (download split/* first)")
        ids[split], sha[split] = _read_ids(path), sha256_file(path)
        match[split] = (len(ids[split]), sha[split]) == IM_REFERENCE[split]
    for a, b in itertools.combinations(IM_SPLITS, 2):
        common = set(ids[a]) & set(ids[b])
        if common:
            raise ValueError(f"ImpactMesh splits {a} and {b} share {len(common)} ids (first {sorted(common)[:3]})")
    outside = set(ids["holdout"]) - set(ids["test"])
    if outside:
        raise ValueError(f"ImpactMesh holdout ids outside the test list: {sorted(outside)[:3]}")
    held = set(ids["holdout"])
    holdout_events = {event_of(p) for p in held}
    mixed = sorted({event_of(p) for s in IM_SPLITS for p in ids[s] if p not in held} & holdout_events)
    if mixed:
        warnings.append(f"{len(mixed)} holdout event(s) also hold non-holdout tiles")
    return {"ids": ids, "sha256": sha, "reference_match": match, "warnings": warnings}


# ------------------------------------------------------------------ tar members
def _modality(tar_path: Path, suffix: str) -> str:
    modality = Path(tar_path).name.split(".")[0]
    if IM_SUFFIX.get(modality) != suffix:
        raise ValueError(f"{tar_path}: modality {modality!r} does not use the suffix {suffix}")
    return modality


def index_members(tar: tarfile.TarFile, modality: str, suffix: str, where) -> dict[str, tuple[int, int]]:
    """patch id -> (offset of the member's data, size) from member headers only. Refuses non-regular members, path
    escape, members outside <MOD>/, other suffixes, ids off the grammar and duplicate ids."""
    out: dict[str, tuple[int, int]] = {}
    for info in tar:
        name = info.name[2:] if info.name.startswith("./") else info.name
        if info.isdir() and name.rstrip("/") == modality:
            continue
        if not info.isreg():
            raise ValueError(f"{where}: non-regular member {info.name!r} refused")
        parts = name.split("/")
        if name.startswith("/") or "\\" in name or len(parts) != 2 or any(p in ("", ".", "..") for p in parts):
            raise ValueError(f"{where}: member {info.name!r} escapes the <modality>/<patch id> layout")
        if parts[0] != modality:
            raise ValueError(f"{where}: member {info.name!r} outside the modality folder {modality}/")
        if not parts[1].endswith(suffix):
            raise ValueError(f"{where}: member {info.name!r} lacks the suffix {suffix}")
        pid = parts[1][: -len(suffix)]
        parse_patch_id(pid)
        if pid in out:
            raise ValueError(f"{where}: duplicate member for {pid}")
        out[pid] = (int(info.offset_data), int(info.size))
    return out


def _identity(path: Path) -> dict:
    stat = path.stat()
    return {"path": path.as_posix(), "bytes": int(stat.st_size), "mtime": int(stat.st_mtime)}


def member_index(tar_path: Path, cache_path: Path | None = None) -> dict[str, tuple[int, int]]:
    """The member index of one <split>/<MOD>.tar, from the cache when the tar is unchanged (size, mtime), else from
    one scan of the member headers (written to the cache atomically)."""
    tar_path = Path(tar_path)
    if not tar_path.is_file():
        raise FileNotFoundError(f"{tar_path}: ImpactMesh tar missing")
    modality = tar_path.name.split(".")[0]
    suffix = IM_SUFFIX.get(modality)
    if suffix is None:
        raise ValueError(f"{tar_path}: unknown modality {modality!r}")
    identity = _identity(tar_path)
    if cache_path is not None:
        cached = read_json_or(cache_path)
        if isinstance(cached, dict) and cached.get("tar") == identity and isinstance(cached.get("members"), dict):
            return {k: (int(v[0]), int(v[1])) for k, v in cached["members"].items()}
    _modality(tar_path, suffix)
    with tarfile.open(tar_path, "r:") as tar:              # uncompressed tars only: members are read by seek
        members = index_members(tar, modality, suffix, tar_path)
    for pid, (offset, size) in members.items():
        if offset < 0 or size < 0 or offset + size > identity["bytes"]:
            raise ValueError(f"{tar_path}: member {pid} lies outside the file")
    if cache_path is not None:
        write_json(cache_path, {"tar": identity, "modality": modality, "count": len(members),
                                "members": {k: list(v) for k, v in sorted(members.items())}})
    return members


class MemberFile(io.RawIOBase):
    """A read-only, seekable window [offset, offset + size) of a file, read with positional reads (no shared file
    position: several windows of one tar may be open at once)."""

    def __init__(self, path: Path, offset: int, size: int):
        super().__init__()
        self._fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_BINARY", 0))
        self._offset, self._size, self._pos = int(offset), int(size), 0
        self.name = f"{path}@{offset}+{size}"

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        position = base + int(offset)
        if position < 0:
            raise ValueError("negative seek position")
        self._pos = position
        return position

    def readinto(self, buffer) -> int:
        remaining = self._size - self._pos
        if remaining <= 0:
            return 0
        view = memoryview(buffer).cast("B")
        count = min(len(view), remaining)
        if hasattr(os, "pread"):
            data = os.pread(self._fd, count, self._offset + self._pos)
        else:                                               # pragma: no cover - platforms without pread
            os.lseek(self._fd, self._offset + self._pos, os.SEEK_SET)
            data = os.read(self._fd, count)
        view[:len(data)] = data
        self._pos += len(data)
        return len(data)

    def close(self) -> None:
        if not self.closed:
            os.close(self._fd)
        super().close()


def open_member(tar_path: Path, offset: int, size: int):
    """A buffered, seekable file object over one tar member (zipfile reads zarr zips through it)."""
    return io.BufferedReader(MemberFile(tar_path, offset, size), buffer_size=1 << 16)


def vsi_path(tar_path: Path, offset: int, size: int) -> str:
    """A GDAL path to one tar member (GeoTIFFs are read in place, without extraction)."""
    return f"/vsisubfile/{int(offset)}_{int(size)},{Path(tar_path).as_posix()}"


# ------------------------------------------------------------------ zarr format 2 without the zarr library
def _decode_codec(config: Mapping | None, data: bytes) -> bytes:
    if not config:
        return data
    codec = str(config.get("id"))
    if codec == "zlib":
        import zlib
        return zlib.decompress(data)
    if codec == "gzip":
        import gzip
        return gzip.decompress(data)
    try:
        import numcodecs
    except ImportError as error:
        raise ImportError(f"zarr codec {codec!r} needs numcodecs (pip install numcodecs)") from error
    return bytes(numcodecs.get_codec(dict(config)).decode(data))


def _vlen_utf8(data: bytes) -> np.ndarray:
    count = int(np.frombuffer(data[:4], "<u4")[0])
    items, pos = [], 4
    for _ in range(count):
        size = int(np.frombuffer(data[pos:pos + 4], "<u4")[0])
        items.append(data[pos + 4:pos + 4 + size].decode("utf-8"))
        pos += 4 + size
    return np.asarray(items, dtype=object)


def _decode_filter(config: Mapping, data):
    if str(config.get("id")) in ("vlen-utf8", "vlen_utf8"):
        return _vlen_utf8(bytes(data))
    try:
        import numcodecs
    except ImportError as error:
        raise ImportError(f"zarr filter {config.get('id')!r} needs numcodecs") from error
    return numcodecs.get_codec(dict(config)).decode(data)


def _fill_value(value, dtype):
    if dtype is None or dtype.kind in "USO":
        return ""
    if value is None:
        return 0
    if dtype.kind == "f":
        return {"NaN": np.nan, "Infinity": np.inf, "-Infinity": -np.inf}.get(value, value)
    if dtype.kind in "Mm":
        return np.array(int(value), "i8").view(dtype)
    return value


class ZipZarr:
    """A zarr format 2 store inside a zip (path or seekable file object): consolidated metadata (or plain .zarray
    files); uncompressed, zlib and gzip chunks natively, other codecs through numcodecs when installed."""

    def __init__(self, source):
        self._zip = zipfile.ZipFile(source)
        self._names = set(self._zip.namelist())
        self.prefix = ""
        if ".zmetadata" not in self._names and ".zgroup" not in self._names:
            roots = sorted({n.split("/", 1)[0] + "/" for n in self._names
                            if n.count("/") == 1 and n.endswith(("/.zmetadata", "/.zgroup"))})
            if len(roots) != 1:
                self._zip.close()
                raise ValueError(f"{getattr(source, 'name', source)}: no zarr group at the root of the zip")
            self.prefix = roots[0]
        consolidated = self._json(".zmetadata")
        self.consolidated = consolidated is not None
        self._meta = consolidated["metadata"] if consolidated else None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._zip.close()

    def _json(self, key: str):
        name = self.prefix + key
        return json.loads(self._zip.read(name).decode("utf-8")) if name in self._names else None

    def _metadata(self, key: str):
        return self._meta.get(key) if self._meta is not None else self._json(key)

    def has(self, name: str) -> bool:
        return self._metadata(f"{name}/.zarray") is not None

    def attrs(self, name: str = "") -> dict:
        return dict(self._metadata(f"{name}/.zattrs" if name else ".zattrs") or {})

    def info(self, name: str) -> dict:
        meta = self._metadata(f"{name}/.zarray")
        if meta is None:
            raise KeyError(f"zarr array {name!r} missing")
        return dict(meta)

    def array(self, name: str) -> np.ndarray:
        meta = self.info(name)
        if int(meta.get("zarr_format", 2)) != 2:
            raise ValueError(f"zarr array {name!r}: only zarr format 2 is read")
        shape, chunks = tuple(meta["shape"]), tuple(meta["chunks"])
        obj = meta["dtype"] == "|O"
        dtype = None if obj else np.dtype(meta["dtype"])
        order, sep = meta.get("order", "C"), meta.get("dimension_separator") or "."
        out = np.empty(shape, object if obj else dtype)
        out[...] = _fill_value(meta.get("fill_value"), dtype)
        grid = [range(-(-s // c)) for s, c in zip(shape, chunks)]
        for index in itertools.product(*grid):
            key = self.prefix + f"{name}/" + (sep.join(map(str, index)) if shape else "0")
            if key not in self._names:
                continue                                     # missing chunk -> fill_value
            data = _decode_codec(meta.get("compressor"), self._zip.read(key))
            for flt in reversed(meta.get("filters") or []):
                data = _decode_filter(flt, data)
            chunk = np.asarray(data, object) if obj else np.frombuffer(data, dtype)
            chunk = chunk.reshape(chunks, order=order)
            if not shape:
                out[()] = chunk[()]
                continue
            target = tuple(slice(i * c, min((i + 1) * c, s)) for i, c, s in zip(index, chunks, shape))
            out[target] = chunk[tuple(slice(0, t.stop - t.start) for t in target)]   # edge chunks are cropped
        return out


# ------------------------------------------------------------------ times and metadata
def _parse_instant(text: str) -> np.datetime64:
    value = str(text).strip().replace(" ", "T", 1)
    for tail in ("Z", "+00:00", "+0000", "UTC"):
        if value.endswith(tail):
            value = value[: -len(tail)].strip()
    if re.search(r"[+-]\d{2}:?\d{2}$", value[10:]):
        raise ValueError(f"time reference {text!r} with a non-UTC offset")
    return np.datetime64(value, "ns")


def _iso(value: np.datetime64) -> str:
    return "" if np.isnat(value) else str(np.datetime_as_string(value.astype("datetime64[s]"), unit="s"))


CF_UNITS_NS = {"nanoseconds": 1, "microseconds": 10 ** 3, "milliseconds": 10 ** 6, "seconds": 10 ** 9,
               "minutes": 60 * 10 ** 9, "hours": 3600 * 10 ** 9, "days": 86400 * 10 ** 9}
CF_CALENDARS = ("", "standard", "gregorian", "proleptic_gregorian")


def decode_times(values, attrs: Mapping | None = None) -> list[str]:
    """ISO UTC instants ('' = missing) from a time array: datetime64, CF-encoded numbers ('<unit> since <ref>',
    standard calendars) or strings. Each known year must lie in YEARS (a wrong epoch or unit is caught)."""
    attrs = dict(attrs or {})
    values = np.asarray(values).ravel()
    kind = values.dtype.kind
    if kind == "M":
        out = [_iso(v) for v in values.astype("datetime64[ns]")]
    elif kind in "iuf":
        match = re.match(r"^\s*([A-Za-z]+?)s?\s+since\s+(.+?)\s*$", str(attrs.get("units") or ""))
        unit = (match.group(1).lower() + "s") if match else ""
        if unit not in CF_UNITS_NS:
            raise ValueError(f"time array without CF units: {attrs.get('units')!r}")
        if str(attrs.get("calendar") or "").lower() not in CF_CALENDARS:
            raise ValueError(f"time calendar {attrs.get('calendar')!r} not registered")
        reference = _parse_instant(match.group(2))
        missing = {float(v) for v in (attrs.get("_FillValue"), attrs.get("missing_value")) if v is not None}
        out = []
        for v in values:
            if (kind == "f" and not np.isfinite(v)) or float(v) in missing \
                    or (kind == "i" and int(v) == np.iinfo(np.int64).min):
                out.append("")
                continue
            ns = int(round(float(v) * CF_UNITS_NS[unit])) if kind == "f" else int(v) * CF_UNITS_NS[unit]
            out.append(_iso(reference + np.timedelta64(ns, "ns")))
    elif kind in "USO":
        out = ["" if str(v).strip().lower() in ("", "nat", "none", "nan", "null") else _iso(_parse_instant(str(v)))
               for v in values]
    else:
        raise ValueError(f"time array of dtype {values.dtype} cannot be decoded")
    for t in out:
        if t and not YEARS[0] <= int(t[:4]) <= YEARS[1]:
            raise ValueError(f"decoded acquisition time {t} outside {YEARS}: check the time encoding")
    return out


def _store_times(store) -> tuple[list[str], str]:
    if store.has("time"):
        return decode_times(store.array("time"), store.attrs("time")), "time_array"
    stamps = store.attrs().get("datetime")
    if isinstance(stamps, str):
        return decode_times(np.asarray(stamps.split(";"), dtype=object)), "attrs_datetime"
    return [], "absent"


def _store_epsg(store) -> int | None:
    for name in ("spatial_ref", "crs"):
        if not store.has(name):
            continue
        attrs = store.attrs(name)
        if attrs.get("epsg") is not None:
            return int(attrs["epsg"])
        wkt = attrs.get("crs_wkt") or attrs.get("spatial_ref")
        if wkt:
            from pyproj import CRS
            code = CRS.from_wkt(str(wkt)).to_epsg()
            return int(code) if code else None
    root = store.attrs()
    if root.get("epsg") is not None:
        return int(root["epsg"])
    return None


def _store_metadata(store) -> dict:
    """Everything of an S1RTC store except the `bands` values: times, band names, x/y centres, EPSG, attrs."""
    times, source = _store_times(store)
    names = [str(b) for b in np.asarray(store.array("band")).ravel()] if store.has("band") else []
    coords = {k: np.asarray(store.array(k), np.float64).ravel() if store.has(k) else None for k in ("x", "y")}
    dims = store.attrs("bands").get("_ARRAY_DIMENSIONS") if store.has("bands") else None
    return {"times": times, "time_source": source, "band_names": names, "x": coords["x"], "y": coords["y"],
            "epsg": _store_epsg(store), "attrs": store.attrs(), "dims": dims,
            "bands_info": store.info("bands") if store.has("bands") else None}


def read_im_metadata(source) -> dict:
    """Metadata of one S1RTC store (path or seekable file object, e.g. a tar member window): never reads `bands`."""
    with ZipZarr(source) as store:
        return _store_metadata(store)


CF_PACKING = ("scale_factor", "add_offset")
CF_MASKING = ("missing_value", "valid_min", "valid_max", "valid_range")
DB_UNITS = re.compile(r"^\s*(db|decibels?)\b", re.IGNORECASE)    # "dB", "dB re 1 m2/m2", "decibel"; never "dBm"


def check_bands(info: Mapping | None, attrs: Mapping | None, where) -> None:
    """Refuses a `bands` array the reader would misread: non-float dtype, CF packing or masking attributes, units
    other than dB (absent accepted), a chunk fill_value or _FillValue other than NaN (null included)."""
    if info is None:
        raise ValueError(f"{where}: no bands array")
    attrs = dict(attrs or {})
    dtype = np.dtype(info["dtype"]) if info.get("dtype") not in (None, "|O") else None
    if dtype is None or dtype.kind != "f":
        raise ValueError(f"{where}: bands of dtype {info.get('dtype')}; only float arrays are read")
    packed = [k for k in CF_PACKING if k in attrs]
    if packed:
        raise ValueError(f"{where}: CF-packed bands ({', '.join(packed)}) are not decoded; refusing")
    masked = [k for k in CF_MASKING if k in attrs]
    if masked:
        raise ValueError(f"{where}: CF-masked bands ({', '.join(masked)}) are not decoded (masked values would read "
                         "as data); refusing")
    units = attrs.get("units")
    if units is not None and str(units).strip() and not DB_UNITS.match(str(units)):
        raise ValueError(f"{where}: bands units {units!r}; S1RTC is read as dB; refusing")
    fills = [("fill_value", info.get("fill_value"))]
    if "_FillValue" in attrs:
        fills.append(("_FillValue", attrs["_FillValue"]))
    for name, value in fills:
        fill = None if value is None else _fill_value(value, dtype)
        if not (isinstance(fill, (float, np.floating)) and np.isnan(fill)):
            raise ValueError(f"{where}: bands {name} {value!r} is not NaN; a fill value would read as data")


def read_im_zarr(source, where: str = "") -> tuple[np.ndarray, list[str], dict]:
    """(bands float32 (T, C, H, W), ISO time or '' per t, meta) of an S1RTC store; check_bands first."""
    where = where or str(getattr(source, "name", source))
    with ZipZarr(source) as store:
        meta = _store_metadata(store)
        check_bands(meta["bands_info"], store.attrs("bands") if store.has("bands") else None, where)
        bands = np.asarray(store.array("bands"), np.float32)
    times = meta.pop("times")
    if bands.ndim != 4:
        raise ValueError(f"{where}: bands of shape {bands.shape}, expected (time, band, y, x)")
    if meta["dims"] is not None and list(meta["dims"]) != ["time", "band", "y", "x"]:
        raise ValueError(f"{where}: bands dimensions {meta['dims']}, expected [time, band, y, x]")
    if not times:
        times = [""] * bands.shape[0]
    if len(times) != bands.shape[0]:
        raise ValueError(f"{where}: {len(times)} times for {bands.shape[0]} timesteps")
    return bands, times, meta


def centre_transform(x: np.ndarray, y: np.ndarray) -> tuple:
    """Affine transform of a grid given by its pixel-centre coordinates."""
    a = float(x[-1] - x[0]) / max(len(x) - 1, 1)
    e = float(y[-1] - y[0]) / max(len(y) - 1, 1)
    return (a, 0.0, float(x[0]) - a / 2.0, 0.0, e, float(y[0]) - e / 2.0)


def duplicate_pre(times: list[str], bands: np.ndarray | None = None) -> str:
    """'same_time' | 'equal_bands' | '' : t0 (pre-month) repeating t1 (pre-event)."""
    if times[T_PRE_MONTH] and times[T_PRE_MONTH] == times[T_PRE_EVENT]:
        return "same_time"
    if bands is not None and np.array_equal(bands[T_PRE_MONTH], bands[T_PRE_EVENT], equal_nan=True):
        return "equal_bands"
    return ""


# ------------------------------------------------------------------ the reader
class ImpactMeshReader(Reader):
    """ImpactMesh-Flood Hugging Face tree (module docstring). `sealed_inputs` (False) lets load_inputs open the S1RTC
    and DEM members of name-only tiles: set only for the label-free T1 build of the sealed stage."""
    dataset = "impactmesh"
    asserts = "DON"
    label_source = "cems_mixed"
    sealed_inputs = False

    def __init__(self, local, cfg=None, sealed=None):
        super().__init__(local, cfg, sealed)
        self._lists: dict | None = None
        self._indexes: dict[tuple[str, str], dict] = {}

    @property
    def root(self) -> Path:
        override = (self.local.extra or {}).get("impactmesh_hf")
        if override:
            from ...config import resolve
            return resolve(override)
        return Path(self.local.raw_root("impactmesh"))

    @property
    def cache_dir(self) -> Path:
        return Path(self.local.cache_root) / "impactmesh"

    def lists(self) -> dict:
        """The verified split lists (read once; a revised revision is logged, not refused)."""
        if self._lists is None:
            self._lists = read_split_lists(self.root)
            for warning in self._lists["warnings"]:
                self.log.warning(f"impactmesh split lists: {warning}")
            changed = [s for s, ok in self._lists["reference_match"].items() if not ok]
            if changed:
                self.log.warning(f"impactmesh split lists differ from the reference copies ({changed}): a revised "
                                 "dataset revision; ids are taken as listed")
        return self._lists

    def membership(self) -> dict[str, tuple[str, str]]:
        """pid -> (tar split, official split): holdout ids keep the tar split 'test'."""
        ids = self.lists()["ids"]
        held = set(ids["holdout"])
        out = {}
        for split in IM_SPLITS:
            for pid in ids[split]:
                out[pid] = (split, "holdout" if pid in held else split)
        return out

    def size_hint(self) -> int | None:
        return sum(len(self.lists()["ids"][s]) for s in IM_SPLITS)

    def index(self, split: str, modality: str) -> dict[str, tuple[int, int]]:
        """The cached member index of <split>/<MOD>.tar."""
        key = (split, modality)
        if key not in self._indexes:
            tar = self.root / split / f"{modality}.tar"
            cache = self.cache_dir / f"{split}_{modality}.json"
            if not cache.is_file():
                self.log.info(f"impactmesh: indexing {tar} (member headers; cached in {cache})")
            self._indexes[key] = member_index(tar, cache)
        return self._indexes[key]

    def prepare_workers(self, rows: Sequence[Mapping], *, inputs: bool = True, labels: bool = False,
                        sealed_inputs: bool = False) -> None:
        """Index the tars a build of `rows` opens (S1RTC and DEM for inputs, MASK for labels) once, before the
        workers start; they then load the cached indexes instead of each indexing the same tar."""
        membership = self.membership()
        splits = sorted({membership[str(r["native_id"])][0] for r in rows if str(r["native_id"]) in membership})
        modalities = (["S1RTC", "DEM"] if inputs else []) + (["MASK"] if labels else [])
        for split in splits:
            for modality in modalities:
                self.index(split, modality)

    def member(self, split: str, modality: str, pid: str, *, sealed_ok: bool = False) -> tuple[Path, int, int]:
        """(tar path, data offset, size) of one member; refused for name-only activations unless the caller passed
        the sealed rules (sealed_ok: the label-free sealed T1 build for S1RTC / DEM, a covering SealedSession for the
        MASK)."""
        if self.name_only(pid) and not sealed_ok:
            raise SealedAccessError(f"impactmesh/{pid}: a name-only activation; its tar members are opened only in the "
                                    "sealed stage")
        found = self.index(split, modality).get(pid)
        if found is None:
            raise FileNotFoundError(f"{pid}: no member in {self.root / split / (modality + '.tar')}")
        return self.root / split / f"{modality}.tar", found[0], found[1]

    def name_only(self, pid: str) -> bool:
        """Whether this patch belongs to a name-only (sealed) activation."""
        return self.sealed.im_name_only(parse_patch_id(pid)["event"])

    # -------------------------------------------------------------- discovery
    def discover(self) -> Iterator[dict]:
        """Every listed id: name-only rows from names, the others from their S1RTC metadata."""
        membership = self.membership()
        order = {s: k for k, s in enumerate(IM_SPLITS)}
        pids = sorted(membership, key=lambda p: (order[membership[p][0]], p))
        epsgs = resolve_epsgs(pids, strict=False)
        unresolved = sum(e is None for e in epsgs.values())
        if unresolved:
            self.log.warning(f"impactmesh: the UTM zone of {unresolved} tile(s) is not resolved from the name")
        named = 0
        for pid in pids:
            split, official = membership[pid]
            sealed = self.name_only(pid)
            named += sealed
            try:
                if sealed:
                    row = self._name_row(pid, split, official, epsgs[pid])
                else:
                    row = self._metadata_row(pid, split, official, epsgs[pid])
            except Exception as error:  # noqa: BLE001 - per-tile failure: recorded, discovery continues
                self.record_error(pid, error, sealed=sealed)
                continue
            yield row
        self.log.info(f"impactmesh: {len(pids)} listed tiles ({named} of name-only activations: names only)")

    def _common(self, pid: str, split: str, official: str) -> dict:
        p = parse_patch_id(pid)
        return {"part": split, "official_split": official, "event_id": f"impactmesh:{p['event']}",
                "emsr": p["event"], "aoi": f"{p['event']}_{p['aoi']}"}

    def _name_row(self, pid: str, split: str, official: str, epsg: int | None) -> dict:
        """Metadata of a name-only tile from its name: no tar member is opened."""
        if epsg is None:
            raise ValueError("UTM zone not resolved from the name")
        crs, box = name_bounds(pid, epsg=epsg)
        footprint = transform_bounds(crs, "EPSG:4326", box)
        code = parse_patch_id(pid)["event"]
        post = iso_day(self.sealed.name_only_dates.get(code, ""))
        note = {"name_only": 1, "footprint": "name_bounds_padded",
                "post_date_source": "catalogue" if post else "unknown"}
        return self.row(pid, grid=name_grid(pid, epsg), footprint=footprint, res_m=IM_RES_M, post_date=post,
                        note=note, **self._common(pid, split, official))

    def _metadata_row(self, pid: str, split: str, official: str, epsg: int | None) -> dict:
        tar, offset, size = self.member(split, "S1RTC", pid)
        with open_member(tar, offset, size) as handle:
            meta = read_im_metadata(handle)
        times = list(meta["times"])
        if len(times) != len(IM_TIMESTEPS):
            raise ValueError(f"S1RTC store with {len(times)} timesteps (source {meta['time_source']})")
        grid = self._zarr_grid(pid, meta, epsg)
        duplicate = duplicate_pre(times)
        pre = [t for t in (T_PRE_MONTH, T_PRE_EVENT) if times[t] and not (t == T_PRE_MONTH and duplicate)]
        post = iso_day(times[T_EVENT])
        note = {"time_source": meta["time_source"], "post2_date": iso_day(times[T_POST_EVENT]),
                "pre_duplicate": duplicate, "post_date_source": "s1rtc_t2" if post else "",
                "post_time": times[T_EVENT] if post else "", "EXCLUDED": "" if post else "no_post_time"}
        return self.row(pid, grid=grid, res_m=IM_RES_M, post_date=post,
                        pre_dates=[iso_day(times[t]) for t in pre], note=note, **self._common(pid, split, official))

    def _zarr_grid(self, pid: str, meta: Mapping, epsg: int | None) -> Grid:
        x, y = meta.get("x"), meta.get("y")
        if x is None or y is None or len(x) < 2 or len(y) < 2:
            raise ValueError("S1RTC store without x / y pixel-centre coordinates")
        zarr_epsg = meta.get("epsg")
        resolved = epsg if epsg is not None else zarr_epsg
        if resolved is None:
            raise ValueError("UTM zone resolved neither from the name nor from the store")
        if zarr_epsg is not None and int(zarr_epsg) != int(resolved):
            raise ValueError(f"EPSG resolved from the name {resolved} differs from the store's {zarr_epsg}")
        return Grid(f"EPSG:{int(resolved)}", centre_transform(np.asarray(x), np.asarray(y)), len(x), len(y))

    # -------------------------------------------------------------- inputs
    def load_inputs(self, row: Mapping) -> NativeInputs:
        """S1RTC dB post (t2), pre ([t0, t1] without NaT or duplicate t0), post2 (t3) and the DEM."""
        tile = self.check_row(row)
        pid = str(row["native_id"])
        name_only = self.name_only(pid)
        if name_only and not self.sealed_inputs:
            raise SealedAccessError(f"{tile}: a name-only activation; its S1RTC / DEM members are opened only by the "
                                    "label-free T1 build of the sealed stage")
        split = self.membership().get(pid, (None, None))[0]
        if split is None:
            raise KeyError(f"{tile}: not in the ImpactMesh split lists")
        epsg = resolve_epsgs([pid], strict=False)[pid]
        tar, offset, size = self.member(split, "S1RTC", pid, sealed_ok=name_only)
        with open_member(tar, offset, size) as handle:
            bands, times, meta = read_im_zarr(handle, f"{tile} S1RTC")
        if bands.shape != (len(IM_TIMESTEPS), 2, IM_TILE_PX, IM_TILE_PX):
            raise ValueError(f"{tile}: S1RTC bands {bands.shape}, expected {(4, 2, IM_TILE_PX, IM_TILE_PX)}")
        if meta.get("time_source") == "absent":
            raise ValueError(f"{tile}: S1RTC store without a time array or datetime attribute; refusing")
        if not times[T_EVENT]:
            raise ValueError(f"{tile}: the event acquisition (t2) has no time; refusing")
        names = [str(b).strip().lower() for b in meta.get("band_names") or []]
        if names != ["vv", "vh"]:
            raise ValueError(f"{tile}: S1RTC band names {meta.get('band_names')}, expected VV, VH")
        if times[T_PRE_EVENT] and not times[T_PRE_EVENT] < times[T_EVENT]:
            raise ValueError(f"{tile}: pre-event {times[T_PRE_EVENT]} not before event {times[T_EVENT]}")
        if times[T_PRE_MONTH] and times[T_PRE_EVENT] and not times[T_PRE_MONTH] <= times[T_PRE_EVENT]:
            raise ValueError(f"{tile}: pre-month {times[T_PRE_MONTH]} after pre-event {times[T_PRE_EVENT]}")
        grid = self._zarr_grid(pid, meta, epsg)
        if grid.shape != (IM_TILE_PX, IM_TILE_PX):
            raise ValueError(f"{tile}: x / y coordinates of length {grid.shape}, expected {IM_TILE_PX}")
        duplicate = duplicate_pre(times, bands)
        streams, implausible, fractions = {}, {}, {}
        for t in range(len(IM_TIMESTEPS)):
            x = bands[t]
            finite = np.isfinite(x).all(0) & (x != NODATA).all(0)
            ok = finite & (x > DB_RANGE[0]).all(0) & (x < DB_RANGE[1]).all(0)
            implausible[IM_TIMESTEPS[t]] = int((finite & ~ok).sum())
            if not times[t]:
                ok[:] = False                                 # a NaT timestep is a missing acquisition
            stream = x.astype(np.float32).copy()
            stream[:, ~ok] = np.nan
            streams[t] = stream
            fractions[IM_TIMESTEPS[t]] = fraction(ok)
        pre_steps = [t for t in (T_PRE_MONTH, T_PRE_EVENT) if times[t] and not (t == T_PRE_MONTH and duplicate)]
        checks: dict = {}
        dem_tar, dem_offset, dem_size = self.member(split, "DEM", pid, sealed_ok=name_only)
        dem_path = vsi_path(dem_tar, dem_offset, dem_size)
        dem_header = header(dem_path)["grid"]
        if dem_header.crs:
            self._check_epsg(tile, dem_header, grid, "DEM")
        check_stack(tile, HeaderGrid.of(grid), [dem_header], "dem", checks)
        dem, _ = read_dem(dem_path)
        extra = {"dem": dem}
        if times[T_POST_EVENT]:
            extra["post2"] = streams[T_POST_EVENT]
        meta_out = {"files": {"S1RTC": f"{tar}@{offset}+{size}", "DEM": dem_path}, "checks": checks,
                    "notes": {"time_source": meta.get("time_source"), "pre_duplicate": duplicate,
                              "post2_date": iso_day(times[T_POST_EVENT]), "times": times,
                              "crs_source": "zarr" if meta.get("epsg") is not None else "name"},
                    "implausible_db_pixels": implausible, "valid_fraction": fractions}
        return NativeInputs(grid=grid, post=streams[T_EVENT], pre=np.stack([streams[t] for t in pre_steps])
                            if pre_steps else np.zeros((0, 2, IM_TILE_PX, IM_TILE_PX), np.float32),
                            post_date=iso_day(times[T_EVENT]), pre_dates=[iso_day(times[t]) for t in pre_steps],
                            extra=extra, meta=meta_out)

    @staticmethod
    def _check_epsg(tile: str, other: HeaderGrid, grid: Grid, role: str) -> None:
        from pyproj import CRS
        if CRS.from_user_input(other.crs) != CRS.from_user_input(grid.crs):
            raise ValueError(f"{tile}: the {role} CRS {other.crs} differs from the resolved {grid.crs}")

    # -------------------------------------------------------------- labels
    def sealed_reason(self, row: Mapping) -> str | None:
        """Tiles of name-only activations (their masks annotate sealed events)."""
        pid = str(row.get("native_id") or "")
        try:
            sealed = self.name_only(pid)
        except ValueError:
            return "not an ImpactMesh patch id"
        return "ImpactMesh tile of a name-only (sealed) activation" if sealed else None

    def load_labels(self, row: Mapping, guard) -> NativeLabels:
        """The MASK of one tile: guard and sealed rules first (check_label_access; a name-only tile passes only inside
        a covering SealedSession), then the member is opened."""
        self.check_label_access(row, guard)
        return self._decode_labels(row, access_checked=True)

    def label_source_exists(self, row: Mapping) -> bool:
        """Whether the tile's MASK member is listed in its tar's member index (existence only: no member is opened,
        nothing is decoded; the sealed read's preflight)."""
        self.check_row(row)
        split = self.membership().get(str(row["native_id"]), (None, None))[0]
        return split is not None and str(row["native_id"]) in self.index(split, "MASK")

    def raw_label_source(self, row: Mapping) -> tuple[str, int] | None:
        """('<split>/MASK.tar:<patch id>', bytes) of the tile's MASK member from its tar's member index, None when it
        is not listed (no member is opened, nothing is decoded)."""
        self.check_row(row)
        pid = str(row["native_id"])
        split = self.membership().get(pid, (None, None))[0]
        if split is None:
            return None
        found = self.index(split, "MASK").get(pid)
        if found is None:
            return None
        return f"{split}/MASK.tar:{pid}", int(found[1])

    def _decode_labels(self, row: Mapping, *, access_checked: bool = False) -> NativeLabels:
        tile = str(row["tile_id"])
        pid = str(row["native_id"])
        split = self.membership().get(pid, (None, None))[0]
        if split is None:
            raise KeyError(f"{tile}: not in the ImpactMesh split lists")
        grid = Grid(str(row["crs"]), parse_transform(row["transform"]), int(float(row["width"])),
                    int(float(row["height"])))
        tar, offset, size = self.member(split, "MASK", pid, sealed_ok=access_checked)
        path = vsi_path(tar, offset, size)
        mask_grid = header(path)["grid"]
        checks: dict = {}
        if mask_grid.crs:
            self._check_epsg(tile, mask_grid, grid, "MASK")
        check_stack(tile, HeaderGrid.of(grid), [mask_grid], "mask", checks)
        label, counts = decode_labels(read_codes(path), self.label_codes(MASK_CODES), f"impactmesh/{tile}")
        return NativeLabels(label=label, label_alt=None, asserts=self.asserts, label_source=self.label_source,
                            meta={"code_counts": counts, "files": {"MASK": path}, "checks": checks})
