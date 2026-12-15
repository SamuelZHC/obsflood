"""ImpactMesh-Flood Sentinel-2 L2A indices on the tile grids (port of the 's2' command of the archived exploratory
fetch tool; the cache files are unchanged, inputs/evidence.py reads them).

ImpactMesh-Flood S2L2A: one zarr zip per patch in <impactmesh_hf>/<split>/S2L2A.tar, read in place like the S1RTC
tar; members of name-only activations are refused by the reader as everywhere else. Per timestep (pre_month,
pre_event, event, post_event): mndwi = (B03 - B11) / (B03 + B11), ndwi = (B03 - B08) / (B03 + B08), clear (SCL in 4
vegetation, 5 bare, 6 water, 7 unclassified when the store has SCL; else every band > 0 and blue reflectance < 0.2),
scl_water (SCL == 6; 255 without SCL), the timestep dates and their offsets (days) from the unified post pass ->
<cache_root>/explore/s2im/impactmesh/<key>.npz (float16 indices, NaN where not clear or not valid). The sign of mndwi
does not depend on a common reflectance offset (L2A baseline >= 04.00 DN offset), so the water rule mndwi > 0 holds
for either DN convention.

A split whose S2L2A.tar is not on disk is read remotely with --remote: the tar on the Hugging Face dataset
(<hf>/datasets/ibm-esa-geospatial/ImpactMesh-Flood/resolve/main/<split>/S2L2A.tar; --hf or HF_ENDPOINT, e.g.
https://hf-mirror.com) is walked header by header with HTTP byte ranges (one 512-byte request per member; the member
index is kept in <cache_root>/explore/s2_members/<split>_walk.json, so an interrupted walk resumes) until every wanted
member is located, and only the wanted members are downloaded, to
<cache_root>/explore/s2_members/<patch id>_S2L2A.zarr.zip (checked to be a zip). Wanted = the ImpactMesh DEV tiles of
the scope without a cache, never a member of a name-only activation (its name is read in the walk, as any tar index
does, but its bytes are never requested). A cached tile is skipped unless force; failures go to
<cache_root>/explore/s2im_errors.jsonl and the run continues.

    python -m obsflood --config configs/mainline.yaml inputs fetch --layers s2im --scope dev
        [--remote [--hf https://hf-mirror.com]] [--tiles-from FILE] [--workers 8] [--force]
"""
from __future__ import annotations

import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import as_completed
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np

from ..config import get
from ..console import banner, progress
from ..io import now_iso, save_npz
from .jrc import (DOWNLOAD_ATTEMPTS, LOG, errors_file, explore_cache_path, explore_root, hidden_tiles,
                  label_free_store, post_pass_date, route, run_tiles, select_tiles, summary, thread_pool,
                  unified_meta)

KIND = "s2im"
NODATA = 255
S2_STEPS = ("pre_month", "pre_event", "event", "post_event")
SCL_CLEAR = (4, 5, 6, 7)
SCL_WATER = 6
BLUE_CLOUD = 0.2
BAND_ALIASES = {"blue": ("B02", "B2", "BLUE"), "green": ("B03", "B3", "GREEN"), "nir": ("B08", "B8", "NIR"),
                "swir1": ("B11", "SWIR1", "SWIR16"), "scl": ("SCL",)}
HF_DATASET = "ibm-esa-geospatial/ImpactMesh-Flood"
HF_DEFAULT = "https://huggingface.co"
USER_AGENT = "obsflood-inputs (python)"
TAR_BLOCK = 512
RANGE_CHUNK = 8 << 20
MEMBERS_DIR = "s2_members"


# ------------------------------------------------------------------ byte ranges of a remote file
class RangeError(RuntimeError):
    """The server answers without byte ranges: reading on would download the whole file."""


def _total_of(content_range: str | None) -> int | None:
    tail = str(content_range or "").rsplit("/", 1)
    return int(tail[1]) if len(tail) == 2 and tail[1].strip().isdigit() else None


class RangeSource:
    """Byte ranges of one remote file over a persistent HTTP(S) connection (through the environment's proxy unless
    no_proxy covers the host). The URL is resolved once through its redirects with a one-byte ranged GET (which
    also gives the file size), and resolved again when a ranged request answers a redirect or 401 / 403 / 404 / 410
    (an expired signed URL). Transient failures are retried with a fresh connection (2, 4, 8 ... s, at most 60)."""

    def __init__(self, url: str, *, timeout: float = 60.0, attempts: int = DOWNLOAD_ATTEMPTS,
                 sleep: Callable[[float], None] = time.sleep):
        self.base, self.timeout, self.attempts, self.sleep = url, float(timeout), int(attempts), sleep
        self.url: str = url
        self.size: int = 0
        self.requests = 0
        self._conn = None
        self._absolute = False
        self._proxy_headers: dict[str, str] = {}
        self.resolve()

    def resolve(self) -> None:
        last: BaseException | None = None
        for attempt in range(1, self.attempts + 1):
            try:
                request = urllib.request.Request(self.base, headers={"Range": "bytes=0-0", "User-Agent": USER_AGENT})
                with urllib.request.build_opener().open(request, timeout=self.timeout) as response:
                    response.read()
                    status = getattr(response, "status", 200)
                    total = _total_of(response.headers.get("Content-Range"))
                    final = response.geturl()
                if status != 206 or total is None:
                    raise RangeError(f"{self.base}: HTTP {status} without a byte range; the remote read needs a "
                                     "server that answers Range requests")
                self.close()
                self.url, self.size = final, total
                return
            except RangeError:
                raise
            except urllib.error.HTTPError as error:
                error.close()
                if error.code == 404:
                    raise FileNotFoundError(f"{self.base}: HTTP 404") from None
                last = error
            except (OSError, urllib.error.URLError) as error:
                last = error
            if attempt < self.attempts:
                self.sleep(min(2.0 ** attempt, 60.0))
        raise IOError(f"{self.base}: not reachable after {self.attempts} attempts ({route(self.base)}): {last}")

    def _connect(self) -> None:
        import base64
        import http.client
        import ssl
        parts = urllib.parse.urlsplit(self.url)
        https = parts.scheme == "https"
        port = parts.port or (443 if https else 80)
        proxy = urllib.request.getproxies().get(parts.scheme)
        context = ssl.create_default_context() if https else None
        self._absolute, self._proxy_headers = False, {}
        if proxy and not urllib.request.proxy_bypass(parts.hostname or ""):
            p = urllib.parse.urlsplit(proxy if "://" in proxy else "http://" + proxy)
            headers = {}
            if p.username:
                token = base64.b64encode(f"{urllib.parse.unquote(p.username)}:"
                                         f"{urllib.parse.unquote(p.password or '')}".encode()).decode()
                headers["Proxy-Authorization"] = f"Basic {token}"
            if https:
                conn = http.client.HTTPSConnection(p.hostname, p.port or 80, timeout=self.timeout, context=context)
                conn.set_tunnel(parts.hostname, port, headers=headers)
            else:
                conn = http.client.HTTPConnection(p.hostname, p.port or 80, timeout=self.timeout)
                self._absolute, self._proxy_headers = True, headers
        elif https:
            conn = http.client.HTTPSConnection(parts.hostname, port, timeout=self.timeout, context=context)
        else:
            conn = http.client.HTTPConnection(parts.hostname, port, timeout=self.timeout)
        self._conn = conn

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def read(self, offset: int, length: int) -> bytes:
        """Bytes [offset, offset + length) of the file."""
        import http.client
        offset, length = int(offset), int(length)
        if length <= 0:
            return b""
        if offset < 0 or offset + length > self.size:
            raise ValueError(f"bytes {offset}+{length} outside the file of {self.size} bytes")
        last: BaseException | None = None
        for attempt in range(1, self.attempts + 1):
            try:
                if self._conn is None:
                    self._connect()
                parts = urllib.parse.urlsplit(self.url)
                query = f"?{parts.query}" if parts.query else ""
                target = self.url if self._absolute else (parts.path or "/") + query
                self._conn.request("GET", target, headers={"Range": f"bytes={offset}-{offset + length - 1}",
                                                           "User-Agent": USER_AGENT, **self._proxy_headers})
                response = self._conn.getresponse()
                body = response.read()
                self.requests += 1
                if response.status == 206 and len(body) == length:
                    return body
                if response.status == 200 and not (offset == 0 and length == self.size):
                    raise RangeError(f"{self.base}: HTTP 200 to a Range request")
                if response.status == 200 and len(body) == length:
                    return body
                last = IOError(f"HTTP {response.status} ({len(body)} of {length} bytes)")
                if response.status in (301, 302, 303, 307, 308, 401, 403, 404, 410):
                    self.resolve()                         # an expired or moved signed URL: no wait
                    continue
            except RangeError:
                raise
            except (OSError, http.client.HTTPException) as error:
                last = error
            self.close()
            if attempt < self.attempts:
                self.sleep(min(2.0 ** attempt, 60.0))
        raise IOError(f"{self.base}: bytes {offset}+{length} failed after {self.attempts} attempts "
                      f"({route(self.url)}): {last}")

    def copy(self, offset: int, length: int, dest: Path, chunk: int = RANGE_CHUNK) -> None:
        """Bytes [offset, offset + length) into dest, in ranged chunks."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as fh:
            done = 0
            while done < length:
                n = min(int(chunk), length - done)
                fh.write(self.read(offset + done, n))
                done += n
        if dest.stat().st_size != length:
            raise IOError(f"{dest}: {dest.stat().st_size} of {length} bytes")


# ------------------------------------------------------------------ tar headers (walked without the file)
def _tar_number(field: bytes) -> int:
    if field and field[0] in (0o200, 0o377):            # GNU base-256
        n = 0
        for b in field[1:]:
            n = (n << 8) + b
        return -(256 ** (len(field) - 1) - n) if field[0] == 0o377 else n
    text = field.split(b"\0", 1)[0].strip()
    return int(text, 8) if text else 0


def tar_header(block: bytes, offset: int = 0) -> dict:
    """name, size and type flag of one 512-byte tar header (checksum verified; ustar prefix joined)."""
    if len(block) != TAR_BLOCK:
        raise ValueError(f"short tar header at {offset}")
    stored = _tar_number(block[148:156])
    unsigned = sum(block[:148]) + 8 * 32 + sum(block[156:])
    signed = unsigned - 2 * sum(b for b in block[:148] + block[156:] if b > 127)
    if stored not in (unsigned, signed):
        raise ValueError(f"bad tar header checksum at byte {offset}")
    name = block[:100].split(b"\0", 1)[0].decode("utf-8", "replace")
    if block[257:265] == b"ustar\x0000":
        prefix = block[345:500].split(b"\0", 1)[0].decode("utf-8", "replace")
        if prefix:
            name = f"{prefix}/{name}"
    return {"name": name, "size": _tar_number(block[124:136]), "type": block[156:157]}


def _pax_records(data: bytes) -> dict[str, str]:
    out, pos = {}, 0
    while pos < len(data):
        space = data.find(b" ", pos)
        if space < 0:
            break
        length = int(data[pos:space] or b"0")
        if length <= 0:
            break
        key, _, value = data[space + 1:pos + length - 1].partition(b"=")
        out[key.decode("utf-8", "replace")] = value.decode("utf-8", "replace")
        pos += length
    return out


def _padded(size: int) -> int:
    return -(-int(size) // TAR_BLOCK) * TAR_BLOCK


def walk_tar(read: Callable[[int, int], bytes], total: int, start: int = 0) -> Iterator[tuple[str, bytes, int, int,
                                                                                           int]]:
    """(name, type flag, data offset, size, next header offset) of every member from the header at `start`, read
    with read(offset, length); GNU long names and pax headers are applied to the member that follows them."""
    offset, long_name, pax = int(start), None, {}
    while offset + TAR_BLOCK <= total:
        block = read(offset, TAR_BLOCK)
        if block.count(0) == TAR_BLOCK:                     # end-of-archive marker
            return
        head = tar_header(block, offset)
        data, size, kind = offset + TAR_BLOCK, head["size"], head["type"]
        if kind in (b"L", b"K"):
            text = read(data, size).split(b"\0", 1)[0].decode("utf-8", "replace")
            long_name = text if kind == b"L" else long_name
            offset = data + _padded(size)
            continue
        if kind in (b"x", b"g"):
            records = _pax_records(read(data, size))
            if kind == b"x":
                pax = records
            offset = data + _padded(size)
            continue
        name = long_name or pax.get("path") or head["name"]
        if "size" in pax:
            size = int(pax["size"])
        long_name, pax = None, {}
        following = data + _padded(size)
        yield name, kind, data, size, following
        offset = following


def member_file(root: str | Path, pid: str) -> Path:
    """<explore root>/s2_members/<patch id>_S2L2A.zarr.zip: a member downloaded by fetch_remote_members."""
    from ..corpus.readers.impactmesh import IM_SUFFIX
    return Path(root) / MEMBERS_DIR / f"{pid}{IM_SUFFIX['S2L2A']}"


def remote_tar_url(base: str, split: str) -> str:
    return f"{str(base).rstrip('/')}/datasets/{HF_DATASET}/resolve/main/{split}/S2L2A.tar"


def fetch_remote_members(root: str | Path, split: str, pids: Iterable[str], url: str, *, workers: int = 8,
                         source_factory: Callable[[], RangeSource] | None = None, every: int = 500,
                         log: Callable[[str], None] | None = None) -> Counter:
    """Download the S2L2A members of `pids` from the remote tar of one split (module docstring); counts present,
    downloaded, failed, not_in_tar. The walk's member index is saved every `every` members and resumed."""
    from ..corpus.readers.impactmesh import IM_SUFFIX
    from ..io import read_json_or, write_json
    log = log or LOG.info
    suffix, prefix = IM_SUFFIX["S2L2A"], "S2L2A/"
    pids = sorted(set(pids))
    want = {p for p in pids if not member_file(root, p).is_file()}
    counts = Counter(present=len(pids) - len(want))
    if not want:
        return counts
    factory = source_factory or (lambda: RangeSource(url))
    source = factory()
    state_path = Path(root) / MEMBERS_DIR / f"{split}_walk.json"
    state = read_json_or(state_path, None)
    if not (isinstance(state, dict) and state.get("url") == url and state.get("size") == source.size):
        state = {"url": url, "size": source.size, "next": 0, "done": False, "members": {}}
    members = {k: (int(v[0]), int(v[1])) for k, v in (state.get("members") or {}).items()}
    missing = want - set(members)
    log(f"{split}: remote tar {source.size / 1e9:.1f} GB; {len(want)} member(s) wanted, "
        f"{len(want) - len(missing)} already located")

    def save() -> None:
        state["members"] = {k: list(v) for k, v in members.items()}
        write_json(state_path, state, compact=True)

    if missing and not state["done"]:
        walked, started = 0, time.monotonic()
        for name, kind, data, size, following in walk_tar(source.read, source.size, int(state["next"])):
            walked += 1
            base = name[2:] if name.startswith("./") else name
            if kind in (b"0", b"\0", b"7") and base.startswith(prefix) and base.endswith(suffix):
                pid = base[len(prefix):-len(suffix)]
                members[pid] = (data, size)
                missing.discard(pid)
            state["next"] = following
            if walked % every == 0:
                save()
                log(f"{split}: {walked} headers read ({following / max(source.size, 1):.1%} of the tar, "
                    f"{time.monotonic() - started:.0f} s), {len(want) - len(missing)} of {len(want)} located")
            if not missing:
                break
        else:
            state["done"] = True
        save()
    counts["not_in_tar"] = len(missing)
    todo = sorted(p for p in want if p in members)
    size_gb = sum(members[p][1] for p in todo) / 1e9
    log(f"{split}: downloading {len(todo)} member(s), {size_gb:.2f} GB"
        + (f"; {len(missing)} wanted member(s) are not in this tar" if missing else ""))
    local = threading.local()

    def get_member(pid: str) -> None:
        src = getattr(local, "source", None)
        if src is None:
            src = local.source = factory()
        offset, size = members[pid]
        dest = member_file(root, pid)
        part = dest.with_name(dest.name + ".part")
        src.copy(offset, size, part)
        if not zipfile.is_zipfile(part):
            part.unlink()
            raise IOError(f"member {pid}: the downloaded bytes are not a zip")
        part.replace(dest)

    with thread_pool(workers) as pool:                   # Ctrl+C cancels the queued members
        futures = {pool.submit(get_member, p): p for p in todo}
        for future in progress(as_completed(futures), total=len(futures), desc=f"s2 {split}", unit="member"):
            try:
                future.result()
                counts["downloaded"] += 1
            except Exception as error:  # noqa: BLE001 - per-member failure: counted, the run continues
                counts["failed"] += 1
                log(f"{split}: member {futures[future]} failed: {type(error).__name__}: {error}")
    return counts


# ------------------------------------------------------------------ ImpactMesh Sentinel-2
def _norm_band(name: Any) -> str:
    return str(name).strip().upper().replace("_", "")


def band_index(names: Sequence[str], role: str, aliases: Mapping[str, Sequence[str]] = BAND_ALIASES) -> int | None:
    wanted = {_norm_band(a) for a in aliases[role]}
    for i, name in enumerate(names):
        if _norm_band(name) in wanted:
            return i
    return None


def s2_indices(cube: np.ndarray, names: Sequence[str], scl: np.ndarray | None = None,
               fill: float | None = None) -> dict[str, np.ndarray]:
    """mndwi, ndwi (float32, NaN where not clear or not valid), clear (uint8) and scl_water (uint8, 255 without
    SCL) from a (T, C, H, W) Sentinel-2 L2A cube with band names (module docstring). The scene classification is
    the separate (T, H, W) `scl` array when given (ImpactMesh stores it beside the bands; NaN = no class), else an
    'SCL' band of the cube; `fill` (the store's _FillValue) marks invalid band values."""
    cube = np.asarray(cube)
    if cube.ndim != 4:
        raise ValueError(f"S2 cube must be (time, band, y, x), got {cube.shape}")
    idx = {role: band_index(names, role) for role in BAND_ALIASES}
    missing = [r for r in ("blue", "green", "nir", "swir1") if idx[r] is None]
    if missing:
        raise ValueError(f"S2 bands {list(names)} lack {missing}")
    values = cube.astype(np.float64)
    green, nir, swir, blue = (values[:, idx[r]] for r in ("green", "nir", "swir1", "blue"))
    finite = np.isfinite(green) & np.isfinite(nir) & np.isfinite(swir) & np.isfinite(blue)
    valid = finite & (green > 0) & (nir > 0) & (swir > 0) & (blue > 0)
    if fill is not None:
        valid &= (green != fill) & (nir != fill) & (swir != fill) & (blue != fill)
    if scl is None and idx["scl"] is not None:
        scl = values[:, idx["scl"]]
    if scl is not None:
        scl = np.asarray(scl, np.float64)
        if scl.shape != green.shape:
            raise ValueError(f"SCL of shape {scl.shape} does not match the bands {green.shape}")
        scl = np.nan_to_num(scl, nan=0).astype(np.int64)
        clear = valid & np.isin(scl, SCL_CLEAR)
        scl_water = np.where(scl > 0, (scl == SCL_WATER).astype(np.uint8), np.uint8(NODATA)).astype(np.uint8)
    else:
        scale = 10000.0 if valid.any() and float(blue[valid].max()) > 2.0 else 1.0
        clear = valid & (blue / scale < BLUE_CLOUD)
        scl_water = np.full(green.shape, NODATA, np.uint8)
    with np.errstate(divide="ignore", invalid="ignore"):
        mndwi = (green - swir) / (green + swir)
        ndwi = (green - nir) / (green + nir)
    mndwi = np.where(clear, mndwi, np.nan).astype(np.float32)
    ndwi = np.where(clear, ndwi, np.nan).astype(np.float32)
    return {"mndwi": mndwi, "ndwi": ndwi, "clear": clear.astype(np.uint8), "scl_water": scl_water}


def zarr_arrays(store) -> list[str]:
    """Array names of a ZipZarr store (consolidated metadata, else the .zarray members)."""
    meta = getattr(store, "_meta", None)
    keys = list(meta) if meta else [n[len(store.prefix):] for n in getattr(store, "_names", ())]
    return sorted({k[: -len("/.zarray")] for k in keys if k.endswith("/.zarray")})


def read_s2_store(source) -> dict:
    """The data cube (T, C, H, W), band names, ISO times, x / y centres and EPSG of an ImpactMesh S2L2A zarr zip."""
    from ..corpus.readers.impactmesh import ZipZarr, _store_epsg, _store_times
    with ZipZarr(source) as store:
        names = zarr_arrays(store)
        name = "bands" if store.has("bands") else None
        if name is None:
            four = [n for n in names if len(store.info(n).get("shape", ())) == 4]
            if len(four) != 1:
                raise ValueError(f"S2 store: no 'bands' array and {len(four)} four-dimensional arrays ({names})")
            name = four[0]
        dims = store.attrs(name).get("_ARRAY_DIMENSIONS")
        if dims is not None and list(dims) != ["time", "band", "y", "x"]:
            raise ValueError(f"S2 store: {name} dimensions {dims}, expected [time, band, y, x]")
        cube = np.asarray(store.array(name))
        bands = [str(b) for b in np.asarray(store.array("band")).ravel()] if store.has("band") else []
        times, source_kind = _store_times(store)
        x = np.asarray(store.array("x"), np.float64).ravel() if store.has("x") else None
        y = np.asarray(store.array("y"), np.float64).ravel() if store.has("y") else None
        epsg = _store_epsg(store)
        dtype = str(store.info(name).get("dtype"))
        scl = np.asarray(store.array("SCL")) if store.has("SCL") and "SCL" not in [b.upper() for b in bands] \
            else None
        root = store.attrs()
        fill = root.get("_FillValue", store.attrs(name).get("_FillValue"))
        extra = {}                                       # recorded for inspection only, never used as a rule
        for aux in ("cloud_mask", "nan_mask", "data_mask"):
            if store.has(aux):
                a = np.asarray(store.array(aux), np.float64)
                extra[aux] = [round(float(np.nanmean(a[t])), 4) if np.isfinite(a[t]).any() else None
                              for t in range(a.shape[0])] if a.ndim >= 1 and a.shape[0] == cube.shape[0] else None
        for key in ("eo_cloud_cover", "datetime"):
            if key in root:
                extra[key] = str(root[key])[:200]
    if len(bands) != cube.shape[1]:
        raise ValueError(f"S2 store: {len(bands)} band names for {cube.shape[1]} bands")
    if times and len(times) != cube.shape[0]:
        raise ValueError(f"S2 store: {len(times)} times for {cube.shape[0]} timesteps")
    try:
        fill = float(fill) if fill is not None else None
    except (TypeError, ValueError):
        fill = None
    return {"cube": cube, "bands": bands, "times": times or [""] * cube.shape[0], "time_source": source_kind,
            "x": x, "y": y, "epsg": epsg, "dtype": dtype, "array": name, "scl": scl, "fill": fill,
            "extra": extra}


def same_grid(a, b) -> bool:
    """Equal shape and CRS, transforms within 1 cm."""
    from pyproj import CRS
    return tuple(a.shape) == tuple(b.shape) and CRS.from_user_input(a.crs) == CRS.from_user_input(b.crs) and \
        np.allclose(a.transform[:6], b.transform[:6], atol=0.01)


def onto_grid(arrays: Mapping[str, np.ndarray], src_grid, dst_grid) -> dict[str, np.ndarray]:
    """(T, H, W) arrays from the store grid onto the tile grid (identity when same_grid; else nearest)."""
    if same_grid(src_grid, dst_grid):
        return dict(arrays)
    from rasterio.warp import Resampling, reproject
    out = {}
    for key, value in arrays.items():
        value = np.asarray(value)
        fill = np.nan if value.dtype.kind == "f" else NODATA if key == "scl_water" else 0
        dst = np.full((value.shape[0],) + tuple(dst_grid.shape), fill, value.dtype)
        for t in range(value.shape[0]):
            reproject(value[t], dst[t], src_transform=src_grid.affine(), src_crs=src_grid.crs,
                      dst_transform=dst_grid.affine(), dst_crs=dst_grid.crs, resampling=Resampling.nearest,
                      src_nodata=fill, dst_nodata=fill)
        out[key] = dst
    return out


def store_grid(store: Mapping, grid):
    """The grid of an S2 store (from its x / y centres and EPSG; the tile grid for a store without x / y of the
    tile's shape)."""
    from ..corpus.readers.impactmesh import centre_transform
    from ..geo import Grid
    if store["x"] is not None and store["y"] is not None and len(store["x"]) > 1 and len(store["y"]) > 1:
        crs = f"EPSG:{int(store['epsg'])}" if store["epsg"] else grid.crs
        return Grid(crs, centre_transform(store["x"], store["y"]), len(store["x"]), len(store["y"]))
    if tuple(store["cube"].shape[-2:]) != tuple(grid.shape):
        raise ValueError(f"S2 store without x / y and of shape {store['cube'].shape[-2:]} != tile {grid.shape}")
    return grid


def open_s2_store(reader, row: Mapping, member: Path | None = None) -> tuple[dict, str]:
    """(read_s2_store of the tile's S2L2A member, its source text): from `member` (a downloaded member file) when
    given, else from the split's local tar. A name-only activation is refused either way (SealedAccessError)."""
    from ..corpus.readers.impactmesh import open_member
    from ..store import SealedAccessError
    pid = str(row["native_id"])
    split = reader.membership().get(pid, (None, None))[0]
    if split is None:
        raise KeyError("not in the ImpactMesh split lists")
    if member is not None:
        if reader.name_only(pid):
            raise SealedAccessError("a name-only activation; its members are opened only in the sealed stage")
        with open(member, "rb") as handle:
            return read_s2_store(handle), str(member)
    tar, offset, size = reader.member(split, "S2L2A", pid)      # refuses name-only activations
    with open_member(tar, offset, size) as handle:
        return read_s2_store(handle), f"{tar}@{offset}+{size}"


def build_s2_tile(reader, row: Mapping, grid, post_date: date | None, member: Path | None = None) \
        -> tuple[dict, dict]:
    """(arrays, meta) of one ImpactMesh tile's S2L2A store (module docstring): from `member` (a downloaded member
    file) when given, else from the split's tar."""
    store, source = open_s2_store(reader, row, member)
    indices = s2_indices(store["cube"], store["bands"], scl=store["scl"], fill=store["fill"])
    src = store_grid(store, grid)
    indices = onto_grid(indices, src, grid)
    offsets = []
    for t in store["times"]:
        try:
            offsets.append((date.fromisoformat(str(t)[:10]) - post_date).days if t and post_date else None)
        except ValueError:
            offsets.append(None)
    arrays = {"mndwi": indices["mndwi"].astype(np.float16), "ndwi": indices["ndwi"].astype(np.float16),
              "clear": indices["clear"].astype(np.uint8), "scl_water": indices["scl_water"].astype(np.uint8)}
    meta = {"steps": list(S2_STEPS[: len(store["times"])]) if len(store["times"]) == len(S2_STEPS) else
            [f"t{i}" for i in range(len(store["times"]))], "times": store["times"],
            "time_source": store["time_source"], "offset_days": offsets,
            "post_pass_date": post_date.isoformat() if post_date else None, "bands": store["bands"],
            "dtype": store["dtype"], "array": store["array"], "member": source,
            "warp": "identity" if same_grid(src, grid) else "nearest onto the tile grid",
            "clear_rule": ("SCL array in (4, 5, 6, 7)" if store["scl"] is not None else "SCL band in (4, 5, 6, 7)"
                           if band_index(store["bands"], "scl") is not None else
                           f"every band > 0 and blue reflectance < {BLUE_CLOUD}"),
            "fill_value": store["fill"], "store_extra": store["extra"], "built": now_iso()}
    return arrays, meta


# ------------------------------------------------------------------ the fetch
def impactmesh_reader(ctx):
    """The ImpactMesh reader of the corpus (its sealed codes decide the name-only activations)."""
    from ..corpus.exposure import load_rules
    from ..corpus.ingest import make_reader
    rules = load_rules(ctx.cfg, ctx.local, geoid_main=False)
    return make_reader("impactmesh", ctx.local, ctx.cfg, rules.sealed_codes)


def s2_tars(reader) -> dict[str, Path]:
    from ..corpus.readers.impactmesh import IM_SPLITS
    return {split: Path(reader.root) / split / "S2L2A.tar" for split in IM_SPLITS}


def hf_base(hf: str | None = None) -> str:
    return hf or os.environ.get("HF_ENDPOINT") or HF_DEFAULT


def run_s2im(ctx, scope: str = "pilot", *, remote: bool = False, hf: str | None = None, workers: int | None = None,
             force: bool = False, limit: int | None = None, datasets: Iterable[str] | None = None,
             only: Iterable[str] | None = None, reader=None, source_factory: Callable | None = None,
             log=None) -> dict:
    """ImpactMesh S2L2A indices of the ImpactMesh DEV tiles of the scope (module docstring). Returns the summary
    ('failed' > 0 when a tile failed or its member is unavailable)."""
    log = log or LOG
    if datasets and "impactmesh" not in {str(d).strip() for d in datasets}:
        log.info("s2im: --datasets leaves out impactmesh; nothing to do")
        return summary(KIND, [], {}, {})
    store = label_free_store(ctx)
    cache_root = Path(ctx.local.cache_root)
    root = explore_root(cache_root)
    errors = errors_file(cache_root, KIND)
    tiles, skipped = select_tiles(ctx, scope, store=store, datasets=["impactmesh"], limit=limit, only=only)
    if not tiles:
        log.info(f"s2im: no ImpactMesh DEV tile with a native layer in scope {scope}")
        return summary(KIND, tiles, {}, skipped)
    workers = int(workers if workers is not None else get(ctx.cfg, "inputs.fetch.workers", 8) or 1)
    try:
        reader = reader if reader is not None else impactmesh_reader(ctx)
        membership = reader.membership()
    except Exception as error:  # noqa: BLE001 - reported; the other layers of the command still run
        log.error(f"s2im: the ImpactMesh reader is not available ({type(error).__name__}: {error}); check "
                  "paths.raw_datasets.impactmesh (or impactmesh_hf) in the local paths file")
        return summary(KIND, tiles, {"failed": len(tiles)}, skipped, stopped="no ImpactMesh reader")
    by_id = ctx.freeze.manifest_by_id
    pid_of = {t: str(by_id.get(t, {}).get("native_id")) for t in tiles}
    unlisted = [t for t in tiles if pid_of[t] not in membership]
    if unlisted:
        skipped["not_in_split_lists"] += len(unlisted)
        log.warning(f"s2im: {len(unlisted)} tile(s) are not in the ImpactMesh split lists and are skipped")
    tiles = [t for t in tiles if pid_of[t] in membership]
    split_of = {t: membership[pid_of[t]][0] for t in tiles}
    tars = s2_tars(reader)
    cache = lambda tile: explore_cache_path(cache_root, KIND, tile)  # noqa: E731
    todo = [t for t in tiles if force or not cache(t).is_file()]
    missing = sorted({split_of[t] for t in todo if not tars[split_of[t]].is_file()
                      and not member_file(root, pid_of[t]).is_file()})
    base = hf_base(hf)
    banner("inputs s2im: ImpactMesh Sentinel-2 L2A indices onto the tile grids (label-free)", {
        "freeze": ctx.freeze.freeze_id, "scope": f"{scope} (ImpactMesh DEV tiles)", "tiles": len(tiles),
        "to build": len(todo), "left out": dict(skipped) or "-", "ImpactMesh root": reader.root,
        "local tars": ", ".join(f"{s} {'yes' if p.is_file() else 'no'}" for s, p in tars.items()),
        "source": f"remote byte ranges of {base}" if missing and remote else "local tars and members",
        "proxy": route(base) if missing and remote else "-",
        "cache": root / KIND, "workers": workers, "force": force, "errors": errors}, log)
    if missing and not remote:
        log.error(f"s2im: ImpactMesh S2L2A tars missing for split(s) {missing} under {reader.root}. Either fetch "
                  "only the members of the scope (recommended):")
        log.error("  python -m obsflood --config configs/mainline.yaml inputs fetch --layers s2im --remote "
                  "--hf https://hf-mirror.com")
        log.error("or download the whole tars:")
        for split in missing:
            log.error(f"  wget -c -P {Path(reader.root) / split} {remote_tar_url(HF_DEFAULT, split)}")
        blocked = sum(1 for t in todo if split_of[t] in missing and not member_file(root, pid_of[t]).is_file())
        return summary(KIND, tiles, {"failed": blocked}, skipped, stopped="S2L2A tars missing", splits=missing)
    remote_counts = {}
    for split in missing:
        pids = [pid_of[t] for t in todo if split_of[t] == split and not reader.name_only(pid_of[t])]
        try:
            got = fetch_remote_members(root, split, pids, remote_tar_url(base, split), workers=workers,
                                       source_factory=source_factory, log=lambda m: log.info(f"s2im {m}"))
        except Exception as error:  # noqa: BLE001 - reported; the other splits still run
            log.error(f"s2im: {split}: {type(error).__name__}: {error}")
            continue
        remote_counts[split] = dict(got)
        log.info(f"s2im: remote members of {split}: {dict(got)}")
    unavailable = [t for t in todo if not tars[split_of[t]].is_file() and not member_file(root, pid_of[t]).is_file()]
    counts: Counter = Counter()
    if unavailable:
        log.warning(f"s2im: {len(unavailable)} tile(s) skipped: their S2L2A member is neither downloaded nor in a "
                    "local tar")
        counts["failed"] += len(unavailable)
        skip = set(unavailable)
        tiles = [t for t in tiles if t not in skip]
    for split in sorted({split_of[t] for t in todo if tars[split_of[t]].is_file()}):
        reader.index(split, "S2L2A")                       # index each local tar once before the workers start

    def work(tile: str) -> None:
        local = member_file(root, pid_of[tile])
        if not local.is_file() and not tars[split_of[tile]].is_file():
            raise FileNotFoundError(f"no S2L2A member of {pid_of[tile]} (neither downloaded nor in a local tar)")
        arrays, meta = build_s2_tile(reader, by_id[tile], store.grid(tile), post_pass_date(unified_meta(store, tile)),
                                     member=local if local.is_file() else None)
        meta["tile"] = tile
        save_npz(cache(tile), arrays, meta=meta)

    counts.update(run_tiles("s2im", tiles, work, workers=workers, force=force, cached=lambda t: cache(t).is_file(),
                            errors=errors, log=log, hidden=hidden_tiles(ctx, tiles)))
    log.info(f"s2im: {dict(counts)} -> {root / KIND}")
    return summary(KIND, tiles, counts, skipped, remote=remote_counts, errors=str(errors))


def members_status(cache_root: str | Path) -> tuple[int, float]:
    """(remote S2L2A members downloaded, their size in GB)."""
    folder = explore_root(cache_root) / MEMBERS_DIR
    files = list(folder.glob("*.zip")) if folder.is_dir() else []
    return len(files), sum(f.stat().st_size for f in files) / 1e9


def s2im_status(cache_root: str | Path, tiles: Iterable[str]) -> int:
    return sum(explore_cache_path(cache_root, KIND, t).is_file() for t in tiles)
