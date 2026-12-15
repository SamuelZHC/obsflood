"""Fixtures of the labels and qa tests: a minimal shapefile writer (polygons + dBASE), synthetic unified/terrain/
landcover layers and a small context object."""
from __future__ import annotations

import struct
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from obsflood.geo import Grid, transform_points
from obsflood.store import quantise_db

WGS84_WKT = ('GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],'
             'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]')


# ------------------------------------------------------------------ shapefiles
def write_dbf(path: Path, fields: list[tuple], records: list[dict], *, deleted: tuple[int, ...] = ()) -> None:
    """dBASE III table: fields (name, type C/N/D/L, length, decimals)."""
    head_len = 32 + 32 * len(fields) + 1
    size = 1 + sum(f[2] for f in fields)
    today = date(2024, 1, 1)
    out = bytearray(struct.pack("<BBBBIHH20x", 3, today.year - 1900, today.month, today.day, len(records),
                                head_len, size))
    for name, kind, length, decimals in fields:
        out += struct.pack("<11sc4xBB14x", name.encode("ascii"), kind.encode("ascii"), length, decimals)
    out += b"\r"
    for i, rec in enumerate(records):
        out += b"*" if i in deleted else b" "
        for name, kind, length, decimals in fields:
            value = rec.get(name)
            if value is None:
                text = ""
            elif kind == "N":
                text = f"{value:.{decimals}f}" if decimals else str(int(value))
            elif kind == "D":
                text = value.strftime("%Y%m%d") if isinstance(value, date) else str(value)
            elif kind == "L":
                text = "T" if value else "F"
            else:
                text = str(value)
            raw = text.encode("utf-8")[:length]
            out += raw.rjust(length) if kind == "N" else raw.ljust(length)
    out += b"\x1a"
    Path(path).write_bytes(bytes(out))


def _poly_content(rings: list[list[tuple[float, float]]]) -> bytes:
    points = [p for ring in rings for p in ring]
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    parts, start = [], 0
    for ring in rings:
        parts.append(start)
        start += len(ring)
    body = struct.pack("<i4d2i", 5, min(xs), min(ys), max(xs), max(ys), len(rings), len(points))
    body += struct.pack(f"<{len(parts)}i", *parts)
    body += struct.pack(f"<{2 * len(points)}d", *[v for p in points for v in p])
    return body


def write_shp(stem: Path, shapes: list[list[list[tuple[float, float]]] | None]) -> None:
    """.shp and .shx of polygon shapes (each a list of closed rings; None = null shape)."""
    contents = [struct.pack("<i", 0) if s is None else _poly_content(s) for s in shapes]
    points = [p for s in shapes if s for ring in s for p in ring] or [(0.0, 0.0)]
    bbox = (min(p[0] for p in points), min(p[1] for p in points), max(p[0] for p in points),
            max(p[1] for p in points))

    def header(total_bytes: int) -> bytes:
        return struct.pack(">7i", 9994, 0, 0, 0, 0, 0, total_bytes // 2) + struct.pack("<2i", 1000, 5) + \
            struct.pack("<4d", *bbox) + struct.pack("<4d", 0, 0, 0, 0)

    shp, shx, offset = bytearray(), bytearray(), 100
    for number, content in enumerate(contents, 1):
        shp += struct.pack(">2i", number, len(content) // 2) + content
        shx += struct.pack(">2i", offset // 2, len(content) // 2)
        offset += 8 + len(content)
    stem = Path(stem)
    stem.with_suffix(".shp").write_bytes(header(100 + len(shp)) + bytes(shp))
    stem.with_suffix(".shx").write_bytes(header(100 + len(shx)) + bytes(shx))


def write_layer(stem: Path, fields: list[tuple], records: list[dict], shapes: list | None,
                *, prj: str | None = WGS84_WKT) -> None:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    write_dbf(stem.with_suffix(".dbf"), fields, records)
    if shapes is not None:
        write_shp(stem, shapes)
        if prj is not None:
            stem.with_suffix(".prj").write_text(prj)


def box_ring(grid: Grid, row0: int, col0: int, row1: int, col1: int, crs: str = "EPSG:4326") -> list:
    """A clockwise ring (lon/lat by default) of a pixel window of `grid` (rows row0..row1, cols col0..col1)."""
    a, _, c, _, e, f = grid.transform[:6]
    xs = [c + col0 * a, c + col1 * a, c + col1 * a, c + col0 * a]
    ys = [f + row0 * e, f + row0 * e, f + row1 * e, f + row1 * e]
    px, py = transform_points(grid.crs, crs, xs, ys)
    ring = [(float(x), float(y)) for x, y in zip(px, py)]
    return ring + [ring[0]]                                    # top-left, top-right, bottom-right, bottom-left


def write_product(folder: Path, grid: Grid, *, prefix: str = "EMSR300_AOI01_DEL_PRODUCT", rev: str = "r1",
                  source_rows: list[dict] | None = None) -> None:
    """A CEMS-like vector product: AOI (cols 0..48), two flood polygons (sources 1 and an unknown id), one
    hydrography polygon, and a source table."""
    stem = Path(folder) / f"{prefix}_{{}}_{rev}"
    write_layer(Path(str(stem).format("areaOfInterestA")), [("name", "C", 20, 0)], [{"name": "AOI01"}],
                [[box_ring(grid, 0, 0, grid.height, 48)]])
    write_layer(Path(str(stem).format("observedEventA")),
                [("notation", "C", 30, 0), ("or_src_id", "N", 5, 0)],
                [{"notation": "Flooded area", "or_src_id": 1}, {"notation": "Flood trace", "or_src_id": 3}],
                [[box_ring(grid, 8, 8, 24, 24)], [box_ring(grid, 8, 30, 16, 40)]])
    write_layer(Path(str(stem).format("hydrographyA")), [("obj_type", "C", 20, 0)], [{"obj_type": "River"}],
                [[box_ring(grid, 40, 8, 48, 24)]])
    rows = source_rows if source_rows is not None else [
        {"src_id": 1, "source_nam": "Sentinel-1A", "src_date": "02/05/2021", "source_tm": "05:30:12",
         "eventphase": "Post-event"},
        {"src_id": 2, "source_nam": "Pleiades-1B", "src_date": "10/04/2021", "source_tm": "",
         "eventphase": "Pre-event"}]
    write_layer(Path(str(stem).format("source")),
                [("src_id", "N", 5, 0), ("source_nam", "C", 30, 0), ("src_date", "C", 10, 0),
                 ("source_tm", "C", 8, 0), ("eventphase", "C", 20, 0)], rows, None)


# ------------------------------------------------------------------ synthetic layers
def grid64(size: int = 64, epsg: int = 32632, x0: float = 500000.0, y0: float = 4983000.0) -> Grid:
    return Grid(f"EPSG:{epsg}", (10.0, 0.0, x0, 0.0, -10.0, y0), size, size)


def unified_arrays(height: int, width: int, *, post_vv: np.ndarray | None = None, mean_vv: float = -8.0,
                   std: float = 1.0, depth: int = 12, frames: int = 8) -> dict:
    """A unified layer: archive grid (ceil(H/2), ceil(W/2)); post VV given or -8 dB; VH 7 dB lower."""
    h, w = -(-height // 2), -(-width // 2)
    vv = np.full((height, width), -8.0, np.float32) if post_vv is None else np.asarray(post_vv, np.float32)
    post = np.stack([vv, vv - 7.0]).astype(np.float16)
    stats = np.zeros((5, 2, h, w), np.float32)
    stats[0, 0], stats[0, 1] = mean_vv, mean_vv - 7.0
    stats[1] = std
    stats[2:, 0], stats[2:, 1] = mean_vv, mean_vv - 7.0
    archive = np.stack([np.stack([np.full((h, w), mean_vv), np.full((h, w), mean_vv - 7.0)])] * frames)
    return {"post": post, "post_valid": np.isfinite(post).all(0).astype(np.uint8),
            "pre": post.copy(), "archive": quantise_db(archive), "archive_days": np.arange(frames, dtype=np.int16),
            "stats": stats.astype(np.float16), "stats_depth": np.full((h, w), depth, np.uint8)}


def ctx_for(corpus_root: Path, freeze, *, cfg: dict | None = None, store=None, local=None) -> SimpleNamespace:
    return SimpleNamespace(cfg=cfg or {}, corpus_root=Path(corpus_root), freeze=freeze, store=store,
                           local=local or SimpleNamespace(extra={}))
