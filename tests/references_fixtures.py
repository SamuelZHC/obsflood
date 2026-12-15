"""Fixtures of the all-products fetch and candidate reference tests: CEMS-like vector products with chosen polygons
(on top of labels_fixtures.write_layer / box_ring), zipped packages, a fake CEMS API and a small frozen corpus."""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np

from helpers import freeze_from, manifest_row
from labels_fixtures import box_ring, grid64, write_layer, write_product
from obsflood.geo import Grid
from obsflood.labels.cems import HttpError, Response
from obsflood.store import TileStore

S1 = {"src_id": 1, "source_nam": "Sentinel-1A", "src_date": "02/05/2021", "source_tm": "05:30:12",
      "eventphase": "Post-event"}
S2 = {"src_id": 1, "source_nam": "Sentinel-2B", "src_date": "03/05/2021", "source_tm": "10:20:00",
      "eventphase": "Post-event"}
PLEIADES = {"src_id": 1, "source_nam": "Pleiades-1B", "src_date": "03/05/2021", "source_tm": "", "eventphase": "Post"}
PRE = {"src_id": 2, "source_nam": "Pleiades-1A", "src_date": "10/04/2021", "source_tm": "", "eventphase": "Pre-event"}
SOURCE_FIELDS = [("src_id", "N", 5, 0), ("source_nam", "C", 30, 0), ("src_date", "C", 10, 0), ("source_tm", "C", 8, 0),
                 ("eventphase", "C", 20, 0)]
HOST = "https://cems.example.eu"


def write_flood_product(folder: Path, grid, *, prefix: str, rev: str = "r1", aoi=(0, 0, 64, 48),
                        floods=(((8, 8, 24, 24), "Flooded area"),), hydro=None, sources=(S1, PRE)) -> Path:
    """A CEMS-like vector product: an AOI box, observed-event boxes ((row0, col0, row1, col1), class) linked to
    source 1, an optional hydrography box and a source table (rows of SOURCE_FIELDS)."""
    folder = Path(folder)
    stem = str(folder / f"{prefix}_{{}}_{rev}")
    write_layer(Path(stem.format("areaOfInterestA")), [("name", "C", 20, 0)], [{"name": "AOI"}],
                [[box_ring(grid, *aoi)]])
    write_layer(Path(stem.format("observedEventA")), [("notation", "C", 30, 0), ("or_src_id", "N", 5, 0)],
                [{"notation": cls, "or_src_id": 1} for _, cls in floods],
                [[box_ring(grid, *box)] for box, _ in floods])
    if hydro is not None:
        write_layer(Path(stem.format("hydrographyA")), [("obj_type", "C", 20, 0)], [{"obj_type": "River"}],
                    [[box_ring(grid, *hydro)]])
    write_layer(Path(stem.format("source")), SOURCE_FIELDS, [dict(s) for s in sources], None)
    return folder


def zip_bytes(folder: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for path in sorted(Path(folder).rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(folder).as_posix())
    return buffer.getvalue()


def url(name: str) -> str:
    return f"{HOST}/{name}"


# The products of activation EMSR300 on grid64 (a 64 x 64 tile): AOI01 (cols 0..48) holds two delineation
# revisions (r9, r10: a string order would put r9 last), a grading (Pleiades source: not S1/S2), two delineation
# monitoring products (MONIT02, MONIT10; Sentinel-2) and a map; AOI02 (cols 48..64) a first estimate.
PRODUCTS = {
    "EMSR300_AOI01_DEL_PRODUCT_r9_VECTORS.zip": dict(
        prefix="EMSR300_AOI01_DEL_PRODUCT", rev="r9", hydro=(40, 8, 48, 24),
        floods=(((8, 8, 24, 24), "Flooded area"), ((8, 30, 16, 40), "Flood trace"))),
    "EMSR300_AOI01_DEL_PRODUCT_r10_VECTORS.zip": dict(
        prefix="EMSR300_AOI01_DEL_PRODUCT", rev="r10", hydro=(40, 8, 48, 24),
        floods=(((8, 8, 24, 28), "Flooded area"), ((8, 30, 16, 40), "Flood trace"))),
    "EMSR300_AOI01_GRA_PRODUCT_r1_VECTORS.zip": dict(
        prefix="EMSR300_AOI01_GRA_PRODUCT", rev="r1", floods=(((26, 8, 34, 20), "Flooded area"),),
        sources=(PLEIADES,)),
    "EMSR300_AOI01_DEL_MONIT02_r1_VECTORS.zip": dict(
        prefix="EMSR300_AOI01_DEL_MONIT02", rev="r1", floods=(((36, 30, 40, 46), "Flooded area"),), sources=(S2,)),
    "EMSR300_AOI01_DEL_MONIT10_r1_VECTORS.zip": dict(
        prefix="EMSR300_AOI01_DEL_MONIT10", rev="r1", floods=(((40, 30, 46, 46), "Flooded area"),), sources=(S2,)),
    "EMSR300_AOI02_FEP_r1_VECTORS.zip": dict(
        prefix="EMSR300_AOI02_FEP", rev="r1", aoi=(0, 48, 64, 64), floods=(((50, 50, 60, 60), "Flooded area"),)),
}
MAP = "EMSR300_AOI01_DEL_MAP_300dpi.zip"


def product_bodies(tmp_path: Path, grid=None) -> dict[str, bytes]:
    """{file name: zip bytes} of PRODUCTS (and a map package body that must never be requested)."""
    grid = grid or grid64()
    bodies = {}
    for name, spec in PRODUCTS.items():
        folder = write_flood_product(tmp_path / "src" / name[:-4], grid, **spec)
        bodies[name] = zip_bytes(folder)
    bodies[MAP] = b"PK\x03\x04map"
    return bodies


def default_package(tmp_path: Path, grid=None) -> bytes:
    """labels_fixtures.write_product (DEL r1 of EMSR300) zipped."""
    folder = tmp_path / "default_src" / "EMSR300_AOI01_DEL_PRODUCT_VECTORS"
    write_product(folder, grid or grid64())
    return zip_bytes(folder.parent)


class FakeCems:
    """A fake CEMS API + package host: record of `code` lists `links` (file names), packages served from `bodies`,
    every request recorded; legacy portal pages answer 404."""

    def __init__(self, bodies: dict[str, bytes], links: dict[str, list[str]]):
        self.bodies, self.links, self.calls = dict(bodies), dict(links), []

    def __call__(self, link, *, code, timeout, max_bytes=None):
        self.calls.append(link)
        if "dashboard-api" in link:
            products = [{"link": url(n)} for n in self.links.get(code, [])]
            body = {"count": 1, "results": [{"activationCode": code, "products": products}]}
            return Response(link, 200, {}, json.dumps(body).encode())
        name = link.rsplit("/", 1)[-1]
        if link.startswith(HOST) and name in self.bodies:
            return Response(link, 200, {"Content-Type": "application/zip"}, self.bodies[name])
        raise HttpError(404, link)

    def requested(self, name: str) -> int:
        return sum(1 for c in self.calls if c.endswith("/" + name))

    def api_calls(self) -> int:
        return sum(1 for c in self.calls if "dashboard-api" in c)


def corpus(tmp_path: Path, grid=None):
    """A frozen corpus: pilot DEV kurosiwo/k1 and geoid/g1 (EMSR300, native layers on `grid`), DEV impactmesh/a
    (EMSR500, not pilot), T1 geoid/x and QUARANTINE impactmesh/y (EMSR9858). Returns the freeze."""
    grid = grid or grid64()
    rows = [manifest_row("kurosiwo/k1", event="kurosiwo:300", emsr="EMSR300"),
            manifest_row("geoid/g1", event="geoid:EMSR300", emsr="EMSR300"),
            manifest_row("impactmesh/a", event="impactmesh:EMSR500", emsr="EMSR500"),
            manifest_row("geoid/x", event="geoid:EMSR9858", emsr="EMSR9858", exposure="sealed"),
            manifest_row("impactmesh/y", event="impactmesh:EMSR9858", emsr="EMSR9858")]
    roles = {"kurosiwo/k1": "DEV", "geoid/g1": "DEV", "impactmesh/a": "DEV", "geoid/x": "T1",
             "impactmesh/y": "QUARANTINE"}
    clusters = {"kurosiwo/k1": "c1", "geoid/g1": "c1", "impactmesh/a": "c2", "geoid/x": "c3", "impactmesh/y": "c3"}
    freeze = freeze_from(tmp_path, rows, roles, clusters=clusters, pilot={"kurosiwo/k1", "geoid/g1"})
    store = TileStore(tmp_path)
    for tile in ("kurosiwo/k1", "geoid/g1"):
        store.write(tile, "native", {"post": np.zeros((2, grid.height, grid.width), np.float16)},
                    {"grid": grid.to_dict()})
    return freeze


# Two pilot-able tiles of EMSR300 side by side (k1 cols 0..64, k2 cols 64..128 of WIDE) and one delineation product
# over both: an AOI box over the two, a flood box on k2 only.
WIDE = Grid("EPSG:32632", (10.0, 0.0, 500000.0, 0.0, -10.0, 4983000.0), 128, 64)
WIDE_PRODUCT = "EMSR300_AOI01_DEL_PRODUCT_r1_VECTORS.zip"


def wide_bodies(tmp_path: Path) -> dict[str, bytes]:
    """{WIDE_PRODUCT: zip bytes} of the product over both tiles."""
    folder = write_flood_product(tmp_path / "wide_src" / WIDE_PRODUCT[:-4], WIDE, prefix="EMSR300_AOI01_DEL_PRODUCT",
                                 aoi=(0, 0, 64, 128), floods=(((8, 70, 24, 90), "Flooded area"),))
    return {WIDE_PRODUCT: zip_bytes(folder)}


def two_tile_corpus(tmp_path: Path, pilot: set[str]):
    """A frozen corpus of the DEV tiles kurosiwo/k1 and kurosiwo/k2 (EMSR300, native layers on their halves of WIDE)
    with `pilot` the pilot tiles. Returns the freeze."""
    rows = [manifest_row("kurosiwo/k1", event="kurosiwo:300", emsr="EMSR300"),
            manifest_row("kurosiwo/k2", event="kurosiwo:300", emsr="EMSR300")]
    freeze = freeze_from(tmp_path, rows, {"kurosiwo/k1": "DEV", "kurosiwo/k2": "DEV"},
                         clusters={"kurosiwo/k1": "c1", "kurosiwo/k2": "c1"}, pilot=set(pilot))
    store = TileStore(tmp_path)
    for tile, grid in (("kurosiwo/k1", grid64()), ("kurosiwo/k2", grid64(x0=500640.0))):
        store.write(tile, "native", {"post": np.zeros((2, 64, 64), np.float16)}, {"grid": grid.to_dict()})
    return freeze
