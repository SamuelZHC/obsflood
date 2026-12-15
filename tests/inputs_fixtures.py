"""Builders for the inputs tests: GeoTIFFs, fake STAC items, a tiny frozen corpus with native layers, a context."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from helpers import freeze_from, manifest_row
from obsflood import geo
from obsflood.config import load_config
from obsflood.runtime import Context
from obsflood.store import TileStore

UTM = "EPSG:32632"
X0, Y0 = 500000.0, 5000000.0                 # about 9.0 E, 45.1 N


def write_tif(path: Path, data: np.ndarray, *, crs: str = UTM, transform=None, nodata=None) -> Path:
    import rasterio
    from rasterio.transform import Affine
    data = np.asarray(data)
    if data.ndim == 2:
        data = data[None]
    path.parent.mkdir(parents=True, exist_ok=True)
    affine = transform if isinstance(transform, Affine) else Affine(*transform)
    with rasterio.open(path, "w", driver="GTiff", width=data.shape[2], height=data.shape[1], count=data.shape[0],
                       dtype=str(data.dtype), crs=crs, transform=affine, nodata=nodata) as out:
        out.write(data)
    return path


def tile_grid(x0: float = X0, y0: float = Y0, size: int = 32) -> geo.Grid:
    return geo.Grid(UTM, (10.0, 0.0, x0, 0.0, -10.0, y0), size, size)


def lonlat_polygon(bounds, crs: str = UTM) -> dict:
    """GeoJSON polygon (lon/lat) of projected bounds."""
    x0, y0, x1, y1 = geo.transform_bounds(crs, "EPSG:4326", bounds)
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


def s1_feature(item_id: str, when: datetime, *, orbit: int, state: str, hrefs: dict, geometry: dict | None,
               platform: str = "SENTINEL-1A", mode: str = "IW") -> dict:
    props = {"datetime": when.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), "platform": platform,
             "sat:relative_orbit": orbit, "sat:orbit_state": state, "sar:instrument_mode": mode,
             "sar:polarizations": ["VV", "VH"]}
    feature = {"type": "Feature", "id": item_id, "properties": props,
               "assets": {pol: {"href": str(href)} for pol, href in hrefs.items()}}
    if geometry is not None:
        feature["geometry"] = geometry
        polygons = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
        points = [p for polygon in polygons for ring in polygon for p in ring]
        feature["bbox"] = [min(p[0] for p in points), min(p[1] for p in points), max(p[0] for p in points),
                           max(p[1] for p in points)]
    return feature


def utc(year, month, day, hour=5, minute=30, second=0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)


class SceneFactory:
    """Constant-power GeoTIFF pairs (vv, vh) on a 10 m grid offset by 5 m from the tile grids, covering an area
    around (X0, Y0); one pair per pass."""

    def __init__(self, root: Path, *, x0: float = X0 - 195.0, y0: float = Y0 + 195.0, size: int = 100):
        self.root = Path(root)
        self.transform = (10.0, 0.0, x0, 0.0, -10.0, y0)
        self.bounds = (x0, y0 - 10.0 * size, x0 + 10.0 * size, y0)
        self.size = size
        self.geometry = lonlat_polygon(self.bounds)

    def pair(self, name: str, vv_db: float, vh_db: float, *, nodata_rows: int = 0) -> dict:
        hrefs = {}
        for pol, db in (("vv", vv_db), ("vh", vh_db)):
            data = np.full((self.size, self.size), 10.0 ** (db / 10.0), np.float32)
            if nodata_rows:
                data[:nodata_rows] = 0.0
            hrefs[pol] = write_tif(self.root / f"{name}_{pol}.tif", data, transform=self.transform, nodata=0.0)
        return hrefs


def archive_scene(factory: SceneFactory, *, post: datetime, n_archive: int = 14, orbit: int = 117,
                  state: str = "descending", other_orbit: int = 44, n_other: int = 8,
                  extra: list | None = None) -> tuple[list[dict], dict]:
    """Features of one site: the post pass (orbit `orbit` on `post`), a pass inside the 30-day gap, `n_archive`
    same-orbit archive passes every 12 days before post - 30 d (VV -10 - 0.2 i dB), an orbit `other_orbit`
    ascending archive and a window pass of the other orbit one day after the post. Returns (features, truth)."""
    feats, truth = [], {"archive_vv": {}, "archive_vh": {}}
    hrefs = factory.pair("post", -20.0, -26.0)
    feats.append(s1_feature("S1A_post_f1", post, orbit=orbit, state=state, hrefs=hrefs, geometry=factory.geometry))
    hrefs = factory.pair("gap", -5.0, -11.0)
    feats.append(s1_feature("S1A_gap", post - timedelta(days=12), orbit=orbit, state=state, hrefs=hrefs,
                            geometry=factory.geometry))
    first = post - timedelta(days=31)
    for i in range(n_archive):
        when = first - timedelta(days=12 * i)
        vv, vh = -10.0 - 0.2 * i, -17.0 - 0.1 * i
        hrefs = factory.pair(f"arch{i:02d}", vv, vh)
        feats.append(s1_feature(f"S1A_arch{i:02d}", when, orbit=orbit, state=state, hrefs=hrefs,
                                geometry=factory.geometry))
        truth["archive_vv"][when.date().isoformat()] = vv
        truth["archive_vh"][when.date().isoformat()] = vh
    for i in range(n_other):
        when = first - timedelta(days=12 * i + 3, hours=12)
        hrefs = factory.pair(f"other{i:02d}", -7.0, -13.0)
        feats.append(s1_feature(f"S1B_other{i:02d}", when, orbit=other_orbit, state="ascending", hrefs=hrefs,
                                geometry=factory.geometry, platform="SENTINEL-1B"))
    hrefs = factory.pair("window", -21.0, -27.0)
    feats.append(s1_feature("S1B_window", post + timedelta(days=1, hours=12), orbit=other_orbit, state="ascending",
                            hrefs=hrefs, geometry=factory.geometry, platform="SENTINEL-1B"))
    feats.extend(extra or [])
    truth["latest_archive"] = first.date().isoformat()
    return feats, truth


class FakeSearch:
    """Network.search stand-in: returns the given features for every body; records the bodies."""

    def __init__(self, features: list[dict]):
        self.features = features
        self.bodies: list[dict] = []

    def __call__(self, stac_url: str, body: dict) -> list:
        self.bodies.append(body)
        return list(self.features)


def make_corpus(tmp_path: Path, tiles: dict[str, dict], *, overrides: list[str] = ()) -> Context:
    """A frozen corpus whose tiles have native layers on the given grids.

    tiles: {tile_id: {"grid": Grid, "event": str, "post_date": str, "role": 'DEV', "note": str, "pilot": bool}}."""
    corpus = tmp_path / "corpus"
    rows, roles, pilot = [], {}, set()
    for tile, spec in tiles.items():
        rows.append(manifest_row(tile, event=spec["event"], post_date=spec.get("post_date", "2021-05-01"),
                                 note=spec.get("note", ""), s1_products=spec.get("s1_products", "")))
        roles[tile] = spec.get("role", "DEV")
        if spec.get("pilot", True):
            pilot.add(tile)
    freeze_from(corpus, rows, roles, pilot=pilot)
    store = TileStore(corpus)
    for tile, spec in tiles.items():
        grid = spec["grid"]
        h, w = grid.shape
        store.write(tile, "native", {"post": np.zeros((2, h, w), np.float16), "pre": np.zeros((0, 2, h, w),
                                                                                              np.float16),
                                     "valid": np.ones((h, w), np.uint8)}, {"grid": grid.to_dict()})
    local = tmp_path / "local_paths.yaml"
    local.write_text("paths:\n  raw_datasets: {}\n  obsflood:\n"
                     f"    corpus_root: {corpus}\n    cache_root: {tmp_path / 'cache'}\n"
                     f"    runs_root: {tmp_path / 'runs'}\n", encoding="utf-8")
    cfg = load_config("configs/data.yaml", list(overrides))
    return Context(cfg=cfg, local_path=str(local))
