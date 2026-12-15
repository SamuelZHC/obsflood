"""Terrain sources: official names, local resampling into 'terrain' and 'landcover', 404-absent sources, HTTP Range
resume of whole-tile downloads (local http.server), the whole-tile fallback and the stale-geometry rebuild."""
from __future__ import annotations

import math
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from inputs_fixtures import X0, make_corpus, tile_grid, write_tif
from obsflood.inputs import terrain
from obsflood.inputs.batch import TileInfo
from obsflood.inputs.geometry import pad_grid
from obsflood.inputs.terrain import (DEM_PAD_PX, SourceSet, TerrainNetwork, build_tile, fetch_source, read_kind,
                                     remote_absent, run_terrain, source_name, source_tiles, source_url)
from obsflood.io import is_done
from obsflood.store import TileStore

# rasterio.merge multiplies affine transforms with '*' (a pending deprecation inside the library)
pytestmark = pytest.mark.filterwarnings("ignore:Use `@` matmul:PendingDeprecationWarning")
SIZE = {"dem": 360, "hand": 360, "worldcover": 1800}          # pixels per source tile side
DEM_PER_DEG = 5000.0                       # metres per degree of longitude: about 3.6 deg of slope at 45 N


def write_sources(directory, kind, grid, hand_invalid_east_of=9.002):
    """Synthetic official-name source tiles covering a grid (EPSG:4326)."""
    step = terrain.STEP_DEG[kind]
    paths = []
    for name in source_tiles(kind, grid):
        lat, lon = _corner(name, kind)
        size = SIZE[kind]
        res = step / size
        lons = lon + (np.arange(size) + 0.5) * res
        if kind == "dem":
            data, nodata = np.tile((200.0 + DEM_PER_DEG * (lons - 9.0)).astype(np.float32), (size, 1)), None
        elif kind == "hand":
            data = np.full((size, size), 3.0, np.float32)
            if hand_invalid_east_of is not None:
                data[:, lons > hand_invalid_east_of] = -9999.0        # no HAND east of 9.002 E
            nodata = -9999.0
        else:
            data = np.where(lons < 9.0015, 10, 50).astype(np.uint8)[None].repeat(size, 0)
            nodata = 0
        paths.append(write_tif(directory / name, data, crs="EPSG:4326",
                               transform=(res, 0.0, lon, 0.0, -res, lat + step), nodata=nodata))
    return paths


def _corner(name, kind):
    import re
    if kind == "worldcover":
        m = re.search(r"_([NS])(\d{2})([EW])(\d{3})_Map", name)
    else:
        m = re.search(r"_([NS])(\d{2})_00_([EW])(\d{3})_00_", name)
    lat = int(m.group(2)) * (1 if m.group(1) == "N" else -1)
    lon = int(m.group(4)) * (1 if m.group(3) == "E" else -1)
    return lat, lon


def no_remote(kind, name):
    raise AssertionError(f"remote access for {name}")


def test_official_names_urls_and_tiling():
    assert source_name("dem", 45, 9) == "Copernicus_DSM_COG_10_N45_00_E009_00_DEM.tif"
    assert source_name("hand", -3, -60) == "Copernicus_DSM_COG_10_S03_00_W060_00_HAND.tif"
    assert source_name("worldcover", 45, 9) == "ESA_WorldCover_10m_2021_v200_N45E009_Map.tif"
    assert source_url("dem", source_name("dem", 45, 9)) == (
        "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N45_00_E009_00_DEM/"
        "Copernicus_DSM_COG_10_N45_00_E009_00_DEM.tif")
    assert source_url("hand", "x.tif").startswith("https://glo-30-hand.s3.us-west-2.amazonaws.com/")
    assert source_url("worldcover", "y.tif").startswith("https://esa-worldcover.s3.eu-central-1.amazonaws.com/")
    with pytest.raises(ValueError):
        source_name("slope", 0, 0)
    grid = tile_grid()                                     # x = 500000 is the 9 E meridian: west edge on it
    assert source_tiles("dem", grid) == ["Copernicus_DSM_COG_10_N45_00_E008_00_DEM.tif",
                                         "Copernicus_DSM_COG_10_N45_00_E009_00_DEM.tif"]
    assert source_tiles("worldcover", tile_grid(x0=X0 + 1000)) == ["ESA_WorldCover_10m_2021_v200_N45E009_Map.tif"]


def _sets(tmp_path, network):
    return {kind: SourceSet(kind, network, source_dirs=[tmp_path / "src"], cache_dir=tmp_path / "cache" / kind)
            for kind in terrain.KINDS}


def test_tile_from_local_sources(tmp_path):
    grid = tile_grid(size=40)
    for kind in terrain.KINDS:
        write_sources(tmp_path / "src", kind, pad_grid(grid, DEM_PAD_PX) if kind == "dem" else grid)
    network = TerrainNetwork(url_fn=no_remote)
    info = TileInfo("geoid/t", "geoid", "geoid:EMSR1", grid, grid.lonlat_bounds())
    product = build_tile(info, _sets(tmp_path, network), orbit_state="ascending")
    arrays, meta = product.terrain
    assert set(arrays) == {"dem", "slope", "relief", "hand", "geom"} and arrays["dem"].dtype == np.float32
    assert np.isfinite(arrays["dem"]).all() and np.isfinite(arrays["slope"]).all()      # padding: border known
    expected_slope = math.degrees(math.atan(DEM_PER_DEG / (111320.0 * math.cos(math.radians(45.14)))))
    assert np.allclose(arrays["slope"].astype(np.float32), expected_slope, atol=0.3)
    assert np.isfinite(arrays["relief"]).all() and not arrays["geom"].any()
    hand = arrays["hand"].astype(np.float32)
    assert np.allclose(hand[np.isfinite(hand)], 3.0) and 0.1 < np.isnan(hand).mean() < 0.9
    lon_cols = np.isnan(hand).any(axis=0)
    assert not lon_cols[0] and lon_cols[-1]                       # invalid east of 9.002 E
    worldcover = product.landcover[0]["worldcover"]
    assert set(np.unique(worldcover)) == {10, 50} and worldcover[0, 0] == 10 and worldcover[0, -1] == 50
    assert meta["orbit_state"] == "ascending" and meta["orbit_state_source"] == "post_pass"
    assert all(s["location"] == "local" for s in meta["sources"]["dem"]) and meta["dem_pad_px"] == DEM_PAD_PX
    assert product.info["hand_known"] < 1.0 and product.info["dem_known"] == 1.0


def test_absent_sources_stay_unknown(tmp_path):
    grid = tile_grid(x0=X0 + 1000, size=16)
    opened = []

    def opener(path):
        opened.append(path)
        raise RuntimeError("HTTP response code: 404")

    network = TerrainNetwork(url_fn=lambda k, n: f"https://example.test/{n}", opener=opener,
                             absent_fn=lambda url: True, sleep=lambda s: None)
    sources = SourceSet("hand", network, cache_dir=tmp_path / "cache")
    out = read_kind("hand", grid, sources)
    assert np.isnan(out).all() and opened == ["/vsicurl/https://example.test/" + source_tiles("hand", grid)[0]]
    assert list(sources.availability.values())[0]["location"] == "absent"
    worldcover = read_kind("worldcover", grid, SourceSet("worldcover", network))
    assert worldcover.dtype == np.uint8 and not worldcover.any()


def test_whole_tile_fallback_when_windowed_reads_keep_failing(tmp_path):
    import rasterio
    grid = tile_grid(x0=X0 + 1000, size=16)
    write_sources(tmp_path / "prepared", "hand", grid, hand_invalid_east_of=None)

    def opener(path):
        if path.startswith("/vsicurl/"):
            raise RuntimeError("CURL error: stalled")
        return rasterio.open(path)

    def unreachable(url):
        raise urllib.error.URLError("connection refused")

    fetched = []

    def fetch(kind, name, cache_dir, url=None):
        fetched.append((name, url))
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / name).write_bytes((tmp_path / "prepared" / name).read_bytes())
        return cache_dir / name

    messages = []
    network = TerrainNetwork(url_fn=lambda k, n: f"http://127.0.0.1:9/{n}", opener=opener, absent_fn=unreachable,
                             fetch=fetch, sleep=lambda s: None, retry_wait=0.0)
    sources = SourceSet("hand", network, cache_dir=tmp_path / "cache", report=messages.append)
    out = read_kind("hand", grid, sources)
    assert np.allclose(out, 3.0) and fetched and fetched[0][1].startswith("http://127.0.0.1:9/")
    assert any("attempt 1 failed" in m for m in messages) and sources.availability[fetched[0][0]]["location"] == "local"

    def never(kind, name, cache_dir, url=None):
        raise OSError("disk full")
    failing = TerrainNetwork(url_fn=lambda k, n: f"http://127.0.0.1:9/{n}", opener=opener, absent_fn=unreachable,
                             fetch=never, sleep=lambda s: None, retry_wait=0.0)
    with pytest.raises(RuntimeError, match="failed after 3 attempts"):
        read_kind("hand", grid, SourceSet("hand", failing, cache_dir=tmp_path / "other"), retries=3)


def _serve(payloads):
    """A local HTTP server with Range support whose first response is cut halfway (TRACE-Flood test pattern)."""
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_HEAD(self):
            name = self.path.rsplit("/", 1)[-1]
            if name not in payloads:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payloads[name])))
            self.end_headers()

        def do_GET(self):
            name = self.path.rsplit("/", 1)[-1]
            if name not in payloads:
                self.send_error(404)
                return
            data = payloads[name]
            ranged = self.headers.get("Range")
            start = int(ranged.split("=")[1].split("-")[0]) if ranged else 0
            body = data[start:]
            self.send_response(206 if ranged else 200)
            if ranged:
                self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            calls.append(ranged)
            if len(calls) == 1:
                self.wfile.write(body[: len(body) // 2])
                self.close_connection = True
                return
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, calls


def test_whole_tile_download_resumes_a_cut_response_and_reports_absent(tmp_path, monkeypatch):
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    grid = tile_grid(x0=X0 + 1000, size=8)
    path = write_sources(tmp_path / "src", "hand", grid)[0]
    payload = path.read_bytes()
    server, calls = _serve({path.name: payload})
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        messages = []
        got = fetch_source("hand", path.name, tmp_path / "cache", url=f"{base}/{path.name}", wait=0,
                           sleep=lambda s: None, report=messages.append)
        assert got.read_bytes() == payload and not (tmp_path / "cache" / (path.name + ".part")).exists()
        assert calls[0] is None and calls[1] is not None and calls[1].startswith("bytes=")
        assert any("attempt 1" in m for m in messages)
        assert fetch_source("hand", path.name, tmp_path / "cache", url=f"{base}/{path.name}") == got   # cached
        assert fetch_source("hand", "missing.tif", tmp_path / "cache", url=f"{base}/missing.tif", wait=0,
                            sleep=lambda s: None) is None
        assert remote_absent(f"{base}/missing.tif") is True and remote_absent(f"{base}/{path.name}") is False
    finally:
        server.shutdown()
        server.server_close()


def test_run_terrain_builds_layers_and_rebuilds_default_geometry_once_unified_exists(tmp_path):
    tiles = {"geoid/a": {"grid": tile_grid(x0=X0 + 1000), "event": "geoid:EMSR1"},
             "geoid/b": {"grid": tile_grid(x0=X0 + 1400), "event": "geoid:EMSR1"}}
    for spec in tiles.values():
        for kind in terrain.KINDS:
            write_sources(tmp_path / "src", kind, pad_grid(spec["grid"], DEM_PAD_PX))
    src = tmp_path / "src"
    ctx = make_corpus(tmp_path, tiles, overrides=[
        f"inputs.terrain.source_dirs={{dem: {src}, hand: [{src}], worldcover: {src}}}", "inputs.fetch.workers=2"])
    store = TileStore(ctx.corpus_root)
    store.write("geoid/a", "unified", {"post": np.zeros((2, 32, 32), np.float16)}, {"orbit_state": "ascending"})
    network = TerrainNetwork(url_fn=no_remote)
    summary = run_terrain(ctx, "pilot", network=network)
    assert summary["ok"] == 2 and summary["failed"] == 0
    meta_a = store.read("geoid/a", "terrain", keys=[])["meta"]
    meta_b = store.read("geoid/b", "terrain", keys=[])["meta"]
    assert meta_a["orbit_state_source"] == "post_pass" and meta_b["orbit_state_source"] == "default"
    assert store.read("geoid/b", "landcover")["worldcover"].dtype == np.uint8
    groups = list((ctx.local.cache_root / "inputs" / "terrain").iterdir())
    assert len(groups) == 1 and is_done(groups[0])
    assert run_terrain(ctx, "pilot", network=network)["skipped"] == 2
    store.write("geoid/b", "unified", {"post": np.zeros((2, 32, 32), np.float16)}, {"orbit_state": "descending"})
    again = run_terrain(ctx, "pilot", network=network)
    assert again["ok"] == 1 and again["skipped"] == 1
    assert store.read("geoid/b", "terrain", keys=[])["meta"]["orbit_state_source"] == "post_pass"


def test_terrain_geometry_follows_a_changed_post_orbit(tmp_path):
    """Regression: the terrain layer was rebuilt only when its geometry used the default orbit state, so after
    'inputs fetch --layers s1 --force' moved the post pass from ascending to descending, geom kept the east-looking
    layover/shadow mask. needs_build compares the recorded orbit state with the unified one now."""
    tiles = {"geoid/a": {"grid": tile_grid(x0=X0 + 1000), "event": "geoid:EMSR1"}}
    for kind in terrain.KINDS:
        write_sources(tmp_path / "src", kind, pad_grid(tiles["geoid/a"]["grid"], DEM_PAD_PX))
    src = tmp_path / "src"
    ctx = make_corpus(tmp_path, tiles, overrides=[
        f"inputs.terrain.source_dirs={{dem: {src}, hand: {src}, worldcover: {src}}}", "inputs.fetch.workers=1"])
    store = TileStore(ctx.corpus_root)
    network = TerrainNetwork(url_fn=no_remote)
    store.write("geoid/a", "unified", {"post": np.zeros((2, 32, 32), np.float16)}, {"orbit_state": "ascending"})
    assert run_terrain(ctx, "pilot", network=network)["ok"] == 1
    assert store.read("geoid/a", "terrain", keys=[])["meta"]["orbit_state"] == "ascending"
    assert not terrain.needs_build(store, "geoid/a", False)
    store.write("geoid/a", "unified", {"post": np.zeros((2, 32, 32), np.float16)}, {"orbit_state": "descending"})
    assert terrain.needs_build(store, "geoid/a", False)
    again = run_terrain(ctx, "pilot", network=network)
    meta = store.read("geoid/a", "terrain", keys=[])["meta"]
    assert again["ok"] == 1 and meta["orbit_state"] == "descending" and meta["orbit_state_source"] == "post_pass"
    assert run_terrain(ctx, "pilot", network=network)["skipped"] == 1


def test_windowed_retries_bypass_the_gdal_cache_of_failed_opens(tmp_path):
    """Regression: GDAL caches a failed /vsicurl open per URL, and terrain sources have fixed URLs, so the windowed
    retry of a source never reached the server. Retries set CPL_VSIL_CURL_NON_CACHED for the remote sources."""
    import rasterio
    grid = tile_grid(x0=X0 + 1000, size=16)
    write_sources(tmp_path / "prepared", "hand", grid, hand_invalid_east_of=None)
    seen = []

    def opener(path):
        seen.append(rasterio.env.getenv().get("CPL_VSIL_CURL_NON_CACHED"))
        if len(seen) == 1:
            raise RuntimeError("CURL error: Recv failure: Connection reset by peer")
        return rasterio.open(tmp_path / "prepared" / path.rsplit("/", 1)[-1])

    def unreachable(url):
        raise urllib.error.URLError("connection reset")

    network = TerrainNetwork(url_fn=lambda k, n: f"https://example.test/{n}", opener=opener, absent_fn=unreachable,
                             sleep=lambda s: None, retry_wait=0.0)
    out = read_kind("hand", grid, SourceSet("hand", network, cache_dir=tmp_path / "cache"))
    name = source_tiles("hand", grid)[0]
    assert np.allclose(out, 3.0) and seen[0] is None and seen[1] == f"/vsicurl/https://example.test/{name}"
