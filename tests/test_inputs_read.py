"""Window reads onto tile grids (WarpedVRT from local GeoTIFFs on other grids), retries with re-signing, missing
sources, first-valid mosaics and the GDAL options."""
from __future__ import annotations

import re
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from inputs_fixtures import UTM, X0, Y0, tile_grid, write_tif
from obsflood import geo
from obsflood.inputs.gdal_env import gdal_env
from obsflood.inputs.read import (HandleCache, ReadError, SourceMissing, coarse_grid, is_missing, mosaic_first_valid,
                                  positive, read_onto_grid)
from obsflood.inputs.sign import Signer


def test_reads_a_geographic_raster_onto_a_utm_grid(tmp_path):
    grid = tile_grid(size=40)
    lon0, lat0, lon1, lat1 = grid.lonlat_bounds()
    step = 0.0001
    w = int((lon1 - lon0) / step) + 20
    h = int((lat1 - lat0) / step) + 20
    data = np.full((h, w), 0.05, np.float32)
    data[:, : w // 2] = 0.0                                       # nodata on the west half
    path = write_tif(tmp_path / "geo.tif", data, crs="EPSG:4326",
                     transform=(step, 0.0, lon0 - 10 * step, 0.0, -step, lat1 + 10 * step), nodata=0.0)
    out = read_onto_grid(str(path), grid)
    assert out.shape == (40, 40) and out.dtype == np.float32
    finite = np.isfinite(out)
    assert 0.3 < finite.mean() < 0.7 and np.allclose(out[finite], 0.05, atol=1e-6)
    assert finite[:, -1].all() and not finite[:, 0].any()          # west half missing, east half read
    nearest = read_onto_grid(str(path), grid, resampling="nearest", dst_nodata=-1.0)
    values = np.unique(nearest)
    assert np.isclose(values, -1.0).sum() + np.isclose(values, 0.05).sum() == len(values) == 2
    with pytest.raises(ValueError):
        read_onto_grid(str(path), grid, resampling="lanczos9")


def test_coarse_reads_and_grids(tmp_path):
    grid = tile_grid(size=33)
    coarse = coarse_grid(grid, 20.0)
    assert coarse.shape == (17, 17) and coarse.res == (20.0, 20.0) and coarse.transform[2] == X0
    assert coarse_grid(grid.to_dict(), 10.0) == grid
    data = np.full((60, 60), 2.0, np.float32)
    data[30:] = 4.0
    path = write_tif(tmp_path / "a.tif", data, transform=(10.0, 0.0, X0 - 50, 0.0, -10.0, Y0 + 50))
    out = read_onto_grid(str(path), grid, out_res=20.0)
    assert out.shape == (17, 17) and np.isfinite(out).all()
    assert np.allclose(out[0], 2.0) and np.allclose(out[-1], 4.0)
    with pytest.raises(ValueError):
        coarse_grid(geo.Grid(UTM, (10.0, 1.0, X0, 0.0, -10.0, Y0), 4, 4), 20.0)


def test_retries_resign_after_403_and_missing_sources_fail_at_once(tmp_path):
    import rasterio
    from rasterio.errors import RasterioIOError
    grid = tile_grid(size=8)
    path = write_tif(tmp_path / "b.tif", np.full((20, 20), 3.0, np.float32),
                     transform=(10.0, 0.0, X0 - 50, 0.0, -10.0, Y0 + 50))
    blob = "https://acct.blob.core.windows.net/cont/b.tif"
    issued = []

    def token_api(url):
        issued.append(url)
        return {"token": f"sig={len(issued)}"}

    signer = Signer(fetch=token_api, use_library=False, sleep=lambda s: None)
    opened = []

    def opener(href):
        opened.append(href)
        if href.endswith("sig=1"):                                 # an expired token: every read fails
            raise RasterioIOError("HTTP response code: 403")
        return rasterio.open(path)

    sleeps = []
    out = read_onto_grid(blob, grid, resign=signer.resign, opener=opener, sleep=sleeps.append)
    assert np.allclose(out, 3.0) and opened == [blob + "?sig=1", blob + "?sig=2"] and sleeps == [2.0]
    with HandleCache(opener) as handles:                            # cached handles are dropped after a failure
        out = read_onto_grid(blob, grid, resign=signer.resign, handles=handles, sleep=sleeps.append)
        read_onto_grid(blob, grid, resign=signer.resign, handles=handles, sleep=sleeps.append)
        assert np.allclose(out, 3.0) and len(handles) == 1
    calls = []

    def missing(href):
        calls.append(href)
        raise RasterioIOError("HTTP response code: 404")
    with pytest.raises(SourceMissing):
        read_onto_grid(blob, grid, resign=signer.resign, opener=missing, sleep=sleeps.append)
    assert len(calls) == 1
    with pytest.raises(SourceMissing):
        read_onto_grid(str(tmp_path / "absent.tif"), grid)

    def broken(href):
        raise RasterioIOError("HTTP response code: 500")
    sleeps.clear()
    with pytest.raises(ReadError, match="3 attempt"):
        read_onto_grid(blob, grid, opener=broken, attempts=3, sleep=sleeps.append)
    assert sleeps == [2.0, 4.0]


def test_mosaic_first_valid_in_order():
    a = np.full((2, 3, 3), np.nan, np.float32)
    a[:, 0] = 1.0
    a[1, 0, 0] = np.nan                                            # one polarisation missing: not valid there
    b = np.full((2, 3, 3), 2.0, np.float32)
    b[:, 2] = 0.0
    out, filled = mosaic_first_valid([a, b], valid=positive)
    assert out[:, 0, 1].tolist() == [1.0, 1.0] and out[:, 0, 0].tolist() == [2.0, 2.0]
    assert out[:, 1, 1].tolist() == [2.0, 2.0] and np.isnan(out[:, 2]).all()
    assert filled.sum() == 6
    flat, mask = mosaic_first_valid([np.array([[np.nan, 1.0]]), np.array([[5.0, 6.0]])])
    assert flat.tolist() == [[5.0, 1.0]] and mask.all()
    with pytest.raises(ValueError):
        mosaic_first_valid([])
    with pytest.raises(ValueError):
        mosaic_first_valid([np.zeros((2, 2)), np.zeros((3, 3))])


def test_gdal_env_merges_options_proxy_and_ca(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.test:3128")
    monkeypatch.setenv("SSL_CERT_FILE", "/etc/ca.pem")
    monkeypatch.delenv("CURL_CA_BUNDLE", raising=False)
    monkeypatch.delenv("OBSFLOOD_GDAL_CACHE_MB", raising=False)
    env = gdal_env(256, extra={"GDAL_NUM_THREADS": 2})
    assert env["GDAL_HTTP_PROXY"] == "http://proxy.test:3128" and env["CURL_CA_BUNDLE"] == "/etc/ca.pem"
    assert env["CPL_VSIL_CURL_CACHE_SIZE"] == str(256 * 1024 * 1024) and env["GDAL_HTTP_MULTIRANGE"] == "YES"
    assert env["GDAL_HTTP_LOW_SPEED_TIME"] == "120" and env["GDAL_NUM_THREADS"] == "2"
    assert all(isinstance(v, str) for v in env.values())
    monkeypatch.setenv("OBSFLOOD_GDAL_CACHE_MB", "64")
    assert gdal_env(256)["CPL_VSIL_CURL_CACHE_SIZE"] == str(64 * 1024 * 1024)
    monkeypatch.setenv("OBSFLOOD_GDAL_CACHE_MB", "lots")
    with pytest.raises(ValueError):
        gdal_env()


def test_coarse_reads_use_the_matching_internal_overview(tmp_path):
    import rasterio
    from rasterio.enums import Resampling
    grid = tile_grid(size=16)
    data = np.zeros((40, 40), np.float32)
    data[::2, ::2], data[1::2, 1::2] = 4.0, 4.0                 # checkerboard 0/4: 2x2 averages are 2
    data[data == 0] = 1e-3
    path = write_tif(tmp_path / "ovr.tif", data, transform=(10.0, 0.0, X0 - 40, 0.0, -10.0, Y0 + 40))
    with rasterio.open(path, "r+") as dst:
        dst.build_overviews([2, 4], Resampling.average)
    calls = []

    def opener(href, **options):
        calls.append(options)
        return rasterio.open(href, **options)

    out = read_onto_grid(str(path), grid, out_res=20.0, opener=opener, use_overview=True)
    assert calls == [{}, {"overview_level": 0}] and out.shape == (8, 8)
    assert np.allclose(out, 2.0005, atol=1e-3)
    full = read_onto_grid(str(path), grid, "bilinear", None, np.nan, 20.0)     # the SPEC positional signature
    assert full.shape == (8, 8) and np.allclose(full, 2.0005, atol=1e-3)       # GDAL averages when coarsening
    calls.clear()
    read_onto_grid(str(path), grid, out_res=10.0, opener=opener, use_overview=True)
    assert calls == [{}]                                          # no overview at the native resolution


# ------------------------------------------------------------------ GDAL's /vsicurl cache of failed opens (local HTTP)
def _no_proxy(monkeypatch):
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")


def _http(payloads, *, fail=None, port=0):
    """A local HTTP server with Range support: 503 to the first fail[name] requests of a name, 404 for names it
    does not hold; returns (server, requests per name)."""
    hits: dict[str, int] = {}
    fail = dict(fail or {})

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _answer(self, head):
            name = self.path.split("?")[0].lstrip("/")
            hits[name] = hits.get(name, 0) + 1
            if name not in payloads or fail.get(name, 0) > 0:
                if name in payloads:
                    fail[name] -= 1
                self.send_response(503 if name in payloads else 404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            data = payloads[name]
            ranged = self.headers.get("Range")
            if ranged:
                start, end = re.match(r"bytes=(\d+)-(\d*)", ranged).groups()
                start, end = int(start), min(int(end) if end else len(data) - 1, len(data) - 1)
                chunk = data[start:end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            else:
                chunk = data
                self.send_response(200)
            self.send_header("Content-Length", str(len(chunk)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            if not head:
                self.wfile.write(chunk)

        def do_GET(self):
            self._answer(False)

        def do_HEAD(self):
            self._answer(True)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, hits


def _payload(tmp_path, name):
    return write_tif(tmp_path / name, np.full((20, 20), 3.0, np.float32),
                     transform=(10.0, 0.0, X0 - 50, 0.0, -10.0, Y0 + 50)).read_bytes()


def test_retries_reach_the_server_although_gdal_cached_the_failed_open(tmp_path, monkeypatch):
    """Regression: GDAL caches a failed /vsicurl open per URL for the life of the process. When re-signing gave the
    same URL back (a reused token, or no signer), every retry failed at once without a request, and other tiles
    reading the scene failed too. Retries now bypass that cache; an explicit 404 still fails at once."""
    _no_proxy(monkeypatch)
    grid = tile_grid(size=8)
    server, hits = _http({"c.tif": _payload(tmp_path, "c.tif")}, fail={"c.tif": 7})
    env = gdal_env(64, extra={"GDAL_HTTP_RETRY_DELAY": "0.05"})          # GDAL itself tries 1 + 4 times
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        out = read_onto_grid(f"{base}/c.tif?sig=same", grid, attempts=4, resign=lambda href, force: href,
                             sleep=lambda s: None, env=env)
        assert np.allclose(out, 3.0) and hits["c.tif"] > 7
        import rasterio
        with rasterio.Env(**env), rasterio.open(f"{base}/c.tif?sig=same") as src:     # no stale failure left
            assert src.width == 20
        sleeps = []
        with pytest.raises(SourceMissing):
            read_onto_grid(f"{base}/gone.tif?sig=same", grid, attempts=4, resign=lambda href, force: href,
                           sleep=sleeps.append, env=env)
        assert sleeps == [] and hits["gone.tif"] == 1
    finally:
        server.shutdown()
        server.server_close()


def test_a_connection_failure_is_retried_not_taken_for_a_missing_source(tmp_path, monkeypatch):
    """Regression: after a refused or reset connection GDAL answers a reopen of the same URL from its cache with
    '... does not exist in the file system', which read as a missing source (SourceMissing: the item was silently
    dropped from its pass). For remote sources only an explicit HTTP 404 means missing now."""
    from rasterio.errors import RasterioIOError
    _no_proxy(monkeypatch)
    grid = tile_grid(size=8)
    payload = _payload(tmp_path, "d.tif")
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    servers = []

    def sleep(seconds):                                  # the server comes up while the reader waits
        if not servers:
            servers.append(_http({"d.tif": payload}, port=port)[0])

    env = gdal_env(64, extra={"GDAL_HTTP_RETRY_DELAY": "0.05"})
    try:
        out = read_onto_grid(f"http://127.0.0.1:{port}/d.tif?sig=same", grid, attempts=3,
                             resign=lambda href, force: href, sleep=sleep, env=env)
        assert servers and np.allclose(out, 3.0)
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
    cached = RasterioIOError("'/vsicurl/https://a.test/y.tif' does not exist in the file system, and is not "
                             "recognized as a supported dataset name.")
    assert not is_missing(cached, "https://a.test/y.tif") and not is_missing(cached, "/vsicurl/https://a.test/y.tif")
    assert is_missing(RasterioIOError("HTTP response code: 404"), "https://a.test/y.tif")
    assert is_missing(RasterioIOError("'/data/y.tif' does not exist in the file system"), "/data/y.tif")
    assert is_missing(FileNotFoundError("y.tif"), "/data/y.tif") and is_missing(cached)
