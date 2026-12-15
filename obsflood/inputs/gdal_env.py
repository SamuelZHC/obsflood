"""One set of GDAL options for every remote raster read (Sentinel-1 RTC, Sentinel-2, GLO-30, HAND, WorldCover).

Union of the two TRACE-Flood option sets: multi-range requests and a process-wide /vsicurl block cache (neighbouring
tiles of one event read the same COG blocks), GDAL's own HTTP retries, and timeouts that turn a stalled connection
into an error the caller retries (connect 30 s; a transfer slower than 256 B/s for `low_speed_s` fails; no short cap
on a slow but moving transfer). The environment's HTTPS proxy and CA bundle are passed on to GDAL.
"""
from __future__ import annotations

import os
from typing import Mapping

DEFAULT_CACHE_MB = 512
CA_VARIABLES = ("CURL_CA_BUNDLE", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE")
BLOCK_CACHE_PER_WORKER_MB = 384                     # decoded COG blocks a fetch group keeps hot (measured: a dense
BLOCK_CACHE_RAM_SHARE = 0.25                        # 25-tile group of the S1 chain needs about 130 MB)


def cache_mb_default(configured: int | None = None) -> int:
    """The /vsicurl cache size in MB: OBSFLOOD_GDAL_CACHE_MB, else the configured value, else 512."""
    text = os.environ.get("OBSFLOOD_GDAL_CACHE_MB")
    if text:
        try:
            return max(16, int(text))
        except ValueError as exc:
            raise ValueError(f"OBSFLOOD_GDAL_CACHE_MB={text!r} is not an integer") from exc
    return max(16, int(configured if configured is not None else DEFAULT_CACHE_MB))


def gdal_env(cache_mb: int | None = None, *, low_speed_s: int = 120, extra: Mapping[str, str] | None = None) -> dict:
    """GDAL configuration options (strings) for rasterio.Env(**options)."""
    options = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF,.tiff,.jp2",
        "GDAL_HTTP_MULTIRANGE": "YES",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        "GDAL_HTTP_VERSION": "2",
        "GDAL_HTTP_MAX_RETRY": "4",
        "GDAL_HTTP_RETRY_DELAY": "2",
        "GDAL_HTTP_CONNECTTIMEOUT": "30",
        "GDAL_HTTP_TIMEOUT": "900",
        "GDAL_HTTP_LOW_SPEED_TIME": str(int(max(10, low_speed_s))),
        "GDAL_HTTP_LOW_SPEED_LIMIT": "256",
        "VSI_CACHE": "TRUE",
        "VSI_CACHE_SIZE": str(64 * 1024 * 1024),          # per open file
        "CPL_VSIL_CURL_CACHE_SIZE": str(cache_mb_default(cache_mb) * 1024 * 1024),   # process-wide block cache
    }
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if proxy:
        options["GDAL_HTTP_PROXY"] = proxy
    for name in CA_VARIABLES:
        if os.environ.get(name):
            options["CURL_CA_BUNDLE"] = os.environ[name]
            break
    for key, value in (extra or {}).items():
        options[str(key)] = str(value)
    return options


def physical_ram_mb() -> int | None:
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // (1024 * 1024))
    except (AttributeError, ValueError, OSError):
        return None


def block_cache_target_mb(workers: int, configured: int | None = None) -> int | None:
    """The GDAL raster block cache (decoded blocks, process-wide) a fetch with `workers` threads should have:
    OBSFLOOD_GDAL_BLOCK_CACHE_MB, else the configured inputs.fetch.gdal_block_cache_mb, else
    BLOCK_CACHE_PER_WORKER_MB per worker, at most BLOCK_CACHE_RAM_SHARE of the physical memory. None: leave GDAL's own
    setting (GDAL_CACHEMAX, default 5 % of the memory)."""
    text = os.environ.get("OBSFLOOD_GDAL_BLOCK_CACHE_MB")
    if text:
        try:
            return max(64, int(text))
        except ValueError as exc:
            raise ValueError(f"OBSFLOOD_GDAL_BLOCK_CACHE_MB={text!r} is not an integer") from exc
    if configured is not None:
        return max(64, int(configured))
    want = BLOCK_CACHE_PER_WORKER_MB * max(1, int(workers))
    ram = physical_ram_mb()
    return int(min(want, ram * BLOCK_CACHE_RAM_SHARE)) if ram else want


def ensure_block_cache(target_mb: int | None) -> int | None:
    """Raise GDAL's block cache to `target_mb` MB (never lowers it) and return the size in effect (MB; None when it
    cannot be read). The tiles of one fetch group read the same COG blocks through the group's open handles, so the
    blocks of every running group must fit: with too small a cache each tile downloads them again (several times the
    traffic). The read values do not depend on it."""
    try:
        import rasterio.env
        current = int(rasterio.env.get_gdal_config("GDAL_CACHEMAX") or 0)        # bytes
        if target_mb is not None and current < int(target_mb) * 1024 * 1024:
            rasterio.env.set_gdal_config("GDAL_CACHEMAX", int(target_mb) * 1024 * 1024)
            current = int(rasterio.env.get_gdal_config("GDAL_CACHEMAX") or 0)
        return current // (1024 * 1024)
    except Exception:  # noqa: BLE001 - a cache that cannot be set leaves the reads correct, only slower
        return None


def cache_note(workers: int, configured_block_mb: int | None = None, vsicurl_mb: int | None = None) -> str:
    """Set the block cache for a fetch and describe both caches for its banner."""
    block = ensure_block_cache(block_cache_target_mb(workers, configured_block_mb))
    return (f"GDAL block cache {block if block is not None else '?'} MB (OBSFLOOD_GDAL_BLOCK_CACHE_MB), /vsicurl "
            f"{cache_mb_default(vsicurl_mb)} MB (OBSFLOOD_GDAL_CACHE_MB)")
