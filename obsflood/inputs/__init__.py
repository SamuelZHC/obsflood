"""Online inputs on each tile's canonical grid: the Sentinel-1 RTC chain, GLO-30 terrain and HAND, WorldCover, an
optional Sentinel-2 composite, and the external inputs of the mainline (JRC surface water, ImpactMesh Sentinel-2
indices, GFM flood products, event-time Sentinel-2 of example tiles, GHSL population and built-up surface).

Modules:
  gdal_env   one set of GDAL options for every remote read (HTTP retries, timeouts, caches, proxy, CA bundle)
  stac       STAC search by raw POST with next-link paging, 7-attempt backoff and an on-disk cache per request
  sign       Planetary Computer signing (the planetary_computer package when importable, else the SAS token API)
  read       windowed reads of a remote raster onto a tile grid (WarpedVRT) with retries and re-signing; mosaics
  batch      scope tiles, fetch groups (event, then spatial blocks), the thread pool with DONE markers and errors
  s1rtc      passes, post-pass matching, same-orbit pre and archive, reads, statistics -> 'unified' and 'placebo'
  terrain    GLO-30 DEM, ASF GLO-30 HAND, ESA WorldCover 2021 -> 'terrain' (dem, slope, relief, hand, geom) and
             'landcover'
  geometry   layover and shadow from the DEM and the post pass look direction
  s2         optional Sentinel-2 L2A pre-event median composite -> 'optical'
  jrc        JRC Global Surface Water (occurrence, seasonality, recurrence, extent) -> <cache_root>/explore/jrc, and
             the helpers the external-input modules share (cache paths, tile selection, resumable downloads)
  s2im       ImpactMesh-Flood Sentinel-2 L2A indices (mndwi, ndwi, clear, scl_water per timestep) ->
             <cache_root>/explore/s2im
  gfm        Copernicus Global Flood Monitoring per-scene products: fetch, freeze, status ->
             <cache_root>/stage0/gfm/tiles
  optical_event  the clearest event-time Sentinel-2 L2A scene of example tiles (figures) ->
             <cache_root>/mainline/optical
  ghsl       GHSL 2020 population and built-up surface (Mollweide 100 m) read onto tile grids: the potential
             exposure of the mainline consequence stage (local GeoTIFFs under measure.ghsl.root; not fetched here)
  evidence   the label-free 'evidence' layer (JRC occurrence, archive water share, R3) from the caches above
  background archive background quantiles and standardised residuals (label-free; used by the mainline diagnostic E)
  register   the unified and placebo layers moved onto each tile's native SAR (phase correlation, label-free)
  cli        'inputs fetch' (layers LAYER_KINDS), 'inputs status', 'inputs register', 'inputs evidence'

Every network function takes injectable fetch/open callables, so the tests run offline. Nothing here reads labels.
"""
LAYER_KINDS = ("s1", "terrain", "s2", "jrc", "s2im", "gfm", "optical_event")   # inputs fetch --layers (cli.LAYERS)
EXTERNAL_KINDS = ("jrc", "s2im", "gfm", "optical_event", "ghsl")                 # the mainline external inputs
