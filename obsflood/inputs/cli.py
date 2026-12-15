"""'inputs' command: fetch | register | status (standard library only at import)."""
from __future__ import annotations

import argparse

DESCRIPTION = """Online inputs on each tile's canonical grid (after 'corpus build' wrote the native layers):
  fetch   s1       Sentinel-1 RTC post, same-orbit pre and 24-month archive (Planetary Computer) -> 'unified',
                   wrong-orbit archive of a deterministic DEV subset -> 'placebo'
          terrain  GLO-30 DEM, slope, relief, ASF HAND, layover/shadow -> 'terrain'; ESA WorldCover -> 'landcover'
          s2       optional Sentinel-2 L2A pre-event median composite -> 'optical'
          Resumable: finished fetch groups keep a DONE marker (cache_root/inputs/<layer>/<group>/), existing layers
          are skipped unless stale (s1 layers built with other inputs.s1 settings; terrain built for another post
          orbit direction), which are rebuilt; --force rebuilds everything. Failures go to
          corpus_root/build/inputs_<layer>_errors.jsonl.
          External caches (label-free, DEV tiles of the scope; a cached tile is skipped unless --force; failures
          go to a jsonl beside the cache):
          jrc      JRC Global Surface Water (inputs/jrc.py; --source pc|gcs|local, --local-dir, --kinds,
                   --list-urls FILE; a cache lacking a requested kind gets it added) -> cache_root/explore/jrc/
          s2im     ImpactMesh Sentinel-2 L2A indices from the local S2L2A tars (inputs/s2im.py; --remote [--hf URL]
                   fetches only the scope's members by byte ranges) -> cache_root/explore/s2im/
          gfm      Copernicus GFM per-scene products (inputs/gfm.py) -> cache_root/stage0/gfm/tiles/; refused after
                   a freeze unless --unfreeze REASON; --freeze writes FROZEN.json after a complete fetch of the scope
                   (--partial REASON freezes an incomplete one); --download reads whole files instead of COG windows
                   (when range reads fail through the proxy)
          optical_event  the clearest Sentinel-2 L2A scene around the post date of the tiles of --tiles-from (a
                   short list of example tiles; inputs/optical_event.py) -> cache_root/mainline/optical/
          --refresh-stac asks the STAC API again (s1, s2, jrc --source pc, optical_event) instead of the search
          cache, e.g. for tiles reported 'no_scene'
  register  move the unified (and placebo) layers onto each tile's native SAR, label-free: phase correlation of the
          native and unified post in VV and VH, accepted when the two agree (inputs.register); a refused tile takes
          the agreed shift of its scene (dataset, event, RTC post pass); run after 'fetch --layers s1' and before
          'labels derive' (which then re-derives the moved tiles)
  evidence  the round-3 'evidence' layer (inputs/evidence.py), label-free: JRC occurrence, archive water share,
          three-state reference water, the registered evidence ladder and event-time Sentinel-2 indices, from the
          store and the jrc / s2im caches; run after 'labels derive'
  status  layers present per dataset, archive depths, finished groups, the last failures and the external caches"""
LAYERS = ("s1", "terrain", "s2", "jrc", "s2im", "gfm", "optical_event")
EXTERNAL = ("jrc", "s2im", "gfm", "optical_event")


def _split(values) -> list[str]:
    out: list[str] = []
    for value in values or []:
        out.extend(v.strip() for v in str(value).split(",") if v.strip())
    return out


def parse_layers(text: str | None, s2_enabled: bool) -> list[str]:
    """Layers to fetch in their fixed order (s1 before terrain: the geometry mask needs the post pass)."""
    from ..config import ConfigError
    if text is None:
        wanted = ["s1", "terrain"] + (["s2"] if s2_enabled else [])
    else:
        wanted = _split([text])
        bad = [w for w in wanted if w not in LAYERS]
        if bad or not wanted:
            raise ConfigError(f"--layers {text!r}: choose from {', '.join(LAYERS)} (comma-separated)")
    return [layer for layer in LAYERS if layer in wanted]


def add_parser(sub, name: str, help_text: str) -> None:
    p = sub.add_parser(name, help=help_text, description=DESCRIPTION,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = p.add_subparsers(dest="action", metavar="action")
    a = actions.add_parser("fetch", help="fetch the RTC chain, terrain and land cover (and Sentinel-2) of a scope, "
                                         "or the external caches (jrc, s2im, gfm, optical_event)")
    a.add_argument("--scope", choices=("pilot", "dev"), default="pilot", help="pilot subset or every tile")
    a.add_argument("--layers", default=None, metavar="LIST",
                   help="comma-separated s1,terrain,s2,jrc,s2im,gfm,optical_event (default s1,terrain; s2 too when "
                        "inputs.s2.enabled)")
    a.add_argument("--datasets", nargs="+", default=None, metavar="NAME",
                   help="restrict to datasets (names separated by spaces or commas)")
    a.add_argument("--workers", type=int, default=None, help="fetch threads (default inputs.fetch.workers)")
    a.add_argument("--limit", type=int, default=None, help="at most N tiles (smoke runs)")
    a.add_argument("--tiles-from", default=None, metavar="FILE",
                   help="only the scope's tiles listed in FILE (one id per line; '#' comments)")
    a.add_argument("--confirmation-set", action="store_true",
                   help="only the confirmation tiles of the measurement seal (measure.seal, its configured unit; "
                        "the ids are never printed); needs --scope dev")
    a.add_argument("--force", action="store_true",
                   help="rebuild layers that exist and are current (stale ones are rebuilt anyway; STAC searches "
                        "stay cached)")
    a.add_argument("--refresh-stac", action="store_true",
                   help="ask the STAC API again instead of the search cache (s1, s2, jrc --source pc, optical_event)")
    j = a.add_argument_group("jrc (JRC Global Surface Water)")
    j.add_argument("--source", choices=("pc", "gcs", "local"), default=None,
                   help="pc (Planetary Computer jrc-gsw), gcs (the official tiles, downloaded whole) or local "
                        "(--local-dir); default inputs.jrc.source")
    j.add_argument("--local-dir", default=None, metavar="DIR", help="downloaded GSW tiles (<kind>/<name> or <name>)")
    j.add_argument("--kinds", default=None, metavar="LIST",
                   help="comma-separated occurrence,seasonality,recurrence,extent (default inputs.jrc.kinds)")
    j.add_argument("--list-urls", default=None, metavar="FILE",
                   help="write the GCS source tile URLs of the tiles to FILE (for wget -i) and read nothing")
    s2 = a.add_argument_group("s2im (ImpactMesh Sentinel-2 indices)")
    s2.add_argument("--remote", action="store_true",
                    help="fetch only the scope's S2L2A members of a missing tar from the Hugging Face dataset "
                         "(byte ranges)")
    s2.add_argument("--hf", default=None, metavar="URL",
                    help="Hugging Face endpoint (default HF_ENDPOINT, else https://huggingface.co; e.g. "
                         "https://hf-mirror.com)")
    g = a.add_argument_group("gfm (Copernicus Global Flood Monitoring)")
    g.add_argument("--unfreeze", default=None, metavar="REASON",
                   help="fetch although the GFM cache is frozen (the reason goes to FROZEN.log)")
    g.add_argument("--freeze", action="store_true",
                   help="after the fetch, freeze the GFM cache (FROZEN.json; needs a complete fetch of the scope)")
    g.add_argument("--partial", default=None, metavar="REASON",
                   help="with --freeze: freeze although the fetch did not cover the whole scope (reason to "
                        "FROZEN.log)")
    g.add_argument("--download", action="store_true",
                   help="download each whole GFM file into raw/ (resumable) instead of reading COG windows over "
                        "HTTP, when range reads fail through the proxy (default inputs.gfm.download)")
    s = actions.add_parser("status", help="layers present, archive depths, finished groups, last failures")
    s.add_argument("--scope", choices=("pilot", "dev"), default="pilot", help="pilot subset or every tile")
    r = actions.add_parser("register", help="move the unified and placebo layers onto the native SAR (label-free)")
    r.add_argument("--scope", choices=("pilot", "dev"), default="pilot", help="pilot subset or every tile")
    r.add_argument("--workers", type=int, default=None, help="worker processes (default inputs.fetch.workers)")
    r.add_argument("--limit", type=int, default=None, help="at most N tiles (smoke runs)")
    r.add_argument("--tiles-from", default=None, metavar="FILE",
                   help="only the scope's tiles listed in FILE (one id per line; '#' comments)")
    r.add_argument("--confirmation-set", action="store_true",
                   help="only the confirmation tiles of the measurement seal (measure.seal, its configured unit; "
                        "the ids are never printed); needs --scope dev")
    r.add_argument("--force", action="store_true",
                   help="estimate registered tiles again (against the layer as it now is)")
    e = actions.add_parser("evidence", help="build the round-3 evidence layer (label-free)")
    e.add_argument("--scope", choices=("pilot", "dev"), default="pilot", help="pilot subset or every tile")
    e.add_argument("--workers", type=int, default=None, help="threads (default inputs.fetch.workers)")
    e.add_argument("--limit", type=int, default=None, help="at most N tiles (smoke runs)")
    e.add_argument("--tiles-from", default=None, metavar="FILE",
                   help="only the scope's tiles listed in FILE (one id per line; '#' comments)")
    e.add_argument("--confirmation-set", action="store_true",
                   help="only the confirmation tiles of the measurement seal (measure.seal, its configured unit; "
                        "the ids are never printed); needs --scope dev")
    e.add_argument("--force", action="store_true", help="rebuild layers that exist")
    p.set_defaults(func=run, _inputs_parser=p)


def _tile_list(args, log, ctx=None) -> list[str] | None:
    """The tile ids of --tiles-from or --confirmation-set (None without either); counts only on the console."""
    path = getattr(args, "tiles_from", None)
    if getattr(args, "confirmation_set", False):
        from ..config import ConfigError
        from ..measure.scope import confirmation_tiles, seal_settings
        if path:
            raise ConfigError("--confirmation-set selects its own tiles; give it without --tiles-from")
        if getattr(args, "scope", None) != "dev":
            raise ConfigError("--confirmation-set needs --scope dev (the confirmation tiles are DEV tiles outside "
                              "the pilot)")
        settings = seal_settings(ctx.cfg)
        tiles = confirmation_tiles(ctx, settings["unit"])
        log.info(f"--confirmation-set: {len(tiles)} confirmation tile(s) of measure.seal (unit {settings['unit']}; "
                 "ids not shown)")
        return tiles
    if not path:
        return None
    from .batch import read_tile_list
    tiles = read_tile_list(path)
    log.info(f"--tiles-from {path}: {len(tiles)} tile id(s); tiles outside the scope or its roles are ignored")
    return tiles


LAYER_OPTIONS = {"jrc": ("source", "local_dir", "kinds", "list_urls"), "s2im": ("remote", "hf"),
                 "gfm": ("unfreeze", "freeze", "partial", "download")}


def check_options(args, layers) -> None:
    """Refuse options of a layer that is not fetched (and --partial without --freeze, optical_event without a tile
    list)."""
    from ..config import ConfigError
    for layer, names in LAYER_OPTIONS.items():
        given = ["--" + n.replace("_", "-") for n in names if getattr(args, n, None)]
        if given and layer not in layers:
            raise ConfigError(f"{', '.join(given)}: options of --layers {layer}, which is not fetched")
    if getattr(args, "partial", None) and not getattr(args, "freeze", False):
        raise ConfigError("--partial REASON goes with --freeze")
    if getattr(args, "list_urls", None) and len(layers) > 1:
        raise ConfigError("--list-urls only writes the JRC source list: use it with --layers jrc alone")
    if "optical_event" in layers and not getattr(args, "tiles_from", None):
        raise ConfigError("--layers optical_event needs --tiles-from FILE (a short list of example tiles)")


def external_status(ctx, scope: str, log) -> None:
    """The external caches of the scope's DEV tiles (jrc, s2im, gfm, optical_event) per dataset, the GFM freeze and
    the remote S2L2A members; status only, a failure is logged."""
    from ..console import log_table
    try:
        from .gfm import coverage, gfm_root, tile_file
        from .jrc import explore_root, jrc_status, label_free_store, select_tiles
        from .optical_event import optical_status
        from .s2im import MEMBERS_DIR, members_status, s2im_status
        cache_root = ctx.local.cache_root
        store = label_free_store(ctx)
        tiles, _ = select_tiles(ctx, scope, store=store, require=())
        by_dataset: dict[str, list[str]] = {}
        for tile in tiles:
            by_dataset.setdefault(tile.split("/", 1)[0], []).append(tile)
        root = gfm_root(cache_root)
        rows = [{"dataset": d, "DEV tiles": len(ts), "jrc": jrc_status(cache_root, ts),
                 "s2im": s2im_status(cache_root, ts) if d == "impactmesh" else "-",
                 "gfm": sum(tile_file(root, t).is_file() for t in ts),
                 "optical_event": optical_status(cache_root, ts)} for d, ts in sorted(by_dataset.items())]
        if rows:
            log_table(f"external caches (DEV tiles of scope {scope})", rows, logger=log)
        cov = coverage(ctx, scope, store=store)
        log.info(f"gfm: {cov['with_gfm']} / {cov['tiles']} tile(s) with a unified layer, DON {cov['don_with_gfm']} / "
                 f"{cov['don_tiles']}; complete fetch of scope {scope}: {cov['complete']}; frozen: {cov['frozen']}"
                 + (f" (sha256 {cov['frozen_sha256'][:16]})" if cov.get("frozen_sha256") else "") + f" ({root})")
        n, size = members_status(cache_root)
        if n:
            log.info(f"s2im: {n} remote S2L2A member(s) downloaded ({size:.2f} GB) in "
                     f"{explore_root(cache_root) / MEMBERS_DIR}")
    except Exception as exc:  # noqa: BLE001 - status only
        log.warning(f"external caches: status unavailable ({type(exc).__name__}: {exc})")


def run(args) -> int:
    action = getattr(args, "action", None)
    if not action:
        parser = getattr(args, "_inputs_parser", None)
        if parser is not None:
            parser.print_help()
        return 2
    from ..config import ConfigError, get
    from ..console import get_logger, log_table
    from ..freeze import FreezeError
    from ..runtime import context
    log = get_logger("inputs")
    ctx = context(args)
    try:
        if action == "status":
            from .batch import run_status
            code = run_status(ctx, args.scope)
            external_status(ctx, args.scope, log)
            return code
        if action == "register":
            if args.workers is not None and args.workers < 1:
                raise ConfigError("--workers must be >= 1")
            from .register import run_register
            out = run_register(ctx, args.scope, workers=args.workers, force=args.force, limit=args.limit,
                               only=_tile_list(args, log, ctx))
            return 1 if out["failed"] else 0
        if action == "evidence":
            if args.workers is not None and args.workers < 1:
                raise ConfigError("--workers must be >= 1")
            from .evidence import run_evidence
            out = run_evidence(ctx, args.scope, workers=args.workers, force=args.force, limit=args.limit,
                               only=_tile_list(args, log, ctx))
            return 1 if out["failed"] else 0
        if action == "fetch":
            if args.workers is not None and args.workers < 1:
                raise ConfigError("--workers must be >= 1")
            layers = parse_layers(args.layers, bool(get(ctx.cfg, "inputs.s2.enabled", False)))
            check_options(args, layers)
            datasets = _split(args.datasets) or None
            common = {"datasets": datasets, "workers": args.workers, "force": args.force, "limit": args.limit,
                      "only": _tile_list(args, log, ctx)}
            results = {}
            for layer in layers:
                if layer == "s1":
                    from .s1rtc import run_s1
                    results[layer] = run_s1(ctx, args.scope, refresh_stac=args.refresh_stac, **common)
                elif layer == "terrain":
                    from .terrain import run_terrain
                    results[layer] = run_terrain(ctx, args.scope, **common)
                elif layer == "s2":
                    from .s2 import run_s2
                    results[layer] = run_s2(ctx, args.scope, refresh_stac=args.refresh_stac, **common)
                elif layer == "jrc":
                    from .jrc import run_jrc
                    results[layer] = run_jrc(ctx, args.scope, source=args.source, kinds=args.kinds,
                                             local_dir=args.local_dir, list_urls_to=args.list_urls,
                                             refresh_stac=args.refresh_stac, **common)
                elif layer == "s2im":
                    from .s2im import run_s2im
                    results[layer] = run_s2im(ctx, args.scope, remote=args.remote, hf=args.hf, **common)
                elif layer == "gfm":
                    from .gfm import run_gfm
                    results[layer] = run_gfm(ctx, args.scope, unfreeze=args.unfreeze, freeze_after=args.freeze,
                                             partial=args.partial, download_whole=True if args.download else None,
                                             **common)
                elif layer == "optical_event":
                    from .jrc import select_tiles
                    from .optical_event import fetch_optical
                    tiles, left = select_tiles(ctx, args.scope, datasets=datasets, limit=args.limit,
                                               only=common["only"], require=())
                    if left:
                        log.info(f"optical_event: {len(tiles)} DEV tile(s) of scope {args.scope} in the list; "
                                 f"left out {dict(left)}")
                    results[layer] = fetch_optical(ctx, tiles, force=args.force, workers=args.workers, log=log,
                                                   refresh=args.refresh_stac)
            log_table("inputs fetch", [{"layer": k, "tiles": v.get("tiles"), "ok": v.get("ok"),
                                        "skipped": v.get("skipped"), "failed": v.get("failed")}
                                       for k, v in results.items()], logger=log)
            if any(layer not in EXTERNAL for layer in results):
                log.info(f"summaries in {ctx.corpus_root / 'build'}/inputs_<layer>_summary.json")
            if any(v.get("refused") for v in results.values()):
                return 2
            return 1 if any(v.get("failed") for v in results.values()) else 0
    except FreezeError as exc:
        log.error(str(exc))
        return 2
    raise ConfigError(f"unknown inputs action {action!r}")
