"""'corpus' command: ingest | split | freeze | verify | status | build | fetch-geoid (stdlib-only imports)."""
from __future__ import annotations

import argparse

DESCRIPTION = """Build the corpus in this order (labels are never read before the freeze):
  ingest       discover every dataset (metadata only) -> manifest/ingest_<dataset>.csv and manifest/manifest.csv
  split        dependency clusters, roles (DEV/T1/QUARANTINE/COMPARE/XSENSOR/EXCLUDED), folds, CAL, LODO, LORO,
               pilot scope -> manifest/split.csv, split.json, clusters.csv
  freeze       freeze manifest + split + exposure record (frozen/<id>, CURRENT); --supersede REASON to replace one
  verify       check the freeze's hashes and recompute its roles
  status       what exists: ingest files, manifest, split, freeze, built layers, last build failures
  fetch-geoid  download GEOID main-tree shards of frozen DEV activations (never held-out or sealed codes)
  build        native inputs and labels of DEV/COMPARE/XSENSOR tiles on their canonical grids"""


def _datasets(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--datasets", nargs="+", default=None, metavar="NAME",
                        help="datasets (names separated by spaces or commas; default corpus.datasets)")


def add_parser(sub, name: str, help_text: str) -> None:
    p = sub.add_parser(name, help=help_text, description=DESCRIPTION,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = p.add_subparsers(dest="action", metavar="action")

    a = actions.add_parser("ingest", help="metadata manifest of every dataset (labels never read)")
    _datasets(a)
    a.add_argument("--limit", type=int, default=None, help="at most N tiles per dataset (smoke runs; never frozen)")

    actions.add_parser("split", help="clusters, roles, folds, CAL, LODO, LORO and the pilot scope")

    a = actions.add_parser("freeze", help="freeze manifest, split and exposure record")
    a.add_argument("--supersede", default=None, metavar="REASON",
                   help="replace the current freeze (the reason goes to DECISIONS.jsonl)")

    actions.add_parser("verify", help="verify the current freeze")
    actions.add_parser("status", help="corpus progress: ingest, split, freeze, built layers")

    a = actions.add_parser("build", help="native inputs and labels on the canonical grids (resumable)")
    a.add_argument("--scope", choices=("pilot", "dev"), default="pilot", help="pilot subset or every tile")
    _datasets(a)
    a.add_argument("--workers", type=int, default=None, help="worker processes (default corpus.build.workers)")
    a.add_argument("--limit", type=int, default=None, help="at most N tiles (smoke runs)")
    a.add_argument("--tiles-from", default=None, metavar="FILE",
                   help="only these tile ids (one per line; '#' lines ignored), within --scope and its roles")
    a.add_argument("--confirmation-set", action="store_true",
                   help="only the confirmation tiles of the measurement seal (measure.seal, its configured unit; "
                        "the ids are never printed): their native layer only - their labels are never decoded "
                        "before the registered read, which decodes them in its session (RUN 1.3); needs --scope dev")
    a.add_argument("--force", action="store_true", help="rebuild tiles whose layers exist")

    a = actions.add_parser("fetch-geoid", help="download GEOID main-tree shards of frozen DEV activations")
    a.add_argument("--scope", choices=("pilot", "dev"), default="pilot",
                   help="activations with a pilot tile, or every DEV activation")
    a.add_argument("--layers", nargs="+", default=["s1grd", "validity", "label"],
                   help="GEOID layers (s1grd validity label ...)")
    a.add_argument("--splits", nargs="+", default=["train", "val", "test"], help="GEOID's own folders")
    a.add_argument("--workers", type=int, default=4, help="shards downloaded at once")
    a.add_argument("--connections", type=int, default=8, help="byte-range connections per shard (curl)")
    a.add_argument("--downloader", choices=("curl", "urllib", "hf"), default="curl")
    a.add_argument("--revision", default=None,
                   help="Hugging Face commit, tag or branch for both index and shards; default main remains unresolved. "
                        "Use a full commit hash to request immutable upstream files; existing files are not retroactively pinned")
    a.add_argument("--list", dest="list_only", action="store_true", help="show what would be downloaded and stop")
    a.add_argument("--all-shards", action="store_true", help="also shards whose member list has no allowed file")
    a.add_argument("--shard-dir", default=None, help="offline: read shard_index.json and the shards from here")
    a.add_argument("--force", action="store_true", help="re-extract shards recorded as finished")
    a.add_argument("--confirmation-set", action="store_true",
                   help="only the activations of GEOID confirmation tiles (measure.seal) that have no native layer "
                        "yet (counts only; RUN 1.3); needs --scope dev")
    p.set_defaults(func=run, _corpus_parser=p)


def confirmation_selection(ctx, scope: str, only, log) -> list[str]:
    """The tiles of 'corpus build --confirmation-set' (native layer only: the guard protects the confirmation
    candidates at all times and their labels are decoded only by the registered read): exactly the confirmation set
    of measure.seal under its configured unit (measure.scope.confirmation_tiles), counted, never named."""
    from ..config import ConfigError
    from ..measure.scope import confirmation_tiles, seal_settings
    if only is not None:
        raise ConfigError("--confirmation-set selects its own tiles; give it without --tiles-from")
    if scope != "dev":
        raise ConfigError("--confirmation-set needs --scope dev (the confirmation tiles are DEV tiles outside the "
                          "pilot)")
    settings = seal_settings(ctx.cfg)
    tiles = confirmation_tiles(ctx, settings["unit"])
    log.info(f"--confirmation-set: {len(tiles)} confirmation tile(s) of measure.seal (unit {settings['unit']}, "
             f"folds {settings['folds']}, datasets {', '.join(settings['datasets'])}; ids not shown)")
    from ..freeze import load_measure_seal
    record = load_measure_seal(ctx.corpus_root)
    expected = set(tiles)
    if record is not None and record.excluded is not None:      # its rule leaves out the tiles without input layers
        from ..measure.seal import apply_exclusion
        expected = set(apply_exclusion(ctx, tiles, record.excluded, settings["datasets"])[0])
        log.info(f"--confirmation-set: the scope record's exclusion rule ({record.excluded['rule']}) leaves out "
                 f"{len(set(tiles) - expected)} of them now (no native or unified layer; "
                 f"{record.excluded['tiles']} when the record was written)")
    if record is not None and set(record.tiles) != expected:
        new = len(expected - set(record.tiles))
        log.warning(f"--confirmation-set: the scope record lists {len(record.tiles)} tile(s) and differs from this set "
                    f"({new} tile(s) not in it): 'measure seal scope --force' replaces the record before the read; "
                    "every tile of both stays protected (native only, no label decoded), counted, never named")
    return tiles


def run(args) -> int:
    action = getattr(args, "action", None)
    if not action:
        parser = getattr(args, "_corpus_parser", None)
        if parser is not None:
            parser.print_help()
        return 2
    from ..config import ConfigError
    from ..console import get_logger
    from ..freeze import FreezeError
    from ..runtime import context
    log = get_logger("corpus")
    ctx = context(args)
    try:
        if action == "ingest":
            from .ingest import run_ingest
            out = run_ingest(ctx, args.datasets, limit=args.limit)
            return 1 if out["errors"] or out["unit_errors"] else 0
        if action == "split":
            from .split import run_split
            run_split(ctx)
            return 0
        if action == "freeze":
            from .split import run_freeze
            run_freeze(ctx, supersede=args.supersede)
            return 0
        if action == "verify":
            from .split import run_verify
            return run_verify(ctx)
        if action == "status":
            from .build import run_status
            return run_status(ctx)
        if action == "build":
            from .build import run_build
            if args.limit is not None and args.limit <= 0:
                raise ConfigError("--limit must be positive")
            only = None
            if getattr(args, "tiles_from", None):
                from ..inputs.batch import read_tile_list
                only = read_tile_list(args.tiles_from)
                log.info(f"--tiles-from {args.tiles_from}: {len(only)} tile id(s); tiles outside the scope or its "
                         "roles are ignored")
            labels = True
            if getattr(args, "confirmation_set", False):
                only = confirmation_selection(ctx, args.scope, only, log)
                labels = False                   # native only: their labels are decoded by the registered read
            out = run_build(ctx, args.scope, args.datasets, workers=args.workers, force=args.force, limit=args.limit,
                            only=only, labels=labels)
            return 1 if out["failed"] else 0
        if action == "fetch-geoid":
            from .geoid_fetch import run_fetch_geoid
            return run_fetch_geoid(ctx, args.scope, layers=args.layers, splits=args.splits, workers=args.workers,
                                   connections=args.connections, list_only=args.list_only, shard_dir=args.shard_dir,
                                   downloader=args.downloader, all_shards=args.all_shards, force=args.force,
                                   confirmation_set=getattr(args, "confirmation_set", False),
                                   revision=getattr(args, "revision", None))
    except FreezeError as exc:
        log.error(str(exc))
        return 2
    raise ConfigError(f"unknown corpus action {action!r}")
