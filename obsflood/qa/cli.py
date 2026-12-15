"""'qa' command: run (stdlib-only imports)."""
from __future__ import annotations

import argparse

DESCRIPTION = """Corpus quality checks after 'inputs fetch' and 'labels derive':
  run   per tile: native/unified co-registration (phase correlation), valid fractions, archive depth, duplicate
        inputs, label class shares (DEV tiles, through the label guard), d' summaries; the reader cross-check against
        an old TRACE-Flood prepared tree (post SAR key 'S' only; only when paths.obsflood.old_prepared_root names
        one, otherwise skipped with a note); the G0 gate
        -> qa/qa_tiles.csv, qa/qa_summary.json, qa/g0.json, qa/reader_check.csv, qa/dprime_hist.csv
  coreg read-only look behind the co-registration check (after 'qa run'): signed shifts per dataset, by days to the
        RTC pass and by pass direction; on a sample, the same comparison in VH and the unified post against its own
        pre pass -> qa/coreg_diagnosis.csv (reads no label, writes no layer)
Exit code ('run'): 0 when G0 passes and no tile failed, 1 otherwise."""


def add_parser(sub, name: str, help_text: str) -> None:
    p = sub.add_parser(name, help=help_text, description=DESCRIPTION,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = p.add_subparsers(dest="action", metavar="action")
    a = actions.add_parser("run", help="every check and the G0 gate")
    a.add_argument("--scope", choices=("pilot", "dev"), default="pilot", help="pilot subset or every tile")
    a.add_argument("--roles", default="DEV,COMPARE,XSENSOR", help="roles checked (T1/QUARANTINE are refused)")
    a.add_argument("--no-reader-check", dest="reader", action="store_false",
                   help="skip the comparison with the old prepared trees")
    a.add_argument("--limit", type=int, default=None, help="at most N tiles (smoke runs)")
    a = actions.add_parser("coreg", help="read-only diagnosis of the co-registration check (after 'qa run')")
    a.add_argument("--scope", choices=("pilot", "dev"), default="pilot", help="pilot subset or every tile")
    a.add_argument("--sample", type=int, default=40, help="tiles per dataset for the control measurements")
    p.set_defaults(func=run, _qa_parser=p)


def run(args) -> int:
    action = getattr(args, "action", None)
    if not action:
        parser = getattr(args, "_qa_parser", None)
        if parser is not None:
            parser.print_help()
        return 2
    from ..config import ConfigError
    from ..console import get_logger
    from ..freeze import FreezeError
    from ..runtime import context
    from ..store import SealedAccessError
    log = get_logger("qa")
    if action == "coreg":
        from .coreg import run_coreg_report
        if args.sample < 0:
            raise ConfigError("--sample must be >= 0")
        try:
            run_coreg_report(context(args), args.scope, sample=args.sample)
        except FreezeError as exc:
            log.error(str(exc))
            return 2
        return 0
    if action != "run":
        raise ConfigError(f"unknown qa action {action!r}")
    if args.limit is not None and args.limit <= 0:
        raise ConfigError("--limit must be positive")
    roles = tuple(r.strip().upper() for r in str(args.roles).replace(" ", ",").split(",") if r.strip())
    ctx = context(args)
    try:
        from .checks import run_qa
        out = run_qa(ctx, args.scope, roles=roles, reader=args.reader, limit=args.limit)
    except FreezeError as exc:
        log.error(str(exc))
        return 2
    except SealedAccessError as exc:
        log.error(f"refused: {exc}")
        return 3
    return 0 if out["g0"]["pass"] and not out["failed"] else 1
