"""Public paper commands; the r12 alias preserves historical command lines and result keys."""
from __future__ import annotations


def add_parser(sub, name: str = "paper", help_text: str = "", *, aliases=()) -> None:
    p = sub.add_parser(name, help=help_text, aliases=list(aliases))
    s = p.add_subparsers(dest="r12_command", required=True)
    from ..core.options import add_options
    run = s.add_parser("run", help="run the stages in order (finished stages are reused)")
    add_options(run, force=False)
    run.add_argument("--only", nargs="+", default=None, metavar="STAGE", help="run these stages (and what they need)")
    run.add_argument("--force", nargs="+", default=[], metavar="STAGE", help="recompute these stages ('all': every one)")
    run.add_argument("--budget-hours", type=float, default=0.0, help="stop starting new stages after this many hours")
    run.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    run.set_defaults(func=_run)
    rep = s.add_parser("report", help="write report.md and report.json from the finished stages")
    add_options(rep, force=False)
    rep.set_defaults(func=_report)
    reg = s.add_parser("register", help="write the registration of the confirmation read (docs/dev/R14_SPEC.md "
                                        "section 5); it opens no protected label")
    add_options(reg, force=False)
    reg.add_argument("--supersede", default="", metavar="REASON",
                     help="replace the registration of a read that did not finish, with the reason (recorded)")
    reg.set_defaults(func=_register)
    sen = s.add_parser("sens", help="sensitivity checks added after the read, development events only; reads finished "
                                    "stages, runs none, writes below <run>/pilot/sens/ (obsflood/r12/sens.py)")
    add_options(sen, force=True)
    sen.add_argument("--skip", nargs="+", default=[], metavar="PART",
                     help="parts to leave out: limit duplicates score dedup global")
    sen.set_defaults(func=_sens)
    alc = s.add_parser("alloc", help="two more checks added after the read, development events only: the allocation "
                                     "of the reference points and the probability mass of the map by reference label; "
                                     "reads finished stages, runs none, writes below <run>/pilot/alloc/ "
                                     "(obsflood/r12/alloc.py)")
    add_options(alc, force=True)
    alc.add_argument("--skip", nargs="+", default=[], metavar="PART", help="parts to leave out: allocation mass")
    alc.set_defaults(func=_alloc)
    rec = s.add_parser("record", help="export or verify an existing confirmation record; never registers or reads labels")
    action = rec.add_mutually_exclusive_group(required=True)
    action.add_argument("--outdir", metavar="DIR", help="export into a new or empty directory; never overwrite files")
    action.add_argument("--verify", metavar="DIR", help="verify an existing export, without modifying it")
    rec.add_argument("--registration-dir", metavar="DIR", help="existing r14_confirm ledger directory")
    rec.add_argument("--run-dir", metavar="DIR", help="existing run's pilot directory (also accepts its parent)")
    rec.add_argument("--runs-root", default="runs", help="runs root used to infer source paths (default: runs)")
    rec.add_argument("--profile", choices=("quick", "full"), default="full", help="profile for inferred paths (default: full)")
    rec.add_argument("--synthetic", action="store_true", help="use the historical synthetic run name for inferred paths")
    rec.add_argument("--protocol", metavar="FILE", help="existing protocol snapshot; must match the registered digest")
    rec.add_argument("--configuration", metavar="FILE", help="existing resolved-configuration snapshot; must match the registered digest")
    rec.add_argument("--hash-pipeline", action="store_true",
                     help="also hash pipeline arrays and models and check the registered aggregate; may read large files")
    rec.set_defaults(func=_record, lightweight=True)
    audit = s.add_parser("audit", help="audit stored development outputs without training or reading held-out labels")
    from ..paper_audit import add_arguments
    add_arguments(audit)
    audit.set_defaults(func=_audit, lightweight=True)


def _context(args):
    from ..console import add_log_file
    from .core import R12
    r = R12.from_args(args)
    r.out.mkdir(parents=True, exist_ok=True)
    add_log_file(r.out / "r12.log")
    return r


def _record(args) -> int:
    from . import record
    return record.main(args)


def _audit(args) -> int:
    import json
    from ..paper_audit import run_from_args
    result = run_from_args(args)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _run(args) -> int:
    from . import report
    from .stages import ENGINE
    r = _context(args)
    res = ENGINE.run(r, only=args.only, force=args.force, budget_hours=args.budget_hours, dry_run=args.dry_run,
                     report=None if args.dry_run else report.write)
    return 0 if res is not None else 1


def _register(args) -> int:
    from ..console import get_logger
    from . import confirm
    r = _context(args)
    log = get_logger("r12")
    try:
        rec = confirm.register(r, supersede=args.supersede)
    except (confirm.ConfirmError, confirm.MissingInput, confirm.DataProblem) as exc:
        log.error(f"register: refused: {exc}")
        return 1
    log.info(f"register: written {rec['path']} (sha256 {rec['sha256']})")
    log.info(f"register: commit {rec['commit'] or 'none'} on {', '.join(rec['remote_branches']) or 'no remote branch'}; "
             f"contract {rec['doc_sha256'][:12]}, configuration {rec['config_sha256'][:12]}")
    for hazard, p in rec["parts"].items():
        log.info(f"register: {hazard}: pipeline {p['pipeline_sha256'][:12]}, what is read {p['target_sha256'][:12]}, "
                 f"chip set {p['set']}")
    log.info("register: nothing protected was opened; the read is the stage confirm with --set r12.confirm.read=true")
    return 0


def _sens(args) -> int:
    # no log file of the run is opened here: the command writes inside its own folder only
    from . import sens
    from .core import R12
    return sens.main(R12.from_args(args), skip=args.skip, force=bool(args.force))


def _alloc(args) -> int:
    # as `sens`: no log file of the run is opened here, the command writes inside its own folder only
    from . import alloc
    from .core import R12
    return alloc.main(R12.from_args(args), skip=args.skip, force=bool(args.force))


def _report(args) -> int:
    from . import report
    from .stages import ENGINE
    r = _context(args)
    report.write(r, ENGINE.finished(r))
    return 0
