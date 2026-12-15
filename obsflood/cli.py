"""The paper workflow and its data-preparation commands, with lazy computation imports.

The historical r12 spelling aliases paper. Stored-record verification never builds a
run context, imports a training backend, or opens a protected-label session.
"""
from __future__ import annotations

import argparse
import importlib
import sys
import traceback

PREPARE_COMMANDS = {
    "paths": ("obsflood.runtime", "check machine paths, environment, GPU and the freeze"),
    "corpus": ("obsflood.corpus.cli", "ingest metadata, clusters and roles, freeze, build tiles"),
    "inputs": ("obsflood.inputs.cli", "Sentinel-1 RTC chain, terrain and HAND, WorldCover, Sentinel-2"),
    "qa": ("obsflood.qa.cli", "corpus quality checks"),
    "synth": ("obsflood.synth", "write a small synthetic corpus (tests and smoke runs)"),
    "chips": ("obsflood.chips.cli", "chip sets from the corpus, the official benchmarks and the independent 3 m "
                                    "references"),
}


class _MergeSubparsers(argparse._SubParsersAction):
    """argparse parses a sub-command into a fresh namespace and copies it over the parent's, so a --set after the
    sub-command would replace the --set values given before it; this action extends them instead."""

    def __call__(self, parser, namespace, values, option_string=None):
        before = getattr(namespace, "overrides", None)
        super().__call__(parser, namespace, values, option_string)
        after = getattr(namespace, "overrides", None)
        if before and after is not before:
            namespace.overrides = list(before) + list(after or [])


class _Parser(argparse.ArgumentParser):
    """An ArgumentParser whose sub-command parsers (at every level) merge --set (_MergeSubparsers)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register("action", "parsers", _MergeSubparsers)


def _common(parser: argparse.ArgumentParser, *, top: bool) -> None:
    """The global options; sub-commands accept them too (their defaults never override a value given earlier)."""
    default = (lambda value: value) if top else (lambda value: argparse.SUPPRESS)
    names = {s for a in parser._actions for s in a.option_strings}
    if "--config" in names:
        return
    parser.add_argument("--local-paths", default=default(None), help="machine paths (default configs/local_paths.yaml)")
    parser.add_argument("--config", default=default("configs/core.yaml"),
                        help="study config (default configs/core.yaml)")
    parser.add_argument("--set", dest="overrides", action="append", default=default([]), metavar="KEY=VALUE",
                        help="override a config value (repeatable), e.g. --set learn.recipe.batch_size=8")
    parser.add_argument("--log-file", default=default(None), help="also write the console log to this file")


def _spread(parser: argparse.ArgumentParser) -> None:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                _common(child, top=False)
                _spread(child)


def _unavailable(sub, name: str, help_text: str, exc: BaseException) -> None:
    """A command whose module cannot be imported: listed, and running it reports why (exit 1)."""
    reason = f"{type(exc).__name__}: {exc}"
    p = sub.add_parser(name, help=f"{help_text} (unavailable: {reason})"[:200], add_help=True)

    def run(args) -> int:
        from .console import get_logger
        get_logger().error(f"command '{name}' is unavailable: importing {PREPARE_COMMANDS[name][0]} failed ({reason}); "
                           "check the environment ('python -m obsflood prepare paths')")
        return 1
    p.set_defaults(func=run)


def build_parser() -> argparse.ArgumentParser:
    from . import __version__
    parser = _Parser(prog="obsflood", description="ObsFlood: prediction intervals for reference-product hazard area "
                                                   "mapped from Sentinel-1")
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    _common(parser, top=True)
    sub = parser.add_subparsers(dest="command", metavar="command")
    from .r12.cli import add_parser
    add_parser(sub, "paper", "run, report and audit the paper's experiments", aliases=("r12",))
    prepare = sub.add_parser("prepare", help="build the corpus and input chip sets")
    prep = prepare.add_subparsers(dest="prepare_command", required=True)
    for name, (module, help_text) in PREPARE_COMMANDS.items():
        try:
            mod = importlib.import_module(module)
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.startswith("obsflood"):       # a package not installed in this checkout
                continue
            _unavailable(prep, name, help_text, exc)
            continue
        except (ImportError, OSError) as exc:                     # e.g. a CUDA library mismatch
            _unavailable(prep, name, help_text, exc)
            continue
        mod.add_parser(prep, name, help_text)
    _spread(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    if getattr(args, "lightweight", False):
        try:
            return int(args.func(args) or 0)
        except (OSError, ValueError) as exc:
            print(f"{args.command}: {exc}", file=sys.stderr)
            return 1
    from .config import ConfigError
    from .console import flush_repeats, get_logger, setup
    from .native import EnvironmentFailure
    setup(args.log_file)
    log = get_logger()
    try:
        code = args.func(args)
    except KeyboardInterrupt:
        flush_repeats()
        log.error("interrupted; finished units keep their DONE markers, rerun the same command to resume")
        return 130
    except ConfigError as exc:
        flush_repeats()
        log.error(f"configuration: {exc}")
        return 2
    except EnvironmentFailure as exc:
        flush_repeats()
        log.error("".join(traceback.format_exception(exc)).rstrip()[-4000:])
        log.error(f"{args.command} stopped: {exc}")
        return 3
    except Exception as exc:  # noqa: BLE001 - the full traceback goes to the log, then a one-line reason
        flush_repeats()
        log.error("".join(traceback.format_exception(exc)).rstrip())
        log.error(f"{args.command} failed: {type(exc).__name__}: {exc}")
        return 1
    flush_repeats()
    return int(code or 0)


if __name__ == "__main__":
    sys.exit(main())
