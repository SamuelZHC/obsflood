"""Command-line options shared by the chip-set commands and every pilot round (standard library only: the parser
must stay light)."""
from __future__ import annotations

PROFILES = ("quick", "full")


def add_options(p, *, force: bool = True) -> None:
    """The options every run command shares."""
    p.add_argument("--profile", choices=PROFILES, default=None,
                   help="quick (default: the config's <round>.profile) or full")
    p.add_argument("--synthetic", action="store_true", help="run on the synthetic world (offline)")
    p.add_argument("--runs-root", default=None, help="outputs root (default: paths.obsflood.runs_root)")
    if force:
        p.add_argument("--force", action="store_true", help="recompute even when a finished result exists")
