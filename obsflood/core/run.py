"""The run context shared by the chip-set commands and every pilot round.

`Run.from_args` loads the config (`DEFAULT_CONFIG`, configs/core.yaml, unless --config names another file), applies
the profile overlay `<OVERLAY>.profiles.<profile>` and, with --synthetic, the overlays `synthetic.config` (shared)
and `<OVERLAY>.synthetic.config` (of the round), then --set, and resolves the machine paths. A round subclasses `Run`
and sets the two class attributes:

    class R9(Run):
        OVERLAY = "r9"                       # its config section: r9.profile, r9.profiles.<profile>, r9.<key>
        DEFAULT_CONFIG = "configs/r9.yaml"   # base: core.yaml

Outputs go to <runs_root>/<run.name>_<profile>[_synthetic]/pilot/<stage>/; chip sets to `chips.root` (default
<runs_root>/chips, or <runs_root>/chips_synthetic in synthetic mode), shared by both profiles (the quick profile
subsamples at training time, never at build time); the exposure ledger to <runs_root>/ledger/.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Mapping

from ..config import ConfigError, deep_merge, get, load_config, load_local_paths
from ..ledger import ledger_path

from .options import PROFILES, add_options  # noqa: F401 - re-exported

GLOBAL_DEFAULT = "configs/core.yaml"           # the --config default of the command line (obsflood/cli.py)


class MissingInput(RuntimeError):
    """A stage input that is not available: the stage is reported as skipped with this reason."""


class DataProblem(RuntimeError):
    """Data that exist but do not look as documented (wrong shape, missing variable, unreadable file). Never
    worked around: the stage stops with the reason, so that no result rests on misread data."""


def config_digest(cfg: Mapping) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def set_stamp(chipset) -> str:
    """The identity of a built chip set: a digest of its set.json, which records the build time. A rebuilt set gets a
    new stamp even when its chip ids are unchanged; a copied set keeps it."""
    return f"{chipset.name}:{hashlib.sha256((chipset.path / 'set.json').read_bytes()).hexdigest()[:16]}"


def file_stamp(path: Path) -> str:
    """Size and modification time of a file (a retrained model.pt gets a new stamp)."""
    st = Path(path).stat()
    return f"{st.st_size}:{st.st_mtime_ns}"


def reference_rows(r: "Run", chipset) -> list[dict]:
    """Labelled chips of a reference set: only those flagged independent of the corpus events, unless the setting
    `references_independent_only` is false."""
    only = bool(r.setting("references_independent_only", True))
    return chipset.select(labelled=True, independent=True if only else None)


@dataclass
class Run:
    cfg: dict
    runs_root: Path
    profile: str = "quick"
    synthetic: bool = False
    local: Any = None
    extra: dict = field(default_factory=dict)

    # the config section holding `profile`, `profiles.<profile>`, `synthetic.config` and the round's own settings
    OVERLAY = "core"
    DEFAULT_CONFIG = "configs/core.yaml"

    @classmethod
    def config_path(cls, args) -> str:
        """--config, except the global default of the command line (configs/core.yaml): `DEFAULT_CONFIG`."""
        path = getattr(args, "config", None)
        if not path or str(path) == GLOBAL_DEFAULT:
            return cls.DEFAULT_CONFIG
        return str(path)

    @classmethod
    def from_args(cls, args, *, profile: str | None = None, synthetic: bool | None = None) -> "Run":
        cfg = load_config(cls.config_path(args), getattr(args, "overrides", []) or [])
        profile = profile or getattr(args, "profile", None) or get(cfg, f"{cls.OVERLAY}.profile", "quick")
        synthetic = bool(getattr(args, "synthetic", False) if synthetic is None else synthetic)
        return cls.build(cfg, profile=profile, synthetic=synthetic, local_path=getattr(args, "local_paths", None),
                         runs_root=getattr(args, "runs_root", None), overrides=getattr(args, "overrides", []) or [])

    @classmethod
    def build(cls, cfg: Mapping, *, profile: str = "quick", synthetic: bool = False, local_path=None,
              runs_root=None, overrides=()) -> "Run":
        if profile not in PROFILES:
            raise ConfigError(f"profile {profile!r} unknown (known {PROFILES})")
        cfg = dict(cfg)
        overlay = get(cfg, f"{cls.OVERLAY}.profiles.{profile}", None) or {}
        cfg = deep_merge(cfg, overlay)
        if synthetic:
            cfg = deep_merge(cfg, get(cfg, "synthetic.config", None) or {})
            cfg = deep_merge(cfg, get(cfg, f"{cls.OVERLAY}.synthetic.config", None) or {})
        if overrides:                                     # --set wins over the overlays
            from ..config import apply_overrides
            cfg = apply_overrides(cfg, overrides)
        local = None
        try:
            local = load_local_paths(local_path)
        except ConfigError as exc:
            if not synthetic:
                raise
            # synthetic runs need no machine paths: a missing or broken file is reported and ignored
            from ..console import get_logger
            get_logger("run").warning(f"synthetic mode without machine paths ({exc})")
        if runs_root:
            root = Path(runs_root)
        elif local is not None:
            root = Path(local.runs_root)
        else:
            raise ConfigError("synthetic mode without configs/local_paths.yaml needs --runs-root DIR")
        return cls(cfg=cfg, runs_root=root, profile=profile, synthetic=synthetic, local=local)

    # -------------------------------------------------------------- settings
    def setting(self, key: str, default=None):
        """A value of the round's section (`<OVERLAY>.<key>`); when the round does not set it, the shared top-level
        `<key>` of configs/core.yaml (sets, folds, scoring, audit, synthetic.world, ...); else `default`."""
        value = get(self.cfg, f"{self.OVERLAY}.{key}", None)
        if value is None:
            value = get(self.cfg, key, None)
        return default if value is None else value

    def reference_rows(self, chipset) -> list[dict]:
        return reference_rows(self, chipset)

    def recipe(self, *changes: Mapping | None) -> dict:
        """The training recipe: `learn.recipe` with the given mappings laid over it in order (for
        learn.train.Recipe.from_mapping)."""
        out = dict(get(self.cfg, "learn.recipe", {}) or {})
        for change in changes:
            out.update(dict(change or {}))
        return out

    # -------------------------------------------------------------- paths
    @property
    def name(self) -> str:
        """<run.name>_<profile>[_synthetic]: the two profiles never share stage results."""
        base = f"{get(self.cfg, 'run.name', self.OVERLAY)}_{self.profile}"
        return f"{base}_synthetic" if self.synthetic else base

    @property
    def out(self) -> Path:
        return self.runs_root / self.name / "pilot"

    def stage_dir(self, stage: str) -> Path:
        return self.out / stage

    @property
    def chips_root(self) -> Path:
        """chips.root of the config, else paths.obsflood.chips_root of the machine paths, else <runs_root>/chips
        (synthetic runs: always <runs_root>/chips_synthetic)."""
        if self.synthetic:
            return self.runs_root / "chips_synthetic"
        configured = get(self.cfg, "chips.root", "") or ""
        if configured:
            return Path(configured)
        machine = (getattr(self.local, "extra", None) or {}).get("chips_root") if self.local is not None else None
        if machine:
            from ..config import resolve
            return resolve(machine)
        return self.runs_root / "chips"

    @property
    def ledger(self) -> Path:
        """The exposure ledger; synthetic runs keep their own, so they never add records to the real one."""
        if self.synthetic:
            return self.runs_root / "ledger_synthetic" / ledger_path(self.runs_root).name
        return ledger_path(self.runs_root)

    @property
    def indicative(self) -> bool:
        return self.profile == "quick" or self.synthetic

    @cached_property
    def digest(self) -> str:
        return config_digest(self.cfg)

    @cached_property
    def device(self):
        from ..learn.train import device_of
        return device_of(str(get(self.cfg, "learn.device", "auto")))

    # -------------------------------------------------------------- chip sets
    def chipset(self, name: str):
        """The complete chip set `name`, or None."""
        from ..chips.format import ChipSet
        from ..io import is_done
        path = self.chips_root / str(name)
        return ChipSet(path) if is_done(path) else None

    def require_set(self, name: str):
        cs = self.chipset(name)
        if cs is None:
            raise MissingInput(f"chip set {name!r} not built under {self.chips_root} (python -m obsflood prepare chips ...)")
        return cs

    @cached_property
    def corpus(self):
        """(store, freeze) of the corpus, or None when no frozen corpus is available."""
        if self.local is None:
            return None
        try:
            from ..runtime import Context
            ctx = Context(cfg=self.cfg)
            ctx.__dict__["local"] = self.local
            freeze = ctx.freeze
            return ctx.store, freeze
        except Exception as exc:  # noqa: BLE001 - no corpus / no freeze: corpus chips are skipped with the reason
            self.extra["corpus_error"] = f"{type(exc).__name__}: {exc}"[:400]
            return None
