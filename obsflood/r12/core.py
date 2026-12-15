"""The run context of round 12: configs/r12.yaml (base configs/core.yaml), the section `r12`, the run name
`r12_<profile>[_synthetic]`, the hazards and their variants, and the small helpers the stages share (verdict
vocabulary, seeded generators, the protected-data opt-ins).

The round is the pilot of the main study (docs/dev/R12_SPEC.md): prediction intervals for the mapped hazard area of
an unseen event. A *scope* is one set of fold models with its calibration. The two primary scopes (floods and burned
area, training seed 0) carry every analysis of the round; the other scopes are *variants* of them and exist to test
the intervals:

    seed      the same folds and recipe trained with another seed (stability, gate M4; the members of a deep ensemble)
    arch      the same folds with a second architecture (does the conclusion depend on the network)
    source    floods with one fold per label source: every model, cut, temperature and calibration score of a tested
              event comes from the other label sources
    time      floods with folds that are consecutive blocks of time: for the last block everything is earlier
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from ..config import get, resolve
from ..core.run import DataProblem, MissingInput, Run  # noqa: F401 - re-exported for the stages

IGNORE = 255


class R12(Run):
    OVERLAY = "r12"
    DEFAULT_CONFIG = "configs/r12.yaml"

    # stage -> module holding its DEFAULTS and its QUICK / SYNTHETIC overrides
    STAGE_MODULES = {"hazards": "hazards", "calib": "calib", "scale": "scale", "headroom": "headroom", "naive": "naive",
                     "conformal": "conformal", "mixed": "mixed", "labels": "labels", "sealed": "sealed",
                     "tables": "tables", "intervals": "intervals", "budget": "budget",
                     "assisted": "assisted", "extent": "extent", "levels": "levels", "explain": "explain",
                     "design": "design", "physics": "physics", "preflight": "preflight", "confirm": "confirm",
                     "noise": "noise", "dropout": "dropout", "posthoc": "posthoc", "wilson": "wilson",
                     "figures": "figures"}

    @classmethod
    def build(cls, cfg: Mapping, **kw) -> "R12":
        """The run context; the quick and synthetic overrides each stage module declares (QUICK, SYNTHETIC) are laid
        under `r12.<stage>`, below whatever the config file or --set gives for the same key."""
        import importlib
        r = super().build(cfg, **kw)
        section = dict(r.cfg.get("r12") or {})
        for stage, module in cls.STAGE_MODULES.items():
            mod = importlib.import_module(f"{__package__}.{module}")
            layer: dict = {}
            if r.profile == "quick":
                layer.update(getattr(mod, "QUICK", {}) or {})
            if r.synthetic:
                layer.update(getattr(mod, "SYNTHETIC", {}) or {})
            if layer or stage in section:
                section[stage] = {**layer, **dict(section.get(stage) or {})}
        r.cfg["r12"] = section
        return r

    def stage_settings(self, stage: str, defaults: Mapping) -> dict:
        """DEFAULTS of a stage module with `r12.<stage>` laid over them; an unknown key is an error."""
        # only the round's own section: a stage may share its name with a top-level section of the shared
        # configuration (`labels`, for one), which `setting` would fall back to
        s = {**dict(defaults), **dict(get(self.cfg, f"{self.OVERLAY}.{stage}", None) or {})}
        unknown = sorted(set(s) - set(defaults))
        if unknown:
            raise ValueError(f"r12.{stage}: unknown settings {unknown} (known {sorted(defaults)})")
        return s

    def path(self, key: str) -> Path | None:
        """A machine path of configs/local_paths.yaml (`paths.obsflood.<key>`), or None when it is not set."""
        extra = getattr(self.local, "extra", None) or {}
        value = extra.get(key)
        return resolve(value) if value else None

    # -------------------------------------------------------------- the fixed parameters of the contract
    @property
    def seed(self) -> int:
        return int(self.setting("seed", 0))

    @property
    def n_boot(self) -> int:
        return int(self.setting("bootstrap", 2000))

    @property
    def min_events(self) -> int:
        return int(self.setting("min_events", 60))

    @property
    def pixel_m(self) -> float:
        return float(self.setting("pixel_m", 10.0))

    @property
    def boot(self) -> dict:
        return {"n_boot": self.n_boot, "seed": self.seed}

    def allowed(self, what: str) -> bool:
        """True when the protected data `what` ('official_test', 'sealed') may be read: `r12.open.<what>`. Every read
        of protected data is written to the ledger by the stage that reads it. The pilot never sets 'sealed'."""
        return bool(get(self.cfg, f"r12.open.{what}", False))

    # -------------------------------------------------------------- verdicts
    def verdict(self, passed: bool | None, n_events: int | None = None) -> str:
        """pass / fail / undetermined (None, or fewer events than `min_events`), prefixed `indicative_` on the quick
        profile and on synthetic runs."""
        if passed is None or (n_events is not None and n_events < self.min_events and not self.synthetic):
            word = "undetermined"
        else:
            word = "pass" if passed else "fail"
        return f"indicative_{word}" if self.indicative else word

    def reported(self) -> str:
        return "indicative_reported" if self.indicative else "reported"

    def scopes(self) -> list["Scope"]:
        """The primary scopes of the round (training seed 0), floods first."""
        return [flood_scope(self), fire_scope(self)]

    def variant_settings(self) -> dict:
        """`r12.variants` over VARIANT_DEFAULTS; an unknown key is an error."""
        s = {**VARIANT_DEFAULTS, **dict(get(self.cfg, "r12.variants", None) or {})}
        unknown = sorted(set(s) - set(VARIANT_DEFAULTS))
        if unknown:
            raise ValueError(f"r12.variants: unknown settings {unknown} (known {sorted(VARIANT_DEFAULTS)})")
        return s

    def variants(self) -> list["Scope"]:
        """Every scope the configuration enables, the primary ones first (`variant_scope` for one of them)."""
        out = []
        for hazard, suffix in VARIANTS:
            sc, why = variant_scope(self, hazard, suffix)
            if sc is not None:
                out.append(sc)
        return out


@dataclass(frozen=True)
class Scope:
    """One hazard of the round: its corpus chip set, reference sets, folds and the stage folders holding its groups,
    base models and calibration."""
    name: str = "flood"
    label: str = "floods"
    corpus: str = "corpus_dev"
    references: tuple = ()
    k: int = 5
    groups: str = "groups"
    base: str = "base"
    calib: str = "calib"
    recipe: tuple = ()                 # (key, value) pairs laid over learn.recipe
    hazard: str = "flood"              # the hazard the scope belongs to (the name of its primary scope)
    variant: str = "main"              # main, seed, arch, source or time
    seed: int = 0                      # added to r12.seed for the training seed of the fold models
    arch: str = ""                     # architecture of the fold models ("" : r12.base.arch)
    protocol: str = "groups"           # how folds are made: groups (linked groups), source, time


def flood_scope(r: "R12") -> Scope:
    names = dict(r.setting("sets", {}) or {})
    return Scope("flood", "floods", str(names.get("corpus", "corpus_dev")),
                 tuple(str(n) for n in names.get("references") or []), int((r.setting("folds", {}) or {}).get("k", 5)))


def fire_scope(r: "R12") -> Scope:
    """Burned area: the chip set built by the stage hazards; its base models live in `fbase`, its calibration in
    `fcalib`."""
    h = dict(r.setting("hazards", {}) or {})
    return Scope("fire", "burned area", str(h.get("set", "fire_s1")), (), int(h.get("folds", 3)), "hazards", "fbase",
                 "fcalib", tuple(sorted(dict(h.get("recipe", {}) or {}).items())), hazard="fire")


# The scopes of the round as (hazard, stage suffix): the stage names are fixed here because the stage table is built
# before any configuration is read; which of them run is decided by `r12.variants`.
VARIANTS = (("flood", ""), ("fire", ""), ("flood", "_s1"), ("fire", "_s1"), ("flood", "_s2"), ("fire", "_s2"),
            ("flood", "_arch"), ("fire", "_arch"), ("flood", "_source"), ("flood", "_time"))
VARIANT_DEFAULTS = {"seeds": 3,               # training seeds per hazard (1 to 3; seed 0 is the primary scope)
                    "arch": "vit",            # second architecture ("" : none)
                    "source": True,           # floods with one fold per label source
                    "time": True,             # floods with folds that are blocks of time
                    "source_max_folds": 5,    # label sources with their own fold (the largest; the rest share one)
                    "source_min_events": 8,   # a label source with fewer events joins the shared fold
                    "time_folds": 4,
                    "synthetic_tags": False}  # synthetic worlds carry no date and one label source: derive both from
#                                               the event number, so that the source and time scopes run on them
LABELS = {"flood": "floods", "fire": "burned area"}


def stage_names(hazard: str, suffix: str) -> tuple[str, str]:
    """(base stage, calibration stage) of a scope."""
    head = "" if hazard == "flood" else "f"
    return f"{head}base{suffix}", f"{head}calib{suffix}"


def variant_scope(r: "R12", hazard: str, suffix: str) -> tuple[Scope | None, str]:
    """(scope, '') of a variant, or (None, why it is not part of this run)."""
    from dataclasses import replace
    primary = flood_scope(r) if hazard == "flood" else fire_scope(r)
    if not suffix:
        return primary, ""
    v = r.variant_settings()
    base, calib = stage_names(hazard, suffix)
    name = f"{hazard}{suffix}"
    if suffix in ("_s1", "_s2"):
        n = int(suffix[2:])
        if n >= int(v["seeds"]):
            return None, f"r12.variants.seeds is {v['seeds']}: seed {n} is not trained"
        return replace(primary, name=name, label=f"{LABELS[hazard]}, seed {n}", base=base, calib=calib,
                       references=(), variant="seed", seed=n), ""
    if suffix == "_arch":
        if not str(v["arch"] or ""):
            return None, "r12.variants.arch is empty: no second architecture"
        return replace(primary, name=name, label=f"{LABELS[hazard]}, {v['arch']}", base=base, calib=calib,
                       references=(), variant="arch", arch=str(v["arch"])), ""
    kind = suffix[1:]
    if not bool(v[kind]):
        return None, f"r12.variants.{kind} is off"
    k = int(v["source_max_folds"]) + 1 if kind == "source" else int(v["time_folds"])
    return replace(primary, name=name, label=f"{LABELS[hazard]}, folds by {kind}", base=base, calib=calib,
                   references=(), variant=kind, protocol=kind, k=k), ""


def passed(result: Mapping | None) -> bool | None:
    """True / False for a pass / fail verdict (indicative or not), None for anything else."""
    word = str((result or {}).get("verdict", "")).removeprefix("indicative_")
    return True if word == "pass" else False if word == "fail" else None


def rng_for(seed: int, *parts) -> np.random.Generator:
    """A generator that depends only on the seed and the given parts (event, draw, budget, ...)."""
    text = "|".join([str(int(seed))] + [str(p) for p in parts])
    return np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little"))


def hashed_subset(items: Iterable[str], n: int, seed: int = 0) -> list[str]:
    """The `n` items with the smallest seeded hash (all of them when n <= 0 or there are fewer), sorted by name."""
    items = sorted(set(str(i) for i in items))
    if n <= 0 or len(items) <= n:
        return items
    key = lambda i: hashlib.sha256(f"{seed}|{i}".encode()).hexdigest()
    return sorted(sorted(items, key=key)[:n])


def fmt_ci(c: Mapping, digits: int = 2) -> str:
    """'mean [lo, hi]' of a contrast dictionary."""
    f = lambda x: "nan" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"
    return f"{f(c.get('estimate'))} [{f(c.get('lo'))}, {f(c.get('hi'))}]"


def est(c: Mapping | None) -> dict:
    """{'estimate', 'lo', 'hi'} of a contrast dictionary, for the figure helpers."""
    c = c or {}
    return {"estimate": c.get("estimate", float("nan")), "lo": c.get("lo", float("nan")), "hi": c.get("hi", float("nan"))}
