"""The stages of round 12 and their wiring (docs/dev/R12_SPEC.md section 3).

    env, chips, groups, hazards              environment, chip sets, linked groups; the burned-area chip set
    base, calib / fbase, fcalib              the primary scopes: fold models and calibration of floods / burned area
    base_s1 ... fcalib_s2                    the same folds trained with two more seeds
    base_arch ... fcalib_arch                the same folds with the second architecture
    base_source, calib_source                floods, one fold per label source
    base_time, calib_time                    floods, folds that are blocks of time
    scale, headroom                          the scale of the error and the headroom that transfers (measurements)
    naive, conformal, mixed                  pixel-level intervals, the symmetric event-level interval, the error model
    tables                                   the event table of every scope that is ready
    intervals                                gates M1 to M5: the interval family, the baseline ladder, the stress tests
    budget                                   gate M6: the error budget behind the width of the intervals
    labels                                   what reference points buy, from none to a few hundred per event
    sealed                                   inventory of the sealed confirmation set (no label is read)
    assisted, extent, levels, explain        round 13 (docs/dev/R13_SPEC.md)
    design, physics, preflight               round 14, first part (docs/dev/R14_SPEC.md)
    confirm                                  round 14, second part: the one registered read of the unseen events;
                                             skipped unless `r12.confirm.read` is set
    noise, dropout, posthoc                  round 15 (docs/dev/R15_SPEC.md): wrong reference labels, the Monte-Carlo
                                             dropout baseline, an exploratory look at the confirmation result

A variant scope that the configuration switches off reports `skipped`; every analysis stage runs on the scopes that
are ready and says which are not. Burned area is a soft dependency of every analysis stage.
"""
from __future__ import annotations

import importlib
import platform
import shutil
from pathlib import Path

from ..console import get_logger
from ..core.engine import Engine
from ..io import write_json
from .core import MissingInput, R12, VARIANTS, fire_scope, stage_names, variant_scope

log = get_logger("r12")

SCOPE_STAGES = tuple(n for hazard, suffix in VARIANTS for n in stage_names(hazard, suffix))
PRIMARY = ("base", "calib", "fbase", "fcalib")
DATA = ("env", "chips", "groups", "hazards") + SCOPE_STAGES
ANALYSIS = ("scale", "headroom", "naive", "conformal", "mixed", "tables", "intervals", "budget", "labels", "sealed",
            "assisted", "extent", "levels", "explain",       # round 13 (docs/dev/R13_SPEC.md)
            "design", "physics", "preflight", "confirm",     # round 14 (docs/dev/R14_SPEC.md)
            "noise", "dropout", "posthoc", "wilson",         # round 15 (docs/dev/R15_SPEC.md)
            "figures")                                       # the figures of the study, from the tables above
ORDER = DATA + ANALYSIS


def stage_env(r: R12, out: Path) -> dict:
    import numpy as np
    import torch
    info = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
            "cuda": bool(torch.cuda.is_available()), "device": str(r.device), "profile": r.profile,
            "synthetic": r.synthetic, "runs_root": str(r.runs_root), "chips_root": str(r.chips_root)}
    for mod in ("timm", "scipy", "sklearn", "matplotlib", "tqdm"):
        try:
            info[mod] = getattr(__import__(mod), "__version__", "installed")
        except Exception as exc:  # noqa: BLE001 - optional packages are reported, not required here
            info[mod] = f"missing ({type(exc).__name__})"
    if info["cuda"]:
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
    r.runs_root.mkdir(parents=True, exist_ok=True)
    info["free_gb"] = round(shutil.disk_usage(r.runs_root).free / 2 ** 30, 1)
    paths = {}
    for key in ("impactmesh_fire",):
        p = r.path(key) if r.local is not None else None
        paths[key] = "not set" if p is None else (str(p) if p.exists() else f"missing: {p}")
    info["paths"] = paths
    write_json(out / "env.json", info)
    log.info("env: " + ", ".join(f"{k} {v}" for k, v in info.items() if k != "paths"))
    for k, v in paths.items():
        log.info(f"env: path {k}: {v}")
    return {"status": "done", "why": f"torch {info['torch']}, device {info['device']}, {info['free_gb']} GB free",
            "env": info, "stamp": f"{info['torch']}|{info['device']}"}


def stage_chips(r: R12, out: Path) -> dict:
    from ..chips.build import chip_set_states, synthetic_world
    if r.synthetic:
        synthetic_world(r)
    names = dict(r.setting("sets", {}) or {})
    corpus = str(names.get("corpus", "corpus_dev"))
    cs = r.require_set(corpus)
    states = chip_set_states(r)
    missing = [str(n) for n in (names.get("references") or []) if str(n) not in states]
    if missing:
        log.warning(f"chips: reference sets not built: {missing} (their rows are reported without them)")
    log.info(f"chips: {corpus}: {len(cs)} chips, {len(cs.events())} events; sets under {r.chips_root}: {sorted(states)}")
    # the stamp covers the flood sets only: building the burned-area set later must not rerun the flood stages
    flood = [corpus] + [str(n) for n in (names.get("references") or [])]
    return {"status": "done", "why": f"{corpus}: {len(cs)} chips of {len(cs.events())} events",
            "sets": states, "missing_references": missing,
            "stamp": str(sorted((n, states.get(n)) for n in flood))}


def stage_groups(r: R12, out: Path) -> dict:
    from ..core import audit
    g = audit.run_groups(r)
    write_json(out / "groups.json", g)
    log.info(f"groups: {g['clusters']} clusters in {len(g['group_sizes'])} linked groups; {g['pairs']} overlapping "
             f"chip pairs {dict(g['kinds'])}")
    return {"status": "done", "why": f"{g['clusters']} clusters in {len(g['group_sizes'])} linked groups",
            "clusters": g["clusters"], "groups": len(g["group_sizes"]), "kinds": dict(g["kinds"]),
            "located": g["located"], "stamp": f"{g['clusters']}|{len(g['group_sizes'])}|{g['pairs']}"}


def _module(name: str):
    """A stage implemented by `run(r, out)` of the module `name`."""
    def stage(r: R12, out: Path) -> dict:
        return importlib.import_module(f"{__package__}.{name}").run(r, out)
    return stage


def _scoped(module: str, hazard: str, suffix: str):
    """The base or calibration stage of one scope; skipped when the configuration does not enable the scope."""
    def stage(r: R12, out: Path) -> dict:
        scope, why = variant_scope(r, hazard, suffix)
        if scope is None:
            raise MissingInput(f"not part of this run: {why}")
        return importlib.import_module(f"{__package__}.{module}").run(r, out, scope)
    return stage


def _identity(r: R12, stage: str) -> dict:
    """What a stage depends on outside the configuration and its upstream stages: the chip sets it reads (only
    those: building the burned-area set must not rerun the flood stages)."""
    from ..chips.build import chip_set_states
    names = dict(r.setting("sets", {}) or {})
    flood = [str(names.get("corpus", "corpus_dev"))] + [str(n) for n in names.get("references") or []]
    wanted = {"groups": flood + [str(n) for n in names.get("audit_extra") or []]}.get(stage)
    if stage in SCOPE_STAGES and "base" in stage:
        wanted = [fire_scope(r).corpus] if stage.startswith("f") else flood
    out: dict = {}
    if wanted:
        states = chip_set_states(r)
        out["sets"] = {n: states.get(n) for n in wanted}
    return out


STAGES = {"env": stage_env, "chips": stage_chips, "groups": stage_groups, "hazards": _module("hazards"),
          **{name: _module(name) for name in ANALYSIS}}
NEEDS = {"chips": ("env",), "groups": ("chips",), "hazards": ("env",),
         "scale": ("calib",), "headroom": ("calib",), "naive": ("calib",), "conformal": ("naive",),
         "mixed": ("conformal", "scale"), "tables": ("calib",), "intervals": ("tables",), "budget": ("tables",),
         "labels": ("mixed",), "sealed": ("env",),
         "assisted": ("tables",), "extent": ("tables",), "levels": ("tables",), "explain": ("intervals", "budget"),
         "design": ("tables",), "physics": ("tables",), "preflight": ("tables",), "confirm": ("tables",),
         "noise": ("tables",), "dropout": ("calib",), "posthoc": ("tables",), "wilson": ("tables",),
         "figures": ("tables",)}
_COMMON = ("r12.bootstrap", "r12.seed", "r12.min_events", "r12.pixel_m")
_BASE = ("r12.base", "r12.folds", "r12.scoring", "r12.seed", "r12.variants.synthetic_tags", "learn")
_VARIANT_KEYS = {"": (), "_s1": ("r12.variants.seeds",), "_s2": ("r12.variants.seeds",), "_arch": ("r12.variants.arch",),
                 "_source": ("r12.variants.source", "r12.variants.source_max_folds", "r12.variants.source_min_events"),
                 "_time": ("r12.variants.time", "r12.variants.time_folds")}
SECTIONS = {
    "chips": ("r12.sets", "sets", "r12.synthetic.world", "synthetic.world", "chips"),
    "groups": ("r12.sets", "sets", "audit"),
    "hazards": ("r12.hazards", "audit", "r12.open"),
    "scale": ("r12.scale",) + _COMMON,
    "headroom": ("r12.headroom",) + _COMMON,
    "naive": ("r12.naive", "r12.units") + _COMMON,
    "conformal": ("r12.conformal", "r12.units") + _COMMON,
    "mixed": ("r12.mixed", "r12.units") + _COMMON,
    "tables": ("r12.tables", "r12.units", "r12.variants") + _COMMON,
    "intervals": ("r12.intervals", "r12.units", "r12.variants") + _COMMON,
    "budget": ("r12.budget", "r12.units") + _COMMON,
    "labels": ("r12.labels", "r12.units") + _COMMON,
    "sealed": ("r12.sealed", "r12.open"),
    "assisted": ("r12.assisted", "r12.units", "r12.variants.seeds") + _COMMON,
    "extent": ("r12.extent", "r12.variants.seeds") + _COMMON,
    "levels": ("r12.levels", "r12.units") + _COMMON,
    "explain": ("r12.explain", "r12.units") + _COMMON,
    "design": ("r12.design", "r12.units", "r12.variants.seeds") + _COMMON,
    "physics": ("r12.physics",) + _COMMON,
    "preflight": ("r12.preflight",),
    "confirm": ("r12.confirm", "r12.units", "r12.intervals", "r12.assisted", "r12.extent", "r12.design", "r12.hazards",
                "r12.base", "r12.folds", "r12.scoring", "audit", "chips") + _COMMON,
    "noise": ("r12.noise", "r12.units", "r12.assisted", "r12.design") + _COMMON,
    "dropout": ("r12.dropout", "r12.units") + _BASE + ("r12.hazards",) + _COMMON,
    "wilson": ("r12.wilson", "r12.units") + _COMMON,
    "figures": ("r12.figures", "r12.units.level"),
    "posthoc": ("r12.posthoc", "r12.confirm.parts", "r12.confirm.sets", "r12.scoring", "r12.folds", "r12.base.inputs"),
}
for _hazard, _suffix in VARIANTS:
    _b, _c = stage_names(_hazard, _suffix)
    STAGES[_b], STAGES[_c] = _scoped("base", _hazard, _suffix), _scoped("calib", _hazard, _suffix)
    NEEDS[_b], NEEDS[_c] = (("groups",) if _hazard == "flood" else ("hazards",)), (_b,)
    SECTIONS[_b] = (_BASE + _VARIANT_KEYS[_suffix]
                    + (("r12.sets", "sets", "references_independent_only") if _hazard == "flood" else ("r12.hazards",)))
    SECTIONS[_c] = ("r12.calib",) + _VARIANT_KEYS[_suffix] + _COMMON
_VARIANT_CALIBS = tuple(n for n in SCOPE_STAGES if "calib" in n and n != "calib")
SOFT = {**{name: ("fcalib",) for name in ("scale", "headroom", "naive", "conformal", "mixed")},
        "labels": ("fcalib", "intervals"),
        "tables": _VARIANT_CALIBS, "budget": ("fcalib",), "confirm": ("fcalib",),
        "noise": ("fcalib",), "dropout": ("fcalib",), "posthoc": ("fcalib",), "wilson": ("fcalib",),
        "figures": ("intervals", "budget", "extent", "design", "confirm", "noise", "dropout", "wilson")}
CHECKS = {"scale": "B0", "headroom": "D1", "naive": "B1 (intervals)", "conformal": "B1 B2", "mixed": "B3",
          "intervals": "M1 M2 M3 M4 M5", "budget": "M6", "labels": "B4", "sealed": "B5",
          "assisted": "P0 R1 R2 R3", "extent": "R4", "levels": "R5", "explain": "R6",
          "design": "R7", "physics": "R8", "preflight": "C0", "confirm": "C1 C2 C3",
          "noise": "R9", "dropout": "R10", "posthoc": "E1", "wilson": "R11"}
REVISION: dict = {}

ENGINE = Engine(round=12, order=ORDER, stages=STAGES, needs=NEEDS, soft=SOFT, volatile=("env", "chips"),
                revision=REVISION, sections=SECTIONS, checks=CHECKS, identity=_identity)
