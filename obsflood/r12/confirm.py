"""Stage `confirm` (checks C1, C2, C3; docs/dev/R14_SPEC.md section 5): the one read of the events that no stage of
rounds 12 to 14 has seen, under a registration written before it.

Two parts. `flood`: the tiles of the scope record of the measurement seal. `fire`: the activations of the official
test part of the burned-area dataset that occur in neither its train nor its validation part. Nothing is retrained
and nothing is chosen here: the fold models, the cuts, the temperatures, the calibration events and every setting are
those of the primary scopes of run `r12_<profile>`, bound by the registration.

The order of a part, and what keeps the read single:

    registration   `python -m obsflood r12 register` writes <ledger folder>/r14_confirm/registration.json: the commit
                   (a clean tree whose commit a remote branch holds), the digest of the contract, of the
                   configuration, of the frozen pipeline files (designs, calibrations, outer fold models, event
                   tables, chip summaries) and of what would be read (the scope record; the unseen patches). The
                   stage recomputes every field and refuses when one differs
    opt-in         the stage does nothing without `r12.confirm.read: true`
    marker         STARTED_<part>.json is created with O_EXCL before anything protected is opened; DONE_<part>.json
                   and rows_<part>.json after the part's numbers exist. A part that is done is never read again: the
                   stage reports the stored rows. A part that started and did not finish may be resumed under the
                   same registration only (each attempt is appended to attempts.jsonl); no number of a confirmation
                   event is computed before all its chips exist, so an interrupted read shows none
    ledger         a record of the read is appended to the exposure ledger before the first label is decoded
    guard          the sealed flood tiles are read through the store's LabelGuard inside a measurement session of the
                   registration (store.measurement_session); the guard is not changed and logs every access

Fold of a confirmation event. Clusters of the confirmation set that the audit links to each other, or that share an
event, form a unit. A unit tied to development events (the same cluster id, or a chip footprint overlapping a
development chip within the audit's thresholds) through linked groups of exactly one outer fold takes that fold: its
model, its cut and its calibration events never saw those groups. A unit tied to several folds is left out and
counted. Any other unit takes the fold given by a seeded hash of its smallest cluster id.

Identifiers. The outputs of the stage hold counts and anonymous indices (e000, u00). Tile, event, cluster and patch
names are given to the log filter of measure.seal; an error of a part is reported by its type and a filtered text.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import traceback
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..console import get_logger, log_table, progress
from ..io import append_jsonl, now_iso, read_json, read_json_or, sha256_file, write_csv, write_json
from . import assisted as A
from . import calib as CB
from . import design as DG
from . import events as E
from . import extent as X
from . import intervals as IV
from . import methods as M
from . import mixed as MX
from . import units as U
from .core import DataProblem, MissingInput, R12, rng_for

log = get_logger("r12")
DEFAULTS = {"read": False,                    # the opt-in: nothing protected is opened without it
            "parts": ["flood", "fire"],
            "budgets": [50, 100],             # reference points per event of the label-assisted intervals (C2)
            "draws": 200,                     # draws per event and budget of the design-based interval
            "min_events": 20,                 # fewer events of a hazard: undetermined
            "sets": {"flood": "corpus_confirm", "fire": "fire_confirm"}}
QUICK: dict = {}
SYNTHETIC = {"budgets": [25, 50], "draws": 40, "min_events": 2, "sets": {"flood": "syn_target", "fire": "fire_confirm"}}
RULE = {"drop": 0.08,                         # the coverage itself must reach the level minus this (82 % at 90 %)
        "outer_limit": X.GATE["limit"]}       # mean outer loss of the outer map (the limit of R4)
SCHEMA = "obsflood.r14_confirmation"
FOLDER = "r14_confirm"
PURPOSE = "r14 confirm"
TWO, SYM, STARTED_LOG = IV.TWO, IV.SYM, IV.T
WILSON, DIFF = DG.WILSON, A.DIFF
C2_METHODS = (WILSON, DIFF)
OUTER = "outer map"


class ConfirmError(RuntimeError):
    """The registration or a marker does not allow the read; nothing protected was opened."""


# ------------------------------------------------------------------------------------------- what the read is bound to
def folder(r: R12) -> Path:
    """<ledger folder>/r14_confirm: the registration, the markers and the stored rows (never deleted)."""
    return r.ledger.parent / FOLDER


def settings(r: R12) -> dict:
    s = r.stage_settings("confirm", DEFAULTS)
    s["sets"] = {**DEFAULTS["sets"], **dict(s.get("sets") or {})}
    bad = sorted(set(s["parts"]) - {"flood", "fire"})
    if bad or not s["parts"]:
        raise ValueError(f"r12.confirm.parts {s['parts']}: flood and fire are the parts")
    if not A.budgets_of({"budgets": s["budgets"]}) or min(s["budgets"]) <= 0:
        raise ValueError(f"r12.confirm.budgets {s['budgets']}: positive budgets")
    return s


def scope_of(r: R12, hazard: str):
    return next(sc for sc in r.scopes() if sc.name == hazard)


def config_sha256(r: R12) -> str:
    """Digest of the whole resolved configuration without the opt-in (which is set only when the read is run)."""
    cfg = copy.deepcopy(dict(r.cfg))
    node = dict((cfg.get("r12") or {}).get("confirm") or {})
    node.pop("read", None)
    cfg.setdefault("r12", {})["confirm"] = node
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def pipeline_files(r: R12, hazard: str) -> list[Path]:
    """The files that fix the pipeline of a hazard: design, calibration, outer fold models, event table, summaries."""
    from .base import model_name
    scope = scope_of(r, hazard)
    base, tables = r.stage_dir(scope.base), r.stage_dir("tables")
    design = read_json_or(base / "design.json", None)
    if not isinstance(design, Mapping):
        raise MissingInput(f"{scope.name}: no design.json: run the stages of round 12 first")
    files = [base / "design.json", r.stage_dir(scope.calib) / "folds.json", tables / scope.name / "table.npz",
             tables / scope.name / "table.json", tables / "units" / scope.name / "stamp.json"]
    files += [base / "models" / model_name((f,)) / "model.pt" for f in range(int(design["k"]))]
    missing = [p for p in files if not p.is_file()]
    if missing:
        raise MissingInput(f"{scope.name}: {len(missing)} pipeline files are missing (first {missing[0].name}): run "
                           "the stages of round 12 first")
    return files


def pipeline_sha256(r: R12, hazard: str) -> str:
    h = hashlib.sha256()
    for p in pipeline_files(r, hazard):
        h.update(f"{p.relative_to(r.out).as_posix()}:{sha256_file(p)}\n".encode())
    return h.hexdigest()


def fire_target(r: R12) -> dict:
    """The unseen activations of the test part and their patches under the chip builder's cap, from the split lists
    alone (no archive is opened): {'events', 'patches', 'sha256', 'root'}."""
    from .. import ledger
    from ..chips import fire as FC
    from .hazards import settings as hazard_settings
    from .preflight import fire_arithmetic
    root = r.path("impactmesh_fire") if r.local is not None else None
    if root is None or not Path(root).is_dir():
        raise MissingInput("paths.obsflood.impactmesh_fire is not set or does not exist")
    lists = FC.read_lists(Path(root))
    f = fire_arithmetic(lists)
    if f["unseen"] != f["holdout_events"]:
        raise DataProblem("the activations of the test part that are in neither train nor val differ from the "
                          "dataset's hold-out list")
    raw = {k: hazard_settings(r)[k] for k in FC.DEFAULTS}
    wanted = [p for p, _ in FC.select_ids(lists, ("test",), int(raw["max_chips_per_event"]), int(raw["seed"]))
              if FC.event_of(p) in f["unseen"]]
    return {"events": sorted(f["unseen"]), "patches": sorted(wanted), "sha256": ledger.ids_digest(wanted),
            "root": Path(root), "raw": raw, "all_patches": sorted(lists["test"])}


def flood_target(r: R12) -> dict:
    """The tiles of the scope record of the measurement seal: {'tiles', 'sha256', 'store', 'freeze'}."""
    if r.corpus is None:
        raise MissingInput("no frozen corpus (configs/local_paths.yaml corpus_root with a freeze)")
    store, freeze = r.corpus
    record = freeze.measure_seal
    if record is None:
        raise MissingInput("no scope record of the measurement seal (access/measurement_seal.json)")
    return {"tiles": sorted(record.tiles), "sha256": str(record.sha256), "store": store, "freeze": freeze}


def synthetic_target(r: R12, s: Mapping, hazard: str) -> dict:
    """Synthetic runs: a labelled set no model was trained on stands in for the protected events."""
    name = str(s["sets"][hazard])
    return {"set": name, "sha256": hashlib.sha256(f"synthetic|{hazard}|{name}".encode()).hexdigest()}


def target(r: R12, s: Mapping, hazard: str) -> dict:
    if r.synthetic:
        return synthetic_target(r, s, hazard)
    return flood_target(r) if hazard == "flood" else fire_target(r)


def spec_path() -> Path:
    return Path(__file__).resolve().parents[2] / "docs" / "dev" / "R14_SPEC.md"


def git_state() -> dict:
    """{'commit', 'remote_branches'}: HEAD (with '+dirty' for a changed tree) and the remote branches that hold it."""
    import subprocess
    from ..measure import seal as S
    commit = S.seal_commit() or ""
    branches: list[str] = []
    if commit:
        try:
            got = subprocess.run(["git", "branch", "-r", "--contains", commit.removesuffix("+dirty")],
                                 cwd=spec_path().parents[2], capture_output=True, text=True, check=True, timeout=30)
            branches = sorted(b.strip() for b in got.stdout.splitlines() if b.strip() and "->" not in b)
        except (OSError, subprocess.SubprocessError):
            branches = []
    return {"commit": commit, "remote_branches": branches}


def expected(r: R12, s: Mapping) -> dict:
    """Every field a registration binds, computed now."""
    parts = {}
    for hazard in s["parts"]:
        t = target(r, s, hazard)
        parts[hazard] = {"target_sha256": t["sha256"], "pipeline_sha256": pipeline_sha256(r, hazard),
                         "set": str(s["sets"][hazard])}
    return {"schema": SCHEMA, "doc_sha256": sha256_file(spec_path()), "config_sha256": config_sha256(r),
            "run": r.name, "synthetic": bool(r.synthetic), "level": float(r.setting("units", {}).get("level", 0.9)),
            "rule": dict(RULE), "settings": {k: s[k] for k in ("parts", "budgets", "draws", "min_events")},
            "parts": parts}


def precheck(r: R12, s: Mapping) -> list[str]:
    """What would stop the read after its marker is set, found without opening anything protected: [problems]."""
    import shutil
    problems = []
    if r.synthetic:
        return problems
    for hazard in s["parts"]:
        scope = scope_of(r, hazard)
        dev = r.chipset(scope.corpus)
        if dev is None:
            problems.append(f"the development chip set {scope.corpus} is not built")
            continue
        if hazard == "flood":
            from ..chips import corpus, format as fmt
            from ..config import get
            t = flood_target(r)
            if getattr(t["store"], "guard", None) is None:
                problems.append("the tile store has no label guard")
            if not fmt._same(dev.info.get("settings") or {}, {"corpus": corpus.settings(get(r.cfg, "chips.corpus", {}))}):
                problems.append(f"the chip settings of the configuration differ from those {dev.name} was built with")
            if r.local is None or not getattr(r.local, "cache_root", None):
                problems.append("configs/local_paths.yaml names no cache_root")
        else:
            t = fire_target(r)
            for mod in ("S1RTC", "MASK"):
                if not (t["root"] / "test" / f"{mod}.tar").is_file():
                    problems.append(f"test/{mod}.tar of the burned-area download is not on disk")
            if {str(x["event"]) for x in dev.rows} & set(t["events"]):
                problems.append(f"{dev.name} holds events of the unseen part of the test list")
    r.chips_root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(r.chips_root).free / 2 ** 30
    if free < 35:
        problems.append(f"{free:.0f} GB free under the chips root; the two confirmation sets may need about 30 GB")
    return problems


def register(r: R12, *, supersede: str = "") -> dict:
    """Write the registration of the read; ConfirmError when the tree is not a pushed, clean commit, when a
    registration exists (give `supersede` a reason to replace one whose read did not finish) or a part is done."""
    s = settings(r)
    home = folder(r)
    path = home / "registration.json"
    git = git_state()
    if not r.synthetic:
        if not git["commit"] or git["commit"].endswith("+dirty"):
            raise ConfirmError("the working tree is not a clean commit: commit the code first")
        if not git["remote_branches"]:
            raise ConfirmError("no remote branch holds the current commit: push it first (then `git fetch`)")
    done = [h for h in s["parts"] if (home / f"DONE_{h}.json").is_file()]
    if done:
        raise ConfirmError(f"the read of {done} is done; it is not registered again")
    problems = precheck(r, s)
    if problems:
        raise ConfirmError("the read would not finish: " + "; ".join(problems))
    if path.is_file():
        if not supersede.strip():
            raise ConfirmError("a registration exists; a read that did not finish is registered again only with "
                               "--supersede \"<reason>\"")
        n = len(list(home.glob("superseded_*.json")))
        os.replace(path, home / f"superseded_{n}.json")
        for h in s["parts"]:
            if (home / f"STARTED_{h}.json").is_file():
                os.replace(home / f"STARTED_{h}.json", home / f"superseded_{n}_STARTED_{h}.json")
        append_jsonl(home / "decisions.jsonl", {"time": now_iso(), "decision": "supersede", "reason": supersede.strip(),
                                                "registration": f"superseded_{n}.json"})
    record = {**expected(r, s), **git, "registered_at": now_iso()}
    home.mkdir(parents=True, exist_ok=True)
    write_json(path, record)
    return {**record, "path": str(path), "sha256": sha256_file(path)}


def verify(r: R12, s: Mapping):
    """The registration checked against the present state: (measure.seal.Registration, record)."""
    from ..measure import seal as S
    path = folder(r) / "registration.json"
    if not path.is_file():
        raise ConfirmError("no registration: run `python -m obsflood r12 register` on the committed, pushed code first")
    record = read_json(path)
    now = expected(r, s)
    problems = [k for k in now if record.get(k) != json.loads(json.dumps(now[k]))]
    git = git_state()
    if not r.synthetic:
        if git["commit"].endswith("+dirty") or not git["commit"]:
            problems.append("the working tree is not a clean commit")
        elif git["commit"] != record.get("commit"):
            problems.append("commit")
    if problems:
        raise ConfirmError("the registration does not match the present state (" + ", ".join(sorted(set(problems)))
                           + "); nothing was read")
    sha = sha256_file(path)
    reg = S.Registration(path=str(path), sha256=sha, doc_sha256=str(record["doc_sha256"]),
                         config_sha256=str(record["config_sha256"]), commit=str(record.get("commit") or ""),
                         scope_sha256=str(((record["parts"].get("flood") or {}).get("target_sha256")) or ""),
                         timestamp={"kind": "git-push", "value": " ".join(record.get("remote_branches") or []),
                                    "token_sha256": None},
                         registered_at=str(record["registered_at"]), doc_checked=True,
                         notes=("round-14 confirmation read (docs/dev/R14_SPEC.md section 5)",),
                         synthetic=bool(record.get("synthetic")))
    return reg, record


def claim(r: R12, hazard: str, registration_sha: str) -> int:
    """Create the marker of a part before anything protected is opened; a marker of the same registration without
    a DONE file is an interrupted read that may go on. Returns the number of the attempt."""
    home = folder(r)
    path = home / f"STARTED_{hazard}.json"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"time": now_iso(), "registration_sha256": registration_sha, "part": hazard}) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    except FileExistsError:
        if read_json(path).get("registration_sha256") != registration_sha:
            raise ConfirmError(f"the read of {hazard} was started under another registration; nothing was read") from None
    append_jsonl(home / "attempts.jsonl", {"time": now_iso(), "part": hazard, "registration_sha256": registration_sha})
    return sum(1 for line in (home / "attempts.jsonl").read_text(encoding="utf-8").splitlines()
               if line.strip() and json.loads(line).get("part") == hazard)


def to_ledger(r: R12, dataset: str, split: str, ids: Sequence[str], registration_sha: str, note: str) -> None:
    from .. import ledger
    digest = ledger.ids_digest(ids)
    seen = [x for x in (ledger.entries(r.ledger, dataset=dataset, split=split) if r.ledger.is_file() else [])
            if x.get("chip_digest") == digest and x.get("purpose") == PURPOSE]
    if not seen:
        ledger.append(r.ledger, dataset=dataset, split=split, purpose=PURPOSE, ids=ids,
                      config_digest=registration_sha, note=note)
    log.warning(f"confirm: {dataset} / {split}: {len(ids)} ids opened; recorded in the ledger")


# ------------------------------------------------------------------------------------------- the protected chip sets
def build_flood(r: R12, s: Mapping, reg, t: Mapping) -> tuple:
    """The chip set of the sealed tiles, read inside a measurement session of the registration: (chip set, info)."""
    from .. import store as store_mod
    from ..chips import corpus, format as fmt
    from ..config import get
    from ..measure import seal as S
    scope = scope_of(r, "flood")
    dev = r.require_set(scope.corpus)
    want = {"corpus": corpus.settings(get(r.cfg, "chips.corpus", {}))}
    if not fmt._same(dev.info.get("settings") or {}, want):
        raise DataProblem(f"the chip settings of the configuration differ from those {dev.name} was built with")
    name = str(s["sets"]["flood"])
    to_ledger(r, "corpus", "measurement_seal", t["tiles"], reg.sha256,
              "sealed flood tiles of the scope record read once as chips (docs/dev/R14_SPEC.md section 5)")
    cs = r.chipset(name)
    if cs is None:
        session = S.MeasurementSession(t["tiles"], reg)
        with store_mod.measurement_session(t["store"].root, session):
            cs = corpus.build(t["store"], t["freeze"], r.cfg, r.chips_root, name, cache_root=r.local.cache_root,
                              tiles=t["tiles"], sealed=True, purpose="r14_confirm")
    elif not fmt._same(cs.info.get("settings") or {}, want):
        raise DataProblem(f"{name} exists with other chip settings")
    failures = dict(cs.info.get("failures") or {})
    if failures.get("withheld_by_guard") or failures.get("refused_by_guard"):
        raise DataProblem("the label guard withheld tiles of the scope record inside the session")
    return cs, {"tiles": len(t["tiles"]), "tiles_cut": int(cs.info.get("tiles", 0)),
                "left_out": {k: int(v) for k, v in failures.items()}}


def build_fire(r: R12, s: Mapping, reg, t: Mapping) -> tuple:
    from ..chips import fire as FC
    scope = scope_of(r, "fire")
    dev = r.require_set(scope.corpus)
    if {str(x["event"]) for x in dev.rows} & set(t["events"]):
        raise DataProblem(f"{dev.name} holds events of the unseen part of the test list")
    to_ledger(r, FC.DATASET, "test", t["patches"], reg.sha256,
              "unseen activations of the official test part read once (docs/dev/R14_SPEC.md section 5)")
    cache = (Path(r.local.cache_root) / "impactmesh_fire") if r.local is not None else None
    cs = FC.build(t["root"], r.chips_root, str(s["sets"]["fire"]), t["raw"], splits=("test",), cache_dir=cache,
                  cfg=r.cfg, events=t["events"],
                  progress=lambda it: progress(it, desc="confirm: burned-area chips", unit="chip"))
    return cs, {"activations": len(t["events"]), "patches": len(t["patches"]),
                "left_out": {"skipped": int(cs.info.get("skipped", 0))}}


def build_synthetic(r: R12, s: Mapping, hazard: str) -> tuple:
    name = str(s["sets"][hazard])
    if hazard == "fire":
        from ..chips import fire as FC
        from .hazards import settings as hazard_settings
        world = dict(hazard_settings(r).get("synthetic_world") or {})
        world["seed"] = int(world.get("seed", FC.SYNTHETIC["seed"])) + 1
        return FC.build_synthetic(r.chips_root, name, world), {"synthetic": True}
    return r.require_set(name), {"synthetic": True}


def secrets(r: R12, hazard: str, t: Mapping) -> tuple[set, set]:
    """(ids, activation numbers) the log filter replaces."""
    from .preflight import _number, secrets as tile_secrets
    if r.synthetic:
        return set(), set()
    if hazard == "flood":
        return tile_secrets(t["freeze"], t["tiles"])
    ids = set(t["all_patches"]) | set(t["events"]) | {e.split(":", 1)[-1] for e in t["events"]}
    return ids, {n for n in (_number(e) for e in t["events"]) if n}


# ------------------------------------------------------------------------------------------- folds and units
def hashed_fold(key: str, k: int, seed: int) -> int:
    return int(hashlib.sha256(f"{seed}|confirm|{key}".encode()).hexdigest()[:12], 16) % int(k)


def assign(r: R12, scope, cs, rows: Sequence[Mapping]) -> dict:
    """{'fold': {event: fold}, 'unit': {event: unit}, 'counts'} for the scored rows of the confirmation set (module
    docstring). Events of a unit tied to several folds are absent from 'fold'."""
    from ..core import audit, folds as FD
    from . import preflight as PF
    dev = r.require_set(scope.corpus)
    a = audit.settings(dict(r.setting("audit", {}) or {}))
    design = read_json(r.stage_dir(scope.base) / "design.json")
    k = int(design["k"])
    groups = {str(c): str(g) for c, g in (read_json(r.stage_dir(scope.groups) / "groups.json").get("groups") or {}).items()}
    gf = PF.design_folds(design)
    index = audit.chip_index(dev, dev.name)
    cells = PF.dev_cells(index, float(a["cell_deg"]))
    dev_clusters = {str(x["cluster"]) for x in dev.rows}
    linked: dict[str, set] = {}
    for c in progress(audit.chip_index(cs, cs.name), desc=f"confirm ({scope.name}): footprints", unit="chip", leave=False):
        got = linked.setdefault(c["cluster"], set())
        if c["cluster"] in dev_clusters:
            got.add(c["cluster"])
        if c["box"]:
            got |= PF.tile_links(c["box"], c["day"], index, cells, a)[0]
    own = audit.linked_groups(cs, dict(r.setting("audit", {}) or {}))["groups"]
    clusters = sorted({str(x["cluster"]) for x in rows})
    by_event: dict[str, set] = {}
    for x in rows:
        by_event.setdefault(str(x["event"]), set()).add(str(x["cluster"]))
    links = [(c, own.get(c, c)) for c in clusters] + [(sorted(v)[0], c) for v in by_event.values() for c in v]
    unit_of = FD.link_groups(sorted(set(clusters) | {own.get(c, c) for c in clusters}), links)
    members: dict[str, list] = {}
    for c in clusters:
        members.setdefault(unit_of[c], []).append(c)
    fold_seed = int((r.setting("folds", {}) or {}).get("seed", 0))
    unit_fold: dict[str, int | None] = {}
    tally = {"not linked": 0, "one fold": 0, "several folds": 0}
    for u, cl in members.items():
        folds: set = set()
        for c in cl:
            folds |= PF.outcome(linked.get(c, ()), groups, gf)[1]
        if len(folds) > 1:
            unit_fold[u], what = None, "several folds"
        elif len(folds) == 1:
            unit_fold[u], what = int(next(iter(folds))), "one fold"
        else:
            unit_fold[u], what = hashed_fold(sorted(cl)[0], k, fold_seed), "not linked"
        tally[what] += 1
    fold, unit = {}, {}
    for e, cl in by_event.items():
        u = unit_of[sorted(cl)[0]]
        unit[e] = u
        if unit_fold[u] is not None:
            fold[e] = unit_fold[u]
    return {"fold": fold, "unit": unit, "k": k,
            "counts": {"clusters": len(clusters), "units": len(members), **{f"units {w}": n for w, n in tally.items()},
                       "events": len(by_event), "events left out (several folds)": len(by_event) - len(fold)}}


# ------------------------------------------------------------------------------------------- readings
def scored_rows(r: R12, cs) -> list[dict]:
    """The chips an event is scored on, by the rule of the base stage: labelled, carrying the inputs, capped."""
    from ..core import design as DS
    from ..core.folds import cap_rows
    inputs = str((r.setting("base", {}) or {}).get("inputs", "change"))
    rows = cs.select(labelled=True)
    kept, rows, _ = DS.input_rows(cs, rows, [inputs], 0.0) if rows else ([], [], {})
    if inputs not in kept or not rows:
        raise DataProblem(f"no labelled chip of {cs.name} carries the inputs {inputs!r}")
    cap = int((r.setting("scoring", {}) or {}).get("max_chips_per_event", 0) or 0)
    return cap_rows(rows, cap, int((r.setting("folds", {}) or {}).get("seed", 0)))


def readings(r: R12, scope, cs, rows: Sequence[Mapping], fold: Mapping[str, int],
             sources: Mapping[str, str] | None = None) -> dict:
    """{event: target reading} of the confirmation events: the outer model of the event's fold, the cut of its label
    source (its dataset; `sources` replaces it, for the test that reads development events) and the temperature of
    that fold, summarised exactly as the stage `tables` does."""
    import torch  # noqa: F401 - the models need it
    from ..core import archs, score as SC
    from ..core.folds import majority
    from ..learn import data as LD, train as T
    from .base import model_name
    base = r.stage_dir(scope.base)
    design = read_json(base / "design.json")
    k, arch, channels = int(design["k"]), str(design["arch"]), [str(c) for c in design["channels"]]
    cal = CB.Calib.load(r.stage_dir(scope.calib))
    workers = int((r.setting("base", {}) or {}).get("score_workers", 4))
    by_event: dict[str, list] = {}
    for x in rows:
        if str(x["event"]) in fold:
            by_event.setdefault(str(x["event"]), []).append(x)
    out = {}
    for f in range(k):
        names = sorted(e for e in by_event if fold[e] == f)
        if not names:
            continue
        net, _ = archs.build(arch, channels, 2, r.local)
        net = T.load_model(net, base / "models" / model_name((f,)))
        todo = [x for e in names for x in by_event[e]]
        z: dict[str, np.ndarray] = {}
        bar = progress(total=len(todo), desc=f"confirm ({scope.name}): outer model of fold {f}", unit="chip", leave=False)

        def consume(row, chip, logits, z=z, bar=bar):
            z[str(row["chip_id"])] = np.clip(np.asarray(logits, np.float32), -E.Z_LIMIT, E.Z_LIMIT).astype(np.float16)
            bar.update(1)
        try:
            SC.predict_chips(net, cs, todo, channels, r.device, workers=workers, consume=consume)
        finally:
            bar.close()
        del net
        for e in names:
            chips = [str(x["chip_id"]) for x in by_event[e]]
            source = (sources or {}).get(e) or majority(str(x["dataset"]) for x in by_event[e])
            ev = E.Event(e, source, f, e, cs.name, chips,
                         np.full((len(chips), 4), np.nan))
            arrays = E.Arrays(ev, [LD.target(cs.load(c, ["label", "valid"]), "water2") for c in chips],
                              [z[c].astype(np.float32)[None] for c in chips])
            rd = U.EventUnits(ev, k, U.summarise(arrays, [cal.target(ev)], r.pixel_m)).target()
            if rd.pixels > 0:                              # an event without a labelled pixel has no area to predict
                out[e] = rd
    return out


def development(r: R12, scope) -> dict:
    """The development events of a scope by name: their summaries, their store."""
    store = E.store_of(r, scope)
    un = U.Units.open(r, scope, store, r.stage_dir("tables") / "units" / scope.name)
    loaded = {}
    for name in progress(store.names(corpus=True), desc=f"confirm ({scope.name}): development summaries", unit="event",
                         leave=False):
        eu = un.load(name)
        if eu.target().pixels > 0:
            loaded[name] = eu
    return {"store": store, "loaded": loaded}


# ------------------------------------------------------------------------------------------- the frozen intervals
def evaluate(r: R12, scope, s: Mapping, test: Mapping[str, U.Reading], dev: Mapping, level: float) -> list:
    """One row per confirmation event, check, method and budget: {'event', 'fold', 'check', 'method', 'n', 'value',
    'width', ...}. `value` is what the check averages: covered (0 / 1), the share of covered draws, the outer loss."""
    store, loaded = dev["store"], dev["loaded"]
    iv = r.stage_settings("intervals", IV.DEFAULTS)
    sa = {**r.stage_settings("assisted", A.DEFAULTS), "budgets": list(s["budgets"])}
    grid = X.steps(int(r.stage_settings("extent", X.DEFAULTS)["step_bins"]))
    fpc = bool(r.stage_settings("design", DG.DEFAULTS)["fpc"])
    rows = []
    for f in range(store.k):
        names = sorted(e for e, rd in test.items() if rd.event.fold == f)
        if not names:
            continue
        train = [n for n in loaded if store.events[n].fold != f]
        U.assert_cross_fitted(store, train, f, [])
        cal = [loaded[n].training(f) for n in train]
        rds = [test[e] for e in names]
        a_c, p_c, n_c = (np.array([getattr(rd, key) for rd in cal], np.float64) for key in ("true", "pred", "pixels"))
        p_t, n_t, a_t = (np.array([getattr(rd, key) for rd in rds], np.float64) for key in ("pred", "pixels", "true"))
        inner = M.inner_folds([store.events[n].group for n in train], int(iv["inner_folds"]), r.seed, scope.hazard,
                              store.protocol, f)
        kappa, _ = M.choose_start(a_c, p_c, n_c, inner, level, iv["kappas"])
        one_c, one_t, c_c, c_t = M.start(n_c, 0.0), M.start(n_t, 0.0), M.start(n_c, kappa), M.start(n_t, kappa)
        s1, sk = M.score(a_c, p_c, one_c), M.score(a_c, p_c, c_c)
        for method, (lo, hi), c in ((TWO, M.two_sided(s1, len(rds), level), one_t),
                                    (SYM, M.symmetric(s1, len(rds), level), one_t),
                                    (STARTED_LOG, M.two_sided(sk, len(rds), level), c_t)):
            la, ha = M.to_area(p_t, c, lo, hi, n_t)
            for j, e in enumerate(names):
                rows.append({"event": e, "fold": f, "check": "C1", "method": method, "n": 0,
                             "value": float(la[j] <= a_t[j] + 1e-6 and a_t[j] <= ha[j] + 1e-6),
                             "width": float((ha[j] - la[j]) / (p_t[j] + M.EPS)),
                             "unbounded": bool(not (np.isfinite(lo[j]) and np.isfinite(hi[j]))),
                             "calibration_events": len(cal), "pred": float(p_t[j]), "true": float(a_t[j]),
                             "pixels": float(n_t[j]), "chips": int(len(rds[j].n))})
        comp, _ = MX.fit_components(cal, float(sa["max_chip_var"]), float(sa["max_block_var"]))
        res = A.fold_study(cal, rds, A.prior_of(comp, float(sa["sd_floor"])), None, sa, level, r.seed,
                           key=(scope.name, f))
        for x in res["rows"]:
            if x["estimator"] in (A.DIFF, A.SHR, A.TFLOOR, A.NORMAL):
                rows.append({"event": x["event"], "fold": f, "check": "C2", "method": x["estimator"], "n": x["n"],
                             "value": x["covered"], "width": x["half_width"], "unbounded": x["unbounded"],
                             "calibration_events": len(cal)})
        for rd in rds:
            for x in DG.event_rows(A.frame(rd), list(s["budgets"]), int(s["draws"]), level, fpc, r.seed,
                                   ("confirm", scope.name)):
                if x["estimator"] == WILSON:
                    rows.append({"event": rd.event.name, "fold": f, "check": "C2", "method": WILSON, "n": x["n"],
                                 "value": x["covered"], "width": x["half_width"], "unbounded": False,
                                 "calibration_events": 0})
        fit = X.calibrate(np.stack([rd.hist.sum(0) for rd in cal]), grid, X.GATE["alpha"])
        j_out, j_in = fit[X.EVENT_RULE]["outer"], fit[X.EVENT_RULE]["inner"]
        for rd in rds:
            ev = X.evaluate(rd.hist.sum(0), grid, j_out, j_in)
            rows.append({"event": rd.event.name, "fold": f, "check": "C3", "method": OUTER, "n": 0,
                         "value": ev["loss_outer"], "width": ev["outer_area"] / (rd.pred + M.EPS),
                         "unbounded": not fit["found"][X.EVENT_RULE]["outer"], "calibration_events": len(cal),
                         "inner_loss": ev["loss_inner"], "inner_empty": bool(ev["inner_area"] <= 0),
                         "between": bool(ev["between"])})
    return rows


def anonymous(rows: Sequence[Mapping], unit: Mapping[str, str], hazard: str) -> list:
    """The rows with the event and its unit replaced by indices (ordered by a hash, so the order tells nothing)."""
    order = lambda names: {n: i for i, n in enumerate(sorted(set(names),
                                                             key=lambda v: hashlib.sha256(str(v).encode()).hexdigest()))}
    ev, un = order(x["event"] for x in rows), order(unit[x["event"]] for x in rows)
    return [{"hazard": hazard, **x, "event": f"e{ev[x['event']]:03d}", "unit": f"u{un[unit[x['event']]]:03d}"}
            for x in rows]


def part(r: R12, s: Mapping, hazard: str, reg, level: float) -> dict:
    """Read one part and return {'rows', 'info'}; every text that leaves this function has passed the log filter."""
    from ..measure.seal import redacted
    scope = scope_of(r, hazard)
    t = target(r, s, hazard)
    ids, numbers = secrets(r, hazard, t)
    with redacted(ids, numbers) as filt:
        try:
            if r.synthetic:
                cs, info = build_synthetic(r, s, hazard)
            else:
                cs, info = (build_flood if hazard == "flood" else build_fire)(r, s, reg, t)
            rows = scored_rows(r, cs)
            asg = assign(r, scope, cs, rows)
            test = readings(r, scope, cs, rows, asg["fold"])
            if not test:
                raise DataProblem("no confirmation event with a labelled pixel")
            out = anonymous(evaluate(r, scope, s, test, development(r, scope), level), asg["unit"], hazard)
        except Exception as exc:  # noqa: BLE001 - a message or a traceback could name an event: both are filtered
            log.error(filt.sub("".join(traceback.format_exception(exc))[-3000:]))
            raise DataProblem(f"confirm ({hazard}) failed ({type(exc).__name__}): "
                              + filt.sub(str(exc))[:300]) from None
        info = {**info, "set": cs.name, "chips": len(cs), "chips_scored": len(rows), **asg["counts"],
                "events_scored": len(test), "events without a labelled pixel": len(asg["fold"]) - len(test)}
        return {"rows": out, "info": json.loads(filt.sub(json.dumps(info, default=str)))}


# ------------------------------------------------------------------------------------------- summaries and the rule
def summarise(r: R12, rows: Sequence[Mapping]) -> list:
    """Per hazard, check, method and budget: events, units, the mean of `value` with the bootstrap interval over
    units, and the median width."""
    out = []
    keys = sorted({(x["hazard"], x["check"], x["method"], int(x["n"])) for x in rows})
    for hazard, check, method, n in keys:
        sel = [x for x in rows if (x["hazard"], x["check"], x["method"], int(x["n"])) == (hazard, check, method, n)]
        b = X.boot_mean([x["value"] for x in sel], [x["unit"] for x in sel],
                        rng_for(r.seed, "confirm", hazard, check, method, n), r.n_boot)
        w = np.array([x["width"] for x in sel], np.float64)
        row = {"hazard": hazard, "check": check, "method": method, "n": n, "events": len(sel), "units": b["groups"],
               "mean": b["estimate"], "lo": b["lo"], "hi": b["hi"],
               "median width": float(np.median(w[np.isfinite(w)])) if np.isfinite(w).any() else float("nan"),
               "unbounded": sum(1 for x in sel if x.get("unbounded"))}
        if check == "C3":
            row["mean inner loss"] = float(np.mean([x["inner_loss"] for x in sel]))
            row["inner map empty"] = sum(1 for x in sel if x["inner_empty"])
            row["labelled area between the maps"] = float(np.mean([x["between"] for x in sel]))
        out.append(row)
    return out


def covers(row: Mapping | None, level: float) -> bool | None:
    """The rule of C1 and C2: the coverage is at least the level minus RULE['drop'] and the upper end of its 95 %
    interval reaches the nominal level (the coverage is not shown to be below it). None without a row or an
    interval."""
    if row is None or not np.isfinite(row["mean"]) or not np.isfinite(row["hi"]):
        return None
    return bool(row["mean"] >= level - RULE["drop"] - 1e-12 and row["hi"] >= level - 1e-12)


def judge(summary: Sequence[Mapping], hazards: Sequence[str], s: Mapping, level: float) -> dict:
    """{check: {'state': True / False / None, 'parts': {hazard: state}, 'why'}}. A hazard with fewer than
    `min_events` events is undetermined; a check passes when it passes on every part, fails when one part fails."""
    cell = lambda h, check, method, n: next((x for x in summary if (x["hazard"], x["check"], x["method"], x["n"])
                                             == (h, check, method, n)), None)
    enough = lambda x: x is not None and x["events"] >= int(s["min_events"])
    out = {}
    for check in ("C1", "C2", "C3"):
        parts, said = {}, []
        for h in hazards:
            if check == "C1":
                cells = [cell(h, "C1", TWO, 0)]
                states = [covers(x, level) if enough(x) else None for x in cells]
                said.append(f"{h}: " + (f"coverage {cells[0]['mean']:.1%} [{cells[0]['lo']:.1%}, {cells[0]['hi']:.1%}] "
                                        f"of {cells[0]['events']} events in {cells[0]['units']} units, median width "
                                        f"{cells[0]['median width']:.2f}" if cells[0] else "no row"))
            elif check == "C2":
                cells = [cell(h, "C2", m, int(n)) for m in C2_METHODS for n in s["budgets"]]
                states = [covers(x, level) if enough(x) else None for x in cells]
                said.append(f"{h}: " + "; ".join(f"{x['method']} n = {x['n']}: {x['mean']:.1%} "
                                                 f"[{x['lo']:.1%}, {x['hi']:.1%}], half-width {x['median width']:.2f}"
                                                 for x in cells if x))
            else:
                cells = [cell(h, "C3", OUTER, 0)]
                states = [bool(x["mean"] <= RULE["outer_limit"] + 1e-12) if enough(x) and np.isfinite(x["mean"])
                          else None for x in cells]
                said.append(f"{h}: " + (f"mean outer loss {cells[0]['mean']:.3f} [{cells[0]['lo']:.3f}, "
                                        f"{cells[0]['hi']:.3f}], inner map empty for {cells[0]['inner map empty']} of "
                                        f"{cells[0]['events']} events" if cells[0] else "no row"))
            parts[h] = False if any(v is False for v in states) else None if any(v is None for v in states) else True
        vals = list(parts.values())
        state = False if any(v is False for v in vals) else None if (not vals or any(v is None for v in vals)) else True
        out[check] = {"state": state, "parts": parts, "why": "; ".join(said)}
    return out


def word(r: R12, state: bool | None) -> str:
    text = "undetermined" if state is None else "pass" if state else "fail"
    return f"indicative_{text}" if r.indicative else text


# ------------------------------------------------------------------------------------------- the stage
def run(r: R12, out: Path) -> dict:
    s = settings(r)
    home = folder(r)
    pending = [h for h in s["parts"] if not (home / f"DONE_{h}.json").is_file()]
    record = read_json_or(home / "registration.json", None) or {}
    reg_sha = sha256_file(home / "registration.json") if (home / "registration.json").is_file() else ""
    reg = None
    if pending:                                            # only a part that is not done needs the opt-in and the check
        if not bool(s["read"]):
            raise MissingInput("the confirmation read is not asked for: register it (python -m obsflood r12 register) "
                               "and run this stage with --set r12.confirm.read=true (docs/dev/R14_SPEC.md section 5)")
        try:
            reg, record = verify(r, s)
        except ConfirmError as exc:
            raise DataProblem(str(exc)) from None
        reg_sha = reg.sha256
    # a finished read is reported at the level it was registered with, whatever the configuration says later
    level = float(record.get("level", r.setting("units", {}).get("level", 0.9)))
    rows, infos, states, read_under = [], {}, {}, {}
    for hazard in s["parts"]:
        done, stored = home / f"DONE_{hazard}.json", home / f"rows_{hazard}.json"
        if done.is_file():
            mark = read_json(done)
            if sha256_file(stored) != mark.get("rows_sha256"):
                raise DataProblem(f"the stored rows of {hazard} differ from the digest in its marker")
            got = read_json(stored)
            rows += got["rows"]
            infos[hazard] = got["info"]
            states[hazard] = "read earlier; the stored rows are reported"
            read_under[hazard] = mark.get("registration_sha256")
            log.info(f"confirm ({hazard}): the read is done ({mark.get('time')}); nothing is opened again")
            continue
        try:
            attempt = claim(r, hazard, reg.sha256)
        except ConfirmError as exc:
            raise DataProblem(str(exc)) from None
        log.warning(f"confirm ({hazard}): the protected events are opened now (attempt {attempt}, registration "
                    f"{reg.sha256[:12]})")
        got = part(r, s, hazard, reg, level)
        got["info"]["attempts"] = attempt
        got["info"]["superseded registrations"] = len(list(home.glob("superseded_[0-9]*.json"))) \
            - len(list(home.glob("superseded_*_STARTED_*.json")))
        write_json(stored, got)
        write_json(done, {"time": now_iso(), "registration_sha256": reg.sha256, "part": hazard,
                          "rows_sha256": sha256_file(stored)})
        rows += got["rows"]
        infos[hazard] = got["info"]
        states[hazard] = "read now"
        read_under[hazard] = reg.sha256
    summary = summarise(r, rows)
    verdicts = judge(summary, list(s["parts"]), s, level)
    write_csv(out / "events.csv", rows)
    write_csv(out / "summary.csv", summary)
    write_json(out / "info.json", {"registration_sha256": reg_sha, "read_under": read_under,
                                   "commit": record.get("commit"), "registered_at": record.get("registered_at"),
                                   "parts": infos, "states": states, "rule": dict(RULE), "level": level})
    for hazard, info in infos.items():
        log_table(f"confirm: {hazard} ({states[hazard]}; counts only)",
                  [{"item": k, "count": json.dumps(v) if isinstance(v, Mapping) else v} for k, v in info.items()],
                  max_width=110)
    log_table(f"confirm: the frozen intervals on the confirmation events (nominal level {level:.0%}; C1 and C2: mean "
              "= coverage, width relative to the predicted area + 1 pixel, for C2 the half-width; C3: mean = outer "
              "loss; interval: 95 % bootstrap over units)", summary, max_width=40)
    checks = {c: {"verdict": word(r, v["state"]), "why": v["why"]} for c, v in verdicts.items()}
    for c, v in checks.items():
        log.info(f"confirm: {c}: {v['verdict']}: {v['why']}")
    primary = verdicts["C1"]["state"]
    why = "; ".join(f"{c} {v['verdict']}" for c, v in checks.items()) + f"; C1: {verdicts['C1']['why']}"
    return {"verdict": word(r, primary), "why": why, "checks": checks, "level": level, "parts": infos,
            "states": states, "registration_sha256": reg_sha,
            "stamp": hashlib.sha256(json.dumps(summary, sort_keys=True, default=str).encode()).hexdigest()[:16]}
