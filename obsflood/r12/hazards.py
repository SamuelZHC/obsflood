"""Stage `hazards`: burned area as a second hazard. Builds the chip set of the fire scope and its linked groups.

Real runs read the ImpactMesh-Fire download at `paths.obsflood.impactmesh_fire` (obsflood/chips/fire.py has the
layout and the chip definition). The train and val parts are read by default; the official test part (which holds
the hold-out events) only with `r12.open.official_test`, after a ledger record. Events are the activations; the
official split of a chip is kept in its `split` column and is not used for the folds of the round, which are folds
over whole linked groups like those of the flood corpus. Synthetic runs build the synthetic burned-area world.

The stage writes groups.json (core.audit.linked_groups on the set) into its folder, which is where the fire scope
looks for it, the table of events and a few chip maps.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..chips import fire as FC
from ..console import get_logger, log_table, progress
from ..core import audit
from ..core.run import set_stamp
from ..io import write_csv, write_json
from ..learn import data as LD
from . import viz
from .core import IGNORE, MissingInput, R12, fire_scope, hashed_subset

log = get_logger("r12")
DEFAULTS = {"set": "fire_s1", "folds": 3, "recipe": {}, "post_step": "post_event", "change_scale_db": 1.5,
            "max_chips_per_event": 256, "min_valid": 0.2, "seed": 0, "maps": 4, "synthetic_world": {}}
QUICK = {"max_chips_per_event": 96, "set": "fire_s1_quick"}     # its own set: the full one is never overwritten
SYNTHETIC = {"folds": 3, "maps": 2, "synthetic_world": {"size": 48, "events": 9, "chips_per_event": 8}}
REMEDY = ("download ImpactMesh-Fire (split/*, {train,val}/S1RTC.tar, {train,val}/MASK.tar; test/* only for the "
          "official test) and set paths.obsflood.impactmesh_fire in configs/local_paths.yaml to its folder")


def settings(r: R12) -> dict:
    return {**DEFAULTS, **dict(r.setting("hazards", {}) or {})}


def _ledger(r: R12, ids: list[str]) -> None:
    from .. import ledger
    digest = ledger.ids_digest(ids)
    done = [x for x in (ledger.entries(r.ledger, dataset=FC.DATASET, split="test") if r.ledger.is_file() else [])
            if x.get("chip_digest") == digest and x.get("purpose") == "r12 hazards"]
    if not done:
        ledger.append(r.ledger, dataset=FC.DATASET, split="test", purpose="r12 hazards", ids=ids,
                      config_digest=r.digest, note="official test part (hold-out events included) read as events")
        log.warning(f"hazards: official test part of ImpactMesh-Fire opened ({len(ids)} ids); recorded in {r.ledger}")


def build(r: R12, s: dict):
    name = str(s["set"])
    if r.synthetic:
        return FC.build_synthetic(r.chips_root, name, s.get("synthetic_world") or {})
    root = r.path("impactmesh_fire")
    if root is None or not Path(root).is_dir():
        raise MissingInput(f"ImpactMesh-Fire not found ({root}): {REMEDY}")
    splits = ["train", "val"]
    if r.allowed("official_test"):
        _ledger(r, sorted(FC.read_lists(root)["test"]))
        splits.append("test")
    raw = {k: s[k] for k in FC.DEFAULTS}
    cache = (Path(r.local.cache_root) / "impactmesh_fire") if r.local is not None else None
    total = len(FC.select_ids(FC.read_lists(root), splits, int(raw["max_chips_per_event"]), int(raw["seed"])))
    log.info(f"hazards: {name}: {total} samples of the parts {splits} (about {total * 0.9 / 1024:.1f} GB of chips)")
    return FC.build(root, r.chips_root, name, raw, splits=splits, cache_dir=cache, cfg=r.cfg,
                    progress=lambda it: progress(it, desc="hazards: fire chips", unit="chip"))


def run(r: R12, out: Path, scope=None) -> dict:
    s = settings(r)
    scope = scope or fire_scope(r)
    cs = build(r, s)
    groups = audit.linked_groups(cs, dict(r.setting("audit", {}) or {}))
    write_json(out / "groups.json", groups)
    rows = []
    events = cs.events(cs.select(labelled=True))
    for event in progress(sorted(events), desc="hazards: events", unit="event", leave=False):
        burned = known = with_burn = 0
        for x in events[event]:
            lab = LD.target(cs.load(x, ["label", "valid"]), "water2")
            burned += int((lab == 1).sum())
            known += int((lab != IGNORE).sum())
            with_burn += int((lab == 1).any())
        rows.append({"event": event, "chips": len(events[event]), "chips_with_burn": with_burn,
                     "burned_share": burned / max(known, 1), "splits": " ".join(sorted({x["split"] for x in events[event]}))})
    write_csv(out / "events.csv", rows)
    usable = sum(1 for x in rows if x["chips"] >= 4 and x["chips_with_burn"] >= 2)
    log_table(f"hazards: {cs.name}", [
        {"chips": len(cs), "events": len(rows), "events with 4 chips, 2 of them burned": usable,
         "linked groups": len(groups["group_sizes"]), "located chips": sum(groups["located"].values()),
         "mean burned share": float(np.mean([x["burned_share"] for x in rows]))}], max_width=110)
    viz.histogram({"events": [x["chips"] for x in rows]}, out / "chips_per_event", xlabel="chips per event",
                  title="Burned area: chips per event")
    viz.histogram({"events": [100 * x["burned_share"] for x in rows]}, out / "burned_share",
                  xlabel="burned share of the labelled pixels (%)", title="Burned area: label share per event")
    with_burn = [x["chip_id"] for x in cs.rows if x["has_label"]]
    for i, cid in enumerate(hashed_subset(with_burn, int(s["maps"]), int(s["seed"]))):
        chip = cs.load(cid)
        sar = np.asarray(chip["sar"], np.float32)
        lab = LD.target(chip, "water2")
        viz.map_panels([("after (VV, VH, VV - VH)", viz.sar_composite(sar[0], sar[1]), "rgb"),
                        ("before", viz.sar_composite(sar[2], sar[3]), "rgb"),
                        ("change in VH (dB)", sar[3] - sar[1], "signed"),
                        ("burned area label", lab, "mask")],
                       out / f"chip_{i}", title=str(cid))
    if len(groups["group_sizes"]) < scope.k:
        raise MissingInput(f"{cs.name}: {len(groups['group_sizes'])} linked groups for {scope.k} folds")
    return {"status": "done", "why": f"{cs.name}: {len(cs)} chips of {len(rows)} events in "
                                     f"{len(groups['group_sizes'])} linked groups; {usable} events with at least 4 chips, 2 of them burned",
            "set": cs.name, "chips": len(cs), "events": len(rows), "usable_events": usable,
            "groups": len(groups["group_sizes"]), "splits": cs.info.get("splits"), "stamp": set_stamp(cs)}
