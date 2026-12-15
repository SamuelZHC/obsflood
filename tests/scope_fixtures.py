"""A hand-built frozen manifest for the confirmation-scope tests (obsflood/measure/scope.py): DEV tiles of geoid and
impactmesh in the test part of fold 0, some in the pilot and some not, including a held-out impactmesh event that shares
a dependence cluster with a pilot event (the event rule keeps it, the cluster rule drops it) and a geoid event whose
cluster holds a pilot Kuro Siwo tile (the same); T1, QUARANTINE and COMPARE tiles; no store layer (write_labels: a
tiny raw label file for every DEV tile, the synthetic raw label source of obsflood.measure.rawlabels that the seal's
scope record freezes; nothing decodes it before the registered read).

Expected sets (measure.seal folds [0], datasets [geoid, impactmesh]) are spelled out below so the tests read as the
rule: candidates are the DEV test tiles of fold 0 of those datasets; the event rule keeps those whose event holds no
pilot tile; the cluster rule those whose cluster holds none."""
from __future__ import annotations

from pathlib import Path

from data_fixtures import local_paths
from helpers import freeze_from, manifest_row
from obsflood.config import load_config
from obsflood.runtime import Context

# tile: (event, emsr, cluster, role, fold, pilot, label_source)
TILES = {
    # impactmesh pilot event, cluster clu_alpha
    "impactmesh/EMSR11_0": ("impactmesh:EMSR11", "EMSR11", "clu_alpha", "DEV", 0, True, "cems_mixed"),
    "impactmesh/EMSR11_1": ("impactmesh:EMSR11", "EMSR11", "clu_alpha", "DEV", 0, True, "cems_mixed"),
    # held-out impactmesh event in the pilot event's cluster: event rule yes, cluster rule no
    "impactmesh/EMSR12_0": ("impactmesh:EMSR12", "EMSR12", "clu_alpha", "DEV", 0, False, "cems_mixed"),
    "impactmesh/EMSR12_1": ("impactmesh:EMSR12", "EMSR12", "clu_alpha", "DEV", 0, False, "cems_mixed"),
    "impactmesh/EMSR12_2": ("impactmesh:EMSR12", "EMSR12", "clu_alpha", "DEV", 0, False, "cems_mixed"),
    # held-out impactmesh event in its own cluster: both rules
    "impactmesh/EMSR13_0": ("impactmesh:EMSR13", "EMSR13", "clu_bravo", "DEV", 0, False, "cems_mixed"),
    "impactmesh/EMSR13_1": ("impactmesh:EMSR13", "EMSR13", "clu_bravo", "DEV", 0, False, "cems_mixed"),
    # geoid event partly in the pilot: neither rule
    "geoid/EMSR21-a_0": ("geoid:EMSR21", "EMSR21", "clu_charlie", "DEV", 0, True, "optical_mixed"),
    "geoid/EMSR21-a_1": ("geoid:EMSR21", "EMSR21", "clu_charlie", "DEV", 0, False, "optical_mixed"),
    # geoid held-out event of fold 1 (not a seal fold): neither rule
    "geoid/EMSR22-a_0": ("geoid:EMSR22", "EMSR22", "clu_delta", "DEV", 1, False, "optical_mixed"),
    "geoid/EMSR22-a_1": ("geoid:EMSR22", "EMSR22", "clu_delta", "DEV", 1, False, "optical_mixed"),
    # geoid held-out event in its own cluster: both rules
    "geoid/EMSR23-a_0": ("geoid:EMSR23", "EMSR23", "clu_echo", "DEV", 0, False, "optical_mixed"),
    # geoid held-out event whose cluster holds a pilot Kuro Siwo tile: event rule yes, cluster rule no
    "geoid/EMSR24-a_0": ("geoid:EMSR24", "EMSR24", "clu_foxtrot", "DEV", 0, False, "optical_mixed"),
    "kurosiwo/k24_0": ("kurosiwo:24", "EMSR24", "clu_foxtrot", "DEV", 0, True, "sar_expert"),
    # kurosiwo held-out tile of fold 0: not a seal dataset
    "kurosiwo/k31_0": ("kurosiwo:31", "EMSR31", "clu_golf", "DEV", 0, False, "sar_expert"),
    "kurosiwo/k30_0": ("kurosiwo:30", "EMSR30", "clu_hotel", "DEV", 1, True, "sar_expert"),
    "c2sms/c1_0": ("c2sms:c1", "", "clu_india", "DEV", 1, True, "s1_side"),
    # sealed roles
    "geoid/EMSR901-a_0": ("geoid:EMSR901", "EMSR901", "clu_tango", "T1", -1, False, "optical_mixed"),
    "geoid/EMSR901-a_1": ("geoid:EMSR901", "EMSR901", "clu_tango", "T1", -1, False, "optical_mixed"),
    "impactmesh/EMSR902_0": ("impactmesh:EMSR902", "EMSR902", "clu_uniform", "T1", -1, False, "cems_mixed"),
    "kurosiwo/k902_0": ("kurosiwo:902", "EMSR902", "clu_uniform", "T1", -1, False, "sar_expert"),
    "impactmesh/EMSR903_0": ("impactmesh:EMSR903", "EMSR903", "clu_uniform", "QUARANTINE", -1, False, "cems_mixed"),
    # comparability
    "sen1floods11/s1_0": ("sen1floods11:Mekong", "", "clu_sierra", "COMPARE", -1, True, "hand"),
}
FOLD_TEST = {0: ["clu_alpha", "clu_bravo", "clu_charlie", "clu_echo", "clu_foxtrot", "clu_golf"],
             1: ["clu_delta", "clu_hotel", "clu_india"]}
SEAL = ["measure.seal.folds=[0]", "measure.seal.datasets=[geoid, impactmesh]",
        "measure.seal.label_source=synthetic"]            # raw label stand-ins (write_labels): no reader data here
CANDIDATES = {t for t, v in TILES.items() if v[3] == "DEV" and v[4] == 0 and t.split("/")[0] in ("geoid", "impactmesh")}
EVENT_RULE = {"impactmesh/EMSR12_0", "impactmesh/EMSR12_1", "impactmesh/EMSR12_2", "impactmesh/EMSR13_0",
              "impactmesh/EMSR13_1", "geoid/EMSR23-a_0", "geoid/EMSR24-a_0"}
CLUSTER_RULE = {"impactmesh/EMSR13_0", "impactmesh/EMSR13_1", "geoid/EMSR23-a_0"}
SEALED = {t for t, v in TILES.items() if v[3] in ("T1", "QUARANTINE")}


def build_world(root: Path):
    """(local_paths file, freeze) of the hand-built world under root."""
    corpus = Path(root) / "corpus"
    rows, roles, clusters, folds, pilot = [], {}, {}, {}, set()
    for tile, (event, emsr, cluster, role, fold, in_pilot, source) in TILES.items():
        dataset = tile.split("/")[0]
        asserts = "DW" if dataset in ("c2sms", "sen1floods11") else "DON"
        note = "post_date_source=flood_date" if dataset == "kurosiwo" else ""
        rows.append(manifest_row(tile, event=event, emsr=emsr, asserts=asserts, label_source=source,
                                 exposure="sealed" if role == "T1" else "read", note=note,
                                 post_date="" if tile == "c2sms/c1_0" else "2021-05-01"))
        roles[tile], clusters[tile], folds[tile] = role, cluster, fold
        if in_pilot:
            pilot.add(tile)
    dev_clusters = sorted({clusters[t] for t in TILES if roles[t] == "DEV"})
    split = {"params": {}, "lodo": {}, "loro": {},
             "folds": {str(k): {"test": sorted(test), "cal": [],
                                "train": sorted(set(dev_clusters) - set(test))} for k, test in FOLD_TEST.items()}}
    freeze = freeze_from(corpus, rows, roles, clusters=clusters, folds=folds, pilot=pilot, split_json=split)
    return local_paths(Path(root), corpus), freeze


def world_ctx(local: Path, *overrides: str) -> Context:
    return Context(cfg=load_config("configs/data.yaml", [*SEAL, *overrides]), local_path=str(local))


def write_labels(corpus_root: str | Path, tiles=None) -> int:
    """A tiny raw label file for `tiles` (default every DEV tile; obsflood.measure.rawlabels' synthetic layout,
    measure.seal.label_source synthetic): the raw label source the scope record freezes, which nothing decodes
    before the registered read."""
    import numpy as np

    from obsflood.measure.rawlabels import write_synthetic
    tiles = [t for t, v in TILES.items() if v[3] == "DEV"] if tiles is None else list(tiles)
    for tile in tiles:
        write_synthetic(corpus_root, tile, {"label": np.zeros((2, 2), np.uint8)}, {"synthetic": True})
    return len(tiles)
