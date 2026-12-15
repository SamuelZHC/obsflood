"""Stage `sealed` (B5, inventory only): how many sealed tiles already carry the processed radar layers?

The pilot does not open the sealed events; the one read of them needs its own contract. This stage only counts, and
it is written so that it cannot read a label:

  - which tiles are sealed comes from two label-free records: the frozen split (`split.csv` of the freeze: the roles
    T1 and T2, the sealed confirmatory tests) and the scope record of the measurement seal
    (`<corpus_root>/access/measurement_seal.json`, a JSON list of tiles checked against its own digest);
  - whether a tile carries a layer is answered by the existence of the layer's file (`Path.is_file`); no file of a
    tile is opened, and the only layers asked about are the radar layers `native` (the warped backscatter) and
    `unified` (the processed archive), never `labels` nor a reference layer (the stage refuses any layer name the
    tile store guards);
  - no identifier of a sealed tile or event is logged, written or returned: only counts per dataset.

Not counted, and reported as unavailable with this reason: the confirmation candidates the store computes beyond
the scope record and the tiles its exclusion rule left out. Listing them runs the rules of obsflood.measure.seal over
the frozen manifest; that code is documented as label-free, but this stage does not run what it has not itself
restricted to file names and the two records above.

In synthetic mode, or without a frozen corpus, there is nothing to count and the stage is skipped with the reason.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from ..console import get_logger, log_table
from ..io import write_csv
from .core import DataProblem, MissingInput, R12

log = get_logger("r12")
DEFAULTS: dict = {}
SEALED_ROLES = ("T1", "T2")
RADAR_LAYERS = ("native", "unified")


def layer_exists(store, tile: str, layer: str) -> bool:
    """Whether the file of a radar layer of a tile exists. Only a path is built and tested: nothing is opened."""
    from ..store import MEASURE_LAYERS
    if layer not in RADAR_LAYERS or layer == "labels" or layer in MEASURE_LAYERS:
        raise ValueError(f"the inventory may only ask about the radar layers {RADAR_LAYERS}, not {layer!r}")
    dataset, key = tile.split("/", 1)
    return (Path(store.tiles_root) / dataset / key / f"{layer}.npz").is_file()


def inventory(store, tiles) -> list:
    """Counts per dataset of the given tiles and of those carrying each radar layer (no identifier is kept)."""
    total, native, unified, both = Counter(), Counter(), Counter(), Counter()
    for tile in tiles:
        dataset = tile.split("/", 1)[0]
        has_native, has_unified = layer_exists(store, tile, "native"), layer_exists(store, tile, "unified")
        total[dataset] += 1
        native[dataset] += int(has_native)
        unified[dataset] += int(has_unified)
        both[dataset] += int(has_native and has_unified)
    return [{"dataset": d, "sealed_tiles": total[d], "with_native": native[d], "with_unified": unified[d],
             "with_both": both[d]} for d in sorted(total)]


def run(r: R12, out: Path) -> dict:
    r.stage_settings("sealed", DEFAULTS)
    if r.synthetic:
        raise MissingInput("synthetic mode has no sealed corpus: the inventory of gate B5 runs on the real corpus only")
    if r.corpus is None:
        raise MissingInput("no frozen corpus (configs/local_paths.yaml corpus_root with a freeze), so no sealed tile "
                           "can be counted: " + str(r.extra.get("corpus_error", "unknown reason")))
    store, freeze = r.corpus
    roles = dict(freeze.roles)
    if not roles:
        raise DataProblem("the frozen split lists no tile")
    by_role = {t for t, role in roles.items() if role in SEALED_ROLES}
    rows = [{"sealed_by": "frozen split (roles T1, T2)", **x} for x in inventory(store, sorted(by_role))]
    record = freeze.measure_seal                       # the JSON scope record, or None; a malformed one raises
    seal_note = "no scope record of the measurement seal"
    if record is not None:
        extra = sorted(set(record.tiles) - by_role)
        rows += [{"sealed_by": "measurement seal (scope record)", **x} for x in inventory(store, extra)]
        seal_note = f"measurement seal: {len(extra)} further tiles in its scope record"
    unavailable = ("confirmation candidates outside the scope record and the tiles its exclusion rule left out: not "
                   "counted (listing them runs code this stage has not restricted to file names and records)")
    write_csv(out / "inventory.csv", rows)
    if rows:
        log_table("sealed: sealed tiles and the radar layers they already carry (counts only; no label layer is "
                  "touched)", rows, max_width=60)
    else:
        log.info("sealed: the frozen split and the scope record list no sealed tile")
    log.info(f"sealed: {unavailable}")
    tiles = sum(x["sealed_tiles"] for x in rows)
    ready = sum(x["with_unified"] for x in rows)
    return {"verdict": r.reported(),
            "why": f"{tiles} sealed tiles in {len({x['dataset'] for x in rows})} datasets, {ready} of them with the "
                   f"processed radar layer (unified), {sum(x['with_native'] for x in rows)} with the native layer; "
                   f"{seal_note}; nothing read, no label layer touched",
            "inventory": rows, "sealed_tiles": tiles, "with_unified": ready, "unavailable": unavailable,
            "stamp": f"{tiles}|{ready}"}
