"""Label-free population and confirmation-scope selection for the paper guard.

These helpers operate on frozen manifests and splits, without decoding labels.
"""


from __future__ import annotations


import time


from collections import Counter, defaultdict


from pathlib import Path


from typing import Iterable, Mapping, Sequence


from ..config import ConfigError, get


from ..console import banner, get_logger, log_table, stage


from ..schema import DATASETS, DRY, NEW, OLD, ROLES, UNKNOWN, WATER, dataset_of


from . import common as C


STAGE = "roles"


SEAL_UNITS = ("cluster", "event")


SEAL_DEFAULTS = {"unit": "cluster", "folds": [2, 3, 4], "datasets": ["geoid", "impactmesh"]}


SEALED_ROLES = ("T1", "T2", "QUARANTINE")         # roles whose tiles are counted only (as the measurement seal)


GROUPS = ("all", "pilot", "seal", "reserved", "rest")


SIZE_BINS = ((1, 1, "1"), (2, 5, "2-5"), (6, 20, "6-20"), (21, None, ">20"))


POST_DATE = ("known", "approximate", "unknown")


PENDING_SEALED = "pending (sealed)"


NOT_COMPUTED = "n/a"


OUTPUTS = ("roles_counts.csv", "roles_by_cluster_size.csv", "roles_by_time.csv", "confirmation_scope.json",
           "target_contracts.csv", "missing_rules.json")


COUNT_COLUMNS = ("dataset", "role", "group", "tiles", "events", "clusters", "codes")


SIZE_COLUMNS = ("dataset", "role", "group", "size_bin", "multi_dataset", "clusters", "tiles")


TIME_COLUMNS = ("dataset", "role", "group", "post_date", "timing", "tiles")


CONTRACT_COLUMNS = ("kind", "dataset", "asserts", "label_source", "tiles", "code", "value", "contract", "w_t", "b_h",
                    "status", "protocol_target", "target_time", "baseline", "timing_source", "dry_trust")


def _log(log=None):
    return log or get_logger("measure")


def seal_settings(cfg: Mapping, unit: str | None = None) -> dict:
    """measure.seal {unit, folds, datasets}, validated; `unit` overrides the configured one."""
    unit = str(unit or C.setting(cfg, "seal.unit", SEAL_DEFAULTS["unit"]) or SEAL_DEFAULTS["unit"])
    if unit not in SEAL_UNITS:
        raise ConfigError(f"measure.seal.unit must be one of {SEAL_UNITS}, got {unit!r}")
    folds = C.setting(cfg, "seal.folds", SEAL_DEFAULTS["folds"])
    datasets = C.setting(cfg, "seal.datasets", SEAL_DEFAULTS["datasets"])
    try:
        folds = sorted({int(f) for f in (folds or [])})
    except (TypeError, ValueError):
        raise ConfigError(f"measure.seal.folds must be fold numbers, got {folds!r}") from None
    datasets = sorted({str(d) for d in (datasets or [])})
    unknown = [d for d in datasets if d not in DATASETS]
    if unknown:
        raise ConfigError(f"measure.seal.datasets: unknown dataset(s) {unknown}")
    return {"unit": unit, "folds": folds, "datasets": datasets}


def pilot_set(freeze) -> list[str]:
    """Every pilot tile of any role (outside an active reserve): the tiles whose labels the pilot reads."""
    return freeze.tiles(None, "pilot")


def confirmation_sets(freeze, settings: Mapping) -> dict:
    """The candidate and confirmation sets of measure.seal (seal_settings):
    {'candidates': {tile: fold} (DEV test tiles of the folds and datasets), 'event': set, 'cluster': set,
     'folds_missing': [folds the frozen split lacks], 'pilot': list}.
    'event': candidates whose event holds no pilot tile; 'cluster': candidates whose dependence cluster holds none."""
    wanted = set(settings["datasets"])
    available = {str(k) for k in (freeze.split.get("folds") or {})}
    candidates: dict[str, int] = {}
    missing = []
    for k in settings["folds"]:
        if str(k) not in available:
            missing.append(int(k))
            continue
        for tile in freeze.partition(f"f{k}", "dev")["test"]:
            if dataset_of(tile) in wanted:
                candidates.setdefault(tile, int(k))
    pilot = pilot_set(freeze)
    pilot_events = {C.event_of(freeze, t) for t in pilot}
    pilot_clusters = {C.cluster_of(freeze, t) for t in pilot}
    event = {t for t in candidates if C.event_of(freeze, t) not in pilot_events}
    cluster = {t for t in candidates if C.cluster_of(freeze, t) not in pilot_clusters}
    return {"candidates": candidates, "event": event, "cluster": cluster, "folds_missing": missing, "pilot": pilot}


def confirmation_tiles(ctx, unit: str | None = None) -> list[str]:
    """The confirmation tiles of measure.seal under `unit` ('cluster' | 'event'; default measure.seal.unit), sorted.
    The ids are sealed: callers never write or log them."""
    settings = seal_settings(ctx.cfg, unit)
    return sorted(confirmation_sets(ctx.freeze, settings)[settings["unit"]])


def emsr_code(row: Mapping) -> str:
    """The normalised EMSR code of a manifest row ('' when none or unreadable)."""
    raw = str((row or {}).get("emsr") or "").strip()
    if not raw:
        return ""
    from ..labels.cems import normalise_code
    try:
        return normalise_code(raw)
    except ValueError:
        return ""


def population(freeze, tiles: Iterable[str]) -> dict:
    """{'tiles', 'events', 'clusters', 'codes'} of a tile set (counts only)."""
    tiles = list(tiles)
    by_id = freeze.manifest_by_id
    codes = {emsr_code(by_id.get(t) or {}) for t in tiles} - {""}
    return {"tiles": len(tiles), "events": len({C.event_of(freeze, t) for t in tiles}),
            "clusters": len({C.cluster_of(freeze, t) for t in tiles}), "codes": len(codes)}


def populations(freeze, tiles: Iterable[str], datasets: Sequence[str] = ()) -> dict:
    """{dataset: population} for `datasets` (zeros when absent) and every dataset present, plus 'total'."""
    groups: dict[str, list[str]] = {d: [] for d in datasets}
    tiles = list(tiles)
    for t in tiles:
        groups.setdefault(dataset_of(t), []).append(t)
    out = {d: population(freeze, groups[d]) for d in sorted(groups)}
    out["total"] = population(freeze, tiles)
    return out


def confirmation_counts(ctx, settings: Mapping | None = None) -> dict:
    """Counts of the confirmation set under both rules (no id): per dataset tiles, events, clusters and EMSR codes of
    the candidates, the event-level and the cluster-level set, the tiles the cluster rule drops (in the event set,
    not in the cluster set) and those only the cluster rule keeps (an event split over clusters), per fold; the
    EMSR codes of each set that pilot tiles share; the pilot the rules are measured against."""
    settings = dict(settings or seal_settings(ctx.cfg))
    return counts_of(ctx.freeze, settings, confirmation_sets(ctx.freeze, settings))


def counts_of(freeze, settings: Mapping, sets: Mapping) -> dict:
    """confirmation_counts of already computed confirmation_sets."""
    datasets = settings["datasets"]
    candidates = sets["candidates"]
    dropped = sets["event"] - sets["cluster"]
    kept_only = sets["cluster"] - sets["event"]
    pilot_codes = {emsr_code(freeze.manifest_by_id.get(t) or {}) for t in sets["pilot"]} - {""}

    def shared(tiles) -> int:
        return len(({emsr_code(freeze.manifest_by_id.get(t) or {}) for t in tiles} - {""}) & pilot_codes)

    def per_fold(tiles) -> dict:
        out: dict[str, dict[str, int]] = {}
        for k in settings["folds"]:
            sel = [t for t in tiles if candidates.get(t) == k]
            out[str(k)] = {d: sum(dataset_of(t) == d for t in sel) for d in datasets} | {"total": len(sel)}
        return out
    return {
        "schema": "obsflood.confirmation_scope",
        "unit": settings["unit"], "folds": list(settings["folds"]), "datasets": list(datasets),
        "folds_missing": sets["folds_missing"],
        "rules": {"event": "DEV test tiles of the folds and datasets whose event holds no pilot tile",
                  "cluster": "DEV test tiles of the folds and datasets whose dependence cluster holds no pilot tile",
                  "pilot": "every pilot tile of any role outside an active reserve"},
        "pilot": population(freeze, sets["pilot"]),
        "candidates": populations(freeze, candidates, datasets),
        "event": populations(freeze, sets["event"], datasets),
        "cluster": populations(freeze, sets["cluster"], datasets),
        "selected": settings["unit"],
        "dropped_by_cluster_rule": populations(freeze, dropped, datasets),
        "kept_only_by_cluster_rule": populations(freeze, kept_only, datasets),
        "codes_shared_with_pilot": {"event": shared(sets["event"]), "cluster": shared(sets["cluster"])},
        "by_fold": {"candidates": per_fold(candidates), "event": per_fold(sets["event"]),
                    "cluster": per_fold(sets["cluster"])},
        "freeze_id": getattr(freeze, "freeze_id", None),
    }


def _folds(values) -> list:
    try:
        return sorted(int(f) for f in values)
    except (TypeError, ValueError):
        return [str(f) for f in values]


def written_scope(ctx, freeze, settings: Mapping, computed: Iterable[str]) -> tuple[set, dict]:
    """(the 'seal' group's tiles, the record summary). The group is the tiles of the written scope record
    (obsflood.measure.seal.load_scope: what the label guard and the fresh stage seal) when there is one, else the
    computed confirmation set. The summary (counts only, no id): {record: absent | present | malformed | unavailable,
    group: record | computed, tiles, clusters, codes, unit, folds, datasets, by_dataset (the record's population per
    dataset), excluded (the record's 'excluded' block, the exclusion rule and its counts; only when it has one),
    outside_dev (record tiles that are no DEV tile of this freeze), freeze_matches, matches_computed, differs: [fields
    of unit, folds, datasets, sha256, freeze_id that differ from the computed record], error}. A record with an
    exclusion rule is compared with the computed set under that rule, applied to the current store
    (obsflood.measure.seal.apply_exclusion: store.has only, label-free)."""
    computed = set(computed)
    out: dict = {"record": "absent", "group": "computed"}
    try:
        from . import seal as S
    except Exception as error:  # noqa: BLE001 - a broken seal module is reported, never raised
        return computed, {**out, "record": "unavailable",
                          "error": f"obsflood.measure.seal: {type(error).__name__}: {error}"[:300]}
    try:
        scope = S.load_scope(ctx.corpus_root)
    except Exception as error:  # noqa: BLE001 - ScopeError (fail closed in the guard): reported here
        return computed, {**out, "record": "malformed", "error": f"{type(error).__name__}: {error}"[:300]}
    if scope is None:
        return computed, out
    kept, _ = S.apply_exclusion(ctx, computed, scope.excluded, settings["datasets"])
    expected = S.scope_record(freeze, kept, settings)
    written = {"unit": scope.unit, "folds": _folds(scope.folds), "datasets": sorted(scope.datasets),
               "sha256": scope.sha256, "freeze_id": scope.freeze_id}
    wanted = {"unit": expected["unit"], "folds": _folds(expected["folds"]), "datasets": sorted(expected["datasets"]),
              "sha256": expected["sha256"], "freeze_id": expected["freeze_id"]}
    differs = [k for k in wanted if written[k] != wanted[k]]
    dev = {t for t, r in freeze.roles.items() if r == "DEV"}
    pops = populations(freeze, scope.tiles, written["datasets"])
    return set(scope.tiles), {
        "record": "present", "group": "record", "tiles": len(scope.tiles), "clusters": len(scope.clusters),
        "codes": len(scope.codes), "unit": scope.unit, "folds": written["folds"], "datasets": written["datasets"],
        "by_dataset": {d: v for d, v in pops.items() if d != "total"},
        **({"excluded": dict(scope.excluded)} if scope.excluded is not None else {}),
        "outside_dev": len(set(scope.tiles) - dev), "freeze_matches": scope.freeze_id == wanted["freeze_id"],
        "matches_computed": not differs, "differs": differs}


def role_order(roles: Iterable[str]) -> list[str]:
    roles = set(roles)
    return [r for r in ROLES if r in roles] + sorted(roles - set(ROLES))


def tile_groups(freeze, seal: Iterable[str]) -> dict[str, str]:
    """{tile: group} over every tile of the split: reserved, pilot, seal (DEV only) or rest."""
    seal = set(seal)
    reserved = set(getattr(freeze, "reserved", ()) or ())
    pilot = set(getattr(freeze, "pilot", ()) or ())
    out = {}
    for tile, role in freeze.roles.items():
        if tile in reserved:
            out[tile] = "reserved"
        elif tile in pilot:
            out[tile] = "pilot"
        elif role == "DEV" and tile in seal:
            out[tile] = "seal"
        else:
            out[tile] = "rest"
    return out


CODES = (("D", DRY), ("O", OLD), ("N", NEW), ("W", WATER), ("U", UNKNOWN))


CONTRACT = {"D": ("1 - W_t", "0", "-", "defined"),
            "O": ("O = W_t * B_h", "1", "1", "defined"),
            "N": ("N = W_t * (1 - B_h)", "1", "0", "defined"),
            "W": ("W_t (age unasserted: O or N)", "1", "?", "water_only"),
            "U": ("none", "?", "?", "unknown")}


CONTRACT_DW = {"O": ("W_t (O read as W: the protocol asserts no age)", "1", "?", "read_as_W"),
               "N": ("W_t (N read as W: the protocol asserts no age)", "1", "?", "read_as_W")}


CEMS_TIME = "the CEMS image time (tables/provenance.csv image_time of the product with the most flood pixels)"


CEMS_TIMING = "CEMS provenance class (tables/provenance.csv), not the S1 pass"


PASS_TIMING = "unified post_offset_days when the post date is exact; approximate dates give unknown"


PROTOCOLS: dict[str, dict] = {
    "sar_expert": {
        "target_time": "the labelled S1 image (the dataset's post image; no row records its date: post date = flood "
                       "date)",
        "timing_source": PASS_TIMING, "baseline": "B_h = water of the dataset's pre-event S1 images",
        "dry_trust": "D not trusted in the hidden stratum under canopy or built-up",
        "D": "no water the labelled S1 image shows (water hidden from the SAR is labelled D)",
        "O": "water the labelled S1 image and the pre-event images show",
        "N": "water the labelled S1 image shows and the pre-event images do not (SAR-visible part of W_t only)",
        "W": "not written by this protocol", "U": "invalid data"},
    "cems_mixed": {
        "target_time": CEMS_TIME, "timing_source": CEMS_TIMING,
        "baseline": "B_h = CEMS reference / hydrography water",
        "dry_trust": "",
        "D": "inside the CEMS product AOI, not flood",
        "O": "CEMS reference / hydrography water",
        "N": "E or T: the CEMS observed-event extent over the product's images (interval-ever-flooded) with flood "
             "traces, mixed sensors",
        "W": "not written by this protocol", "U": "outside the product AOI or nodata"},
    "optical_mixed": {
        "target_time": CEMS_TIME, "timing_source": CEMS_TIMING,
        "baseline": "B_h = CEMS reference / hydrography water",
        "dry_trust": "",
        "D": "inside the CEMS product AOI, not flood",
        "O": "CEMS reference / hydrography water",
        "N": "E or T of the CEMS product (optical or SAR source; flood traces included)",
        "W": "not written by this protocol", "U": "outside the product AOI, clouds or nodata"},
    "s1_side": {
        "target_time": "the S1 image of the C2S-MS pair (date from the S1 chip name)",
        "timing_source": PASS_TIMING, "baseline": "none (DW: no baseline asserted)",
        "dry_trust": "D not trusted in the hidden stratum under canopy or built-up",
        "D": "no water dark in the S1 image",
        "O": "read as W", "N": "read as W",
        "W": "W_t: water dark in the S1 image (label_alt: the S2 side of the pair)", "U": "nodata"},
    "hand": {
        "target_time": "the image the hand label was drawn on (official metadata date, else the STAC catalogue date)",
        "timing_source": PASS_TIMING, "baseline": "none (DW: no baseline asserted)", "dry_trust": "",
        "D": "no water the annotator saw", "O": "read as W", "N": "read as W",
        "W": "W_t: every water the annotator saw (permanent and flood)", "U": "nodata"},
    "gf_annotation": {
        "target_time": "the GF-3 image (events table or GeoTIFF date tag)",
        "timing_source": PASS_TIMING, "baseline": "none (DW: no baseline asserted)", "dry_trust": "",
        "D": "no water annotated", "O": "read as W", "N": "read as W",
        "W": "W_t: water annotated on the GF-3 image", "U": "nodata"},
}


UNKNOWN_PROTOCOL = {"target_time": "unknown protocol", "timing_source": "unknown", "baseline": "unknown",
                    "dry_trust": "", **{code: "unknown protocol" for code, _ in CODES}}


DEFINITIONS = (
    ("W_t", "water at the target time t (the time the label's evidence describes)"),
    ("B_h", "the declared baseline water h (old / reference water: pre-event, permanent or seasonal, per protocol)"),
    ("N", "new water: N = W_t * (1 - B_h)"),
    ("O", "old water: O = W_t * B_h"),
    ("E", "interval-ever-flooded: the maximum of N_t over the product's observation interval [u, v] (new water at "
          "any time of it, not one instant; baseline water is never E)"),
    ("T", "flood trace: evidence that water was present (debris, wet soil, damage) where none stands at the image "
          "time"),
)


REFERENCE_ROWS = (
    ("outside", C.REF_OUTSIDE, "none: outside every CEMS product AOI", "?", "?", "unknown",
     "never counted as dry; its own reference axis code"),
    ("flood", C.REF_FLOOD, "E or T (asbuilt); E (asbuilt_trace and every *_trace candidate: traces masked)", "1", "?",
     "defined", "observed-event polygons of the product(s)"),
    ("hydro", C.REF_HYDRO, "B_h (reference / hydrography water)", "?", "1", "defined",
     "hydrography and normal water of the product"),
    ("aoi", C.REF_AOI, "1 - (E or T) inside the product AOI", "0", "-", "defined", "AOI, not flood"),
)


CONDITIONS = {
    "zero_denominator": "a rate or share whose denominator holds no pixel (or a cluster below measure.min_px)",
    "nan": "a non-finite value: d' undefined, a NaN post or archive frame, a NaN dB value",
    "code_255": "the 255 codes: label U, observe tier / evid outside the valid post or with d' undefined, the "
                "unknown levels of hand / geom / stab / contrast / r3, a nodata prediction level (-1)",
    "outside_aoi": "reference code 0: the pixel lies outside every CEMS product AOI of the tile",
    "zero_valid_frames": "a pixel without a usable archive frame (stats_depth 0, or fewer than "
                         "inputs.s1.min_archive_frames)",
}


INFERENCE_RULES = {
    "zero_denominator": "an estimand without an estimate (estimable false, no finite estimate, or fewer clusters than "
                        "the family's min_clusters) is not_estimable; it stays in its fixed Holm family with p = 1 "
                        "(never rejected), so the family size m does not shrink",
    "nan": "None / NaN / infinite cluster values are dropped and counted ('dropped'); a missing p-value counts as "
           "p = 1 in its family; a zero-variance cluster-mean test gives the interval at the mean and p = 0 when the "
           "mean is > 0, else p = 1, and stays estimable; fewer than 2 clusters (3 for the wild bootstrap-t): no "
           "interval and no p-value, not_estimable",
    "code_255": "not applicable (works on estimates)", "outside_aoi": "not applicable",
    "zero_valid_frames": "not applicable",
}
