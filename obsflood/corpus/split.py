"""Roles, folds, calibration clusters, LODO, LORO and the pilot scope; the freeze and its verification.

Roles are decided per dependency cluster (clusters.py) from the members' exposure states (exposure.py), in this order:
  * a cluster with a `sealed` member: members sealed / open / sealed_if_independent -> T1; read / comparability /
    xsensor members -> QUARANTINE (their labels were read, or they sit next to the sealed test);
  * else a cluster with `sealed_if_independent` members: when no member is read / comparability, the
    sealed_if_independent and open members -> T1 (xsensor members -> QUARANTINE); otherwise the sealed_if_independent
    members -> QUARANTINE and the others follow the next rule;
  * otherwise read / open -> DEV, comparability -> COMPARE, xsensor -> XSENSOR.
Rows marked EXCLUDED at ingest stay EXCLUDED (they still count when their cluster's role is decided).
Folds, CAL, LODO and LORO are drawn over DEV clusters with salted hashes (corpus.folds.salt), so the split is
deterministic and changes only with the salt. The frozen split.json holds no wall-clock time (the time of a split run
goes to the unfrozen side file manifest/split_run.json), so an identical re-split freezes to the same freeze id.
Nothing here reads a label.
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from ..config import CONFIG_DIR, ConfigError, get, load_config, resolve
from ..console import banner, get_logger, log_table, stage
from ..io import (atomic_write_bytes, now_iso, read_csv, read_json, read_json_or, sha256_file, write_csv,
                  write_json)
from ..schema import DATASETS, MAIN_DATASETS, MANIFEST_COLUMNS, ROLES, SPLIT_COLUMNS
from .clusters import Clusters, cluster_rows
from .exposure import is_heldout_part, load_rules
from .ingest import is_excluded, manifest_dir, note_flags

log = get_logger("corpus")
ROLE_PRIORITY = ("T1", "QUARANTINE", "DEV", "COMPARE", "XSENSOR", "EXCLUDED")
UNREAD = ("sealed", "open", "sealed_if_independent")
READ_LIKE = ("read", "comparability")
BASE_ROLE = {"read": "DEV", "open": "DEV", "comparability": "COMPARE", "xsensor": "XSENSOR"}
SPLIT_FILES = ("manifest.csv", "split.csv", "split.json", "exposure.yaml")
SPLIT_RUN = "split_run.json"                     # the time of the last split run (not frozen: never in split.json)
STRATA = ("composition", "continent", "size")


def salted(salt: str, *parts) -> int:
    """A deterministic 64-bit integer of the salt and the parts (sha256)."""
    text = "|".join([str(salt), *map(str, parts)])
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


# ------------------------------------------------------------------ roles
def cluster_roles(members: Sequence[tuple[str, str, bool]]) -> dict[str, tuple[str, str]]:
    """{tile: (role, reason)} for one cluster's (tile, exposure, excluded) members (the truth table above)."""
    exposures = {e for _, e, _ in members}
    unknown = exposures - set(BASE_ROLE) - set(UNREAD)
    if unknown:
        raise ValueError(f"unknown exposure state(s) {sorted(unknown)}")
    has_sealed = "sealed" in exposures
    has_sif = "sealed_if_independent" in exposures
    has_read = bool(exposures & set(READ_LIKE))
    out = {}
    for tile, exposure, excluded in members:
        if excluded:
            out[tile] = ("EXCLUDED", "bad metadata")
        elif has_sealed:
            out[tile] = ("T1", "sealed cluster") if exposure in UNREAD else \
                ("QUARANTINE", f"{exposure} member of a sealed cluster")
        elif has_sif and not has_read:
            out[tile] = ("T1", "independent sealed_if_independent cluster") if exposure in UNREAD else \
                ("QUARANTINE", f"{exposure} member of a T1 cluster")
        elif has_sif and exposure == "sealed_if_independent":
            out[tile] = ("QUARANTINE", "sealed_if_independent next to read members")
        else:
            out[tile] = (BASE_ROLE[exposure], exposure)
    return out


def assign_roles(rows: Sequence[Mapping], clusters: Clusters) -> tuple[dict[str, str], dict[str, str]]:
    """({tile: role}, {tile: reason}) over every cluster."""
    by_id = {r["tile_id"]: r for r in rows}
    roles, reasons = {}, {}
    for members in clusters.members.values():
        decided = cluster_roles([(t, by_id[t]["exposure"], is_excluded(by_id[t])) for t in members])
        for tile, (role, reason) in decided.items():
            roles[tile], reasons[tile] = role, reason
    return roles, reasons


def summary_role(counts: Mapping[str, int]) -> str:
    return next((r for r in ROLE_PRIORITY if counts.get(r)), "EXCLUDED")


# ------------------------------------------------------------------ DEV composition, folds, CAL
def dev_composition(rows: Sequence[Mapping], roles: Mapping[str, str], clusters: Clusters) -> dict[str, dict]:
    """{cluster: {'n', 'datasets': Counter, 'continents': Counter}} over DEV tiles (clusters with DEV tiles)."""
    comp: dict[str, dict] = {}
    for row in rows:
        tile = row["tile_id"]
        if roles[tile] != "DEV":
            continue
        entry = comp.setdefault(clusters.of[tile], {"n": 0, "datasets": Counter(), "continents": Counter()})
        entry["n"] += 1
        entry["datasets"][row["dataset"]] += 1
        entry["continents"][row.get("continent", "") or "unknown"] += 1
    return dict(sorted(comp.items()))


def assign_folds(comp: Mapping[str, dict], k: int, salt: str, strata: Iterable[str] = STRATA) -> dict[str, int]:
    """Greedy balance: clusters by size (ties salted) go to the fold minimising
    sum_d((n_fd+c_d)/T_d)^2 + sum_cont((m_fc+c_c)/M_c)^2 + ((N_f+c)/N)^2 (terms per `strata`); ties salted."""
    strata = set(strata)
    unknown = strata - set(STRATA)
    if unknown:
        raise ConfigError(f"corpus.folds.strata: unknown {sorted(unknown)} (known: {STRATA})")
    if k < 2:
        raise ConfigError("corpus.folds.k must be at least 2")
    totals_d, totals_c = Counter(), Counter()
    for entry in comp.values():
        totals_d.update(entry["datasets"])
        totals_c.update(entry["continents"])
    total = sum(e["n"] for e in comp.values()) or 1
    fold_d = [Counter() for _ in range(k)]
    fold_c = [Counter() for _ in range(k)]
    fold_n = [0] * k
    out: dict[str, int] = {}
    for cid in sorted(comp, key=lambda c: (-comp[c]["n"], salted(salt, "order", c), c)):
        entry = comp[cid]
        best = None
        for f in range(k):
            cost = 0.0
            if "composition" in strata:
                cost += sum(((fold_d[f][d] + entry["datasets"].get(d, 0)) / totals_d[d]) ** 2 for d in totals_d)
            if "continent" in strata:
                cost += sum(((fold_c[f][c] + entry["continents"].get(c, 0)) / totals_c[c]) ** 2 for c in totals_c)
            if "size" in strata:
                cost += ((fold_n[f] + entry["n"]) / total) ** 2
            key = (round(cost, 12), salted(salt, "fold", cid, f), f)
            if best is None or key < best[0]:
                best = (key, f)
        f = best[1]
        out[cid] = f
        fold_d[f].update(entry["datasets"])
        fold_c[f].update(entry["continents"])
        fold_n[f] += entry["n"]
    return out


def select_cal(pool: Iterable[str], comp: Mapping[str, dict], *, fraction: float, salt: str, tag: str,
               max_fraction: float | None = None) -> list[str]:
    """CAL clusters among the training pool: in salted order, add a cluster while any dataset it holds is below
    `fraction` of that dataset's training tiles; stop when every dataset is reached. A cluster that would push every
    short dataset it holds above `max_fraction` waits for a second pass (used only if a dataset is still short). A
    cluster that would take the last training tiles of a dataset it holds is never moved to CAL."""
    pool = list(pool)
    if fraction <= 0 or not pool:
        return []
    train = Counter()
    for cid in pool:
        train.update(comp[cid]["datasets"])
    target = {d: fraction * n for d, n in train.items() if n > 0}
    cap = {d: max_fraction * n for d, n in train.items()} if max_fraction and max_fraction > fraction else None
    have: Counter = Counter()
    chosen: list[str] = []

    def short(d: str) -> bool:
        return have[d] < target.get(d, 0)

    def drains(cid: str) -> bool:
        return any(have[d] + n >= train[d] for d, n in comp[cid]["datasets"].items())

    deferred = []
    for cid in sorted(pool, key=lambda c: (salted(salt, "cal", tag, c), c)):
        if not any(short(d) for d in target):
            break
        needs = [d for d in comp[cid]["datasets"] if short(d)]
        if not needs or drains(cid):
            continue
        if cap and all(have[d] + comp[cid]["datasets"][d] > cap[d] for d in needs):
            deferred.append(cid)
            continue
        chosen.append(cid)
        have.update(comp[cid]["datasets"])
    for cid in deferred:
        if not any(short(d) for d in target):
            break
        if any(short(d) for d in comp[cid]["datasets"]) and not drains(cid):
            chosen.append(cid)
            have.update(comp[cid]["datasets"])
    return sorted(chosen)


def make_part(test: Iterable[str], pool: Iterable[str], comp: Mapping[str, dict], fparams: Mapping,
              tag: str) -> dict[str, list[str]]:
    """{'test', 'cal', 'train'} cluster lists: CAL drawn from the pool, train = pool - CAL."""
    test, pool = sorted(set(test)), sorted(set(pool) - set(test))
    cal = select_cal(pool, comp, fraction=float(fparams["cal_fraction"]), salt=str(fparams["salt"]), tag=tag,
                     max_fraction=fparams.get("cal_max_fraction"))
    return {"test": test, "cal": cal, "train": sorted(set(pool) - set(cal))}


def majority(counter: Mapping[str, int]) -> str:
    return sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] if counter else ""


def fold_params(cfg: Mapping) -> dict:
    section = get(cfg, "corpus.folds", {}) or {}
    fraction = float(section.get("cal_fraction", 0.15))
    out = {"k": int(section.get("k", 5)), "salt": str(section.get("salt", "obsflood-folds")),
           "cal_fraction": fraction, "cal_max_fraction": section.get("cal_max_fraction", 2.0 * fraction),
           "strata": list(section.get("strata", STRATA))}
    if not 0.0 <= fraction < 1.0:
        raise ConfigError("corpus.folds.cal_fraction must lie in [0, 1)")
    if out["cal_max_fraction"] is not None:
        out["cal_max_fraction"] = float(out["cal_max_fraction"])
    return out


# ------------------------------------------------------------------ pilot scope
def pilot_prerequisite(row: Mapping, require_local_labels: bool) -> str:
    """'' when the tile can be built for the pilot, else the reason. GEOID main-tree rows need the note flags
    local_images=1 (and local_labels=1 with require_local_labels)."""
    if row["dataset"] == "geoid" and not is_heldout_part(row.get("part", "")):
        flags = note_flags(row.get("note", ""))
        if flags.get("local_images") != "1":
            return "geoid main: no local images"
        if require_local_labels and flags.get("local_labels", flags.get("labels_on_disk")) != "1":
            return "geoid main: labels not on disk"
    return ""


def pilot_folds(cfg: Mapping) -> list[int]:
    """corpus.pilot.folds, else that of configs/data.yaml, else [0, 1]."""
    folds = get(cfg, "corpus.pilot.folds")
    if folds is None:
        try:
            folds = get(load_config(CONFIG_DIR / "data.yaml"), "corpus.pilot.folds", None)
        except (ConfigError, OSError):
            folds = None
        folds = [0, 1] if folds is None else folds
    return [int(f) for f in folds]


def pilot_scope(rows: Sequence[Mapping], roles: Mapping[str, str], cfg: Mapping) -> tuple[set[str], dict]:
    """(pilot tiles, rule record): DEV tiles with build prerequisites, at most max_tiles_per_event per event (salted
    tile order) and max_tiles per dataset (whole events in salted order), plus every COMPARE tile of the
    compare datasets (default sen1floods11)."""
    section = get(cfg, "corpus.pilot", {}) or {}
    salt = str(section.get("salt", "obsflood-pilot"))
    per_event = int(section.get("max_tiles_per_event", 24))
    caps = {str(k): int(v) for k, v in (section.get("max_tiles") or {}).items()}
    require_labels = bool(section.get("require_local_labels", True))
    compare = list(section.get("compare_datasets", ["sen1floods11"]))
    missing: Counter = Counter()
    events: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if roles[row["tile_id"]] != "DEV":
            continue
        reason = pilot_prerequisite(row, require_labels)
        if reason:
            missing[reason] += 1
            continue
        events[row["dataset"]][row["event_id"]].append(row["tile_id"])
    chosen: set[str] = set()
    by_dataset: dict[str, dict] = {}
    for dataset in sorted(events):
        cap = caps.get(dataset)
        if cap is None:
            log.info(f"pilot: no corpus.pilot.max_tiles entry for {dataset}; none of its tiles is in the pilot")
            by_dataset[dataset] = {"tiles": 0, "events": 0, "cap": 0}
            continue
        total, used = 0, 0
        for event in sorted(events[dataset], key=lambda e: (salted(salt, "event", e), e)):
            take = sorted(events[dataset][event], key=lambda t: (salted(salt, "tile", t), t))[:per_event]
            if total + len(take) > cap:
                continue
            chosen.update(take)
            total += len(take)
            used += 1
        by_dataset[dataset] = {"tiles": total, "events": used, "cap": cap}
    compared = [r["tile_id"] for r in rows if roles[r["tile_id"]] == "COMPARE" and r["dataset"] in compare]
    chosen.update(compared)
    rule = {"salt": salt, "max_tiles_per_event": per_event, "max_tiles": caps,
            "require_local_labels": require_labels, "compare_datasets": compare, "compare_tiles": len(compared),
            "prerequisites_missing": dict(missing), "by_dataset": by_dataset,
            "prerequisite_rule": "geoid main-tree rows need note flags local_images=1 (and local_labels=1)"}
    if not any(r["dataset"] == "geoid" and not is_heldout_part(r.get("part", "")) and r["tile_id"] in chosen
               for r in rows) and missing:
        log.warning("pilot: no GEOID main-tree tile qualifies (note flags local_images=1 / local_labels=1 missing)")
    return chosen, rule


# ------------------------------------------------------------------ the split command
def split_paths(corpus_root: str | Path) -> dict[str, Path]:
    folder = manifest_dir(corpus_root)
    return {"manifest.csv": folder / "manifest.csv", "split.csv": folder / "split.csv",
            "split.json": folder / "split.json", "exposure.yaml": folder / "exposure.yaml",
            "clusters.csv": folder / "clusters.csv", SPLIT_RUN: folder / SPLIT_RUN}


def split_created(corpus_root: str | Path) -> str | None:
    """When the current manifest/split.json was written (manifest/split_run.json, kept only while it names that
    split.json's SHA-256); None when unknown."""
    paths = split_paths(corpus_root)
    run = read_json_or(paths[SPLIT_RUN], None)
    if not isinstance(run, dict) or not paths["split.json"].is_file():
        return None
    return run.get("created") if run.get("split_json_sha256") == sha256_file(paths["split.json"]) else None


def read_manifest(path: Path) -> list[dict]:
    if not path.is_file():
        raise ConfigError(f"{path} not found; run 'python -m obsflood prepare corpus ingest' first")
    rows = read_csv(path)
    if rows and tuple(rows[0].keys()) != MANIFEST_COLUMNS:
        raise ConfigError(f"{path}: columns differ from schema.MANIFEST_COLUMNS; rerun corpus ingest")
    if not rows:
        raise ConfigError(f"{path}: no rows")
    return rows


def unsafe_links(rows: Sequence[Mapping], links: Iterable[tuple[str, str]]) -> int:
    """Links with one event absent while the present one holds a row that is not sealed: that row's registered
    dependence on the absent (usually sealed) event could not be honoured."""
    exposures: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        exposures[row["event_id"]].add(row["exposure"])
    count = 0
    for a, b in links:
        present = [e for e in (a, b) if e in exposures]
        if len(present) == 1 and exposures[present[0]] - {"sealed"}:
            count += 1
    return count


def _counts_table(rows: Sequence[Mapping], roles: Mapping[str, str], what: str) -> list[dict]:
    table = []
    datasets = sorted({r["dataset"] for r in rows}, key=lambda d: DATASETS.index(d) if d in DATASETS else 99)
    for dataset in datasets + ["total"]:
        sel = [r for r in rows if dataset == "total" or r["dataset"] == dataset]
        entry = {"dataset": dataset}
        for role in ROLES:
            members = [r for r in sel if roles[r["tile_id"]] == role]
            entry[role] = len(members) if what == "tiles" else len({r["event_id"] for r in members})
        entry["total"] = len(sel) if what == "tiles" else len({r["event_id"] for r in sel})
        table.append(entry)
    return table


def run_split(ctx) -> dict:
    """Clusters, roles, folds, CAL, LODO, LORO and the pilot scope from manifest/manifest.csv."""
    cfg = ctx.cfg
    root = ctx.corpus_root
    paths = split_paths(root)
    rows = read_manifest(paths["manifest.csv"])
    fparams = fold_params(cfg)
    lodo_sets = [d for d in (get(cfg, "corpus.lodo", list(MAIN_DATASETS)) or [])]
    banner("corpus split: dependency clusters, roles, folds, CAL, LODO, LORO, pilot scope (no label is read)", {
        "manifest": f"{paths['manifest.csv']} ({len(rows)} tiles)", "exposure": get(cfg, "corpus.exposure"),
        "clusters": get(cfg, "corpus.clusters"), "folds": f"k={fparams['k']} cal_fraction={fparams['cal_fraction']} "
                                                            f"strata={fparams['strata']}",
        "lodo": lodo_sets, "loro": bool(get(cfg, "corpus.loro", True)),
        "outputs": ", ".join(str(paths[k]) for k in ("split.csv", "split.json", "clusters.csv", "exposure.yaml"))},
        log)
    info = read_json_or(manifest_dir(root) / "manifest.json", {}) or {}
    limited = sorted(d for d, v in (info.get("datasets") or {}).items() if v.get("limit"))
    if limited:
        log.warning(f"datasets ingested with --limit: {', '.join(limited)} (smoke runs only; freeze refuses them)")
    needs_geoidx = any(r["dataset"] == "geoid" and not is_heldout_part(r["part"]) for r in rows)
    with stage("exposure check", log) as note:
        rules = load_rules(cfg, ctx.local, geoid_main=needs_geoidx)
        changed = Counter(r["dataset"] for r in rows if rules.of(r) != r["exposure"])
        if changed:
            raise ConfigError(f"the exposure record changed since ingest ({sum(changed.values())} rows of "
                              f"{', '.join(sorted(changed))} differ); rerun 'corpus ingest'")
        note["summary"] = f"{len(rows)} rows agree with {rules.path.name}"
    with stage("dependency clusters", log) as note:
        clusters = cluster_rows(rows, cfg, rules.links)
        s = clusters.stats
        note["summary"] = (f"{s['clusters']} clusters (largest {s['largest']} tiles, {s['singletons']} singletons); "
                           f"unions {s['unions']}; links applied {s['links_applied']}, inert {s['links_inert']}")
        unsafe = unsafe_links(rows, rules.links)
        if unsafe:
            log.warning(f"{unsafe} exposure link(s) join a present unsealed event to an absent partner (a discovery "
                        "failure?); the freeze refuses this split")
    with stage("roles", log) as note:
        roles, reasons = assign_roles(rows, clusters)
        note["summary"] = ", ".join(f"{r} {n}" for r, n in Counter(roles.values()).most_common())
    comp = dev_composition(rows, roles, clusters)
    if len(comp) < fparams["k"]:
        raise ConfigError(f"{len(comp)} DEV clusters cannot fill {fparams['k']} folds")
    with stage("folds and CAL", log) as note:
        fold_of = assign_folds(comp, fparams["k"], fparams["salt"], fparams["strata"])
        folds = {}
        for f in range(fparams["k"]):
            test = [c for c, g in fold_of.items() if g == f]
            folds[str(f)] = make_part(test, comp, comp, fparams, f"fold{f}")
        note["summary"] = f"{len(comp)} DEV clusters over {fparams['k']} folds"
    with stage("LODO and LORO", log) as note:
        lodo = {}
        for dataset in lodo_sets:
            test = [c for c, e in comp.items() if e["datasets"].get(dataset)]
            if not test:
                log.warning(f"LODO {dataset}: no DEV tile; left out")
                continue
            pool = [c for c, e in comp.items() if not e["datasets"].get(dataset)]
            lodo[dataset] = make_part(test, pool, comp, fparams, f"lodo-{dataset}")
        loro = {}
        if get(cfg, "corpus.loro", True):
            min_clusters = int(get(cfg, "corpus.loro_min_clusters", 5))
            home = {c: majority(e["continents"]) for c, e in comp.items()}
            for continent, n in sorted(Counter(home.values()).items()):
                if n < min_clusters or continent == "unknown":
                    continue
                test = [c for c, h in home.items() if h == continent]
                part = make_part(test, comp, comp, fparams, f"loro-{continent}")
                part["continent"] = continent
                loro[continent.replace(" ", "_")] = part
        note["summary"] = f"LODO {sorted(lodo)}; LORO {sorted(loro)}"
    with stage("pilot scope", log) as note:
        pilot, pilot_rule = pilot_scope(rows, roles, cfg)
        note["summary"] = f"{len(pilot)} tiles"
    check = pilot_fold_check(rows, roles, clusters, folds, pilot, pilot_folds(cfg))
    pilot_rule["folds_checked"] = check
    # ---------------------------------------------------------------- outputs
    split_rows = []
    for row in sorted(rows, key=lambda r: r["tile_id"]):
        tile = row["tile_id"]
        cid = clusters.of[tile]
        fold = fold_of.get(cid, -1) if roles[tile] == "DEV" else -1
        split_rows.append({"tile_id": tile, "cluster": cid, "role": roles[tile], "fold": fold,
                           "pilot": int(tile in pilot)})
    write_csv(paths["split.csv"], split_rows, SPLIT_COLUMNS)
    rules_path = Path(rules.path) if rules.path else resolve(get(cfg, "corpus.exposure"))
    if rules_path.resolve() != paths["exposure.yaml"].resolve():
        atomic_write_bytes(paths["exposure.yaml"], rules_path.read_bytes())
    by_id = {r["tile_id"]: r for r in rows}
    cluster_entries, cluster_rows_csv = {}, []
    for cid, members in clusters.members.items():
        mrows = [by_id[t] for t in members]
        role_counts = Counter(roles[t] for t in members)
        entry = {"tiles": len(members), "events": sorted({r["event_id"] for r in mrows}),
                 "datasets": dict(sorted(Counter(r["dataset"] for r in mrows).items())),
                 "continent": majority(Counter(r["continent"] or "unknown" for r in mrows)),
                 "role": summary_role(role_counts), "roles": dict(sorted(role_counts.items())),
                 "fold": fold_of.get(cid, -1), "edges": clusters.edges.get(cid, {}),
                 "links": clusters.links.get(cid, [])}
        cluster_entries[cid] = entry
        cluster_rows_csv.append({
            "cluster": cid, "n_tiles": len(members), "n_events": len(entry["events"]),
            "datasets": ";".join(f"{d}:{n}" for d, n in entry["datasets"].items()),
            "emsr": ";".join(sorted({r["emsr"] for r in mrows if r["emsr"]})), "continent": entry["continent"],
            "roles": ";".join(f"{r}:{n}" for r, n in entry["roles"].items()), "fold": entry["fold"],
            "edges": ";".join(f"{k}:{n}" for k, n in sorted(entry["edges"].items())),
            "links": ";".join(entry["links"])})
    write_csv(paths["clusters.csv"], cluster_rows_csv,
              ["cluster", "n_tiles", "n_events", "datasets", "emsr", "continent", "roles", "fold", "edges", "links"])
    role_counts = Counter(roles.values())
    role_dataset = {role: dict(sorted(Counter(by_id[t]["dataset"] for t, r in roles.items() if r == role).items()))
                    for role in ROLES if role_counts.get(role)}
    params = {"clusters": clusters.stats["params"], "folds": fparams, "lodo": lodo_sets,
              "loro": {"enabled": bool(get(cfg, "corpus.loro", True)),
                       "min_clusters": int(get(cfg, "corpus.loro_min_clusters", 5))},
              "pilot": get(cfg, "corpus.pilot", {}), "datasets": sorted({r["dataset"] for r in rows}),
              "manifest_sha256": sha256_file(paths["manifest.csv"]),
              "split_csv_sha256": sha256_file(paths["split.csv"]),
              "exposure_sha256": sha256_file(paths["exposure.yaml"]), "limited_datasets": limited}
    record = {"schema": "obsflood.split", "params": params, "salt": fparams["salt"], "clusters": cluster_entries,
              "folds": folds, "lodo": lodo, "loro": loro,
              "pilot": {"tiles": len(pilot), "rule": pilot_rule,
                        "by_dataset": dict(sorted(Counter(by_id[t]["dataset"] for t in pilot).items()))},
              "counts": {"tiles": len(rows), "clusters": len(clusters.members), "dev_clusters": len(comp),
                         "roles": dict(role_counts), "role_dataset": role_dataset, "links_unsafe": unsafe,
                         "cluster_stats": {k: v for k, v in clusters.stats.items() if k != "params"}}}
    write_json(paths["split.json"], record)
    write_json(paths[SPLIT_RUN], {"created": now_iso(), "split_json_sha256": sha256_file(paths["split.json"])})
    # ---------------------------------------------------------------- tables
    log_table("roles by dataset (tiles)", _counts_table(rows, roles, "tiles"), logger=log)
    log_table("roles by dataset (events)", _counts_table(rows, roles, "events"), logger=log)
    _fold_tables(rows, roles, clusters, folds, lodo, loro)
    quarantine = Counter((reasons[t], by_id[t]["dataset"]) for t, r in roles.items() if r == "QUARANTINE")
    if quarantine:
        log_table("QUARANTINE reasons (tiles)", [{"reason": k[0], "dataset": k[1], "tiles": n}
                                                 for k, n in sorted(quarantine.items())], logger=log)
    log_table("pilot scope", [{"dataset": d, **v} for d, v in pilot_rule["by_dataset"].items()]
              + [{"dataset": "COMPARE", "tiles": pilot_rule["compare_tiles"]}], logger=log)
    if pilot_rule["prerequisites_missing"]:
        log_table("pilot: DEV tiles without build prerequisites",
                  [{"reason": k, "tiles": n} for k, n in pilot_rule["prerequisites_missing"].items()], logger=log)
    log.info("outputs: " + ", ".join(str(paths[k]) for k in ("split.csv", "split.json", "clusters.csv",
                                                              "exposure.yaml")))
    log.info("next: python -m obsflood prepare corpus freeze")
    return {"roles": dict(role_counts), "clusters": len(clusters.members), "dev_clusters": len(comp),
            "folds": folds, "lodo": lodo, "loro": loro, "pilot": len(pilot), "paths": paths}


def pilot_fold_check(rows, roles, clusters, folds, pilot, fold_ids) -> dict:
    """Pilot test tiles per main dataset in every pilot fold; a warning names folds missing a dataset."""
    out = {}
    present = {r["dataset"] for r in rows if roles[r["tile_id"]] == "DEV" and r["tile_id"] in pilot}
    for f in fold_ids:
        part = folds.get(str(f))
        if part is None:
            log.warning(f"pilot fold {f} does not exist (k={len(folds)})")
            continue
        test = set(part["test"])
        counts = Counter(r["dataset"] for r in rows if r["tile_id"] in pilot and roles[r["tile_id"]] == "DEV"
                         and clusters.of[r["tile_id"]] in test)
        out[str(f)] = dict(sorted(counts.items()))
        lacking = [d for d in MAIN_DATASETS if d in present and not counts.get(d)]
        if lacking:
            log.warning(f"pilot fold {f}: no pilot test tile of {', '.join(lacking)}")
    return out


def _fold_tables(rows, roles, clusters, folds, lodo, loro) -> None:
    dev = [r for r in rows if roles[r["tile_id"]] == "DEV"]
    datasets = sorted({r["dataset"] for r in dev}, key=lambda d: DATASETS.index(d) if d in DATASETS else 99)
    table, cal_table = [], []
    for name, part in [(f"f{k}", v) for k, v in folds.items()] + [(f"lodo-{k}", v) for k, v in lodo.items()] \
            + [(f"loro-{k}", v) for k, v in loro.items()]:
        sets = {p: set(part[p]) for p in ("test", "cal", "train")}
        count = {p: Counter(r["dataset"] for r in dev if clusters.of[r["tile_id"]] in sets[p]) for p in sets}
        if name.startswith("lodo-"):
            only = name[5:]
            count["test"] = Counter({only: count["test"].get(only, 0)})
        entry = {"split": name, "test clusters": len(part["test"])}
        entry.update({f"test {d}": count["test"].get(d, 0) for d in datasets})
        entry.update({"cal": sum(count["cal"].values()), "train": sum(count["train"].values())})
        table.append(entry)
        shares = {"split": name}
        for d in datasets:
            pool = count["cal"].get(d, 0) + count["train"].get(d, 0)
            shares[d] = count["cal"].get(d, 0) / pool if pool else float("nan")
        cal_table.append(shares)
    log_table("splits: DEV test tiles per dataset, CAL and train tiles", table, logger=log)
    log_table("CAL share of each split's training tiles", cal_table, logger=log, floatfmt=".3f")


# ------------------------------------------------------------------ freeze and verify
def run_freeze(ctx, supersede: str | None = None) -> str:
    """Freeze manifest.csv, split.csv, split.json and exposure.yaml (obsflood.freeze.write_freeze)."""
    from ..freeze import load_freeze, write_freeze
    root = ctx.corpus_root
    paths = split_paths(root)
    banner("corpus freeze: the frozen manifest (written once, verified on every later read)", {
        "sources": ", ".join(str(paths[n]) for n in SPLIT_FILES), "target": Path(root) / "frozen",
        "supersede": supersede or "-"}, log)
    for name in SPLIT_FILES:
        if not paths[name].is_file():
            raise ConfigError(f"{paths[name]} not found; run 'corpus ingest' and 'corpus split' first")
    record = read_json(paths["split.json"])
    params = record.get("params", {})
    checks = {"manifest.csv": params.get("manifest_sha256"), "split.csv": params.get("split_csv_sha256"),
              "exposure.yaml": params.get("exposure_sha256")}
    for name, digest in checks.items():
        if sha256_file(paths[name]) != digest:
            raise ConfigError(f"{paths[name]} changed after the split; rerun 'corpus split'")
    configured = resolve(get(ctx.cfg, "corpus.exposure", "configs/exposure.yaml"))
    if configured.is_file() and sha256_file(configured) != params.get("exposure_sha256"):
        raise ConfigError(f"{configured} changed after the split; rerun 'corpus ingest' and 'corpus split'")
    unsafe = record.get("counts", {}).get("links_unsafe", 0)
    if unsafe:
        raise ConfigError(f"{unsafe} exposure link(s) join a present unsealed event to an event missing from the "
                          "manifest; the dependent event would escape its partner. Fix the ingest (corpus status) "
                          "and rerun the split")
    merged = read_json_or(manifest_dir(root) / "manifest.json", {}) or {}
    unread = {d: v.get("unit_errors", 0) for d, v in (merged.get("datasets") or {}).items() if v.get("unit_errors")}
    if unread:
        raise ConfigError("the readers could not read some units (" + ", ".join(f"{d}: {n}" for d, n in
                          sorted(unread.items())) + "); fix them (build/ingest_errors.jsonl) and rerun ingest and "
                          "split before freezing")
    if params.get("limited_datasets"):
        raise ConfigError(f"datasets ingested with --limit ({', '.join(params['limited_datasets'])}) cannot be "
                          "frozen; rerun 'corpus ingest' without --limit")
    counts = record.get("counts", {})
    fid = write_freeze(root, {n: paths[n] for n in SPLIT_FILES},
                       {"tiles": counts.get("tiles"), "roles": counts.get("roles"), "salt": record.get("salt"),
                        "datasets": params.get("datasets"),
                        "split_created": split_created(root) or params.get("created")},
                       supersede_reason=supersede)
    freeze = load_freeze(root, fid)
    log_table(f"freeze {fid}", [{"role": r, "tiles": n} for r, n in sorted(Counter(freeze.roles.values()).items())],
              logger=log)
    log.info(f"frozen: {freeze.directory} (CURRENT -> {fid})")
    return fid


def run_verify(ctx) -> int:
    """Verify the current (or corpus.freeze_id) freeze: hashes, and roles recomputed from its own files."""
    from ..freeze import load_freeze
    root = ctx.corpus_root
    freeze = load_freeze(root, get(ctx.cfg, "corpus.freeze_id"), verify=True)
    banner("corpus verify", {"freeze": freeze.freeze_id, "directory": freeze.directory,
                             "created": freeze.record.get("created"), "commit": freeze.record.get("commit")}, log)
    rows = freeze.manifest
    problems = []
    members: dict[str, list] = defaultdict(list)
    by_id = freeze.manifest_by_id
    if set(by_id) != set(freeze.roles):
        problems.append("manifest and split list different tiles")
    for tile, cid in freeze.cluster_of.items():
        if tile in by_id:
            members[cid].append((tile, by_id[tile]["exposure"], is_excluded(by_id[tile])))
    mismatched = 0
    for cid, items in members.items():
        for tile, (role, _) in cluster_roles(items).items():
            mismatched += role != freeze.roles[tile]
    if mismatched:
        problems.append(f"{mismatched} frozen roles differ from the roles recomputed from the frozen exposure states")
    folds = freeze.split.get("folds", {})
    for name, part in folds.items():
        if set(part["test"]) & (set(part["cal"]) | set(part["train"])):
            problems.append(f"fold {name}: test clusters also in cal/train")
        if set(part["cal"]) & set(part["train"]):
            problems.append(f"fold {name}: cal clusters also in train")
    sealed_dev = sum(1 for r in rows if r["exposure"] == "sealed" and freeze.roles[r["tile_id"]] in
                     ("DEV", "COMPARE", "XSENSOR"))
    if sealed_dev:
        problems.append(f"{sealed_dev} sealed tiles hold a label-readable role")
    log_table("frozen roles by dataset (tiles)", _counts_table(rows, freeze.roles, "tiles"), logger=log)
    for problem in problems:
        log.error(problem)
    log.info(f"freeze {freeze.freeze_id}: " + ("verified" if not problems else f"{len(problems)} problem(s)"))
    return 0 if not problems else 1
