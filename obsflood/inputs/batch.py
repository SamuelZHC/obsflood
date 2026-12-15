"""Batch machinery of the inputs package: scope tiles, fetch groups and the thread pool over groups.

Scope tiles: the frozen tiles of the label-free build roles (DEV, COMPARE, XSENSOR by default) in the pilot or dev
scope whose 'native' layer exists (its meta['grid'] is the tile's canonical grid). T1 inputs are fetched only by the
sealed stage (roles=('T1',)); QUARANTINE and EXCLUDED tiles never.

Fetch groups: tiles of one event, split into spatial blocks of at most `block_km` (default 50 km) by a fixed
lon/lat grid hash, so a group key does not depend on which other tiles are in the scope. One STAC search per group,
shared by its tiles, and one set of open raster handles per group.

run_groups: a thread pool over groups. Workers emit one Outcome per tile into a queue; the main thread draws the
progress bar (tiles), records failures (log, per-stage errors jsonl, per-group errors.jsonl) and writes the group's
DONE marker when every tile of the group finished or failed for a final reason (no post pass, no coverage, ...).
Transient failures leave the group without DONE, so a rerun retries it (tiles whose layers exist are skipped).
Console lines never name a tile of a sealed role (T1, T2, QUARANTINE; an unknown role counts as sealed): its
failures are logged as dataset, role, a counter and the exception type; the full record stays in the errors jsonl.
"""
from __future__ import annotations

import hashlib
import math
import queue
import re
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from ..config import ConfigError
from ..console import get_logger, progress
from ..geo import Grid
from ..io import append_jsonl, atomic_write_text, dumps, is_done, now_iso, read_json_or, touch_done
from ..native import EnvironmentFailure, failure_from_text, is_environment_text
from ..schema import ROLES, dataset_of, safe_key

log = get_logger("inputs")

SCOPE_ROLES = ("DEV", "COMPARE", "XSENSOR")
NEVER_FETCHED = ("QUARANTINE", "EXCLUDED")
SCOPES = ("pilot", "dev")
STATUSES = ("ok", "skipped", "final", "error")
SEALED_ROLES = ("T1", "T2", "QUARANTINE")         # never named on the console
MAX_LOGGED = 20
KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON_EQ = 111.320


def read_tile_list(path: str | Path) -> list[str]:
    """Tile ids of a --tiles-from file: one per line; blank lines and lines starting with '#' are ignored."""
    lines = Path(path).expanduser().read_text(encoding="utf-8").splitlines()
    tiles = [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]
    if not tiles:
        raise ConfigError(f"--tiles-from {path}: no tile ids")
    return tiles


def errors_path(corpus_root: str | Path, stage_name: str) -> Path:
    """corpus_root/build/<stage>_errors.jsonl (SPEC section 2)."""
    return Path(corpus_root) / "build" / f"{stage_name}_errors.jsonl"


def salted_order(items: Iterable[str], salt: str) -> list[str]:
    """Items sorted by sha256('<salt>|<item>'): a deterministic order independent of the input order."""
    return sorted(items, key=lambda t: hashlib.sha256(f"{salt}|{t}".encode("utf-8")).hexdigest())


def note_items(note: str) -> dict[str, str]:
    """'key=value' tokens of a manifest note (separated by ';', ',', '|' or white space)."""
    import re
    out: dict[str, str] = {}
    for token in re.split(r"[;,|\s]+", str(note or "")):
        if "=" in token:
            key, value = token.split("=", 1)
            out.setdefault(key.strip(), value.strip())
    return out


# ------------------------------------------------------------------ scope
def check_scope(scope: str, roles: Sequence[str]) -> None:
    if scope not in SCOPES:
        raise ConfigError(f"unknown scope {scope!r} (pilot, dev)")
    bad = [r for r in roles if r not in ROLES]
    if bad:
        raise ConfigError(f"unknown role(s) {bad} (known: {ROLES})")
    never = [r for r in roles if r in NEVER_FETCHED]
    if never:
        raise ConfigError(f"inputs are never fetched for {never} tiles")


def scope_tiles(freeze, store, scope: str, *, roles: Sequence[str] = SCOPE_ROLES,
                datasets: Iterable[str] | None = None, limit: int | None = None,
                only: Iterable[str] | None = None) -> tuple[list[str], Counter]:
    """(tiles of `roles` in `scope` with a 'native' layer, sorted; Counter of tiles lacking it per dataset). `only`
    (--tiles-from) keeps the scope's tiles it names; it never adds a tile outside the scope or its roles."""
    check_scope(scope, roles)
    wanted = {d.strip() for d in datasets} if datasets else None
    tiles = sorted({t for role in roles for t in freeze.tiles(role, scope)})
    if wanted is not None:
        tiles = [t for t in tiles if dataset_of(t) in wanted]
    if only is not None:
        named = set(only)
        tiles = [t for t in tiles if t in named]
    have, missing = [], Counter()
    for tile in tiles:
        if store.has(tile, "native"):
            have.append(tile)
        else:
            missing[dataset_of(tile)] += 1
    if limit is not None:
        if limit <= 0:
            raise ConfigError("--limit must be positive")
        have = have[:limit]
    return have, missing


@dataclass
class TileInfo:
    """What the fetchers need of a tile: its canonical grid, lon/lat box, event and manifest row."""
    tile: str
    dataset: str
    event: str
    grid: Grid
    box: tuple[float, float, float, float]
    row: dict = field(default_factory=dict)
    role: str = ""


def tile_infos(freeze, store, tiles: Sequence[str]) -> dict[str, TileInfo]:
    """TileInfo per tile (grid from the native layer's meta), with a progress bar."""
    out: dict[str, TileInfo] = {}
    manifest = freeze.manifest_by_id
    roles = freeze.roles
    for tile in progress(tiles, desc="tile grids", unit="tile", leave=False):
        row = dict(manifest.get(tile) or {})
        grid = store.grid(tile)
        box = grid.lonlat_bounds()
        event = str(row.get("event_id") or tile)
        out[tile] = TileInfo(tile, dataset_of(tile), event, grid, tuple(float(v) for v in box), row,
                             roles.get(tile, ""))
    return out


# ------------------------------------------------------------------ fetch groups
@dataclass
class FetchGroup:
    group_id: str
    event: str
    block: tuple[int, int]
    tiles: list[str]


def block_of(lon: float, lat: float, block_km: float) -> tuple[int, int]:
    """(row, column) of a point on a fixed grid of cells about block_km x block_km."""
    iy = int(math.floor(lat * KM_PER_DEG_LAT / block_km))
    lat_mid = (iy + 0.5) * block_km / KM_PER_DEG_LAT
    scale = KM_PER_DEG_LON_EQ * max(math.cos(math.radians(max(-89.0, min(89.0, lat_mid)))), 0.01)
    ix = int(math.floor(((lon + 180.0) % 360.0 - 180.0) * scale / block_km))
    return iy, ix


def group_id_of(event: str, block: tuple[int, int]) -> str:
    digest = hashlib.sha256(f"{event}|{block[0]}|{block[1]}".encode("utf-8")).hexdigest()[:8]
    return f"{safe_key(event, 80)}__b{block[0]}_{block[1]}__{digest}"


def make_groups(infos: Mapping[str, TileInfo], block_km: float = 50.0) -> list[FetchGroup]:
    """Tiles grouped by event, then by spatial block (tile centres); groups and their tiles sorted."""
    if not block_km > 0:
        raise ConfigError(f"group block size must be positive, got {block_km}")
    groups: dict[tuple[str, tuple[int, int]], list[str]] = {}
    for tile in sorted(infos):
        info = infos[tile]
        x0, y0, x1, y1 = info.box
        block = block_of((x0 + x1) / 2.0, (y0 + y1) / 2.0, block_km)
        groups.setdefault((info.event, block), []).append(tile)
    return [FetchGroup(group_id_of(event, block), event, block, spatial_order(tiles, infos))
            for (event, block), tiles in sorted(groups.items())]


def spatial_order(tiles: Sequence[str], infos: Mapping[str, TileInfo], band_km: float = 5.0) -> list[str]:
    """A group's tiles in the order they are fetched: bands of band_km (about one 512-pixel block of a 10 m COG)
    from north to south, west to east and east to west in turn, by tile centre (ties by name). Neighbouring tiles
    follow each other, so the image blocks one tile reads are still in the cache for the next; each tile's result
    does not depend on the order."""
    band = float(band_km) / KM_PER_DEG_LAT
    rows: dict[int, list[tuple[float, str]]] = {}
    for tile in sorted(tiles):
        x0, y0, x1, y1 = infos[tile].box
        rows.setdefault(int(math.floor(-(y0 + y1) / 2.0 / band)), []).append(((x0 + x1) / 2.0, tile))
    out: list[str] = []
    for i, key in enumerate(sorted(rows)):
        row = sorted(rows[key])
        out += [tile for _, tile in (row if i % 2 == 0 else row[::-1])]
    return out


def union_box(boxes: Iterable[Sequence[float]], margin_deg: float = 0.0) -> tuple[float, float, float, float]:
    boxes = [tuple(float(v) for v in b) for b in boxes]
    if not boxes:
        raise ValueError("union of no boxes")
    return (min(b[0] for b in boxes) - margin_deg, min(b[1] for b in boxes) - margin_deg,
            max(b[2] for b in boxes) + margin_deg, max(b[3] for b in boxes) + margin_deg)


# ------------------------------------------------------------------ outcomes and the runner
@dataclass
class Outcome:
    """The result of one tile in one run."""
    tile: str
    group: str
    status: str                      # ok | skipped | final | error
    reason: str = ""                 # final/error reason code, e.g. no_post_pass, no_coverage, read, search
    error: str = ""
    info: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"outcome status {self.status!r} not in {STATUSES}")

    @property
    def dataset(self) -> str:
        return dataset_of(self.tile)


Emit = Callable[[Outcome], None]
Process = Callable[[FetchGroup, Emit, threading.Event], None]


def role_of(roles: Mapping[str, str] | None, tile: str) -> str:
    """The frozen role of a tile ('T2' for a tile of the T2 set, '?' when the mapping does not list it)."""
    role = (roles or {}).get(tile)
    return role or ("T2" if dataset_of(tile) == "t2" else "?")


def is_sealed_role(role: str) -> bool:
    """Roles whose tiles are never named on the console (an unknown role counts as sealed, so does store.SEAL_ROLE:
    a tile of the measurement seal, see store.reporting_roles)."""
    return role in SEALED_ROLES or role not in ROLES


def error_type(outcome: Outcome) -> str:
    """The exception type of a failure recorded as '<Type>: message', else its reason code."""
    match = re.match(r"^([A-Za-z_][\w.]*)\s*:", outcome.error or "")
    return match.group(1) if match else (outcome.reason or outcome.status)


def group_dir(cache_root: str | Path, kind: str, group: FetchGroup) -> Path:
    return Path(cache_root) / "inputs" / kind / group.group_id


def done_record(directory: Path) -> dict | None:
    if not is_done(directory):
        return None
    record = read_json_or(directory / "DONE", None)
    return record if isinstance(record, dict) else None


def run_groups(stage_name: str, kind: str, groups: Sequence[FetchGroup], process: Process, *, workers: int,
               cache_root: str | Path, corpus_root: str | Path, force: bool = False,
               done_valid: Callable[[FetchGroup, dict], bool] | None = None,
               done_info: Callable[[FetchGroup, list[Outcome]], dict] | None = None,
               run_id: str | None = None, roles: Mapping[str, str] | None = None, ctx: Any = None) -> list[Outcome]:
    """Process groups in a thread pool; returns every tile Outcome (skipped groups included).

    process(group, emit, stop) must emit one Outcome per tile of the group (missing outcomes count as interrupted)
    and return early when `stop` is set. A group whose DONE marker exists and passes `done_valid(group, record)`
    is skipped (unless `force`). `roles` (the freeze's tile -> role) decides which tiles may be named on the
    console: failures of sealed-role tiles (and tiles it does not list), and of the tiles of the measurement seal
    (store.reporting_roles: its scope record and, with `ctx`, the computed confirmation set; role SEAL), are logged
    without id or message; a SEAL tile is also written to the build errors file and to the group's errors file
    (<cache_root>/inputs/<kind>/<group>/errors.jsonl) with an empty tile, group and message (dataset, role and the
    exception type only; the other sealed roles keep their full record there)."""
    from ..store import SEAL_ROLE, reporting_roles
    run_id = run_id or now_iso()
    errors_file = errors_path(corpus_root, stage_name)
    if roles is not None:
        roles = reporting_roles(roles, corpus_root, ctx)
    outcomes: list[Outcome] = []
    by_group: dict[str, list[Outcome]] = {}
    total = sum(len(g.tiles) for g in groups)
    todo: list[FetchGroup] = []
    events: "queue.Queue[Outcome]" = queue.Queue()
    stop = threading.Event()
    logged = [0]
    counts = Counter()
    sealed_failures: Counter = Counter()
    environment: list[EnvironmentFailure] = []
    bar = progress(total=total, desc=stage_name, unit="tile")

    def record(outcome: Outcome) -> None:
        outcomes.append(outcome)
        by_group.setdefault(outcome.group, []).append(outcome)
        counts[outcome.status] += 1
        if outcome.status in ("final", "error"):
            role = role_of(roles, outcome.tile)
            sealed = is_sealed_role(role)
            hidden = role == SEAL_ROLE                # the measurement seal: no id in the errors file either
            append_jsonl(errors_file, {"run": run_id, "time": now_iso(), "stage": stage_name,
                                       "tile": "" if hidden else outcome.tile, "dataset": outcome.dataset,
                                       "group": "" if hidden else outcome.group,
                                       **({"role": role} if hidden else {}),
                                       "status": outcome.status, "reason": outcome.reason,
                                       "error": error_type(outcome) if hidden else outcome.error[:2000]})
            if sealed and outcome.status == "error":
                sealed_failures[(outcome.dataset, role)] += 1
            if outcome.status == "error" and logged[0] < MAX_LOGGED:
                if sealed:                    # neither the id nor the message (it may name the tile or its code)
                    log.warning(f"{outcome.dataset} {role} tile (failure {sealed_failures[(outcome.dataset, role)]} "
                                f"of this role): {outcome.reason or 'failed'} ({error_type(outcome)})")
                else:
                    log.warning(f"{outcome.tile}: {outcome.reason or 'failed'}: {outcome.error[:300]}")
                logged[0] += 1
                if logged[0] == MAX_LOGGED:
                    log.warning(f"further failures are only recorded in {errors_file}")
            if outcome.status == "error" and not environment and is_environment_text(outcome.error):
                stop.set()                    # a library that cannot load fails every tile: stop (native.py)
                environment.append(failure_from_text(error_type(outcome) if sealed else outcome.error[:600],
                                                     stage_name))
                bar.update(1)
                raise environment[0]
        bar.update(1)
        bar.set_postfix(ok=counts["ok"], skip=counts["skipped"], final=counts["final"], err=counts["error"],
                        refresh=False)

    def drain() -> None:
        while True:
            try:
                record(events.get_nowait())
            except queue.Empty:
                return

    def finish(group: FetchGroup, crashed: BaseException | None) -> None:
        drain()
        mine = {o.tile: o for o in by_group.get(group.group_id, [])}
        for tile in group.tiles:
            if tile not in mine:
                status, reason = ("error", "worker") if crashed is not None else ("error", "interrupted")
                text = f"{type(crashed).__name__}: {crashed}" if crashed is not None else "stopped before this tile"
                record(Outcome(tile, group.group_id, status, reason, text))
        mine = {o.tile: o for o in by_group.get(group.group_id, [])}
        directory = group_dir(cache_root, kind, group)
        errors = [o for o in mine.values() if o.status in ("final", "error")]
        directory.mkdir(parents=True, exist_ok=True)
        def entry(o: Outcome) -> dict:
            if role_of(roles, o.tile) == SEAL_ROLE:   # the measurement seal: no id or message here either
                return {"run": run_id, "tile": "", "role": SEAL_ROLE, "status": o.status, "reason": o.reason,
                        "error": error_type(o)}
            return {"run": run_id, "tile": o.tile, "status": o.status, "reason": o.reason, "error": o.error[:2000]}
        atomic_write_text(directory / "errors.jsonl",
                          "".join(dumps(entry(o), indent=None) + "\n" for o in errors))
        if all(o.status in ("ok", "skipped", "final") for o in mine.values()) and not stop.is_set():
            info = {"run": run_id, "tiles": list(group.tiles),
                    "tiles_ok": sorted(t for t, o in mine.items() if o.status in ("ok", "skipped")),
                    "tiles_final": {t: o.reason for t, o in sorted(mine.items()) if o.status == "final"}}
            if done_info is not None:
                info.update(done_info(group, list(mine.values())))
            touch_done(directory, info)
        elif (directory / "DONE").is_file():
            (directory / "DONE").unlink()                 # a marker of an earlier run no longer holds

    try:
        for group in groups:
            record_ = None if force else done_record(group_dir(cache_root, kind, group))
            if record_ is not None and (done_valid is None or done_valid(group, record_)):
                for tile in group.tiles:
                    reason = (record_.get("tiles_final") or {}).get(tile, "")
                    record(Outcome(tile, group.group_id, "skipped", reason or "group_done"))
            else:
                todo.append(group)
        if not todo:
            return outcomes
        workers = max(1, min(int(workers), len(todo)))
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f"obsflood-{kind}")
        running = {}
        try:
            for group in todo:
                running[pool.submit(process, group, events.put, stop)] = group
            while running:
                finished, _ = wait(list(running), timeout=0.5, return_when=FIRST_COMPLETED)
                drain()
                for future in finished:
                    group = running.pop(future)
                    exc = future.exception()
                    if exc is not None:
                        hidden = sorted({role_of(roles, t) for t in group.tiles if is_sealed_role(role_of(roles, t))})
                        if hidden:            # the group id names the event; the message may name a tile
                            names = ", ".join(sorted({dataset_of(t) for t in group.tiles}))
                            log.error(f"a group of {len(group.tiles)} {names} tile(s) of role {', '.join(hidden)}: "
                                      f"worker failed: {type(exc).__name__}")
                        else:
                            log.error(f"group {group.group_id}: worker failed: {type(exc).__name__}: {exc}")
                    finish(group, exc)
        except (KeyboardInterrupt, EnvironmentFailure) as exc:
            stop.set()
            for future in running:
                future.cancel()
            log.error(f"{'interrupt' if isinstance(exc, KeyboardInterrupt) else 'environment failure'}: waiting for "
                      "running groups to finish their current tile")
            pool.shutdown(wait=True, cancel_futures=True)
            drain()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    finally:
        drain()
        bar.close()
    return outcomes


def summarise(outcomes: Sequence[Outcome]) -> dict[str, Counter]:
    """Counter of statuses (and final/error reasons as '<status>:<reason>') per dataset."""
    out: dict[str, Counter] = {}
    for o in outcomes:
        c = out.setdefault(o.dataset, Counter())
        c[o.status] += 1
        if o.status in ("final", "error"):
            c[f"{o.status}:{o.reason}"] += 1
    return out


def elapsed_since(started: float) -> float:
    return time.monotonic() - started


# ------------------------------------------------------------------ status
STATUS_LAYERS = ("native", "unified", "placebo", "terrain", "landcover", "optical", "evidence")


def run_status(ctx, scope: str = "pilot", *, roles: Sequence[str] = SCOPE_ROLES) -> int:
    """Layers present per dataset, archive depth bins, finished fetch groups and the last run's failures."""
    from ..console import banner, log_table
    from ..io import read_jsonl_lenient
    from ..store import TileStore
    from .geometry import orbit_state_of
    check_scope(scope, roles)
    root = Path(ctx.corpus_root)
    cache_root = Path(ctx.local.cache_root)
    freeze = ctx.freeze
    store = TileStore(root)                         # existence and meta only; labels are never opened here
    tiles = sorted({t for role in roles for t in freeze.tiles(role, scope)})
    banner("inputs status", {"corpus_root": root, "freeze": freeze.freeze_id, "scope": scope,
                             "roles": ", ".join(roles), "tiles": len(tiles),
                             "cache": cache_root / "inputs"}, log)
    rows = []
    by_dataset: dict[str, list[str]] = {}
    for tile in tiles:
        by_dataset.setdefault(dataset_of(tile), []).append(tile)
    for dataset, members in sorted(by_dataset.items()):
        row = {"dataset": dataset, "tiles": len(members)}
        for layer in STATUS_LAYERS:
            row[layer] = sum(store.has(t, layer) for t in members)
        depth, default_geom, other_geom = Counter(), 0, 0
        for tile in progress(members, desc=f"status {dataset}", unit="tile", leave=False):
            state = None
            if store.has(tile, "unified"):
                try:
                    meta = store.read(tile, "unified", keys=[])["meta"]
                    n = int(meta.get("archive_depth", 0))
                    depth["<6" if n < 6 else "6-11" if n < 12 else ">=12"] += 1
                    state = orbit_state_of(meta)
                except Exception:  # noqa: BLE001 - unreadable layer
                    depth["unreadable"] += 1
            if store.has(tile, "terrain"):
                try:
                    geom = store.read(tile, "terrain", keys=[])["meta"]
                    if geom.get("orbit_state_source") == "default":
                        default_geom += 1
                    elif state is not None and str(geom.get("orbit_state") or "").lower() != state:
                        other_geom += 1               # the post pass changed since: 'inputs fetch' rebuilds it
                except Exception:  # noqa: BLE001
                    pass
        row.update({"depth<6": depth["<6"], "6-11": depth["6-11"], ">=12": depth[">=12"],
                    "geom default orbit": default_geom, "geom other orbit": other_geom})
        rows.append(row)
    if rows:
        log_table("layers per dataset (tiles of the scope)", rows, logger=log)
    else:
        log.info("no tile of these roles in the scope")
    group_rows = []
    for kind in ("s1", "terrain", "s2"):
        folder = cache_root / "inputs" / kind
        dirs = [d for d in folder.iterdir() if d.is_dir() and d.name != "sources"] if folder.is_dir() else []
        group_rows.append({"layer": kind, "groups seen": len(dirs), "done": sum(is_done(d) for d in dirs)})
    log_table("fetch groups (all scopes)", group_rows, logger=log)
    for stage_name in ("inputs_s1", "inputs_terrain", "inputs_s2"):
        records, bad = read_jsonl_lenient(errors_path(root, stage_name))
        if bad:
            log.warning(f"{errors_path(root, stage_name)}: {bad} unreadable line(s) skipped (interleaved or cut "
                        "writes; the file is diagnostic only)")
        if not records:
            continue
        last = max(r.get("run", "") for r in records)
        recent = [r for r in records if r.get("run", "") == last]
        reasons = Counter((r.get("status", ""), r.get("reason", "")) for r in recent)
        log_table(f"{stage_name}: failures of the last run ({last})",
                  [{"status": s, "reason": r, "tiles": n} for (s, r), n in reasons.most_common()], logger=log)
    return 0
