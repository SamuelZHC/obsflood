"""The round-3 reserve: DEV tiles kept unread for the round-3 confirmation set (registered in R3.0,
legacy/round4/docs/ROUND3_REGISTRATION_ZH.md) without a new freeze.

<corpus_root>/access/reserve_round3.json was written once by the round-3 tool legacy/round4/tools/stage0_confirm.py
('reserve --write'): the EMSR codes of GEOID main-tree activations never read and their tiles. While the file
exists and is not released:
  - the LabelGuard refuses every label read and write of those tiles (store.LabelGuard.from_freeze),
  - 'corpus fetch-geoid' does not fetch those activations (corpus.geoid_fetch.allowed_codes),
  - 'corpus build' builds no label layer for them (corpus.build.run_build).
Releasing (stage 5, after the registration is final) sets 'released' with a reason in the file; nothing else changes
it. A malformed file fails closed (an error, never an empty reserve).

The buffer (R3.0.3): as development data grow past the round-2 pilot, DEV tiles that share an EMSR code with a
reserved activation, or lie within BUFFER_KM of a reserved tile with post dates within BUFFER_DAYS (unknown dates count
as near), are kept out with the reserve, so that the confirmation set stays event-disjoint from development data.
Pilot tiles are never buffered (the candidate rule already keeps the reserve away from them). Freeze.tiles leaves
reserve and buffer out of every scope; the LabelGuard refuses both.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import date
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

RESERVE_FILE = "reserve_round3.json"
SCHEMA = "obsflood.reserve"
BUFFER_KM = 25.0                    # R3.0 section 4.1
BUFFER_DAYS = 30


class ReserveError(ValueError):
    """A reserve file that cannot be read as one (the guard fails closed)."""


@dataclass(frozen=True)
class Reserve:
    codes: frozenset = field(default_factory=frozenset)
    tiles: frozenset = field(default_factory=frozenset)
    released: bool = False
    sha256: str = ""
    path: str = ""

    @property
    def active(self) -> bool:
        return bool(self.tiles or self.codes) and not self.released


def reserve_path(corpus_root: str | Path) -> Path:
    return Path(corpus_root) / "access" / RESERVE_FILE


def digest(codes: Iterable[str], tiles: Iterable[str]) -> str:
    text = json.dumps({"codes": sorted(codes), "tiles": sorted(tiles)}, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_reserve(corpus_root: str | Path | None) -> Reserve:
    """The reserve of a corpus (empty when there is no file)."""
    if corpus_root is None:
        return Reserve()
    path = reserve_path(corpus_root)
    if not path.is_file():
        return Reserve()
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReserveError(f"{path}: unreadable reserve ({error})") from error
    if record.get("schema") != SCHEMA:
        raise ReserveError(f"{path}: schema {record.get('schema')!r}, expected {SCHEMA!r}")
    codes, tiles = record.get("codes"), record.get("tiles")
    if not isinstance(codes, list) or not isinstance(tiles, list):
        raise ReserveError(f"{path}: 'codes' and 'tiles' must be lists")
    if record.get("sha256") != digest(codes, tiles):
        raise ReserveError(f"{path}: sha256 does not match its codes and tiles (edited by hand?)")
    return Reserve(codes=frozenset(str(c) for c in codes), tiles=frozenset(str(t) for t in tiles),
                   released=bool(record.get("released")), sha256=str(record["sha256"]), path=str(path))


def footprint(row) -> tuple[float, float, float, float] | None:
    """(minlon, minlat, maxlon, maxlat) of a manifest row, None when missing."""
    try:
        box = tuple(float(row[k]) for k in ("minlon", "minlat", "maxlon", "maxlat"))
    except (KeyError, TypeError, ValueError):
        return None
    return box if all(math.isfinite(v) for v in box) else None


def post_day(row) -> int | None:
    try:
        return date.fromisoformat(str(row.get("post_date") or "")[:10]).toordinal()
    except ValueError:
        return None


def buffer_tiles(manifest, roles, reserve: Reserve, pilot=frozenset(), *, km: float = BUFFER_KM,
                 days: int = BUFFER_DAYS) -> tuple[frozenset, dict]:
    """(DEV tiles kept out with the reserve, counts by reason): see the module docstring."""
    import numpy as np
    from .corpus.exposure import normalise_code
    if not reserve.active:
        return frozenset(), {}
    rows = {r["tile_id"]: r for r in manifest}
    groups: dict[tuple, list] = {}
    for tile in reserve.tiles:
        row = rows.get(tile)
        box = footprint(row) if row is not None else None
        if box is None:
            continue
        g = groups.setdefault((normalise_code(row.get("emsr")), row.get("aoi") or ""),
                              [math.inf, math.inf, -math.inf, -math.inf, math.inf, -math.inf, False])
        g[0], g[1] = min(g[0], box[0]), min(g[1], box[1])
        g[2], g[3] = max(g[2], box[2]), max(g[3], box[3])
        day = post_day(row)
        if day is None:
            g[6] = True
        else:
            g[4], g[5] = min(g[4], day), max(g[5], day)
    out: set[str] = set()
    counts = {"shared EMSR code": 0, f"within {km:g} km and {days} days": 0}
    candidates = [r for r in manifest if roles.get(r["tile_id"]) == "DEV" and r["tile_id"] not in reserve.tiles
                  and r["tile_id"] not in pilot]
    rest = []
    for row in candidates:
        if normalise_code(row.get("emsr")) in reserve.codes:
            out.add(row["tile_id"])
            counts["shared EMSR code"] += 1
        elif footprint(row) is not None:
            rest.append(row)
    if groups and rest:
        g = np.array(list(groups.values()), dtype=np.float64)                      # (G, 7)
        unknown_g = g[:, 6] > 0
        for start in range(0, len(rest), 4096):
            chunk = rest[start:start + 4096]
            c = np.array([footprint(r) for r in chunk], np.float64)              # (C, 4)
            cday = np.array([post_day(r) if post_day(r) is not None else np.nan for r in chunk], np.float64)
            lat = np.radians((c[:, None, 1] + c[:, None, 3] + g[None, :, 1] + g[None, :, 3]) / 4.0)
            dlat = km / 111.0
            dlon = km / np.maximum(1e-6, 111.0 * np.cos(lat))
            apart = (c[:, None, 2] + dlon < g[None, :, 0]) | (g[None, :, 2] + dlon < c[:, None, 0]) | \
                (c[:, None, 3] + dlat < g[None, :, 1]) | (g[None, :, 3] + dlat < c[:, None, 1])
            with np.errstate(invalid="ignore"):
                in_time = np.isnan(cday)[:, None] | unknown_g[None, :] | \
                    ((cday[:, None] >= g[None, :, 4] - days) & (cday[:, None] <= g[None, :, 5] + days))
            hit = (~apart & in_time).any(1)
            for row, h in zip(chunk, hit):
                if h:
                    out.add(row["tile_id"])
                    counts[f"within {km:g} km and {days} days"] += 1
    return frozenset(out), counts
