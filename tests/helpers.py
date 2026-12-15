"""Small builders shared by tests: manifest rows, a frozen manifest and a tile store with a label guard."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from obsflood.freeze import load_freeze, write_freeze
from obsflood.io import write_csv, write_json
from obsflood.schema import MANIFEST_COLUMNS, SPLIT_COLUMNS
from obsflood.store import LabelGuard, TileStore


def manifest_row(tile: str, *, event: str, lon: float = 10.0, lat: float = 45.0, size_deg: float = 0.02,
                 post_date: str = "2021-05-01", emsr: str = "", exposure: str = "read", asserts: str = "DON",
                 part: str = "", **extra) -> dict:
    dataset = tile.split("/", 1)[0]
    row = {c: "" for c in MANIFEST_COLUMNS}
    row.update({"tile_id": tile, "dataset": dataset, "part": part, "native_id": tile.split("/", 1)[1],
                "event_id": event, "emsr": emsr, "crs": "EPSG:32632", "transform": "10;0;500000;0;-10;5000000",
                "width": 64, "height": 64, "res_m": 10.0, "minlon": lon, "minlat": lat, "maxlon": lon + size_deg,
                "maxlat": lat + size_deg, "lon": lon + size_deg / 2, "lat": lat + size_deg / 2,
                "continent": "Europe", "post_date": post_date, "asserts": asserts, "label_source": "test",
                "exposure": exposure})
    row.update(extra)
    return row


def freeze_from(corpus_root: Path, rows: list[dict], roles: dict[str, str], *, clusters: dict | None = None,
                folds: dict | None = None, pilot: set | None = None, split_json: dict | None = None):
    """Write a minimal frozen manifest (manifest.csv, split.csv, split.json, exposure.yaml) and load it."""
    work = Path(corpus_root) / "manifest"
    work.mkdir(parents=True, exist_ok=True)
    write_csv(work / "manifest.csv", rows, MANIFEST_COLUMNS)
    clusters = clusters or {r["tile_id"]: r["event_id"].replace(":", "_") for r in rows}
    folds = folds or {}
    pilot = pilot or set()
    split_rows = [{"tile_id": r["tile_id"], "cluster": clusters[r["tile_id"]], "role": roles[r["tile_id"]],
                   "fold": folds.get(r["tile_id"], -1), "pilot": int(r["tile_id"] in pilot)} for r in rows]
    write_csv(work / "split.csv", split_rows, SPLIT_COLUMNS)
    write_json(work / "split.json", split_json or {"params": {}, "folds": {}, "lodo": {}, "loro": {}})
    (work / "exposure.yaml").write_text("datasets: {}\n", encoding="utf-8")
    write_freeze(corpus_root, {n: work / n for n in ("manifest.csv", "split.csv", "split.json", "exposure.yaml")},
                 {"test": True}, supersede_reason="test")
    return load_freeze(corpus_root)


def guarded_store(corpus_root: Path, freeze=None, session=None) -> TileStore:
    freeze = freeze or load_freeze(corpus_root)
    return TileStore(corpus_root, guard=LabelGuard.from_freeze(corpus_root, freeze, session=session))


def grid_dict(size: int = 64, epsg: int = 32632, x0: float = 500000.0, y0: float = 5000000.0) -> dict:
    return {"crs": f"EPSG:{epsg}", "transform": [10.0, 0.0, x0, 0.0, -10.0, y0], "width": size, "height": size}


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)
