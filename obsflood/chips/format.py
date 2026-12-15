"""The chip-set format of round 6 (legacy/round6_8/docs/dev/R6_SPEC.md section 3).

A chip set is a folder <chips_root>/<name>/ holding

    set.json                 builder, settings, digests, counts, exposure entries (written last, with DONE)
    manifest.csv             one row per chip (MANIFEST_COLUMNS)
    chips/<chip_id>.npz      the arrays of one chip (compressed npz, metadata under '__meta__')
    DONE                     the set is complete

Every array is validated on write (dtype, rank, one common (H, W)) and every label against its scheme, so a
consumer can rely on the format without re-checking it. Chip files are zlib-compressed npz (np.load reads both
kinds); a writer checks the free disk space every 50 chips (chips.min_free_gb) and stops with the remedy instead of
filling the disk. BUILDING.json records the settings of a build in progress; a resumed build with other settings
starts again.
"""
from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

from ..io import is_done, load_npz, now_iso, read_csv, read_json, save_npz, touch_done, write_csv, write_json

FORMAT = "obsflood.chipset"
FORMAT_REVISION = 1

SAR_CHANNELS = ("post_vv", "post_vh", "pre_vv", "pre_vh", "pre2_vv", "pre2_vh")
OPTICAL_BANDS = ("B02", "B03", "B04", "B08", "B11", "B12")     # blue, green, red, NIR, SWIR-1, SWIR-2

# key -> (dtype, rank); rank 3 arrays are (C, H, W), rank 2 arrays are (H, W)
ARRAYS: dict[str, tuple[Any, int]] = {
    "sar": (np.float16, 3), "valid": (np.uint8, 2), "dprime": (np.float16, 3), "arch_mean": (np.float16, 3),
    "archive_depth": (np.uint8, 2), "optical": (np.float16, 3), "optical_valid": (np.uint8, 2),
    "hand": (np.float16, 2), "slope": (np.float16, 2), "dem": (np.float16, 2), "geom": (np.uint8, 2),
    "worldcover": (np.uint8, 2), "jrc": (np.uint8, 2), "label": (np.uint8, 2), "label_alt": (np.uint8, 2),
    "label_frac": (np.float16, 2),
}
REQUIRED = ("sar", "valid")
IGNORE = 255

# label schemes: code -> name; 255 is always "ignored"
SCHEMES: dict[str, dict[int, str]] = {
    "water2": {0: "dry", 1: "water"},
    "don3": {0: "background", 1: "existing_water", 2: "new_water"},
    "kuro3": {0: "no_water", 1: "permanent_water", 2: "flood"},
}
WATER_CODES = {"water2": (1,), "don3": (1, 2), "kuro3": (1, 2)}

MANIFEST_COLUMNS = ("chip_id", "dataset", "event", "cluster", "split", "height", "width", "label_scheme",
                    "has_label", "has_optical", "has_archive", "independent", "lag_hours", "file")
META_REQUIRED = ("dataset", "chip_id", "event", "split", "sar_channels")
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


class ChipError(ValueError):
    """A chip or chip set that does not follow the format."""


def safe_id(*parts: Any) -> str:
    """A file-safe chip id from its parts ('<dataset>__<key>')."""
    text = "__".join(_SAFE.sub("_", str(p)).strip("_") for p in parts if str(p) != "")
    if not text:
        raise ChipError("empty chip id")
    return text[:200]


def water_of(label: np.ndarray, scheme: str) -> np.ndarray:
    """Binary water codes (0 dry, 1 water, 255 ignored) of a label in `scheme`."""
    if scheme not in SCHEMES:
        raise ChipError(f"unknown label scheme {scheme!r}")
    label = np.asarray(label)
    out = np.where(np.isin(label, WATER_CODES[scheme]), 1, 0).astype(np.uint8)
    out[label == IGNORE] = IGNORE
    return out


def _check_array(key: str, value: np.ndarray, shape: tuple[int, int] | None) -> tuple[np.ndarray, tuple[int, int]]:
    dtype, rank = ARRAYS[key]
    arr = np.asarray(value)
    if arr.ndim != rank:
        raise ChipError(f"array {key!r} must have rank {rank}, got shape {arr.shape}")
    hw = tuple(arr.shape[-2:])
    if shape is not None and hw != shape:
        raise ChipError(f"array {key!r} has grid {hw}, expected {shape}")
    if min(hw) < 1:
        raise ChipError(f"array {key!r} is empty")
    if np.issubdtype(np.dtype(dtype), np.integer):
        if arr.dtype.kind == "f":
            if not np.all(np.isfinite(arr)):
                raise ChipError(f"array {key!r} holds non-finite values but is an integer layer")
            if not np.all(arr == np.round(arr)):
                raise ChipError(f"array {key!r} holds fractions but is an integer layer")
        info = np.iinfo(dtype)
        if arr.size and (arr.min() < info.min or arr.max() > info.max):
            raise ChipError(f"array {key!r} leaves the range of {np.dtype(dtype).name}")
    return arr.astype(dtype, copy=False), hw


def validate(arrays: Mapping[str, np.ndarray], meta: Mapping) -> dict[str, np.ndarray]:
    """The arrays cast to their format dtypes; raises ChipError on any violation."""
    unknown = [k for k in arrays if k not in ARRAYS]
    if unknown:
        raise ChipError(f"unknown chip arrays {unknown} (known: {sorted(ARRAYS)})")
    missing = [k for k in REQUIRED if k not in arrays]
    if missing:
        raise ChipError(f"chip lacks required arrays {missing}")
    missing = [k for k in META_REQUIRED if k not in meta]
    if missing:
        raise ChipError(f"chip metadata lacks {missing}")
    out: dict[str, np.ndarray] = {}
    shape: tuple[int, int] | None = None
    for key in ("sar",) + tuple(k for k in arrays if k != "sar"):
        out[key], shape = _check_array(key, arrays[key], shape)
    channels = list(meta["sar_channels"])
    if out["sar"].shape[0] != len(channels):
        raise ChipError(f"sar has {out['sar'].shape[0]} channels, sar_channels names {len(channels)}")
    bad = [c for c in channels if c not in SAR_CHANNELS]
    if bad or len(set(channels)) != len(channels):
        raise ChipError(f"sar_channels {channels}: unknown or repeated names (known {SAR_CHANNELS})")
    if "optical" in out:
        bands = list(meta.get("optical_bands") or [])
        if out["optical"].shape[0] != len(bands):
            raise ChipError(f"optical has {out['optical'].shape[0]} bands, optical_bands names {len(bands)}")
        if "optical_valid" not in out:
            raise ChipError("optical needs optical_valid")
    for key in ("dprime", "arch_mean"):
        if key in out and out[key].shape[0] != 2:
            raise ChipError(f"{key} must hold VV and VH (2 channels), got {out[key].shape[0]}")
    for key in ("label", "label_alt"):
        if key in out:
            scheme = meta.get("label_scheme")
            if scheme not in SCHEMES:
                raise ChipError(f"{key} needs a label_scheme in {sorted(SCHEMES)}, got {scheme!r}")
            allowed = set(SCHEMES[scheme]) | {IGNORE}
            present = set(np.unique(out[key]).tolist())
            if not present <= allowed:
                raise ChipError(f"{key} holds codes {sorted(present - allowed)} outside scheme {scheme}")
    for key in ("valid", "optical_valid"):
        if key in out and not set(np.unique(out[key]).tolist()) <= {0, 1}:
            raise ChipError(f"{key} must be 0/1")
    if "label_frac" in out:
        lf = out["label_frac"].astype(np.float32)
        finite = lf[np.isfinite(lf)]
        if finite.size and (finite.min() < -1e-3 or finite.max() > 1 + 1e-3):
            raise ChipError("label_frac must lie in [0, 1]")
    if "jrc" in out:
        j = out["jrc"]
        if np.any((j > 100) & (j != IGNORE)):
            raise ChipError("jrc occurrence must be 0-100 or 255")
    return out


def save_chip(path: str | Path, arrays: Mapping[str, np.ndarray], meta: Mapping, *, compress: bool = True) -> Path:
    """Validated chip file (zlib-compressed npz by default: masks and categorical layers shrink several-fold)."""
    clean = validate(arrays, meta)
    meta = dict(meta)
    meta.setdefault("format", FORMAT)
    meta["height"], meta["width"] = int(clean["sar"].shape[1]), int(clean["sar"].shape[2])
    return save_npz(path, clean, meta=meta, compress=compress)


MIN_FREE_GB = 10.0


class DiskSpaceError(ChipError):
    """Too little free space to write another chip (the set stays incomplete and resumes after cleanup)."""


def check_free_space(path: Path, min_free_gb: float) -> None:
    free = shutil.disk_usage(path).free / 1e9
    if free < float(min_free_gb):
        raise DiskSpaceError(
            f"only {free:.1f} GB free on the disk of {path} (chips.min_free_gb = {min_free_gb}); the chip set is kept "
            "incomplete and resumes: free space, or put chip sets on a larger disk with chips.root (configs/core.yaml"
            " or --set chips.root=/path), or cap the corpus with chips.corpus.max_tiles, then rerun the same command")


def load_chip(path: str | Path, keys: Sequence[str] | None = None) -> dict:
    """Arrays (all, or the requested ones that exist) plus 'meta'. Only the requested arrays are decompressed, so
    keys=[] reads the metadata alone."""
    if keys is None:
        return load_npz(path)
    import json
    want = set(keys)
    with np.load(Path(path), allow_pickle=False) as data:
        out = {name: data[name] for name in data.files if name in want and name != "__meta__"}
        out["meta"] = json.loads(bytes(data["__meta__"]).decode("utf-8")) if "__meta__" in data.files else {}
    return out


@dataclass
class ChipSetWriter:
    """Writes a chip set; `close()` writes manifest.csv, set.json and DONE (in that order)."""
    root: Path
    name: str
    builder: str
    settings: Mapping = field(default_factory=dict)
    rows: list[dict] = field(default_factory=list)
    ids: set[str] = field(default_factory=set)
    exposure: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    compress: bool = True
    min_free_gb: float = MIN_FREE_GB

    @property
    def path(self) -> Path:
        return self.root / self.name

    def has(self, chip_id: str) -> bool:
        return chip_id in self.ids

    def add(self, arrays: Mapping[str, np.ndarray], meta: Mapping) -> dict:
        chip_id = str(meta["chip_id"])
        if safe_id(chip_id) != chip_id:
            raise ChipError(f"chip id {chip_id!r} is not file-safe (use format.safe_id)")
        if chip_id in self.ids:
            raise ChipError(f"chip id {chip_id!r} added twice")
        rel = Path("chips") / f"{chip_id}.npz"
        if len(self.ids) % 50 == 0:
            check_free_space(self.path, self.min_free_gb)
        save_chip(self.path / rel, arrays, meta, compress=self.compress)
        row = manifest_row(arrays, meta, rel.as_posix())
        self.rows.append(row)
        self.ids.add(chip_id)
        return row

    def close(self, extra: Mapping | None = None) -> "ChipSet":
        if not self.rows:
            raise ChipError(f"chip set {self.name}: no chip was written")
        self.rows.sort(key=lambda r: r["chip_id"])
        write_csv(self.path / "manifest.csv", self.rows, MANIFEST_COLUMNS)
        info = {"format": FORMAT, "revision": FORMAT_REVISION, "name": self.name, "builder": self.builder,
                "created": now_iso(), "settings": dict(self.settings), "chips": len(self.rows),
                "events": len({r["event"] for r in self.rows}), "datasets": sorted({r["dataset"] for r in self.rows}),
                "splits": {s: sum(1 for r in self.rows if r["split"] == s) for s in sorted({r["split"] for r in self.rows})},
                "exposure": list(self.exposure), "notes": list(self.notes)}
        if extra:
            info.update(dict(extra))
        write_json(self.path / "set.json", info)
        touch_done(self.path, {"chips": len(self.rows)})
        return ChipSet(self.path)


def manifest_row(arrays: Mapping[str, np.ndarray], meta: Mapping, rel: str) -> dict:
    sar = np.asarray(arrays["sar"])
    return _row(set(arrays), meta, int(sar.shape[1]), int(sar.shape[2]), rel)


def _row(keys: set, meta: Mapping, height: int, width: int, rel: str) -> dict:
    lag = meta.get("lag_hours")
    return {"chip_id": meta["chip_id"], "dataset": meta["dataset"], "event": meta["event"],
            "cluster": meta.get("cluster") or meta["event"], "split": meta["split"],
            "height": int(height), "width": int(width), "label_scheme": meta.get("label_scheme", ""),
            "has_label": int("label" in keys), "has_optical": int("optical" in keys),
            "has_archive": int("dprime" in keys), "independent": int(bool(meta.get("independent", False))),
            "lag_hours": "" if lag is None else round(float(lag), 3), "file": rel}


def open_writer(root: str | Path, name: str, builder: str, settings: Mapping | None = None, *,
                force: bool = False) -> ChipSetWriter:
    """A writer for a new set; an existing complete set raises unless `force` (which deletes it first)."""
    if safe_id(name) != name:
        raise ChipError(f"chip set name {name!r} is not file-safe")
    path = Path(root) / name
    if path.exists():
        if is_done(path) and not force:
            raise ChipError(f"chip set {path} exists (use --force to rebuild)")
        shutil.rmtree(path)
    (path / "chips").mkdir(parents=True, exist_ok=True)
    write_json(path / "BUILDING.json", {"builder": builder, "settings": dict(settings or {})})
    return ChipSetWriter(Path(root), name, builder, dict(settings or {}))


def _plain(value: Mapping | None) -> dict:
    """The value as it reads back from JSON (tuples become lists, numbers stay numbers)."""
    import json
    from ..io import dumps
    return json.loads(dumps(dict(value or {}), indent=None))


def _same(a: Mapping, b: Mapping) -> bool:
    import json
    return json.dumps(_plain(a), sort_keys=True) == json.dumps(_plain(b), sort_keys=True)


def configure(writer: "ChipSetWriter", cfg: Mapping | None) -> "ChipSetWriter":
    """Apply chips.compress and chips.min_free_gb of a config to a writer."""
    from ..config import get
    writer.compress = bool(get(cfg or {}, "chips.compress", True))
    writer.min_free_gb = float(get(cfg or {}, "chips.min_free_gb", MIN_FREE_GB))
    return writer


def resume_writer(root: str | Path, name: str, builder: str, settings: Mapping | None = None) -> ChipSetWriter:
    """A writer over an incomplete set (no DONE): chips already written are kept and listed again from their files
    (the writes are atomic, so a listed file is complete). A complete set raises."""
    from ..io import npz_keys
    if safe_id(name) != name:
        raise ChipError(f"chip set name {name!r} is not file-safe")
    path = Path(root) / name
    if is_done(path):
        raise ChipError(f"chip set {path} is complete; nothing to resume")
    (path / "chips").mkdir(parents=True, exist_ok=True)
    building = path / "BUILDING.json"
    if building.is_file() and not _same(read_json(building).get("settings") or {}, _plain(settings)):
        shutil.rmtree(path / "chips")                     # begun with other settings: start again
        (path / "chips").mkdir(parents=True)
    write_json(building, {"builder": builder, "settings": dict(settings or {})})
    w = ChipSetWriter(Path(root), name, builder, dict(settings or {}))
    for f in sorted((path / "chips").glob("*.npz")):
        meta = load_npz(f, keys=[])["meta"]
        rel = (Path("chips") / f.name).as_posix()
        w.rows.append(_row(set(npz_keys(f)), meta, int(meta["height"]), int(meta["width"]), rel))
        w.ids.add(str(meta["chip_id"]))
    return w


class ChipSet:
    """A complete chip set (DONE present)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not is_done(self.path):
            raise ChipError(f"{self.path}: not a complete chip set (no DONE)")
        self.info = read_json(self.path / "set.json")
        if self.info.get("format") != FORMAT:
            raise ChipError(f"{self.path}: not a chip set (format {self.info.get('format')!r})")
        self.rows = read_csv(self.path / "manifest.csv")
        for r in self.rows:
            for key in ("height", "width", "has_label", "has_optical", "has_archive", "independent"):
                r[key] = int(r[key])
            r["lag_hours"] = None if r["lag_hours"] in ("", None) else float(r["lag_hours"])
        self._by_id = {r["chip_id"]: r for r in self.rows}

    @property
    def name(self) -> str:
        return self.path.name

    def __len__(self) -> int:
        return len(self.rows)

    def __contains__(self, chip_id: str) -> bool:
        return chip_id in self._by_id

    def row(self, chip_id: str) -> dict:
        try:
            return self._by_id[chip_id]
        except KeyError:
            raise ChipError(f"{self.name}: no chip {chip_id!r}") from None

    def select(self, *, split: str | Iterable[str] | None = None, dataset: str | Iterable[str] | None = None,
               events: Iterable[str] | None = None, labelled: bool | None = None,
               independent: bool | None = None) -> list[dict]:
        def norm(v):
            return None if v is None else ({v} if isinstance(v, str) else set(v))
        splits, datasets, evs = norm(split), norm(dataset), (None if events is None else set(events))
        out = []
        for r in self.rows:
            if splits is not None and r["split"] not in splits:
                continue
            if datasets is not None and r["dataset"] not in datasets:
                continue
            if evs is not None and r["event"] not in evs:
                continue
            if labelled is not None and bool(r["has_label"]) != labelled:
                continue
            if independent is not None and bool(r["independent"]) != independent:
                continue
            out.append(r)
        return out

    def events(self, rows: Iterable[Mapping] | None = None) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        for r in (self.rows if rows is None else rows):
            out.setdefault(r["event"], []).append(r)
        return out

    def load(self, chip: str | Mapping, keys: Sequence[str] | None = None) -> dict:
        row = self.row(chip) if isinstance(chip, str) else chip
        return load_chip(self.path / row["file"], keys)

    def iter(self, rows: Iterable[Mapping] | None = None, keys: Sequence[str] | None = None) -> Iterator[dict]:
        for r in (self.rows if rows is None else rows):
            yield self.load(r, keys)


def chips_root(cfg: Mapping, runs_root: str | Path) -> Path:
    from ..config import get
    configured = get(cfg, "chips.root", None)
    return Path(configured) if configured else Path(runs_root) / "chips"
