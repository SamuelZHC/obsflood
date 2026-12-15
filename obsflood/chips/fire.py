"""Burned-area chips from ImpactMesh-Fire (Sentinel-1 RTC) and a synthetic burned-area world, in the chip-set format.

The download (the Hugging Face tree `ibm-esa-geospatial/ImpactMesh-Fire`) is read in place:

    split/impactmesh_fire_{train,val,test,test_holdout,test_seen_events}.txt   patch ids, one per line
    {train,val,test}/S1RTC.tar    members S1RTC/<id>_S1RTC.zarr.zip: zarr format 2 with `bands` (4, 2, 256, 256)
                                  float16 dB (bands vv, vh), `time` (pre_month, pre_event, event, post_event), pixel
                                  centres `x`, `y` and the EPSG code
    {train,val,test}/MASK.tar     members MASK/<id>_annotation_wildfire.tif: int8, 1 burned, 0 not burned, -1 unknown

A patch id is EMSR<n>_<aoi>_<MGRS>_x<x>_y<y> (the grammar of the flood release); the event is the activation EMSR<n>.
Tar members are indexed once from their headers and read by offset (corpus.readers.impactmesh). A file that does not
look as documented stops the build with DataProblem; nothing is guessed.

A chip holds

    sar      post_vv, post_vh (time step `post_step`, default post_event: the first acquisition after the scar was
             mapped; at the `event` step a fire may still be growing, so part of the mapped scar would not have
             burned yet), pre_vv, pre_vh (pre_event), pre2_vv, pre2_vh (pre_month)
    dprime   (pre - post) / change_scale_db for VV and VH, clipped to +-20: a two-date change with a fixed scale
             (1.5 dB, about the date-to-date deviation of unchanged land), not the archive statistic of the flood
             chips; a drop of backscatter is positive, as there
    valid    post and pre finite and inside (-60, 40) dB
    label    scheme water2 reused as a binary scheme: 1 burned, 0 not burned, 255 unknown; dataset `impactmesh_fire`

The synthetic world plants what the round measures: every event has its own burn contrast (a drop of a few dB, larger
in VH and over vegetation), a radiometric offset and a seasonal change unrelated to the fire, so the best cut of a
model differs by event; the signal is weaker than that of open water.
"""
from __future__ import annotations

import hashlib
import tarfile
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..core.run import DataProblem, MissingInput
from ..io import read_json_or, write_json
from . import format as fmt

DATASET = "impactmesh_fire"
SPLIT_FILES = {"train": "split/impactmesh_fire_train.txt", "val": "split/impactmesh_fire_val.txt",
               "test": "split/impactmesh_fire_test.txt", "test_holdout": "split/impactmesh_fire_test_holdout.txt"}
TAR_SPLITS = ("train", "val", "test")
SUFFIX = {"S1RTC": "_S1RTC.zarr.zip", "MASK": "_annotation_wildfire.tif"}
STEPS = ("pre_month", "pre_event", "event", "post_event")
SAR_CHANNELS = ("post_vv", "post_vh", "pre_vv", "pre_vh", "pre2_vv", "pre2_vh")
DB_RANGE = (-60.0, 40.0)
TILE = 256
DEFAULTS = {"post_step": "post_event", "change_scale_db": 1.5, "max_chips_per_event": 256, "min_valid": 0.2, "seed": 0}


def settings(raw: Mapping | None = None) -> dict:
    out = {**DEFAULTS, **{k: v for k, v in dict(raw or {}).items() if k in DEFAULTS}}
    if out["post_step"] not in ("event", "post_event"):
        raise ValueError(f"fire chips: post_step {out['post_step']!r} must be event or post_event")
    if not float(out["change_scale_db"]) > 0:
        raise ValueError("fire chips: change_scale_db must be positive")
    return out


# ------------------------------------------------------------------ the download
def read_lists(root: Path) -> dict[str, list[str]]:
    """The split lists {train, val, test, test_holdout: [patch ids]}; every id on the grammar, the three tar splits
    disjoint, the hold-out ids inside the test list."""
    from ..corpus.readers.impactmesh import parse_patch_id
    out = {}
    for name, rel in SPLIT_FILES.items():
        path = Path(root) / rel
        if not path.is_file():
            raise MissingInput(f"{path} missing: download split/* of ImpactMesh-Fire")
        ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        try:
            for i in ids:
                parse_patch_id(i)
        except ValueError as exc:
            raise DataProblem(f"{path}: {exc}") from None
        if len(set(ids)) != len(ids):
            raise DataProblem(f"{path}: duplicate patch ids")
        out[name] = ids
    for a in TAR_SPLITS:
        for b in TAR_SPLITS:
            if a < b and set(out[a]) & set(out[b]):
                raise DataProblem(f"ImpactMesh-Fire lists {a} and {b} share patch ids")
    if not set(out["test_holdout"]) <= set(out["test"]):
        raise DataProblem("ImpactMesh-Fire hold-out ids outside the test list")
    return out


def event_of(pid: str) -> str:
    return f"{DATASET}:{pid.split('_', 1)[0]}"


def member_index(tar_path: Path, modality: str, cache_path: Path | None = None) -> dict[str, tuple[int, int]]:
    """patch id -> (offset, size) of the members of <split>/<modality>.tar (cached while the tar is unchanged)."""
    from ..corpus.readers.impactmesh import index_members
    tar_path = Path(tar_path)
    if not tar_path.is_file():
        raise MissingInput(f"{tar_path} missing: download {tar_path.parent.name}/{tar_path.name} of ImpactMesh-Fire")
    st = tar_path.stat()
    identity = {"path": tar_path.as_posix(), "bytes": int(st.st_size), "mtime": int(st.st_mtime)}
    cached = read_json_or(cache_path) if cache_path is not None else None
    if isinstance(cached, dict) and cached.get("tar") == identity:
        return {k: (int(v[0]), int(v[1])) for k, v in cached["members"].items()}
    try:
        with tarfile.open(tar_path, "r:") as tar:
            members = index_members(tar, modality, SUFFIX[modality], tar_path)
    except (ValueError, tarfile.TarError) as exc:
        raise DataProblem(f"{tar_path}: {exc}") from None
    for pid, (offset, size) in members.items():
        if offset < 0 or size <= 0 or offset + size > identity["bytes"]:
            raise DataProblem(f"{tar_path}: member {pid} lies outside the file")
    if cache_path is not None:
        write_json(cache_path, {"tar": identity, "members": {k: list(v) for k, v in sorted(members.items())}})
    return members


def read_sample(tar_path: Path, offset: int, size: int, where: str) -> tuple[np.ndarray, list[str], dict]:
    """(bands (4, 2, 256, 256) float32 dB in the order vv, vh; ISO time per step; grid {crs, transform, width,
    height}) of one S1RTC member."""
    from ..corpus.readers import impactmesh as IM
    try:
        with IM.open_member(tar_path, offset, size) as fh:
            bands, times, meta = IM.read_im_zarr(fh, where)
    except (ValueError, KeyError) as exc:
        raise DataProblem(f"{where}: {exc}") from None
    names = [str(n).lower() for n in meta.get("band_names") or []]
    if names != ["vv", "vh"]:
        raise DataProblem(f"{where}: bands named {names}, expected ['vv', 'vh']")
    if bands.shape != (len(STEPS), 2, TILE, TILE):
        raise DataProblem(f"{where}: bands of shape {bands.shape}, expected {(len(STEPS), 2, TILE, TILE)}")
    x, y, epsg = meta.get("x"), meta.get("y"), meta.get("epsg")
    if x is None or y is None or len(x) != TILE or len(y) != TILE or epsg is None:
        raise DataProblem(f"{where}: no pixel-centre coordinates or EPSG code; the chip would have no footprint")
    transform = IM.centre_transform(x, y)
    if abs(abs(transform[0]) - 10.0) > 1e-6 or abs(abs(transform[4]) - 10.0) > 1e-6:
        raise DataProblem(f"{where}: pixel size {transform[0]} x {transform[4]}, expected 10 m")
    return bands, times, {"crs": f"EPSG:{int(epsg)}", "transform": [float(v) for v in transform], "width": TILE,
                          "height": TILE}


def read_mask(tar_path: Path, offset: int, size: int, where: str) -> np.ndarray:
    """(256, 256) int8 codes of one mask member: -1 unknown, 0 not burned, 1 burned."""
    import rasterio
    from ..corpus.readers.impactmesh import vsi_path
    try:
        with rasterio.open(vsi_path(tar_path, offset, size)) as src:
            if src.count != 1:
                raise DataProblem(f"{where}: {src.count} bands, expected one")
            a = src.read(1)
    except rasterio.errors.RasterioError as exc:
        raise DataProblem(f"{where}: {exc}") from None
    if a.shape != (TILE, TILE):
        raise DataProblem(f"{where}: mask of shape {a.shape}, expected {(TILE, TILE)}")
    codes = set(np.unique(a).tolist())
    if not codes <= {-1, 0, 1}:
        raise DataProblem(f"{where}: mask codes {sorted(codes)} outside -1, 0, 1")
    return a.astype(np.int8)


def chip_arrays(bands: np.ndarray, mask: np.ndarray | None, s: Mapping) -> dict:
    """The chip arrays of one sample (see the module text); `mask` None for an unlabelled chip."""
    post = bands[STEPS.index(str(s["post_step"]))]
    pre, pre2 = bands[STEPS.index("pre_event")], bands[STEPS.index("pre_month")]

    def good(a):
        with np.errstate(invalid="ignore"):
            return np.isfinite(a) & (a > DB_RANGE[0]) & (a < DB_RANGE[1])
    valid = good(post).all(0) & good(pre).all(0)
    sar = np.concatenate([post, pre, pre2]).astype(np.float32)
    with np.errstate(invalid="ignore"):
        change = np.clip((pre - post) / float(s["change_scale_db"]), -20.0, 20.0)
    change = np.where(valid[None], change, np.nan)
    out = {"sar": sar.astype(np.float16), "valid": valid.astype(np.uint8), "dprime": change.astype(np.float16)}
    if mask is not None:
        label = np.full(mask.shape, fmt.IGNORE, np.uint8)
        label[mask == 0] = 0
        label[mask == 1] = 1
        label[~valid] = fmt.IGNORE
        out["label"] = label
    return out


def _hash(seed: int, text: str) -> str:
    return hashlib.sha256(f"{seed}|{text}".encode()).hexdigest()


def select_ids(lists: Mapping[str, Sequence[str]], splits: Sequence[str], cap: int, seed: int) -> list[tuple[str, str]]:
    """[(patch id, split)] of the wanted tar splits, at most `cap` per event (the smallest seeded hashes)."""
    by_event: dict[str, list] = {}
    for split in splits:
        for pid in lists[split]:
            by_event.setdefault(event_of(pid), []).append((pid, split))
    out = []
    for event in sorted(by_event):
        items = sorted(by_event[event], key=lambda x: _hash(seed, x[0]))
        out += items[:cap] if cap > 0 else items
    return sorted(out)


def build(raw_root: str | Path, chips_root: str | Path, name: str, raw: Mapping | None = None, *,
          splits: Sequence[str] = ("train", "val"), cache_dir: Path | None = None, cfg: Mapping | None = None,
          force: bool = False, progress=None, events: Sequence[str] | None = None) -> fmt.ChipSet:
    """Write (or resume) the chip set `name` from the download under `raw_root`. `splits`: tar splits to read.
    `events`: only the patches of these events (names as `event_of` gives them); the stored settings then hold a
    digest of the names, and a set built without the argument keeps the settings it always had."""
    import shutil
    s = settings(raw)
    raw_root = Path(raw_root)
    bad = sorted(set(splits) - set(TAR_SPLITS))
    if bad:
        raise ValueError(f"fire chips: unknown splits {bad} (known {TAR_SPLITS})")
    lists = read_lists(raw_root)
    holdout = set(lists["test_holdout"])
    wanted = select_ids(lists, splits, int(s["max_chips_per_event"]), int(s["seed"]))
    stored = {"settings": s, "splits": sorted(splits), "dataset": DATASET}
    if events is not None:
        keep = {str(e) for e in events}
        wanted = [(p, sp) for p, sp in wanted if event_of(p) in keep]
        stored["events"] = {"count": len(keep), "sha256": _hash(0, "\n".join(sorted(keep)))}
        if not wanted:
            raise DataProblem(f"ImpactMesh-Fire {sorted(splits)}: none of the {len(keep)} wanted events is listed")
    path = Path(chips_root) / name
    if fmt.is_done(path):
        info = fmt.read_json(path / "set.json")
        if not force and fmt._same(info.get("settings") or {}, stored):
            return fmt.ChipSet(path)
        shutil.rmtree(path)
    w = fmt.configure(fmt.resume_writer(chips_root, name, "impactmesh_fire", stored), cfg)
    index = {}
    for split in splits:
        for mod in ("S1RTC", "MASK"):
            cache = None if cache_dir is None else Path(cache_dir) / f"{split}_{mod}.json"
            index[(split, mod)] = member_index(raw_root / split / f"{mod}.tar", mod, cache)
        missing = [p for p, sp in wanted if sp == split and (p not in index[(split, "S1RTC")] or p not in index[(split, "MASK")])]
        if missing:
            raise DataProblem(f"ImpactMesh-Fire {split}: {len(missing)} listed ids have no S1RTC or MASK member "
                              f"(first {missing[:3]}); the download is incomplete")
    skipped = 0
    it = progress(wanted) if progress is not None else wanted
    for pid, split in it:
        chip_id = fmt.safe_id(DATASET, pid)
        if w.has(chip_id):
            continue
        tar = raw_root / split / "S1RTC.tar"
        bands, times, grid = read_sample(tar, *index[(split, "S1RTC")][pid], where=f"{tar}:{pid}")
        mtar = raw_root / split / "MASK.tar"
        mask = read_mask(mtar, *index[(split, "MASK")][pid], where=f"{mtar}:{pid}")
        arrays = chip_arrays(bands, mask, s)
        if arrays["valid"].mean() < float(s["min_valid"]) or not (arrays["label"] != fmt.IGNORE).any():
            skipped += 1
            continue
        event = event_of(pid)
        official = "test_holdout" if pid in holdout else split
        meta = {"dataset": DATASET, "chip_id": chip_id, "event": event, "cluster": event, "split": official,
                "sar_channels": list(SAR_CHANNELS), "label_scheme": "water2", "label_source": "cems_burn_scar",
                "source": "ImpactMesh-Fire", "post_time": times[STEPS.index(str(s["post_step"]))],
                "pre_time": times[STEPS.index("pre_event")], "times": dict(zip(STEPS, times)), "grid": grid,
                "independent": False, "patch_id": pid}
        w.add(arrays, meta)
    w.notes.append("label scheme water2 reused as binary: 1 burned, 0 not burned; dprime is a two-date change "
                   f"(pre_event - {s['post_step']}) / {s['change_scale_db']} dB")
    return w.close({"skipped": skipped, "listed": len(wanted)})


# ------------------------------------------------------------------ the synthetic world
SYNTHETIC = {"size": 48, "events": 12, "chips_per_event": 8, "dry_share": 0.25, "contrast_db": 2.5,
             "contrast_sd_db": 1.0, "offset_sd_db": 1.5, "season_sd_db": 1.0, "looks": 6.0, "seed": 11}
FOREST, SHRUB, GRASS, BARE = 0, 1, 2, 3
DRY_DB = {FOREST: (-7.5, -13.0), SHRUB: (-9.5, -15.5), GRASS: (-11.0, -17.5), BARE: (-13.5, -21.0)}
BURN_RESPONSE = {FOREST: (0.8, 1.4), SHRUB: (1.0, 1.2), GRASS: (0.6, 0.7), BARE: (0.0, 0.0)}    # x contrast (VV, VH)


def synthetic_settings(raw: Mapping | None = None) -> dict:
    raw = dict(raw or {})
    unknown = sorted(set(raw) - set(SYNTHETIC))
    if unknown:
        raise ValueError(f"synthetic fire world: unknown settings {unknown} (known {sorted(SYNTHETIC)})")
    out = {**SYNTHETIC, **raw}
    if int(out["size"]) < 32 or int(out["events"]) < 3 or int(out["chips_per_event"]) < 1:
        raise ValueError("synthetic fire world: size >= 32, events >= 3 and chips_per_event >= 1")
    return out


def _smooth(rng, n: int, sigma: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    f = gaussian_filter(rng.standard_normal((n, n)), sigma=sigma, mode="wrap")
    f -= f.mean()
    return f / (f.std() or 1.0)


def _speckle(rng, shape, looks: float) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(rng.gamma(looks, 1.0 / looks, size=shape), 1e-6))


def synthetic_event(rng, s: Mapping) -> dict:
    return {"contrast": float(np.clip(rng.normal(s["contrast_db"], s["contrast_sd_db"]), 0.8, 6.0)),
            "offset": float(rng.normal(0.0, s["offset_sd_db"])), "season": float(rng.normal(0.0, s["season_sd_db"])),
            "share": float(rng.uniform(0.2, 0.45)), "forest": float(rng.uniform(0.2, 0.5))}


def synthetic_chip(rng, ev: Mapping, s: Mapping, dry: bool) -> tuple[dict, np.ndarray]:
    """(arrays, burned mask). A dry chip has no burn; every random draw is made either way."""
    n = int(s["size"])
    a, b, c = _smooth(rng, n, 5.0), _smooth(rng, n, 4.0), _smooth(rng, n, 7.0)
    cover = np.full((n, n), GRASS, np.uint8)
    cover[b > 0.5] = SHRUB
    cover[a > np.quantile(a, 1.0 - ev["forest"])] = FOREST
    cover[b < -1.3] = BARE
    burned = c > np.quantile(c, 1.0 - ev["share"])
    if dry:
        burned = np.zeros((n, n), bool)
    base = np.zeros((2, n, n), np.float32)
    for code, (vv, vh) in DRY_DB.items():
        base[0][cover == code], base[1][cover == code] = vv, vh
    base += 1.0 * _smooth(rng, n, 2.0)[None] + ev["offset"]
    looks = float(s["looks"])
    pre2 = base + rng.normal(0, 0.4) + _speckle(rng, base.shape, looks)
    pre = base + rng.normal(0, 0.4) + _speckle(rng, base.shape, looks)
    post = base.copy()
    # a seasonal change unrelated to the fire: strongest over grass, of either sign, different in every event
    post += ev["season"] * (0.4 + 0.6 * (cover == GRASS))[None] * (0.5 + 0.5 * _smooth(rng, n, 8.0))[None]
    for code, (kvv, kvh) in BURN_RESPONSE.items():
        m = burned & (cover == code)
        post[0][m] -= kvv * ev["contrast"]
        post[1][m] -= kvh * ev["contrast"]
    post = post + rng.normal(0, 0.4) + _speckle(rng, post.shape, looks)
    bands = np.stack([pre2, pre, post, post]).astype(np.float32)
    arrays = chip_arrays(bands, burned.astype(np.int8), {"post_step": "post_event", "change_scale_db": 1.5})
    return arrays, burned


def build_synthetic(chips_root: str | Path, name: str, raw: Mapping | None = None, *, force: bool = False
                    ) -> fmt.ChipSet:
    """Write (or reuse) the synthetic burned-area set; deterministic in the seed. Chips carry footprints in the grid
    convention of chips/synthetic.py (events 10 km apart, the chips of an event 1 km apart along a line)."""
    s = synthetic_settings(raw)
    path = Path(chips_root) / name
    stored = {"settings": s, "dataset": DATASET, "synthetic": True}
    if not force and fmt.is_done(path) and fmt._same(fmt.read_json(path / "set.json").get("settings") or {}, stored):
        return fmt.ChipSet(path)
    rng = np.random.default_rng([int(s["seed"]), 1])
    w = fmt.open_writer(chips_root, name, "synthetic_fire", stored, force=True)
    n_dry = int(round(float(s["dry_share"]) * int(s["chips_per_event"])))
    for e in range(int(s["events"])):
        ev = synthetic_event(rng, s)
        event = f"{DATASET}:S{e:02d}"
        for j in range(int(s["chips_per_event"])):
            arrays, _ = synthetic_chip(rng, ev, s, dry=j >= int(s["chips_per_event"]) - n_dry)
            meta = {"dataset": DATASET, "chip_id": fmt.safe_id(DATASET, f"S{e:02d}", f"c{j}"), "event": event,
                    "cluster": event, "split": "train", "sar_channels": list(SAR_CHANNELS), "label_scheme": "water2",
                    "label_source": "synthetic", "source": "synthetic", "post_time": "", "independent": False,
                    "truth": {k: ev[k] for k in ("contrast", "offset", "season")},
                    "grid": {"crs": "EPSG:32633", "transform": [10.0, 0.0, 500000.0 + 1e4 * e, 0.0, -10.0,
                                                                 4.2e6 - 1e3 * j], "width": int(s["size"]),
                             "height": int(s["size"])}}
            w.add(arrays, meta)
    w.notes.append("synthetic burned-area world: physics in obsflood/chips/fire.py")
    return w.close({"synthetic": True})
