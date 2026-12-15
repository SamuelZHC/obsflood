"""`chips bench`: chip sets of the official benchmarks on their native grids and official splits (K0).

Kuro Siwo (tortilla, the round-5 reader): post and the two pre images (VV, VH, dB), the invalid-data mask, labels
no water / permanent water / flood (kuro3). Sen1Floods11 (hand-labelled chips): S1 VV, VH (dB), six S2 bands of
S2Hand (reflectance), labels water2. C2S-MS (paired S1 / S2 chips, no official split; events hashed to train / valid /
test): S1 VV, VH (dB), the S2 bands B02 B03 B04 B08 B11 B12 present in the chip (reflectance, LabelCloud masked),
label = the S1-side water label, label_alt = the S2-side water label (line A: mechanisms and the label effect).

The official test splits (Kuro Siwo `test`, Sen1Floods11 `test` and `bolivia`) are decoded only with
`allow_official_test`; before the first decode of a split, one record per split (count and digest of the chip ids,
never the ids) is appended to the exposure ledger. Without the opt-in the test chips are not written at all.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .. import ledger
from ..console import get_logger
from ..schema import DRY, NEW, OLD, UNKNOWN, WATER
from . import format as fmt

log = get_logger("chips.bench")
TEST_SPLITS = {"kurosiwo": ("test",), "sen1floods11": ("test", "bolivia"), "c2sms": ()}
# C2S-MS has no official split: events go to train / valid / test by a seeded hash of the event id
C2SMS_SHARES = (("train", 0.7), ("valid", 0.15), ("test", 0.15))
S2HAND_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")


def kuro3(label: np.ndarray) -> np.ndarray:
    label = np.asarray(label)
    if np.isin(label, (WATER,)).any():
        raise ValueError("Kuro Siwo labels hold age-unknown water; kuro3 needs permanent / flood")
    out = np.full(label.shape, fmt.IGNORE, np.uint8)
    out[label == DRY], out[label == OLD], out[label == NEW] = 0, 1, 2
    out[label == UNKNOWN] = fmt.IGNORE
    return out


def water2_dw(label: np.ndarray) -> np.ndarray:
    label = np.asarray(label)
    out = np.where(label == DRY, 0, 1).astype(np.uint8)
    out[label == UNKNOWN] = fmt.IGNORE
    return out


def _cap(rows: list[dict], cap: int, seed: int) -> list[dict]:
    if not cap or len(rows) <= cap:
        return rows
    keyed = sorted(rows, key=lambda r: hashlib.sha256(f"{seed}|{r['tile_id']}".encode()).hexdigest())
    return sorted(keyed[:cap], key=lambda r: r["tile_id"])


def plan(rows: Iterable[Mapping], dataset: str, caps: Mapping[str, int] | None, seed: int,
         allow_test: bool) -> dict[str, list[dict]]:
    """Rows per official split after the caps; test splits only with the opt-in."""
    by: dict[str, list[dict]] = {}
    for r in rows:
        split = str(r.get("official_split") or "") if dataset != "c2sms" else hashed_split(str(r.get("event_id")), seed)
        if not split:
            continue
        if split in TEST_SPLITS[dataset] and not allow_test:
            continue
        by.setdefault(split, []).append(dict(r))
    return {s: _cap(rs, int((caps or {}).get(s, 0) or 0), seed) for s, rs in sorted(by.items())}


def hashed_split(event: str, seed: int) -> str:
    h = int(hashlib.sha256(f"{seed}|{event}".encode()).hexdigest()[:12], 16) / 16 ** 12
    edge = 0.0
    for name, share in C2SMS_SHARES:
        edge += share
        if h < edge:
            return name
    return C2SMS_SHARES[-1][0]


def _c2sms_optical(reader, row: Mapping, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    """(reflectance (B, H, W), clear mask, band names) of the S2 side of a C2S-MS chip on the S1 grid, or None."""
    from ..corpus.readers.c2sms import RASTER, alias
    from ..corpus.readers.rasters import read_raster, resample_to
    chip = reader.chips().get(str(row["native_id"]))
    if not chip or not chip.get("s2"):
        return None
    files = sorted(f for f in Path(chip["s2"]).rglob("*") if f.suffix.lower() in RASTER)
    bands, names = [], []
    for band in fmt.OPTICAL_BANDS:
        short = band[0] + band[1:].lstrip("0")                  # B02 -> B2
        path = alias(files, [band.lower(), short.lower()], label=False)
        if path is None:
            continue
        r = read_raster(path, [0])
        data = np.where(r.explicit_valid, r.data[..., 0], np.nan).astype(np.float32)
        bands.append(resample_to(data, shape, nearest=False) if data.shape != tuple(shape) else data)
        names.append(band)
    if len(names) < 2:
        return None
    refl = np.stack(bands)
    if np.nanmax(refl) > 5.0:                                    # stored as reflectance x 10000
        refl = refl / 10000.0
    clear = np.isfinite(refl).all(0) & (refl > 0).any(0)
    cloud = alias(files, ["labelcloud", "cloud"], label=True)
    if cloud is not None:
        c = read_raster(cloud, [0]).data[..., 0]
        c = resample_to(c, shape, nearest=True) if c.shape != tuple(shape) else c
        clear &= c == 0
    elif "B02" in names:
        clear &= refl[names.index("B02")] < 0.2                 # crude cloud test without a cloud label
    return refl, clear.astype(np.uint8), names


def _s2hand(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import rasterio
    with rasterio.open(path) as src:
        data = src.read().astype(np.float32)
    if data.shape[0] != len(S2HAND_BANDS):
        raise ValueError(f"{path}: {data.shape[0]} bands, expected 13")
    pick = [S2HAND_BANDS.index(b) for b in fmt.OPTICAL_BANDS]
    refl = data[pick] / 10000.0
    finite = np.isfinite(refl).all(0) & (refl > 0).any(0)
    clear = finite & (refl[0] < 0.2)                       # crude cloud test: bright blue is cloud
    return np.where(np.isfinite(refl), refl, np.nan), clear.astype(np.uint8)


def build(dataset: str, reader, root: str | Path, name: str, *, caps: Mapping[str, int] | None = None, seed: int = 0,
          allow_test: bool = False, runs_root: str | Path | None = None, config_digest: str = "",
          force: bool = False, optical: bool = True, cfg: Mapping | None = None) -> fmt.ChipSet:
    """Chip set `name` of `dataset` from its raw reader (corpus.readers.make_reader)."""
    if dataset not in TEST_SPLITS:
        raise ValueError(f"chips bench: unknown dataset {dataset!r} (known {sorted(TEST_SPLITS)})")
    if allow_test and runs_root is None:
        raise ValueError("chips bench: decoding an official test split needs runs_root (the exposure ledger)")
    rows = list(reader.discover())
    by_split = plan(rows, dataset, caps, seed, allow_test)
    w = fmt.open_writer(root, name, f"bench:{dataset}", {"caps": dict(caps or {}), "seed": seed,
                                                          "allow_official_test": bool(allow_test)}, force=force)
    fmt.configure(w, cfg)
    for split in TEST_SPLITS[dataset]:
        rs = by_split.get(split, [])
        if allow_test and rs:
            rec = ledger.append(ledger.ledger_path(runs_root), dataset=dataset, split=split, purpose="k0_decode",
                                ids=[r["tile_id"] for r in rs], config_digest=config_digest,
                                note=f"chips bench {name}")
            w.exposure.append({k: rec[k] for k in ("time", "dataset", "split", "purpose", "chips", "chip_digest",
                                                   "sha256")})
    if not allow_test:
        w.notes.append(f"official test splits {list(TEST_SPLITS[dataset])} not opened (no --allow-official-test)")
    errors: dict[str, int] = {}
    for split, rs in by_split.items():
        for r in rs:
            try:
                arrays, meta = _chip(dataset, reader, r, split, optical)
            except Exception as exc:  # noqa: BLE001 - one broken sample is counted, the set continues
                errors[type(exc).__name__] = errors.get(type(exc).__name__, 0) + 1
                log.warning(f"chips bench {dataset}: sample skipped ({type(exc).__name__}: {exc})"[:300])
                continue
            w.add(arrays, meta)
    w.notes.append(f"errors by type: {errors}" if errors else "no failed sample")
    return w.close({"dataset": dataset, "errors": errors,
                    "official_splits": {s: len(v) for s, v in by_split.items()}})


def _chip(dataset: str, reader, row: Mapping, split: str, optical: bool) -> tuple[dict, dict]:
    inputs = reader.load_inputs(row)
    post = np.asarray(inputs.post, np.float32)
    sar, names = [post[0], post[1]], ["post_vv", "post_vh"]
    pre = np.asarray(inputs.pre, np.float32)
    if pre.shape[0] >= 1:
        sar += [pre[-1][0], pre[-1][1]]
        names += ["pre_vv", "pre_vh"]
    if pre.shape[0] >= 2:
        sar += [pre[-2][0], pre[-2][1]]
        names += ["pre2_vv", "pre2_vh"]
    valid = np.isfinite(post).all(0)
    labels = reader._decode_labels(row)            # the caller has opted in (test) or the split is open
    if dataset == "kurosiwo":
        label, scheme = kuro3(labels.label), "kuro3"
    else:
        label, scheme = water2_dw(labels.label), "water2"
    arrays: dict[str, Any] = {"sar": np.stack(sar), "valid": valid.astype(np.uint8), "label": label}
    if labels.label_alt is not None:
        arrays["label_alt"] = water2_dw(labels.label_alt)
    meta = {"dataset": dataset, "chip_id": fmt.safe_id(row["tile_id"].replace("/", "__")),
            "event": row.get("event_id") or row["tile_id"], "cluster": row.get("event_id") or row["tile_id"],
            "split": split, "sar_channels": names, "label_scheme": scheme, "label_source": labels.label_source,
            "post_time": row.get("post_date", ""), "ref_time": "", "lag_hours": None, "independent": False,
            "source": f"bench:{row.get('native_id')}", "grid": inputs.grid.to_dict()}
    if dataset == "c2sms" and optical:
        got = _c2sms_optical(reader, row, valid.shape)
        if got is not None:
            arrays["optical"], arrays["optical_valid"], meta["optical_bands"] = got
    if dataset == "sen1floods11" and optical:
        files = reader._files(row)
        if "optical" in files:
            refl, clear = _s2hand(Path(files["optical"]))
            if refl.shape[-2:] == valid.shape:
                arrays["optical"], arrays["optical_valid"] = refl, clear
                meta["optical_bands"] = list(fmt.OPTICAL_BANDS)   # S2Hand dates: near the S1, not exact
    return arrays, meta
