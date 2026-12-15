"""The label interface: D/O/N/W/U codes from water masks, the evaluation targets a label supports, the NR target
against the declared reference water, and the amodal trust table.

Codes (schema): DRY 0, OLD 1, NEW 2, WATER 3 (water of unasserted age), UNKNOWN 255.
Targets (as evaluate/hist.py scores them):
  W   positives O/N/W, negatives D                        every dataset
  N   positives N, negatives D/O (W skipped)              datasets asserting DON only (None for DW)
  NR  positives water where R == 0, negatives every other known label where R is known (0 or 1); R unknown skipped
Amodal trust: whether a labelled pixel supervises the amodal head, by label protocol (the labels' label_source),
observability stratum (schema.OBS_*), land cover (schema.COVER_*: open, canopy, built, unknown) and class. A SAR
expert (sar_expert) or an S1-side annotator (s1_side) cannot see water the SAR does not show. Where water would be
hidden from the SAR - the hidden stratum under canopy or in built-up areas - their DRY is therefore not evidence of
dry land: unknown for the amodal head. The stratum alone is not that criterion: it is defined by the darkening that
was observed (d' < 1), and unchanged open land falls in it too (d' of stable land is centred near 0), where flood
water would have darkened the pixel and an expert's DRY is real evidence. Every other cell keeps its label.
`labels.amodal_trust` overrides cells, per stratum either for every cover or per cover:
    labels:
      amodal_trust:
        sar_expert: {hidden: {D: false}}                     # every cover of the stratum
        s1_side: {hidden: {unknown: {D: false}}}             # one cover
        "*": {excluded: {O: false}}            # '*' applies to every protocol before its own entries
Within one entry the every-cover classes apply before the per-cover ones.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from ..config import get
from ..schema import (ASSERTS, COVER_NAMES, COVER_UNKNOWN, DRY, LABEL_NAMES, NEW, OBS_NAMES, OLD, UNKNOWN, WATER)

CLASS_CODES = {"D": DRY, "O": OLD, "N": NEW, "W": WATER}
WATER_CODES = (OLD, NEW, WATER)
OBS_ORDER = tuple(OBS_NAMES[k] for k in sorted(OBS_NAMES))           # visible, ambiguous, hidden, excluded
COVER_ORDER = tuple(COVER_NAMES[k] for k in sorted(COVER_NAMES))     # open, canopy, built, unknown
# Protocols whose annotators saw only the SAR: their dry calls where water would be hidden (hidden stratum under
# canopy or built-up) are not trusted (module doc)
SAR_ONLY_PROTOCOLS = ("sar_expert", "s1_side")
DEFAULT_UNTRUSTED = {p: {"hidden": {"canopy": {"D": False}, "built": {"D": False}}} for p in SAR_ONLY_PROTOCOLS}
REFWATER_CODES = (0, 1, 255)


# ------------------------------------------------------------------ codes
def three_class(all_water: Any, flood: Any = None, unknown: Any = None) -> np.ndarray:
    """Schema codes (H, W) uint8 from boolean masks: UNKNOWN where `unknown`; NEW where `flood`; OLD where water and
    not flood; DRY elsewhere. `flood=None` (a dataset that asserts no age) gives WATER for every water pixel.
    A flood pixel outside `all_water` is a contradiction and raises ValueError (flood water is water)."""
    water = _bool(all_water, "all_water")
    out = np.full(water.shape, DRY, np.uint8)
    if flood is None:
        out[water] = WATER
    else:
        new = _bool(flood, "flood")
        if new.shape != water.shape:
            raise ValueError(f"flood mask shape {new.shape} differs from all_water {water.shape}")
        bad = new & ~water
        if bad.any():
            raise ValueError(f"three_class: {int(bad.sum())} flood pixel(s) outside all_water")
        out[water] = OLD
        out[new] = NEW
    if unknown is not None:
        unk = _bool(unknown, "unknown")
        if unk.shape != water.shape:
            raise ValueError(f"unknown mask shape {unk.shape} differs from all_water {water.shape}")
        out[unk] = UNKNOWN
    return out


def _bool(mask: Any, name: str) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a (H, W) mask, got shape {arr.shape}")
    if arr.dtype != bool:
        values = np.unique(arr)
        if not np.isin(values, (0, 1)).all():
            raise ValueError(f"{name} must be boolean (0/1), got values {values[:8].tolist()}")
        arr = arr.astype(bool)
    return arr


def check_codes(label: Any, asserts: str | None = None) -> np.ndarray:
    """The label as a (H, W) integer array of schema codes; ValueError for other codes, or for O/N codes in a
    dataset that asserts DW (an age it does not assert)."""
    lab = np.asarray(label)
    if lab.ndim != 2:
        raise ValueError(f"label must be (H, W), got shape {lab.shape}")
    known = np.isin(lab, tuple(LABEL_NAMES))
    if not known.all():
        raise ValueError(f"label holds codes outside the schema {sorted(LABEL_NAMES)}: "
                         f"{np.unique(lab[~known])[:8].tolist()}")
    if asserts is not None:
        asserts = _asserts(asserts)
        if asserts == "DW" and np.isin(lab, (OLD, NEW)).any():
            raise ValueError("a DW label holds O/N codes (an age the protocol does not assert)")
    return lab


def _asserts(asserts: Any) -> str:
    text = str(asserts or "").strip().upper()
    if text not in ASSERTS:
        raise ValueError(f"asserts {asserts!r} not in {ASSERTS}")
    return text


# ------------------------------------------------------------------ targets
def targets(label: Any, asserts: str) -> dict[str, tuple[np.ndarray, np.ndarray] | None]:
    """{"W": (pos, neg), "N": (pos, neg) or None}: boolean masks per target (module docstring). N exists only for
    datasets asserting DON; there a WATER code (age unasserted) is neither positive nor negative."""
    asserts = _asserts(asserts)
    lab = check_codes(label, asserts)
    water = np.isin(lab, WATER_CODES)
    dry = lab == DRY
    out: dict[str, tuple[np.ndarray, np.ndarray] | None] = {"W": (water, dry)}
    out["N"] = (lab == NEW, dry | (lab == OLD)) if asserts == "DON" else None
    return out


def nr_target(label: Any, refwater: Any) -> tuple[np.ndarray, np.ndarray]:
    """(pos, neg) of target NR: water outside the declared reference water R (refwater 0) against every other known
    label where R is known; pixels with R unknown (255) or an unknown label are neither."""
    lab = check_codes(label)
    ref = np.asarray(refwater)
    if ref.shape != lab.shape:
        raise ValueError(f"refwater shape {ref.shape} differs from label shape {lab.shape}")
    ok = np.isin(ref, REFWATER_CODES)
    if not ok.all():
        raise ValueError(f"refwater holds codes outside {REFWATER_CODES}: {np.unique(ref[~ok])[:8].tolist()}")
    water = np.isin(lab, WATER_CODES)
    known = lab != UNKNOWN
    r0, r1 = ref == 0, ref == 1
    pos = water & r0
    neg = known & ~pos & (r0 | r1)
    return pos, neg


# ------------------------------------------------------------------ amodal trust
def amodal_trust(cfg: Mapping | None = None,
                 protocols: Sequence[str] = ()) -> dict[str, dict[str, dict[str, dict[str, bool]]]]:
    """protocol -> obs stratum name -> cover name -> class letter (D/O/N/W) -> supervise the amodal head (bool).

    Rows: the default protocols, the ones named in `labels.amodal_trust`, `protocols`, and '*' (any other
    protocol). Defaults: everything True except DRY in the hidden stratum under canopy or built-up for SAR-only
    protocols (module doc)."""
    overrides = get(cfg or {}, "labels.amodal_trust", None) or {}
    if not isinstance(overrides, Mapping):
        raise ValueError(f"labels.amodal_trust must be a mapping, got {type(overrides).__name__}")
    names = sorted({"*", *SAR_ONLY_PROTOCOLS, *(str(p) for p in protocols if p), *(str(k) for k in overrides)})
    table = {}
    for name in names:
        rows = {obs: {cover: {c: True for c in CLASS_CODES} for cover in COVER_ORDER} for obs in OBS_ORDER}
        layers = [DEFAULT_UNTRUSTED.get(name, {})]
        if name != "*":
            layers.append(overrides.get("*", {}))
        layers.append(overrides.get(name, {}))
        for layer in layers:
            _apply(rows, layer, name)
        table[name] = rows
    return table


def _apply(rows: dict, layer: Mapping, protocol: str) -> None:
    """Apply one override layer {stratum: {class: bool, cover: {class: bool}}}: the classes given directly hold for
    every cover of the stratum and apply first, the per-cover ones after them."""
    if not isinstance(layer, Mapping):
        raise ValueError(f"labels.amodal_trust.{protocol} must map strata to classes or covers")
    for obs, entries in layer.items():
        if obs not in rows:
            raise ValueError(f"labels.amodal_trust.{protocol}: unknown stratum {obs!r} (known: {list(OBS_ORDER)})")
        if not isinstance(entries, Mapping):
            raise ValueError(f"labels.amodal_trust.{protocol}.{obs} must map classes (D/O/N/W) to true/false or "
                             f"covers ({', '.join(COVER_ORDER)}) to such maps")
        every = {k: v for k, v in entries.items() if str(k) not in COVER_ORDER}
        for cover in COVER_ORDER:
            _apply_classes(rows[obs][cover], every, f"{protocol}.{obs}")
        for cover in COVER_ORDER:
            if cover in entries:
                if not isinstance(entries[cover], Mapping):
                    raise ValueError(f"labels.amodal_trust.{protocol}.{obs}.{cover} must map classes (D/O/N/W) to "
                                     "true/false")
                _apply_classes(rows[obs][cover], entries[cover], f"{protocol}.{obs}.{cover}")


def _apply_classes(row: dict, classes: Mapping, where: str) -> None:
    for cls, value in classes.items():
        key = str(cls).upper()
        if key not in CLASS_CODES:
            raise ValueError(f"labels.amodal_trust.{where}: unknown class or cover {cls!r} (classes D, O, N, W; "
                             f"covers {', '.join(COVER_ORDER)})")
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"labels.amodal_trust.{where}.{cls} must be true or false")
        row[key] = bool(value)


def trust_lut(protocols: Sequence[str], cfg: Mapping | None = None) -> np.ndarray:
    """A lookup table (P, 4, 4, 256) bool: [protocol index, obs code, cover code, label code] -> supervise. UNKNOWN
    (and any code outside D/O/N/W) is never supervised. Index it as lut[protocol, obs, cover, label] (numpy or
    torch after conversion)."""
    protocols = [str(p or "") for p in protocols]
    table = amodal_trust(cfg, [p for p in protocols if p])
    out = np.zeros((len(protocols), len(OBS_ORDER), len(COVER_ORDER), 256), bool)
    for i, name in enumerate(protocols):
        rows = table.get(name) or table["*"]
        for o, obs in enumerate(OBS_ORDER):
            for c, cover in enumerate(COVER_ORDER):
                for cls, code in CLASS_CODES.items():
                    out[i, o, c, code] = rows[obs][cover][cls]
    return out


def amodal_mask(label: Any, obs: Any, label_source: str, cfg: Mapping | None = None, *,
                cover: Any = None) -> np.ndarray:
    """(H, W) bool: the labelled pixels that supervise the amodal head (unknown labels never do). `cover` holds
    schema.COVER_* codes; None reads every pixel as cover unknown."""
    lab = check_codes(label)
    o = np.asarray(obs)
    if o.shape != lab.shape:
        raise ValueError(f"obs shape {o.shape} differs from label shape {lab.shape}")
    if not np.isin(o, range(len(OBS_ORDER))).all():
        raise ValueError(f"obs holds codes outside 0..{len(OBS_ORDER) - 1}")
    c = np.full(lab.shape, COVER_UNKNOWN, np.int64) if cover is None else np.asarray(cover)
    if c.shape != lab.shape:
        raise ValueError(f"cover shape {c.shape} differs from label shape {lab.shape}")
    if not np.isin(c, range(len(COVER_ORDER))).all():
        raise ValueError(f"cover holds codes outside 0..{len(COVER_ORDER) - 1}")
    lut = trust_lut([label_source], cfg)[0]
    return lut[o.astype(np.int64), c.astype(np.int64), lab.astype(np.int64)]


def amodal_label(label: Any, obs: Any, label_source: str, cfg: Mapping | None = None, *,
                 cover: Any = None) -> np.ndarray:
    """The label with untrusted pixels set to UNKNOWN (uint8), the amodal head's supervision."""
    lab = check_codes(label)
    out = lab.astype(np.uint8, copy=True)
    out[~amodal_mask(lab, obs, label_source, cfg, cover=cover)] = UNKNOWN
    return out
