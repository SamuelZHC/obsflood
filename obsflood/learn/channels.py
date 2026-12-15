"""Model input channels built from chip arrays, with fixed normalisation (no statistics are fitted). SAR dB values
outside the physical range SAR_DB_RANGE are missing (fill values), and every normalised channel is clipped to
+-INPUT_LIMIT.

A channel name maps to one array of a chip (obsflood.chips.format) and a fixed affine normalisation, so every chip
set, every run and every stage builds identical inputs. Non-finite values (and optical pixels marked invalid) become
0 after normalisation, which is the mean of the normalised channel.

    post_vv post_vh pre_vv pre_vh pre2_vv pre2_vh   Sentinel-1 dB                      (x − m) / 5
    dprime_vv dprime_vh                             d' against the archive             clip(x, −8, 8) / 3
    arch_vv arch_vh                                 archive mean dB                    (x − m) / 5
    B02 B03 B04 B08 B11 B12                         surface reflectance                (clip(x, 0, 1.5) − m) / s
    mndwi                                           (B03 − B11) / (B03 + B11)          x / 0.5
    optical_valid                                   1 clear optical pixel, else 0      x
    hand slope                                      HAND (m), slope (degrees)          (log1p(x) − 1.5), x / 10 − 0.5
    jrc                                             JRC occurrence / 100               x / 100
"""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np

SAR_MEAN = {"vv": -11.0, "vh": -18.0}
SAR_DB_RANGE = (-60.0, 30.0)          # physical backscatter: values outside (fill values, artefacts) are missing
INPUT_LIMIT = 30.0                    # every normalised channel is clipped to +-INPUT_LIMIT (a safety net)
OPT_STATS = {"B02": (0.08, 0.06), "B03": (0.10, 0.06), "B04": (0.10, 0.07), "B08": (0.25, 0.10),
             "B11": (0.20, 0.09), "B12": (0.13, 0.08)}
SAR_NAMES = ("post_vv", "post_vh", "pre_vv", "pre_vh", "pre2_vv", "pre2_vh")
OPTICAL_NAMES = tuple(OPT_STATS) + ("mndwi", "optical_valid")
GROUPS = {
    "post": ("post_vv", "post_vh"),
    "pre": ("pre_vv", "pre_vh"),
    "pre2": ("pre2_vv", "pre2_vh"),
    "dprime": ("dprime_vv", "dprime_vh"),
    "archive": ("arch_vv", "arch_vh"),
    "optical": ("B02", "B03", "B04", "B08", "B11", "B12", "mndwi", "optical_valid"),
    "terrain": ("hand", "slope"),
    "jrc": ("jrc",),
}


class ChannelError(KeyError):
    """A channel is unknown or its array is missing from a chip."""


def expand(spec: Sequence[str] | str) -> list[str]:
    """Channel names from names and group names ('post', 'pre', ...); duplicates removed, order kept."""
    items = [spec] if isinstance(spec, str) else list(spec)
    out: list[str] = []
    for item in items:
        names = GROUPS.get(str(item), (str(item),))
        for n in names:
            if n not in out:
                out.append(n)
    for n in out:
        if n not in _BUILDERS:
            raise ChannelError(f"unknown channel {n!r} (known: {sorted(_BUILDERS)}; groups {sorted(GROUPS)})")
    return out


def _sar(name: str) -> Callable[[Mapping], np.ndarray]:
    pol = name.rsplit("_", 1)[1]

    def build(chip: Mapping) -> np.ndarray:
        channels = list(chip["meta"].get("sar_channels") or [])
        if name not in channels:
            raise ChannelError(f"chip {chip['meta'].get('chip_id')}: no SAR channel {name} (has {channels})")
        return (_physical(chip["sar"][channels.index(name)]) - SAR_MEAN[pol]) / 5.0
    return build


def _physical(db: np.ndarray) -> np.ndarray:
    """dB values outside SAR_DB_RANGE (fill values, artefacts) become NaN: treated as missing (0 after
    normalisation), never as extreme backscatter."""
    x = np.asarray(db, np.float32)
    with np.errstate(invalid="ignore"):
        return np.where((x < SAR_DB_RANGE[0]) | (x > SAR_DB_RANGE[1]), np.nan, x)


def _need(chip: Mapping, key: str) -> np.ndarray:
    if key not in chip:
        raise ChannelError(f"chip {chip['meta'].get('chip_id')}: no array {key!r}")
    return chip[key]


def _dprime(index: int) -> Callable[[Mapping], np.ndarray]:
    return lambda chip: np.clip(_need(chip, "dprime")[index].astype(np.float32), -8.0, 8.0) / 3.0


def _arch(index: int, pol: str) -> Callable[[Mapping], np.ndarray]:
    return lambda chip: (_physical(_need(chip, "arch_mean")[index]) - SAR_MEAN[pol]) / 5.0


def _band(chip: Mapping, band: str) -> np.ndarray:
    bands = list(chip["meta"].get("optical_bands") or [])
    if band not in bands:
        raise ChannelError(f"chip {chip['meta'].get('chip_id')}: no optical band {band} (has {bands})")
    x = _need(chip, "optical")[bands.index(band)].astype(np.float32)
    ok = _need(chip, "optical_valid").astype(bool)
    return np.where(ok, x, np.nan)


def _optical(band: str) -> Callable[[Mapping], np.ndarray]:
    mean, sd = OPT_STATS[band]
    return lambda chip: (np.clip(_band(chip, band), 0.0, 1.5) - mean) / sd


def _mndwi(chip: Mapping) -> np.ndarray:
    g, s = _band(chip, "B03"), _band(chip, "B11")
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (g - s) / (g + s)
    return np.clip(v, -1.0, 1.0) / 0.5


_BUILDERS: dict[str, Callable[[Mapping], np.ndarray]] = {
    **{n: _sar(n) for n in SAR_NAMES},
    "dprime_vv": _dprime(0), "dprime_vh": _dprime(1),
    "arch_vv": _arch(0, "vv"), "arch_vh": _arch(1, "vh"),
    **{b: _optical(b) for b in OPT_STATS},
    "mndwi": _mndwi,
    "optical_valid": lambda chip: _need(chip, "optical_valid").astype(np.float32),
    "hand": lambda chip: np.log1p(np.clip(_need(chip, "hand").astype(np.float32), 0.0, 500.0)) - 1.5,
    "slope": lambda chip: _need(chip, "slope").astype(np.float32) / 10.0 - 0.5,
    "jrc": lambda chip: np.where(_need(chip, "jrc") == 255, np.nan, _need(chip, "jrc").astype(np.float32)) / 100.0,
}


def arrays_needed(names: Sequence[str]) -> set[str]:
    """Chip array keys the channels read."""
    need: set[str] = {"valid"}
    for n in names:
        if n in SAR_NAMES:
            need.add("sar")
        elif n.startswith("dprime"):
            need.add("dprime")
        elif n.startswith("arch"):
            need.add("arch_mean")
        elif n in OPTICAL_NAMES:
            need |= {"optical", "optical_valid"}
        else:
            need.add(n)
    return need


def available(chip: Mapping, names: Sequence[str]) -> bool:
    try:
        build(chip, names)
    except ChannelError:
        return False
    return True


def build(chip: Mapping, names: Sequence[str]) -> np.ndarray:
    """(C, H, W) float32 model input; non-finite values set to 0."""
    out = np.stack([_BUILDERS[n](chip) for n in names]).astype(np.float32)
    out[~np.isfinite(out)] = 0.0
    return np.clip(out, -INPUT_LIMIT, INPUT_LIMIT)


def optical_indices(names: Sequence[str]) -> list[int]:
    return [i for i, n in enumerate(names) if n in OPTICAL_NAMES]


def sar_indices(names: Sequence[str]) -> list[int]:
    return [i for i, n in enumerate(names) if n not in OPTICAL_NAMES]
