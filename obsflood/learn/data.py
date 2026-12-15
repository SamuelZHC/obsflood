"""Targets and the chip dataset of round 6.

Tasks: `water2` (2 logits: dry, water; any label scheme through chips.format.water_of) and `kuro3` (3 logits: no
water, permanent water, flood; Kuro Siwo labels only). Pixels whose post image is invalid are ignored (255).
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ..chips import format as fmt
from . import channels as ch

TASKS = {"water2": 2, "kuro3": 3}
IGNORE = fmt.IGNORE


def num_classes(task: str) -> int:
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r} (known {sorted(TASKS)})")
    return TASKS[task]


def target(chip: Mapping, task: str, key: str = "label") -> np.ndarray:
    """(H, W) uint8 class codes of the task, 255 ignored."""
    num_classes(task)
    if key not in chip:
        raise KeyError(f"chip {chip['meta'].get('chip_id')}: no {key!r}")
    scheme = chip["meta"].get("label_scheme")
    label = np.asarray(chip[key])
    if task == "water2":
        out = fmt.water_of(label, scheme)
    else:
        if scheme != "kuro3":
            raise ValueError(f"task kuro3 needs kuro3 labels, chip {chip['meta'].get('chip_id')} has {scheme}")
        out = label.astype(np.uint8).copy()
    if "valid" in chip:
        out[np.asarray(chip["valid"]) == 0] = IGNORE
    return out


def water_probability(logits: np.ndarray | torch.Tensor, task: str):
    """Probability of water from task logits (K, H, W) or (B, K, H, W): softmax, then dry = class 0."""
    if isinstance(logits, torch.Tensor):
        p = torch.softmax(logits.float(), dim=-3)
        return 1.0 - p.select(-3, 0)
    z = np.asarray(logits, np.float32)
    z = z - z.max(axis=-3, keepdims=True)
    e = np.exp(z)
    return 1.0 - e.take(0, axis=-3) / e.sum(axis=-3)


def water_logit(logits: np.ndarray, task: str) -> np.ndarray:
    """log(p_water / p_dry) of task logits (K, H, W) (stable: log-sum-exp of the water classes minus the dry one)."""
    z = np.asarray(logits, np.float32)
    if z.shape[-3] == 2:
        return z[..., 1, :, :] - z[..., 0, :, :]
    water = z[..., 1:, :, :]
    m = water.max(axis=-3)
    lse = m + np.log(np.exp(water - m[..., None, :, :]).sum(axis=-3))
    return lse - z[..., 0, :, :]


def _crop_pad(x: np.ndarray, y: np.ndarray, size: int, rng: np.random.Generator | None):
    h, w = y.shape
    if h < size or w < size:
        ph, pw = max(0, size - h), max(0, size - w)
        x = np.pad(x, ((0, 0), (0, ph), (0, pw)))
        y = np.pad(y, ((0, ph), (0, pw)), constant_values=IGNORE)
        h, w = y.shape
    if rng is None:
        i, j = (h - size) // 2, (w - size) // 2
    else:
        i, j = int(rng.integers(0, h - size + 1)), int(rng.integers(0, w - size + 1))
    return x[:, i:i + size, j:j + size], y[i:i + size, j:j + size]


def augment(x: np.ndarray, y: np.ndarray, rng: np.random.Generator):
    k = int(rng.integers(0, 4))
    if k:
        x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k)
    if rng.random() < 0.5:
        x, y = x[:, :, ::-1], y[:, ::-1]
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


class ChipDataset(Dataset):
    """Model inputs and targets of chip-set rows; random crop and flips/rotations when `train`."""

    def __init__(self, chipset: fmt.ChipSet, rows: Sequence[Mapping], channels: Sequence[str], task: str, *,
                 crop: int | None = None, train: bool = False, label_key: str = "label", seed: int = 0,
                 cache: bool = False):
        self.chipset = chipset
        self.rows = list(rows)
        self.channels = ch.expand(channels)
        self.task = task
        num_classes(task)
        self.crop = int(crop) if crop else None
        self.train = bool(train)
        self.label_key = label_key
        self.seed = int(seed)
        self.keys = sorted(ch.arrays_needed(self.channels) | {label_key, "valid"})
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] | None = {} if cache else None
        self._epoch = 0

    def __len__(self) -> int:
        return len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def load(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        if self._cache is not None and index in self._cache:
            return self._cache[index]
        chip = self.chipset.load(self.rows[index], self.keys)
        x, y = ch.build(chip, self.channels), target(chip, self.task, self.label_key)
        if self._cache is not None:
            self._cache[index] = (x, y)
        return x, y

    def __getitem__(self, index: int) -> dict:
        x, y = self.load(index)
        rng = np.random.default_rng([self.seed, self._epoch, index]) if self.train else None
        if self.crop:
            x, y = _crop_pad(x, y, self.crop, rng)
        if self.train:
            x, y = augment(x, y, rng)
        return {"x": torch.from_numpy(np.ascontiguousarray(x)), "y": torch.from_numpy(y.astype(np.int64)),
                "index": index}


def class_frequencies(ds: ChipDataset, limit: int = 400) -> np.ndarray:
    """Pixel frequency of each class over (up to `limit`) chips of the dataset, ignoring 255."""
    k = num_classes(ds.task)
    counts = np.zeros(k, np.float64)
    step = max(1, len(ds) // max(1, limit))
    for i in range(0, len(ds), step):
        y = ds.load(i)[1]
        counts += np.bincount(y[y != IGNORE].ravel(), minlength=k)[:k]
    return counts / max(counts.sum(), 1.0)
