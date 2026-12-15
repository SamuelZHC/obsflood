"""Scoring of binary water predictions: per-chip records pooled per event.

A chip record holds the 2 x 2 counts of a binary water prediction against the chip's water label (255 and invalid
pixels ignored), the label-water pixels and hits per Sentinel-1 evidence tier (visible, weak, none, excluded; flood
water only: permanent water, JRC occurrence >= permanent_jrc or WorldCover 80, has a bucket of its own), and,
for a non-flood chip (labelled water share at most `nonflood_max_water` with at least `min_valid` of the chip
labelled), its false-alarm pixels. Event records are sums of chip records; every rate is derived from the sums
(pooled over the event's chips).
"""
from __future__ import annotations

from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .. import evidence
from ..learn import channels as ch
from ..learn import data as D
from ..learn import metrics as M

TIER_NAMES = ("visible", "weak", "none", "excluded")
BUCKETS = TIER_NAMES + ("permanent",)
COUNT_KEYS = ("tp", "fp", "fn", "tn", "chips", "nonflood_chips", "nonflood_fp", "nonflood_px") + \
    tuple(f"w_{t}" for t in BUCKETS) + tuple(f"h_{t}" for t in BUCKETS)
SCORE_KEYS = ("iou", "f1", "recall", "precision") + tuple(f"rec_{t}" for t in TIER_NAMES[:3]) + ("rec_permanent",)
DEFAULTS = {"nonflood_max_water": 0.001, "min_valid": 0.5, "permanent_jrc": 50}
LABEL_KEYS = ("label", "valid", "dprime", "geom", "archive_depth", "jrc", "worldcover")


def settings(raw: Mapping | None = None) -> dict:
    """The scoring settings a chip record needs: DEFAULTS with the same keys of `raw` (e.g. the `scoring` section;
    its other keys, such as max_chips_per_event, belong to the design)."""
    merged = {**DEFAULTS, **dict(raw or {})}
    return {k: merged[k] for k in DEFAULTS}


def chip_record(chip: Mapping, pred: np.ndarray, s: Mapping, ev_cfg: Mapping | None = None) -> dict:
    """The counts of one chip; `pred` a boolean (H, W) water prediction."""
    y = D.target(chip, "water2")
    pred = np.asarray(pred, bool)
    cm = M.binary_cm(y, pred)
    known = y != D.IGNORE
    rec = {k: 0 for k in COUNT_KEYS}
    rec.update({"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1]), "chips": 1})
    n_known = int(known.sum())
    water = known & (y == 1)
    if n_known >= float(s["min_valid"]) * y.size and water.sum() <= float(s["nonflood_max_water"]) * n_known:
        rec["nonflood_chips"] = 1
        rec["nonflood_fp"] = int((pred & known & (y == 0)).sum())
        rec["nonflood_px"] = int((known & (y == 0)).sum())
    perm = np.zeros(y.shape, bool)
    if "jrc" in chip:
        j = np.asarray(chip["jrc"])
        perm |= (j != 255) & (j >= int(s.get("permanent_jrc", 50)))
    if "worldcover" in chip:
        perm |= np.asarray(chip["worldcover"]) == 80
    rec["w_permanent"] = int((water & perm).sum())
    rec["h_permanent"] = int((water & perm & pred).sum())
    tiers = evidence.chip_tiers(chip, ev_cfg)
    if tiers is not None:
        for code, name in enumerate(TIER_NAMES):
            m = water & ~perm & (tiers == code)
            rec[f"w_{name}"] = int(m.sum())
            rec[f"h_{name}"] = int((m & pred).sum())
    return rec


def add(a: dict, b: Mapping) -> dict:
    for k in COUNT_KEYS:
        a[k] = a.get(k, 0) + int(b.get(k, 0))
    return a


def rates(rec: Mapping) -> dict:
    """IoU, F1, recall, precision (%) and tier recalls (%) of summed counts. Without labelled water (tp + fn = 0)
    the scores are undefined (NaN), never 0: such events are left out of every IoU-based summary."""
    s = M.binary_scores(np.array([[rec["tn"], rec["fp"]], [rec["fn"], rec["tp"]]]))
    out = {"iou": 100 * s["iou"], "f1": 100 * s["f1"], "recall": 100 * s["recall"],
           "precision": 100 * s["precision"]}
    if int(rec["tp"]) + int(rec["fn"]) == 0:
        out = {k: float("nan") for k in out}
    for t in TIER_NAMES[:3] + ("permanent",):
        w = rec.get(f"w_{t}", 0)
        out[f"rec_{t}"] = 100.0 * rec.get(f"h_{t}", 0) / w if w else float("nan")
    return out


def by_event(records: Iterable[tuple[str, Mapping]]) -> dict[str, dict]:
    """{event: summed counts} of (event, chip record) pairs."""
    out: dict[str, dict] = {}
    for event, rec in records:
        add(out.setdefault(str(event), {}), rec)
    return out


def nonflood_rate(events: Iterable[Mapping]) -> dict:
    """Pooled false-alarm share on non-flood chips: {'chips', 'pixels', 'false_alarm_pixels', 'rate'}."""
    chips = px = fp = 0
    for rec in events:
        chips += int(rec.get("nonflood_chips", 0))
        px += int(rec.get("nonflood_px", 0))
        fp += int(rec.get("nonflood_fp", 0))
    return {"chips": chips, "pixels": px, "false_alarm_pixels": fp, "rate": fp / px if px else float("nan")}


class _ChipInputs(Dataset):
    """Model input (C, H, W) and the arrays scoring needs, chip by chip (whole chips, no augmentation)."""

    def __init__(self, chipset, rows: Sequence[Mapping], channels: Sequence[str], extra: Sequence[str] = LABEL_KEYS):
        self.chipset, self.rows = chipset, list(rows)
        self.names = ch.expand(channels)
        self.keys = sorted(ch.arrays_needed(self.names) | set(extra))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        chip = self.chipset.load(self.rows[i], self.keys)
        return {"x": torch.from_numpy(ch.build(chip, self.names)), "chip": chip, "index": i}


def _first(batch):
    return batch[0]


@torch.no_grad()
def predict_chips(model: torch.nn.Module, chipset, rows: Sequence[Mapping], channels: Sequence[str], device, *,
                  workers: int = 2, amp: bool = True,
                  consume: Callable[[Mapping, Mapping, np.ndarray], Any]) -> None:
    """Run the model over the chips (one at a time, loading in `workers` processes) and call
    consume(row, chip, water_logit) for each."""
    from ..learn.train import amp_dtype
    model.eval().to(device)
    ds = _ChipInputs(chipset, rows, channels)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=int(workers), collate_fn=_first)
    use_amp = amp and device.type == "cuda"
    for item in loader:
        x = item["x"][None].to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype(device), enabled=use_amp):
            logits = model({"x": x})["logits"]
        z = D.water_logit(logits[0].float().cpu().numpy(), "water2")
        consume(ds.rows[item["index"]], item["chip"], z)
