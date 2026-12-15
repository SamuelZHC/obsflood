"""Segmentation metrics: confusion matrices, per-class IoU and F1, and the two official-benchmark conventions.

Kuro Siwo (Bountos et al. 2024): one confusion matrix pooled over the split; F1 and IoU per class; mIoU over the
three classes; F1 of water = permanent ∪ flood against no water.
Sen1Floods11 (Bonafilia et al. 2020): IoU of the water class computed per chip and averaged over chips (chips whose
union is empty are left out and counted); the pooled IoU is reported beside it.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

IGNORE = 255


def confusion(truth: np.ndarray, pred: np.ndarray, k: int, mask: np.ndarray | None = None) -> np.ndarray:
    """k x k matrix, rows truth, columns prediction; truth 255 (and mask False) ignored."""
    t = np.asarray(truth).ravel().astype(np.int64)
    p = np.asarray(pred).ravel().astype(np.int64)
    keep = t != IGNORE
    if mask is not None:
        keep &= np.asarray(mask).ravel().astype(bool)
    t, p = t[keep], p[keep]
    if t.size and (t.max() >= k or t.min() < 0 or p.max() >= k or p.min() < 0):
        raise ValueError(f"confusion: codes outside 0..{k - 1}")
    return np.bincount(t * k + p, minlength=k * k).reshape(k, k)


def per_class(cm: np.ndarray) -> dict:
    cm = np.asarray(cm, np.float64)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(tp + fp + fn > 0, tp / (tp + fp + fn), np.nan)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
    return {"iou": iou, "f1": f1, "support": cm.sum(1)}


def binary_from(cm: np.ndarray, positive: Sequence[int]) -> np.ndarray:
    """2 x 2 matrix of `positive` classes against the rest."""
    cm = np.asarray(cm)
    pos = np.zeros(cm.shape[0], bool)
    pos[list(positive)] = True
    return np.array([[cm[~pos][:, ~pos].sum(), cm[~pos][:, pos].sum()],
                     [cm[pos][:, ~pos].sum(), cm[pos][:, pos].sum()]])


def binary_scores(cm2: np.ndarray) -> dict:
    """IoU, F1, precision, recall, balanced accuracy, accuracy of a 2 x 2 matrix (class 1 positive)."""
    cm2 = np.asarray(cm2, np.float64)
    tn, fp, fn, tp = cm2[0, 0], cm2[0, 1], cm2[1, 0], cm2[1, 1]

    def div(a, b):
        return float(a / b) if b > 0 else float("nan")
    rec, spec = div(tp, tp + fn), div(tn, tn + fp)
    return {"iou": div(tp, tp + fp + fn), "f1": div(2 * tp, 2 * tp + fp + fn), "precision": div(tp, tp + fp),
            "recall": rec, "specificity": spec, "balanced_accuracy": float(np.nanmean([rec, spec]))
            if not (np.isnan(rec) and np.isnan(spec)) else float("nan"),
            "accuracy": div(tp + tn, cm2.sum()), "pixels": int(cm2.sum()), "positives": int(tp + fn)}


def binary_cm(truth: np.ndarray, pred: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """2 x 2 matrix of boolean predictions against 0/1 truth (255 ignored)."""
    return confusion(truth, np.asarray(pred).astype(np.uint8), 2, mask)


def kuro_metrics(cm: np.ndarray) -> dict:
    """Kuro Siwo metrics of a pooled 3 x 3 matrix (0 no water, 1 permanent water, 2 flood), in percent."""
    pc = per_class(cm)
    water = binary_scores(binary_from(cm, (1, 2)))
    return {"miou": 100 * float(np.nanmean(pc["iou"])), "f1_flood": 100 * float(pc["f1"][2]),
            "f1_permanent": 100 * float(pc["f1"][1]), "f1_water": 100 * water["f1"],
            "f1_no_water": 100 * float(pc["f1"][0]), "iou_flood": 100 * float(pc["iou"][2]),
            "iou_permanent": 100 * float(pc["iou"][1]), "iou_no_water": 100 * float(pc["iou"][0]),
            "pixels": int(np.asarray(cm).sum())}


def s11_metrics(chip_cms: Iterable[np.ndarray]) -> dict:
    """Sen1Floods11 metrics of per-chip 2 x 2 matrices: mean per-chip water IoU (empty unions left out), pooled IoU."""
    ious, empty, pooled = [], 0, np.zeros((2, 2))
    for cm in chip_cms:
        cm = np.asarray(cm)
        pooled = pooled + cm
        s = binary_scores(cm)
        if np.isnan(s["iou"]):
            empty += 1
        else:
            ious.append(s["iou"])
    total = binary_scores(pooled)
    return {"mean_iou": float(np.mean(ious)) if ious else float("nan"), "pooled_iou": total["iou"],
            "pooled_f1": total["f1"], "chips_scored": len(ious), "chips_empty_union": empty}


def task_summary(task: str, cm: np.ndarray) -> dict:
    """The selection metrics of a pooled matrix: kuro3 -> mIoU (%), water2 -> water IoU (%)."""
    if task == "kuro3":
        return kuro_metrics(cm)
    s = binary_scores(cm)
    return {"iou_water": 100 * s["iou"], "f1_water": 100 * s["f1"], "recall": 100 * s["recall"],
            "precision": 100 * s["precision"], "pixels": s["pixels"]}


def select_value(task: str, summary: dict, select: str = "auto") -> float:
    key = {"auto": "miou" if task == "kuro3" else "iou_water"}.get(select, select)
    if key not in summary:
        raise KeyError(f"selection metric {key!r} not in {sorted(summary)}")
    v = summary[key]
    return float("-inf") if v is None or not np.isfinite(v) else float(v)
