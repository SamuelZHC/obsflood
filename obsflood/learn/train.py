"""Epoch-based training, evaluation and prediction of round-6 networks.

`fit` trains for `recipe.epochs` epochs (or until `max_minutes`), evaluates on the validation dataset every
`val_every` epochs and keeps the state with the best selection metric; the best state is loaded back into the model
and written to <out>/model.pt with train.json beside it. A finished run (DONE) is reloaded instead of retrained.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from ..chips import format as fmt
from ..console import get_logger, progress
from ..io import is_done, read_json, save_npz, touch_done, write_json
from . import channels as ch
from . import data as D
from . import metrics as M

log = get_logger("learn")


@dataclass(frozen=True)
class Recipe:
    epochs: int = 20
    batch_size: int = 16
    optimizer: str = "adam"            # adam | adamw | sgd
    lr: float = 1e-3
    weight_decay: float = 0.0
    schedule: str = "cosine"           # cosine | constant
    warmup_epochs: float = 0.0
    crop: int = 0                      # 0: whole chips (all chips of a batch must then share one size)
    select: str = "auto"               # auto (mIoU for kuro3, pooled water IoU for water2), mean_chip_iou, or a key
                                       # of metrics.task_summary
    val_every: int = 1
    amp: bool = True
    grad_clip: float = 0.0
    class_weights: str = "none"        # none | balanced (inverse square-root frequency, normalised)
    max_chips_per_epoch: int = 0       # 0: every training chip in every epoch
    max_minutes: float = 0.0           # 0: no time limit
    num_workers: int = 2
    seed: int = 0
    kd_weight: float = 0.5             # distillation term weight (distill_sar)
    kd_temperature: float = 2.0
    ema: float = 0.0                   # >0: exponential moving average of the weights (evaluated and kept); 0: off
    select_after: int = 0              # epochs before which no state is selected (the warm-up epochs)

    @classmethod
    def from_mapping(cls, raw: Mapping | None, **override: Any) -> "Recipe":
        raw = {**dict(raw or {}), **override}
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"recipe: unknown keys {unknown} (known {sorted(known)})")
        r = cls(**raw)
        if r.epochs < 1 or r.batch_size < 1 or r.lr <= 0 or r.val_every < 1:
            raise ValueError(f"recipe: epochs, batch_size, val_every must be >= 1 and lr > 0 ({r})")
        if r.optimizer not in ("adam", "adamw", "sgd") or r.schedule not in ("cosine", "constant"):
            raise ValueError(f"recipe: optimizer {r.optimizer!r} / schedule {r.schedule!r} unknown")
        if r.class_weights not in ("none", "balanced"):
            raise ValueError(f"recipe: class_weights {r.class_weights!r} unknown")
        if r.crop and r.crop < 32:
            raise ValueError("recipe: crop must be 0 or at least 32 px")
        if not 0.0 <= r.ema < 1.0 or r.select_after < 0:
            raise ValueError("recipe: ema must lie in [0, 1) and select_after be >= 0")
        return r


def amp_dtype(device) -> torch.dtype:
    """bfloat16 where the GPU supports it (the float32 range: no overflow of large activations), else float16."""
    if getattr(device, "type", str(device)) == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def device_of(name: str | None = None) -> torch.device:
    if name and name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def _optimizer(model: nn.Module, r: Recipe, params=None):
    params = [p for p in (params if params is not None else model.parameters()) if p.requires_grad]
    if r.optimizer == "adam":
        return torch.optim.Adam(params, lr=r.lr, weight_decay=r.weight_decay)
    if r.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=r.lr, weight_decay=r.weight_decay)
    return torch.optim.SGD(params, lr=r.lr, momentum=0.9, weight_decay=r.weight_decay)


def _lr_lambda(r: Recipe, steps_per_epoch: int) -> Callable[[int], float]:
    total = max(1, r.epochs * steps_per_epoch)
    warm = int(round(r.warmup_epochs * steps_per_epoch))

    def f(step: int) -> float:
        if warm and step < warm:
            return (step + 1) / warm
        if r.schedule == "constant":
            return 1.0
        t = (step - warm) / max(1, total - warm)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))
    return f


def _loader(ds, batch_size: int, *, shuffle: bool, workers: int, seed: int, drop_last: bool = False):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers, generator=g,
                      drop_last=drop_last, pin_memory=torch.cuda.is_available(),
                      persistent_workers=False)


def _same_size(rows: Sequence[Mapping]) -> bool:
    return len({(int(r["height"]), int(r["width"])) for r in rows}) <= 1


def class_weight_tensor(ds: D.ChipDataset, mode: str, device) -> torch.Tensor | None:
    if mode == "none":
        return None
    freq = D.class_frequencies(ds)
    w = 1.0 / np.sqrt(np.maximum(freq, 1e-4))
    w = w / w.sum() * len(w)
    return torch.as_tensor(w, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate(model: nn.Module, ds: D.ChipDataset, device, *, batch_size: int = 8, amp: bool = True,
             workers: int = 0) -> dict:
    """{'pooled': K x K matrix, 'chips': (n, K, K) per-chip matrices, 'summary', 'loss'} on whole chips."""
    model.eval()
    k = D.num_classes(ds.task)
    bs = batch_size if (ds.crop or _same_size(ds.rows)) else 1
    chips = np.zeros((len(ds), k, k), np.int64)
    total, n = 0.0, 0
    use_amp = amp and device.type == "cuda"
    for batch in _loader(ds, bs, shuffle=False, workers=workers, seed=0):
        x, y = batch["x"].to(device, non_blocking=True), batch["y"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype(device), enabled=use_amp):
            logits = model({"x": x})["logits"]
        logits = logits.float()
        if (y != D.IGNORE).any():
            total += float(F.cross_entropy(logits, y, ignore_index=D.IGNORE, reduction="sum"))
            n += int((y != D.IGNORE).sum())
        pred = logits.argmax(1).cpu().numpy()
        yy = y.cpu().numpy()
        for j, idx in enumerate(batch["index"].tolist()):
            chips[idx] = M.confusion(yy[j], pred[j], k)
    pooled = chips.sum(0)
    summary = M.task_summary(ds.task, pooled)
    if ds.task == "water2":                       # the Sen1Floods11 convention: mean of per-chip water IoU
        summary["mean_chip_iou"] = 100 * M.s11_metrics(list(chips))["mean_iou"]
        events: dict[str, np.ndarray] = {}        # mean over events of the pooled event IoU (events with water)
        for row, cm in zip(ds.rows, chips):
            events[row["event"]] = events.get(row["event"], 0) + cm
        ious = [M.binary_scores(cm)["iou"] for cm in events.values() if cm[1].sum() > 0]
        summary["mean_event_iou"] = 100 * float(np.mean(ious)) if ious else float("nan")
    return {"pooled": pooled, "chips": chips, "summary": summary, "loss": total / max(n, 1)}


def fingerprint(value: Any) -> str:
    """sha256[:16] of a JSON-able value (sorted keys): the identity of a training run or a prediction set."""
    import hashlib
    from ..io import dumps
    return hashlib.sha256(dumps(value, indent=None, sort_keys=True).encode("utf-8")).hexdigest()[:16]


# recipe fields added after runs were trained: at their default they stay out of the fingerprint, so those runs are
# reused instead of trained again
_FP_DEFAULTS = {"ema": 0.0, "select_after": 0}


def run_fingerprint(model: nn.Module, train_ds: D.ChipDataset, val_ds: D.ChipDataset | None, recipe: Recipe,
                    teacher: nn.Module | None, extra: Mapping | None) -> str:
    from ..ledger import ids_digest
    shapes = sorted((k, list(v.shape)) for k, v in model.state_dict().items())
    rec = {k: v for k, v in asdict(recipe).items() if not (k in _FP_DEFAULTS and v == _FP_DEFAULTS[k])}
    return fingerprint({"recipe": rec, "task": train_ds.task, "channels": list(train_ds.channels),
                        "train": ids_digest(r["chip_id"] for r in train_ds.rows), "train_set": train_ds.chipset.name,
                        "val": ids_digest(r["chip_id"] for r in val_ds.rows) if val_ds is not None else "",
                        "network": dict((extra or {}).get("network") or {}), "state": shapes,
                        "teacher": sum(p.numel() for p in teacher.parameters()) if teacher is not None else 0})


def fit(model: nn.Module, train_ds: D.ChipDataset, val_ds: D.ChipDataset | None, recipe: Recipe, out: str | Path, *,
        device=None, teacher: nn.Module | None = None, extra: Mapping | None = None) -> dict:
    """Train (or reload a finished run with the same fingerprint) and return the run summary (train.json). A finished
    run whose recipe, channels, chips or network differ is trained again (its files are replaced)."""
    out = Path(out)
    device = device or device_of()
    fp = run_fingerprint(model, train_ds, val_ds, recipe, teacher, extra)
    if is_done(out) and (out / "model.pt").is_file():
        old = read_json(out / "train.json") if (out / "train.json").is_file() else {}
        if old.get("fingerprint") == fp:
            state = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(state["state_dict"])
            model.to(device)
            log.info(f"{out}: finished run reloaded")
            return old
        log.warning(f"{out}: a finished run with other settings exists; training again")
        (out / "DONE").unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    _seed(recipe.seed)
    model.to(device)
    if teacher is not None:
        teacher.to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    task = train_ds.task
    if not recipe.crop and not _same_size(train_ds.rows):
        raise ValueError("recipe.crop is 0 but training chips differ in size; set a crop")
    n_train = len(train_ds)
    if n_train == 0:
        raise ValueError(f"{out}: no training chips")
    per_epoch = min(n_train, recipe.max_chips_per_epoch) if recipe.max_chips_per_epoch else n_train
    bs = min(recipe.batch_size, per_epoch)
    steps = max(1, per_epoch // bs)
    opt = _optimizer(model, recipe)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(recipe, steps))
    use_amp = recipe.amp and device.type == "cuda"
    dtype = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)   # bfloat16 needs no scaling
    skipped_total = 0
    weights = class_weight_tensor(train_ds, recipe.class_weights, device)
    best, best_state, best_epoch, history = float("-inf"), None, -1, []
    ema_state = ({k: v.detach().clone() for k, v in model.state_dict().items()} if recipe.ema > 0 else None)
    ema_steps = 0
    start = time.time()
    stopped = ""
    rng = np.random.default_rng(recipe.seed)
    for epoch in range(recipe.epochs):
        train_ds.set_epoch(epoch)
        idx = rng.permutation(n_train)[:per_epoch] if per_epoch < n_train else np.arange(n_train)
        loader = _loader(Subset(train_ds, idx.tolist()), bs, shuffle=True, workers=recipe.num_workers,
                         seed=recipe.seed * 1000 + epoch, drop_last=True)
        model.train()
        losses, norms = [], []
        skipped = 0
        bar = progress(loader, total=steps, desc=f"{out.name} epoch {epoch + 1}/{recipe.epochs}", unit="batch",
                       leave=False)
        for batch in bar:
            x, y = batch["x"].to(device, non_blocking=True), batch["y"].to(device, non_blocking=True)
            if not (y != D.IGNORE).any():
                continue
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                logits = model({"x": x})["logits"]
            logits = logits.float()
            loss = F.cross_entropy(logits, y, weight=weights, ignore_index=D.IGNORE)
            if teacher is not None:
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                    tl = teacher({"x": x})["logits"]
                t = recipe.kd_temperature
                ok = (y != D.IGNORE).unsqueeze(1).float()
                kd = (F.kl_div(F.log_softmax(logits / t, 1), F.softmax(tl.float() / t, 1), reduction="none")
                      * ok).sum() / ok.sum().clamp_min(1.0)
                loss = (1 - recipe.kd_weight) * loss + recipe.kd_weight * (t * t) * kd
            if not torch.isfinite(loss):
                # a batch with a non-finite loss is skipped and its chips named; many of them stop the run
                skipped += 1
                chips = [train_ds.rows[int(i)]["chip_id"] for i in batch["index"][:4]]
                log.warning(f"{out.name}: non-finite loss at epoch {epoch} (input |x| max "
                            f"{float(torch.nan_to_num(x).abs().max()):.3g}, logits finite "
                            f"{bool(torch.isfinite(logits).all())}); batch skipped; chips {chips}")
                opt.zero_grad(set_to_none=True)
                if skipped > max(10, 0.05 * steps):
                    raise FloatingPointError(f"{out}: {skipped} batches with a non-finite loss in epoch {epoch}; "
                                             f"check the chips named above (python -m obsflood prepare chips check)")
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)                            # the gradient norm is recorded with or without clipping
            norms.append(float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), recipe.grad_clip if recipe.grad_clip > 0 else float("inf"))))
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema_state is not None:                       # warm-up of the decay: (1 + n) / (10 + n)
                ema_steps += 1
                d = min(recipe.ema, (1.0 + ema_steps) / (10.0 + ema_steps))
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.dtype.is_floating_point:
                            ema_state[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
                        else:
                            ema_state[k].copy_(v)
            losses.append(float(loss.detach()))
            if len(losses) % 20 == 0 and hasattr(bar, "set_postfix_str"):
                bar.set_postfix_str(f"loss {np.mean(losses[-20:]):.4f}", refresh=False)
        skipped_total += skipped
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else float("nan"),
                  "skipped_batches": skipped,
                  "grad_norm": float(np.mean([n for n in norms if np.isfinite(n)] or [float("nan")])),
                  "lr": float(opt.param_groups[0]["lr"]), "minutes": (time.time() - start) / 60}
        last = epoch == recipe.epochs - 1
        over = recipe.max_minutes and (time.time() - start) / 60 >= recipe.max_minutes
        if val_ds is not None and len(val_ds) and ((epoch + 1) % recipe.val_every == 0 or last or over):
            live = None
            if ema_state is not None:                       # evaluate (and keep) the averaged weights
                live = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_state)
            ev = evaluate(model, val_ds, device, batch_size=bs, amp=recipe.amp)
            value = M.select_value(task, ev["summary"], recipe.select)
            record.update({"val_loss": ev["loss"], "val": ev["summary"], "select": value})
            if value > best and (epoch + 1 > recipe.select_after or last or over):
                best, best_epoch = value, epoch
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            if live is not None:
                model.load_state_dict(live)
        history.append(record)
        log.info(f"{out.name}: epoch {epoch + 1}/{recipe.epochs} loss {record['train_loss']:.4f}"
                 + (f" val {record['select']:.2f}" if "select" in record else ""))
        if over:
            stopped = f"time budget of {recipe.max_minutes} min reached after epoch {epoch + 1}"
            break
    if best_state is None:                              # no validation: the last (averaged) state
        last_state = ema_state if ema_state is not None else model.state_dict()
        best_state = {k: v.detach().cpu() for k, v in last_state.items()}
        best_epoch = history[-1]["epoch"]
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state}, out / "model.pt")
    summary = {"fingerprint": fp, "recipe": asdict(recipe), "task": task, "channels": list(train_ds.channels),
               "train_chips": n_train, "val_chips": len(val_ds) if val_ds is not None else 0,
               "best_epoch": best_epoch, "best_select": None if not np.isfinite(best) else best,
               "stopped_early": stopped, "minutes": (time.time() - start) / 60, "history": history,
               "device": str(device), **dict(extra or {})}
    write_json(out / "train.json", summary)
    touch_done(out, {"best_epoch": best_epoch})
    return summary


@torch.no_grad()
def logits_of(model: nn.Module, x: np.ndarray | torch.Tensor, device, *, amp: bool = True) -> np.ndarray:
    """(K, H, W) float32 logits of one (C, H, W) input."""
    model.eval()
    t = torch.as_tensor(np.asarray(x, np.float32))[None].to(device)
    with torch.autocast(device_type=device.type, dtype=amp_dtype(device), enabled=amp and device.type == "cuda"):
        out = model({"x": t})["logits"]
    return out[0].float().cpu().numpy()


def predict(model: nn.Module, chipset: fmt.ChipSet, rows: Sequence[Mapping], channels: Sequence[str], task: str,
            out: str | Path, *, device=None, amp: bool = True, tag: str = "") -> Path:
    """The water logit z = log(p_water / p_dry) (float16, (H, W)) of every chip under <out>/<chip_id>.npz (one channel
    whatever the task: what every consumer reads, at half the size of the class logits). Files of the same model (`tag`, e.g. the
    run fingerprint) are kept (resume); predictions of another model in `out` are deleted first."""
    out = Path(out)
    device = device or device_of()
    names = ch.expand(channels)
    tag = tag or fingerprint({"state": [(k, float(v.float().abs().sum())) for k, v in model.state_dict().items()
                                        if v.is_floating_point()][:64], "channels": names, "task": task})
    if out.is_dir():
        old = read_json(out / "predict.json") if (out / "predict.json").is_file() else {}
        if old.get("tag") != tag:
            for f in out.glob("*.npz"):
                f.unlink()
            (out / "DONE").unlink(missing_ok=True)
    write_json(out / "predict.json", {"set": chipset.name, "task": task, "channels": names, "chips": len(rows),
                                      "tag": tag, "complete": False})
    keys = sorted(ch.arrays_needed(names))
    model.to(device)
    done = 0
    for r in rows:
        path = out / f"{r['chip_id']}.npz"
        if path.is_file():
            continue
        chip = chipset.load(r, keys)
        z = D.water_logit(logits_of(model, ch.build(chip, names), device, amp=amp), task)
        save_npz(path, {"z": z.astype(np.float16)}, meta={"chip_id": r["chip_id"], "task": task,
                                                                "set": chipset.name}, compress=False)
        done += 1
    write_json(out / "predict.json", {"set": chipset.name, "task": task, "channels": names, "chips": len(rows),
                                      "tag": tag, "complete": True})
    touch_done(out, {"chips": len(rows), "new": done})
    return out


def load_logits(pred_dir: str | Path, chip_id: str) -> np.ndarray:
    from ..io import load_npz
    return load_npz(Path(pred_dir) / f"{chip_id}.npz", ["logits"])["logits"].astype(np.float32)


def load_water_logit(pred_dir: str | Path, chip_id: str) -> np.ndarray:
    """(H, W) float32 water logit of a stored prediction ('z'; files with class logits are converted)."""
    from ..io import load_npz, npz_keys
    path = Path(pred_dir) / f"{chip_id}.npz"
    if "z" in npz_keys(path):
        return load_npz(path, ["z"])["z"].astype(np.float32)
    z = load_npz(path, ["logits"])["logits"].astype(np.float32)
    return D.water_logit(z, "kuro3" if z.shape[0] == 3 else "water2")


def load_model(model: nn.Module, run_dir: str | Path) -> nn.Module:
    state = torch.load(Path(run_dir) / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["state_dict"])
    return model
