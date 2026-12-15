"""Stage `dropout` (check R10, reported; docs/dev/R15_SPEC.md section 3): Monte-Carlo dropout as a baseline for the
interval of the mapped hazard area.

Round 12 named Monte-Carlo dropout as a missing baseline: its base network has no dropout layer. This stage trains,
for the primary scope of each hazard, one network per outer fold with the architecture, the inputs, the recipe, the
folds and the training seed of the base stage, and with channel dropout (`rate`) on the output of every decoder
block. Each tested event is then predicted by the network that never saw its fold: once with dropout off, and
`passes` times with dropout on (independent masks per pass).

The interval is the usual one of the method: the predicted area of a pass is the sum of its hazard probabilities
over the scored pixels; the interval is mean -+ t sd sqrt(1 + 1 / T) over the T passes (`methods.member_interval`,
as for the view, flip and seed ensembles of round 12), clipped to [0, scored pixels]. The probabilities are those of
the network as trained: no cut and no temperature are fitted, because that calibration needs the inner models of the
base stage and the question here is what the method gives on its own.

Reported per hazard: coverage of the labelled area with its bootstrap interval over linked groups, the median
relative width, the mean event IoU at the 0.5 decision with dropout off (next to that of the base stage, so that
the baseline is seen to be a comparable network), and the mean relative spread of the passes.

Only U-Net architectures carry the dropout (the base architecture of the round); another architecture stops the
stage with the reason.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..console import get_logger, log_table, progress
from ..io import read_csv, read_json, write_csv
from . import decide as D
from . import extent as X
from . import methods as M
from .core import IGNORE, DataProblem, MissingInput, R12, rng_for

log = get_logger("r12")
DEFAULTS = {"rate": 0.2,          # probability of dropping a channel of a decoder block's output
            "passes": 20}         # stochastic passes per chip
QUICK = {"passes": 10}
SYNTHETIC = {"passes": 6}
NAME = "Monte-Carlo dropout"


class DropoutNet(nn.Module):
    """A U-Net of core.archs with channel dropout on the output of every decoder block. The dropout is on while
    training and, in evaluation mode, while `sample` is set (the stochastic passes)."""

    def __init__(self, net: nn.Module, rate: float):
        super().__init__()
        blocks = list(getattr(net, "blocks", [])) + ([net.final] if hasattr(net, "final") else [])
        if not blocks:
            raise MissingInput(f"{type(net).__name__} has no decoder blocks: the dropout baseline needs a U-Net")
        self.net, self.rate, self.sample = net, float(rate), False
        for block in blocks:
            block.register_forward_hook(self._drop)

    def _drop(self, module, inputs, output):
        return F.dropout2d(output, self.rate, training=self.training or self.sample)

    def forward(self, batch):
        return self.net(batch)


def build(arch: str, channels: Sequence[str], rate: float, local) -> tuple[DropoutNet, dict]:
    from ..core import archs
    net, prov = archs.build(arch, channels, 2, local)
    return DropoutNet(net, rate), {**prov, "dropout": float(rate)}


def fold_rows(r: R12, scope) -> tuple:
    """(chip set, design, channels, arch, k, {event: fold}) of the base stage's design, rebuilt by its own rule."""
    from . import base as B
    gdir = r.stage_dir(scope.groups)
    if not (gdir / "groups.json").is_file():
        raise MissingInput(f"the stage {scope.groups} has no groups.json")
    stored = read_json(r.stage_dir(scope.base) / "design.json")
    p = B.plan(r, read_json(gdir / "groups.json").get("groups") or {}, scope)
    d = p["design"]
    fold = {e: int(v[0]) for e, v in d["event_fold"].items()}
    events = {e: int(v["fold"]) for e, v in stored["events"].items() if int(v["fold"]) >= 0}
    if any(fold.get(e) != f for e, f in events.items()):
        raise DataProblem(f"{scope.name}: the folds rebuilt for the dropout networks differ from the design of the "
                          "base stage (the chip set or the settings changed since)")
    return p["chipset"], d, p["channels"], str(stored["arch"]), int(d["k"]), fold


def predict(net: DropoutNet, cs, rows: Sequence[Mapping], channels, r: R12, passes: int, seed: int, desc: str) -> dict:
    """{chip id: {'n', 'true', 'det', 'tp', 'fp', 'members' (passes,)}} over the labelled pixels of each chip."""
    from torch.utils.data import DataLoader
    from ..core import score as SC
    from ..learn import data as LD
    from ..learn.train import amp_dtype
    device = r.device
    net.eval().to(device)
    ds = SC._ChipInputs(cs, rows, channels, extra=("label", "valid"))
    workers = int((r.setting("base", {}) or {}).get("score_workers", 4))
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers, collate_fn=SC._first)
    torch.manual_seed(int(seed))
    out = {}
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for item in progress(loader, total=len(ds), desc=desc, unit="chip", leave=False):
            x = item["x"][None].to(device)
            keep = LD.target(item["chip"], "water2")
            lab, keep = keep == 1, keep != IGNORE
            with torch.autocast(device_type=device.type, dtype=amp_dtype(device), enabled=use_amp):
                net.sample = False
                det = net({"x": x})["logits"]
                net.sample = True
                mc = net({"x": x.expand(int(passes), -1, -1, -1)})["logits"]
                net.sample = False
            z = LD.water_logit(det[0].float().cpu().numpy(), "water2")
            zs = LD.water_logit(mc.float().cpu().numpy(), "water2")
            hard = z >= 0
            out[str(ds.rows[item["index"]]["chip_id"])] = {
                "n": int(keep.sum()), "true": int(lab.sum()), "det": float(D.sigmoid(z[keep]).sum()),
                "tp": int((hard & lab & keep).sum()), "fp": int((hard & ~lab & keep).sum()),
                "members": D.sigmoid(zs[:, keep]).sum(1).astype(np.float64)}
    return out


def _scope(r: R12, scope, s: Mapping, out: Path, level: float) -> list:
    from ..core.run import set_stamp
    from ..learn import data as LD, train as T
    cs, d, channels, arch, k, fold = fold_rows(r, scope)
    rec = T.Recipe.from_mapping(r.recipe(dict(scope.recipe)), seed=int(r.setting("seed", 0)) + int(scope.seed))
    rows = []
    for f in range(k):
        train = [x for x in d["rows"] if fold[str(x["event"])] != f]
        test = d["test"][f]
        if not train or not test:
            raise DataProblem(f"{scope.name}, fold {f}: {len(train)} training and {len(test)} tested chips")
        folder = out / scope.name / f"hold_{f}"
        if not (folder / "model.pt").is_file():
            torch.manual_seed(rec.seed)
        net, prov = build(arch, channels, float(s["rate"]), r.local)
        ds = LD.ChipDataset(cs, train, channels, "water2", crop=rec.crop or None, train=True, seed=rec.seed)
        log.info(f"dropout ({scope.name}): network of fold {f} ({arch}, dropout {s['rate']}, {len(train)} chips)")
        T.fit(net, ds, None, rec, folder, device=r.device, extra={"network": {**prov, "data": set_stamp(cs)}})
        got = predict(net, cs, test, channels, r, int(s["passes"]), rec.seed + 1000 * f,
                      f"dropout ({scope.name}): passes of fold {f}")
        del net
        by_event: dict[str, list] = {}
        for x in test:
            by_event.setdefault(str(x["event"]), []).append(got[str(x["chip_id"])])
        for e, chips in sorted(by_event.items()):
            n = sum(c["n"] for c in chips)
            if n <= 0:
                continue
            true = sum(c["true"] for c in chips)
            members = np.sum([c["members"] for c in chips], axis=0)
            lo, hi = M.member_interval(members[None, :], np.array([n], np.float64), level)
            tp, fp = sum(c["tp"] for c in chips), sum(c["fp"] for c in chips)
            det = sum(c["det"] for c in chips)
            rows.append({"scope": scope.name, "hazard": scope.hazard, "event": e, "fold": f,
                         "group": d["event_group"][e], "chips": len(chips), "pixels": n, "true": true, "pred": det,
                         "mean of passes": float(members.mean()), "sd of passes": float(members.std(ddof=1)),
                         "lo": float(lo[0]), "hi": float(hi[0]),
                         "covered": bool(lo[0] <= true + 1e-6 and true <= hi[0] + 1e-6),
                         "rel_width": float((hi[0] - lo[0]) / (det + M.EPS)),
                         "iou": float(tp / (true + fp)) if true + fp > 0 and true > 0 else float("nan")})
    return rows


def summarise(r: R12, rows: Sequence[Mapping], scope) -> dict:
    b = X.boot_mean([x["covered"] for x in rows], [x["group"] for x in rows],
                    rng_for(r.seed, "dropout", "bootstrap", scope.name), r.n_boot)
    base_iou = float("nan")
    path = r.stage_dir(scope.base) / "events.csv"
    if path.is_file():
        vals = [float(x["iou_outer"]) for x in read_csv(path) if str(x.get("iou_outer", "")) not in ("", "nan")]
        base_iou = float(np.mean(vals)) if vals else float("nan")
    iou = np.array([x["iou"] for x in rows], np.float64)
    return {"hazard": scope.hazard, "interval": NAME, "events": len(rows), "coverage": b["estimate"], "lo": b["lo"],
            "hi": b["hi"], "median width": float(np.median([x["rel_width"] for x in rows])),
            "median sd of passes / predicted area": float(np.median([x["sd of passes"] / (x["pred"] + M.EPS) for x in rows])),
            "mean event IoU (dropout off)": float(100 * np.nanmean(iou)) if np.isfinite(iou).any() else float("nan"),
            "mean event IoU of the base stage": base_iou}


def run(r: R12, out: Path) -> dict:
    from . import events as E
    s = r.stage_settings("dropout", DEFAULTS)
    if not 0.0 < float(s["rate"]) < 1.0 or int(s["passes"]) < 2:
        raise ValueError(f"r12.dropout: rate {s['rate']} in (0, 1) and at least 2 passes, got {s['passes']}")
    level = float(r.setting("units", {}).get("level", 0.9))
    ready = E.ready_scopes(r)
    if not any(sc.name == r.scopes()[0].name for sc in ready):
        raise MissingInput("the primary flood scope is not ready: run the stages of round 12 first")
    rows, summary, failed = [], [], {}
    for sc in ready:
        try:
            got = _scope(r, sc, s, out, level)
        except MissingInput:
            raise
        except Exception as exc:  # noqa: BLE001 - burned area must not cost the flood result
            if sc.name == r.scopes()[0].name:
                raise
            failed[sc.name] = f"{type(exc).__name__}: {exc}"[:300]
            log.error(f"dropout ({sc.name}) failed; the other hazard is kept: {failed[sc.name]}")
            continue
        rows += got
        summary.append(summarise(r, got, sc))
    write_csv(out / "events.csv", rows)
    write_csv(out / "summary.csv", summary)
    log_table(f"dropout: the interval of Monte-Carlo dropout at the nominal level {level:.0%} ({s['passes']} passes, "
              f"rate {s['rate']}; width relative to the predicted area + 1 pixel; IoU in points)", summary, max_width=40)
    why = "; ".join(f"{x['hazard']}: coverage {x['coverage']:.1%} [{x['lo']:.1%}, {x['hi']:.1%}] of {x['events']} events, "
                    f"median width {x['median width']:.3f}, event IoU {x['mean event IoU (dropout off)']:.1f} (base stage "
                    f"{x['mean event IoU of the base stage']:.1f})" for x in summary) + (f"; failed: {failed}" if failed else "")
    verdict = r.reported()
    return {"verdict": verdict, "why": why, "checks": {"R10": {"verdict": verdict, "why": why}}, "level": level,
            "failed": failed,
            "stamp": hashlib.sha256(json.dumps(summary, sort_keys=True, default=str).encode()).hexdigest()[:16]}
