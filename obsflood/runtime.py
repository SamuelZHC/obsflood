"""Command context (config, machine paths, tile store, freeze), seeds, devices and the 'paths' check command."""
from __future__ import annotations

import os
import platform
import random
import sys
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

from .config import ConfigError, LocalPaths, get, load_config, load_local_paths


@dataclass
class Context:
    cfg: dict
    local_path: str | None = None
    extra: dict = field(default_factory=dict)

    @cached_property
    def local(self) -> LocalPaths:
        return load_local_paths(self.local_path)

    @property
    def corpus_root(self) -> Path:
        return self.local.corpus_root

    @cached_property
    def freeze(self):
        from .freeze import load_freeze
        return load_freeze(self.corpus_root, get(self.cfg, "corpus.freeze_id"))

    @cached_property
    def store(self):
        """The tile store with the label guard of the current freeze (no freeze: labels refuse every access)."""
        from .freeze import FreezeError
        from .store import LabelGuard, TileStore
        try:
            guard = LabelGuard.from_freeze(self.corpus_root, self.freeze, cfg=self.cfg)
        except FreezeError:
            guard = None
        return TileStore(self.corpus_root, guard=guard)

    def run_dir(self, name: str | None = None) -> Path:
        name = name or get(self.cfg, "run.name", "default")
        return self.local.runs_root / name


def context(args) -> Context:
    cfg = load_config(getattr(args, "config", "configs/core.yaml"), getattr(args, "overrides", []) or [])
    return Context(cfg=cfg, local_path=getattr(args, "local_paths", None))


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    import numpy as np
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        torch.backends.cudnn.benchmark = True


def device(cfg: dict | None = None):
    import torch
    want = str(get(cfg or {}, "runtime.device", "auto"))
    if want == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(want)


def environment_report() -> dict[str, Any]:
    out: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for module in ("numpy", "scipy", "torch", "torchvision", "rasterio", "pyproj", "sklearn", "matplotlib", "tqdm",
                   "yaml", "pystac_client", "planetary_computer", "shapefile", "shapely", "tacoreader", "pyarrow"):
        try:
            mod = __import__(module)
            out[module] = getattr(mod, "__version__", "present")
        except Exception:  # noqa: BLE001 - optional packages
            out[module] = "missing"
    try:
        from osgeo import gdal  # noqa: F401
    except Exception:  # noqa: BLE001
        pass
    try:
        import rasterio
        out["gdal"] = rasterio.__gdal_version__
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch
        out["cuda"] = torch.version.cuda if torch.cuda.is_available() else "unavailable"
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            out["gpu"] = f"{props.name} ({props.total_memory / 1024 ** 3:.0f} GB)"
    except Exception:  # noqa: BLE001
        pass
    from .native import STATE
    out["c++ runtime"] = f"{STATE['status']}" + (f" ({STATE['path']})" if STATE.get("path") else "")
    return out


# ------------------------------------------------------------------ 'paths' command
def add_parser(sub, name: str, help_text: str) -> None:
    p = sub.add_parser(name, help=help_text, description="Check machine paths, environment, GPU and the freeze. "
                                                         "Read-only.")
    p.set_defaults(func=run_paths)


def weights_needed(cfg: dict) -> tuple[set[str], dict[str, str]]:
    """Assets consumed by the paper models, without importing neural-network libraries.

    The inherited data configuration contains historical model registry entries.
    Those entries do not select the architecture of the paper pipeline.
    """
    arch = str(get(cfg, "r12.base.arch", ""))
    pretrained = get(cfg, "learn.arch.pretrained", False)
    encoder = str(get(cfg, "learn.arch.encoder", ""))
    required = arch == "unet_r50_imagenet" or (
        not arch and encoder == "resnet50" and pretrained in (True, "auto")
    )
    return ({"resnet50_imagenet"} if required else set()), {}


def run_paths(args) -> int:
    from .console import banner, get_logger
    log = get_logger("paths")
    ctx = context(args)
    banner("environment", environment_report())
    from .native import check_imports
    native = check_imports()
    if native["ok"]:
        log.info(f"native library check: ok ({native['detail']})")
    else:
        log.error(f"native library check FAILED: {native['detail']}")
        log.error("  readers, CRS checks and fetches would fail on every tile; if the message names CXXABI or GLIBCXX "
                  "check your environment's libstdc++ and GDAL installation (docs/DATA.md)")
    try:
        local = ctx.local
    except ConfigError as exc:
        log.error(str(exc))
        return 2
    from .config import RAW_KEYS
    rows = {"local paths file": local.source, "corpus_root": local.corpus_root, "runs_root": local.runs_root,
            "cache_root": local.cache_root}
    problems = 0
    for dataset in RAW_KEYS:
        root = local.raw_root(dataset, required=False)
        ok = root is not None and Path(root).exists()
        rows[f"raw {dataset}"] = f"{root}  [{'ok' if ok else 'MISSING'}]"
        problems += 0 if ok or dataset == "gf_floodnet" else 1
    from .config import WEIGHT_KEYS
    needed, unreadable = weights_needed(ctx.cfg)
    for name in unreadable:
        log.error(f"models.{name}: {unreadable[name]}")
    problems += len(unreadable)
    for key, asset in WEIGHT_KEYS.items():
        path = local.weight(key, required=False)
        ok = path is not None and Path(path).is_file()
        state = "ok" if ok else "MISSING" if asset in needed else "missing, no configured model reads it"
        rows[f"weights {asset}"] = f"{path}  [{state}]"
        problems += 0 if ok or asset not in needed else 1
    banner("machine paths", rows)
    from .freeze import FreezeError, current_id
    fid = current_id(local.corpus_root)
    if fid:
        try:
            ctx.freeze  # noqa: B018 - verifies the hashes
            log.info(f"freeze {fid}: verified")
        except FreezeError as exc:
            log.error(str(exc))
            problems += 1
    else:
        log.info("no freeze yet (corpus ingest -> split -> freeze)")
    problems += 0 if native["ok"] else 1
    log.info("all paths present" if not problems else f"{problems} problem(s) above")
    return 0 if not problems else 1
