"""Study configuration (configs/*.yaml with `base:` inheritance and dotted overrides) and machine paths.

Machine paths (configs/local_paths.yaml, from configs/local_paths.example.yaml): `paths.raw_datasets` and
`paths.official_assets` (key names shared with the older TRACE-Flood file, so such a file still loads) and the block
`paths.obsflood` (corpus_root, runs_root, cache_root and optional overrides). ObsFlood reads nothing from the
TRACE-Flood checkout: a leftover `paths.obsflood.trace_flood_root` is ignored with one warning and
`paths.download_cache` (a TRACE-Flood cache) is not read.
"""
from __future__ import annotations

import copy
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
LOCAL_PATHS = CONFIG_DIR / "local_paths.yaml"
LOCAL_EXAMPLE = CONFIG_DIR / "local_paths.example.yaml"

# ObsFlood dataset -> raw_datasets key(s) (the key names of the older TRACE-Flood file)
RAW_KEYS = {
    "kurosiwo": ("kurosiwo",),
    "impactmesh": ("impactmesh_hf", "impactmesh_dev"),      # the Hugging Face tree; derived as <impactmesh_dev>/../hf
    "geoid_heldout": ("geoid_flood",),                       # the held-out tree (AOI folders)
    "geoid_main": ("geoid_x",),                              # the main tree as extracted ('corpus fetch-geoid')
    "c2sms": ("c2sms_floods",),
    "sen1floods11": ("sen1floods11",),
    "gf_floodnet": ("gf_floodnet",),
}
# internal weight key (models.registry, LocalPaths.weights) -> paths.official_assets name in configs/local_paths.yaml
WEIGHT_KEYS = {"mit_b1": "mit_b1_imagenet", "resnet50": "resnet50_imagenet", "terramind": "terramind_v1_base",
               "convnext_tiny": "convnext_tiny_imagenet", "convnext_small": "convnext_small_imagenet",
               "convnext_base": "convnext_base_imagenet", "terramind_tiny": "terramind_v1_tiny",
               "terramind_small": "terramind_v1_small", "terramind_large": "terramind_v1_large"}


def weight_key_of(asset: str) -> str:
    """The internal weight key of a paths.official_assets name (KeyError naming the known assets otherwise)."""
    for key, name in WEIGHT_KEYS.items():
        if name == asset:
            return key
    raise KeyError(f"unknown weight asset {asset!r} (known: {sorted(WEIGHT_KEYS.values())})")


class ConfigError(ValueError):
    """A configuration or machine-path problem the user must fix (printed without a traceback)."""


# ------------------------------------------------------------------ yaml with inheritance
def load_yaml(path: str | Path) -> dict:
    """A YAML mapping; every problem of the file (missing, NUL bytes, not UTF-8, not YAML) is a ConfigError that names
    the file and, where it can, the repair."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"{path}: not found")
    raw = path.read_bytes()
    if b"\x00" in raw:
        lines = sorted({raw[:i].count(b"\n") + 1 for i in range(len(raw)) if raw[i] == 0})
        raise ConfigError(f"{path} contains {raw.count(0)} NUL byte(s) (line(s) {lines[:10]}), usually left by an "
                          f"editor or a paste; remove them with: cp {path} {path}.bak && tr -d '\\000' < {path}.bak > "
                          f"{path}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigError(f"{path}: not UTF-8 text ({exc})") from None
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: not valid YAML: {exc}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def deep_merge(base: Mapping, override: Mapping) -> dict:
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_overrides(cfg: Mapping, overrides: Sequence[str] = ()) -> dict:
    """'a.b.c=value' (value parsed as YAML: numbers, lists, booleans, null)."""
    out = copy.deepcopy(dict(cfg))
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"override {item!r}: expected key.path=value")
        key, text = item.split("=", 1)
        value = yaml.safe_load(text) if text.strip() else ""
        node = out
        parts = key.strip().split(".")
        for part in parts[:-1]:
            if not isinstance(node.get(part), dict):
                node[part] = {}
            node = node[part]
        node[parts[-1]] = value
    return out


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> dict:
    """A study config; `base: other.yaml` (relative to the file) is merged first, recursively."""
    path = Path(path)
    if not path.is_absolute() and not path.is_file():
        for base in (REPO_ROOT, CONFIG_DIR):
            if (base / path).is_file():
                path = base / path
                break
    seen: list[Path] = []

    def load(p: Path) -> dict:
        p = p.resolve()
        if p in seen:
            raise ConfigError(f"{p}: circular base")
        seen.append(p)
        data = load_yaml(p)
        base = data.pop("base", None)
        return deep_merge(load(p.parent / base), data) if base else data

    cfg = apply_overrides(load(path), overrides)
    bad = special_keys(cfg)
    if bad:
        raise ConfigError(f"{path}: key(s) {', '.join(bad)} are read by YAML as null / true / false (an unquoted "
                          "'null', '~', 'yes', 'no', 'on', 'off', 'true' or 'false' key): quote or rename them")
    cfg["_source"] = str(path)
    return cfg


def special_keys(node: Any, prefix: str = "") -> list[str]:
    """The dotted paths of mapping keys that YAML parsed as None or a boolean (never a meant key of a study
    config: an unquoted 'null:' silently disables the setting it was meant to hold)."""
    out: list[str] = []
    if isinstance(node, Mapping):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if key is None or isinstance(key, bool):
                out.append(path)
            out += special_keys(value, path)
    elif isinstance(node, list):
        for k, value in enumerate(node):
            out += special_keys(value, f"{prefix}[{k}]")
    return out


def get(cfg: Mapping, dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


# ------------------------------------------------------------------ machine paths
@dataclass
class LocalPaths:
    source: Path
    raw: dict[str, Path]                       # raw_datasets entries (their own names)
    weights: dict[str, Path]                   # internal weight keys (WEIGHT_KEYS) of the configured assets
    corpus_root: Path
    runs_root: Path
    cache_root: Path
    extra: dict = field(default_factory=dict)  # the other paths.obsflood keys (optional overrides)

    def raw_root(self, dataset: str, *, required: bool = True) -> Path | None:
        """The raw root of an ObsFlood dataset key (RAW_KEYS); ImpactMesh resolves to its Hugging Face tree."""
        keys = RAW_KEYS.get(dataset, (dataset,))
        for key in keys:
            if key in self.raw:
                path = self.raw[key]
                if key == "impactmesh_dev":
                    path = path.parent / "hf"
                return path
        if required:
            raise ConfigError(f"{self.source}: paths.raw_datasets has none of {list(keys)} (dataset {dataset})")
        return None

    def weight(self, name: str, *, required: bool = True) -> Path | None:
        path = self.weights.get(name)
        if path is None and required:
            raise ConfigError(f"{self.source}: paths.official_assets.{WEIGHT_KEYS.get(name, name)} is required")
        return path


def resolve(path: str | Path, base: Path = REPO_ROOT) -> Path:
    p = Path(os.path.expandvars(str(path))).expanduser()
    return p if p.is_absolute() else base / p


IGNORED_OBSFLOOD_KEYS = ("trace_flood_root",)  # read by older versions of this code; ObsFlood reads no TRACE-Flood file
_WARNED: set[str] = set()


def load_local_paths(path: str | Path | None = None) -> LocalPaths:
    path = Path(path) if path else Path(os.environ.get("OBSFLOOD_LOCAL_PATHS", LOCAL_PATHS))
    if not path.is_file():
        raise ConfigError(f"{path} not found. Copy {LOCAL_EXAMPLE.name} to configs/local_paths.yaml and edit it.")
    raw = load_yaml(path).get("paths")
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: missing top-level 'paths'")
    own = raw.get("obsflood") or {}
    if not own.get("corpus_root"):
        raise ConfigError(f"{path}: paths.obsflood.corpus_root is required (see {LOCAL_EXAMPLE.name})")
    ignored = [k for k in IGNORED_OBSFLOOD_KEYS if k in own]
    if ignored and str(path) not in _WARNED:
        _WARNED.add(str(path))                  # once per file and process
        warnings.warn(f"{path}: paths.obsflood.{', '.join(ignored)} is ignored: ObsFlood reads nothing from the "
                      "TRACE-Flood checkout (the GEOID-X test part comes from the freeze); remove the key",
                      UserWarning, stacklevel=2)
    assets = raw.get("official_assets") or {}
    weights = {name: resolve(assets[key]) for name, key in WEIGHT_KEYS.items() if assets.get(key)}
    corpus = resolve(own["corpus_root"])
    return LocalPaths(
        source=path,
        raw={k: resolve(v) for k, v in (raw.get("raw_datasets") or {}).items() if v},
        weights=weights,
        corpus_root=corpus,
        runs_root=resolve(own.get("runs_root", "runs")),
        cache_root=resolve(own.get("cache_root") or corpus / "_cache"),
        extra={k: v for k, v in own.items() if k not in {"corpus_root", "runs_root", "cache_root",
                                                          *IGNORED_OBSFLOOD_KEYS}},
    )
