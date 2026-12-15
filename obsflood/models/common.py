"""Helpers shared by the models: channel names -> input groups, weight files, input checks, an example batch, the
inference regime (whole tile or sliding windows).

Channel names come from obsflood.data.inputs.channel_names(groups); GROUPS / DEFAULT_NAMES mirror its GROUPS /
CHANNELS. The parser below is tolerant of the exact spelling ('post_VV', 'post.vv', 'pre:VH', 'archive_mean_VV',
'terrain_dem', 'optical_B02', 'lc_tree', ...): a name's group is its first token when that is a group name ('lc'
reads as landcover), else the group its tokens imply. Without names, the canonical layout of the input sets (post 2,
pre 2, archive 4, terrain 4, optical 6, in that order) is assumed from the channel count; input sets of equal width
(PPATL and PPATO both have 18 channels) are told apart only by their names, so models always receive names.

Inference regime (a model's `inference`, registry.model_config writes it from evaluate.inference and data.crop):
{'mode': 'whole'} runs an evaluation tile (padded to /32) in one pass; {'mode': 'slide', 'window', 'stride'} runs it
the way training saw the data (slide_forward, mmseg's 'slide' mode): a tile smaller than the window is padded at the
bottom and right to the window (0 / False, the training padding after normalisation), a larger one is covered by
window x window crops every `stride` px (the last one flush with the edge), every spatial key of the batch is cut
alike, the windows run as one batch and the float32 outputs of overlapping windows are averaged, then cropped back to
the tile. A tile equal to the window is run directly. A model whose positional table is tied to its token grid
(TerraMind) needs it: a whole 512 px tile would stretch the table differently from the 256 px training crops.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F

GROUPS = ("post", "pre", "archive", "terrain", "optical", "landcover", "prior", "sarev", "sarevv", "s2event", "lfdr",
          "bgres", "arres", "diff")
GROUP_SIZES = {"post": 2, "pre": 2, "archive": 4, "terrain": 4, "optical": 6, "landcover": 6, "prior": 5, "sarev": 6,
               "sarevv": 4, "s2event": 5, "lfdr": 1, "bgres": 8, "arres": 8, "diff": 2}
DEFAULT_NAMES = {
    "post": ("post_VV", "post_VH"),
    "pre": ("pre_VV", "pre_VH"),
    "archive": ("archive_mean_VV", "archive_mean_VH", "archive_std_VV", "archive_std_VH"),
    "terrain": ("terrain_dem", "terrain_slope", "terrain_hand", "terrain_relief"),
    "optical": ("optical_B02", "optical_B03", "optical_B04", "optical_B08", "optical_B11", "optical_B12"),
    "landcover": ("lc_tree", "lc_shrub", "lc_grass", "lc_crop", "lc_built", "lc_bare"),
    "prior": ("prior_jrc", "prior_wc80", "prior_wc90", "prior_s2pmndwi", "prior_s2pclear"),
    "sarev": ("sarev_d_VV", "sarev_d_VH", "sarev_ratio", "sarev_q10_VV", "sarev_wshare", "sarev_depth"),
    "sarevv": ("sarevv_d_VV", "sarevv_q10_VV", "sarevv_wshare", "sarevv_depth"),
    "s2event": ("s2event_mndwi", "s2event_ndwi", "s2event_clear", "s2event_avail", "s2event_offset"),
    "lfdr": ("lfdr_w",),
    "bgres": tuple(f"bgres_{p}_{pol}" for p in ("r0", "r1", "r2", "spread") for pol in ("VV", "VH")),
    "arres": tuple(f"arres_{p}_{pol}" for p in ("r0", "r1", "r2", "spread") for pol in ("VV", "VH")),
    "diff": ("diff_VV", "diff_VH"),
}
# The canonical input sets by channel count (data.input_sets of the round-2 study configs; 18 stays PPATO)
CANONICAL = {2: ("post",), 4: ("post", "pre"), 8: ("post", "pre", "archive"),
             12: ("post", "pre", "archive", "terrain"), 18: ("post", "pre", "archive", "terrain", "optical")}
_TERRAIN = {"dem", "slope", "hand", "relief", "elevation"}
_ARCHIVE = {"archive", "arch", "mean", "std", "q10", "q50", "q90", "stats"}
_BAND = re.compile(r"b(0[1-9]|1[0-2]|8a)")


def default_channel_names(groups: Sequence[str]) -> list[str]:
    """Channel names of input groups in the canonical spelling ('post_VV', ...)."""
    out: list[str] = []
    for group in groups:
        if group not in DEFAULT_NAMES:
            raise ValueError(f"unknown input group {group!r} (known: {list(DEFAULT_NAMES)})")
        out.extend(DEFAULT_NAMES[group])
    return out


def parse_channel(name: str) -> tuple[str, str]:
    """(group, polarisation) of a channel name; group 'other' when nothing matches, polarisation '' when none."""
    text = str(name).strip().lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", text) if t]
    pol = "VV" if "vv" in tokens else "VH" if "vh" in tokens else ""
    if not pol:
        pol = "VV" if "vv" in text else "VH" if "vh" in text else ""
    first = tokens[0] if tokens else ""
    if first in GROUPS:
        group = first
    elif first == "lc":
        group = "landcover"
    elif "post" in tokens or text.startswith("post"):
        group = "post"
    elif "pre" in tokens or text.startswith("pre"):
        group = "pre"
    elif _ARCHIVE & set(tokens):
        group = "archive"
    elif _TERRAIN & set(tokens):
        group = "terrain"
    elif "optical" in tokens or "s2" in tokens or any(_BAND.fullmatch(t) for t in tokens):
        group = "optical"
    else:
        group = "other"
    return group, pol


def resolve_channel_names(channel_names: Sequence[str] | None, in_channels: int) -> list[str]:
    """The given names (checked against the channel count) or the canonical names for that count."""
    in_channels = int(in_channels)
    if channel_names is None:
        if in_channels not in CANONICAL:
            raise ValueError(f"no channel names given and {in_channels} channels is not a canonical input set "
                             f"(counts {sorted(CANONICAL)}); pass channel_names")
        return default_channel_names(CANONICAL[in_channels])
    names = [str(n) for n in channel_names]
    if len(names) != in_channels:
        raise ValueError(f"{len(names)} channel names for {in_channels} input channels: {names}")
    return names


def channel_groups(channel_names: Sequence[str] | None, in_channels: int) -> dict[str, list[int]]:
    """Input channel indices per group (in input order), from the names or the canonical layout."""
    out: dict[str, list[int]] = {}
    for index, name in enumerate(resolve_channel_names(channel_names, in_channels)):
        out.setdefault(parse_channel(name)[0], []).append(index)
    return out


def sar_pair(channel_names: Sequence[str] | None, in_channels: int, group: str) -> list[int]:
    """Indices [VV, VH] of a SAR group ('post' or 'pre'); ValueError unless the group has exactly those two."""
    names = resolve_channel_names(channel_names, in_channels)
    members = [i for i, n in enumerate(names) if parse_channel(n)[0] == group]
    pols = {parse_channel(names[i])[1]: i for i in members}
    if len(members) != 2 or set(pols) != {"VV", "VH"}:
        raise ValueError(f"input group {group!r} must be exactly [VV, VH]; channels {names}")
    return [pols["VV"], pols["VH"]]


# ------------------------------------------------------------------ weights
_SHA_CACHE: dict[tuple[str, int, int], str] = {}


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file, cached per (path, size, mtime) for the life of the process (pilots build many cells)."""
    from ..io import sha256_file
    path = Path(path)
    stat = path.stat()
    key = (str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns))
    if key not in _SHA_CACHE:
        _SHA_CACHE[key] = sha256_file(path)
    return _SHA_CACHE[key]


def weight_file(local: Any, key: str, model: str) -> Path:
    """The local weight file `key` (an internal weight key of config.WEIGHT_KEYS: 'mit_b1', 'resnet50',
    'terramind_large', ...) of a model.

    `local` is the LocalPaths of the run (or a {key: path} mapping). Not configured -> ConfigError; configured but
    absent -> FileNotFoundError naming the config key."""
    from ..config import WEIGHT_KEYS, ConfigError
    asset = WEIGHT_KEYS.get(key, key)
    hint = (f"set paths.official_assets.{asset} in configs/local_paths.yaml, or build the model from scratch with "
            f"--set models.{model}.pretrained=false")
    if local is None:
        raise ConfigError(f"model {model}: pretrained weights need the machine paths; {hint}")
    if isinstance(local, Mapping):
        path = local.get(key)
        if path is None:
            raise ConfigError(f"model {model}: no weight file {key!r}; {hint}")
    else:
        try:
            path = local.weight(key, required=True)
        except ConfigError as exc:
            raise ConfigError(f"model {model}: {exc}; {hint}") from exc
    path = Path(os.path.expandvars(str(path))).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"model {model}: weight file {path} not found (paths.official_assets.{asset}); "
                                f"{hint}")
    return path


def unwrap_state_dict(raw: Any, *, prefixes: Sequence[str] = ("module.",)) -> dict[str, torch.Tensor]:
    """A checkpoint's tensor mapping: container keys ('state_dict', 'model', ...) unwrapped, prefixes stripped."""
    if isinstance(raw, Mapping):
        for key in ("state_dict", "model", "model_state", "model_state_dict"):
            if isinstance(raw.get(key), Mapping):
                raw = raw[key]
                break
    if not isinstance(raw, Mapping):
        raise ValueError("the checkpoint does not contain a state dict")
    out: dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        name = str(key)
        for prefix in prefixes:
            if name.startswith(prefix):
                name = name[len(prefix):]
        out[name] = value
    return out


def inflate_kernel(weight: torch.Tensor, total: int) -> torch.Tensor:
    """A pretrained RGB kernel (O, 3, k, k) adapted to `total` input channels: every channel gets the mean RGB kernel
    x 3 / total, so a constant image gives the first layer the response of an ImageNet grey image."""
    if weight.ndim != 4 or weight.shape[1] != 3:
        raise ValueError(f"expected a pretrained (O, 3, k, k) kernel, got {tuple(weight.shape)}")
    if int(total) < 1:
        raise ValueError("the inflated kernel needs at least one input channel")
    mean = weight.mean(dim=1, keepdim=True)
    return (mean * (3.0 / float(total))).repeat(1, int(total), 1, 1).contiguous()


# ------------------------------------------------------------------ inputs
def model_input(batch: Mapping[str, Any], in_channels: int, model: str, *, min_size: int = 1) -> torch.Tensor:
    """batch['x'] checked (B, C, H, W) floating point with C = in_channels; non-finite values become 0 (the
    contract's fill for invalid pixels)."""
    if "x" not in batch:
        raise KeyError(f"{model}: the batch has no 'x' (keys {sorted(batch)})")
    x = batch["x"]
    if not torch.is_tensor(x) or x.ndim != 4 or not x.is_floating_point():
        raise ValueError(f"{model}: batch['x'] must be a floating (B, C, H, W) tensor")
    if int(x.shape[1]) != int(in_channels):
        raise ValueError(f"{model}: batch['x'] has {int(x.shape[1])} channels, the model was built for "
                         f"{int(in_channels)}")
    if min(int(x.shape[-2]), int(x.shape[-1])) < int(min_size):
        raise ValueError(f"{model}: input {tuple(x.shape[-2:])} is smaller than {min_size} px")
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def batch_mask(batch: Mapping[str, Any], key: str, like: torch.Tensor) -> torch.Tensor:
    """batch[key] (B, H, W) as a (B, 1, H, W) float mask on like's device; all ones when the key is absent."""
    value = batch.get(key)
    b, _, h, w = like.shape
    if value is None:
        return like.new_ones((b, 1, h, w))
    value = value.to(like.device)
    if value.ndim == 3:
        value = value.unsqueeze(1)
    if tuple(value.shape) != (b, 1, h, w):
        raise ValueError(f"batch[{key!r}] has shape {tuple(value.shape)}, expected ({b}, {h}, {w})")
    return value.to(like.dtype if like.is_floating_point() else torch.float32)


def require(batch: Mapping[str, Any], key: str, model: str, why: str) -> torch.Tensor:
    if key not in batch or batch[key] is None:
        raise KeyError(f"{model}: batch[{key!r}] is required ({why}); the dataset provides it when "
                       f"registry.needs() asks for it")
    return batch[key]


# ------------------------------------------------------------------ inference regime
INFERENCE_MODES = ("whole", "slide")
WHOLE = {"mode": "whole"}


def parse_inference(value: Any, model: str, *, multiple: int = 1) -> dict:
    """The canonical inference regime of a model's `inference` entry: {'mode': 'whole'} (None, 'whole') or
    {'mode': 'slide', 'window': px, 'stride': px} with the window a positive multiple of `multiple` (the patch size)
    and 1 <= stride <= window. ConfigError for anything else."""
    from ..config import ConfigError
    if value is None:
        return dict(WHOLE)
    spec = {"mode": value} if isinstance(value, str) else value
    if not isinstance(spec, Mapping):
        raise ConfigError(f"{model}: inference must be 'whole' or {{mode: slide, window, stride}}, got {value!r}")
    mode = str(spec.get("mode") or "").strip().lower()
    if mode not in INFERENCE_MODES:
        raise ConfigError(f"{model}: inference mode {spec.get('mode')!r} is not one of {list(INFERENCE_MODES)}")
    unknown = sorted(set(spec) - ({"mode"} if mode == "whole" else {"mode", "window", "stride"}))
    if unknown:
        raise ConfigError(f"{model}: inference {dict(spec)} has keys {unknown} its mode {mode!r} does not take")
    if mode == "whole":
        return dict(WHOLE)
    out = {"mode": "slide"}
    for key in ("window", "stride"):
        raw = spec.get(key)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or int(raw) != raw or int(raw) < 1:
            raise ConfigError(f"{model}: slide inference needs a positive integer {key} in px, got {raw!r}")
        out[key] = int(raw)
    if out["window"] % int(multiple):
        raise ConfigError(f"{model}: the slide window {out['window']} px is not a multiple of {multiple} px")
    if out["stride"] > out["window"]:
        raise ConfigError(f"{model}: the slide stride {out['stride']} px exceeds the window {out['window']} px "
                          "(pixels between windows would get no prediction)")
    return out


def window_starts(size: int, window: int, stride: int) -> list[int]:
    """Start offsets of `window` px windows every `stride` px covering `size` px: 0, stride, ..., the last one flush
    with the end; [0] when size <= window (the tile is padded to the window)."""
    size, window, stride = int(size), int(window), int(stride)
    if size <= window:
        return [0]
    count = -(-(size - window) // stride) + 1
    return sorted({min(i * stride, size - window) for i in range(count)})


def window_boxes(size: Sequence[int], window: int, stride: int) -> list[tuple[int, int]]:
    """(top, left) of every window over an (H, W) grid, row-major (the order slide_forward stacks them in)."""
    return [(top, left) for top in window_starts(size[0], window, stride)
            for left in window_starts(size[1], window, stride)]


def _spatial(value: Any, b: int, h: int, w: int) -> bool:
    return torch.is_tensor(value) and value.ndim >= 3 and int(value.shape[0]) == b and \
        tuple(int(v) for v in value.shape[-2:]) == (h, w)


def slide_forward(forward: Callable[[Mapping[str, Any]], Mapping[str, torch.Tensor]], batch: Mapping[str, Any], *,
                  window: int, stride: int) -> dict[str, torch.Tensor]:
    """forward(batch) in window x window crops (module docstring): returns forward's outputs, each (B, ..., H, W)
    float32 on the batch's grid (the windows' values averaged where they overlap). Spatial keys (B, ..., H, W) are
    padded with zeros to at least the window and cut per window; other tensors with the batch axis are repeated per
    window (protocol, pad, frames_valid); the window batch is window-major (item k * B + b). Differentiable (saliency
    gradients reach the inputs through it)."""
    x = batch["x"]
    b, h, w = int(x.shape[0]), int(x.shape[-2]), int(x.shape[-1])
    window, stride = int(window), int(stride)
    hp, wp = max(h, window), max(w, window)
    boxes = window_boxes((hp, wp), window, stride)
    k = len(boxes)
    crops: dict[str, Any] = {}
    for key, value in batch.items():
        if _spatial(value, b, h, w):
            if (hp, wp) != (h, w):
                canvas = value.new_zeros((*value.shape[:-2], hp, wp))
                canvas[..., :h, :w] = value
                value = canvas
            crops[key] = torch.cat([value[..., top:top + window, left:left + window] for top, left in boxes], 0)
        elif torch.is_tensor(value) and value.ndim >= 1 and int(value.shape[0]) == b:
            crops[key] = value.repeat(k, *([1] * (value.ndim - 1)))
        else:
            crops[key] = value
    out = forward(crops)
    count = torch.zeros((hp, wp), dtype=torch.float32, device=x.device)
    for top, left in boxes:
        count[top:top + window, left:left + window] += 1.0
    stitched: dict[str, torch.Tensor] = {}
    for key, value in out.items():
        if not (torch.is_tensor(value) and value.ndim >= 3 and int(value.shape[0]) == b * k
                and tuple(int(v) for v in value.shape[-2:]) == (window, window)):
            shape = tuple(value.shape) if torch.is_tensor(value) else type(value).__name__
            raise ValueError(f"slide inference: output {key!r} {shape} is not one (..., {window}, {window}) map per "
                             f"window of {k} x {b}; it cannot be stitched")
        total = None
        for i, (top, left) in enumerate(boxes):
            part = F.pad(value[i * b:(i + 1) * b].float(), (left, wp - left - window, top, hp - top - window))
            total = part if total is None else total + part
        stitched[key] = (total / count)[..., :h, :w]
    return stitched


def slide_regime(model: torch.nn.Module, size: Sequence[int]) -> dict | None:
    """The slide regime ({'mode', 'window', 'stride'}) under which `model` (or the module inside it that slides, e.g.
    a TerraMind model wrapped by another module) runs an (H, W) input in eval mode (whatever mode it is in now); None
    when an eval forward runs the input whole."""
    found = []
    for module in model.modules():
        regime = getattr(module, "inference", None)
        if isinstance(regime, Mapping) and regime.get("mode") == "slide" and \
                tuple(int(v) for v in size) != (int(regime["window"]),) * 2:
            found.append(dict(regime))
    if len({tuple(sorted(r.items())) for r in found}) > 1:
        raise ValueError(f"the model holds modules with different slide regimes {found}")
    return found[0] if found else None


def window_maps(model: torch.nn.Module, maps: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    """Feature maps of an eval forward of `model` on an (H, W) input, brought to that grid (B, C, H, W): bilinear
    (align_corners False) when the model runs the input whole; under slide inference (slide_regime) `maps` holds one
    map per window (window-major, K x B items, a hook's capture inside the sliding module), each resized to its
    window and averaged where windows overlap, as the logits are (Grad-CAM of reports.saliency)."""
    h, w = (int(v) for v in size)
    regime = slide_regime(model, (h, w))
    if regime is None:
        return F.interpolate(maps.float(), size=(h, w), mode="bilinear", align_corners=False)
    window, stride = int(regime["window"]), int(regime["stride"])
    hp, wp = max(h, window), max(w, window)
    boxes = window_boxes((hp, wp), window, stride)
    k = len(boxes)
    if maps.ndim != 4 or int(maps.shape[0]) % k:
        raise ValueError(f"window_maps: {tuple(maps.shape)} is not one map per window of the {k} windows")
    b = int(maps.shape[0]) // k
    resized = F.interpolate(maps.float(), size=(window, window), mode="bilinear", align_corners=False)
    return slide_forward(lambda crops: {"maps": resized}, {"x": maps.new_zeros((b, 1, h, w))}, window=window,
                         stride=stride)["maps"]


def example_batch(in_channels: int, size: int | tuple[int, int] = 64, *, batch: int = 2, frames: int = 3,
                  seed: int = 0, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    """A synthetic batch with every key of the batch contract (tests and the 'models check' command).

    x normalised N(0, 1); dB values in 'raw' plausible (dry about -9 dB VV, archive mean -10 dB, std 1.5 dB); dem a
    tilted plane in metres around the tile median and dem_abs the same plane around 120 m; frames normalised with all
    frames valid; protocol (B,) the label-protocol indices 1, 2, ... (data.dataset.LABEL_SOURCES); pad (B, 4) the
    whole tile (top, left, height, width); geom 0 (no layover or shadow). The keys added in round 2 are drawn after
    the others, so the earlier keys keep their values for a given seed."""
    h, w = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
    g = torch.Generator().manual_seed(int(seed))
    b = int(batch)
    yy = torch.linspace(-1.0, 1.0, h).view(1, h, 1).expand(b, h, w)
    out = {
        "x": torch.randn(b, int(in_channels), h, w, generator=g),
        "valid": torch.ones(b, h, w, dtype=torch.bool),
        "label": torch.randint(0, 3, (b, h, w), generator=g).long(),
        "obs": torch.randint(0, 4, (b, h, w), generator=g).long(),
        "cover": torch.zeros(b, h, w, dtype=torch.long),
        "refwater": torch.zeros(b, h, w, dtype=torch.long),
        "dprime": torch.randn(b, h, w, generator=g),
        "dprime_valid": torch.ones(b, h, w, dtype=torch.bool),
        "hand": (yy + 1.0) * 10.0,
        "slope": torch.rand(b, h, w, generator=g) * 5.0,
        "terrain_valid": torch.ones(b, h, w, dtype=torch.bool),
        "dem": (yy * 5.0).unsqueeze(1).clone(),
        "frames": torch.randn(b, int(frames), 2, h, w, generator=g),
        "frames_valid": torch.ones(b, int(frames), dtype=torch.bool),
        "raw": torch.stack([torch.full((b, h, w), -9.0), torch.full((b, h, w), -16.0),
                            torch.full((b, h, w), -10.0), torch.full((b, h, w), -17.0),
                            torch.full((b, h, w), 1.5), torch.full((b, h, w), 1.5)], 1)
        + 0.5 * torch.randn(b, 6, h, w, generator=g),
        "asserts": torch.zeros(b, dtype=torch.long),
        "dataset_id": torch.zeros(b, dtype=torch.long),
        "index": torch.arange(b, dtype=torch.long),
    }
    out.update({
        "protocol": (torch.arange(b, dtype=torch.long) % 11) + 1,
        "pad": torch.tensor([[0, 0, h, w]] * b, dtype=torch.long),
        "dprime_vh": torch.randn(b, h, w, generator=g),
        "dprime_vh_valid": torch.ones(b, h, w, dtype=torch.bool),
        "geom": torch.zeros(b, h, w, dtype=torch.long),
        "dem_abs": (120.0 + yy * 5.0).unsqueeze(1).clone(),
    })
    return {k: v.to(device) for k, v in out.items()}
