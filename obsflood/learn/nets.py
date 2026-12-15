"""Networks of round 6: the U-Net ResNet of the model registry, and the controlled fusion mechanisms of line A.

Every network takes a batch {'x': (B, C, H, W)} holding all channels of its dataset and returns {'logits'}. The
mechanisms (legacy/round6_8/docs/dev/R6_SPEC.md section 8) share one backbone family (a torchvision ResNet encoder with the U-Net
decoder of models/unet.py) so that only the way the two modalities meet differs:

    sar_only, optical_only   one stream on the SAR (or optical) channels
    early_concat             one stream on all channels
    modality_dropout         early_concat whose optical channels are zeroed for a random half of the training samples
    late_average             two full U-Nets; logits averaged where the optical pixel is clear, SAR logits elsewhere
    mid_concat, mid_sum      two encoders; features joined at every scale (1x1 convolution of the concatenation, or
                             the sum) and decoded once
    gated_mask               two encoders; f = f_sar + g * m * f_opt with g = sigmoid(conv[f_sar, f_opt]) and m the
                             clear-optical mask at that scale (a spatially masked gate)
    cross_rectify            two encoders; channel and spatial cross-modal rectification of each stream by the other
                             (CMX-style), then a 1x1 convolution of the concatenation
    distill_sar              a SAR-only stream trained with a distillation term from a trained early_concat teacher
                             (the training loop adds the term; the network is sar_only)
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ConfigError
from ..models.unet import ResNetUNet
from ..models.spatial import resize_bilinear
from . import channels as ch

MECHANISMS = ("sar_only", "optical_only", "early_concat", "late_average", "mid_concat", "mid_sum", "gated_mask",
              "cross_rectify", "modality_dropout", "distill_sar")
TWO_ENCODER = ("mid_concat", "mid_sum", "gated_mask", "cross_rectify")
ENCODERS = ("resnet18", "resnet34", "resnet50")
# channels of the encoder features at strides 2, 4, 8, 16, 32
FEATURE_WIDTHS = {"resnet18": (64, 64, 128, 256, 512), "resnet34": (64, 64, 128, 256, 512),
                  "resnet50": (64, 256, 512, 1024, 2048)}


def weights_path(arch: Mapping, local: Any) -> tuple[str | None, str]:
    """(path or None, note) of the ImageNet ResNet-50 weights for `arch.pretrained` (true | false | auto)."""
    want = arch.get("pretrained", "auto")
    encoder = str(arch.get("encoder", "resnet50"))
    if encoder not in ENCODERS:
        raise ConfigError(f"learn: encoder {encoder!r} not in {ENCODERS}")
    if want is False or str(want).lower() == "false":
        return None, "from scratch (pretrained: false)"
    if encoder != "resnet50":
        if want is True or str(want).lower() == "true":
            raise ConfigError(f"learn: ImageNet weights exist for resnet50 only, not {encoder}")
        return None, f"from scratch ({encoder} has no local weights)"
    path = None
    if local is not None:
        try:
            path = local.weight("resnet50", required=False) if hasattr(local, "weight") else local.get("resnet50")
        except Exception:  # noqa: BLE001 - an unreadable paths file means no weights
            path = None
    if path is not None and not __import__("pathlib").Path(path).expanduser().is_file():
        path = None
    if path is None:
        if want is True or str(want).lower() == "true":
            raise ConfigError("learn: pretrained: true but paths.official_assets.resnet50_imagenet is missing")
        return None, "from scratch (no resnet50_imagenet file configured)"
    return str(path), "ImageNet resnet50"


def _unet(in_channels: int, names: Sequence[str], num_classes: int, encoder: str, weights: str | None,
          name: str, freeze_bn: bool = False) -> ResNetUNet:
    """The U-Net ResNet of models/unet.py. freeze_bn False (round 6): batch statistics while training, as in standard
    fine-tuning; frozen ImageNet statistics with a fresh first convolution let the activations grow until training
    diverges."""
    return ResNetUNet(in_channels, list(names), encoder=encoder, weights=weights, num_outputs=num_classes, name=name,
                      freeze_bn=bool(freeze_bn))


def _encode(net: ResNetUNet, x: torch.Tensor) -> list[torch.Tensor]:
    s2 = net.stem(x)
    s4 = net.layer1(net.pool(s2))
    s8 = net.layer2(s4)
    s16 = net.layer3(s8)
    return [s2, s4, s8, s16, net.layer4(s16)]


def _decode(net: ResNetUNet, feats: Sequence[torch.Tensor], size) -> torch.Tensor:
    s2, s4, s8, s16, d = feats
    for block, skip in zip(net.blocks, (s16, s8, s4, s2)):
        d = block(d, skip, skip.shape[-2:])
    d = net.final(d, None, size)
    return net.classifier(d).float()


class Select(nn.Module):
    """A network on a subset of the input channels."""

    def __init__(self, net: nn.Module, index: Sequence[int]):
        super().__init__()
        self.net = net
        self.register_buffer("index", torch.as_tensor(list(index), dtype=torch.long), persistent=False)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict:
        x = batch["x"].index_select(1, self.index.to(batch["x"].device))
        return self.net({**batch, "x": x})


class ModalityDropout(nn.Module):
    """Zeroes the optical channels of a random share `p` of the training samples (eval: identity)."""

    def __init__(self, net: nn.Module, optical: Sequence[int], p: float = 0.5):
        super().__init__()
        self.net = net
        self.p = float(p)
        self.register_buffer("optical", torch.as_tensor(list(optical), dtype=torch.long), persistent=False)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict:
        x = batch["x"]
        if self.training and self.p > 0 and self.optical.numel():
            drop = torch.rand(x.shape[0], device=x.device) < self.p
            if drop.any():
                x = x.clone()
                idx = self.optical.to(x.device)
                sub = x[:, idx]
                sub[drop] = 0.0
                x[:, idx] = sub
        return self.net({**batch, "x": x})


class _Rectify(nn.Module):
    """Channel and spatial cross-modal rectification of two feature maps of `c` channels."""

    def __init__(self, c: int, reduction: int = 4):
        super().__init__()
        hidden = max(8, 2 * c // reduction)
        self.channel = nn.Sequential(nn.Linear(4 * c, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 2 * c))
        self.spatial = nn.Sequential(nn.Conv2d(2 * c, max(8, c // reduction), 1), nn.ReLU(inplace=True),
                                     nn.Conv2d(max(8, c // reduction), 2, 1))
        self.out = nn.Conv2d(2 * c, c, 1)
        self.lam = 0.5

    def forward(self, a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        c = a.shape[1]
        joint = torch.cat([a, b], 1)
        pooled = torch.cat([F.adaptive_avg_pool2d(joint, 1), F.adaptive_max_pool2d(joint, 1)], 1).flatten(1)
        wc = torch.sigmoid(self.channel(pooled))[:, :, None, None]
        ws = torch.sigmoid(self.spatial(joint))
        b = b * mask
        a2 = a + self.lam * (wc[:, c:] * b + ws[:, 1:2] * b)
        b2 = b + self.lam * (wc[:, :c] * a + ws[:, 0:1] * a)
        return self.out(torch.cat([a2, b2 * mask], 1))


class TwoStream(nn.Module):
    """Two ResNet encoders (SAR, optical) joined at every scale (mid_concat, mid_sum, gated_mask, cross_rectify) or
    two full U-Nets averaged (late_average)."""

    def __init__(self, mechanism: str, names: Sequence[str], num_classes: int, encoder: str, weights: str | None,
                 freeze_bn: bool = False):
        super().__init__()
        if mechanism not in TWO_ENCODER + ("late_average",):
            raise ValueError(f"TwoStream: unknown mechanism {mechanism}")
        self.mechanism = mechanism
        names = list(names)
        sar, opt = ch.sar_indices(names), ch.optical_indices(names)
        if not sar or not opt:
            raise ConfigError(f"{mechanism} needs SAR and optical channels, got {names}")
        if "optical_valid" not in names:
            raise ConfigError(f"{mechanism} needs the optical_valid channel")
        self.register_buffer("sar_idx", torch.as_tensor(sar, dtype=torch.long), persistent=False)
        self.register_buffer("opt_idx", torch.as_tensor(opt, dtype=torch.long), persistent=False)
        self.mask_index = names.index("optical_valid")
        self.sar = _unet(len(sar), [names[i] for i in sar], num_classes, encoder, weights, f"{mechanism}_sar", freeze_bn)
        self.opt = _unet(len(opt), [names[i] for i in opt], num_classes, encoder, weights, f"{mechanism}_opt", freeze_bn)
        if mechanism != "late_average":
            del self.opt.blocks, self.opt.final, self.opt.classifier       # the optical decoder is not used
            widths = FEATURE_WIDTHS[encoder]
            if mechanism == "mid_concat":
                self.fuse = nn.ModuleList([nn.Conv2d(2 * c, c, 1) for c in widths])
            elif mechanism == "gated_mask":
                self.fuse = nn.ModuleList([nn.Conv2d(2 * c, c, 1) for c in widths])
                for conv in self.fuse:
                    nn.init.zeros_(conv.weight)
                    nn.init.constant_(conv.bias, -1.0)
            elif mechanism == "cross_rectify":
                self.fuse = nn.ModuleList([_Rectify(c) for c in widths])
            else:
                self.fuse = None

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict:
        x = batch["x"]
        xs = x.index_select(1, self.sar_idx.to(x.device))
        xo = x.index_select(1, self.opt_idx.to(x.device))
        mask = x[:, self.mask_index:self.mask_index + 1].clamp(0, 1)
        if self.mechanism == "late_average":
            ls, lo = self.sar({"x": xs})["logits"], self.opt({"x": xo})["logits"]
            return {"logits": torch.where(mask > 0.5, 0.5 * (ls + lo), ls)}
        fs, fo = _encode(self.sar, xs), _encode(self.opt, xo)
        out = []
        for i, (a, b) in enumerate(zip(fs, fo)):
            m = F.interpolate(mask, size=a.shape[-2:], mode="area")
            if self.mechanism == "mid_sum":
                out.append(a + b * m)
            elif self.mechanism == "mid_concat":
                out.append(self.fuse[i](torch.cat([a, b * m], 1)))
            elif self.mechanism == "gated_mask":
                g = torch.sigmoid(self.fuse[i](torch.cat([a, b * m], 1)))
                out.append(a + g * m * b)
            else:
                out.append(self.fuse[i](a, b, m))
        return {"logits": _decode(self.sar, out, x.shape[-2:])}


def build(arch: Mapping, channel_names: Sequence[str], num_classes: int, local: Any = None, *,
          mechanism: str = "early_concat", modality_dropout_p: float = 0.5) -> tuple[nn.Module, dict]:
    """(network, provenance) for `mechanism` on the channels `channel_names` (the dataset's channels, in order)."""
    if mechanism not in MECHANISMS:
        raise ConfigError(f"unknown mechanism {mechanism!r} (known {MECHANISMS})")
    names = list(channel_names)
    encoder = str(arch.get("encoder", "resnet50"))
    weights, note = weights_path(arch, local)
    sar, opt = ch.sar_indices(names), ch.optical_indices(names)
    k = int(num_classes)
    fb = bool(arch.get("freeze_bn", False))
    if mechanism in ("sar_only", "distill_sar"):
        if not sar:
            raise ConfigError(f"{mechanism} needs SAR channels")
        net = Select(_unet(len(sar), [names[i] for i in sar], k, encoder, weights, mechanism, fb), sar)
    elif mechanism == "optical_only":
        if not opt:
            raise ConfigError("optical_only needs optical channels")
        net = Select(_unet(len(opt), [names[i] for i in opt], k, encoder, weights, mechanism, fb), opt)
    elif mechanism == "early_concat":
        net = _unet(len(names), names, k, encoder, weights, mechanism, fb)
    elif mechanism == "modality_dropout":
        if not opt:
            raise ConfigError("modality_dropout needs optical channels")
        net = ModalityDropout(_unet(len(names), names, k, encoder, weights, mechanism, fb), opt, modality_dropout_p)
    else:
        net = TwoStream(mechanism, names, k, encoder, weights, fb)
    n = sum(p.numel() for p in net.parameters())
    return net, {"mechanism": mechanism, "encoder": encoder, "weights": note, "freeze_bn": fb, "channels": names,
                 "num_classes": k, "parameters": int(n)}


def has_batchnorm(model: nn.Module) -> bool:
    return any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())


def norm_parameters(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """Affine parameters of every normalisation layer (BatchNorm, GroupNorm, LayerNorm, InstanceNorm)."""
    kinds = (nn.modules.batchnorm._BatchNorm, nn.GroupNorm, nn.LayerNorm, nn.modules.instancenorm._InstanceNorm)
    out = []
    for mname, module in model.named_modules():
        if isinstance(module, kinds):
            for pname, p in module.named_parameters(recurse=False):
                out.append((f"{mname}.{pname}" if mname else pname, p))
    return out


def resize_logits(logits: torch.Tensor, size) -> torch.Tensor:
    return logits if tuple(logits.shape[-2:]) == tuple(size) else resize_bilinear(logits, size)
