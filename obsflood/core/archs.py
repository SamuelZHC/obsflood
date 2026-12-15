"""The architectures a pilot round compares. They span what an architecture can change: the receptive field (one
pixel, 31 px, the whole chip), depth and width, ImageNet pretraining and global attention.

    pixel               three 1x1 convolutions (64 wide, batch norm): each pixel on its own values only
    local               four dilated 3x3 convolutions (dilations 1, 2, 4, 8; 64 wide): a 31 px receptive field
    unet_r18            U-Net on a ResNet-18 encoder, from scratch
    unet_r50            U-Net on a ResNet-50 encoder, from scratch
    unet_r50_imagenet   the same with the local ImageNet weights (the standard source network); skipped without them
    vit                 a Vision Transformer encoder (8 px patches, width 192, 6 layers, 6 heads, 2-D sine-cosine
                        positions computed for any chip size) with a light convolutional head that also sees the input
                        at full resolution

Every network takes {'x': (B, C, H, W)} for any H, W >= 32 and returns {'logits': (B, K, H, W)}.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ConfigError
from ..models.unet import ResNetUNet

ARCHS = ("pixel", "local", "unet_r18", "unet_r50", "unet_r50_imagenet", "vit")


class ArchUnavailable(RuntimeError):
    """An architecture that cannot be built here (e.g. no local ImageNet weights)."""


class PixelNet(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(in_channels, width, 1), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
                                 nn.Conv2d(width, width, 1), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
                                 nn.Conv2d(width, num_classes, 1))

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict:
        return {"logits": self.net(batch["x"]).float()}


class LocalNet(nn.Module):
    DILATIONS = (1, 2, 4, 8)

    def __init__(self, in_channels: int, num_classes: int, width: int = 64):
        super().__init__()
        layers, c = [], in_channels
        for d in self.DILATIONS:
            layers += [nn.Conv2d(c, width, 3, padding=d, dilation=d), nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
            c = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(width, num_classes, 1)

    @classmethod
    def receptive_field(cls) -> int:
        return 1 + 2 * sum(cls.DILATIONS)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict:
        return {"logits": self.head(self.body(batch["x"])).float()}


def sincos_2d(h: int, w: int, dim: int, device, dtype) -> torch.Tensor:
    """(h*w, dim) 2-D sine-cosine positions (dim divisible by 4), row-major like flatten(2)."""
    if dim % 4:
        raise ValueError("sincos_2d: dim must be divisible by 4")
    quarter = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(quarter, device=device, dtype=torch.float32) / max(quarter, 1)))
    ys, xs = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                            torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    oy, ox = ys.reshape(-1, 1) * omega[None], xs.reshape(-1, 1) * omega[None]
    return torch.cat([oy.sin(), oy.cos(), ox.sin(), ox.cos()], 1).to(dtype)


class ViTSeg(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, *, patch: int = 8, dim: int = 192, depth: int = 6,
                 heads: int = 6, mlp_ratio: float = 4.0, head_width: int = 64):
        super().__init__()
        self.patch, self.dim = int(patch), int(dim)
        self.embed = nn.Conv2d(in_channels, dim, patch, stride=patch)
        layer = nn.TransformerEncoderLayer(dim, heads, int(dim * mlp_ratio), dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Conv2d(dim, head_width, 3, padding=1), nn.GroupNorm(8, head_width), nn.GELU())
        self.refine = nn.Sequential(nn.Conv2d(head_width + in_channels, head_width, 3, padding=1),
                                    nn.GroupNorm(8, head_width), nn.GELU(), nn.Conv2d(head_width, num_classes, 1))

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict:
        x = batch["x"]
        h0, w0 = x.shape[-2:]
        ph, pw = (-h0) % self.patch, (-w0) % self.patch
        xp = F.pad(x, (0, pw, 0, ph)) if (ph or pw) else x
        t = self.embed(xp)
        b, d, h, w = t.shape
        seq = t.flatten(2).transpose(1, 2) + sincos_2d(h, w, d, t.device, t.dtype)[None]
        seq = self.norm(self.encoder(seq))
        f = self.head(seq.transpose(1, 2).reshape(b, d, h, w))
        f = F.interpolate(f, size=xp.shape[-2:], mode="bilinear", align_corners=False)[..., :h0, :w0]
        return {"logits": self.refine(torch.cat([f, x.to(f.dtype)], 1)).float()}


def build(name: str, channel_names: Sequence[str], num_classes: int, local: Any = None) -> tuple[nn.Module, dict]:
    """(network, provenance) of architecture `name` on `channel_names`."""
    if name not in ARCHS:
        raise ConfigError(f"unknown architecture {name!r} (known {ARCHS})")
    names, c, k = list(channel_names), len(channel_names), int(num_classes)
    note = "from scratch"
    if name == "pixel":
        net: nn.Module = PixelNet(c, k)
    elif name == "local":
        net = LocalNet(c, k)
    elif name == "vit":
        net = ViTSeg(c, k)
    else:
        encoder = "resnet18" if name == "unet_r18" else "resnet50"
        weights = None
        if name == "unet_r50_imagenet":
            from ..learn.nets import weights_path
            try:
                weights, note = weights_path({"encoder": "resnet50", "pretrained": True}, local)
            except ConfigError as exc:
                raise ArchUnavailable(f"unet_r50_imagenet needs the local ImageNet ResNet-50 weights ({exc})") \
                    from None
        net = ResNetUNet(c, names, encoder=encoder, weights=weights, num_outputs=k, name=name, freeze_bn=False)
    n = sum(p.numel() for p in net.parameters())
    return net, {"arch": name, "weights": note, "channels": names, "num_classes": k, "parameters": int(n)}


def available(name: str, local: Any = None) -> tuple[bool, str]:
    """(buildable here, reason)."""
    if name not in ARCHS:
        return False, f"unknown architecture {name!r}"
    if name == "unet_r50_imagenet":
        from ..learn.nets import weights_path
        try:
            weights_path({"encoder": "resnet50", "pretrained": True}, local)
        except ConfigError as exc:
            return False, f"no local ImageNet ResNet-50 weights ({exc})"
    return True, ""


def receptive_field(name: str) -> str:
    return {"pixel": "1 px", "local": f"{LocalNet.receptive_field()} px", "vit": "whole chip (attention)"}.get(
        name, "whole chip (encoder stride 32)")
