"""UPerNet decoder with deterministic pooling and resizing (port of TRACE-Flood models/uper.py).

GroupNorm + SiLU everywhere (no BatchNorm: batch-size independent, works at batch 1). The head works at stride 4 of
the input; callers resize its output to the input grid with spatial.resize_bilinear.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .spatial import DeterministicAdaptiveAvgPool2d, adaptive_average_matrix, resize_bilinear

__all__ = ["ConvNormAct", "DeterministicAdaptiveAvgPool2d", "PyramidPoolingModule", "UPerHead",
           "adaptive_average_matrix", "group_norm", "zero_conv"]


def group_norm(num_channels: int, max_groups: int = 32) -> nn.GroupNorm:
    """GroupNorm with min(32, C // 2) groups, reduced until it divides C and leaves >= 2 channels per group."""
    channels = int(num_channels)
    groups = min(int(max_groups), max(1, channels // 2))
    while groups > 1 and (channels % groups != 0 or channels // groups < 2):
        groups -= 1
    return nn.GroupNorm(groups, channels)


_group_norm = group_norm            # the TRACE-Flood name


class ConvNormAct(nn.Sequential):
    """Convolution (no bias), GroupNorm, SiLU."""

    def __init__(self, in_channels: int, out_channels: int, kernel: int = 3, stride: int = 1,
                 padding: int | None = None):
        padding = kernel // 2 if padding is None else padding
        super().__init__(
            nn.Conv2d(int(in_channels), int(out_channels), kernel, stride, padding, bias=False),
            group_norm(int(out_channels)),
            nn.SiLU(inplace=True),
        )


def zero_conv(in_channels: int, out_channels: int, kernel: int = 1) -> nn.Conv2d:
    """A convolution whose weight and bias start at zero (its output is exactly 0 until it is trained)."""
    conv = nn.Conv2d(int(in_channels), int(out_channels), kernel, padding=kernel // 2, bias=True)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


class PyramidPoolingModule(nn.Module):
    """UPerNet pyramid pooling on the deepest feature level."""

    def __init__(self, in_channels: int, out_channels: int, pool_scales: Sequence[int] = (1, 2, 3, 6)):
        super().__init__()
        self.stages = nn.ModuleList([
            nn.Sequential(
                DeterministicAdaptiveAvgPool2d(int(scale)),
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                group_norm(out_channels),
                nn.SiLU(inplace=True),
            )
            for scale in pool_scales
        ])
        self.bottleneck = ConvNormAct(in_channels + len(tuple(pool_scales)) * out_channels, out_channels, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        parts = [x]
        for stage in self.stages:
            parts.append(resize_bilinear(stage(x), size))
        return self.bottleneck(torch.cat(parts, dim=1))


class UPerHead(nn.Module):
    """UPerNet decoder (laterals, PPM, top-down path, fusion at stride 4) plus a 1x1 classifier.

    num_classes 0 (or None) builds the decoder without a classifier: forward then returns the fused (B, channels,
    h, w) features (for heads of one's own)."""

    def __init__(self, in_channels: Sequence[int], num_classes: int | None, channels: int = 128,
                 pool_scales: Sequence[int] = (1, 2, 3, 6), dropout: float = 0.1, ppm_channels: int | None = None):
        super().__init__()
        dims = [int(c) for c in in_channels]
        if len(dims) < 2:
            raise ValueError("UPerHead expects at least two feature levels")
        channels = int(channels)
        ppm_channels = int(ppm_channels or max(channels // 2, 32))
        self.laterals = nn.ModuleList([nn.Conv2d(c, channels, 1) for c in dims[:-1]])
        self.lateral_smooth = nn.ModuleList([ConvNormAct(channels, channels, 3) for _ in dims[:-1]])
        self.ppm = PyramidPoolingModule(dims[-1], ppm_channels, pool_scales=pool_scales)
        self.ppm_proj = (nn.Identity() if ppm_channels == channels
                         else ConvNormAct(ppm_channels, channels, 1, 1, padding=0))
        self.fpn_smooth = nn.ModuleList([ConvNormAct(channels, channels, 3) for _ in dims[:-1]])
        self.fuse = nn.Sequential(
            ConvNormAct(channels * len(dims), channels, 3),
            nn.Dropout2d(float(dropout)) if float(dropout) > 0 else nn.Identity(),
            ConvNormAct(channels, channels, 3),
        )
        self.num_classes = int(num_classes or 0)
        self.classifier = nn.Conv2d(channels, self.num_classes, 1) if self.num_classes > 0 else None
        self.channels = channels

    def decode(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        """The fused (B, channels, h, w) decoder features at the resolution of the first level (stride 4)."""
        laterals = [smooth(lateral(f)) for lateral, smooth, f
                    in zip(self.laterals, self.lateral_smooth, features[:-1])]
        laterals.append(self.ppm_proj(self.ppm(features[-1])))
        for index in range(len(laterals) - 1, 0, -1):
            laterals[index - 1] = laterals[index - 1] + resize_bilinear(laterals[index],
                                                                        laterals[index - 1].shape[-2:])
        outputs = [smooth(laterals[i]) for i, smooth in enumerate(self.fpn_smooth)]
        outputs.append(laterals[-1])
        target = outputs[0].shape[-2:]
        outputs = [o if o.shape[-2:] == target else resize_bilinear(o, target) for o in outputs]
        return self.fuse(torch.cat(outputs, dim=1))

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        fused = self.decode(features)
        return fused if self.classifier is None else self.classifier(fused)
