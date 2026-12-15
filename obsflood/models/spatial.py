"""Deterministic resizing and pooling shared by every decoder (port of TRACE-Flood models/spatial.py and the pooling
helpers of models/uper.py).

On CUDA under torch.use_deterministic_algorithms(True), the backward of bilinear interpolation and of adaptive average
pooling is non-deterministic or refused. The helpers below use fixed separable matrices there, so training stays
reproducible; on CPU (and on CUDA without strict mode) they call the native operators, which give the same values.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _linear_matrix(in_size: int, out_size: int, x: torch.Tensor) -> torch.Tensor:
    """The (out_size, in_size) bilinear sampling matrix (align_corners=False, edge values replicated)."""
    coordinates = ((torch.arange(out_size, device=x.device, dtype=torch.float64) + 0.5)
                   * (float(in_size) / float(out_size)) - 0.5).clamp(0, in_size - 1)
    lower = coordinates.floor().long()
    upper = (lower + 1).clamp_max(in_size - 1)
    fraction = coordinates - lower
    axis = torch.arange(in_size, device=x.device)
    weights = ((axis[None] == lower[:, None]) * (1 - fraction[:, None])
               + (axis[None] == upper[:, None]) * fraction[:, None])
    return weights.to(dtype=x.dtype)


def resize_bilinear(x: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    """Bilinear resize of (..., H, W) to `size`, identity when the size already matches.

    CUDA's interpolation backward uses atomic additions; separable fixed matrices have deterministic matrix-product
    backwards (with the configured cuBLAS workspace), so strict mode uses them. Elsewhere the native operator."""
    target = (int(size[0]), int(size[1]))
    if tuple(x.shape[-2:]) == target:
        return x
    if x.is_cuda and torch.are_deterministic_algorithms_enabled():
        rows = _linear_matrix(int(x.shape[-2]), target[0], x)
        columns = _linear_matrix(int(x.shape[-1]), target[1], x)
        return torch.matmul(torch.matmul(rows, x), columns.transpose(0, 1))
    return F.interpolate(x, size=target, mode="bilinear", align_corners=False)


def adaptive_average_matrix(in_size: int, out_size: int, *, device: torch.device,
                            dtype: torch.dtype) -> torch.Tensor:
    """The (out_size, in_size) averaging matrix of adaptive pooling.

    Output position i averages the input window [floor(i * in / out), ceil((i + 1) * in / out)); as a matrix the
    whole operation is a matrix product, deterministic on CUDA."""
    matrix = torch.zeros(int(out_size), int(in_size), device=device, dtype=dtype)
    for index in range(int(out_size)):
        start = (index * int(in_size)) // int(out_size)
        end = -((-(index + 1) * int(in_size)) // int(out_size))
        matrix[index, start:end] = 1.0 / float(end - start)
    return matrix


class DeterministicAdaptiveAvgPool2d(nn.Module):
    """Adaptive average pooling from means, fixed windows (exact divisors) or averaging matrices."""

    def __init__(self, output_size: int | tuple[int, int]):
        super().__init__()
        size = (output_size, output_size) if isinstance(output_size, int) else tuple(output_size)
        self.output_size = (int(size[0]), int(size[1]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_h, out_w = self.output_size
        in_h, in_w = int(x.shape[-2]), int(x.shape[-1])
        if (out_h, out_w) == (in_h, in_w):
            return x
        if (out_h, out_w) == (1, 1):
            return x.mean(dim=(-2, -1), keepdim=True)
        if in_h % out_h == 0 and in_w % out_w == 0:
            return F.avg_pool2d(x, kernel_size=(in_h // out_h, in_w // out_w))
        rows = adaptive_average_matrix(in_h, out_h, device=x.device, dtype=x.dtype)
        columns = adaptive_average_matrix(in_w, out_w, device=x.device, dtype=x.dtype)
        # (out_h, in_h) x (..., in_h, in_w) x (out_w, in_w) -> (..., out_h, out_w)
        return torch.einsum("hi,...ij,wj->...hw", rows, x, columns)


def area_resize(x: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    """Area (adaptive average) resize of (..., H, W) to `size`, deterministic."""
    return DeterministicAdaptiveAvgPool2d((int(size[0]), int(size[1])))(x)


def masked_average(x: torch.Tensor, weight: torch.Tensor, size: Sequence[int],
                   eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Per output cell: sum(w x) / sum(w) and the mean weight (the observed fraction); zero where nothing is observed.

    x (B, C, H, W) or (B, H, W)-broadcastable with weight (B, 1, H, W) in [0, 1]."""
    w = weight.to(x.dtype)
    numerator = area_resize(x * w, size)
    support = area_resize(w, size)
    mean = torch.where(support > eps, numerator / support.clamp_min(eps), torch.zeros_like(numerator))
    return mean, support
