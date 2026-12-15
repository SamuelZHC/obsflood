"""Baseline 'unet_r50': a U-Net decoder on a torchvision ResNet-50 encoder.

The encoder is torchvision.models.resnet50(weights=None) (nothing is downloaded); with pretrained weights the local
ImageNet file (paths.official_assets.resnet50_imagenet) is loaded strictly, then the first convolution is adapted to
the C input channels (mean RGB kernel x 3 / C on every channel). Pretrained BatchNorm running statistics stay frozen
(the encoder's BatchNorm layers remain in eval mode under model.train(); their affine parameters train). The decoder
follows the common U-Net layout (skips at strides 2, 4, 8, 16; channels 256, 128, 64, 32, 16) with GroupNorm blocks
and bilinear upsampling to each skip's exact size, so any input of at least 32 px works.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from ..console import get_logger
from .common import file_sha256, inflate_kernel, model_input, unwrap_state_dict
from .spatial import resize_bilinear
from .uper import ConvNormAct

RESNETS = ("resnet18", "resnet34", "resnet50")       # resnet18/34: small variants for tests and checks
DECODER_CHANNELS = (256, 128, 64, 32, 16)


def load_resnet_weights(net: nn.Module, weights_path: str | Path, *, expected_sha256: str = "") -> dict[str, Any]:
    """Strict load of a torchvision ResNet state dict ('state_dict'/'model' wrappers and 'module.' unwrapped)."""
    path = Path(weights_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"ResNet weights not found at {path}; set paths.official_assets.resnet50_imagenet "
                                "in configs/local_paths.yaml or build the model with pretrained=false")
    digest = file_sha256(path)
    expected = str(expected_sha256 or "").strip().lower()
    if expected and digest != expected:
        raise ValueError(f"ResNet weights SHA-256 mismatch for {path}: expected {expected}, found {digest}")
    state = unwrap_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.load_state_dict(state, strict=True)
    return {"weights_path": str(path), "weights_sha256": digest,
            "hash_validation": "enforced" if expected else "recorded_only", "num_loaded_tensors": len(state)}


class DecoderBlock(nn.Module):
    """Upsample to the skip's size, concatenate the skip, two 3x3 ConvNormAct."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = ConvNormAct(in_channels + skip_channels, out_channels, 3)
        self.conv2 = ConvNormAct(out_channels, out_channels, 3)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None, size: Sequence[int]) -> torch.Tensor:
        x = resize_bilinear(x, size)
        if skip is not None:
            x = torch.cat([x, skip], 1)
        return self.conv2(self.conv1(x))


class ResNetUNet(nn.Module):
    """ResNet encoder (stem stride 2, layer1..4 strides 4..32) + U-Net decoder -> num_outputs logits (default 3:
    D/O/N) at the input grid. backbone_prefixes: the ResNet stem (its first convolution inflated from the pretrained
    one) and layer1..4."""

    backbone_prefixes = ("stem.", "layer1.", "layer2.", "layer3.", "layer4.")

    def __init__(self, in_channels: int, channel_names: Sequence[str] | None = None, *, encoder: str = "resnet50",
                 weights: str | Path | None = None, sha256: str = "",
                 decoder_channels: Sequence[int] = DECODER_CHANNELS, freeze_bn: bool | None = None,
                 num_outputs: int = 3, name: str = "unet_r50"):
        super().__init__()
        try:
            from torchvision import models as tvm
        except ImportError as exc:                     # pragma: no cover - torchvision is in the environment
            raise ImportError("unet models need torchvision (no download is performed)") from exc
        encoder = str(encoder or "resnet50").lower()
        if encoder not in RESNETS:
            raise ValueError(f"{name}: unknown ResNet {encoder!r}; expected one of {RESNETS}")
        decoder_channels = [int(c) for c in decoder_channels]
        if len(decoder_channels) != 5 or min(decoder_channels) < 1:
            raise ValueError(f"{name}: decoder_channels needs five positive widths, got {decoder_channels}")
        if int(num_outputs) < 1:
            raise ValueError(f"{name}: num_outputs must be >= 1")
        self.name = name
        self.in_channels = int(in_channels)
        self.num_outputs = int(num_outputs)
        self.channel_names = list(channel_names) if channel_names is not None else None
        net = getattr(tvm, encoder)(weights=None)
        self.provenance: dict[str, Any] = {"kind": "unet", "encoder": encoder, "pretrained": bool(weights),
                                           "decoder_channels": decoder_channels, "num_outputs": self.num_outputs}
        old = net.conv1
        conv1 = nn.Conv2d(self.in_channels, old.out_channels, kernel_size=old.kernel_size, stride=old.stride,
                          padding=old.padding, bias=False)
        if weights:
            self.provenance.update(load_resnet_weights(net, weights, expected_sha256=sha256))
            with torch.no_grad():
                conv1.weight.copy_(inflate_kernel(net.conv1.weight, self.in_channels))
            self.provenance["inflation_mode"] = "mean_scaled"
            get_logger("models").info(f"{name}: {encoder} ImageNet weights {Path(weights).name} "
                                      f"({self.provenance['num_loaded_tensors']} tensors, sha256 "
                                      f"{self.provenance['weights_sha256'][:12]}), first convolution mean-scaled "
                                      f"to {self.in_channels} channels")
        else:
            nn.init.kaiming_normal_(conv1.weight, mode="fan_out", nonlinearity="relu")
            self.provenance["inflation_mode"] = "from_scratch"
        self.stem = nn.Sequential(conv1, net.bn1, net.relu)
        self.pool = net.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4
        expansion = int(getattr(net.layer1[0], "expansion", 1))
        skips = [64, 64 * expansion, 128 * expansion, 256 * expansion]          # strides 2, 4, 8, 16
        deep = 512 * expansion                                                  # stride 32
        ins = [deep] + decoder_channels[:3]
        self.blocks = nn.ModuleList([DecoderBlock(i, s, o) for i, s, o in zip(ins, reversed(skips), decoder_channels)])
        self.final = DecoderBlock(decoder_channels[3], 0, decoder_channels[4])
        self.classifier = nn.Conv2d(decoder_channels[4], self.num_outputs, 1)
        self.freeze_bn = bool(weights) if freeze_bn is None else bool(freeze_bn)
        self.provenance["batch_norm"] = "frozen running statistics" if self.freeze_bn else "batch statistics"
        self._freeze_bn()

    def _encoder_modules(self) -> list[nn.Module]:
        return [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]

    def _freeze_bn(self) -> None:
        if self.freeze_bn:
            for part in self._encoder_modules():
                for module in part.modules():
                    if isinstance(module, nn.modules.batchnorm._BatchNorm):
                        module.eval()

    def train(self, mode: bool = True) -> "ResNetUNet":
        super().train(mode)
        self._freeze_bn()
        return self

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x = model_input(batch, self.in_channels, self.name, min_size=32)
        s2 = self.stem(x)
        s4 = self.layer1(self.pool(s2))
        s8 = self.layer2(s4)
        s16 = self.layer3(s8)
        d = self.layer4(s16)
        for block, skip in zip(self.blocks, (s16, s8, s4, s2)):
            d = block(d, skip, skip.shape[-2:])
        d = self.final(d, None, x.shape[-2:])
        return {"logits": self.classifier(d).float()}
