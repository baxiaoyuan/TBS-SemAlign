from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _groups(channels: int) -> int:
    for value in (32, 16, 8, 4, 2):
        if channels % value == 0:
            return value
    return 1


class ConvNormAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
    ) -> None:
        padding = dilation * (kernel_size // 2)
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )


class DepthwiseResidual(nn.Module):
    def __init__(self, channels: int, expansion: int = 2, dilation: int = 1) -> None:
        super().__init__()
        hidden = channels * expansion
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            3,
            padding=dilation,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.norm = nn.GroupNorm(_groups(channels), channels)
        self.expand = nn.Conv2d(channels, hidden, 1)
        self.project = nn.Conv2d(hidden, channels, 1)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 1e-3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.silu(self.norm(self.depthwise(x)))
        x = self.project(F.gelu(self.expand(x)))
        return residual + self.scale * x


class PyramidEncoder(nn.Module):
    """Compact cytology encoder exposing 1/4, 1/8, and 1/16 feature maps."""

    def __init__(self, base_channels: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvNormAct(3, base_channels // 2, 3, 2),
            ConvNormAct(base_channels // 2, base_channels, 3, 2),
            DepthwiseResidual(base_channels),
        )
        self.stage8 = nn.Sequential(
            ConvNormAct(base_channels, base_channels * 2, 3, 2),
            DepthwiseResidual(base_channels * 2),
            DepthwiseResidual(base_channels * 2, dilation=2),
        )
        self.stage16 = nn.Sequential(
            ConvNormAct(base_channels * 2, base_channels * 4, 3, 2),
            DepthwiseResidual(base_channels * 4),
            DepthwiseResidual(base_channels * 4, dilation=2),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f4 = self.stem(x)
        f8 = self.stage8(f4)
        f16 = self.stage16(f8)
        return f4, f8, f16


class UpsampleFuse(nn.Module):
    def __init__(self, skip_channels: int, deep_channels: int, out_channels: int) -> None:
        super().__init__()
        self.deep = ConvNormAct(deep_channels, out_channels, 1)
        self.skip = ConvNormAct(skip_channels, out_channels, 1)
        self.refine = nn.Sequential(
            ConvNormAct(out_channels * 2, out_channels),
            DepthwiseResidual(out_channels),
        )

    def forward(self, deep: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        deep = F.interpolate(self.deep(deep), size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine(torch.cat([deep, self.skip(skip)], dim=1))

