from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import ConvNormAct, DepthwiseResidual, PyramidEncoder, UpsampleFuse


class CenterBoundaryCytoSeg(nn.Module):
    """Center-conditioned nucleus/cell segmentation with boundary and distance supervision."""

    def __init__(self, feature_channels: int = 96, use_center_prior: bool = True) -> None:
        super().__init__()
        self.use_center_prior = use_center_prior
        base = max(32, feature_channels // 2)
        self.encoder = PyramidEncoder(base)
        self.center_encoder = nn.Sequential(
            ConvNormAct(1, base // 2, 5, 2),
            ConvNormAct(base // 2, base, 3, 2),
        )
        self.bottleneck = nn.Sequential(
            ConvNormAct(base * 4, feature_channels * 2, 1),
            DepthwiseResidual(feature_channels * 2, dilation=2),
            DepthwiseResidual(feature_channels * 2, dilation=4),
        )
        self.decode8 = UpsampleFuse(base * 2, feature_channels * 2, feature_channels)
        self.decode4 = UpsampleFuse(base * 2, feature_channels, feature_channels)
        self.decode2 = nn.Sequential(
            ConvNormAct(feature_channels, feature_channels // 2),
            DepthwiseResidual(feature_channels // 2),
        )
        out = feature_channels // 2
        self.nucleus = nn.Conv2d(out, 1, 1)
        self.cell = nn.Conv2d(out, 1, 1)
        self.boundary = nn.Conv2d(out, 1, 1)
        self.distance = nn.Conv2d(out, 1, 1)
        self.center_offset = nn.Conv2d(out, 2, 1)

    def forward(self, image: torch.Tensor, center_prior: torch.Tensor) -> dict[str, torch.Tensor]:
        if center_prior.shape[-2:] != image.shape[-2:]:
            center_prior = F.interpolate(center_prior, image.shape[-2:], mode="bilinear", align_corners=False)
        if not self.use_center_prior:
            center_prior = torch.zeros_like(center_prior)
        f4, f8, f16 = self.encoder(image)
        center_f4 = self.center_encoder(center_prior)
        x = self.bottleneck(f16)
        x = self.decode8(x, f8)
        x = self.decode4(x, torch.cat([f4, center_f4], dim=1))
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.decode2(x)
        x = F.interpolate(x, size=image.shape[-2:], mode="bilinear", align_corners=False)
        return {
            "nucleus_logits": self.nucleus(x),
            "cell_logits": self.cell(x),
            "boundary_logits": self.boundary(x),
            "signed_distance": torch.tanh(self.distance(x)),
            "center_offset": torch.tanh(self.center_offset(x)),
        }
