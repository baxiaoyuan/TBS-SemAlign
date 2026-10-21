from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import ConvNormAct, DepthwiseResidual, PyramidEncoder


def crop_feature_by_normalized_boxes(
    feature: torch.Tensor,
    boxes: torch.Tensor,
    output_size: tuple[int, int],
) -> torch.Tensor:
    """Differentiably sample one overview feature crop for every native-resolution tile."""
    batch, channels, _, _ = feature.shape
    if boxes.ndim != 3 or boxes.shape[0] != batch or boxes.shape[-1] != 4:
        raise ValueError("boxes must have shape [B, T, 4] in normalized xyxy coordinates")
    tile_count = boxes.shape[1]
    out_h, out_w = output_size
    ys = torch.linspace(0, 1, out_h, device=feature.device, dtype=feature.dtype)
    xs = torch.linspace(0, 1, out_w, device=feature.device, dtype=feature.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    xx = xx.view(1, 1, out_h, out_w)
    yy = yy.view(1, 1, out_h, out_w)
    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    grid_x = x1[..., None, None] + xx * (x2 - x1)[..., None, None]
    grid_y = y1[..., None, None] + yy * (y2 - y1)[..., None, None]
    grid = torch.stack([grid_x * 2 - 1, grid_y * 2 - 1], dim=-1)
    expanded = feature[:, None].expand(batch, tile_count, channels, *feature.shape[-2:])
    sampled = F.grid_sample(
        expanded.reshape(batch * tile_count, channels, *feature.shape[-2:]),
        grid.reshape(batch * tile_count, out_h, out_w, 2),
        mode="bilinear",
        padding_mode="reflection",
        align_corners=True,
    )
    return sampled


class PredictionHead(nn.Module):
    def __init__(self, channels: int, classes: int) -> None:
        super().__init__()
        self.shared = nn.Sequential(DepthwiseResidual(channels), ConvNormAct(channels, channels))
        self.center = nn.Conv2d(channels, 1, 1)
        self.classes = nn.Conv2d(channels, classes, 1)
        self.offset = nn.Conv2d(channels, 2, 1)
        self.size = nn.Conv2d(channels, 2, 1)
        self.clinical_quality = nn.Conv2d(channels, 1, 1)
        nn.init.constant_(self.center.bias, -2.19)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.shared(x)
        return {
            "center_logits": self.center(x),
            "class_logits": self.classes(x),
            "offset": torch.tanh(self.offset(x)),
            "size": F.softplus(self.size(x)),
            "clinical_quality_logits": self.clinical_quality(x),
        }


class HiLoCytoLocator(nn.Module):
    """Global low-resolution search fused with native-resolution cellular localization."""

    def __init__(
        self,
        classes: int = 4,
        feature_channels: int = 128,
        use_overview_context: bool = True,
    ) -> None:
        super().__init__()
        self.use_overview_context = use_overview_context
        base = max(32, feature_channels // 2)
        self.overview_encoder = PyramidEncoder(base)
        self.native_encoder = PyramidEncoder(base)
        self.overview_fusion = nn.Sequential(
            ConvNormAct(base * 4, feature_channels, 1),
            DepthwiseResidual(feature_channels, dilation=2),
        )
        self.overview_head = PredictionHead(feature_channels, classes)
        self.context_projection = ConvNormAct(base * 2, feature_channels, 1)
        self.native_projection = ConvNormAct(base * 2, feature_channels, 1)
        self.cross_scale_fusion = nn.Sequential(
            ConvNormAct(feature_channels * 2, feature_channels),
            DepthwiseResidual(feature_channels),
            DepthwiseResidual(feature_channels, dilation=2),
        )
        self.native_head = PredictionHead(feature_channels, classes)

    def forward(
        self,
        overview: torch.Tensor,
        native_tiles: torch.Tensor,
        tile_boxes_normalized: torch.Tensor,
    ) -> dict[str, dict[str, torch.Tensor]]:
        if native_tiles.ndim != 5:
            raise ValueError("native_tiles must have shape [B, T, C, H, W]")
        batch, tile_count, channels, tile_h, tile_w = native_tiles.shape
        _, overview_f8, overview_f16 = self.overview_encoder(overview)
        overview_map = self.overview_fusion(overview_f16)
        overview_predictions = self.overview_head(overview_map)

        flat_tiles = native_tiles.reshape(batch * tile_count, channels, tile_h, tile_w)
        _, native_f8, _ = self.native_encoder(flat_tiles)
        native_feature = self.native_projection(native_f8)
        if self.use_overview_context:
            overview_context = crop_feature_by_normalized_boxes(
                overview_f8,
                tile_boxes_normalized,
                output_size=native_feature.shape[-2:],
            )
            overview_context = self.context_projection(overview_context)
        else:
            overview_context = torch.zeros_like(native_feature)
        fused = self.cross_scale_fusion(torch.cat([native_feature, overview_context], dim=1))
        native_predictions = self.native_head(fused)
        native_predictions = {
            name: tensor.reshape(batch, tile_count, *tensor.shape[1:])
            for name, tensor in native_predictions.items()
        }
        return {"overview": overview_predictions, "native": native_predictions}
