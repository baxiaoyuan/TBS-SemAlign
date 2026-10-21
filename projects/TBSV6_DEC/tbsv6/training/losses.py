from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from tbsv6.dec import diagnosis_evidence_margin_loss


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    dims = tuple(range(1, probability.ndim))
    intersection = torch.sum(probability * target, dim=dims)
    denominator = torch.sum(probability + target, dim=dims)
    return (1.0 - (2.0 * intersection + eps) / (denominator + eps)).mean()


def focal_binary_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    probability = torch.sigmoid(logits)
    pt = probability * target + (1.0 - probability) * (1.0 - target)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    return (alpha_t * (1.0 - pt).pow(gamma) * ce).mean()


def masked_bce_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none")
    mask = valid_mask.float().expand_as(loss)
    denominator = mask.sum().clamp_min(1.0)
    return (loss * mask).sum() / denominator


def masked_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    label_smoothing: float = 0.0,
    class_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_target = target.reshape(-1)
    flat_mask = valid_mask.reshape(-1).bool()
    if not torch.any(flat_mask):
        return logits.sum() * 0.0
    return F.cross_entropy(
        flat_logits[flat_mask],
        flat_target[flat_mask],
        label_smoothing=label_smoothing,
        weight=class_weight,
    )


def multiclass_focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    gamma: float,
    class_weight: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Cross-entropy focal loss for hard multiclass examples."""
    cross_entropy = F.cross_entropy(
        logits,
        target,
        weight=class_weight,
        label_smoothing=label_smoothing,
        reduction="none",
    )
    target_probability = torch.softmax(logits.float(), dim=-1).gather(
        1, target.unsqueeze(1)
    ).squeeze(1)
    focal = (1.0 - target_probability).pow(float(gamma)).to(cross_entropy.dtype)
    weighted = focal * cross_entropy
    if class_weight is None:
        return weighted.mean()
    normalizer = class_weight[target].sum().clamp_min(1e-12)
    return weighted.sum() / normalizer


def balanced_softmax_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    class_counts: list[float] | torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Balanced Softmax cross-entropy using fixed training-class counts."""
    counts = torch.as_tensor(class_counts, dtype=logits.dtype, device=logits.device)
    if counts.ndim != 1 or counts.numel() != logits.shape[-1]:
        raise ValueError("class_counts must contain one positive count per logit class")
    if torch.any(counts <= 0):
        raise ValueError("class_counts must be strictly positive")
    adjusted_logits = logits + counts.log()
    return F.cross_entropy(
        adjusted_logits,
        target,
        label_smoothing=label_smoothing,
    )


def ordinal_severity_loss(prediction: torch.Tensor, diagnosis_target: torch.Tensor) -> torch.Tensor:
    target = diagnosis_target.float() / 3.0
    return F.smooth_l1_loss(torch.sigmoid(prediction), target)


def diagnosis_evidence_consistency(
    diagnosis_logits: torch.Tensor,
    evidence_logits: torch.Tensor,
    roi_mask: torch.Tensor,
) -> torch.Tensor:
    """Encourage positive diagnoses to have supporting morphology and NILM to remain low-risk."""
    diagnosis_probability = torch.softmax(diagnosis_logits, dim=-1)
    positive_probability = diagnosis_probability[:, 1:].sum(dim=-1)
    evidence_probability = torch.sigmoid(evidence_logits)
    evidence_probability = evidence_probability.masked_fill(~roi_mask[..., None].bool(), 0.0)
    strongest_evidence = evidence_probability.amax(dim=(1, 2))
    return F.smooth_l1_loss(strongest_evidence, positive_probability)


class LocatorLoss(nn.Module):
    def __init__(self, class_weights: list[float] | None = None) -> None:
        super().__init__()
        self.class_weights = class_weights

    def _scale_loss(
        self,
        prediction: dict[str, torch.Tensor],
        target: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        center = focal_binary_loss(prediction["center_logits"], target["center"])
        positive = target["instance_valid"].bool()
        class_loss = masked_cross_entropy(
            prediction["class_logits"].movedim(1, -1),
            target["class"],
            target["class_valid"].squeeze(1),
            class_weight=(
                torch.tensor(
                    self.class_weights,
                    dtype=prediction["class_logits"].dtype,
                    device=prediction["class_logits"].device,
                )
                if self.class_weights is not None
                else None
            ),
        )
        mask = positive.expand_as(prediction["offset"])
        offset = F.smooth_l1_loss(
            prediction["offset"][mask], target["offset"][mask]
        ) if torch.any(mask) else prediction["offset"].sum() * 0.0
        size_mask = positive.expand_as(prediction["size"])
        size = F.smooth_l1_loss(
            prediction["size"][size_mask], target["size"][size_mask]
        ) if torch.any(size_mask) else prediction["size"].sum() * 0.0
        quality = masked_bce_with_logits(
            prediction["clinical_quality_logits"],
            target["clinical_quality"],
            target["quality_valid"],
        )
        return center + class_loss + 0.5 * offset + 0.25 * size + 0.5 * quality

    def forward(
        self,
        prediction: dict[str, dict[str, torch.Tensor]],
        target: dict[str, dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        overview_loss = self._scale_loss(prediction["overview"], target["overview"])
        native_prediction = {
            name: tensor.flatten(0, 1) for name, tensor in prediction["native"].items()
        }
        native_target = {name: tensor.flatten(0, 1) for name, tensor in target["native"].items()}
        return 0.35 * overview_loss + self._scale_loss(native_prediction, native_target)


class SegmentationLoss(nn.Module):
    def __init__(self, weights: dict[str, float]) -> None:
        super().__init__()
        self.weights = weights

    def forward(self, prediction: dict[str, torch.Tensor], target: dict[str, torch.Tensor]) -> torch.Tensor:
        dice = soft_dice_loss(prediction["nucleus_logits"], target["nucleus"])
        dice = dice + soft_dice_loss(prediction["cell_logits"], target["cell"])
        focal = focal_binary_loss(prediction["nucleus_logits"], target["nucleus"])
        focal = focal + focal_binary_loss(prediction["cell_logits"], target["cell"])
        boundary = focal_binary_loss(prediction["boundary_logits"], target["boundary"])
        distance = F.smooth_l1_loss(
            prediction["signed_distance"] * target["cell"],
            target["signed_distance"] * target["cell"],
        )
        offset = F.smooth_l1_loss(
            prediction["center_offset"] * target["cell"],
            target["center_offset"] * target["cell"],
        )
        return (
            self.weights.get("dice", 1.0) * dice
            + self.weights.get("focal", 1.0) * focal
            + self.weights.get("boundary", 1.0) * boundary
            + self.weights.get("distance", 0.5) * distance
            + self.weights.get("topology", 0.25) * offset
        )


class SemProtoLoss(nn.Module):
    def __init__(
        self,
        weights: dict[str, float],
        label_smoothing: float = 0.05,
        case_class_weights: list[float] | None = None,
        roi_class_weights: list[float] | None = None,
        dec_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.weights = weights
        self.label_smoothing = label_smoothing
        self.case_class_weights = case_class_weights
        self.roi_class_weights = roi_class_weights
        self.dec_config = dec_config or {}

    def forward(
        self,
        prediction: dict[str, torch.Tensor],
        target: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        losses: dict[str, torch.Tensor] = {}
        case_weight = (
            torch.tensor(
                self.case_class_weights,
                dtype=prediction["diagnosis_logits"].dtype,
                device=prediction["diagnosis_logits"].device,
            )
            if self.case_class_weights is not None
            else None
        )
        roi_weight = (
            torch.tensor(
                self.roi_class_weights,
                dtype=prediction["diagnosis_roi_logits"].dtype,
                device=prediction["diagnosis_roi_logits"].device,
            )
            if self.roi_class_weights is not None
            else None
        )
        focal_gamma = float(self.dec_config.get("diagnosis_focal_gamma", 0.0))
        balanced_counts = self.dec_config.get("diagnosis_balanced_softmax_counts")
        losses["diagnosis"] = (
            multiclass_focal_loss(
                prediction["diagnosis_logits"],
                target["diagnosis"],
                gamma=focal_gamma,
                class_weight=case_weight,
                label_smoothing=self.label_smoothing,
            )
            if focal_gamma > 0.0
            else balanced_softmax_cross_entropy(
                prediction["diagnosis_logits"],
                target["diagnosis"],
                class_counts=balanced_counts,
                label_smoothing=self.label_smoothing,
            )
            if balanced_counts is not None
            else F.cross_entropy(
                prediction["diagnosis_logits"],
                target["diagnosis"],
                label_smoothing=self.label_smoothing,
                weight=case_weight,
            )
        )
        losses["binary"] = F.cross_entropy(prediction["binary_logits"], target["binary"])
        if "high_grade_logits" in prediction and "scc_logits" in prediction:
            high_grade_weight = torch.as_tensor(
                self.dec_config.get("high_grade_class_weights", [1.0, 1.0]),
                dtype=prediction["high_grade_logits"].dtype,
                device=prediction["high_grade_logits"].device,
            )
            scc_weight = torch.as_tensor(
                self.dec_config.get("scc_class_weights", [1.0, 1.0]),
                dtype=prediction["scc_logits"].dtype,
                device=prediction["scc_logits"].device,
            )
            losses["high_grade"] = F.cross_entropy(
                prediction["high_grade_logits"],
                (target["diagnosis"] >= 2).long(),
                weight=high_grade_weight,
            )
            losses["scc"] = F.cross_entropy(
                prediction["scc_logits"],
                (target["diagnosis"] == 3).long(),
                weight=scc_weight,
            )
        else:
            losses["high_grade"] = prediction["diagnosis_logits"].sum() * 0.0
            losses["scc"] = prediction["diagnosis_logits"].sum() * 0.0
        positive = target["diagnosis"] > 0
        positive_logits = prediction["diagnosis_logits"][positive, 1:]
        positive_target = target["diagnosis"][positive] - 1
        positive_weight = case_weight[1:] if case_weight is not None else None
        losses["positive_subtype"] = (
            (
                multiclass_focal_loss(
                    positive_logits,
                    positive_target,
                    gamma=focal_gamma,
                    class_weight=positive_weight,
                    label_smoothing=self.label_smoothing,
                )
                if focal_gamma > 0.0
                else balanced_softmax_cross_entropy(
                    positive_logits,
                    positive_target,
                    class_counts=list(balanced_counts)[1:],
                    label_smoothing=self.label_smoothing,
                )
                if balanced_counts is not None
                else F.cross_entropy(
                    positive_logits,
                    positive_target,
                    label_smoothing=self.label_smoothing,
                    weight=positive_weight,
                )
            )
            if torch.any(positive)
            else prediction["diagnosis_logits"].sum() * 0.0
        )
        losses["roi_diagnosis"] = masked_cross_entropy(
            prediction["diagnosis_roi_logits"],
            target["roi_diagnosis"],
            target["roi_diagnosis_valid"],
            self.label_smoothing,
            roi_weight,
        )
        losses["ordinal"] = ordinal_severity_loss(
            prediction["ordinal_severity"], target["diagnosis"]
        )
        losses["phenotype"] = masked_cross_entropy(
            prediction["phenotype_logits"],
            target["phenotype"],
            target["phenotype_valid"],
            self.label_smoothing,
        )
        losses["evidence"] = masked_bce_with_logits(
            prediction["evidence_logits"], target["evidence"], target["evidence_valid"]
        )
        losses["confounder"] = masked_bce_with_logits(
            prediction["confounder_logits"], target["confounder"], target["confounder_valid"]
        )
        losses["clinical_ranker"] = masked_bce_with_logits(
            prediction["clinical_quality_logits"],
            target["clinical_quality"],
            target["clinical_quality_valid"],
        )
        losses["prototype"] = diagnosis_evidence_consistency(
            prediction["diagnosis_logits"], prediction["evidence_logits"], target["roi_mask"]
        )
        losses["dec"], dec_components = diagnosis_evidence_margin_loss(
            prediction,
            target["diagnosis"],
            target["roi_mask"],
            self.dec_config,
        )
        losses["domain_adversarial"] = F.cross_entropy(
            prediction["domain_logits"], target["domain"]
        )
        total = sum(self.weights.get(name, 0.0) * loss for name, loss in losses.items())
        detached = {name: float(loss.detach().cpu()) for name, loss in losses.items()}
        detached["dec_target_margin"] = float(
            dec_components["target_margin"].detach().mean().cpu()
        )
        detached["total"] = float(total.detach().cpu())
        return total, detached
