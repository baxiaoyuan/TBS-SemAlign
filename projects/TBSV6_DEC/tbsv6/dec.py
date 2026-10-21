from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

from tbsv6.constants import DIAGNOSES, MORPHOLOGY_EVIDENCE


CLASS_EVIDENCE_SUPPORT: dict[str, tuple[str, ...]] = {
    "NILM": (),
    "LSIL": (
        "nuclear_enlargement",
        "hyperchromasia",
        "perinuclear_halo",
        "binucleation_multinucleation",
    ),
    "HSIL": (
        "high_nc_ratio",
        "hyperchromasia",
        "irregular_nuclear_membrane",
        "coarse_chromatin",
        "cell_crowding",
    ),
    "SCC": (
        "nuclear_enlargement",
        "high_nc_ratio",
        "hyperchromasia",
        "irregular_nuclear_membrane",
        "coarse_chromatin",
        "cell_crowding",
    ),
}

CLASS_EVIDENCE_ABSENCE: dict[str, tuple[str, ...]] = {
    "NILM": (
        "high_nc_ratio",
        "hyperchromasia",
        "irregular_nuclear_membrane",
        "coarse_chromatin",
    ),
    "LSIL": (),
    "HSIL": (),
    "SCC": (),
}


def evidence_prior_matrices(
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return class-by-evidence support and expected-absence masks.

    The masks mirror ``configs/evidence_ontology.yaml`` and deliberately contain
    no labels inferred from the held-out test split.
    """
    support = torch.zeros(
        len(DIAGNOSES), len(MORPHOLOGY_EVIDENCE), device=device, dtype=dtype
    )
    absence = torch.zeros_like(support)
    for class_index, diagnosis in enumerate(DIAGNOSES):
        for name in CLASS_EVIDENCE_SUPPORT[diagnosis]:
            support[class_index, MORPHOLOGY_EVIDENCE.index(name)] = 1.0
        for name in CLASS_EVIDENCE_ABSENCE[diagnosis]:
            absence[class_index, MORPHOLOGY_EVIDENCE.index(name)] = 1.0
    return support, absence


def _masked_topk_mean(
    values: torch.Tensor,
    roi_mask: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Average the strongest valid ROIs without counting padded entries."""
    count = min(max(1, int(topk)), values.shape[1])
    masked = values.masked_fill(~roi_mask[..., None].bool(), 0.0)
    strongest = masked.topk(count, dim=1).values.sum(dim=1)
    denominator = roi_mask.sum(dim=1).clamp(min=1, max=count).to(values.dtype)
    return strongest / denominator[..., None]


def diagnosis_evidence_components(
    diagnosis_roi_logits: torch.Tensor,
    evidence_logits: torch.Tensor,
    confounder_logits: torch.Tensor,
    clinical_quality_logits: torch.Tensor,
    roi_mask: torch.Tensor,
    *,
    topk: int = 4,
    support_weight: float = 0.55,
    sufficiency_weight: float = 0.35,
    contradiction_weight: float = 0.10,
) -> dict[str, torch.Tensor]:
    """Compute differentiable class-conditioned DEC compatibility.

    ``support`` asks whether reliable ROIs vote for a class. ``sufficiency`` asks
    whether the ontology-defined morphology for that class is present (or, for
    NILM, whether high-risk morphology is absent). ``contradiction`` combines
    competing-class ROI support with predicted confounding burden. The resulting
    compatibility is defined for all four classes and can therefore be trained
    with a target-vs-best-alternative margin.
    """
    if diagnosis_roi_logits.ndim != 3:
        raise ValueError("diagnosis_roi_logits must have shape [B, N, C]")
    if evidence_logits.shape[:2] != diagnosis_roi_logits.shape[:2]:
        raise ValueError("evidence logits and diagnosis ROI logits must share [B, N]")
    if confounder_logits.shape[:2] != diagnosis_roi_logits.shape[:2]:
        raise ValueError("confounder logits and diagnosis ROI logits must share [B, N]")

    mask = roi_mask.bool()
    diagnosis_probability = torch.softmax(diagnosis_roi_logits.float(), dim=-1)
    evidence_probability = torch.sigmoid(evidence_logits.float())
    confounder_probability = torch.sigmoid(confounder_logits.float()).amax(dim=-1)
    quality_probability = torch.sigmoid(clinical_quality_logits.float())

    # A bounded floor keeps gradients alive before the quality/confounder heads
    # are calibrated while still down-weighting visibly unreliable ROIs.
    reliability = (0.5 + 0.5 * quality_probability) * (1.0 - 0.5 * confounder_probability)
    reliability = reliability * mask.to(reliability.dtype)

    support = _masked_topk_mean(
        diagnosis_probability * reliability[..., None], mask, topk
    )

    evidence_strength = (
        evidence_probability * reliability[..., None]
    ).masked_fill(~mask[..., None], 0.0).amax(dim=1)
    support_prior, absence_prior = evidence_prior_matrices(
        device=evidence_strength.device, dtype=evidence_strength.dtype
    )
    support_count = support_prior.sum(dim=1).clamp_min(1.0)
    positive_sufficiency = (
        evidence_strength[:, None, :] * support_prior[None, :, :]
    ).sum(dim=-1) / support_count[None, :]
    absence_count = absence_prior.sum(dim=1).clamp_min(1.0)
    absence_sufficiency = (
        (1.0 - evidence_strength[:, None, :]) * absence_prior[None, :, :]
    ).sum(dim=-1) / absence_count[None, :]
    has_support = support_prior.sum(dim=1) > 0
    sufficiency = torch.where(
        has_support[None, :], positive_sufficiency, absence_sufficiency
    )

    class_count = support.shape[-1]
    diagonal_mask = torch.eye(class_count, dtype=torch.bool, device=support.device)
    alternative_support = support[:, None, :].masked_fill(
        diagonal_mask[None, :, :], -1.0
    ).amax(dim=-1)
    confounder_burden = _masked_topk_mean(
        confounder_probability[..., None], mask, topk
    )
    contradiction = 0.5 * alternative_support + 0.5 * confounder_burden

    compatibility = (
        float(support_weight) * support
        + float(sufficiency_weight) * sufficiency
        - float(contradiction_weight) * contradiction
    )
    return {
        "support": support,
        "sufficiency": sufficiency,
        "contradiction": contradiction,
        "compatibility": compatibility,
        "evidence_strength": evidence_strength,
        "confounder_burden": confounder_burden.squeeze(-1),
        "reliability": reliability,
    }


def diagnosis_evidence_margin_loss(
    prediction: dict[str, torch.Tensor],
    diagnosis_target: torch.Tensor,
    roi_mask: torch.Tensor,
    config: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Target-vs-alternative DEC margin loss and its auditable components."""
    options = config or {}
    components = diagnosis_evidence_components(
        prediction["diagnosis_roi_logits"],
        prediction["evidence_logits"],
        prediction["confounder_logits"],
        prediction["clinical_quality_logits"],
        roi_mask,
        topk=int(options.get("topk", 4)),
        support_weight=float(options.get("support_weight", 0.55)),
        sufficiency_weight=float(options.get("sufficiency_weight", 0.35)),
        contradiction_weight=float(options.get("contradiction_weight", 0.10)),
    )
    compatibility = components["compatibility"]
    target = diagnosis_target.long()
    target_score = compatibility.gather(1, target[:, None]).squeeze(1)
    target_mask = F.one_hot(target, num_classes=compatibility.shape[1]).bool()
    alternative_score = compatibility.masked_fill(target_mask, -1e4).amax(dim=1)
    observed_margin = target_score - alternative_score
    loss = F.relu(float(options.get("margin", 0.15)) - observed_margin).mean()
    components["target_margin"] = observed_margin
    return loss, components
