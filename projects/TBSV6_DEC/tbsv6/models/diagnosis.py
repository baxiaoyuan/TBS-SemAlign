from __future__ import annotations

import torch


def hierarchical_diagnosis_probability(
    diagnosis_logits: torch.Tensor,
    binary_logits: torch.Tensor,
    screening_fusion_weight: float = 0.0,
    *,
    high_grade_logits: torch.Tensor | None = None,
    scc_logits: torch.Tensor | None = None,
    high_grade_fusion_weight: float = 0.0,
    scc_fusion_weight: float = 0.0,
) -> torch.Tensor:
    """Compose screening and conditional positive-subtype probabilities.

    ``screening_fusion_weight`` optionally adds the four-class head's
    NILM-versus-positive log odds to the dedicated screening head.  A zero
    weight exactly preserves the original hierarchy.
    """
    diagnosis = diagnosis_logits.float()
    if high_grade_logits is not None and float(high_grade_fusion_weight) != 0.0:
        high_grade_log_odds = (
            high_grade_logits.float()[..., 1] - high_grade_logits.float()[..., 0]
        )
        diagnosis = diagnosis.clone()
        diagnosis[..., 2:] = diagnosis[..., 2:] + float(
            high_grade_fusion_weight
        ) * high_grade_log_odds[..., None]
    if scc_logits is not None and float(scc_fusion_weight) != 0.0:
        scc_log_odds = scc_logits.float()[..., 1] - scc_logits.float()[..., 0]
        diagnosis = diagnosis.clone()
        diagnosis[..., 3] = diagnosis[..., 3] + float(scc_fusion_weight) * scc_log_odds
    binary_values = binary_logits.float()
    binary = torch.softmax(binary_values, dim=-1)
    if float(screening_fusion_weight) != 0.0:
        binary_log_odds = binary_values[..., 1] - binary_values[..., 0]
        diagnosis_log_odds = torch.logsumexp(diagnosis[..., 1:], dim=-1) - diagnosis[..., 0]
        positive = torch.sigmoid(
            binary_log_odds + float(screening_fusion_weight) * diagnosis_log_odds
        )
        binary = torch.stack([1.0 - positive, positive], dim=-1)
    subtype = torch.softmax(diagnosis[..., 1:], dim=-1)
    return torch.cat(
        [binary[..., :1], binary[..., 1:2] * subtype],
        dim=-1,
    )
