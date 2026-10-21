from __future__ import annotations

import torch


def hierarchical_diagnosis_probability(
    diagnosis_logits: torch.Tensor,
    binary_logits: torch.Tensor,
) -> torch.Tensor:
    """Compose NILM-vs-positive screening and conditional positive subtype probabilities."""
    binary = torch.softmax(binary_logits.float(), dim=-1)
    subtype = torch.softmax(diagnosis_logits.float()[..., 1:], dim=-1)
    return torch.cat(
        [binary[..., :1], binary[..., 1:2] * subtype],
        dim=-1,
    )
