from __future__ import annotations

import torch

from tbsv6.models import hierarchical_diagnosis_probability


def test_hierarchical_probability_uses_binary_screening_and_positive_subtypes() -> None:
    diagnosis_logits = torch.tensor([[8.0, 0.0, 1.0, 2.0]])
    binary_logits = torch.tensor([[0.0, 2.0]])

    probability = hierarchical_diagnosis_probability(diagnosis_logits, binary_logits)

    torch.testing.assert_close(probability.sum(dim=-1), torch.ones(1))
    assert int(probability.argmax(dim=-1)) == 3
    assert float(probability[0, 0]) < 0.2


def test_screening_fusion_uses_multiclass_nilm_evidence() -> None:
    diagnosis_logits = torch.tensor([[-3.0, 3.0, 0.0, 0.0]])
    binary_logits = torch.tensor([[1.0, 0.0]])

    original = hierarchical_diagnosis_probability(diagnosis_logits, binary_logits)
    fused = hierarchical_diagnosis_probability(
        diagnosis_logits,
        binary_logits,
        screening_fusion_weight=1.0,
    )

    torch.testing.assert_close(fused.sum(dim=-1), torch.ones(1))
    assert float(fused[0, 0]) < float(original[0, 0])
    assert int(fused.argmax(dim=-1)) == 1


def test_scc_specialist_can_adjust_positive_subtype_boundary() -> None:
    diagnosis_logits = torch.tensor([[-5.0, 0.0, 2.0, 1.0]])
    binary_logits = torch.tensor([[-5.0, 5.0]])
    scc_logits = torch.tensor([[-2.0, 2.0]])

    original = hierarchical_diagnosis_probability(diagnosis_logits, binary_logits)
    fused = hierarchical_diagnosis_probability(
        diagnosis_logits,
        binary_logits,
        scc_logits=scc_logits,
        scc_fusion_weight=1.0,
    )

    assert int(original.argmax(dim=-1)) == 2
    assert int(fused.argmax(dim=-1)) == 3
