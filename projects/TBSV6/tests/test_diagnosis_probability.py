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
