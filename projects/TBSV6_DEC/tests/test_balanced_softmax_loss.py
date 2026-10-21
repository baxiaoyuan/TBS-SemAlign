from __future__ import annotations

import pytest
import torch

from tbsv6.training.losses import balanced_softmax_cross_entropy


def test_balanced_softmax_is_finite_and_backpropagates() -> None:
    logits = torch.tensor([[1.0, 0.0, -1.0], [0.0, 1.0, -1.0]], requires_grad=True)
    target = torch.tensor([0, 1])
    loss = balanced_softmax_cross_entropy(
        logits,
        target,
        class_counts=[100.0, 20.0, 5.0],
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_balanced_softmax_rejects_invalid_counts() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        balanced_softmax_cross_entropy(
            torch.zeros(1, 3),
            torch.tensor([0]),
            class_counts=[1.0, 0.0, 1.0],
        )
