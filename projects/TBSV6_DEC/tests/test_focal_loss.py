import torch
from torch.nn import functional as F

from tbsv6.training.losses import multiclass_focal_loss


def test_multiclass_focal_loss_is_finite_and_downweights_easy_examples() -> None:
    target = torch.tensor([0, 1])
    easy = torch.tensor([[8.0, -2.0], [-2.0, 8.0]])
    hard = torch.tensor([[0.2, -0.2], [-0.2, 0.2]])
    easy_loss = multiclass_focal_loss(easy, target, gamma=1.5)
    hard_loss = multiclass_focal_loss(hard, target, gamma=1.5)
    assert torch.isfinite(easy_loss)
    assert hard_loss > easy_loss


def test_zero_gamma_matches_cross_entropy_without_class_weights() -> None:
    logits = torch.tensor([[1.0, -0.5], [-0.2, 0.3]])
    target = torch.tensor([0, 1])
    observed = multiclass_focal_loss(logits, target, gamma=0.0)
    torch.testing.assert_close(observed, F.cross_entropy(logits, target))
