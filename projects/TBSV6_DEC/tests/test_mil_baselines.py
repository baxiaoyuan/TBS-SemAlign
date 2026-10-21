import torch

from tbsv6.models.mil_baselines import build_mil_baseline


def test_mil_baseline_shapes_and_padding_invariance() -> None:
    features = torch.randn(2, 6, 32)
    mask = torch.tensor([[True, True, True, False, False, False], [True] * 6])
    coordinates = torch.rand(2, 6, 2)
    changed = features.clone()
    changed[0, 3:] = 1000.0
    changed_coordinates = coordinates.clone()
    changed_coordinates[0, 3:] = 1000.0
    for name in (
        "mean_mil",
        "max_mil",
        "clam",
        "conv_mil",
        "abmil",
        "dsmil",
        "transformer_mil",
        "frozen_mlp",
    ):
        torch.manual_seed(7)
        model = build_mil_baseline(name, input_dim=32, hidden_dim=32, class_count=4)
        model.eval()
        with torch.inference_mode():
            output = model(features, mask, coordinates)
            changed_output = model(changed, mask, changed_coordinates)
        assert output.shape == (2, 4)
        torch.testing.assert_close(output[0], changed_output[0], atol=1e-5, rtol=1e-5)


def test_clam_instance_loss_is_finite_and_differentiable() -> None:
    torch.manual_seed(11)
    model = build_mil_baseline(
        "clam", input_dim=32, hidden_dim=32, class_count=4, clam_k_sample=2
    )
    features = torch.randn(3, 6, 32)
    mask = torch.tensor(
        [
            [True, True, True, False, False, False],
            [True, True, True, True, True, True],
            [True, False, False, False, False, False],
        ]
    )
    coordinates = torch.rand(3, 6, 2)
    target = torch.tensor([0, 2, 3])
    logits, instance_loss = model.forward_with_instance_loss(
        features, mask, coordinates, target
    )
    assert logits.shape == (3, 4)
    assert instance_loss.ndim == 0
    assert torch.isfinite(instance_loss)
    (logits.mean() + instance_loss).backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_clam_single_instance_bag_has_no_contradictory_pseudo_labels() -> None:
    torch.manual_seed(13)
    model = build_mil_baseline(
        "clam", input_dim=16, hidden_dim=16, class_count=4, clam_k_sample=8
    )
    features = torch.randn(1, 3, 16)
    mask = torch.tensor([[True, False, False]])
    coordinates = torch.rand(1, 3, 2)
    target = torch.tensor([1])
    logits, instance_loss = model.forward_with_instance_loss(
        features, mask, coordinates, target
    )
    assert logits.shape == (1, 4)
    torch.testing.assert_close(instance_loss, logits.sum() * 0.0)


def test_supported_mil_instance_scores_are_masked_and_normalized() -> None:
    torch.manual_seed(17)
    features = torch.randn(2, 6, 32)
    mask = torch.tensor([[True, True, True, False, False, False], [True] * 6])
    coordinates = torch.rand(2, 6, 2)
    for name in (
        "mean_mil",
        "max_mil",
        "frozen_mlp",
        "conv_mil",
        "abmil",
        "clam",
        "dsmil",
    ):
        model = build_mil_baseline(name, input_dim=32, hidden_dim=32, class_count=4)
        model.eval()
        with torch.inference_mode():
            direct = model(features, mask, coordinates)
            logits, scores = model.forward_with_instance_scores(
                features, mask, coordinates
            )
        torch.testing.assert_close(direct, logits)
        assert scores.shape == mask.shape
        assert torch.isfinite(scores).all()
        torch.testing.assert_close(scores[~mask], torch.zeros_like(scores[~mask]))
        torch.testing.assert_close(
            scores.sum(dim=1), torch.ones(mask.shape[0]), atol=1e-6, rtol=1e-6
        )
        assert isinstance(model.instance_score_kind, str)


def test_dsmil_dual_stream_loss_is_finite_and_differentiable() -> None:
    torch.manual_seed(19)
    model = build_mil_baseline(
        "dsmil", input_dim=32, hidden_dim=32, class_count=4
    )
    features = torch.randn(3, 6, 32)
    mask = torch.tensor(
        [
            [True, True, True, False, False, False],
            [True, True, True, True, True, True],
            [True, False, False, False, False, False],
        ]
    )
    coordinates = torch.rand(3, 6, 2)
    logits, bag_logits, critical_logits = model.forward_with_stream_logits(
        features, mask, coordinates
    )
    assert logits.shape == bag_logits.shape == critical_logits.shape == (3, 4)
    loss = torch.nn.functional.cross_entropy(bag_logits, torch.tensor([0, 2, 3]))
    loss = loss + torch.nn.functional.cross_entropy(
        critical_logits, torch.tensor([0, 2, 3])
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
