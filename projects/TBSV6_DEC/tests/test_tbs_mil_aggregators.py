import pytest

torch = pytest.importorskip("torch")

from tbsv6.models.semproto import TBSSemProto
from tbsv6.models.factory import build_semproto
from tbsv6.models.tbs_mil_aggregators import (
    SUPPORTED_TBS_CASE_AGGREGATORS,
    build_tbs_case_aggregator,
)
from tbsv6.training.engine import _mil_auxiliary_loss


def _small_model(case_aggregator: str) -> TBSSemProto:
    return TBSSemProto(
        embedding_dim=64,
        backbone="internal",
        domain_count=3,
        case_aggregator=case_aggregator,
        mil_conv_topk=2,
        mil_clam_k_sample=2,
    )


def test_legacy_default_and_explicit_clinical_gated_are_strictly_compatible() -> None:
    torch.manual_seed(101)
    legacy_default = TBSSemProto(
        embedding_dim=64, backbone="internal", domain_count=3
    ).eval()
    torch.manual_seed(101)
    explicit_default = _small_model("clinical_gated").eval()
    assert set(legacy_default.state_dict()) == set(explicit_default.state_dict())
    explicit_default.load_state_dict(legacy_default.state_dict(), strict=True)
    rois = torch.randn(2, 5, 3, 64, 64)
    mask = torch.tensor(
        [[True, True, True, False, False], [True, True, True, True, True]]
    )
    with torch.inference_mode():
        implicit_output = legacy_default(rois, mask)
        explicit_output = explicit_default(rois, mask)
    assert implicit_output.keys() == explicit_output.keys()
    for key in implicit_output:
        torch.testing.assert_close(implicit_output[key], explicit_output[key])


@pytest.mark.parametrize(
    "name", ["mean_mil", "abmil", "conv_mil", "clam_style", "dsmil_style"]
)
def test_tbs_mil_adapters_preserve_output_contract_and_padding(name: str) -> None:
    torch.manual_seed(103)
    model = _small_model(name).eval()
    rois = torch.randn(2, 6, 3, 64, 64)
    mask = torch.tensor(
        [[True, True, True, False, False, False], [True, True, True, True, True, True]]
    )
    changed = rois.clone()
    changed[0, 3:] = 1000.0
    with torch.inference_mode():
        output = model(rois, mask)
        changed_output = model(changed, mask)
    assert output["diagnosis_logits"].shape == (2, 4)
    assert output["binary_logits"].shape == (2, 2)
    assert output["attention"].shape == (2, 6)
    assert output["phenotype_logits"].shape[:2] == (2, 6)
    assert output["evidence_logits"].shape[:2] == (2, 6)
    assert output["confounder_logits"].shape[:2] == (2, 6)
    torch.testing.assert_close(
        output["attention"].sum(dim=1), torch.ones(2), atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(
        output["attention"][~mask], torch.zeros_like(output["attention"][~mask])
    )
    torch.testing.assert_close(
        output["diagnosis_logits"][0],
        changed_output["diagnosis_logits"][0],
        atol=1e-5,
        rtol=1e-5,
    )


def test_clam_style_returns_differentiable_instance_loss_when_supervised() -> None:
    torch.manual_seed(107)
    model = _small_model("clam_style")
    rois = torch.randn(2, 5, 3, 64, 64)
    mask = torch.tensor(
        [[True, True, True, False, False], [True, True, True, True, True]]
    )
    output = model(rois, mask, diagnosis_target=torch.tensor([1, 3]))
    instance_loss = output["mil_instance_loss"]
    assert instance_loss.ndim == 0
    assert torch.isfinite(instance_loss)
    (output["diagnosis_logits"].mean() + instance_loss).backward()
    assert any(
        parameter.grad is not None
        for parameter in model.aggregator.instance_classifiers.parameters()
    )


def test_dsmil_style_exposes_auxiliary_dual_stream_logits() -> None:
    torch.manual_seed(109)
    model = _small_model("dsmil_style")
    output = model(
        torch.randn(2, 5, 3, 64, 64),
        torch.tensor(
            [[True, True, True, False, False], [True, True, True, True, True]]
        ),
    )
    assert output["mil_bag_logits"].shape == (2, 4)
    assert output["mil_critical_instance_logits"].shape == (2, 4)
    assert output["mil_auxiliary_diagnosis_logits"].shape == (2, 4)
    loss = torch.nn.functional.cross_entropy(
        output["mil_bag_logits"], torch.tensor([0, 2])
    ) + torch.nn.functional.cross_entropy(
        output["mil_critical_instance_logits"], torch.tensor([0, 2])
    )
    loss.backward()
    assert model.aggregator.instance_classifier.weight.grad is not None
    assert model.aggregator.bag_classifier_weight.grad is not None


def test_misleading_full_method_names_are_rejected() -> None:
    for name in ("clam", "dsmil"):
        with pytest.raises(ValueError, match="_style"):
            _small_model(name)
        with pytest.raises(ValueError, match="_style"):
            build_tbs_case_aggregator(name, dimension=64, class_count=4)


def test_supported_aggregator_registry_includes_legacy_default() -> None:
    assert SUPPORTED_TBS_CASE_AGGREGATORS == (
        "clinical_gated",
        "mean_mil",
        "abmil",
        "conv_mil",
        "clam_style",
        "dsmil_style",
    )


def test_factory_passes_registered_aggregator_options() -> None:
    model = build_semproto(
        {
            "embedding_dim": 64,
            "backbone": "internal",
            "pretrained": False,
            "case_aggregator": "clam_style",
            "mil_clam_k_sample": 3,
            "mil_clam_subtyping": False,
        },
        domain_count=3,
    )
    assert model.case_aggregator_name == "clam_style"
    assert model.aggregator.k_sample == 3
    assert model.aggregator.subtyping is False


def test_engine_consumes_clam_style_instance_loss_with_registered_weight() -> None:
    instance_loss = torch.tensor(2.0, requires_grad=True)
    prediction = {
        "diagnosis_logits": torch.randn(2, 4, requires_grad=True),
        "mil_instance_loss": instance_loss,
    }
    weighted, raw = _mil_auxiliary_loss(
        prediction,
        torch.tensor([0, 1]),
        {
            "case_aggregator": "clam_style",
            "mil_clam_instance_loss_weight": 0.3,
        },
    )
    torch.testing.assert_close(raw, torch.tensor(2.0))
    torch.testing.assert_close(weighted, torch.tensor(0.6))
    weighted.backward()
    torch.testing.assert_close(instance_loss.grad, torch.tensor(0.3))


def test_engine_consumes_both_dsmil_style_streams() -> None:
    bag_logits = torch.randn(3, 4, requires_grad=True)
    critical_logits = torch.randn(3, 4, requires_grad=True)
    prediction = {
        "diagnosis_logits": torch.randn(3, 4, requires_grad=True),
        "mil_bag_logits": bag_logits,
        "mil_critical_instance_logits": critical_logits,
    }
    weighted, raw = _mil_auxiliary_loss(
        prediction,
        torch.tensor([0, 2, 3]),
        {
            "case_aggregator": "dsmil_style",
            "mil_dsmil_dual_stream_loss_weight": 0.3,
        },
    )
    torch.testing.assert_close(weighted, 0.3 * raw)
    weighted.backward()
    assert bag_logits.grad is not None
    assert critical_logits.grad is not None


@pytest.mark.parametrize("name", ["clam_style", "dsmil_style"])
def test_engine_rejects_untrained_style_auxiliary_branches(name: str) -> None:
    prediction = {"diagnosis_logits": torch.randn(2, 4)}
    if name == "clam_style":
        prediction["mil_instance_loss"] = torch.tensor(1.0)
        weight_name = "mil_clam_instance_loss_weight"
    else:
        prediction["mil_bag_logits"] = torch.randn(2, 4)
        prediction["mil_critical_instance_logits"] = torch.randn(2, 4)
        weight_name = "mil_dsmil_dual_stream_loss_weight"
    with pytest.raises(ValueError, match="positive registered"):
        _mil_auxiliary_loss(
            prediction,
            torch.tensor([0, 1]),
            {"case_aggregator": name, weight_name: 0.0},
        )
