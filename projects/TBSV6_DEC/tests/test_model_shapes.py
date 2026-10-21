import pytest

torch = pytest.importorskip("torch")

from tbsv6.models import CenterBoundaryCytoSeg, HiLoCytoLocator, TBSSemProto
from tbsv6.data.datasets import LocatorDataset


def test_locator_class_supervision_is_center_only() -> None:
    target = LocatorDataset._gaussian(
        (32, 32),
        points=[(12.4, 13.2), (22.0, 21.0)],
        classes=[2, None],
        sizes=[(4.0, 4.0), (3.0, 3.0)],
        quality=[1.0, 0.0],
    )
    assert int(target["instance_valid"].sum()) == 2
    assert int(target["class_valid"].sum()) == 1
    assert int(target["class"][13, 12]) == 2
    assert float(target["clinical_quality"][0, 21, 22]) == 0.0
    assert float(target["quality_valid"][0, 21, 22]) == 1.0


def test_hilo_locator_shapes() -> None:
    model = HiLoCytoLocator(feature_channels=32).eval()
    with torch.inference_mode():
        output = model(
            torch.randn(1, 3, 128, 128),
            torch.randn(1, 2, 3, 64, 64),
            torch.tensor([[[0.0, 0.0, 0.5, 0.5], [0.5, 0.5, 1.0, 1.0]]]),
        )
    assert output["overview"]["center_logits"].shape == (1, 1, 8, 8)
    assert output["native"]["center_logits"].shape == (1, 2, 1, 8, 8)


def test_hilo_locator_cross_scale_ablation_preserves_output_contract() -> None:
    model = HiLoCytoLocator(feature_channels=32, use_overview_context=False).eval()
    with torch.inference_mode():
        output = model(
            torch.randn(1, 3, 128, 128),
            torch.randn(1, 2, 3, 64, 64),
            torch.tensor([[[0.0, 0.0, 0.5, 0.5], [0.5, 0.5, 1.0, 1.0]]]),
        )
    assert output["native"]["class_logits"].shape == (1, 2, 4, 8, 8)


def test_hilo_cross_scale_ablation_preserves_output_contract() -> None:
    model = HiLoCytoLocator(feature_channels=32, use_overview_context=False).eval()
    with torch.inference_mode():
        output = model(
            torch.randn(1, 3, 128, 128),
            torch.randn(1, 2, 3, 64, 64),
            torch.tensor([[[0.0, 0.0, 0.5, 0.5], [0.5, 0.5, 1.0, 1.0]]]),
        )
    assert output["native"]["center_logits"].shape == (1, 2, 1, 8, 8)


def test_segmenter_and_semproto_shapes() -> None:
    segmenter = CenterBoundaryCytoSeg(feature_channels=32).eval()
    with torch.inference_mode():
        segmentation = segmenter(torch.randn(1, 3, 64, 64), torch.rand(1, 1, 64, 64))
    assert segmentation["nucleus_logits"].shape == (1, 1, 64, 64)
    semproto = TBSSemProto(embedding_dim=64, backbone="internal", domain_count=3).eval()
    with torch.inference_mode():
        semantic = semproto(torch.randn(1, 6, 3, 64, 64))
    assert semantic["diagnosis_logits"].shape == (1, 4)
    assert semantic["evidence_logits"].shape[1:] == (6, 8)


def test_case_prototype_fusion_preserves_state_and_changes_diagnosis() -> None:
    reference = TBSSemProto(
        embedding_dim=64,
        backbone="internal",
        domain_count=3,
        case_prototype_weight=0.0,
    ).eval()
    fused = TBSSemProto(
        embedding_dim=64,
        backbone="internal",
        domain_count=3,
        case_prototype_weight=0.1,
    ).eval()
    fused.load_state_dict(reference.state_dict(), strict=True)
    rois = torch.randn(1, 6, 3, 64, 64)
    with torch.inference_mode():
        reference_logits = reference(rois)["diagnosis_logits"]
        fused_logits = fused(rois)["diagnosis_logits"]
    assert set(reference.state_dict()) == set(fused.state_dict())
    assert not torch.allclose(reference_logits, fused_logits)


def test_grade_specialists_are_opt_in() -> None:
    reference = TBSSemProto(embedding_dim=64, backbone="internal", domain_count=3).eval()
    specialist = TBSSemProto(
        embedding_dim=64,
        backbone="internal",
        domain_count=3,
        use_grade_specialists=True,
    ).eval()
    specialist.load_state_dict(reference.state_dict(), strict=False)
    with torch.inference_mode():
        output = specialist(torch.randn(1, 6, 3, 64, 64))
    assert output["high_grade_logits"].shape == (1, 2)
    assert output["scc_logits"].shape == (1, 2)
    assert "high_grade.weight" not in reference.state_dict()


def test_explainability_ablation_switches_preserve_checkpoint_shapes() -> None:
    segmenter = CenterBoundaryCytoSeg(feature_channels=32, use_center_prior=False).eval()
    semproto = TBSSemProto(
        embedding_dim=64,
        backbone="internal",
        domain_count=3,
        use_clinical_quality_gate=False,
        use_confounder_gate=False,
        use_diagnosis_prototypes=False,
        use_topk_case_evidence=False,
    ).eval()
    with torch.inference_mode():
        segmentation = segmenter(torch.randn(1, 3, 64, 64), torch.rand(1, 1, 64, 64))
        semantic = semproto(torch.randn(1, 6, 3, 64, 64))
    assert segmentation["cell_logits"].shape == (1, 1, 64, 64)
    assert semantic["diagnosis_logits"].shape == (1, 4)
    assert semantic["confounder_logits"].shape[1:] == (6, 10)


def test_explainability_ablation_switches_preserve_checkpoint_shapes() -> None:
    segmenter = CenterBoundaryCytoSeg(feature_channels=32, use_center_prior=False).eval()
    semproto = TBSSemProto(
        embedding_dim=64,
        backbone="internal",
        domain_count=3,
        use_clinical_quality_gate=False,
        use_confounder_gate=False,
        use_diagnosis_prototypes=False,
        use_topk_case_evidence=False,
    ).eval()
    with torch.inference_mode():
        segmentation = segmenter(
            torch.randn(1, 3, 64, 64), torch.rand(1, 1, 64, 64)
        )
        semantic = semproto(torch.randn(1, 6, 3, 64, 64))
    assert segmentation["cell_logits"].shape == (1, 1, 64, 64)
    assert semantic["diagnosis_logits"].shape == (1, 4)
    reference = TBSSemProto(embedding_dim=64, backbone="internal", domain_count=3)
    assert set(reference.state_dict()) == set(semproto.state_dict())
