from __future__ import annotations

from typing import Any

from .dual_scale_locator import HiLoCytoLocator
from .instance_segmenter import CenterBoundaryCytoSeg
from .semproto import TBSSemProto


def build_locator(stage: dict[str, Any]) -> HiLoCytoLocator:
    """Construct the configured locator, including architecture ablations."""
    return HiLoCytoLocator(
        feature_channels=int(stage["feature_channels"]),
        use_overview_context=bool(stage.get("use_overview_context", True)),
    )


def build_segmenter(stage: dict[str, Any]) -> CenterBoundaryCytoSeg:
    """Construct the configured segmenter, including architecture ablations."""
    return CenterBoundaryCytoSeg(
        feature_channels=int(stage["feature_channels"]),
        use_center_prior=bool(stage.get("use_center_prior", True)),
    )


def build_semproto(
    stage: dict[str, Any],
    domain_count: int,
    *,
    pretrained: bool | None = None,
) -> TBSSemProto:
    """Construct the configured semantic model with explicit component switches."""
    return TBSSemProto(
        embedding_dim=int(stage["embedding_dim"]),
        backbone=str(stage["backbone"]),
        pretrained=bool(stage["pretrained"] if pretrained is None else pretrained),
        domain_count=int(domain_count),
        use_clinical_quality_gate=bool(stage.get("use_clinical_quality_gate", True)),
        use_confounder_gate=bool(stage.get("use_confounder_gate", True)),
        use_diagnosis_prototypes=bool(stage.get("use_diagnosis_prototypes", True)),
        use_topk_case_evidence=bool(stage.get("use_topk_case_evidence", True)),
    )
