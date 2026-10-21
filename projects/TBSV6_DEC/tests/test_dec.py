from __future__ import annotations

import torch

from tbsv6.constants import MORPHOLOGY_EVIDENCE
from tbsv6.dec import (
    CLASS_EVIDENCE_SUPPORT,
    diagnosis_evidence_components,
    diagnosis_evidence_margin_loss,
    evidence_prior_matrices,
)


def _prediction() -> dict[str, torch.Tensor]:
    diagnosis = torch.full((1, 4, 4), -6.0)
    diagnosis[..., 1] = 6.0
    evidence = torch.full((1, 4, len(MORPHOLOGY_EVIDENCE)), -6.0)
    for name in CLASS_EVIDENCE_SUPPORT["LSIL"]:
        evidence[..., MORPHOLOGY_EVIDENCE.index(name)] = 6.0
    return {
        "diagnosis_roi_logits": diagnosis,
        "evidence_logits": evidence,
        "confounder_logits": torch.full((1, 4, 10), -6.0),
        "clinical_quality_logits": torch.full((1, 4), 6.0),
    }


def test_evidence_prior_matches_declared_ontology() -> None:
    support, absence = evidence_prior_matrices()
    assert int(support[1].sum()) == 4
    assert int(support[2].sum()) == 5
    assert int(support[3].sum()) == 6
    assert int(absence[0].sum()) == 4
    assert int(absence[1:].sum()) == 0


def test_dec_prefers_supported_lsil_over_alternatives() -> None:
    prediction = _prediction()
    components = diagnosis_evidence_components(
        prediction["diagnosis_roi_logits"],
        prediction["evidence_logits"],
        prediction["confounder_logits"],
        prediction["clinical_quality_logits"],
        torch.ones(1, 4, dtype=torch.bool),
    )
    assert components["compatibility"].shape == (1, 4)
    assert int(components["compatibility"].argmax(dim=1)) == 1
    assert float(components["sufficiency"][0, 1]) > 0.9


def test_dec_margin_loss_is_lower_for_supported_target() -> None:
    prediction = _prediction()
    mask = torch.ones(1, 4, dtype=torch.bool)
    supported, _ = diagnosis_evidence_margin_loss(
        prediction, torch.tensor([1]), mask, {"margin": 0.15}
    )
    unsupported, _ = diagnosis_evidence_margin_loss(
        prediction, torch.tensor([3]), mask, {"margin": 0.15}
    )
    assert float(supported) < float(unsupported)


def test_confounder_burden_reduces_supported_compatibility() -> None:
    prediction = _prediction()
    mask = torch.ones(1, 4, dtype=torch.bool)
    clean = diagnosis_evidence_components(
        prediction["diagnosis_roi_logits"],
        prediction["evidence_logits"],
        prediction["confounder_logits"],
        prediction["clinical_quality_logits"],
        mask,
    )
    prediction["confounder_logits"] = torch.full((1, 4, 10), 6.0)
    confounded = diagnosis_evidence_components(
        prediction["diagnosis_roi_logits"],
        prediction["evidence_logits"],
        prediction["confounder_logits"],
        prediction["clinical_quality_logits"],
        mask,
    )
    assert float(clean["compatibility"][0, 1]) > float(
        confounded["compatibility"][0, 1]
    )
