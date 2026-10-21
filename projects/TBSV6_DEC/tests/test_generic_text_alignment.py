from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from tbsv6.constants import CELL_PHENOTYPES, CONFOUNDERS, DIAGNOSES, MORPHOLOGY_EVIDENCE
from tbsv6.models import TBSSemProto
from scripts.build_generic_text_anchors import gram_preserving_coordinates


def _write_anchor_artifact(path: Path, embedding_dim: int = 64) -> str:
    labels = {
        "diagnosis": list(DIAGNOSES),
        "phenotype": list(CELL_PHENOTYPES),
        "evidence": list(MORPHOLOGY_EVIDENCE),
        "confounder": list(CONFOUNDERS),
    }
    anchors = {}
    offset = 0
    for task, names in labels.items():
        values = []
        for _ in names:
            row = [0.0] * embedding_dim
            row[offset % embedding_dim] = 1.0
            offset += 1
            values.append(row)
        anchors[task] = values
    payload = {
        "schema_version": 1,
        "kind": "openai_clip_text_geometry_anchors",
        "source_model": "OpenAI CLIP ViT-B/32 text encoder",
        "source_checkpoint_sha256": (
            "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
        ),
        "prompt_registry_sha256": "a" * 64,
        "geometry_transform": "joint_anchor_gram_factorization_eigh_then_zero_pad",
        "embedding_dim": embedding_dim,
        "labels": labels,
        "anchors": anchors,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_fixed_text_mode_is_hash_bound_and_preserves_output_contract(tmp_path: Path) -> None:
    artifact = tmp_path / "anchors.json"
    digest = _write_anchor_artifact(artifact)
    model = TBSSemProto(
        embedding_dim=64,
        backbone="internal",
        domain_count=3,
        semantic_head_mode="fixed_text",
        text_anchor_path=str(artifact),
        text_anchor_sha256=digest,
    ).eval()
    keys = set(model.state_dict())
    assert "diagnosis_prototypes.anchors" in keys
    assert "phenotype_prototypes.anchors" in keys
    assert "phenotype_prototypes.prototypes" not in keys
    assert model.phenotype_prototypes.anchors.requires_grad is False
    with torch.inference_mode():
        output = model(torch.randn(2, 5, 3, 64, 64))
    assert output["phenotype_logits"].shape == (2, 5, 12)
    assert output["evidence_logits"].shape == (2, 5, 8)
    assert output["confounder_logits"].shape == (2, 5, 10)


def test_fixed_text_mode_rejects_placeholder_or_wrong_hash(tmp_path: Path) -> None:
    artifact = tmp_path / "anchors.json"
    _write_anchor_artifact(artifact)
    for digest in ("REPLACE_AFTER_BUILD", "0" * 64):
        with pytest.raises((ValueError, RuntimeError), match="SHA-256|sha256"):
            TBSSemProto(
                embedding_dim=64,
                backbone="internal",
                domain_count=3,
                semantic_head_mode="fixed_text",
                text_anchor_path=str(artifact),
                text_anchor_sha256=digest,
            )


def test_fixed_text_mode_requires_artifact_identity() -> None:
    with pytest.raises(ValueError, match="text_anchor_path"):
        TBSSemProto(
            embedding_dim=64,
            backbone="internal",
            domain_count=3,
            semantic_head_mode="fixed_text",
        )


def test_gram_coordinates_preserve_registered_anchor_geometry() -> None:
    source = np.random.default_rng(260908).normal(size=(34, 512))
    source /= np.linalg.norm(source, axis=1, keepdims=True)
    projected = gram_preserving_coordinates(source, 384)
    np.testing.assert_allclose(projected @ projected.T, source @ source.T, atol=2e-5)
