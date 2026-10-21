from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from tbsv6.constants import CELL_PHENOTYPES, CONFOUNDERS, DIAGNOSES, MORPHOLOGY_EVIDENCE


EXPECTED_LABELS = {
    "diagnosis": DIAGNOSES,
    "phenotype": CELL_PHENOTYPES,
    "evidence": MORPHOLOGY_EVIDENCE,
    "confounder": CONFOUNDERS,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_fixed_text_anchors(
    path: str | Path,
    *,
    expected_sha256: str,
    embedding_dim: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load a frozen text-anchor artifact after exact identity checks."""
    anchor_path = Path(path).expanduser().resolve()
    if not anchor_path.is_file():
        raise FileNotFoundError(f"Frozen text-anchor artifact not found: {anchor_path}")
    if len(expected_sha256) != 64 or expected_sha256 == "REPLACE_AFTER_BUILD":
        raise ValueError("A real 64-character text_anchor_sha256 must be frozen in config")
    observed_sha256 = _sha256(anchor_path)
    if observed_sha256 != expected_sha256:
        raise RuntimeError(
            "Frozen text-anchor SHA-256 mismatch: "
            f"expected={expected_sha256}, observed={observed_sha256}"
        )
    with anchor_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported frozen text-anchor schema")
    if payload.get("kind") != "openai_clip_text_geometry_anchors":
        raise ValueError("Artifact is not a registered OpenAI CLIP text-anchor bank")
    if int(payload.get("embedding_dim", -1)) != int(embedding_dim):
        raise ValueError("Text-anchor dimension does not match semalign.embedding_dim")
    if payload.get("source_checkpoint_sha256") != (
        "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
    ):
        raise ValueError("Artifact is not bound to the official OpenAI CLIP ViT-B/32 weight")

    raw_anchors = payload.get("anchors")
    raw_labels = payload.get("labels")
    if not isinstance(raw_anchors, dict) or not isinstance(raw_labels, dict):
        raise ValueError("Text-anchor artifact must contain labels and anchors")
    anchors: dict[str, torch.Tensor] = {}
    for task, expected_labels in EXPECTED_LABELS.items():
        if tuple(raw_labels.get(task, ())) != tuple(expected_labels):
            raise ValueError(f"Frozen text-anchor label order mismatch for {task}")
        tensor = torch.tensor(raw_anchors.get(task), dtype=torch.float32)
        expected_shape = (len(expected_labels), int(embedding_dim))
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"Frozen text-anchor shape mismatch for {task}: "
                f"{tuple(tensor.shape)} != {expected_shape}"
            )
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Frozen text anchors contain non-finite values for {task}")
        norms = tensor.norm(dim=-1)
        if not torch.allclose(norms, torch.ones_like(norms), atol=2e-5, rtol=2e-5):
            raise ValueError(f"Frozen text anchors are not unit normalized for {task}")
        anchors[task] = tensor
    metadata = {
        key: payload[key]
        for key in (
            "kind",
            "source_model",
            "source_checkpoint_sha256",
            "prompt_registry_sha256",
            "geometry_transform",
        )
    }
    metadata["artifact_sha256"] = observed_sha256
    return anchors, metadata
