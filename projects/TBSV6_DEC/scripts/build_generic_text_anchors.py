#!/usr/bin/env python3
"""Build a hash-bound fixed text-anchor bank from official OpenAI CLIP weights.

This script does not download silently. Supply the locally downloaded official
ViT-B/32 checkpoint, whose SHA-256 is verified before model loading.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from tbsv6.constants import CELL_PHENOTYPES, CONFOUNDERS, DIAGNOSES, MORPHOLOGY_EVIDENCE


OFFICIAL_OPENAI_CLIP_VIT_B32_SHA256 = (
    "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
)
EXPECTED_LABELS = {
    "diagnosis": DIAGNOSES,
    "phenotype": CELL_PHENOTYPES,
    "evidence": MORPHOLOGY_EVIDENCE,
    "confounder": CONFOUNDERS,
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_prompt_registry(payload: dict[str, Any]) -> list[tuple[str, str, list[str]]]:
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported prompt registry schema")
    templates = payload.get("templates")
    if not isinstance(templates, list) or not templates:
        raise ValueError("Prompt registry needs at least one template")
    if any(str(template).count("{description}") != 1 for template in templates):
        raise ValueError("Each prompt template must contain {description} exactly once")
    registry_labels = payload.get("labels")
    if not isinstance(registry_labels, dict):
        raise ValueError("Prompt registry must contain labels")
    rows: list[tuple[str, str, list[str]]] = []
    for task, expected in EXPECTED_LABELS.items():
        descriptions = registry_labels.get(task)
        if not isinstance(descriptions, dict) or tuple(descriptions) != tuple(expected):
            raise ValueError(f"Prompt label order mismatch for {task}")
        for label in expected:
            description = str(descriptions[label]).strip()
            if not description:
                raise ValueError(f"Empty prompt description for {task}.{label}")
            rows.append(
                (
                    task,
                    label,
                    [str(template).format(description=description) for template in templates],
                )
            )
    return rows


def gram_preserving_coordinates(features: np.ndarray, output_dim: int) -> np.ndarray:
    """Represent a finite anchor set in output_dim while preserving its Gram matrix."""
    if features.ndim != 2 or features.shape[0] < 2:
        raise ValueError("features must be a two-dimensional anchor matrix")
    if output_dim < features.shape[0]:
        raise ValueError("output_dim must be at least the number of registered anchors")
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if np.any(norms <= 0) or not np.isfinite(features).all():
        raise ValueError("Source text embeddings must be finite and nonzero")
    normalized = features / norms
    gram = normalized @ normalized.T
    eigenvalues, eigenvectors = np.linalg.eigh((gram + gram.T) / 2.0)
    keep = eigenvalues > 1e-10
    coordinates = eigenvectors[:, keep] * np.sqrt(eigenvalues[keep])[None, :]
    result = np.zeros((features.shape[0], output_dim), dtype=np.float32)
    result[:, : coordinates.shape[1]] = coordinates.astype(np.float32)
    result /= np.linalg.norm(result, axis=1, keepdims=True)
    return result


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        handle.write("\n")
        temporary = handle.name
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", default="configs/generic_semantic_prompts_openai_clip_v1.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--embedding-dim", type=int, default=384)
    args = parser.parse_args()

    registry_path = Path(args.registry).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    output_path = Path(args.output).resolve()
    if file_sha256(checkpoint_path) != OFFICIAL_OPENAI_CLIP_VIT_B32_SHA256:
        raise RuntimeError("Checkpoint is not the official OpenAI CLIP ViT-B/32 weight")
    with registry_path.open("r", encoding="utf-8") as handle:
        registry = yaml.safe_load(handle)
    rows = validate_prompt_registry(registry)

    try:
        import clip
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Install the official openai/CLIP package and its declared dependencies"
        ) from exc
    model, _ = clip.load(str(checkpoint_path), device="cpu", jit=False)
    model.eval()
    averaged: list[np.ndarray] = []
    with torch.inference_mode():
        for _, _, prompts in rows:
            tokenized = clip.tokenize(prompts)
            encoded = model.encode_text(tokenized).float()
            encoded = encoded / encoded.norm(dim=-1, keepdim=True)
            value = encoded.mean(dim=0)
            value = value / value.norm()
            averaged.append(value.cpu().numpy())
    coordinates = gram_preserving_coordinates(np.stack(averaged), int(args.embedding_dim))

    anchors: dict[str, list[list[float]]] = {task: [] for task in EXPECTED_LABELS}
    labels: dict[str, list[str]] = {task: list(names) for task, names in EXPECTED_LABELS.items()}
    for coordinate, (task, _, _) in zip(coordinates, rows, strict=True):
        anchors[task].append([float(value) for value in coordinate])
    payload = {
        "schema_version": 1,
        "kind": "openai_clip_text_geometry_anchors",
        "source_model": "OpenAI CLIP ViT-B/32 text encoder",
        "source_checkpoint_sha256": OFFICIAL_OPENAI_CLIP_VIT_B32_SHA256,
        "prompt_registry": str(registry_path),
        "prompt_registry_sha256": file_sha256(registry_path),
        "builder_sha256": file_sha256(Path(__file__).resolve()),
        "geometry_transform": "joint_anchor_gram_factorization_eigh_then_zero_pad",
        "embedding_dim": int(args.embedding_dim),
        "labels": labels,
        "prompts": {f"{task}.{label}": prompts for task, label, prompts in rows},
        "anchors": anchors,
    }
    _atomic_json(output_path, payload)
    digest = file_sha256(output_path)
    output_path.with_suffix(output_path.suffix + ".sha256").write_text(
        f"{digest}  {output_path.name}\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(output_path), "sha256": digest}, indent=2))


if __name__ == "__main__":
    main()

