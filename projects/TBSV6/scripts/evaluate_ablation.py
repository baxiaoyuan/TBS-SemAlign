#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from tbsv6.config import load_yaml
from tbsv6.constants import CELL_PHENOTYPES, CONFOUNDERS, DIAGNOSES, MORPHOLOGY_EVIDENCE
from tbsv6.data.datasets import DoctorROIDataset, ROIBagDataset, SemAlignDataset
from tbsv6.evaluation.run import (
    _numpy_float,
    _records,
    _semproto_model,
    evaluate_clinical_ranker,
    evaluate_confounders,
    evaluate_locator,
    evaluate_roi_semantics,
    evaluate_segmenter,
    evaluate_semproto,
    evidence_evaluation_status,
)
from tbsv6.io import atomic_write_json
from tbsv6.models import hierarchical_diagnosis_probability
from tbsv6.training.runtime import autocast_context, resolve_device


BENIGN_PHENOTYPE_PAIRS = {
    "inflammatory_to_positive": ("inflammatory", (1, 2, 3)),
    "atrophic_to_hsil_scc": ("atrophic", (2, 3)),
    "repair_to_lsil_hsil": ("repair", (1, 2)),
    "metaplastic_to_lsil_hsil": ("metaplastic", (1, 2)),
    "glandular_to_positive": ("glandular", (1, 2, 3)),
    "non_epithelial_to_positive": ("non_epithelial", (1, 2, 3)),
}

DIAGNOSIS_EVIDENCE_INDEX = {
    1: tuple(
        MORPHOLOGY_EVIDENCE.index(name)
        for name in (
            "nuclear_enlargement",
            "hyperchromasia",
            "perinuclear_halo",
            "binucleation_multinucleation",
        )
    ),
    2: tuple(
        MORPHOLOGY_EVIDENCE.index(name)
        for name in (
            "high_nc_ratio",
            "hyperchromasia",
            "irregular_nuclear_membrane",
            "coarse_chromatin",
            "cell_crowding",
        )
    ),
    3: tuple(
        MORPHOLOGY_EVIDENCE.index(name)
        for name in (
            "nuclear_enlargement",
            "high_nc_ratio",
            "hyperchromasia",
            "irregular_nuclear_membrane",
            "coarse_chromatin",
            "cell_crowding",
        )
    ),
}


def _rate(values: list[bool]) -> dict[str, float | int | str]:
    if not values:
        return {"status": "not_estimable", "support": 0, "false_positive_rate": float("nan")}
    return {
        "status": "available",
        "support": len(values),
        "false_positive_rate": float(np.mean(values)),
    }


def evaluate_public_benign_pairs(config: dict[str, Any], checkpoint: str | Path) -> dict[str, Any]:
    records = _records(config, "test")
    dataset_names = sorted({record.dataset for record in records})
    mapping = {name: index for index, name in enumerate(dataset_names)}
    dataset = SemAlignDataset(
        records,
        int(config["semalign"]["roi_per_field"]),
        dataset_to_index=mapping,
    )
    device = resolve_device(str(config["runtime"].get("accelerator", "cuda")))
    precision = str(config["runtime"].get("precision", "bf16"))
    model = _semproto_model(config, checkpoint, device)
    model.eval()
    pair_values: dict[str, list[bool]] = defaultdict(list)
    loader = DataLoader(
        dataset,
        batch_size=int(config["semalign"]["batch_size"]),
        num_workers=int(config["runtime"].get("workers", 4)),
        pin_memory=True,
    )
    with torch.inference_mode():
        for batch in loader:
            rois = batch["rois"].to(device, non_blocking=True)
            roi_mask = batch["target"]["roi_mask"].to(device, non_blocking=True)
            with autocast_context(device, precision):
                prediction = model(rois, roi_mask)
            probabilities = torch.softmax(
                prediction["diagnosis_roi_logits"].float(), dim=-1
            ).cpu().numpy()
            phenotype = batch["target"]["phenotype"].numpy()
            phenotype_valid = batch["target"]["phenotype_valid"].numpy().astype(bool)
            for pair_name, (phenotype_name, positive_indices) in BENIGN_PHENOTYPE_PAIRS.items():
                phenotype_index = CELL_PHENOTYPES.index(phenotype_name)
                selected = phenotype_valid & (phenotype == phenotype_index)
                if selected.any():
                    scores = probabilities[selected][:, list(positive_indices)].sum(axis=1)
                    pair_values[pair_name].extend((scores >= 0.5).tolist())
    return {name: _rate(pair_values[name]) for name in BENIGN_PHENOTYPE_PAIRS}


def evaluate_doctor_confounder_fpr(config: dict[str, Any], checkpoint: str | Path) -> dict[str, Any]:
    dataset = DoctorROIDataset(config["data"]["doctor_roi_feedback"], split="val")
    if len(dataset) == 0:
        return {name: _rate([]) for name in CONFOUNDERS}
    device = resolve_device(str(config["runtime"].get("accelerator", "cuda")))
    precision = str(config["runtime"].get("precision", "bf16"))
    model = _semproto_model(config, checkpoint, device)
    model.eval()
    values: dict[str, list[bool]] = defaultdict(list)
    loader = DataLoader(
        dataset,
        batch_size=32,
        num_workers=int(config["runtime"].get("workers", 4)),
        pin_memory=True,
    )
    with torch.inference_mode():
        for batch in loader:
            roi = batch["roi"].to(device, non_blocking=True)
            with autocast_context(device, precision):
                embedding = model.encoder(roi)
                logits = model.roi_classifier(embedding)
                if model.use_diagnosis_prototypes:
                    logits = logits + model.diagnosis_prototypes(embedding)
            probabilities = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            positive_prediction = probabilities[:, 1:].sum(axis=1) >= 0.5
            target = batch["confounder"].numpy()
            valid = batch["confounder_valid"].numpy() > 0
            for index, name in enumerate(CONFOUNDERS):
                selected = valid[:, index] & (target[:, index] >= 0.5)
                values[name].extend(positive_prediction[selected].tolist())
    return {name: _rate(values[name]) for name in CONFOUNDERS}


def evaluate_internal_semantic_consistency(
    config: dict[str, Any], checkpoint: str | Path
) -> dict[str, Any]:
    """Measure model-internal diagnosis/evidence agreement; this is not evidence accuracy."""
    records = _records(config, "test")
    dataset_names = sorted({record.dataset for record in records})
    mapping = {name: index for index, name in enumerate(dataset_names)}
    dataset = ROIBagDataset(
        config["data"]["roi_manifest"],
        "test",
        int(config["semalign"]["roi_per_field"]),
        dataset_to_index=mapping,
        weak_evidence_weight=float(config["semalign"]["weak_evidence_weight"]),
    )
    device = resolve_device(str(config["runtime"].get("accelerator", "cuda")))
    precision = str(config["runtime"].get("precision", "bf16"))
    model = _semproto_model(config, checkpoint, device)
    model.eval()
    agreements: list[bool] = []
    loader = DataLoader(
        dataset,
        batch_size=int(config["semalign"]["batch_size"]),
        num_workers=int(config["runtime"].get("workers", 4)),
        pin_memory=True,
    )
    with torch.inference_mode():
        for batch in loader:
            rois = batch["rois"].to(device, non_blocking=True)
            roi_mask = batch["target"]["roi_mask"].to(device, non_blocking=True)
            with autocast_context(device, precision):
                prediction = model(rois, roi_mask)
            case_probability = hierarchical_diagnosis_probability(
                prediction["diagnosis_logits"], prediction["binary_logits"]
            ).cpu().numpy()
            predicted = case_probability.argmax(axis=1)
            evidence = torch.sigmoid(prediction["evidence_logits"].float()).cpu().numpy()
            mask = roi_mask.cpu().numpy().astype(bool)
            for row_index, diagnosis in enumerate(predicted.tolist()):
                valid_evidence = evidence[row_index, mask[row_index]]
                if not len(valid_evidence):
                    continue
                if diagnosis == 0:
                    risk_indices = sorted({index for values in DIAGNOSIS_EVIDENCE_INDEX.values() for index in values})
                    agreements.append(float(valid_evidence[:, risk_indices].max()) < 0.5)
                else:
                    indices = DIAGNOSIS_EVIDENCE_INDEX[diagnosis]
                    agreements.append(float(valid_evidence[:, indices].max()) >= 0.5)
    return {
        "status": "model_internal_not_ground_truth",
        "support_cases": len(agreements),
        "consistency_rate": float(np.mean(agreements)) if agreements else float("nan"),
    }


def evaluate_semantic_component(config: dict[str, Any], checkpoint: str | Path) -> dict[str, Any]:
    return {
        "diagnosis": evaluate_semproto(config, checkpoint),
        "roi_semantics": evaluate_roi_semantics(config, checkpoint),
        "clinical_ranker": evaluate_clinical_ranker(config, checkpoint),
        "confounder": evaluate_confounders(config, checkpoint),
        "evidence": evidence_evaluation_status(config["data"]["roi_manifest"]),
        "semantic_consistency": evaluate_internal_semantic_consistency(config, checkpoint),
        "confusion_subsets": {
            "public_phenotypes": evaluate_public_benign_pairs(config, checkpoint),
            "doctor_typed_confounders": evaluate_doctor_confounder_fpr(config, checkpoint),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one TBSV6 ablation component")
    parser.add_argument("--component", choices=("locator", "segmenter", "semproto"), required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_yaml(args.config)
    if args.component == "locator":
        result = {"locator": evaluate_locator(config, args.checkpoint)}
    elif args.component == "segmenter":
        result = {"segmenter": evaluate_segmenter(config, args.checkpoint)}
    else:
        result = evaluate_semantic_component(config, args.checkpoint)
    atomic_write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
