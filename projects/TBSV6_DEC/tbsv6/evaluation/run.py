from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from tbsv6.constants import CELL_PHENOTYPES, CONFOUNDERS, DIAGNOSES, MORPHOLOGY_EVIDENCE
from tbsv6.data.datasets import (
    DoctorROIDataset,
    LocatorDataset,
    ROIBagDataset,
    SegmentationDataset,
    SemAlignDataset,
)
from tbsv6.data.schema import load_records
from tbsv6.evaluation.metrics import (
    binary_screening_metrics,
    boundary_f1,
    classification_metrics,
    dice_iou,
)
from tbsv6.io import atomic_write_json, read_jsonl
from tbsv6.models import (
    TBSSemProto,
    build_locator,
    build_segmenter,
    build_semproto,
    hierarchical_diagnosis_probability,
)
from tbsv6.training.engine import nested_to_device
from tbsv6.training.runtime import autocast_context, resolve_device


def _numpy_float(tensor: torch.Tensor) -> np.ndarray:
    """Return a NumPy float32 array for every runtime precision.

    CUDA BF16 tensors cannot be converted to NumPy directly.  Evaluation uses
    this conversion boundary for FP32, FP16 and BF16 so metric computation is
    independent of the training/inference precision.
    """
    return tensor.detach().to(device="cpu", dtype=torch.float32).numpy()


def _checkpoint(path: str | Path, model: torch.nn.Module, device: torch.device) -> dict[str, Any]:
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload.get("model", payload), strict=True)
    return payload


def _records(config: dict[str, Any], split: str):
    return [
        record
        for record in load_records(config["data"]["split_manifest"])
        if record.split == split and record.quality_eligible is True
    ]


def _loader(dataset, batch_size: int, workers: int) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, num_workers=workers, pin_memory=True)


def evaluate_locator(
    config: dict[str, Any], checkpoint: str | Path, split: str = "test"
) -> dict[str, float | int]:
    device = resolve_device(str(config["runtime"].get("accelerator", "cuda")))
    precision = str(config["runtime"].get("precision", "bf16"))
    stage = config["locator"]
    dataset = LocatorDataset(
        _records(config, split),
        int(stage["overview_size"]),
        int(stage["native_tile_size"]),
        int(config["seed"]),
        False,
    )
    model = build_locator(stage).to(device)
    _checkpoint(checkpoint, model, device)
    model.eval()
    tp = fp = fn = class_correct = class_total = 0
    scores, labels = [], []
    recall_at_6_hits = recall_at_6_total = 0
    with torch.inference_mode():
        for batch in _loader(dataset, 1, int(config["runtime"].get("workers", 4))):
            batch = nested_to_device(batch, device)
            with autocast_context(device, precision):
                prediction = model(
                    batch["overview"], batch["native_tiles"], batch["tile_boxes_normalized"]
                )["native"]
            probability = torch.sigmoid(prediction["center_logits"][0, 0, 0]).float().cpu()
            target = batch["target"]["native"]["center"][0, 0, 0].float().cpu()
            local_max = probability == torch.nn.functional.max_pool2d(
                probability[None, None], 3, stride=1, padding=1
            )[0, 0]
            predicted_points = torch.nonzero(local_max & (probability >= 0.25), as_tuple=False)
            target_local_max = target == torch.nn.functional.max_pool2d(
                target[None, None], 3, stride=1, padding=1
            )[0, 0]
            target_points = torch.nonzero(target_local_max & (target >= 0.30), as_tuple=False)
            ranked = sorted(
                [(float(probability[y, x]), int(y), int(x)) for y, x in predicted_points.tolist()],
                reverse=True,
            )
            used: set[int] = set()
            matched_in_top6 = False
            for rank, (score, y, x) in enumerate(ranked):
                distances = [
                    ((y - int(ty)) ** 2 + (x - int(tx)) ** 2) ** 0.5
                    if index not in used
                    else 1e9
                    for index, (ty, tx) in enumerate(target_points.tolist())
                ]
                match = int(np.argmin(distances)) if distances else -1
                positive = match >= 0 and distances[match] <= 3.0
                scores.append(score)
                labels.append(int(positive))
                if positive:
                    tp += 1
                    used.add(match)
                    target_y, target_x = target_points[match].tolist()
                    class_valid = bool(
                        batch["target"]["native"]["class_valid"][
                            0, 0, 0, target_y, target_x
                        ]
                    )
                    if class_valid:
                        target_class = int(
                            batch["target"]["native"]["class"][0, 0, target_y, target_x]
                        )
                        predicted_class = int(
                            prediction["class_logits"][0, 0, :, y, x].argmax()
                        )
                        class_correct += int(target_class == predicted_class)
                        class_total += 1
                    if rank < 6:
                        matched_in_top6 = True
                else:
                    fp += 1
            fn += max(0, len(target_points) - len(used))
            if len(target_points):
                recall_at_6_total += 1
                recall_at_6_hits += int(matched_in_top6)
    return {
        "support_fields": len(dataset),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "average_precision": float(average_precision_score(labels, scores)) if len(set(labels)) == 2 else float("nan"),
        "matched_class_support": class_total,
        "matched_class_accuracy": class_correct / max(1, class_total),
        "positive_field_recall_at_6": recall_at_6_hits / max(1, recall_at_6_total),
    }


def evaluate_segmenter(
    config: dict[str, Any], checkpoint: str | Path, split: str = "test"
) -> dict[str, float | int]:
    device = resolve_device(str(config["runtime"].get("accelerator", "cuda")))
    precision = str(config["runtime"].get("precision", "bf16"))
    stage = config["segmenter"]
    dataset = SegmentationDataset(_records(config, split), int(stage["crop_size"]), False)
    model = build_segmenter(stage).to(device)
    _checkpoint(checkpoint, model, device)
    model.eval()
    values: dict[str, list[float]] = {"nucleus_dice": [], "nucleus_iou": [], "cell_dice": [], "cell_iou": [], "boundary_f1": []}
    with torch.inference_mode():
        for batch in _loader(dataset, int(stage["batch_size"]), int(config["runtime"].get("workers", 4))):
            batch = nested_to_device(batch, device)
            with autocast_context(device, precision):
                prediction = model(batch["image"], batch["center_prior"])
            nucleus = _numpy_float(torch.sigmoid(prediction["nucleus_logits"])) >= 0.5
            cell = _numpy_float(torch.sigmoid(prediction["cell_logits"])) >= 0.45
            target_nucleus = _numpy_float(batch["target"]["nucleus"]) >= 0.5
            target_cell = _numpy_float(batch["target"]["cell"]) >= 0.5
            for index in range(len(nucleus)):
                n = dice_iou(nucleus[index, 0], target_nucleus[index, 0])
                c = dice_iou(cell[index, 0], target_cell[index, 0])
                values["nucleus_dice"].append(n["dice"])
                values["nucleus_iou"].append(n["iou"])
                values["cell_dice"].append(c["dice"])
                values["cell_iou"].append(c["iou"])
                values["boundary_f1"].append(
                    boundary_f1(cell[index, 0], target_cell[index, 0])
                )
    return {"support_cells": len(dataset), **{name: float(np.mean(items)) for name, items in values.items()}}


def _semproto_model(config: dict[str, Any], checkpoint: str | Path, device: torch.device) -> TBSSemProto:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    state = payload.get("model", payload)
    model = build_semproto(
        config["semalign"],
        int(state["domain.2.weight"].shape[0]),
        pretrained=False,
    ).to(device)
    model.load_state_dict(state, strict=True)
    return model


def evaluate_semproto(
    config: dict[str, Any], checkpoint: str | Path, split: str = "test"
) -> dict[str, Any]:
    device = resolve_device(str(config["runtime"].get("accelerator", "cuda")))
    precision = str(config["runtime"].get("precision", "bf16"))
    dataset_names = sorted({record.dataset for record in _records(config, split)})
    mapping = {name: index for index, name in enumerate(dataset_names)}
    dataset = ROIBagDataset(
        config["data"]["roi_manifest"],
        split,
        int(config["semalign"]["roi_per_field"]),
        dataset_to_index=mapping,
        weak_evidence_weight=float(config["semalign"]["weak_evidence_weight"]),
    )
    model = _semproto_model(config, checkpoint, device)
    model.eval()
    truth, probabilities = [], []
    with torch.inference_mode():
        for batch in _loader(dataset, int(config["semalign"]["batch_size"]), int(config["runtime"].get("workers", 4))):
            batch = nested_to_device(batch, device)
            with autocast_context(device, precision):
                prediction = model(batch["rois"], batch["target"]["roi_mask"])
            truth.extend(_numpy_float(batch["target"]["diagnosis"]).astype(np.int64).tolist())
            probabilities.extend(
                _numpy_float(
                    hierarchical_diagnosis_probability(
                        prediction["diagnosis_logits"],
                        prediction["binary_logits"],
                        float(
                            config["semalign"].get(
                                "diagnosis_screening_fusion_weight", 0.0
                            )
                        ),
                        high_grade_logits=prediction.get("high_grade_logits"),
                        scc_logits=prediction.get("scc_logits"),
                        high_grade_fusion_weight=float(
                            config["semalign"]
                            .get("specialist_fusion", {})
                            .get("high_grade", 0.0)
                        ),
                        scc_fusion_weight=float(
                            config["semalign"]
                            .get("specialist_fusion", {})
                            .get("scc", 0.0)
                        ),
                    )
                ).tolist()
            )
    y_true, probability = np.asarray(truth), np.asarray(probabilities)
    metrics = classification_metrics(y_true, probability)
    metrics.update(binary_screening_metrics(y_true, probability))
    metrics["support_cases"] = len(dataset)
    return metrics


def evaluate_clinical_ranker(config: dict[str, Any], checkpoint: str | Path) -> dict[str, Any]:
    dataset = DoctorROIDataset(config["data"]["doctor_roi_feedback"], split="val")
    if len(dataset) == 0:
        return {"status": "unavailable", "support": 0}
    device = resolve_device(str(config["runtime"].get("accelerator", "cuda")))
    model = _semproto_model(config, checkpoint, device)
    model.eval()
    truth, scores = [], []
    with torch.inference_mode():
        for batch in _loader(dataset, 32, int(config["runtime"].get("workers", 4))):
            roi = batch["roi"].to(device)
            embedding = model.encoder(roi)
            score = torch.sigmoid(model.clinical_quality(embedding).squeeze(-1))
            truth.extend(_numpy_float(batch["target"]).astype(np.int64).tolist())
            scores.extend(_numpy_float(score).tolist())
    prediction = np.asarray(scores) >= 0.5
    return {
        "status": "held_out_by_review_case",
        "support": len(dataset),
        "accuracy": float(accuracy_score(truth, prediction)),
        "f1": float(f1_score(truth, prediction, zero_division=0)),
        "auroc": float(roc_auc_score(truth, scores)) if len(set(truth)) == 2 else float("nan"),
    }


def evaluate_roi_semantics(
    config: dict[str, Any], checkpoint: str | Path, split: str = "test"
) -> dict[str, Any]:
    records = _records(config, split)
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
    truth, probabilities = [], []
    with torch.inference_mode():
        for batch in _loader(
            dataset,
            int(config["semalign"]["batch_size"]),
            int(config["runtime"].get("workers", 4)),
        ):
            batch = nested_to_device(batch, device)
            with autocast_context(device, precision):
                prediction = model(batch["rois"], batch["target"]["roi_mask"])
            valid = batch["target"]["roi_diagnosis_valid"].bool()
            if torch.any(valid):
                truth.extend(
                    _numpy_float(batch["target"]["roi_diagnosis"][valid])
                    .astype(np.int64)
                    .tolist()
                )
                probabilities.extend(
                    _numpy_float(
                        torch.softmax(prediction["diagnosis_roi_logits"].float(), -1)[valid]
                    ).tolist()
                )
    if not truth:
        return {"status": "unavailable", "support_rois": 0}
    result = classification_metrics(np.asarray(truth), np.asarray(probabilities))
    result.update({"status": "direct_public_cell_labels", "support_rois": len(truth)})
    return result


def evaluate_confounders(config: dict[str, Any], checkpoint: str | Path) -> dict[str, Any]:
    dataset = DoctorROIDataset(config["data"]["doctor_roi_feedback"], split="val")
    if len(dataset) == 0:
        return {"status": "unavailable", "support_labels": 0}
    device = resolve_device(str(config["runtime"].get("accelerator", "cuda")))
    precision = str(config["runtime"].get("precision", "bf16"))
    model = _semproto_model(config, checkpoint, device)
    model.eval()
    truth, probability, valid = [], [], []
    with torch.inference_mode():
        for batch in _loader(dataset, 32, int(config["runtime"].get("workers", 4))):
            roi = batch["roi"].to(device, non_blocking=True)
            with autocast_context(device, precision):
                embedding = model.encoder(roi)
                score = torch.sigmoid(model.predict_confounder(embedding))
            truth.append(_numpy_float(batch["confounder"]))
            probability.append(_numpy_float(score))
            valid.append(_numpy_float(batch["confounder_valid"]) > 0)
    y_true = np.concatenate(truth)
    y_score = np.concatenate(probability)
    mask = np.concatenate(valid)
    per_type_auroc = []
    support = int(mask.sum())
    correct = int(((y_score >= 0.5) == (y_true >= 0.5))[mask].sum())
    for index in range(y_true.shape[1]):
        column_mask = mask[:, index]
        if column_mask.any() and len(np.unique(y_true[column_mask, index])) == 2:
            per_type_auroc.append(
                float(roc_auc_score(y_true[column_mask, index], y_score[column_mask, index]))
            )
    return {
        "status": "held_out_two_reader_typed_confounders",
        "support_labels": support,
        "accuracy": correct / max(1, support),
        "macro_auroc": float(np.mean(per_type_auroc)) if per_type_auroc else float("nan"),
        "evaluated_types": len(per_type_auroc),
    }


def evidence_evaluation_status(roi_manifest: str | Path) -> dict[str, Any]:
    direct = [
        row
        for row in read_jsonl(roi_manifest)
        if row.get("split") == "test" and row.get("evidence_source") == "direct_pathologist_annotation"
    ]
    if not direct:
        return {
            "status": "awaiting_direct_pathologist_evidence_labels",
            "support": 0,
            "publication_metric_available": False,
        }
    return {"status": "direct_labels_present", "support": len(direct), "publication_metric_available": True}


def evaluate_benign_mimic_fpr(
    config: dict[str, Any], checkpoint: str | Path, split: str = "test"
) -> dict[str, Any]:
    """Measure positive false alarms on explicitly labelled benign cell phenotypes.

    This endpoint never derives a benign label from the case diagnosis.  It uses
    direct cell-phenotype labels and typed doctor confounders only.
    """
    records = _records(config, split)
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
    phenotype_scores: dict[str, list[np.ndarray]] = {name: [] for name in CELL_PHENOTYPES}
    with torch.inference_mode():
        for batch in _loader(
            dataset,
            int(config["semalign"]["batch_size"]),
            int(config["runtime"].get("workers", 4)),
        ):
            batch = nested_to_device(batch, device)
            with autocast_context(device, precision):
                prediction = model(batch["rois"], batch["target"]["roi_mask"])
            probability = _numpy_float(
                torch.softmax(prediction["diagnosis_roi_logits"].float(), dim=-1)
            )
            phenotype = _numpy_float(batch["target"]["phenotype"]).astype(np.int64)
            valid = _numpy_float(batch["target"]["phenotype_valid"]) > 0
            for phenotype_index, name in enumerate(CELL_PHENOTYPES):
                selected = valid & (phenotype == phenotype_index)
                if np.any(selected):
                    phenotype_scores[name].extend(probability[selected])

    benign_names = (
        "superficial_intermediate",
        "parabasal_basal",
        "glandular",
        "metaplastic",
        "repair",
        "atrophic",
        "inflammatory",
        "non_epithelial",
    )
    phenotype_result: dict[str, Any] = {}
    for name in benign_names:
        values = np.asarray(phenotype_scores[name], dtype=np.float64)
        if len(values) == 0:
            phenotype_result[name] = {"support": 0, "positive_fpr": None}
            continue
        predicted = np.argmax(values, axis=1)
        phenotype_result[name] = {
            "support": int(len(values)),
            "positive_fpr": float(np.mean((1.0 - values[:, 0]) >= 0.5)),
            "hsil_scc_fpr": float(np.mean(np.isin(predicted, [2, 3]))),
            "scc_fpr": float(np.mean(predicted == 3)),
        }

    doctor_dataset = DoctorROIDataset(config["data"]["doctor_roi_feedback"], split="val")
    doctor_scores: dict[str, list[np.ndarray]] = {name: [] for name in CONFOUNDERS}
    if len(doctor_dataset) > 0:
        with torch.inference_mode():
            for batch in _loader(
                doctor_dataset,
                32,
                int(config["runtime"].get("workers", 4)),
            ):
                roi = batch["roi"].to(device, non_blocking=True)
                mask = torch.ones(len(roi), 1, dtype=torch.bool, device=device)
                with autocast_context(device, precision):
                    output = model(roi[:, None], mask)
                probability = _numpy_float(
                    torch.softmax(output["diagnosis_roi_logits"][:, 0].float(), dim=-1)
                )
                truth = _numpy_float(batch["confounder"])
                valid = _numpy_float(batch["confounder_valid"]) > 0
                for index, name in enumerate(CONFOUNDERS):
                    selected = valid[:, index] & (truth[:, index] >= 0.5)
                    if np.any(selected):
                        doctor_scores[name].extend(probability[selected])
    doctor_result: dict[str, Any] = {}
    for name, rows in doctor_scores.items():
        values = np.asarray(rows, dtype=np.float64)
        if len(values) == 0:
            doctor_result[name] = {"support": 0, "positive_fpr": None}
            continue
        predicted = np.argmax(values, axis=1)
        doctor_result[name] = {
            "support": int(len(values)),
            "positive_fpr": float(np.mean((1.0 - values[:, 0]) >= 0.5)),
            "hsil_scc_fpr": float(np.mean(np.isin(predicted, [2, 3]))),
            "scc_fpr": float(np.mean(predicted == 3)),
        }
    return {
        "status": "direct_phenotype_and_typed_confounder_subsets",
        "phenotype_subsets": phenotype_result,
        "doctor_confounder_subsets": doctor_result,
    }


def evaluate_all(
    config: dict[str, Any],
    locator_checkpoint: str | Path,
    segmenter_checkpoint: str | Path,
    semproto_checkpoint: str | Path,
    output: str | Path,
) -> dict[str, Any]:
    result = {
        "locator": evaluate_locator(config, locator_checkpoint),
        "segmenter": evaluate_segmenter(config, segmenter_checkpoint),
        "diagnosis": evaluate_semproto(config, semproto_checkpoint),
        "roi_semantics": evaluate_roi_semantics(config, semproto_checkpoint),
        "clinical_ranker": evaluate_clinical_ranker(config, semproto_checkpoint),
        "confounder": evaluate_confounders(config, semproto_checkpoint),
        "benign_mimic_fpr": evaluate_benign_mimic_fpr(config, semproto_checkpoint),
        "evidence": evidence_evaluation_status(config["data"]["roi_manifest"]),
    }
    atomic_write_json(output, result)
    return result
