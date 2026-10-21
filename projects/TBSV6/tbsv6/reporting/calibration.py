from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

from tbsv6.data.datasets import DoctorROIDataset
from tbsv6.io import atomic_write_json
from tbsv6.models import TBSSemProto, build_semproto
from tbsv6.training.runtime import autocast_context, resolve_device


def _load_model(
    checkpoint: str | Path, config: dict[str, Any], device: torch.device
) -> TBSSemProto:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    state = payload.get("model", payload)
    model = build_semproto(
        config["semalign"],
        int(state["domain.2.weight"].shape[0]),
        pretrained=False,
    ).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def calibrate_report_gate(
    config: dict[str, Any],
    checkpoint: str | Path,
    output: str | Path,
) -> dict[str, Any]:
    """Calibrate the report ROI gate on held-out two-reader technical-quality consensus."""
    dataset = DoctorROIDataset(config["data"]["doctor_roi_feedback"], split="val")
    if len(dataset) == 0:
        raise RuntimeError("Report gate calibration requires held-out doctor ROI consensus")
    device = resolve_device(str(config["runtime"].get("accelerator", "cuda")))
    precision_mode = str(config["runtime"].get("precision", "bf16"))
    model = _load_model(checkpoint, config, device)
    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=int(config["runtime"].get("workers", 4)),
        pin_memory=True,
    )
    truth: list[int] = []
    quality_scores: list[float] = []
    confounder_scores: list[float] = []
    with torch.inference_mode():
        for batch in loader:
            roi = batch["roi"].to(device, non_blocking=True)
            with autocast_context(device, precision_mode):
                embedding = model.encoder(roi)
                quality = torch.sigmoid(model.clinical_quality(embedding).squeeze(-1))
                confounder = torch.sigmoid(model.confounder_prototypes(embedding)).amax(dim=-1)
            truth.extend(batch["target"].numpy().astype(np.int64).tolist())
            quality_scores.extend(quality.float().cpu().numpy().tolist())
            confounder_scores.extend(confounder.float().cpu().numpy().tolist())

    y_true = np.asarray(truth, dtype=np.int64)
    quality = np.asarray(quality_scores, dtype=np.float64)
    confounder = np.asarray(confounder_scores, dtype=np.float64)
    target_precision = float(config["roi_selection"]["calibration_target_precision"])
    minimum_accepted = int(config["roi_selection"]["calibration_minimum_accepted"])
    threshold_values = np.linspace(0.05, 0.95, 37)
    feasible: list[dict[str, float | int]] = []
    for quality_threshold in threshold_values:
        for confounder_threshold in threshold_values:
            accepted = (quality >= quality_threshold) & (confounder <= confounder_threshold)
            support = int(accepted.sum())
            if support < minimum_accepted:
                continue
            precision = float(precision_score(y_true, accepted, zero_division=0))
            recall = float(recall_score(y_true, accepted, zero_division=0))
            if precision >= target_precision:
                feasible.append(
                    {
                        "quality_threshold": float(quality_threshold),
                        "confounder_threshold": float(confounder_threshold),
                        "precision": precision,
                        "recall": recall,
                        "accepted": support,
                    }
                )
    if not feasible:
        raise RuntimeError(
            "Held-out doctor consensus cannot calibrate a report gate at the required "
            f"precision={target_precision:.2f} with accepted support>={minimum_accepted}"
        )
    selected = max(
        feasible,
        key=lambda row: (float(row["recall"]), int(row["accepted"]), float(row["precision"])),
    )
    accepted = (quality >= selected["quality_threshold"]) & (
        confounder <= selected["confounder_threshold"]
    )
    joint_score = quality * (1.0 - confounder)
    result = {
        "status": "held_out_two_reader_technical_quality_calibration",
        "gate_passed": True,
        "support": len(dataset),
        "positive_support": int(y_true.sum()),
        "negative_support": int((1 - y_true).sum()),
        "target_precision": target_precision,
        "minimum_accepted": minimum_accepted,
        "min_clinical_quality": float(selected["quality_threshold"]),
        "max_confounder_probability": float(selected["confounder_threshold"]),
        "precision": float(precision_score(y_true, accepted, zero_division=0)),
        "recall": float(recall_score(y_true, accepted, zero_division=0)),
        "f1": float(f1_score(y_true, accepted, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, accepted)),
        "joint_auroc": (
            float(roc_auc_score(y_true, joint_score))
            if len(np.unique(y_true)) == 2
            else float("nan")
        ),
        "accepted": int(accepted.sum()),
        "source": str(Path(config["data"]["doctor_roi_feedback"]).resolve()),
    }
    atomic_write_json(output, result)
    return result
