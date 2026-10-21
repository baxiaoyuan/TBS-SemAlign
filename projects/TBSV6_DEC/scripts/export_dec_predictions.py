#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import torch
from torch.utils.data import DataLoader

from tbsv6.config import load_yaml
from tbsv6.data.datasets import ROIBagDataset
from tbsv6.dec import diagnosis_evidence_components
from tbsv6.evaluation.run import _numpy_float, _semproto_model
from tbsv6.io import atomic_write_jsonl, file_digest
from tbsv6.models import hierarchical_diagnosis_probability
from tbsv6.training.engine import nested_to_device
from tbsv6.training.runtime import autocast_context, resolve_device


def _ranked_roi_metadata(dataset: ROIBagDataset, record_id: str) -> list[dict[str, Any]]:
    rows = dict(dataset.groups)[record_id]
    ranked = sorted(
        rows,
        key=lambda row: (
            float(row.get("locator_score", 0.0))
            * float(row.get("clinical_quality", 0.0))
            * (1.0 - float(row.get("confounder_probability", 0.0))),
            str(row.get("roi_id")),
        ),
        reverse=True,
    )[: dataset.roi_count]
    fields = (
        "roi_id",
        "crop_path",
        "image_path",
        "source_image_path",
        "box_xyxy",
        "source_box_xyxy",
        "center_xy",
        "source_center_xy",
        "locator_score",
        "clinical_quality",
        "confounder_probability",
        "evidence_source",
    )
    return [{key: row[key] for key in fields if key in row} for row in ranked]


def _tta_views(rois: torch.Tensor, count: int) -> list[torch.Tensor]:
    if count not in {1, 4, 8}:
        raise ValueError("tta must be one of 1, 4, or 8")
    rotations = [torch.rot90(rois, k, dims=(-2, -1)) for k in range(4)]
    if count == 1:
        return rotations[:1]
    if count == 4:
        return rotations
    flipped = torch.flip(rois, dims=(-1,))
    return rotations + [torch.rot90(flipped, k, dims=(-2, -1)) for k in range(4)]


def export_predictions(
    config: dict[str, Any],
    checkpoint: str | Path,
    split: str,
    output: str | Path,
    tta: int = 1,
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint).resolve()
    checkpoint_sha256 = file_digest(checkpoint_path)
    device = resolve_device(str(config["runtime"].get("accelerator", "cuda")))
    precision = str(config["runtime"].get("precision", "bf16"))
    stage = config["semalign"]
    dataset = ROIBagDataset(
        config["data"]["roi_manifest"],
        split,
        int(stage["roi_per_field"]),
        weak_evidence_weight=float(stage["weak_evidence_weight"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(stage["batch_size"]),
        num_workers=int(config["runtime"].get("workers", 4)),
        pin_memory=True,
    )
    model = _semproto_model(config, checkpoint_path, device)
    model.eval()
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for batch in loader:
            batch = nested_to_device(batch, device)
            values: dict[str, list[torch.Tensor]] = {}
            for rois in _tta_views(batch["rois"], int(tta)):
                with autocast_context(device, precision):
                    prediction = model(rois, batch["target"]["roi_mask"])
                    dec = diagnosis_evidence_components(
                        prediction["diagnosis_roi_logits"],
                        prediction["evidence_logits"],
                        prediction["confounder_logits"],
                        prediction["clinical_quality_logits"],
                        batch["target"]["roi_mask"],
                        topk=int(stage.get("dec", {}).get("topk", 4)),
                        support_weight=float(
                            stage.get("dec", {}).get("support_weight", 0.55)
                        ),
                        sufficiency_weight=float(
                            stage.get("dec", {}).get("sufficiency_weight", 0.35)
                        ),
                        contradiction_weight=float(
                            stage.get("dec", {}).get("contradiction_weight", 0.10)
                        ),
                    )
                current = {
                    "diagnosis_logits": prediction["diagnosis_logits"].float(),
                    "diagnosis_probability": hierarchical_diagnosis_probability(
                        prediction["diagnosis_logits"],
                        prediction["binary_logits"],
                        float(stage.get("diagnosis_screening_fusion_weight", 0.0)),
                        high_grade_logits=prediction.get("high_grade_logits"),
                        scc_logits=prediction.get("scc_logits"),
                        high_grade_fusion_weight=float(
                            stage.get("specialist_fusion", {}).get("high_grade", 0.0)
                        ),
                        scc_fusion_weight=float(
                            stage.get("specialist_fusion", {}).get("scc", 0.0)
                        ),
                    ),
                    "binary_probability": torch.softmax(
                        prediction["binary_logits"].float(), dim=-1
                    ),
                    "ordinal_severity": torch.sigmoid(
                        prediction["ordinal_severity"].float()
                    ),
                    "attention": prediction["attention"].float(),
                    "roi_diagnosis_probability": torch.softmax(
                        prediction["diagnosis_roi_logits"].float(), dim=-1
                    ),
                    "evidence_probability": torch.sigmoid(
                        prediction["evidence_logits"].float()
                    ),
                    "confounder_probability": torch.sigmoid(
                        prediction["confounder_logits"].float()
                    ),
                    "clinical_quality_probability": torch.sigmoid(
                        prediction["clinical_quality_logits"].float()
                    ),
                    "dec_support": dec["support"],
                    "dec_sufficiency": dec["sufficiency"],
                    "dec_contradiction": dec["contradiction"],
                    "dec_compatibility": dec["compatibility"],
                    "dec_evidence_strength": dec["evidence_strength"],
                    "dec_confounder_burden": dec["confounder_burden"],
                }
                if "high_grade_logits" in prediction and "scc_logits" in prediction:
                    current["high_grade_logits"] = prediction["high_grade_logits"].float()
                    current["scc_logits"] = prediction["scc_logits"].float()
                for name, value in current.items():
                    values.setdefault(name, []).append(value)
            averaged = {
                name: torch.stack(items, dim=0).mean(dim=0)
                for name, items in values.items()
            }
            arrays = {
                "target": _numpy_float(batch["target"]["diagnosis"]).astype("int64"),
                "roi_mask": _numpy_float(batch["target"]["roi_mask"]).astype(bool),
                **{name: _numpy_float(value) for name, value in averaged.items()},
            }
            for item_index, record_id in enumerate(batch["record_id"]):
                valid_count = int(arrays["roi_mask"][item_index].sum())
                row = {
                    "record_id": str(record_id),
                    "group_id": str(batch["group_id"][item_index]),
                    "target": int(arrays["target"][item_index]),
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_sha256": checkpoint_sha256,
                    "split": split,
                    "tta_views": int(tta),
                    "valid_roi_count": valid_count,
                    "roi_metadata": _ranked_roi_metadata(dataset, str(record_id)),
                }
                for name, values in arrays.items():
                    if name in {"target", "roi_mask"}:
                        continue
                    value = values[item_index]
                    if name in {
                        "attention",
                        "roi_diagnosis_probability",
                        "evidence_probability",
                        "confounder_probability",
                        "clinical_quality_probability",
                    }:
                        value = value[:valid_count]
                    row[name] = value.tolist() if hasattr(value, "tolist") else float(value)
                rows.append(row)
    written = atomic_write_jsonl(output, rows)
    return {
        "status": "complete",
        "split": split,
        "records": written,
        "output": str(Path(output).resolve()),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "tta_views": int(tta),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export complete SemProto and DEC outputs")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--checkpoint", default="results/main/semproto/best.pt")
    parser.add_argument("--split", choices=["train", "val", "test", "review"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tta", type=int, choices=[1, 4, 8], default=1)
    args = parser.parse_args()
    result = export_predictions(
        load_yaml(args.config), args.checkpoint, args.split, args.output, tta=args.tta
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
