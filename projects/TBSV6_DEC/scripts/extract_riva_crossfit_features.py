#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from tbsv6.config import load_yaml
from tbsv6.data.datasets import ROIBagDataset
from tbsv6.data.schema import load_records
from tbsv6.evaluation.run import _semproto_model
from tbsv6.io import atomic_write_jsonl
from tbsv6.models import hierarchical_diagnosis_probability
from tbsv6.models.riva_crossfit import (
    build_case_adapter_feature,
    build_roi_adapter_feature,
)
from tbsv6.training.runtime import autocast_context, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract source-slide cross-fit features from the frozen SemProto model"
    )
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--checkpoint", default="results/main/semproto/best.pt")
    parser.add_argument(
        "--case-output", default="results/main/riva_adapter_features.jsonl"
    )
    parser.add_argument(
        "--roi-output", default="results/main/riva_roi_adapter_features.jsonl"
    )
    args = parser.parse_args()

    config = load_yaml(args.config)
    device = resolve_device(str(config["runtime"].get("accelerator", "cuda")))
    precision = str(config["runtime"].get("precision", "bf16"))
    records = load_records(config["data"]["split_manifest"])
    dataset_names = sorted(
        {record.dataset for record in records if record.split in {"train", "val"}}
    )
    dataset_to_index = {name: index for index, name in enumerate(dataset_names)}
    model = _semproto_model(config, args.checkpoint, device)
    model.eval()
    case_rows = []
    roi_rows = []
    roi_count = int(config["semalign"].get("report_candidate_count", 64))
    workers = int(config["runtime"].get("workers", 4))
    for split in ("train", "val", "review"):
        dataset = ROIBagDataset(
            config["data"]["roi_manifest"],
            split,
            roi_count,
            dataset_to_index=dataset_to_index,
            weak_evidence_weight=float(config["semalign"]["weak_evidence_weight"]),
        )
        dataset.training = False
        indices = [
            index for index, record in enumerate(dataset.records) if record.dataset == "riva"
        ]
        loader = DataLoader(
            Subset(dataset, indices),
            batch_size=int(config["semalign"]["batch_size"]),
            num_workers=workers,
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
                ).float().cpu().numpy()
                severity = torch.sigmoid(
                    prediction["ordinal_severity"].float()
                ).cpu().numpy()
                roi_probability = torch.softmax(
                    prediction["diagnosis_roi_logits"].float(), dim=-1
                ).cpu().numpy()
                evidence = torch.sigmoid(prediction["evidence_logits"].float()).cpu().numpy()
                confounder = torch.sigmoid(
                    prediction["confounder_logits"].float()
                ).cpu().numpy()
                quality = torch.sigmoid(
                    prediction["clinical_quality_logits"].float()
                ).cpu().numpy()
                mask = batch["target"]["roi_mask"].numpy()
                target = batch["target"]["diagnosis"].numpy()
                for item_index in range(len(target)):
                    valid_count = int(mask[item_index].sum())
                    case_feature = build_case_adapter_feature(
                        case_probability[item_index],
                        float(severity[item_index]),
                        roi_probability[item_index, :valid_count],
                        evidence[item_index, :valid_count],
                        confounder[item_index, :valid_count],
                        quality[item_index, :valid_count],
                    )
                    case_rows.append(
                        {
                            "split": split,
                            "record_id": batch["record_id"][item_index],
                            "group_id": batch["group_id"][item_index],
                            "target": int(target[item_index]),
                            "summary": case_feature.tolist(),
                        }
                    )
                    for roi_index in range(valid_count):
                        roi_feature = build_roi_adapter_feature(
                            roi_probability[item_index, roi_index],
                            evidence[item_index, roi_index],
                            confounder[item_index, roi_index],
                            quality[item_index, roi_index],
                        )
                        roi_rows.append(
                            {
                                "split": split,
                                "record_id": batch["record_id"][item_index],
                                "group_id": batch["group_id"][item_index],
                                "case_target": int(target[item_index]),
                                "roi_index": roi_index,
                                "feature": roi_feature.tolist(),
                            }
                        )
        print(f"split={split} riva_cases={len(indices)}", flush=True)

    case_count = atomic_write_jsonl(Path(args.case_output), case_rows)
    roi_count_written = atomic_write_jsonl(Path(args.roi_output), roi_rows)
    print(
        f"case_features={case_count} roi_features={roi_count_written}", flush=True
    )


if __name__ == "__main__":
    main()
