#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from tbsv6.config import load_yaml
from tbsv6.data.datasets import ROIBagDataset
from tbsv6.data.roi_linkage import (
    ROI_LINKAGE_SCHEMA_VERSION,
    build_dataset_roi_metadata,
    metadata_digest,
)
from tbsv6.io import atomic_write_json
from tbsv6.training.runtime import autocast_context, resolve_device, seed_everything


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _encoder(name: str, pretrained: bool) -> tuple[torch.nn.Module, int, str]:
    import timm

    model = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool="avg")
    return model, int(model.num_features), str(timm.__version__)


def cache_split(
    base_config: dict[str, Any],
    comparison: dict[str, Any],
    split: str,
    output: Path,
    device: torch.device,
    precision: str,
) -> dict[str, Any]:
    dataset = ROIBagDataset(
        base_config["data"]["roi_manifest"],
        split,
        int(comparison["roi_count"]),
        roi_size=int(comparison["roi_size"]),
        weak_evidence_weight=float(base_config["semalign"]["weak_evidence_weight"]),
        training=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(comparison["feature_batch_size"]),
        shuffle=False,
        num_workers=int(base_config["runtime"].get("workers", 4)),
        pin_memory=True,
        persistent_workers=int(base_config["runtime"].get("workers", 4)) > 0,
    )
    model, dimension, timm_version = _encoder(
        str(comparison["backbone"]), bool(comparison.get("pretrained", True))
    )
    model = model.to(device).eval()
    feature_batches: list[torch.Tensor] = []
    mask_batches: list[torch.Tensor] = []
    coordinate_batches: list[torch.Tensor] = []
    target_batches: list[torch.Tensor] = []
    record_ids: list[str] = []
    group_ids: list[str] = []
    datasets: list[str] = []
    roi_metadata = build_dataset_roi_metadata(
        dataset.groups,
        int(comparison["roi_count"]),
        require_crop_exists=True,
    )
    with torch.inference_mode():
        for batch in loader:
            rois = batch["rois"]
            mask = batch["target"]["roi_mask"].bool()
            batch_size, roi_count = mask.shape
            flat = rois.flatten(0, 1)
            flat_mask = mask.flatten()
            valid = flat[flat_mask].to(device, non_blocking=True)
            with autocast_context(device, precision):
                encoded = model(valid)
            features = torch.zeros(batch_size * roi_count, dimension, dtype=torch.float16)
            features[flat_mask] = encoded.detach().cpu().to(torch.float16)
            feature_batches.append(features.reshape(batch_size, roi_count, dimension))
            mask_batches.append(mask.cpu())
            coordinate_batches.append(batch["coordinates"].float().cpu())
            target_batches.append(batch["target"]["diagnosis"].long().cpu())
            record_ids.extend(str(value) for value in batch["record_id"])
            group_ids.extend(str(value) for value in batch["group_id"])
            datasets.extend(str(record.dataset) for record in dataset.records[len(datasets):len(datasets) + batch_size])
    payload = {
        "cache_schema_version": ROI_LINKAGE_SCHEMA_VERSION,
        "features": torch.cat(feature_batches),
        "mask": torch.cat(mask_batches),
        "coordinates": torch.cat(coordinate_batches),
        "targets": torch.cat(target_batches),
        "record_ids": record_ids,
        "group_ids": group_ids,
        "datasets": datasets,
        "split": split,
        "backbone": str(comparison["backbone"]),
        "pretrained": bool(comparison.get("pretrained", True)),
        "feature_dimension": dimension,
        "timm_version": timm_version,
        "deterministic_preprocessing": True,
        "roi_manifest_path": str(Path(base_config["data"]["roi_manifest"]).resolve()),
        "roi_manifest_sha256": _sha256(Path(base_config["data"]["roi_manifest"])),
        "roi_metadata": roi_metadata,
        "roi_metadata_sha256": metadata_digest(roi_metadata),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output)
    return {
        "split": split,
        "records": len(record_ids),
        "valid_rois": int(payload["mask"].sum()),
        "feature_dimension": dimension,
        "path": str(output.resolve()),
        "sha256": _sha256(output),
        "backbone": payload["backbone"],
        "pretrained": payload["pretrained"],
        "timm_version": timm_version,
        "cache_schema_version": ROI_LINKAGE_SCHEMA_VERSION,
        "roi_manifest_sha256": payload["roi_manifest_sha256"],
        "roi_metadata_sha256": payload["roi_metadata_sha256"],
        "roi_linkage_complete": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache fixed public-pretrained ROI features")
    parser.add_argument("--base-config", default="configs/train.yaml")
    parser.add_argument("--comparison-config", default="configs/mil_comparison.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    base = load_yaml(args.base_config)
    comparison = load_yaml(args.comparison_config)
    seed_everything(int(comparison["seeds"][0]), True)
    device = resolve_device(str(base["runtime"].get("accelerator", "cuda")))
    precision = str(base["runtime"].get("precision", "bf16"))
    output_dir = Path(args.output_dir)
    rows = []
    for split in args.splits:
        output = output_dir / f"{split}.pt"
        if output.exists() and not args.overwrite:
            rows.append(
                {"split": split, "path": str(output.resolve()), "sha256": _sha256(output), "status": "existing"}
            )
            continue
        rows.append(cache_split(base, comparison, split, output, device, precision))
    metadata = {
        "base_config": str(Path(args.base_config).resolve()),
        "comparison_config": str(Path(args.comparison_config).resolve()),
        "comparison": comparison,
        "caches": rows,
    }
    atomic_write_json(output_dir / "metadata.json", metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
