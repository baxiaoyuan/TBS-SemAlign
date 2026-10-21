#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from tbsv6.config import load_yaml
from tbsv6.constants import DIAGNOSIS_TO_INDEX
from tbsv6.data.datasets import ROIBagDataset
from tbsv6.data.roi_linkage import build_dataset_roi_metadata, metadata_digest
from tbsv6.io import atomic_write_json
from tbsv6.models.unicas import (
    UNICAS_FEATURE_DIMENSION,
    build_cache_identity,
    canonical_sha256,
    unicas_transform_fingerprint,
    validate_unicas_comparison_config,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _audit_split(
    split: str,
    cache_path: Path,
    *,
    roi_manifest: Path,
    roi_count: int,
    roi_size: int,
    weak_evidence_weight: float,
    expected_backbone: str,
    expected_pretrained: bool,
    expected_identity: dict[str, str] | None = None,
) -> dict[str, Any]:
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    dataset = ROIBagDataset(
        roi_manifest,
        split,
        roi_count,
        roi_size=roi_size,
        weak_evidence_weight=weak_evidence_weight,
        training=False,
    )
    record_ids = [record_id for record_id, _ in dataset.groups]
    group_ids = [str(rows[0]["group_id"]) for _, rows in dataset.groups]
    targets = [
        DIAGNOSIS_TO_INDEX[str(rows[0]["diagnosis"])] for _, rows in dataset.groups
    ]
    datasets = [str(rows[0]["dataset"]) for _, rows in dataset.groups]
    valid_rois = sum(min(roi_count, len(rows)) for _, rows in dataset.groups)
    checks = {
        "record_ids_match": record_ids == payload["record_ids"],
        "group_ids_match": group_ids == payload["group_ids"],
        "targets_match": targets == payload["targets"].tolist(),
        "datasets_match": datasets == payload["datasets"],
        "record_count_match": len(record_ids) == len(payload["record_ids"]),
        "valid_roi_count_match": valid_rois == int(payload["mask"].sum()),
        "roi_slot_count_match": int(payload["features"].shape[1]) == roi_count,
        "backbone_match": str(payload.get("backbone")) == expected_backbone,
        "pretrained_match": bool(payload.get("pretrained")) == expected_pretrained,
        "deterministic_preprocessing": bool(
            payload.get("deterministic_preprocessing", False)
        ),
    }
    if expected_identity is not None:
        current_manifest_sha256 = _sha256(roi_manifest)
        current_roi_metadata_sha256 = metadata_digest(
            build_dataset_roi_metadata(
                dataset.groups, roi_count, require_crop_exists=True
            )
        )
        checks.update(
            {
                "cache_identity_match": payload.get("cache_identity") == expected_identity,
                "cache_identity_sha256_match": payload.get("cache_identity_sha256")
                == canonical_sha256(expected_identity),
                "weight_sha256_match": payload.get("weight_sha256")
                == expected_identity["weight_sha256"],
                "transform_fingerprint_match": payload.get("transform_fingerprint")
                == unicas_transform_fingerprint(),
                "unicas_input_size_match": int(payload.get("input_size", -1)) == 224,
                "unicas_feature_dimension_match": int(payload.get("feature_dimension", -1))
                == UNICAS_FEATURE_DIMENSION,
                "unicas_tensor_dimension_match": int(payload["features"].shape[-1])
                == UNICAS_FEATURE_DIMENSION,
                "roi_manifest_sha256_match": payload.get("roi_manifest_sha256")
                == current_manifest_sha256,
                "roi_metadata_sha256_match": payload.get("roi_metadata_sha256")
                == current_roi_metadata_sha256,
            }
        )
    return {
        "split": split,
        "cache_path": str(cache_path.resolve()),
        "cache_sha256": _sha256(cache_path),
        "records": len(record_ids),
        "valid_rois": valid_rois,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify that cached MIL features match the current ROI manifest"
    )
    parser.add_argument("--base-config", default="configs/train.yaml")
    parser.add_argument("--comparison-config", default="configs/mil_comparison.yaml")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = parser.parse_args()
    base = load_yaml(args.base_config)
    comparison = load_yaml(args.comparison_config)
    encoder = comparison.get("feature_encoder")
    expected_identity = None
    if isinstance(encoder, dict) and encoder.get("provider") == "unicas_official":
        validate_unicas_comparison_config(comparison, require_weight_sha256=True)
        expected_identity = build_cache_identity(str(encoder["expected_weight_sha256"]))
    cache_dir = Path(args.cache_dir)
    roi_manifest = Path(base["data"]["roi_manifest"])
    rows = [
        _audit_split(
            split,
            cache_dir / f"{split}.pt",
            roi_manifest=roi_manifest,
            roi_count=int(comparison["roi_count"]),
            roi_size=int(comparison["roi_size"]),
            weak_evidence_weight=float(base["semalign"]["weak_evidence_weight"]),
            expected_backbone=str(comparison["backbone"]),
            expected_pretrained=bool(comparison.get("pretrained", True)),
            expected_identity=expected_identity,
        )
        for split in args.splits
    ]
    result = {
        "roi_manifest": str(roi_manifest.resolve()),
        "roi_manifest_sha256": _sha256(roi_manifest),
        "base_config_sha256": _sha256(Path(args.base_config)),
        "comparison_config_sha256": _sha256(Path(args.comparison_config)),
        "splits": rows,
        "all_checks_pass": all(row["all_checks_pass"] for row in rows),
    }
    atomic_write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_checks_pass"]:
        raise SystemExit("Cached features do not match the current ROI manifest")


if __name__ == "__main__":
    main()
