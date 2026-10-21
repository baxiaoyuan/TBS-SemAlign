#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) in sys.path:
    sys.path.remove(str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from tbsv6.config import load_yaml
from tbsv6.data.datasets import ROIBagDataset
from tbsv6.data.roi_linkage import (
    ROI_LINKAGE_SCHEMA_VERSION,
    build_dataset_roi_metadata,
    metadata_digest,
)
from tbsv6.io import atomic_write_json
from tbsv6.models.unicas import (
    UNICAS_FEATURE_DIMENSION,
    build_cache_identity,
    build_unicas_encoder,
    canonical_sha256,
    official_unicas_parameters,
    sha256_file,
    unicas_transform_fingerprint,
    unicas_transform_spec,
    validate_unicas_comparison_config,
)
from tbsv6.training.runtime import autocast_context, resolve_device, seed_everything


IDENTITY_FILENAME = "cache_identity.json"


def _cache_lock(
    comparison: dict[str, Any], weight_sha256: str, timm_version: str
) -> dict[str, Any]:
    identity = build_cache_identity(weight_sha256)
    return {
        "cache_identity": identity,
        "cache_identity_sha256": canonical_sha256(identity),
        "feature_dimension": UNICAS_FEATURE_DIMENSION,
        "input_size": 224,
        "timm_version": timm_version,
        "source_repository": comparison["feature_encoder"]["source_repository"],
        "source_revision": comparison["feature_encoder"]["source_revision"],
        "architecture_parameters": official_unicas_parameters(),
        "transform": unicas_transform_spec(),
        "transform_fingerprint": unicas_transform_fingerprint(),
    }


def _prepare_output_dir(output_dir: Path, expected_lock: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    identity_path = output_dir / IDENTITY_FILENAME
    if identity_path.exists():
        observed = json.loads(identity_path.read_text(encoding="utf-8"))
        if observed != expected_lock:
            raise RuntimeError(
                f"Refusing to reuse cache directory with a different identity: {output_dir}"
            )
        return
    existing = list(output_dir.iterdir())
    if existing:
        raise RuntimeError(
            f"Refusing non-empty cache directory without {IDENTITY_FILENAME}: {output_dir}"
        )
    atomic_write_json(identity_path, expected_lock)


def _validate_existing_split(
    path: Path, split: str, expected_lock: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    features = payload.get("features")
    mask = payload.get("mask")
    coordinates = payload.get("coordinates")
    targets = payload.get("targets")
    record_ids = payload.get("record_ids")
    group_ids = payload.get("group_ids")
    datasets = payload.get("datasets")
    roi_metadata = payload.get("roi_metadata")
    record_count = len(record_ids) if isinstance(record_ids, list) else -1
    checks = {
        "split": payload.get("split") == split,
        "backbone": (
            payload.get("backbone") == expected_lock["cache_identity"]["backbone"]
        ),
        "cache_identity": payload.get("cache_identity") == expected_lock["cache_identity"],
        "cache_identity_sha256": (
            payload.get("cache_identity_sha256")
            == expected_lock["cache_identity_sha256"]
        ),
        "feature_dimension": (
            int(payload.get("feature_dimension", -1)) == UNICAS_FEATURE_DIMENSION
        ),
        "feature_tensor_shape": (
            torch.is_tensor(features)
            and features.ndim == 3
            and int(features.shape[-1]) == UNICAS_FEATURE_DIMENSION
        ),
        "input_size": int(payload.get("input_size", -1)) == 224,
        "weight_sha256": (
            payload.get("weight_sha256")
            == expected_lock["cache_identity"]["weight_sha256"]
        ),
        "transform_fingerprint": (
            payload.get("transform_fingerprint")
            == expected_lock["transform_fingerprint"]
        ),
        "aligned_record_fields": (
            record_count >= 0
            and torch.is_tensor(features)
            and torch.is_tensor(mask)
            and torch.is_tensor(coordinates)
            and torch.is_tensor(targets)
            and isinstance(group_ids, list)
            and isinstance(datasets, list)
            and len(features) == record_count
            and len(mask) == record_count
            and len(coordinates) == record_count
            and len(targets) == record_count
            and len(group_ids) == record_count
            and len(datasets) == record_count
        ),
        "roi_metadata_digest": (
            isinstance(roi_metadata, list)
            and payload.get("roi_metadata_sha256") == metadata_digest(roi_metadata)
        ),
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"Existing cache split failed identity checks ({path}): {failed}")
    load_report = payload.get("encoder_load_report")
    if not isinstance(load_report, dict):
        raise RuntimeError(f"Existing UniCAS cache has no encoder load report: {path}")
    if (
        load_report.get("weight_sha256")
        != expected_lock["cache_identity"]["weight_sha256"]
        or str(load_report.get("timm_version")) != str(expected_lock["timm_version"])
        or load_report.get("architecture_parameters")
        != expected_lock["architecture_parameters"]
        or load_report.get("missing_keys") != []
        or load_report.get("unexpected_keys") != []
    ):
        raise RuntimeError(f"Existing UniCAS cache has an incompatible load report: {path}")
    return (
        {
            "split": split,
            "records": record_count,
            "valid_rois": int(mask.sum()),
            "feature_dimension": UNICAS_FEATURE_DIMENSION,
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "status": "existing_identity_verified",
            "cache_identity_sha256": expected_lock["cache_identity_sha256"],
            "roi_manifest_sha256": payload.get("roi_manifest_sha256"),
            "roi_metadata_sha256": payload.get("roi_metadata_sha256"),
        },
        load_report,
    )


def _completed_metadata(
    output_dir: Path,
    expected_lock: dict[str, Any],
    splits: list[str],
) -> dict[str, Any] | None:
    path = output_dir / "metadata.json"
    if not path.exists():
        return None
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if metadata.get("cache_identity") != expected_lock:
        raise RuntimeError("Existing metadata.json has a different UniCAS cache identity")
    rows = metadata.get("caches")
    if (
        not isinstance(rows, list)
        or len(rows) != len(splits)
        or {str(row.get("split")) for row in rows} != set(splits)
    ):
        raise RuntimeError("Existing metadata.json does not cover the requested split set")
    for row in rows:
        cache_path = output_dir / f"{row['split']}.pt"
        if not cache_path.is_file() or sha256_file(cache_path) != row.get("sha256"):
            raise RuntimeError("Existing metadata.json cache digest no longer matches disk")
    if not isinstance(metadata.get("encoder_load_report"), dict):
        raise RuntimeError("Existing metadata.json has no encoder load report")
    return metadata


def cache_split(
    base_config: dict[str, Any],
    comparison: dict[str, Any],
    split: str,
    output: Path,
    device: torch.device,
    precision: str,
    model: torch.nn.Module,
    load_report: dict[str, Any],
    cache_lock: dict[str, Any],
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
            if tuple(rois.shape[-2:]) != (224, 224):
                raise RuntimeError(f"UniCAS input must be 224x224, got {tuple(rois.shape[-2:])}")
            mask = batch["target"]["roi_mask"].bool()
            batch_size, roi_count = mask.shape
            flat = rois.flatten(0, 1)
            flat_mask = mask.flatten()
            valid = flat[flat_mask].to(device, non_blocking=True)
            if valid.shape[0] == 0:
                raise RuntimeError(f"UniCAS cache batch has no valid ROIs in split {split}")
            encoded_parts = []
            microbatch_size = int(comparison.get("encoder_microbatch_size", 4))
            for start in range(0, int(valid.shape[0]), microbatch_size):
                with autocast_context(device, precision):
                    encoded_parts.append(model(valid[start : start + microbatch_size]))
            encoded = torch.cat(encoded_parts, dim=0)
            if encoded.ndim != 2 or int(encoded.shape[-1]) != UNICAS_FEATURE_DIMENSION:
                raise RuntimeError(
                    "UniCAS output must have shape [N, 1024], "
                    f"got {tuple(encoded.shape)}"
                )
            features = torch.zeros(
                batch_size * roi_count,
                UNICAS_FEATURE_DIMENSION,
                dtype=torch.float16,
            )
            features[flat_mask] = encoded.detach().cpu().to(torch.float16)
            feature_batches.append(
                features.reshape(batch_size, roi_count, UNICAS_FEATURE_DIMENSION)
            )
            mask_batches.append(mask.cpu())
            coordinate_batches.append(batch["coordinates"].float().cpu())
            target_batches.append(batch["target"]["diagnosis"].long().cpu())
            record_ids.extend(str(value) for value in batch["record_id"])
            group_ids.extend(str(value) for value in batch["group_id"])
            datasets.extend(
                str(record.dataset)
                for record in dataset.records[len(datasets) : len(datasets) + batch_size]
            )
    if not feature_batches:
        raise RuntimeError(f"No records found for requested split {split!r}")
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
        "pretrained": True,
        "feature_dimension": UNICAS_FEATURE_DIMENSION,
        "input_size": 224,
        "deterministic_preprocessing": True,
        "transform": cache_lock["transform"],
        "transform_fingerprint": cache_lock["transform_fingerprint"],
        "weight_sha256": cache_lock["cache_identity"]["weight_sha256"],
        "cache_identity": cache_lock["cache_identity"],
        "cache_identity_sha256": cache_lock["cache_identity_sha256"],
        "encoder_load_report": load_report,
        "roi_manifest_path": str(Path(base_config["data"]["roi_manifest"]).resolve()),
        "roi_manifest_sha256": sha256_file(base_config["data"]["roi_manifest"]),
        "roi_metadata": roi_metadata,
        "roi_metadata_sha256": metadata_digest(roi_metadata),
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output)
    return {
        "split": split,
        "records": len(record_ids),
        "valid_rois": int(payload["mask"].sum()),
        "feature_dimension": UNICAS_FEATURE_DIMENSION,
        "path": str(output.resolve()),
        "sha256": sha256_file(output),
        "cache_identity_sha256": cache_lock["cache_identity_sha256"],
        "roi_manifest_sha256": payload["roi_manifest_sha256"],
        "roi_metadata_sha256": payload["roi_metadata_sha256"],
        "status": "created",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cache official UniCAS ROI features with a fail-closed identity lock"
    )
    parser.add_argument("--base-config", default="configs/train.yaml")
    parser.add_argument(
        "--comparison-config", default="configs/mil_comparison_unicas.yaml"
    )
    parser.add_argument("--weights", help="Override feature_encoder.checkpoint_path")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    base = load_yaml(args.base_config)
    comparison = load_yaml(args.comparison_config)
    validate_unicas_comparison_config(comparison, require_weight_sha256=True)
    encoder = comparison["feature_encoder"]
    checkpoint_path = Path(args.weights or encoder["checkpoint_path"])
    weight_sha256 = sha256_file(checkpoint_path)
    expected_sha256 = str(encoder["expected_weight_sha256"]).lower()
    if weight_sha256 != expected_sha256:
        raise ValueError(
            f"UniCAS weight SHA-256 mismatch: expected {expected_sha256}, got {weight_sha256}"
        )
    cache_lock = _cache_lock(
        comparison, weight_sha256, str(encoder["expected_timm_version"])
    )
    output_dir = Path(args.output_dir)
    _prepare_output_dir(output_dir, cache_lock)
    rows: list[dict[str, Any]] = []
    existing_load_reports: list[dict[str, Any]] = []
    pending: list[tuple[str, Path]] = []
    for split in args.splits:
        output = output_dir / f"{split}.pt"
        if output.exists() and not args.overwrite:
            row, existing_load_report = _validate_existing_split(
                output, split, cache_lock
            )
            rows.append(row)
            existing_load_reports.append(existing_load_report)
        else:
            pending.append((split, output))

    if not pending:
        completed = _completed_metadata(output_dir, cache_lock, list(args.splits))
        if completed is not None:
            print(json.dumps(completed, ensure_ascii=False, indent=2))
            return

    load_report: dict[str, Any] | None = None
    if pending:
        seed_everything(int(comparison["seeds"][0]), True)
        device = resolve_device(str(base["runtime"].get("accelerator", "cuda")))
        precision = str(base["runtime"].get("precision", "bf16"))
        model, load_report = build_unicas_encoder(
            checkpoint_path,
            expected_weight_sha256=expected_sha256,
            expected_timm_version=str(encoder["expected_timm_version"]),
        )
        model = model.to(device).eval()
        for split, output in pending:
            rows.append(
                cache_split(
                    base,
                    comparison,
                    split,
                    output,
                    device,
                    precision,
                    model,
                    load_report,
                    cache_lock,
                )
            )
    load_reports = existing_load_reports + ([load_report] if load_report is not None else [])
    if not load_reports:
        raise RuntimeError("No encoder load report is available for the UniCAS cache")
    if any(report != load_reports[0] for report in load_reports[1:]):
        raise RuntimeError("UniCAS split caches have inconsistent encoder load reports")
    final_load_report = load_reports[0]
    rows.sort(key=lambda row: args.splits.index(str(row["split"])))
    metadata = {
        "base_config": str(Path(args.base_config).resolve()),
        "base_config_sha256": sha256_file(args.base_config),
        "comparison_config": str(Path(args.comparison_config).resolve()),
        "comparison_config_sha256": sha256_file(args.comparison_config),
        "cache_identity": cache_lock,
        "encoder_load_report": final_load_report,
        "caches": rows,
    }
    atomic_write_json(output_dir / "metadata.json", metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
