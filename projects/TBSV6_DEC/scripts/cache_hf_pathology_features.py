#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import v2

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
from tbsv6.models.hf_pathology import (
    build_cache_identity,
    canonical_sha256,
    file_sha256,
    verify_local_snapshot,
)
from tbsv6.training.runtime import autocast_context, resolve_device, seed_everything


class MidnightProcessor:
    """Exact public Midnight-12k classification preprocessing."""

    def __init__(self) -> None:
        self.transform = v2.Compose(
            [
                v2.Resize(224, interpolation=v2.InterpolationMode.BICUBIC),
                v2.CenterCrop(224),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ]
        )

    def __call__(
        self, *, images: list[Image.Image], return_tensors: str
    ) -> dict[str, torch.Tensor]:
        if return_tensors != "pt":
            raise ValueError("MidnightProcessor only supports return_tensors='pt'")
        return {"pixel_values": torch.stack([self.transform(image) for image in images])}


def _load_encoder(kind: str, model_dir: Path) -> tuple[torch.nn.Module, Any]:
    if kind == "lunit_dino":
        import timm
        from safetensors.torch import load_file

        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        pretrained_cfg = config["pretrained_cfg"]
        model = timm.create_model(
            str(config["architecture"]),
            pretrained=False,
            num_classes=int(config["num_classes"]),
            global_pool=str(config["global_pool"]),
        )
        missing, unexpected = model.load_state_dict(
            load_file(model_dir / "model.safetensors"), strict=False
        )
        if missing or unexpected:
            raise RuntimeError(
                f"Lunit DINO state mismatch: missing={missing}, unexpected={unexpected}"
            )
        processor = timm.data.create_transform(
            input_size=tuple(pretrained_cfg["input_size"]),
            interpolation=str(pretrained_cfg["interpolation"]),
            crop_pct=float(pretrained_cfg["crop_pct"]),
            crop_mode=str(pretrained_cfg["crop_mode"]),
            mean=tuple(pretrained_cfg["mean"]),
            std=tuple(pretrained_cfg["std"]),
            is_training=False,
        )
    elif kind == "midnight":
        from transformers import AutoModel

        processor = MidnightProcessor()
        model = AutoModel.from_pretrained(model_dir, local_files_only=True)
    elif kind == "phikon_v2":
        from transformers import AutoImageProcessor, AutoModel

        processor = AutoImageProcessor.from_pretrained(
            model_dir, local_files_only=True, use_fast=False
        )
        model = AutoModel.from_pretrained(model_dir, local_files_only=True)
    elif kind == "plip":
        from transformers import CLIPConfig, CLIPImageProcessor, CLIPModel

        processor = CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True)
        config = CLIPConfig.from_pretrained(model_dir, local_files_only=True)
        model = CLIPModel(config)
        # Transformers refuses legacy PyTorch .bin files when torch<2.6. This
        # snapshot is accepted only after the caller verifies its registered
        # official SHA-256, so load tensors only and require an exact key match.
        state = torch.load(
            model_dir / "pytorch_model.bin",
            map_location="cpu",
            weights_only=True,
        )
        legacy_buffers = {
            "text_model.embeddings.position_ids",
            "vision_model.embeddings.position_ids",
        }
        if not legacy_buffers.issubset(state):
            raise RuntimeError("PLIP snapshot lacks the registered legacy position buffers")
        for key in legacy_buffers:
            state.pop(key)
        model.load_state_dict(state, strict=True)
    else:
        raise ValueError(f"Unsupported registered encoder kind: {kind}")
    return model.eval(), processor


def _encode(kind: str, model: torch.nn.Module, pixel_values: torch.Tensor) -> torch.Tensor:
    if kind == "lunit_dino":
        return model(pixel_values)
    if kind == "midnight":
        hidden = model(pixel_values=pixel_values).last_hidden_state
        return torch.cat([hidden[:, 0], hidden[:, 1:].mean(dim=1)], dim=-1)
    if kind == "phikon_v2":
        return model(pixel_values=pixel_values).last_hidden_state[:, 0]
    features = model.get_image_features(pixel_values=pixel_values)
    if not torch.is_tensor(features):
        features = features.pooler_output
    return features


def _cache_split(
    base: dict[str, Any],
    comparison: dict[str, Any],
    split: str,
    output: Path,
    model: torch.nn.Module,
    processor: Any,
    device: torch.device,
    identity: dict[str, Any],
    snapshot: dict[str, Any],
) -> dict[str, Any]:
    dataset = ROIBagDataset(
        base["data"]["roi_manifest"],
        split,
        int(comparison["roi_count"]),
        roi_size=int(comparison["roi_size"]),
        weak_evidence_weight=float(base["semalign"]["weak_evidence_weight"]),
        training=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(comparison["feature_batch_size"]),
        shuffle=False,
        num_workers=int(base["runtime"].get("workers", 4)),
        pin_memory=True,
        persistent_workers=int(base["runtime"].get("workers", 4)) > 0,
    )
    roi_metadata = build_dataset_roi_metadata(
        dataset.groups, int(comparison["roi_count"]), require_crop_exists=True
    )
    feature_dimension = int(identity["feature_dimension"])
    kind = str(identity["kind"])
    feature_batches: list[torch.Tensor] = []
    mask_batches: list[torch.Tensor] = []
    coordinate_batches: list[torch.Tensor] = []
    target_batches: list[torch.Tensor] = []
    record_ids: list[str] = []
    group_ids: list[str] = []
    datasets: list[str] = []
    cursor = 0
    precision = str(base["runtime"].get("precision", "bf16"))
    microbatch = int(comparison.get("encoder_microbatch_size", 8))
    with torch.inference_mode():
        for batch in loader:
            mask = batch["target"]["roi_mask"].bool()
            batch_size, roi_count = mask.shape
            rows = roi_metadata[cursor : cursor + batch_size]
            images: list[Image.Image] = []
            for row_index in range(batch_size):
                for roi_index in range(roi_count):
                    if not bool(mask[row_index, roi_index]):
                        continue
                    item = rows[row_index][roi_index]
                    with Image.open(item["crop_path"]) as image:
                        images.append(image.convert("RGB"))
            if not images:
                raise RuntimeError(f"No valid ROIs in {split} cache batch")
            if kind == "lunit_dino":
                pixel_values = torch.stack([processor(image) for image in images])
            else:
                pixel_values = processor(images=images, return_tensors="pt")[
                    "pixel_values"
                ]
            encoded_parts = []
            for start in range(0, len(images), microbatch):
                values = pixel_values[start : start + microbatch].to(
                    device, non_blocking=True
                )
                with autocast_context(device, precision):
                    encoded_parts.append(_encode(kind, model, values))
            encoded = torch.cat(encoded_parts).float().cpu()
            if encoded.ndim != 2 or int(encoded.shape[-1]) != feature_dimension:
                raise RuntimeError(
                    f"{kind} output expected [N,{feature_dimension}], got {encoded.shape}"
                )
            flat = torch.zeros(batch_size * roi_count, feature_dimension, dtype=torch.float16)
            flat[mask.flatten()] = encoded.to(torch.float16)
            feature_batches.append(flat.reshape(batch_size, roi_count, feature_dimension))
            mask_batches.append(mask.cpu())
            coordinate_batches.append(batch["coordinates"].float().cpu())
            target_batches.append(batch["target"]["diagnosis"].long().cpu())
            record_ids.extend(str(value) for value in batch["record_id"])
            group_ids.extend(str(value) for value in batch["group_id"])
            datasets.extend(
                str(record.dataset)
                for record in dataset.records[cursor : cursor + batch_size]
            )
            cursor += batch_size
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
        "feature_dimension": feature_dimension,
        "input_size": int(identity["input_size"]),
        "deterministic_preprocessing": True,
        "cache_identity": identity,
        "cache_identity_sha256": canonical_sha256(identity),
        "weight_sha256": identity["weight_sha256"],
        "transform_fingerprint": identity["processor_sha256"],
        "encoder_load_report": snapshot,
        "roi_manifest_path": str(Path(base["data"]["roi_manifest"]).resolve()),
        "roi_manifest_sha256": file_sha256(base["data"]["roi_manifest"]),
        "roi_metadata": roi_metadata,
        "roi_metadata_sha256": metadata_digest(roi_metadata),
    }
    temporary = output.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(output)
    return {
        "split": split,
        "records": len(record_ids),
        "valid_rois": int(payload["mask"].sum()),
        "feature_dimension": feature_dimension,
        "path": str(output.resolve()),
        "sha256": file_sha256(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache official HF pathology features")
    parser.add_argument("--base-config", default="configs/train.yaml")
    parser.add_argument("--comparison-config", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = parser.parse_args()
    base = load_yaml(args.base_config)
    comparison = load_yaml(args.comparison_config)
    snapshot = verify_local_snapshot(comparison, args.model_dir)
    identity = build_cache_identity(comparison)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(
        output_dir / "cache_identity.json",
        {"cache_identity": identity, "sha256": canonical_sha256(identity)},
    )
    seed_everything(int(comparison["seeds"][0]), True)
    device = resolve_device(str(base["runtime"].get("accelerator", "cuda")))
    model, processor = _load_encoder(str(identity["kind"]), Path(args.model_dir))
    model = model.to(device).eval()
    rows = []
    for split in args.splits:
        rows.append(
            _cache_split(
                base,
                comparison,
                split,
                output_dir / f"{split}.pt",
                model,
                processor,
                device,
                identity,
                snapshot,
            )
        )
    metadata = {
        "base_config": str(Path(args.base_config).resolve()),
        "base_config_sha256": file_sha256(args.base_config),
        "comparison_config": str(Path(args.comparison_config).resolve()),
        "comparison_config_sha256": file_sha256(args.comparison_config),
        "cache_identity": identity,
        "cache_identity_sha256": canonical_sha256(identity),
        "snapshot": snapshot,
        "caches": rows,
    }
    atomic_write_json(output_dir / "metadata.json", metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
