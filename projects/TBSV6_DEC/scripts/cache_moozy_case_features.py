#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) in sys.path:
    sys.path.remove(str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from tbsv6.config import load_yaml
from tbsv6.io import atomic_write_json
from tbsv6.models.hf_pathology import file_sha256
from tbsv6.models.moozy import (
    build_cache_identity,
    canonical_sha256,
    verify_moozy_files,
)
from tbsv6.training.runtime import autocast_context, resolve_device, seed_everything


def _case_rows(payload: dict[str, Any]) -> list[tuple[str, int, list[int]]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, group_id in enumerate(payload["group_ids"]):
        grouped[str(group_id)].append(index)
    rows = []
    for group_id in sorted(grouped):
        indices = grouped[group_id]
        targets = {int(payload["targets"][index]) for index in indices}
        if len(targets) != 1:
            continue
        rows.append((group_id, targets.pop(), indices))
    return rows


def _slide(payload: dict[str, Any], index: int) -> dict[str, torch.Tensor]:
    mask = payload["mask"][index].bool()
    features = payload["features"][index][mask].float()
    coordinates = payload["coordinates"][index][mask].float()
    if not len(features):
        raise RuntimeError(f"Record {payload['record_ids'][index]} has no valid ROI")
    scale = math.sqrt(float(len(features)))
    return {
        "name": str(payload["record_ids"][index]),
        "x": features.unsqueeze(0),
        "invalid": torch.zeros((1, len(features)), dtype=torch.bool),
        "coords": (coordinates * scale).unsqueeze(0),
        "patch_size": torch.tensor(1.0, dtype=torch.float32),
    }


def _encode_split(
    source_path: Path,
    output_path: Path,
    model: torch.nn.Module,
    device: torch.device,
    precision: str,
    identity: dict[str, Any],
) -> dict[str, Any]:
    payload = torch.load(source_path, map_location="cpu", weights_only=False)
    if int(payload.get("feature_dimension", -1)) != 384:
        raise ValueError("MOOZY requires the registered 384-D Lunit DINO cache")
    rows = _case_rows(payload)
    embeddings = []
    group_ids = []
    targets = []
    datasets = []
    with torch.inference_mode():
        for start in range(0, len(rows), 4):
            batch_rows = rows[start : start + 4]
            cases = [
                {"slides": [_slide(payload, index) for index in indices]}
                for _, _, indices in batch_rows
            ]
            with autocast_context(device, precision):
                output = model({"cases": cases})["cls"]
            embeddings.append(output.float().cpu())
            for group_id, target, indices in batch_rows:
                group_ids.append(group_id)
                targets.append(target)
                sources = sorted({str(payload["datasets"][index]) for index in indices})
                datasets.append("+".join(sources))
    features = torch.cat(embeddings).to(torch.float16).unsqueeze(1)
    result = {
        "cache_schema_version": "moozy_case_feature_cache.v1",
        "features": features,
        "mask": torch.ones((len(rows), 1), dtype=torch.bool),
        "coordinates": torch.zeros((len(rows), 1, 2), dtype=torch.float32),
        "targets": torch.tensor(targets, dtype=torch.long),
        "record_ids": group_ids,
        "group_ids": group_ids,
        "datasets": datasets,
        "split": str(payload["split"]),
        "backbone": "moozy_eccv2026_official_stage2",
        "pretrained": True,
        "feature_dimension": 768,
        "cache_identity": identity,
        "cache_identity_sha256": canonical_sha256(identity),
        "source_lunit_cache_path": str(source_path.resolve()),
        "source_lunit_cache_sha256": file_sha256(source_path),
        "source_roi_manifest_sha256": payload.get("roi_manifest_sha256"),
        "excluded_conflicting_groups": len(set(payload["group_ids"])) - len(rows),
    }
    temporary = output_path.with_suffix(".pt.tmp")
    torch.save(result, temporary)
    temporary.replace(output_path)
    return {
        "split": result["split"],
        "groups": len(rows),
        "excluded_conflicting_groups": result["excluded_conflicting_groups"],
        "path": str(output_path.resolve()),
        "sha256": file_sha256(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create frozen official MOOZY case embeddings")
    parser.add_argument("--comparison-config", default="configs/mil_comparison_moozy.yaml")
    parser.add_argument("--lunit-cache-dir", required=True)
    parser.add_argument("--vendor-root", default="vendor/moozy_runtime")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    comparison = load_yaml(args.comparison_config)
    observed_files = verify_moozy_files(comparison)
    identity = build_cache_identity(comparison)
    vendor_root = Path(args.vendor_root).resolve()
    if str(vendor_root) in sys.path:
        sys.path.remove(str(vendor_root))
    sys.path.insert(0, str(vendor_root))
    from moozy.models.factory import load_stage2_inference_model

    seed_everything(int(comparison["seeds"][0]), True)
    device = resolve_device("cuda")
    model = load_stage2_inference_model(
        str(comparison["feature_encoder"]["weight_path"]), device
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    cache_dir = Path(args.lunit_cache_dir)
    rows = []
    for split in ("train", "val", "test"):
        rows.append(
            _encode_split(
                cache_dir / f"{split}.pt",
                output_dir / f"{split}.pt",
                model,
                device,
                "bf16",
                identity,
            )
        )
    atomic_write_json(
        output_dir / "metadata.json",
        {
            "cache_identity": identity,
            "cache_identity_sha256": canonical_sha256(identity),
            "official_files_sha256": observed_files,
            "source_lunit_cache_dir": str(cache_dir.resolve()),
            "caches": rows,
        },
    )


if __name__ == "__main__":
    main()
