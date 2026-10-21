#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from tbsv6.config import load_yaml
from tbsv6.constants import DIAGNOSES
from tbsv6.data.datasets import ROIBagDataset
from tbsv6.data.roi_linkage import ROIBacklinkError, validate_cached_roi_linkage
from tbsv6.io import atomic_write_json, atomic_write_jsonl, file_digest
from tbsv6.models import build_mil_baseline
from tbsv6.training.runtime import autocast_context, resolve_device

_CRITICAL_COMPARISON_FIELDS = (
    "backbone",
    "pretrained",
    "roi_count",
    "roi_size",
    "hidden_dim",
    "clam_k_sample",
    "clam_subtyping",
)


def _validate_model_protocol(
    payload: dict[str, Any],
    checkpoint: dict[str, Any],
    comparison: dict[str, Any],
    requested_model: str | None,
) -> str:
    errors: list[str] = []
    model_name = str(checkpoint.get("model_name") or "")
    if not model_name:
        errors.append("checkpoint does not declare model_name")
    if requested_model is not None and model_name != requested_model:
        errors.append(
            f"checkpoint model_name {model_name!r} differs from --model {requested_model!r}"
        )
    checkpoint_comparison = checkpoint.get("comparison_config")
    if not isinstance(checkpoint_comparison, dict):
        errors.append("checkpoint does not contain comparison_config")
        checkpoint_comparison = {}
    for field in _CRITICAL_COMPARISON_FIELDS:
        expected = comparison.get(field)
        observed = checkpoint_comparison.get(field)
        if observed != expected:
            errors.append(
                f"checkpoint comparison field {field!r} differs: {observed!r} != {expected!r}"
            )
    if str(payload.get("backbone")) != str(comparison.get("backbone")):
        errors.append("feature-cache backbone differs from comparison config")
    if bool(payload.get("pretrained")) != bool(comparison.get("pretrained")):
        errors.append("feature-cache pretrained flag differs from comparison config")
    features = payload.get("features")
    if features is None or getattr(features, "ndim", None) != 3:
        errors.append("feature cache is missing a three-dimensional features tensor")
    elif int(features.shape[1]) != int(comparison["roi_count"]):
        errors.append("feature-cache ROI slots differ from comparison roi_count")
    if errors:
        raise ValueError("; ".join(errors))
    return model_name


def _topk_path(output: Path, top_k: int) -> Path:
    if output.suffix:
        return output.with_name(f"{output.stem}.top{top_k}{output.suffix}")
    return output.with_name(f"{output.name}.top{top_k}.jsonl")


def export_topk(
    *,
    base_config: dict[str, Any],
    comparison: dict[str, Any],
    cache_path: str | Path,
    checkpoint_path: str | Path,
    split: str,
    output_path: str | Path,
    top_k: int = 6,
    requested_model: str | None = None,
    batch_size: int = 128,
) -> dict[str, Any]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    cache_path = Path(cache_path)
    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)
    roi_manifest = Path(base_config["data"]["roi_manifest"])
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    if str(payload.get("split") or "") != split:
        raise ValueError(
            f"feature-cache split {payload.get('split')!r} differs from requested split {split!r}"
        )
    dataset = ROIBagDataset(
        roi_manifest,
        split,
        int(comparison["roi_count"]),
        roi_size=int(comparison["roi_size"]),
        weak_evidence_weight=float(base_config["semalign"]["weak_evidence_weight"]),
        training=False,
    )
    linkage_audit = validate_cached_roi_linkage(
        payload,
        groups=dataset.groups,
        roi_count=int(comparison["roi_count"]),
        roi_manifest_sha256=file_digest(roi_manifest),
        require_crop_exists=True,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_name = _validate_model_protocol(
        payload, checkpoint, comparison, requested_model
    )
    input_dim = int(payload["feature_dimension"])
    if int(payload["features"].shape[-1]) != input_dim:
        raise ValueError("feature_dimension does not match the cached feature tensor")
    model = build_mil_baseline(
        model_name,
        input_dim,
        int(comparison["hidden_dim"]),
        len(DIAGNOSES),
        clam_k_sample=int(comparison.get("clam_k_sample", 8)),
        clam_subtyping=bool(comparison.get("clam_subtyping", True)),
    )
    if not hasattr(model, "forward_with_instance_scores"):
        raise ValueError(
            f"Model {model_name!r} has no auditable instance-score interface"
        )
    model.load_state_dict(checkpoint["model"], strict=True)
    device = resolve_device(str(base_config["runtime"].get("accelerator", "cuda")))
    precision = str(base_config["runtime"].get("precision", "bf16"))
    model = model.to(device).eval()
    all_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    record_ids = [str(value) for value in payload["record_ids"]]
    group_ids = [str(value) for value in payload["group_ids"]]
    targets = payload["targets"].long()
    metadata = payload["roi_metadata"]
    score_kind = str(model.instance_score_kind)
    with torch.inference_mode():
        for start in range(0, len(record_ids), int(batch_size)):
            stop = min(len(record_ids), start + int(batch_size))
            features = payload["features"][start:stop].to(device, dtype=torch.float32)
            mask = payload["mask"][start:stop].to(device).bool()
            coordinates = payload["coordinates"][start:stop].to(device)
            with autocast_context(device, precision):
                logits, instance_scores = model.forward_with_instance_scores(
                    features, mask, coordinates
                )
            probabilities = torch.softmax(logits.float(), dim=-1).cpu()
            instance_scores = instance_scores.float().cpu()
            if instance_scores.shape != mask.shape:
                raise ValueError(
                    f"Model returned score shape {tuple(instance_scores.shape)}, "
                    f"expected {tuple(mask.shape)}"
                )
            for local_index, global_index in enumerate(range(start, stop)):
                valid_count = int(mask[local_index].sum().item())
                if valid_count != len(metadata[global_index]):
                    raise ROIBacklinkError(
                        f"Valid feature slots and ROI metadata differ for {record_ids[global_index]!r}"
                    )
                scores = instance_scores[local_index, :valid_count]
                if not bool(torch.isfinite(scores).all()):
                    raise ValueError(
                        f"Non-finite instance score for record {record_ids[global_index]!r}"
                    )
                indexed = list(enumerate(scores.tolist()))
                ranked = sorted(
                    indexed,
                    key=lambda pair: (
                        -float(pair[1]),
                        str(metadata[global_index][pair[0]]["roi_key"]),
                    ),
                )
                probability = probabilities[local_index]
                predicted_class = int(probability.argmax().item())
                for rank, (slot, score) in enumerate(ranked, 1):
                    row = {
                        **metadata[global_index][slot],
                        "group_id": group_ids[global_index],
                        "record_id": record_ids[global_index],
                        "target": int(targets[global_index].item()),
                        "predicted_class": predicted_class,
                        "diagnosis_probability": probability.tolist(),
                        "model": model_name,
                        "seed": int(checkpoint.get("seed")),
                        "split": split,
                        "selection_scope": "record_id_bag",
                        "score_kind": score_kind,
                        "model_score": float(score),
                        "cache_slot": int(slot),
                        "rank_within_record": int(rank),
                        "selected_top_k": bool(rank <= min(top_k, valid_count)),
                        "requested_top_k": int(top_k),
                    }
                    all_rows.append(row)
                    if row["selected_top_k"]:
                        selected_rows.append(row)
    topk_output = _topk_path(output_path, top_k)
    atomic_write_jsonl(output_path, all_rows)
    atomic_write_jsonl(topk_output, selected_rows)
    audit = {
        "status": "complete",
        "clinical_interpretation_status": "not_evaluated",
        "warning": (
            "This export contains model rankings only. It does not establish ROI "
            "support precision, lesion recall, Evidence accuracy, or clinical validity."
        ),
        "selection_scope": "record_id_bag",
        "group_level_pooling_performed": False,
        "model": model_name,
        "seed": int(checkpoint.get("seed")),
        "score_kind": score_kind,
        "split": split,
        "requested_top_k": int(top_k),
        "records": len(record_ids),
        "candidate_rows": len(all_rows),
        "selected_rows": len(selected_rows),
        "cache_path": str(cache_path.resolve()),
        "cache_sha256": file_digest(cache_path),
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": file_digest(checkpoint_path),
        "roi_manifest_path": str(roi_manifest.resolve()),
        "linkage_audit": linkage_audit,
        "candidate_output": str(output_path.resolve()),
        "candidate_output_sha256": file_digest(output_path),
        "topk_output": str(topk_output.resolve()),
        "topk_output_sha256": file_digest(topk_output),
    }
    audit_path = output_path.with_name(f"{output_path.stem}.audit.json")
    audit["audit_output"] = str(audit_path.resolve())
    atomic_write_json(audit_path, audit)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export auditable record-level Top-k ROI rankings for a MIL baseline"
    )
    parser.add_argument("--base-config", default="configs/train.yaml")
    parser.add_argument("--comparison-config", default="configs/mil_comparison.yaml")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["train", "val", "test", "review"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    result = export_topk(
        base_config=load_yaml(args.base_config),
        comparison=load_yaml(args.comparison_config),
        cache_path=args.cache,
        checkpoint_path=args.checkpoint,
        split=args.split,
        output_path=args.output,
        top_k=args.top_k,
        requested_model=args.model,
        batch_size=args.batch_size,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
