#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) in sys.path:
    sys.path.remove(str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from tbsv6.config import load_yaml
from tbsv6.constants import DIAGNOSES
from tbsv6.evaluation.grouped import (
    aggregate_group_predictions,
    bootstrap_grouped_classification,
)
from tbsv6.evaluation.metrics import (
    binary_screening_metrics,
    calibration_metrics,
    classification_metrics,
)
from tbsv6.io import atomic_write_json, atomic_write_jsonl
from tbsv6.models import build_mil_baseline
from tbsv6.models.unicas import (
    UNICAS_FEATURE_DIMENSION,
    build_cache_identity,
    canonical_sha256,
    official_unicas_parameters,
    sha256_file,
    unicas_transform_fingerprint,
    validate_unicas_comparison_config,
)
from tbsv6.models.hf_pathology import (
    build_cache_identity as build_hf_pathology_cache_identity,
    canonical_sha256 as hf_pathology_canonical_sha256,
    validate_hf_pathology_config,
)
from tbsv6.models.moozy import (
    build_cache_identity as build_moozy_cache_identity,
    canonical_sha256 as moozy_canonical_sha256,
    validate_moozy_config,
)
from tbsv6.training.runtime import autocast_context, resolve_device, seed_everything


PAPER_TARGETS = {
    "accuracy": 0.9284,
    "balanced_accuracy": 0.9252,
    "macro_f1": 0.9211,
    "macro_auroc": 0.9748,
}


class CachedBagDataset(Dataset[dict[str, Any]]):
    def __init__(self, path: str | Path) -> None:
        self.payload = torch.load(path, map_location="cpu", weights_only=False)
        count = len(self.payload["targets"])
        for name in ("features", "mask", "coordinates"):
            if len(self.payload[name]) != count:
                raise ValueError(f"Misaligned cache field: {name}")

    def __len__(self) -> int:
        return len(self.payload["targets"])

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "features": self.payload["features"][index],
            "mask": self.payload["mask"][index],
            "coordinates": self.payload["coordinates"][index],
            "target": self.payload["targets"][index],
            "record_id": self.payload["record_ids"][index],
            "group_id": self.payload["group_ids"][index],
            "dataset": self.payload["datasets"][index],
        }


def _validate_unicas_cache_set(
    datasets: dict[str, CachedBagDataset], comparison: dict[str, Any]
) -> dict[str, Any] | None:
    encoder = comparison.get("feature_encoder")
    if not isinstance(encoder, dict) or encoder.get("provider") != "unicas_official":
        return None
    validate_unicas_comparison_config(comparison, require_weight_sha256=True)
    identity = build_cache_identity(str(encoder["expected_weight_sha256"]))
    identity_sha256 = canonical_sha256(identity)
    transform_fingerprint = unicas_transform_fingerprint()
    manifest_sha256: str | None = None
    for split, dataset in datasets.items():
        payload = dataset.payload
        checks = {
            "split": payload.get("split") == split,
            "backbone": payload.get("backbone") == comparison["backbone"],
            "feature_dimension": (
                int(payload.get("feature_dimension", -1)) == UNICAS_FEATURE_DIMENSION
            ),
            "feature_tensor_dimension": (
                int(payload["features"].shape[-1]) == UNICAS_FEATURE_DIMENSION
            ),
            "cache_identity": payload.get("cache_identity") == identity,
            "cache_identity_sha256": (
                payload.get("cache_identity_sha256") == identity_sha256
            ),
            "weight_sha256": payload.get("weight_sha256") == identity["weight_sha256"],
            "transform_fingerprint": (
                payload.get("transform_fingerprint") == transform_fingerprint
            ),
            "input_size": int(payload.get("input_size", -1)) == 224,
            "encoder_load_report": (
                isinstance(payload.get("encoder_load_report"), dict)
                and payload["encoder_load_report"].get("weight_sha256")
                == identity["weight_sha256"]
                and str(payload["encoder_load_report"].get("timm_version"))
                == str(encoder["expected_timm_version"])
                and payload["encoder_load_report"].get("architecture_parameters")
                == official_unicas_parameters()
                and payload["encoder_load_report"].get("missing_keys") == []
                and payload["encoder_load_report"].get("unexpected_keys") == []
            ),
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise ValueError(
                f"UniCAS {split} cache is incompatible with the locked protocol: {failed}"
            )
        current_manifest_sha256 = str(payload.get("roi_manifest_sha256", ""))
        if manifest_sha256 is None:
            manifest_sha256 = current_manifest_sha256
        elif current_manifest_sha256 != manifest_sha256:
            raise ValueError("UniCAS train/val/test caches use different ROI manifests")
    return {
        "cache_identity": identity,
        "cache_identity_sha256": identity_sha256,
        "roi_manifest_sha256": manifest_sha256,
    }


def _validate_hf_pathology_cache_set(
    datasets: dict[str, CachedBagDataset], comparison: dict[str, Any]
) -> dict[str, Any] | None:
    encoder = comparison.get("feature_encoder")
    if not isinstance(encoder, dict) or encoder.get("provider") != "huggingface_official":
        return None
    validate_hf_pathology_config(comparison, require_hashes=True)
    identity = build_hf_pathology_cache_identity(comparison)
    identity_sha256 = hf_pathology_canonical_sha256(identity)
    manifest_sha256: str | None = None
    for split, dataset in datasets.items():
        payload = dataset.payload
        checks = {
            "split": payload.get("split") == split,
            "backbone": payload.get("backbone") == comparison["backbone"],
            "feature_dimension": int(payload.get("feature_dimension", -1))
            == int(identity["feature_dimension"]),
            "cache_identity": payload.get("cache_identity") == identity,
            "cache_identity_sha256": payload.get("cache_identity_sha256")
            == identity_sha256,
            "weight_sha256": payload.get("weight_sha256") == identity["weight_sha256"],
            "processor_sha256": payload.get("transform_fingerprint")
            == identity["processor_sha256"],
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise ValueError(
                f"Official pathology {split} cache failed identity checks: {failed}"
            )
        current = str(payload.get("roi_manifest_sha256", ""))
        if manifest_sha256 is None:
            manifest_sha256 = current
        elif current != manifest_sha256:
            raise ValueError("Official pathology caches use different ROI manifests")
    return {
        "cache_identity": identity,
        "cache_identity_sha256": identity_sha256,
        "roi_manifest_sha256": manifest_sha256,
    }


def _validate_moozy_cache_set(
    datasets: dict[str, CachedBagDataset], comparison: dict[str, Any]
) -> dict[str, Any] | None:
    encoder = comparison.get("feature_encoder")
    if not isinstance(encoder, dict) or encoder.get("provider") != "moozy_official":
        return None
    validate_moozy_config(comparison)
    identity = build_moozy_cache_identity(comparison)
    identity_sha256 = moozy_canonical_sha256(identity)
    source_hashes: dict[str, str] = {}
    for split, dataset in datasets.items():
        payload = dataset.payload
        checks = {
            "split": payload.get("split") == split,
            "backbone": payload.get("backbone") == comparison["backbone"],
            "feature_dimension": int(payload.get("feature_dimension", -1)) == 768,
            "feature_tensor_dimension": int(payload["features"].shape[-1]) == 768,
            "cache_identity": payload.get("cache_identity") == identity,
            "cache_identity_sha256": payload.get("cache_identity_sha256")
            == identity_sha256,
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise ValueError(f"Official MOOZY {split} cache failed checks: {failed}")
        source_hashes[split] = str(payload.get("source_lunit_cache_sha256", ""))
    return {
        "cache_identity": identity,
        "cache_identity_sha256": identity_sha256,
        "source_lunit_cache_sha256": source_hashes,
    }


def _loader(
    dataset: CachedBagDataset,
    batch_size: int,
    *,
    sampler: WeightedRandomSampler | None = None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )


def _sampler(
    dataset: CachedBagDataset, base: dict[str, Any], seed: int
) -> WeightedRandomSampler:
    targets = dataset.payload["targets"].tolist()
    datasets = dataset.payload["datasets"]
    class_weights = base["data"]["positive_sampling_weights"]
    domain_weights = base["data"].get("dataset_diagnosis_sampling_weights", {})
    weights = []
    for target, dataset_name in zip(targets, datasets):
        diagnosis = DIAGNOSES[int(target)]
        weights.append(
            float(class_weights.get(diagnosis, 1.0))
            * float(domain_weights.get(str(dataset_name), {}).get(diagnosis, 1.0))
        )
    return WeightedRandomSampler(
        weights,
        len(weights),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )


def _predict(
    model: nn.Module, loader: DataLoader, device: torch.device, precision: str
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    model.eval()
    truth: list[int] = []
    probabilities: list[list[float]] = []
    record_ids: list[str] = []
    group_ids: list[str] = []
    with torch.inference_mode():
        for batch in loader:
            features = batch["features"].to(device, dtype=torch.float32, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            coordinates = batch["coordinates"].to(device, non_blocking=True)
            with autocast_context(device, precision):
                logits = model(features, mask, coordinates)
            probabilities.extend(torch.softmax(logits.float(), dim=-1).cpu().tolist())
            truth.extend(batch["target"].long().tolist())
            record_ids.extend(str(value) for value in batch["record_id"])
            group_ids.extend(str(value) for value in batch["group_id"])
    return (
        np.asarray(truth, dtype=np.int64),
        np.asarray(probabilities, dtype=np.float64),
        record_ids,
        group_ids,
    )


def _group_metrics(
    truth: np.ndarray, probabilities: np.ndarray, group_ids: list[str]
) -> tuple[dict[str, float], dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    grouped_truth, grouped_probability, grouped_ids, audit = aggregate_group_predictions(
        truth,
        probabilities,
        np.asarray(group_ids, dtype=object),
        method="mean_probability",
        conflict_policy="exclude",
    )
    metrics = classification_metrics(grouped_truth, grouped_probability)
    metrics.update(binary_screening_metrics(grouped_truth, grouped_probability))
    metrics.update(calibration_metrics(grouped_truth, grouped_probability, bins=15))
    return metrics, audit, grouped_truth, grouped_probability, grouped_ids


def _append_history(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one fixed-feature MIL comparison baseline")
    parser.add_argument("--base-config", default="configs/train.yaml")
    parser.add_argument("--comparison-config", default="configs/mil_comparison.yaml")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    base = load_yaml(args.base_config)
    comparison = load_yaml(args.comparison_config)
    if args.model not in comparison["models"]:
        raise ValueError(f"Model {args.model!r} is not declared in comparison config")
    encoder = comparison.get("feature_encoder")
    if isinstance(encoder, dict) and args.seed not in [
        int(value) for value in comparison["seeds"]
    ]:
        raise ValueError(f"Seed {args.seed!r} is not declared in comparison config")
    seed_everything(args.seed, True)
    device = resolve_device(str(base["runtime"].get("accelerator", "cuda")))
    precision = str(base["runtime"].get("precision", "bf16"))
    cache_dir = Path(args.cache_dir)
    train_set = CachedBagDataset(cache_dir / "train.pt")
    val_set = CachedBagDataset(cache_dir / "val.pt")
    test_set = CachedBagDataset(cache_dir / "test.pt")
    unicas_cache_audit = _validate_unicas_cache_set(
        {"train": train_set, "val": val_set, "test": test_set}, comparison
    )
    hf_pathology_cache_audit = _validate_hf_pathology_cache_set(
        {"train": train_set, "val": val_set, "test": test_set}, comparison
    )
    moozy_cache_audit = _validate_moozy_cache_set(
        {"train": train_set, "val": val_set, "test": test_set}, comparison
    )
    audits = [
        value
        for value in (unicas_cache_audit, hf_pathology_cache_audit, moozy_cache_audit)
        if value is not None
    ]
    if len(audits) > 1:
        raise AssertionError("A cache cannot use multiple feature providers")
    feature_cache_audit = audits[0] if audits else None
    if feature_cache_audit is not None and "roi_manifest_sha256" in feature_cache_audit:
        current_manifest_sha256 = sha256_file(base["data"]["roi_manifest"])
        if feature_cache_audit["roi_manifest_sha256"] != current_manifest_sha256:
            raise ValueError("Feature caches do not match the current ROI manifest SHA-256")
    batch_size = int(comparison["train_batch_size"])
    train_loader = _loader(train_set, batch_size, sampler=_sampler(train_set, base, args.seed))
    val_loader = _loader(val_set, batch_size)
    test_loader = _loader(test_set, batch_size)
    input_dim = int(train_set.payload["feature_dimension"])
    model = build_mil_baseline(
        args.model,
        input_dim,
        int(comparison["hidden_dim"]),
        len(DIAGNOSES),
        clam_k_sample=int(comparison.get("clam_k_sample", 8)),
        clam_subtyping=bool(comparison.get("clam_subtyping", True)),
    ).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(comparison["learning_rate"]),
        weight_decay=float(comparison["weight_decay"]),
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=int(comparison["epochs"]), eta_min=1e-6
    )
    class_weight = torch.tensor(
        comparison["case_class_weights"], dtype=torch.float32, device=device
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    history_path = output / "history.jsonl"
    best_score = -math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    for epoch in range(1, int(comparison["epochs"]) + 1):
        model.train()
        losses = []
        bag_losses = []
        instance_losses = []
        for batch in train_loader:
            features = batch["features"].to(device, dtype=torch.float32, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            coordinates = batch["coordinates"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, precision):
                if hasattr(model, "forward_with_stream_logits"):
                    logits, bag_logits, critical_instance_logits = (
                        model.forward_with_stream_logits(features, mask, coordinates)
                    )
                    bag_loss = F.cross_entropy(
                        bag_logits,
                        target,
                        weight=class_weight,
                        label_smoothing=float(comparison["label_smoothing"]),
                    )
                    instance_loss = F.cross_entropy(
                        critical_instance_logits,
                        target,
                        weight=class_weight,
                        label_smoothing=float(comparison["label_smoothing"]),
                    )
                elif hasattr(model, "forward_with_instance_loss"):
                    logits, instance_loss = model.forward_with_instance_loss(
                        features, mask, coordinates, target
                    )
                    bag_loss = F.cross_entropy(
                        logits,
                        target,
                        weight=class_weight,
                        label_smoothing=float(comparison["label_smoothing"]),
                    )
                else:
                    logits = model(features, mask, coordinates)
                    instance_loss = logits.sum() * 0.0
                    bag_loss = F.cross_entropy(
                        logits,
                        target,
                        weight=class_weight,
                        label_smoothing=float(comparison["label_smoothing"]),
                    )
                if hasattr(model, "forward_with_stream_logits"):
                    instance_weight = float(
                        comparison.get("dsmil_instance_loss_weight", 0.5)
                    )
                elif hasattr(model, "forward_with_instance_loss"):
                    instance_weight = float(
                        comparison.get("clam_instance_loss_weight", 0.3)
                    )
                else:
                    instance_weight = 0.0
                loss = (1.0 - instance_weight) * bag_loss + instance_weight * instance_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            bag_losses.append(float(bag_loss.detach().cpu()))
            instance_losses.append(float(instance_loss.detach().cpu()))
        val_truth, val_probability, _, val_groups = _predict(
            model, val_loader, device, precision
        )
        val_metrics, val_audit, _, _, _ = _group_metrics(
            val_truth, val_probability, val_groups
        )
        score = float(val_metrics[str(comparison["selection_metric"])])
        row = {
            "epoch": epoch,
            "train_loss": statistics.fmean(losses),
            "train_bag_loss": statistics.fmean(bag_losses),
            "train_instance_loss": statistics.fmean(instance_losses),
            "learning_rate": optimizer.param_groups[0]["lr"],
            **{f"val_group_{name}": value for name, value in val_metrics.items()},
            "val_evaluated_groups": val_audit["evaluated_groups"],
        }
        _append_history(history_path, row)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "validation_metrics": val_metrics,
                    "model_name": args.model,
                    "seed": args.seed,
                    "comparison_config": comparison,
                    "feature_cache_identity": feature_cache_audit,
                },
                output / "best.pt",
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        scheduler.step()
        if (
            epoch >= int(comparison["minimum_epochs"])
            and epochs_without_improvement >= int(comparison["early_stopping_patience"])
        ):
            break
    checkpoint = torch.load(output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    val_truth, val_probability, val_record_ids, val_group_ids = _predict(
        model, val_loader, device, precision
    )
    test_truth, test_probability, test_record_ids, test_group_ids = _predict(
        model, test_loader, device, precision
    )
    val_group, val_audit, _, _, _ = _group_metrics(
        val_truth, val_probability, val_group_ids
    )
    test_group, test_audit, grouped_truth, grouped_probability, grouped_ids = _group_metrics(
        test_truth, test_probability, test_group_ids
    )
    record_metrics = classification_metrics(test_truth, test_probability)
    record_metrics.update(binary_screening_metrics(test_truth, test_probability))
    record_metrics.update(calibration_metrics(test_truth, test_probability, bins=15))
    confidence = bootstrap_grouped_classification(
        grouped_truth,
        grouped_probability,
        repetitions=int(comparison["bootstrap_repetitions"]),
        confidence=float(comparison["confidence_level"]),
        seed=args.seed,
    )
    gate = {
        name: {"target": target, "observed": test_group[name], "pass": test_group[name] >= target}
        for name, target in PAPER_TARGETS.items()
    }
    gate["all_pass"] = all(value["pass"] for value in gate.values())
    metrics = {
        "model": args.model,
        "seed": args.seed,
        "protocol": {
            "feature_protocol": comparison["protocol_name"],
            "backbone": train_set.payload["backbone"],
            "pretrained": train_set.payload["pretrained"],
            "feature_cache_identity": feature_cache_audit,
            "encoder_frozen": True,
            "training_supervision": "four_class_diagnosis_only",
            "selection_split": "validation",
            "selection_metric": comparison["selection_metric"],
            "test_used_for_selection": False,
            "group_aggregation": comparison["group_aggregation"],
            "group_conflict_policy": comparison["group_conflict_policy"],
            "bootstrap_repetitions": comparison["bootstrap_repetitions"],
            "calibration": {
                "ece_bins": 15,
                "ece_type": "top_label_equal_width",
                "brier_type": "multiclass_unscaled_sum",
            },
        },
        "training": {
            "best_epoch": best_epoch,
            "epochs_run": epoch,
            "best_validation_score": best_score,
            "trainable_parameters": sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
            "clam_k_sample": (
                int(comparison.get("clam_k_sample", 8))
                if args.model in {"clam", "clam_sb"}
                else None
            ),
            "clam_subtyping": (
                bool(comparison.get("clam_subtyping", True))
                if args.model in {"clam", "clam_sb"}
                else None
            ),
            "dsmil_instance_loss_weight": (
                float(comparison.get("dsmil_instance_loss_weight", 0.5))
                if args.model == "dsmil"
                else None
            ),
            "clam_instance_loss_weight": (
                float(comparison.get("clam_instance_loss_weight", 0.3))
                if args.model in {"clam", "clam_sb"}
                else None
            ),
        },
        "validation_group_level": {"metrics": val_group, "audit": val_audit},
        "record_level": record_metrics,
        "group_level": {
            "metrics": test_group,
            "audit": test_audit,
            "bootstrap_ci": confidence,
            "group_ids_sha256": __import__("hashlib").sha256(
                "\n".join(grouped_ids.tolist()).encode("utf-8")
            ).hexdigest(),
        },
        "paper_target_gate": gate,
    }
    atomic_write_json(output / "metrics.json", metrics)
    atomic_write_jsonl(
        output / "val_predictions.jsonl",
        [
            {
                "record_id": record_id,
                "group_id": group_id,
                "target": int(target),
                "diagnosis_probability": probability.tolist(),
            }
            for record_id, group_id, target, probability in zip(
                val_record_ids, val_group_ids, val_truth, val_probability
            )
        ],
    )
    atomic_write_jsonl(
        output / "test_predictions.jsonl",
        [
            {
                "record_id": record_id,
                "group_id": group_id,
                "target": int(target),
                "diagnosis_probability": probability.tolist(),
            }
            for record_id, group_id, target, probability in zip(
                test_record_ids, test_group_ids, test_truth, test_probability
            )
        ],
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
