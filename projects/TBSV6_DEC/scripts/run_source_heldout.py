#!/usr/bin/env python3
"""Train or evaluate one registered fixed-feature source-held-out run.

The train-val stage opens only the physically separated train and validation
caches. The held-out cache is first opened by the evaluate stage, after the
selected checkpoint, validation predictions, configuration, and code hashes
have been frozen.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any


REQUIRED_CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def _configure_determinism_environment() -> str:
    observed = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if observed is None:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = REQUIRED_CUBLAS_WORKSPACE_CONFIG
        return REQUIRED_CUBLAS_WORKSPACE_CONFIG
    if observed != REQUIRED_CUBLAS_WORKSPACE_CONFIG:
        raise RuntimeError(
            "CUBLAS_WORKSPACE_CONFIG conflicts with the registered source-held-out "
            f"value: observed={observed!r}, required={REQUIRED_CUBLAS_WORKSPACE_CONFIG!r}"
        )
    return observed


ACTIVE_CUBLAS_WORKSPACE_CONFIG = _configure_determinism_environment()
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from tbsv6.config import load_yaml
from tbsv6.constants import DIAGNOSES
from tbsv6.evaluation.calibration_diagnostics import (
    confusion_matrix_data,
    fit_temperature_scaler,
    plot_confusion_matrix,
    plot_reliability_diagram,
    reliability_diagram_data,
    temperature_scale,
)
from tbsv6.evaluation.grouped import (
    aggregate_group_predictions,
    bootstrap_grouped_classification,
)
from tbsv6.evaluation.metrics import (
    binary_screening_metrics,
    calibration_metrics,
    classification_metrics,
)
from tbsv6.evaluation.source_heldout import (
    ELIGIBLE_STATUS,
    PROTOCOL_DISPLAY_NAME,
    PROTOCOL_ROLE,
    code_bundle,
    file_sha256,
)
from tbsv6.io import atomic_write_json, atomic_write_jsonl
from tbsv6.models import build_mil_baseline
from tbsv6.training.runtime import autocast_context, resolve_device, seed_everything


class DerivedCachedBagDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        path: Path,
        *,
        expected_split: str,
        expected_source: str,
        expected_sha256: str,
        protocol_plan_sha256: str,
        fold_assignment_sha256: str,
    ) -> None:
        observed_digest = file_sha256(path)
        if observed_digest != str(expected_sha256):
            raise RuntimeError(f"Derived cache hash changed: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        checks = {
            "protocol_role": payload.get("protocol_role") == PROTOCOL_ROLE,
            "derived_split": payload.get("derived_split") == expected_split,
            "heldout_source": str(payload.get("heldout_source")) == expected_source,
            "protocol_plan_sha256": str(payload.get("protocol_plan_sha256"))
            == protocol_plan_sha256,
            "fold_assignment_sha256": str(payload.get("fold_assignment_sha256"))
            == fold_assignment_sha256,
            "schema_v2": int(payload.get("cache_schema_version", 0)) == 2,
            "frozen_encoder": bool(payload.get("pretrained"))
            and bool(payload.get("deterministic_preprocessing")),
        }
        if not all(checks.values()):
            failures = sorted(name for name, passed in checks.items() if not passed)
            raise RuntimeError(f"Derived cache provenance failed {failures}: {path}")
        count = len(payload["targets"])
        for field in (
            "features",
            "mask",
            "coordinates",
            "record_ids",
            "group_ids",
            "datasets",
            "roi_metadata",
        ):
            if len(payload[field]) != count:
                raise ValueError(f"Misaligned cache field {field!r}: {path}")
        self.path = path
        self.sha256 = observed_digest
        self.payload = payload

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


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _cache_manifest_by_split(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result = {str(row["split"]): row for row in manifest["derived_caches"]}
    expected = {"train", "validation", "heldout"}
    if set(result) != expected:
        raise RuntimeError(
            f"Fold manifest must contain exactly {sorted(expected)}, got {sorted(result)}"
        )
    return result


def _validate_registration(
    fold_dir: Path,
    config_path: Path,
    model_name: str,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str, str]:
    manifest_path = fold_dir / "fold_manifest.json"
    plan_path = fold_dir.parent / "protocol_plan.json"
    if not manifest_path.is_file() or not plan_path.is_file():
        raise FileNotFoundError("fold_manifest.json or protocol_plan.json is missing")
    manifest = _read_object(manifest_path)
    plan = _read_object(plan_path)
    plan_sha256 = file_sha256(plan_path)
    manifest_sha256 = file_sha256(manifest_path)
    config = load_yaml(config_path)
    source = str(manifest.get("heldout_source"))
    matching_folds = [
        fold
        for fold in plan.get("fold_plan", {}).get("folds", [])
        if str(fold.get("heldout_source")) == source
    ]
    if len(matching_folds) != 1:
        raise RuntimeError("Fold manifest source is not unique in the protocol plan")
    registered_fold = matching_folds[0]
    checks = {
        "plan_role": plan.get("protocol_role") == PROTOCOL_ROLE,
        "manifest_role": manifest.get("protocol_role") == PROTOCOL_ROLE,
        "eligible": manifest.get("status") == ELIGIBLE_STATUS,
        "permitted": bool(manifest.get("training_or_evaluation_permitted", False)),
        "manifest_plan_hash": str(manifest.get("protocol_plan_sha256")) == plan_sha256,
        "config_hash": file_sha256(config_path) == str(plan.get("config_sha256")),
        "manifest_config_hash": str(manifest.get("config_sha256"))
        == str(plan.get("config_sha256")),
        "config_role": config.get("protocol_role") == PROTOCOL_ROLE,
        "model_registered": model_name in list(plan.get("registered_models", [])),
        "seed_registered": int(seed) in [int(value) for value in plan.get("registered_seeds", [])],
        "heldout_not_selected": plan.get("selection", {}).get(
            "heldout_used_for_model_or_epoch_selection"
        )
        is False,
        "no_external_claim": plan.get("no_end_to_end_external_validation_claim") is True,
        "no_group_overlap": not any(
            int(value) for value in manifest.get("group_overlap", {}).values()
        ),
        "source_not_in_development": manifest.get(
            "heldout_source_in_train_or_validation"
        )
        is False,
        "source_directory": fold_dir.name == f"source_{source}",
        "fold_status": registered_fold.get("status") == ELIGIBLE_STATUS,
        "fold_assignment": str(manifest.get("fold_assignment_sha256"))
        == str(registered_fold.get("fold_assignment_sha256")),
        "fold_distributions": manifest.get("distributions")
        == registered_fold.get("distributions"),
        "fold_overlap": manifest.get("group_overlap")
        == registered_fold.get("group_overlap"),
    }
    current_code = code_bundle(REPOSITORY_ROOT)
    checks["code_bundle"] = current_code["sha256"] == str(
        plan.get("code_bundle", {}).get("sha256")
    )
    checks["manifest_code_bundle"] = str(manifest.get("code_bundle_sha256")) == str(
        plan.get("code_bundle", {}).get("sha256")
    )
    if not all(checks.values()):
        failures = sorted(name for name, passed in checks.items() if not passed)
        raise RuntimeError(f"Registered source-held-out provenance failed: {failures}")
    if list(config.get("models", [])) != ["mean_mil", "clam", "conv_mil"]:
        raise RuntimeError("The registered three-model comparator set changed")
    if list(config.get("seeds", [])) != [260830, 260831, 260832]:
        raise RuntimeError("The registered three-seed set changed")
    if list(config.get("class_names", [])) != list(DIAGNOSES):
        raise RuntimeError("The registered diagnosis order changed")
    return manifest, plan, config, manifest_sha256, plan_sha256


def _assert_physical_assignment(
    dataset: DerivedCachedBagDataset,
    *,
    split: str,
    plan: dict[str, Any],
    source: str,
) -> None:
    matching = [
        fold
        for fold in plan["fold_plan"]["folds"]
        if str(fold["heldout_source"]) == source
    ]
    if len(matching) != 1:
        raise RuntimeError("Cannot resolve a unique registered fold assignment")
    fold = matching[0]
    observed_records = [str(value) for value in dataset.payload["record_ids"]]
    observed_groups = {str(value) for value in dataset.payload["group_ids"]}
    expected_records = list(fold["assignment_record_ids"][split])
    expected_groups = set(fold["assignment_group_ids"][split])
    if observed_records != expected_records or observed_groups != expected_groups:
        raise RuntimeError(
            f"Physical {split} cache does not match the registered record/group assignment"
        )


def _loader(
    dataset: DerivedCachedBagDataset,
    batch_size: int,
    *,
    sampler: WeightedRandomSampler | None = None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        sampler=sampler,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )


def _sampler(
    dataset: DerivedCachedBagDataset,
    weights: list[float],
    seed: int,
) -> WeightedRandomSampler:
    targets = dataset.payload["targets"].long().tolist()
    if len(weights) != len(DIAGNOSES):
        raise ValueError("sampling_class_weights must match DIAGNOSES")
    sample_weights = [float(weights[int(target)]) for target in targets]
    return WeightedRandomSampler(
        sample_weights,
        len(sample_weights),
        replacement=True,
        generator=torch.Generator().manual_seed(int(seed)),
    )


def _predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    precision: str,
) -> dict[str, Any]:
    model.eval()
    targets: list[int] = []
    probabilities: list[list[float]] = []
    record_ids: list[str] = []
    group_ids: list[str] = []
    datasets: list[str] = []
    with torch.inference_mode():
        for batch in loader:
            features = batch["features"].to(device, dtype=torch.float32, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            coordinates = batch["coordinates"].to(device, non_blocking=True)
            with autocast_context(device, precision):
                logits = model(features, mask, coordinates)
            probabilities.extend(torch.softmax(logits.float(), dim=-1).cpu().tolist())
            targets.extend(batch["target"].long().tolist())
            record_ids.extend(str(value) for value in batch["record_id"])
            group_ids.extend(str(value) for value in batch["group_id"])
            datasets.extend(str(value) for value in batch["dataset"])
    return {
        "targets": np.asarray(targets, dtype=np.int64),
        "probabilities": np.asarray(probabilities, dtype=np.float64),
        "record_ids": record_ids,
        "group_ids": group_ids,
        "datasets": datasets,
    }


def _group_outputs(record_output: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    targets, probabilities, group_ids, audit = aggregate_group_predictions(
        record_output["targets"],
        record_output["probabilities"],
        np.asarray(record_output["group_ids"], dtype=object),
        method=str(config["group_aggregation"]),
        conflict_policy=str(config["group_conflict_policy"]),
    )
    record_ids_by_group: dict[str, list[str]] = defaultdict(list)
    datasets_by_group: dict[str, set[str]] = defaultdict(set)
    for record_id, group_id, dataset in zip(
        record_output["record_ids"],
        record_output["group_ids"],
        record_output["datasets"],
    ):
        record_ids_by_group[str(group_id)].append(str(record_id))
        datasets_by_group[str(group_id)].add(str(dataset))
    rows = []
    for target, probability, group_id in zip(targets, probabilities, group_ids.tolist()):
        sources = sorted(datasets_by_group[str(group_id)])
        if len(sources) != 1:
            raise RuntimeError(f"Aggregated group spans sources: {group_id!r}")
        rows.append(
            {
                "group_id": str(group_id),
                "record_ids": sorted(record_ids_by_group[str(group_id)]),
                "dataset": sources[0],
                "target": int(target),
                "diagnosis_probability": probability.tolist(),
            }
        )
    return {
        "targets": targets,
        "probabilities": probabilities,
        "group_ids": group_ids,
        "audit": audit,
        "rows": rows,
    }


def _diagnostic_metrics(
    targets: np.ndarray, probabilities: np.ndarray, bins: int
) -> dict[str, float]:
    result = classification_metrics(targets, probabilities)
    result.update(binary_screening_metrics(targets, probabilities))
    result.update(calibration_metrics(targets, probabilities, bins=int(bins)))
    return result


def _resolved_run_protocol(
    *,
    config: dict[str, Any],
    config_path: Path,
    manifest: dict[str, Any],
    manifest_sha256: str,
    plan: dict[str, Any],
    plan_sha256: str,
    model_name: str,
    seed: int,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "protocol_role": PROTOCOL_ROLE,
        "protocol_display_name": PROTOCOL_DISPLAY_NAME,
        "claim_boundary": plan["claim_boundary"],
        "heldout_source": str(manifest["heldout_source"]),
        "model": str(model_name),
        "seed": int(seed),
        "configuration": config,
        "config_path": str(config_path.resolve()),
        "config_sha256": str(plan["config_sha256"]),
        "fold_manifest_sha256": manifest_sha256,
        "protocol_plan_sha256": plan_sha256,
        "fold_assignment_sha256": str(manifest["fold_assignment_sha256"]),
        "code_bundle_sha256": str(plan["code_bundle"]["sha256"]),
        "runtime_environment": {
            "CUBLAS_WORKSPACE_CONFIG": ACTIVE_CUBLAS_WORKSPACE_CONFIG,
        },
        "selection": {
            "split": "validation_from_non_heldout_sources_only",
            "metric": str(config["selection_metric"]),
            "heldout_cache_opened_during_train_val_stage": False,
            "historical_mixed_source_checkpoint_reuse_permitted": False,
        },
    }


def _validate_or_write_run_protocol(path: Path, value: dict[str, Any]) -> str:
    if path.exists():
        if _read_object(path) != value:
            raise RuntimeError("run_protocol.json differs; use a new output directory")
    else:
        atomic_write_json(path, value)
    return file_sha256(path)


def _load_derived(
    row: dict[str, Any],
    *,
    expected_split: str,
    manifest: dict[str, Any],
    plan_sha256: str,
) -> DerivedCachedBagDataset:
    return DerivedCachedBagDataset(
        Path(row["path"]),
        expected_split=expected_split,
        expected_source=str(manifest["heldout_source"]),
        expected_sha256=str(row["sha256"]),
        protocol_plan_sha256=plan_sha256,
        fold_assignment_sha256=str(manifest["fold_assignment_sha256"]),
    )


def _validate_suite_freeze(
    fold_dir: Path,
    *,
    plan_sha256: str,
    plan: dict[str, Any],
    output: Path,
    source: str,
    model_name: str,
    seed: int,
) -> dict[str, Any]:
    freeze_path = fold_dir.parent / "suite_train_val_frozen.json"
    if not freeze_path.is_file():
        raise RuntimeError(
            "The complete registered train-val suite must be frozen before any "
            "held-out cache is opened. Run check_source_heldout_ready.py --stage freeze."
        )
    freeze = _read_object(freeze_path)
    checks = {
        "role": freeze.get("protocol_role") == PROTOCOL_ROLE,
        "stage": freeze.get("stage")
        == "complete_registered_train_val_suite_frozen_before_any_heldout_open",
        "plan": freeze.get("protocol_plan_sha256") == plan_sha256,
        "config": freeze.get("config_sha256") == plan["config_sha256"],
        "code": freeze.get("code_bundle_sha256") == plan["code_bundle"]["sha256"],
        "complete": freeze.get("all_registered_train_val_runs_complete") is True,
        "unopened": freeze.get("heldout_cache_opened_while_freezing") is False,
    }
    if not all(checks.values()):
        raise RuntimeError(
            "Suite train-val freeze provenance failed: "
            + ", ".join(sorted(name for name, passed in checks.items() if not passed))
        )
    expected_runs = {
        (str(fold["heldout_source"]), str(registered_model), int(registered_seed))
        for fold in plan["fold_plan"]["folds"]
        if fold["status"] == ELIGIBLE_STATUS
        for registered_model in plan["registered_models"]
        for registered_seed in plan["registered_seeds"]
    }
    freeze_rows = list(freeze.get("runs", []))
    observed_runs = [
        (
            str(row.get("heldout_source")),
            str(row.get("model")),
            int(row.get("seed", -1)),
        )
        for row in freeze_rows
    ]
    if (
        not expected_runs
        or len(observed_runs) != len(expected_runs)
        or len(set(observed_runs)) != len(observed_runs)
        or set(observed_runs) != expected_runs
        or int(freeze.get("registered_run_count", -1)) != len(expected_runs)
    ):
        raise RuntimeError(
            "Suite freeze does not contain the exact registered source/model/seed matrix"
        )
    matches = [
        row
        for row in freeze_rows
        if str(row.get("heldout_source")) == source
        and str(row.get("model")) == model_name
        and int(row.get("seed", -1)) == int(seed)
    ]
    if len(matches) != 1:
        raise RuntimeError("Current run is not uniquely registered in the suite freeze")
    completion_path = output / "train_val_complete.json"
    if file_sha256(completion_path) != str(matches[0]["train_val_complete_sha256"]):
        raise RuntimeError("Current train-val completion differs from the suite freeze")
    return freeze


def _train_val(
    *,
    fold_dir: Path,
    output: Path,
    config_path: Path,
    model_name: str,
    seed: int,
) -> dict[str, Any]:
    manifest, plan, config, manifest_sha256, plan_sha256 = _validate_registration(
        fold_dir, config_path, model_name, seed
    )
    output.mkdir(parents=True, exist_ok=True)
    completion_path = output / "train_val_complete.json"
    forbidden = (
        output / "heldout_group_predictions.jsonl",
        output / "heldout_metrics.json",
        output / "evaluation_complete.json",
    )
    if any(path.exists() for path in forbidden):
        raise RuntimeError("Held-out artifacts already exist; train-val stage is sealed")
    if completion_path.exists():
        completion = _read_object(completion_path)
        for name, digest in completion["artifact_sha256"].items():
            if file_sha256(output / name) != digest:
                raise RuntimeError(f"Frozen train-val artifact changed: {name}")
        return completion
    if (fold_dir.parent / "suite_train_val_frozen.json").exists():
        raise RuntimeError("Suite is frozen; a new or resumed train-val run is forbidden")
    partial = [
        name
        for name in ("best.pt", "history.jsonl", "validation_metrics.json")
        if (output / name).exists()
    ]
    if partial:
        raise RuntimeError(
            "Incomplete prior run cannot be resumed or promoted; use a new output directory. "
            f"Observed: {partial}"
        )

    run_protocol = _resolved_run_protocol(
        config=config,
        config_path=config_path,
        manifest=manifest,
        manifest_sha256=manifest_sha256,
        plan=plan,
        plan_sha256=plan_sha256,
        model_name=model_name,
        seed=seed,
    )
    run_protocol_sha256 = _validate_or_write_run_protocol(
        output / "run_protocol.json", run_protocol
    )
    cache_rows = _cache_manifest_by_split(manifest)

    # Leakage boundary: this stage deliberately constructs only these two
    # datasets. It does not stat, hash, or torch.load cache_rows["heldout"].
    train_set = _load_derived(
        cache_rows["train"],
        expected_split="train",
        manifest=manifest,
        plan_sha256=plan_sha256,
    )
    validation_set = _load_derived(
        cache_rows["validation"],
        expected_split="validation",
        manifest=manifest,
        plan_sha256=plan_sha256,
    )
    heldout_source = str(manifest["heldout_source"])
    _assert_physical_assignment(
        train_set, split="train", plan=plan, source=heldout_source
    )
    _assert_physical_assignment(
        validation_set, split="validation", plan=plan, source=heldout_source
    )
    if heldout_source in set(str(value) for value in train_set.payload["datasets"]):
        raise RuntimeError("Held-out source appears in the train cache")
    if heldout_source in set(str(value) for value in validation_set.payload["datasets"]):
        raise RuntimeError("Held-out source appears in the validation cache")

    seed_everything(int(seed), True)
    device = resolve_device(str(config["runtime"]["accelerator"]))
    if str(config["runtime"]["accelerator"]) == "cuda" and device.type != "cuda":
        raise RuntimeError("Registered CUDA execution requested but CUDA is unavailable")
    precision = str(config["runtime"]["precision"])
    batch_size = int(config["train_batch_size"])
    train_loader = _loader(
        train_set,
        batch_size,
        sampler=_sampler(train_set, list(config["sampling_class_weights"]), seed),
    )
    validation_loader = _loader(validation_set, batch_size)
    input_dim = int(train_set.payload["feature_dimension"])
    if input_dim != int(validation_set.payload["feature_dimension"]):
        raise RuntimeError("Train and validation feature dimensions differ")
    if int(train_set.payload["features"].shape[1]) != int(config["roi_count"]):
        raise RuntimeError("Train cache ROI budget differs from the registered value")
    if int(validation_set.payload["features"].shape[1]) != int(config["roi_count"]):
        raise RuntimeError("Validation cache ROI budget differs from the registered value")
    model = build_mil_baseline(
        model_name,
        input_dim,
        int(config["hidden_dim"]),
        len(DIAGNOSES),
        clam_k_sample=int(config["clam_k_sample"]),
        clam_subtyping=bool(config["clam_subtyping"]),
    ).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=int(config["epochs"]),
        eta_min=float(config["minimum_learning_rate"]),
    )
    class_weight = torch.tensor(
        config["case_class_weights"], dtype=torch.float32, device=device
    )
    best_score = -math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history_path = output / "history.jsonl"
    checkpoint_path = output / "best.pt"
    last_epoch = 0
    for epoch in range(1, int(config["epochs"]) + 1):
        last_epoch = epoch
        model.train()
        losses: list[float] = []
        bag_losses: list[float] = []
        instance_losses: list[float] = []
        for batch in train_loader:
            features = batch["features"].to(device, dtype=torch.float32, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            coordinates = batch["coordinates"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, precision):
                if hasattr(model, "forward_with_instance_loss"):
                    logits, instance_loss = model.forward_with_instance_loss(
                        features, mask, coordinates, target
                    )
                    instance_weight = float(config["clam_instance_loss_weight"])
                else:
                    logits = model(features, mask, coordinates)
                    instance_loss = logits.sum() * 0.0
                    instance_weight = 0.0
                bag_loss = F.cross_entropy(
                    logits,
                    target,
                    weight=class_weight,
                    label_smoothing=float(config["label_smoothing"]),
                )
                loss = (1.0 - instance_weight) * bag_loss + instance_weight * instance_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip_norm"]))
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            bag_losses.append(float(bag_loss.detach().cpu()))
            instance_losses.append(float(instance_loss.detach().cpu()))

        validation_record = _predict(model, validation_loader, device, precision)
        validation_group = _group_outputs(validation_record, config)
        metrics = _diagnostic_metrics(
            validation_group["targets"],
            validation_group["probabilities"],
            int(config["calibration_bins"]),
        )
        score = float(metrics[str(config["selection_metric"])])
        if not math.isfinite(score):
            raise RuntimeError("Validation selection metric is not finite")
        _append_jsonl(
            history_path,
            {
                "epoch": epoch,
                "train_loss": statistics.fmean(losses),
                "train_bag_loss": statistics.fmean(bag_losses),
                "train_instance_loss": statistics.fmean(instance_losses),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                **{f"validation_group_{key}": value for key, value in metrics.items()},
            },
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            _atomic_torch_save(
                checkpoint_path,
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "validation_metrics": metrics,
                    "model_name": model_name,
                    "seed": int(seed),
                    "protocol_role": PROTOCOL_ROLE,
                    "run_protocol_sha256": run_protocol_sha256,
                    "fold_manifest_sha256": manifest_sha256,
                    "fold_assignment_sha256": str(manifest["fold_assignment_sha256"]),
                    "config_sha256": str(plan["config_sha256"]),
                    "code_bundle_sha256": str(plan["code_bundle"]["sha256"]),
                    "train_cache_sha256": train_set.sha256,
                    "validation_cache_sha256": validation_set.sha256,
                    "heldout_was_used_for_selection": False,
                },
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        scheduler.step()
        if (
            epoch >= int(config["minimum_epochs"])
            and epochs_without_improvement >= int(config["early_stopping_patience"])
        ):
            break

    checkpoint_sha256 = file_sha256(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("run_protocol_sha256") != run_protocol_sha256:
        raise RuntimeError("Selected checkpoint is not bound to this run protocol")
    model.load_state_dict(checkpoint["model"])
    validation_record = _predict(model, validation_loader, device, precision)
    validation_group = _group_outputs(validation_record, config)
    temperature = fit_temperature_scaler(
        validation_group["targets"], validation_group["probabilities"]
    )
    scaled_validation = temperature_scale(
        validation_group["probabilities"], float(temperature["temperature"])
    )
    raw_metrics = _diagnostic_metrics(
        validation_group["targets"],
        validation_group["probabilities"],
        int(config["calibration_bins"]),
    )
    scaled_metrics = _diagnostic_metrics(
        validation_group["targets"], scaled_validation, int(config["calibration_bins"])
    )
    prediction_rows = []
    for row, scaled in zip(validation_group["rows"], scaled_validation):
        prediction_rows.append(
            {
                **row,
                "calibrated_diagnosis_probability": scaled.tolist(),
                "predicted_class": int(np.argmax(row["diagnosis_probability"])),
                "calibrated_predicted_class": int(np.argmax(scaled)),
                "checkpoint_sha256": checkpoint_sha256,
                "run_protocol_sha256": run_protocol_sha256,
                "cache_sha256": validation_set.sha256,
                "stage": "validation",
            }
        )
    prediction_path = output / "validation_group_predictions.jsonl"
    atomic_write_jsonl(prediction_path, prediction_rows)
    validation_metrics = {
        "protocol_role": PROTOCOL_ROLE,
        "heldout_source": heldout_source,
        "model": model_name,
        "seed": int(seed),
        "selection_split": "validation_from_non_heldout_sources_only",
        "selection_metric": str(config["selection_metric"]),
        "heldout_used_for_selection": False,
        "checkpoint_sha256": checkpoint_sha256,
        "validation_cache_sha256": validation_set.sha256,
        "run_protocol_sha256": run_protocol_sha256,
        "audit": validation_group["audit"],
        "raw_metrics": raw_metrics,
        "temperature_scaling": temperature,
        "temperature_scaled_metrics": scaled_metrics,
        "training": {
            "best_epoch": int(best_epoch),
            "epochs_run": int(last_epoch),
            "best_validation_score": float(best_score),
            "trainable_parameters": sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            ),
        },
    }
    validation_metrics_path = output / "validation_metrics.json"
    atomic_write_json(validation_metrics_path, validation_metrics)
    artifact_names = (
        "run_protocol.json",
        "history.jsonl",
        "best.pt",
        "validation_group_predictions.jsonl",
        "validation_metrics.json",
    )
    completion = {
        "protocol_role": PROTOCOL_ROLE,
        "stage": "train-val-complete-heldout-unopened",
        "heldout_source": heldout_source,
        "model": model_name,
        "seed": int(seed),
        "heldout_cache_opened": False,
        "heldout_used_for_model_or_epoch_selection": False,
        "artifact_sha256": {
            name: file_sha256(output / name) for name in artifact_names
        },
    }
    atomic_write_json(completion_path, completion)
    return completion


def _lsil_analysis(matrix: dict[str, Any]) -> dict[str, Any]:
    index = list(matrix["class_names"]).index("LSIL")
    counts = np.asarray(matrix["counts"], dtype=np.int64)
    result = dict(matrix["per_class"][index])
    result["true_lsil_predictions"] = {
        str(name): int(counts[index, column])
        for column, name in enumerate(matrix["class_names"])
    }
    result["false_positive_true_classes"] = {
        str(name): int(counts[row, index])
        for row, name in enumerate(matrix["class_names"])
        if row != index
    }
    return result


def _evaluate(
    *,
    fold_dir: Path,
    output: Path,
    config_path: Path,
    model_name: str,
    seed: int,
) -> dict[str, Any]:
    manifest, plan, config, manifest_sha256, plan_sha256 = _validate_registration(
        fold_dir, config_path, model_name, seed
    )
    completion_path = output / "train_val_complete.json"
    if not completion_path.is_file():
        raise RuntimeError("train-val must complete before held-out evaluation")
    train_val = _read_object(completion_path)
    for name, digest in train_val["artifact_sha256"].items():
        if file_sha256(output / name) != digest:
            raise RuntimeError(f"Frozen train-val artifact changed before evaluation: {name}")
    run_protocol_path = output / "run_protocol.json"
    run_protocol_sha256 = file_sha256(run_protocol_path)
    validation_metrics = _read_object(output / "validation_metrics.json")
    checkpoint_path = output / "best.pt"
    checkpoint_sha256 = file_sha256(checkpoint_path)
    if checkpoint_sha256 != train_val["artifact_sha256"]["best.pt"]:
        raise RuntimeError("Checkpoint changed after validation freeze")
    _validate_suite_freeze(
        fold_dir,
        plan_sha256=plan_sha256,
        plan=plan,
        output=output,
        source=str(manifest["heldout_source"]),
        model_name=model_name,
        seed=seed,
    )
    evaluation_complete_path = output / "evaluation_complete.json"
    if evaluation_complete_path.exists():
        completion = _read_object(evaluation_complete_path)
        for name, digest in completion["artifact_sha256"].items():
            if file_sha256(output / name) != digest:
                raise RuntimeError(f"Held-out evaluation artifact changed: {name}")
        return completion
    cache_rows = _cache_manifest_by_split(manifest)

    # First and only cache access specific to the held-out source.
    heldout_set = _load_derived(
        cache_rows["heldout"],
        expected_split="heldout",
        manifest=manifest,
        plan_sha256=plan_sha256,
    )
    _assert_physical_assignment(
        heldout_set,
        split="heldout",
        plan=plan,
        source=str(manifest["heldout_source"]),
    )
    if set(str(value) for value in heldout_set.payload["datasets"]) != {
        str(manifest["heldout_source"])
    }:
        raise RuntimeError("Held-out cache contains a non-held-out source")
    if int(heldout_set.payload["features"].shape[1]) != int(config["roi_count"]):
        raise RuntimeError("Held-out cache ROI budget differs from the registered value")

    seed_everything(int(seed), True)
    device = resolve_device(str(config["runtime"]["accelerator"]))
    if str(config["runtime"]["accelerator"]) == "cuda" and device.type != "cuda":
        raise RuntimeError("Registered CUDA execution requested but CUDA is unavailable")
    precision = str(config["runtime"]["precision"])
    model = build_mil_baseline(
        model_name,
        int(heldout_set.payload["feature_dimension"]),
        int(config["hidden_dim"]),
        len(DIAGNOSES),
        clam_k_sample=int(config["clam_k_sample"]),
        clam_subtyping=bool(config["clam_subtyping"]),
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    checkpoint_checks = {
        "protocol_role": checkpoint.get("protocol_role") == PROTOCOL_ROLE,
        "model": checkpoint.get("model_name") == model_name,
        "seed": int(checkpoint.get("seed", -1)) == int(seed),
        "run_protocol": checkpoint.get("run_protocol_sha256") == run_protocol_sha256,
        "fold_manifest": checkpoint.get("fold_manifest_sha256") == manifest_sha256,
        "fold_assignment": checkpoint.get("fold_assignment_sha256")
        == manifest["fold_assignment_sha256"],
        "no_heldout_selection": checkpoint.get("heldout_was_used_for_selection") is False,
    }
    if not all(checkpoint_checks.values()):
        raise RuntimeError(
            "Checkpoint provenance failed: "
            + ", ".join(sorted(name for name, passed in checkpoint_checks.items() if not passed))
        )
    model.load_state_dict(checkpoint["model"])
    heldout_loader = _loader(heldout_set, int(config["train_batch_size"]))
    record_output = _predict(model, heldout_loader, device, precision)
    group_output = _group_outputs(record_output, config)
    temperature = float(validation_metrics["temperature_scaling"]["temperature"])
    calibrated = temperature_scale(group_output["probabilities"], temperature)
    bins = int(config["calibration_bins"])
    raw_metrics = _diagnostic_metrics(
        group_output["targets"], group_output["probabilities"], bins
    )
    calibrated_metrics = _diagnostic_metrics(group_output["targets"], calibrated, bins)
    matrix = confusion_matrix_data(
        group_output["targets"], group_output["probabilities"], DIAGNOSES
    )
    matrix["decision_rule"] = "argmax_raw_primary_probability"
    reliability = {
        "raw_top_label": reliability_diagram_data(
            group_output["targets"], group_output["probabilities"], bins=bins
        ),
        "temperature_scaled_top_label": reliability_diagram_data(
            group_output["targets"], calibrated, bins=bins
        ),
        "raw_lsil_one_vs_rest": reliability_diagram_data(
            group_output["targets"],
            group_output["probabilities"],
            bins=bins,
            class_index=1,
        ),
        "temperature_scaled_lsil_one_vs_rest": reliability_diagram_data(
            group_output["targets"], calibrated, bins=bins, class_index=1
        ),
    }
    raw_bootstrap = bootstrap_grouped_classification(
        group_output["targets"],
        group_output["probabilities"],
        repetitions=int(config["bootstrap_repetitions"]),
        confidence=float(config["confidence_level"]),
        seed=int(seed),
    )
    calibrated_bootstrap = bootstrap_grouped_classification(
        group_output["targets"],
        calibrated,
        repetitions=int(config["bootstrap_repetitions"]),
        confidence=float(config["confidence_level"]),
        seed=int(seed),
    )

    prediction_rows = []
    for row, probability in zip(group_output["rows"], calibrated):
        prediction_rows.append(
            {
                **row,
                "calibrated_diagnosis_probability": probability.tolist(),
                "predicted_class": int(np.argmax(row["diagnosis_probability"])),
                "calibrated_predicted_class": int(np.argmax(probability)),
                "checkpoint_sha256": checkpoint_sha256,
                "run_protocol_sha256": run_protocol_sha256,
                "cache_sha256": heldout_set.sha256,
                "stage": "heldout_evaluation_after_validation_freeze",
            }
        )
    prediction_path = output / "heldout_group_predictions.jsonl"
    atomic_write_jsonl(prediction_path, prediction_rows)

    reliability_path = output / "heldout_reliability.png"
    confusion_path = output / "heldout_confusion_matrix.png"
    plot_reliability_diagram(
        group_output["targets"],
        group_output["probabilities"],
        calibrated,
        str(reliability_path),
        bins=bins,
        highlighted_class_index=1,
        highlighted_class_name="LSIL",
        title=f"{manifest['heldout_source']} held-out calibration",
    )
    plot_confusion_matrix(
        matrix,
        str(confusion_path),
        highlighted_class_index=1,
        title=f"{manifest['heldout_source']} held-out confusion matrix",
    )
    metrics = {
        "schema_version": 1,
        "protocol_role": PROTOCOL_ROLE,
        "protocol_display_name": PROTOCOL_DISPLAY_NAME,
        "claim_boundary": plan["claim_boundary"],
        "heldout_source": str(manifest["heldout_source"]),
        "model": model_name,
        "seed": int(seed),
        "checkpoint_sha256": checkpoint_sha256,
        "heldout_cache_sha256": heldout_set.sha256,
        "config_sha256": str(plan["config_sha256"]),
        "fold_manifest_sha256": manifest_sha256,
        "protocol_plan_sha256": plan_sha256,
        "code_bundle_sha256": str(plan["code_bundle"]["sha256"]),
        "evaluation_was_used_for_selection": False,
        "audit": group_output["audit"],
        "raw_primary_metrics": raw_metrics,
        "raw_primary_bootstrap_ci": raw_bootstrap,
        "validation_fitted_temperature": temperature,
        "temperature_scaled_secondary_metrics": calibrated_metrics,
        "temperature_scaled_secondary_bootstrap_ci": calibrated_bootstrap,
        "calibration_protocol": {
            "fit_split": "validation_from_non_heldout_sources_only",
            "fit_objective": "multiclass_nll",
            "application_split": "heldout_source",
            "ece": f"top_label_equal_width_{bins}_bins",
            "brier": "multiclass_unscaled_sum",
        },
        "reliability_diagram_data": reliability,
        "confusion_matrix": matrix,
        "lsil_analysis": _lsil_analysis(matrix),
        "figure_sha256": {
            reliability_path.name: file_sha256(reliability_path),
            confusion_path.name: file_sha256(confusion_path),
        },
    }
    metrics_path = output / "heldout_metrics.json"
    atomic_write_json(metrics_path, metrics)
    artifact_names = (
        "heldout_group_predictions.jsonl",
        "heldout_metrics.json",
        "heldout_reliability.png",
        "heldout_confusion_matrix.png",
    )
    completion = {
        "protocol_role": PROTOCOL_ROLE,
        "stage": "heldout-evaluation-complete",
        "heldout_source": str(manifest["heldout_source"]),
        "model": model_name,
        "seed": int(seed),
        "checkpoint_frozen_before_heldout_open": True,
        "heldout_used_for_selection": False,
        "artifact_sha256": {
            name: file_sha256(output / name) for name in artifact_names
        },
    }
    atomic_write_json(evaluation_complete_path, completion)
    return completion


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one registered fixed-ROI semantic-stage source-held-out baseline"
    )
    parser.add_argument("--stage", required=True, choices=("train-val", "evaluate"))
    parser.add_argument("--fold-dir", required=True)
    parser.add_argument("--config", default="configs/source_heldout_fixed_roi.yaml")
    parser.add_argument("--model", required=True, choices=("mean_mil", "clam", "conv_mil"))
    parser.add_argument("--seed", required=True, type=int, choices=(260830, 260831, 260832))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    arguments = {
        "fold_dir": Path(args.fold_dir).resolve(),
        "output": Path(args.output).resolve(),
        "config_path": Path(args.config).resolve(),
        "model_name": str(args.model),
        "seed": int(args.seed),
    }
    if args.stage == "train-val":
        result = _train_val(**arguments)
    else:
        result = _evaluate(**arguments)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
