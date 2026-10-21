from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from tbsv6.data.datasets import (
    DoctorROIDataset,
    LocatorDataset,
    ROIBagDataset,
    SegmentationDataset,
    SemAlignDataset,
    diagnosis_sampler,
)
from tbsv6.data.schema import CytologyRecord, load_records
from tbsv6.evaluation.grouped import (
    aggregate_group_predictions_positive_mil,
    grouped_classification_metrics,
)
from tbsv6.evaluation.metrics import classification_metrics
from tbsv6.models import (
    TBSSemProto,
    build_locator,
    build_segmenter,
    build_semproto,
    hierarchical_diagnosis_probability,
)
from tbsv6.training.losses import LocatorLoss, SegmentationLoss, SemProtoLoss
from tbsv6.training.runtime import (
    autocast_context,
    resolve_device,
    save_checkpoint,
    seed_everything,
    write_success_marker,
)


def nested_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: nested_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [nested_to_device(item, device) for item in value]
    return value


def _append_history(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _seed_worker(_: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _loader(
    dataset,
    batch_size: int,
    workers: int,
    shuffle: bool = False,
    sampler=None,
    seed: int | None = None,
) -> DataLoader:
    generator = torch.Generator().manual_seed(int(seed)) if seed is not None else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        drop_last=shuffle and len(dataset) >= batch_size,
        generator=generator,
        worker_init_fn=_seed_worker if seed is not None else None,
    )


def _records(config: dict[str, Any], split: str) -> list[CytologyRecord]:
    return [
        record
        for record in load_records(config["data"]["split_manifest"])
        if record.split == split and record.quality_eligible is True
    ]


def _runtime(config: dict[str, Any]) -> tuple[torch.device, str, int]:
    runtime = config["runtime"]
    device = resolve_device(str(runtime.get("accelerator", "cuda")))
    precision = str(runtime.get("precision", "bf16"))
    workers = int(runtime.get("workers", 4))
    return device, precision, workers


def _mil_auxiliary_loss(
    prediction: dict[str, torch.Tensor],
    diagnosis_target: torch.Tensor,
    stage: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return weighted and raw method-specific MIL auxiliary losses.

    The controlled MIL+TBS lanes keep the common hierarchical diagnosis loss.
    CLAM-style and DSMIL-style additionally need their defining instance/dual-
    stream supervision; silently omitting it would reduce both to attention-like
    pooling and invalidate the method label.
    """

    name = str(stage.get("case_aggregator", "clinical_gated"))
    zero = prediction["diagnosis_logits"].sum() * 0.0
    if name == "clam_style":
        if "mil_instance_loss" not in prediction:
            raise RuntimeError(
                "clam_style training requires diagnosis_target and mil_instance_loss"
            )
        raw = prediction["mil_instance_loss"]
        weight = float(stage.get("mil_clam_instance_loss_weight", 0.0))
    elif name == "dsmil_style":
        required = ("mil_bag_logits", "mil_critical_instance_logits")
        missing = [key for key in required if key not in prediction]
        if missing:
            raise RuntimeError(
                f"dsmil_style training is missing dual-stream outputs: {missing}"
            )
        raw = 0.5 * (
            nn.functional.cross_entropy(
                prediction["mil_bag_logits"], diagnosis_target
            )
            + nn.functional.cross_entropy(
                prediction["mil_critical_instance_logits"], diagnosis_target
            )
        )
        weight = float(stage.get("mil_dsmil_dual_stream_loss_weight", 0.0))
    else:
        return zero, zero
    if weight <= 0.0:
        raise ValueError(
            f"{name} requires a positive registered auxiliary-loss weight, got {weight}"
        )
    return weight * raw, raw


def train_locator(config: dict[str, Any], output_dir: str | Path) -> dict[str, Any]:
    seed_everything(int(config["seed"]), bool(config["runtime"].get("deterministic", True)))
    device, precision, workers = _runtime(config)
    stage = config["locator"]
    train_set = LocatorDataset(
        _records(config, "train"),
        int(stage["overview_size"]),
        int(stage["native_tile_size"]),
        int(config["seed"]),
        True,
    )
    val_set = LocatorDataset(
        _records(config, "val"),
        int(stage["overview_size"]),
        int(stage["native_tile_size"]),
        int(config["seed"]),
        False,
    )
    if not train_set or not val_set:
        raise RuntimeError("Locator requires point/box records in both train and validation splits")
    locator_sampler = diagnosis_sampler(
        train_set.records,
        config["data"]["positive_sampling_weights"],
        int(config["seed"]),
        config["data"].get("dataset_diagnosis_sampling_weights"),
    )
    train_loader = _loader(
        train_set,
        int(stage["batch_size"]),
        workers,
        sampler=locator_sampler,
    )
    val_loader = _loader(val_set, int(stage["batch_size"]), workers)
    model = build_locator(stage).to(device)
    criterion = LocatorLoss(stage.get("class_weights"))
    optimizer = AdamW(
        model.parameters(), lr=float(stage["learning_rate"]), weight_decay=float(stage["weight_decay"])
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=int(stage["epochs"]), eta_min=1e-7)
    output = Path(output_dir)
    best = math.inf
    best_metrics: dict[str, Any] = {}
    epochs_without_improvement = 0
    patience = int(stage.get("early_stopping_patience", 0))
    minimum_epochs = int(stage.get("minimum_epochs", 1))
    for epoch in range(1, int(stage["epochs"]) + 1):
        model.train()
        train_losses = []
        for batch in tqdm(train_loader, desc=f"locator train {epoch}", leave=False):
            batch = nested_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, precision):
                prediction = model(
                    batch["overview"], batch["native_tiles"], batch["tile_boxes_normalized"]
                )
                loss = criterion(prediction, batch["target"])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        model.eval()
        val_losses = []
        with torch.inference_mode():
            for batch in val_loader:
                batch = nested_to_device(batch, device)
                with autocast_context(device, precision):
                    prediction = model(
                        batch["overview"], batch["native_tiles"], batch["tile_boxes_normalized"]
                    )
                    val_losses.append(float(criterion(prediction, batch["target"]).cpu()))
        metrics = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": float(np.mean(val_losses)),
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        _append_history(output / "history.jsonl", metrics)
        save_checkpoint(output / "last.pt", model, optimizer, epoch, metrics, config)
        if metrics["val_loss"] < best:
            best = metrics["val_loss"]
            best_metrics = metrics
            save_checkpoint(output / "best.pt", model, optimizer, epoch, metrics, config)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        scheduler.step()
        if (
            patience > 0
            and epoch >= minimum_epochs
            and epochs_without_improvement >= patience
        ):
            break
    write_success_marker(output, {"stage": "locator", "best": best_metrics})
    return best_metrics


def train_segmenter(config: dict[str, Any], output_dir: str | Path) -> dict[str, Any]:
    seed_everything(int(config["seed"]), bool(config["runtime"].get("deterministic", True)))
    device, precision, workers = _runtime(config)
    stage = config["segmenter"]
    train_set = SegmentationDataset(_records(config, "train"), int(stage["crop_size"]), True)
    val_set = SegmentationDataset(_records(config, "val"), int(stage["crop_size"]), False)
    if not train_set or not val_set:
        raise RuntimeError("Segmenter requires nucleus/cytoplasm polygon records in train and validation")
    train_loader = _loader(train_set, int(stage["batch_size"]), workers, shuffle=True)
    val_loader = _loader(val_set, int(stage["batch_size"]), workers)
    model = build_segmenter(stage).to(device)
    criterion = SegmentationLoss(stage["losses"])
    optimizer = AdamW(
        model.parameters(), lr=float(stage["learning_rate"]), weight_decay=float(stage["weight_decay"])
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=int(stage["epochs"]), eta_min=1e-7)
    output = Path(output_dir)
    best = math.inf
    best_metrics: dict[str, Any] = {}
    epochs_without_improvement = 0
    patience = int(stage.get("early_stopping_patience", 0))
    minimum_epochs = int(stage.get("minimum_epochs", 1))
    for epoch in range(1, int(stage["epochs"]) + 1):
        model.train()
        train_losses = []
        for batch in tqdm(train_loader, desc=f"segmenter train {epoch}", leave=False):
            batch = nested_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, precision):
                prediction = model(batch["image"], batch["center_prior"])
                loss = criterion(prediction, batch["target"])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        model.eval()
        val_losses = []
        with torch.inference_mode():
            for batch in val_loader:
                batch = nested_to_device(batch, device)
                with autocast_context(device, precision):
                    prediction = model(batch["image"], batch["center_prior"])
                    val_losses.append(float(criterion(prediction, batch["target"]).cpu()))
        metrics = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": float(np.mean(val_losses)),
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        _append_history(output / "history.jsonl", metrics)
        save_checkpoint(output / "last.pt", model, optimizer, epoch, metrics, config)
        if metrics["val_loss"] < best:
            best = metrics["val_loss"]
            best_metrics = metrics
            save_checkpoint(output / "best.pt", model, optimizer, epoch, metrics, config)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        scheduler.step()
        if (
            patience > 0
            and epoch >= minimum_epochs
            and epochs_without_improvement >= patience
        ):
            break
    write_success_marker(output, {"stage": "segmenter", "best": best_metrics})
    return best_metrics


def _pretrain_doctor_ranker(
    model: TBSSemProto,
    feedback_path: str | Path,
    epochs: int,
    batch_size: int,
    workers: int,
    device: torch.device,
    precision: str,
    learning_rate: float,
) -> dict[str, Any]:
    dataset = DoctorROIDataset(feedback_path, require_quality=True)
    if len(dataset) == 0 or epochs == 0:
        return {"rows": 0, "epochs": 0}
    loader = _loader(dataset, batch_size, workers, shuffle=True)
    optimizer = AdamW(
        list(model.encoder.parameters()) + list(model.clinical_quality.parameters()),
        lr=learning_rate,
        weight_decay=1e-4,
    )
    positive_count = sum(float(row["clinical_quality_target"]) == 1.0 for row in dataset.rows)
    negative_count = len(dataset) - positive_count
    positive_weight = torch.tensor(
        max(1.0, negative_count / max(1, positive_count)),
        dtype=torch.float32,
        device=device,
    )
    last_loss = 0.0
    model.train()
    for epoch in range(epochs):
        losses = []
        for batch in tqdm(loader, desc=f"doctor ranker {epoch + 1}", leave=False):
            roi = batch["roi"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, precision):
                embedding = model.encoder(roi)
                logits = model.clinical_quality(embedding).squeeze(-1)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits,
                    target,
                    pos_weight=positive_weight,
                )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        last_loss = float(np.mean(losses))
    return {"rows": len(dataset), "epochs": epochs, "last_loss": last_loss}


def _pretrain_semantics(
    model: TBSSemProto,
    dataset: SemAlignDataset,
    criterion: SemProtoLoss,
    epochs: int,
    batch_size: int,
    workers: int,
    device: torch.device,
    precision: str,
    learning_rate: float,
    sampling_weights: dict[str, float],
    dataset_diagnosis_weights: dict[str, dict[str, float]],
    seed: int,
    stage: dict[str, Any],
) -> dict[str, Any]:
    if len(dataset) == 0 or epochs == 0:
        return {"rows": 0, "epochs": 0}
    sampler = diagnosis_sampler(
        dataset.records,
        sampling_weights,
        seed,
        dataset_diagnosis_weights,
    )
    loader = _loader(dataset, batch_size, workers, sampler=sampler)
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    last_loss = 0.0
    last_mil_auxiliary_loss = 0.0
    for epoch in range(epochs):
        model.train()
        losses = []
        mil_auxiliary_losses = []
        for batch in tqdm(loader, desc=f"semantic pretrain {epoch + 1}", leave=False):
            batch = nested_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, precision):
                diagnosis_target = batch["target"]["diagnosis"]
                prediction = model(
                    batch["rois"],
                    batch["target"]["roi_mask"],
                    diagnosis_target=diagnosis_target,
                )
                loss, _ = criterion(prediction, batch["target"])
                mil_auxiliary_loss, raw_mil_auxiliary_loss = _mil_auxiliary_loss(
                    prediction, diagnosis_target, stage
                )
                loss = loss + mil_auxiliary_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            mil_auxiliary_losses.append(
                float(raw_mil_auxiliary_loss.detach().cpu())
            )
        last_loss = float(np.mean(losses))
        last_mil_auxiliary_loss = float(np.mean(mil_auxiliary_losses))
    return {
        "rows": len(dataset),
        "epochs": epochs,
        "last_loss": last_loss,
        "last_mil_auxiliary_loss": last_mil_auxiliary_loss,
    }


def train_semproto(config: dict[str, Any], output_dir: str | Path) -> dict[str, Any]:
    seed_everything(int(config["seed"]), bool(config["runtime"].get("deterministic", True)))
    device, precision, workers = _runtime(config)
    stage = config["semalign"]
    training_splits = [str(value) for value in stage.get("training_splits", ["train"])]
    train_records = [
        record
        for split in training_splits
        for record in _records(config, split)
    ]
    exclude_conflicts = bool(config["data"].get("exclude_conflict_groups_training", False))
    if exclude_conflicts:
        labels_by_group: dict[str, set[str]] = defaultdict(set)
        for record in train_records:
            labels_by_group[str(record.group_id)].add(str(record.diagnosis))
        conflict_groups = {
            group_id for group_id, labels in labels_by_group.items() if len(labels) > 1
        }
        train_records = [
            record for record in train_records if str(record.group_id) not in conflict_groups
        ]
    val_records = _records(config, "val")
    dataset_names = sorted({record.dataset for record in train_records + val_records})
    dataset_to_index = {name: index for index, name in enumerate(dataset_names)}
    semantic_pretrain_set = SemAlignDataset(
        train_records,
        int(stage.get("semantic_pretrain_roi_count", stage["roi_per_field"])),
        dataset_to_index=dataset_to_index,
    )
    train_set = ROIBagDataset(
        config["data"]["roi_manifest"],
        training_splits,
        int(stage["roi_per_field"]),
        dataset_to_index=dataset_to_index,
        weak_evidence_weight=float(stage["weak_evidence_weight"]),
        training=True,
        exclude_conflict_groups=exclude_conflicts,
    )
    val_set = ROIBagDataset(
        config["data"]["roi_manifest"],
        "val",
        int(stage["roi_per_field"]),
        dataset_to_index=dataset_to_index,
        weak_evidence_weight=float(stage["weak_evidence_weight"]),
    )
    if not train_set or not val_set:
        raise RuntimeError("SemProto requires four-class records in train and validation")
    sampler = diagnosis_sampler(
        train_set.records,
        config["data"]["positive_sampling_weights"],
        int(config["seed"]),
        config["data"].get("dataset_diagnosis_sampling_weights"),
        balance_groups=bool(config["data"].get("group_balance_sampling", False)),
    )
    train_loader = _loader(
        train_set,
        int(stage["batch_size"]),
        workers,
        sampler=sampler,
        seed=int(config["seed"]),
    )
    val_loader = _loader(
        val_set,
        int(stage["batch_size"]),
        workers,
        seed=int(config["seed"]) + 1,
    )
    model = build_semproto(stage, max(1, len(dataset_to_index))).to(device)
    if bool(stage.get("reset_seed_after_model_init", False)):
        # Alternative head parameterizations consume different numbers of random
        # draws during construction. Reset here so each controlled arm starts
        # training from the same post-construction RNG state; structurally
        # different branches can consume that stream differently thereafter.
        seed_everything(
            int(config["seed"]),
            bool(config["runtime"].get("deterministic", True)),
        )
    criterion = SemProtoLoss(
        stage["losses"],
        float(stage["label_smoothing"]),
        stage.get("case_class_weights"),
        stage.get("roi_class_weights"),
        stage.get("dec"),
    )
    initial_checkpoint = stage.get("initial_checkpoint")
    if initial_checkpoint:
        payload = torch.load(initial_checkpoint, map_location=device, weights_only=False)
        initial_state = payload.get("model", payload)
        if bool(stage.get("initial_checkpoint_allow_shape_mismatch", False)):
            model_state = model.state_dict()
            initial_state = {
                name: value
                for name, value in initial_state.items()
                if name in model_state and model_state[name].shape == value.shape
            }
            model.load_state_dict(initial_state, strict=False)
        else:
            model.load_state_dict(
                initial_state,
                strict=bool(stage.get("initial_checkpoint_strict", True)),
            )
    use_doctor_feedback = bool(stage.get("use_doctor_feedback", True))
    feedback_metrics = (
        _pretrain_doctor_ranker(
            model,
            config["data"]["doctor_roi_feedback"],
            int(stage.get("doctor_ranker_pretrain_epochs", 0)),
            int(stage["batch_size"]) * 4,
            workers,
            device,
            precision,
            float(stage["learning_rate"]),
        )
        if use_doctor_feedback
        else {"rows": 0, "epochs": 0, "status": "disabled_by_ablation"}
    )
    doctor_replay_set = (
        DoctorROIDataset(config["data"]["doctor_roi_feedback"])
        if use_doctor_feedback
        else None
    )
    doctor_replay_loader = (
        _loader(
            doctor_replay_set,
            int(stage["batch_size"]) * 4,
            workers,
            shuffle=True,
        )
        if doctor_replay_set is not None and len(doctor_replay_set) > 0
        else None
    )
    doctor_quality_rows = (
        [
            row
            for row in doctor_replay_set.rows
            if row.get("clinical_quality_target") is not None
        ]
        if doctor_replay_set is not None
        else []
    )
    doctor_positive_count = sum(
        float(row["clinical_quality_target"]) == 1.0 for row in doctor_quality_rows
    )
    doctor_negative_count = (
        len(doctor_quality_rows) - doctor_positive_count
    )
    doctor_positive_weight = torch.tensor(
        max(1.0, doctor_negative_count / max(1, doctor_positive_count)),
        dtype=torch.float32,
        device=device,
    )
    semantic_pretrain_metrics = _pretrain_semantics(
        model,
        semantic_pretrain_set,
        criterion,
        int(stage.get("semantic_pretrain_epochs", 0)),
        int(stage["batch_size"]),
        workers,
        device,
        precision,
        float(stage["learning_rate"]),
        config["data"]["positive_sampling_weights"],
        config["data"].get("dataset_diagnosis_sampling_weights", {}),
        int(config["seed"]),
        stage,
    )
    backbone_params = list(model.encoder.parameters())
    backbone_ids = {id(parameter) for parameter in backbone_params}
    head_params = [parameter for parameter in model.parameters() if id(parameter) not in backbone_ids]
    optimizer = AdamW(
        [
            {"params": backbone_params, "lr": float(stage["backbone_learning_rate"])},
            {"params": head_params, "lr": float(stage["learning_rate"])},
        ],
        weight_decay=float(stage["weight_decay"]),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=int(stage["epochs"]), eta_min=1e-7)
    accumulation = int(stage.get("accumulate_grad_batches", 1))
    output = Path(output_dir)
    best = -math.inf
    best_metrics: dict[str, Any] = {}
    epochs_without_improvement = 0
    patience = int(stage.get("early_stopping_patience", 0))
    minimum_epochs = int(stage.get("minimum_epochs", 1))
    for epoch in range(1, int(stage["epochs"]) + 1):
        model.train()
        train_loss = []
        train_mil_auxiliary_loss = []
        doctor_replay_loss = []
        doctor_replay_iterator = iter(doctor_replay_loader) if doctor_replay_loader else None
        optimizer.zero_grad(set_to_none=True)
        reversal = min(1.0, epoch / max(1.0, 0.25 * int(stage["epochs"])))
        for step, batch in enumerate(tqdm(train_loader, desc=f"semproto train {epoch}", leave=False), 1):
            batch = nested_to_device(batch, device)
            with autocast_context(device, precision):
                prediction = model(
                    batch["rois"],
                    batch["target"]["roi_mask"],
                    domain_reversal_scale=reversal,
                    diagnosis_target=batch["target"]["diagnosis"],
                )
                loss, _ = criterion(prediction, batch["target"])
                mil_auxiliary_loss, raw_mil_auxiliary_loss = _mil_auxiliary_loss(
                    prediction,
                    batch["target"]["diagnosis"],
                    stage,
                )
                loss = loss + mil_auxiliary_loss
                scaled_loss = loss / accumulation
            scaled_loss.backward()
            if step % accumulation == 0 or step == len(train_loader):
                if doctor_replay_loader is not None and doctor_replay_iterator is not None:
                    try:
                        doctor_batch = next(doctor_replay_iterator)
                    except StopIteration:
                        doctor_replay_iterator = iter(doctor_replay_loader)
                        doctor_batch = next(doctor_replay_iterator)
                    doctor_roi = doctor_batch["roi"].to(device, non_blocking=True)
                    doctor_target = doctor_batch["target"].to(device, non_blocking=True)
                    doctor_target_valid = doctor_batch["target_valid"].to(
                        device, non_blocking=True
                    )
                    with autocast_context(device, precision):
                        doctor_embedding = model.encoder(doctor_roi)
                        doctor_logits = model.clinical_quality(doctor_embedding).squeeze(-1)
                        quality_values = nn.functional.binary_cross_entropy_with_logits(
                            doctor_logits,
                            doctor_target,
                            pos_weight=doctor_positive_weight,
                            reduction="none",
                        )
                        quality_replay_loss = (
                            quality_values * doctor_target_valid.float()
                        ).sum() / doctor_target_valid.float().sum().clamp_min(1.0)
                        doctor_confounder_target = doctor_batch["confounder"].to(
                            device, non_blocking=True
                        )
                        doctor_confounder_valid = doctor_batch["confounder_valid"].to(
                            device, non_blocking=True
                        )
                        doctor_confounder_logits = model.predict_confounder(doctor_embedding)
                        confounder_loss_values = nn.functional.binary_cross_entropy_with_logits(
                            doctor_confounder_logits,
                            doctor_confounder_target,
                            reduction="none",
                        )
                        confounder_replay_loss = (
                            confounder_loss_values * doctor_confounder_valid
                        ).sum() / doctor_confounder_valid.sum().clamp_min(1.0)
                        support_target = doctor_batch["diagnosis_support_target"].to(
                            device, non_blocking=True
                        )
                        support_valid = doctor_batch["diagnosis_support_valid"].to(
                            device, non_blocking=True
                        )
                        diagnosis_target = doctor_batch["diagnosis"].to(
                            device, non_blocking=True
                        )
                        trusted_support = support_valid & (support_target >= 0.5)
                        diagnosis_replay_loss = (
                            nn.functional.cross_entropy(
                                model.diagnosis_prototypes(doctor_embedding)[trusted_support],
                                diagnosis_target[trusted_support],
                            )
                            if torch.any(trusted_support)
                            else doctor_embedding.sum() * 0.0
                        )
                        phenotype_target = doctor_batch["phenotype"].to(
                            device, non_blocking=True
                        )
                        phenotype_valid = doctor_batch["phenotype_valid"].to(
                            device, non_blocking=True
                        )
                        phenotype_replay_loss = (
                            nn.functional.cross_entropy(
                                model.predict_phenotype(doctor_embedding)[phenotype_valid],
                                phenotype_target[phenotype_valid],
                            )
                            if torch.any(phenotype_valid)
                            else doctor_embedding.sum() * 0.0
                        )
                        evidence_target = doctor_batch["evidence"].to(
                            device, non_blocking=True
                        )
                        evidence_valid = doctor_batch["evidence_valid"].to(
                            device, non_blocking=True
                        )
                        evidence_values = nn.functional.binary_cross_entropy_with_logits(
                            model.predict_evidence(doctor_embedding),
                            evidence_target,
                            reduction="none",
                        )
                        evidence_replay_loss = (
                            evidence_values * evidence_valid
                        ).sum() / evidence_valid.sum().clamp_min(1.0)
                        replay_loss = (
                            quality_replay_loss
                            + float(stage.get("doctor_confounder_replay_weight", 0.5))
                            * confounder_replay_loss
                            + float(stage.get("doctor_roi_diagnosis_replay_weight", 0.5))
                            * diagnosis_replay_loss
                            + float(stage.get("doctor_phenotype_replay_weight", 0.0))
                            * phenotype_replay_loss
                            + float(stage.get("doctor_evidence_replay_weight", 0.0))
                            * evidence_replay_loss
                        )
                        weighted_replay_loss = float(
                            stage.get("doctor_replay_weight", 0.8)
                        ) * replay_loss
                    weighted_replay_loss.backward()
                    doctor_replay_loss.append(float(replay_loss.detach().cpu()))
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            train_loss.append(float(loss.detach().cpu()))
            train_mil_auxiliary_loss.append(
                float(raw_mil_auxiliary_loss.detach().cpu())
            )
        model.eval()
        truth, probabilities, positive_probabilities, group_ids, val_loss = [], [], [], [], []
        with torch.inference_mode():
            for batch in val_loader:
                batch = nested_to_device(batch, device)
                with autocast_context(device, precision):
                    prediction = model(batch["rois"], batch["target"]["roi_mask"])
                    loss, _ = criterion(prediction, batch["target"])
                truth.extend(batch["target"]["diagnosis"].cpu().numpy().tolist())
                probabilities.extend(
                    hierarchical_diagnosis_probability(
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
                    )
                    .cpu()
                    .numpy()
                    .tolist()
                )
                positive_probabilities.extend(
                    torch.softmax(prediction["binary_logits"].float(), dim=-1)[:, 1]
                    .cpu()
                    .numpy()
                    .tolist()
                )
                group_ids.extend(str(value) for value in batch["group_id"])
                val_loss.append(float(loss.cpu()))
        metrics = classification_metrics(np.asarray(truth), np.asarray(probabilities))
        group_metrics, group_audit = grouped_classification_metrics(
            np.asarray(truth),
            np.asarray(probabilities),
            np.asarray(group_ids),
            method=str(stage.get("group_aggregation", "mean_probability")),
            conflict_policy=str(stage.get("group_conflict_policy", "exclude")),
        )
        metrics.update({f"group_{name}": value for name, value in group_metrics.items()})
        positive_mil_target, positive_mil_probability, _, positive_mil_audit = (
            aggregate_group_predictions_positive_mil(
                np.asarray(truth),
                np.asarray(probabilities),
                np.asarray(positive_probabilities),
                np.asarray(group_ids),
                conflict_policy=str(stage.get("group_conflict_policy", "exclude")),
            )
        )
        if len(positive_mil_target) == 0:
            raise ValueError(
                "No evaluable validation groups remain for positive-evidence MIL selection"
            )
        positive_mil_metrics = classification_metrics(
            positive_mil_target, positive_mil_probability
        )
        metrics.update(
            {
                f"group_positive_mil_{name}": value
                for name, value in positive_mil_metrics.items()
            }
        )
        metrics.update(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(train_loss)),
                "train_mil_auxiliary_loss": float(
                    np.mean(train_mil_auxiliary_loss)
                ),
                "doctor_replay_loss": (
                    float(np.mean(doctor_replay_loss)) if doctor_replay_loss else 0.0
                ),
                "val_loss": float(np.mean(val_loss)),
                "learning_rate_backbone": optimizer.param_groups[0]["lr"],
                "learning_rate_heads": optimizer.param_groups[1]["lr"],
                "group_support": group_audit["evaluated_groups"],
                "group_conflicts_excluded": group_audit["excluded_conflict_groups"],
                "group_positive_mil_support": positive_mil_audit["evaluated_groups"],
                "group_positive_mil_conflicts_excluded": positive_mil_audit[
                    "excluded_conflict_groups"
                ],
            }
        )
        _append_history(output / "history.jsonl", metrics)
        if bool(stage.get("save_last_checkpoint", True)):
            save_checkpoint(output / "last.pt", model, optimizer, epoch, metrics, config)
        selection_metric = str(stage.get("selection_metric", "macro_f1"))
        if selection_metric not in metrics:
            raise KeyError(f"Unknown SemProto selection metric: {selection_metric}")
        if metrics[selection_metric] > best:
            best = metrics[selection_metric]
            best_metrics = metrics
            save_checkpoint(output / "best.pt", model, optimizer, epoch, metrics, config)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        scheduler.step()
        if (
            patience > 0
            and epoch >= minimum_epochs
            and epochs_without_improvement >= patience
        ):
            break
    write_success_marker(
        output,
        {
            "stage": "semproto",
            "best": best_metrics,
            "doctor_ranker_pretrain": feedback_metrics,
            "semantic_pretrain": semantic_pretrain_metrics,
        },
    )
    return best_metrics
