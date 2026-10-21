from __future__ import annotations

import json
import math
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


def _loader(
    dataset,
    batch_size: int,
    workers: int,
    shuffle: bool = False,
    sampler=None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        drop_last=shuffle and len(dataset) >= batch_size,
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
    dataset = DoctorROIDataset(feedback_path)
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
    for epoch in range(epochs):
        model.train()
        losses = []
        for batch in tqdm(loader, desc=f"semantic pretrain {epoch + 1}", leave=False):
            batch = nested_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, precision):
                prediction = model(batch["rois"], batch["target"]["roi_mask"])
                loss, _ = criterion(prediction, batch["target"])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        last_loss = float(np.mean(losses))
    return {"rows": len(dataset), "epochs": epochs, "last_loss": last_loss}


def train_semproto(config: dict[str, Any], output_dir: str | Path) -> dict[str, Any]:
    seed_everything(int(config["seed"]), bool(config["runtime"].get("deterministic", True)))
    device, precision, workers = _runtime(config)
    stage = config["semalign"]
    train_records = _records(config, "train")
    val_records = _records(config, "val")
    dataset_names = sorted({record.dataset for record in train_records + val_records})
    dataset_to_index = {name: index for index, name in enumerate(dataset_names)}
    semantic_pretrain_set = SemAlignDataset(
        train_records, int(stage["roi_per_field"]), dataset_to_index=dataset_to_index
    )
    train_set = ROIBagDataset(
        config["data"]["roi_manifest"],
        "train",
        int(stage["roi_per_field"]),
        dataset_to_index=dataset_to_index,
        weak_evidence_weight=float(stage["weak_evidence_weight"]),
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
    )
    train_loader = _loader(train_set, int(stage["batch_size"]), workers, sampler=sampler)
    val_loader = _loader(val_set, int(stage["batch_size"]), workers)
    model = build_semproto(stage, max(1, len(dataset_to_index))).to(device)
    criterion = SemProtoLoss(
        stage["losses"],
        float(stage["label_smoothing"]),
        stage.get("case_class_weights"),
        stage.get("roi_class_weights"),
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
    doctor_positive_count = sum(
        float(row["clinical_quality_target"]) == 1.0 for row in doctor_replay_set.rows
    ) if doctor_replay_set is not None else 0
    doctor_negative_count = (
        len(doctor_replay_set) - doctor_positive_count
        if doctor_replay_set is not None
        else 0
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
                )
                loss, _ = criterion(prediction, batch["target"])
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
                    with autocast_context(device, precision):
                        doctor_embedding = model.encoder(doctor_roi)
                        doctor_logits = model.clinical_quality(doctor_embedding).squeeze(-1)
                        quality_replay_loss = nn.functional.binary_cross_entropy_with_logits(
                            doctor_logits,
                            doctor_target,
                            pos_weight=doctor_positive_weight,
                        )
                        doctor_confounder_target = doctor_batch["confounder"].to(
                            device, non_blocking=True
                        )
                        doctor_confounder_valid = doctor_batch["confounder_valid"].to(
                            device, non_blocking=True
                        )
                        doctor_confounder_logits = model.confounder_prototypes(doctor_embedding)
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
                        replay_loss = (
                            quality_replay_loss
                            + float(stage.get("doctor_confounder_replay_weight", 0.5))
                            * confounder_replay_loss
                            + float(stage.get("doctor_roi_diagnosis_replay_weight", 0.5))
                            * diagnosis_replay_loss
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
        model.eval()
        truth, probabilities, val_loss = [], [], []
        with torch.inference_mode():
            for batch in val_loader:
                batch = nested_to_device(batch, device)
                with autocast_context(device, precision):
                    prediction = model(batch["rois"], batch["target"]["roi_mask"])
                    loss, _ = criterion(prediction, batch["target"])
                truth.extend(batch["target"]["diagnosis"].cpu().numpy().tolist())
                probabilities.extend(
                    hierarchical_diagnosis_probability(
                        prediction["diagnosis_logits"], prediction["binary_logits"]
                    )
                    .cpu()
                    .numpy()
                    .tolist()
                )
                val_loss.append(float(loss.cpu()))
        metrics = classification_metrics(np.asarray(truth), np.asarray(probabilities))
        metrics.update(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(train_loss)),
                "doctor_replay_loss": (
                    float(np.mean(doctor_replay_loss)) if doctor_replay_loss else 0.0
                ),
                "val_loss": float(np.mean(val_loss)),
                "learning_rate_backbone": optimizer.param_groups[0]["lr"],
                "learning_rate_heads": optimizer.param_groups[1]["lr"],
            }
        )
        _append_history(output / "history.jsonl", metrics)
        save_checkpoint(output / "last.pt", model, optimizer, epoch, metrics, config)
        if metrics["macro_f1"] > best:
            best = metrics["macro_f1"]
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
