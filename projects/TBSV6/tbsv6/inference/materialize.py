from __future__ import annotations

import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from tbsv6.constants import CONFOUNDERS, DIAGNOSES
from tbsv6.data.quality import apply_hard_gate, compute_quality_metrics_image
from tbsv6.data.datasets import image_tensor, read_rgb, square_crop
from tbsv6.data.schema import CytologyRecord, load_records
from tbsv6.explainability.morphometry import (
    calibrate_evidence_thresholds,
    evidence_from_morphometry,
    measure_morphology,
)
from tbsv6.io import atomic_write_json, atomic_write_jsonl
from tbsv6.models import CenterBoundaryCytoSeg, HiLoCytoLocator
from tbsv6.models.roi_selection import ROICandidate, select_distinct_rois
from tbsv6.training.runtime import autocast_context, resolve_device


def _load_checkpoint(path: str | Path, model: torch.nn.Module, device: torch.device) -> None:
    payload = torch.load(path, map_location=device, weights_only=False)
    state = payload.get("model", payload)
    model.load_state_dict(state, strict=True)


def _tile_origins(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    values = list(range(0, length - tile_size + 1, stride))
    if values[-1] != length - tile_size:
        values.append(length - tile_size)
    return values


def _native_tiles(
    image: np.ndarray,
    tile_size: int,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int, int, int]]]:
    height, width = image.shape[:2]
    tensors = []
    boxes = []
    source_boxes = []
    for y in _tile_origins(height, tile_size, stride):
        for x in _tile_origins(width, tile_size, stride):
            tile = image[y : y + tile_size, x : x + tile_size]
            tensors.append(image_tensor(tile, tile_size))
            source_boxes.append((x, y, min(width, x + tile_size), min(height, y + tile_size)))
            boxes.append((x / width, y / height, min(1.0, (x + tile_size) / width), min(1.0, (y + tile_size) / height)))
    return torch.stack(tensors), torch.tensor(boxes, dtype=torch.float32), source_boxes


def _decode_candidates(
    prediction: dict[str, dict[str, torch.Tensor]],
    source_boxes: list[tuple[int, int, int, int]],
    source_image_id: str,
    image_size: tuple[int, int],
    threshold: float,
    max_candidates: int,
) -> list[ROICandidate]:
    native = prediction["native"]
    center = torch.sigmoid(native["center_logits"][0, :, 0])
    class_probability = torch.softmax(native["class_logits"][0], dim=1)
    quality = torch.sigmoid(native["clinical_quality_logits"][0, :, 0])
    size = native["size"][0]
    local_max = center == F.max_pool2d(center[:, None], 3, stride=1, padding=1)[:, 0]
    indices = torch.nonzero(local_max & (center >= threshold), as_tuple=False)
    scored: list[tuple[float, int, int, int, int]] = []
    for tile_index, gy, gx in indices.tolist():
        class_score, class_index = class_probability[tile_index, :, gy, gx].max(dim=0)
        combined = float(center[tile_index, gy, gx] * class_score * quality[tile_index, gy, gx])
        scored.append((combined, tile_index, gy, gx, int(class_index)))
    scored.sort(reverse=True)
    candidates: list[ROICandidate] = []
    width, height = image_size
    for rank, (score, tile_index, gy, gx, class_index) in enumerate(scored[:max_candidates]):
        x1, y1, x2, y2 = source_boxes[tile_index]
        output_height, output_width = center.shape[-2:]
        scale_x = (x2 - x1) / output_width
        scale_y = (y2 - y1) / output_height
        cx = x1 + (gx + 0.5) * scale_x
        cy = y1 + (gy + 0.5) * scale_y
        predicted_w = float(size[tile_index, 0, gy, gx] * scale_x)
        predicted_h = float(size[tile_index, 1, gy, gx] * scale_y)
        box_w = float(np.clip(predicted_w, 96.0, 320.0))
        box_h = float(np.clip(predicted_h, 96.0, 320.0))
        box = (
            max(0.0, cx - box_w / 2),
            max(0.0, cy - box_h / 2),
            min(float(width), cx + box_w / 2),
            min(float(height), cy + box_h / 2),
        )
        candidates.append(
            ROICandidate(
                roi_id=f"D{rank:04d}",
                source_image_id=source_image_id,
                box_xyxy=box,
                score=score,
                diagnosis=DIAGNOSES[class_index],
                clinical_quality=float(quality[tile_index, gy, gx]),
                confounder_probability=0.0,
            )
        )
    return candidates


def _annotated_candidates(record: CytologyRecord) -> list[ROICandidate]:
    output = []
    for index, cell in enumerate(record.cells):
        if cell.label not in DIAGNOSES and not cell.confounders:
            continue
        if cell.box_xyxy is not None:
            box = cell.box_xyxy
        elif cell.point_xy is not None:
            x, y = cell.point_xy
            box = (x - 96, y - 96, x + 96, y + 96)
        else:
            continue
        output.append(
            ROICandidate(
                roi_id=f"A{index:04d}",
                source_image_id=record.record_id,
                box_xyxy=tuple(float(value) for value in box),
                score=(
                    2.0
                    if cell.label == record.diagnosis
                    else 1.25
                    if cell.label in DIAGNOSES
                    else 1.0
                )
                * float(cell.agreement if cell.agreement is not None else 1.0),
                diagnosis=cell.label,
                clinical_quality=float(cell.label in DIAGNOSES and not cell.confounders),
                confounder_probability=float(bool(cell.confounders)),
                diagnosis_label_source="direct_public_cell_annotation",
                confounders=dict(cell.confounders),
            )
        )
    return output


def _extract_candidate_crop(
    image: np.ndarray,
    candidate: ROICandidate,
    annotation_level: str,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Extract a traceable ROI while preserving complete cell-field images."""
    height, width = image.shape[:2]
    if annotation_level in {"cell_crop", "multifocus_cell"}:
        return image.copy(), (0, 0, width, height)
    x1, y1, x2, y2 = candidate.box_xyxy
    side = max(192, int(math.ceil(max(x2 - x1, y2 - y1) * 1.4)))
    return square_crop(image, candidate.center, side)


def _segment_rois(
    model: CenterBoundaryCytoSeg,
    crops_rgb: list[np.ndarray],
    crop_size: int,
    device: torch.device,
    precision: str,
    batch_size: int = 32,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    if not crops_rgb:
        return []
    yy, xx = np.mgrid[:crop_size, :crop_size]
    center = crop_size / 2.0
    prior = np.exp(-((xx - center) ** 2 + (yy - center) ** 2) / (2 * 14.0**2))
    center_prior = torch.from_numpy(prior[None].astype(np.float32))
    outputs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for start in range(0, len(crops_rgb), batch_size):
        batch_crops = crops_rgb[start : start + batch_size]
        image = torch.stack([image_tensor(crop, crop_size) for crop in batch_crops]).to(device)
        batch_prior = center_prior.expand(len(batch_crops), -1, -1, -1).to(device)
        with torch.inference_mode(), autocast_context(device, precision):
            prediction = model(image, batch_prior)
        nucleus = torch.sigmoid(prediction["nucleus_logits"]).float().cpu().numpy()[:, 0]
        cell = torch.sigmoid(prediction["cell_logits"]).float().cpu().numpy()[:, 0]
        boundary = torch.sigmoid(prediction["boundary_logits"]).float().cpu().numpy()[:, 0]
        outputs.extend(zip(nucleus, cell, boundary))
    return outputs


def materialize_rois(
    config: dict[str, Any],
    quality_config: dict[str, Any],
    locator_checkpoint: str | Path,
    segmenter_checkpoint: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    device = resolve_device(str(config["runtime"].get("accelerator", "cuda")))
    precision = str(config["runtime"].get("precision", "bf16"))
    locator_cfg = config["locator"]
    segmenter_cfg = config["segmenter"]
    locator = HiLoCytoLocator(feature_channels=int(locator_cfg["feature_channels"])).to(device)
    segmenter = CenterBoundaryCytoSeg(feature_channels=int(segmenter_cfg["feature_channels"])).to(device)
    _load_checkpoint(locator_checkpoint, locator, device)
    _load_checkpoint(segmenter_checkpoint, segmenter, device)
    locator.eval()
    segmenter.eval()
    output = Path(output_dir)
    crop_dir = output / "crops"
    mask_dir = output / "masks"
    crop_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    roi_rejection_reasons: Counter[str] = Counter()
    roi_rejected = 0
    postprocess_pool = ThreadPoolExecutor(
        max_workers=int(segmenter_cfg.get("postprocess_workers", 8))
    )
    records = load_records(config["data"]["split_manifest"])
    for record in records:
        if record.quality_eligible is not True or record.diagnosis not in DIAGNOSES:
            continue
        image = read_rgb(record.image_path)
        height, width = image.shape[:2]
        annotated = _annotated_candidates(record)
        if record.annotation_level in {"cell_crop", "multifocus_cell"}:
            candidates = [
                ROICandidate(
                    roi_id="C0000",
                    source_image_id=record.record_id,
                    box_xyxy=(0.0, 0.0, float(width), float(height)),
                    score=1.0,
                    diagnosis=str(record.diagnosis),
                    clinical_quality=1.0,
                    confounder_probability=0.0,
                    diagnosis_label_source="direct_public_cell_crop_label",
                )
            ]
        else:
            tiles, boxes, source_boxes = _native_tiles(
                image,
                int(locator_cfg["native_tile_size"]),
                int(locator_cfg["native_tile_stride"]),
            )
            overview = image_tensor(image, int(locator_cfg["overview_size"]))
            with torch.inference_mode(), autocast_context(device, precision):
                prediction = locator(
                    overview[None].to(device),
                    tiles[None].to(device),
                    boxes[None].to(device),
                )
            candidates = _decode_candidates(
                prediction,
                source_boxes,
                record.record_id,
                (width, height),
                float(locator_cfg["positive_score_threshold"]),
                int(locator_cfg["max_candidates_per_field"]),
            )
            if record.split == "train":
                candidates.extend(annotated)
        selected = select_distinct_rois(
            candidates,
            count=int(
                config["semalign"].get(
                    "materialize_roi_count", config["semalign"]["roi_per_field"]
                )
            ),
            image_size=(width, height),
            max_iou=float(config["roi_selection"]["max_iou"]),
            min_center_distance_fraction=min(
                0.06, float(config["roi_selection"]["min_center_distance_fraction"])
            ),
            max_cosine_similarity=float(config["roi_selection"]["max_cosine_similarity"]),
        )
        def prepare_candidate(
            item: tuple[int, ROICandidate],
        ) -> tuple[tuple[Any, ...] | None, tuple[str, ...]]:
            roi_index, candidate = item
            crop, source_crop_box = _extract_candidate_crop(
                image,
                candidate,
                str(record.annotation_level),
            )
            if (
                source_crop_box[0] < 0
                or source_crop_box[1] < 0
                or source_crop_box[2] > width
                or source_crop_box[3] > height
            ):
                return None, ("source_edge_truncation",)
            roi_quality_metrics = compute_quality_metrics_image(
                cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
            )
            roi_quality = apply_hard_gate(
                roi_quality_metrics,
                quality_config["hard_gate_profiles"]["roi"],
            )
            if not roi_quality.eligible:
                return None, tuple(roi_quality.reasons)
            resized_rgb = cv2.resize(
                crop,
                (int(segmenter_cfg["crop_size"]), int(segmenter_cfg["crop_size"])),
                interpolation=cv2.INTER_CUBIC,
            )
            return (
                roi_index,
                candidate,
                source_crop_box,
                roi_quality,
                resized_rgb,
            ), ()

        prepared = []
        for prepared_item, rejection_reasons in postprocess_pool.map(
            prepare_candidate,
            enumerate(selected),
        ):
            if prepared_item is None:
                roi_rejection_reasons.update(rejection_reasons)
                roi_rejected += 1
            else:
                prepared.append(prepared_item)
        segmentations = _segment_rois(
            segmenter,
            [item[4] for item in prepared],
            int(segmenter_cfg["crop_size"]),
            device,
            precision,
            batch_size=int(segmenter_cfg.get("inference_batch_size", 32)),
        )

        def persist_roi(
            payload: tuple[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]],
        ) -> dict[str, Any]:
            prepared_item, segmentation = payload
            roi_index, candidate, source_crop_box, roi_quality, resized_rgb = prepared_item
            nucleus, cell, boundary = segmentation
            safe_id = record.record_id.replace(":", "__").replace("/", "_")
            roi_id = f"R{roi_index + 1:02d}"
            crop_path = crop_dir / safe_id / f"{roi_id}.jpg"
            mask_path = mask_dir / safe_id / f"{roi_id}.npz"
            crop_path.parent.mkdir(parents=True, exist_ok=True)
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(crop_path), cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2BGR))
            quantized_masks = {
                "nucleus": np.rint(np.clip(nucleus, 0.0, 1.0) * 255.0).astype(np.uint8),
                "cell": np.rint(np.clip(cell, 0.0, 1.0) * 255.0).astype(np.uint8),
                "boundary": np.rint(np.clip(boundary, 0.0, 1.0) * 255.0).astype(np.uint8),
            }
            np.savez_compressed(mask_path, **quantized_masks)
            morphometry = measure_morphology(resized_rgb, nucleus, cell)
            morphometry["local_cell_density"] = min(
                1.0,
                len(selected)
                / float(
                    config["semalign"].get(
                        "materialize_roi_count", config["semalign"]["roi_per_field"]
                    )
                ),
            )
            direct_roi_label = (
                candidate.diagnosis
                if candidate.diagnosis_label_source.startswith("direct_")
                and candidate.diagnosis in DIAGNOSES
                else None
            )
            direct_confounders = {
                name: int(value)
                for name, value in candidate.confounders.items()
                if name in CONFOUNDERS and value is not None
            }
            return {
                "record_id": record.record_id,
                "group_id": record.group_id,
                "dataset": record.dataset,
                "diagnosis": record.diagnosis,
                "split": record.split,
                "overview_path": record.image_path,
                "roi_id": roi_id,
                "crop_path": str(crop_path.resolve()),
                "mask_path": str(mask_path.resolve()),
                "mask_encoding": "uint8_probability_0_255",
                "source_box_xyxy": [
                    max(0.0, float(source_crop_box[0])),
                    max(0.0, float(source_crop_box[1])),
                    min(float(width), float(source_crop_box[2])),
                    min(float(height), float(source_crop_box[3])),
                ],
                "locator_box_xyxy": [float(value) for value in candidate.box_xyxy],
                "locator_prediction": candidate.diagnosis,
                "locator_score": candidate.score,
                "clinical_quality": candidate.clinical_quality,
                "confounder_probability": candidate.confounder_probability,
                "roi_diagnosis_label": direct_roi_label,
                "roi_diagnosis_label_source": candidate.diagnosis_label_source,
                "direct_confounders": direct_confounders,
                "direct_confounder_valid": bool(
                    candidate.diagnosis_label_source.startswith("direct_")
                ),
                "direct_clinical_quality_target": (
                    float(direct_roi_label is not None and not direct_confounders)
                    if candidate.diagnosis_label_source.startswith("direct_")
                    else None
                ),
                "roi_quality_metrics": roi_quality.metrics,
                "roi_quality_eligible": True,
                "morphometry": morphometry,
                "traceable": True,
            }

        rows.extend(postprocess_pool.map(persist_roi, zip(prepared, segmentations)))
    postprocess_pool.shutdown(wait=True)
    thresholds = calibrate_evidence_thresholds(rows)
    for row in rows:
        if row["morphometry"].get("segmentation_valid"):
            row["evidence"] = evidence_from_morphometry(row["morphometry"], thresholds)
            row["evidence_source"] = "training_NILM_calibrated_quantitative_morphometry"
        else:
            row["evidence"] = {}
            row["evidence_source"] = "unavailable_invalid_segmentation"
    atomic_write_jsonl(output / "roi_manifest.jsonl", rows)
    atomic_write_json(output / "evidence_thresholds.json", thresholds)
    summary = {
        "records": len({row["record_id"] for row in rows}),
        "rois": len(rows),
        "traceable": sum(row["traceable"] for row in rows),
        "valid_segmentations": sum(row["morphometry"]["segmentation_valid"] for row in rows),
        "roi_quality_rejections": roi_rejected,
        "roi_quality_rejection_reasons": dict(roi_rejection_reasons.most_common()),
        "evidence_thresholds": thresholds,
    }
    atomic_write_json(output / "summary.json", summary)
    return summary
