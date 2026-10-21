from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler

from tbsv6.constants import (
    CELL_PHENOTYPES,
    CONFOUNDERS,
    DIAGNOSES,
    DIAGNOSIS_TO_INDEX,
    MORPHOLOGY_EVIDENCE,
)
from tbsv6.data.roi_linkage import rank_roi_rows
from tbsv6.data.schema import CellAnnotation, CytologyRecord
from tbsv6.io import read_jsonl

IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def read_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def image_tensor(image: np.ndarray, size: int | tuple[int, int]) -> torch.Tensor:
    if isinstance(size, int):
        size = (size, size)
    resized = cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    value = resized.astype(np.float32) / 255.0
    value = (value - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(value.transpose(2, 0, 1)).float()


def training_image_tensor(
    image: np.ndarray,
    size: int | tuple[int, int],
    training: bool,
) -> torch.Tensor:
    """Apply morphology-preserving orientation and mild stain variation during training."""
    if not training:
        return image_tensor(image, size)
    value = image
    if random.random() < 0.5:
        value = np.flip(value, axis=1)
    if random.random() < 0.5:
        value = np.flip(value, axis=0)
    value = np.rot90(value, random.randrange(4))
    float_value = value.astype(np.float32)
    channel_scale = np.asarray(
        [random.uniform(0.85, 1.15) for _ in range(3)], dtype=np.float32
    )
    contrast = random.uniform(0.88, 1.12)
    brightness = random.uniform(-10.0, 10.0)
    float_value = (float_value - 127.5) * contrast + 127.5
    float_value = float_value * channel_scale[None, None, :] + brightness
    return image_tensor(np.ascontiguousarray(np.clip(float_value, 0, 255).astype(np.uint8)), size)


def square_crop(
    image: np.ndarray,
    center: tuple[float, float],
    side: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Return a fixed square crop and its exact coordinate frame in the source image.

    The returned box may extend beyond the source bounds.  Keeping that raw origin is
    essential: polygon annotations and cell centers are transformed against the padded
    crop, so clipping the origin would shift every edge cell annotation.
    """
    height, width = image.shape[:2]
    half = side // 2
    cx, cy = int(round(center[0])), int(round(center[1]))
    source_x1, source_y1 = cx - half, cy - half
    source_x2, source_y2 = source_x1 + side, source_y1 + side
    pad_left, pad_top = max(0, -source_x1), max(0, -source_y1)
    pad_right, pad_bottom = max(0, source_x2 - width), max(0, source_y2 - height)
    if pad_left or pad_top or pad_right or pad_bottom:
        image = cv2.copyMakeBorder(
            image,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_REFLECT_101,
        )
    padded_x1 = source_x1 + pad_left
    padded_y1 = source_y1 + pad_top
    crop = image[padded_y1 : padded_y1 + side, padded_x1 : padded_x1 + side]
    if crop.shape[:2] != (side, side):
        raise RuntimeError(f"Square crop shape mismatch: expected {(side, side)}, got {crop.shape[:2]}")
    return crop, (source_x1, source_y1, source_x2, source_y2)


def cell_center(cell: CellAnnotation) -> tuple[float, float]:
    if cell.point_xy is not None:
        return cell.point_xy
    if cell.box_xyxy is not None:
        x1, y1, x2, y2 = cell.box_xyxy
        return 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    raise ValueError(f"Cell {cell.annotation_id} has no center")


def crop_side(cell: CellAnnotation, default: int = 256) -> int:
    if cell.box_xyxy is None:
        return default
    x1, y1, x2, y2 = cell.box_xyxy
    return max(default, int(math.ceil(1.5 * max(x2 - x1, y2 - y1))))


def grid_centers(width: int, height: int, count: int) -> list[tuple[float, float]]:
    columns = max(1, int(math.ceil(math.sqrt(count * width / max(1, height)))))
    rows = max(1, int(math.ceil(count / columns)))
    xs = np.linspace(width / (2 * columns), width - width / (2 * columns), columns)
    ys = np.linspace(height / (2 * rows), height - height / (2 * rows), rows)
    return [(float(x), float(y)) for y in ys for x in xs][:count]


def _polygon(path: str | None) -> np.ndarray | None:
    if path is None or not Path(path).exists():
        return None
    points = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split(",")
        if len(fields) >= 2:
            points.append([float(fields[0]), float(fields[1])])
    return np.asarray(points, dtype=np.float32) if len(points) >= 3 else None


class LocatorDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        records: Iterable[CytologyRecord],
        overview_size: int,
        tile_size: int,
        seed: int,
        training: bool,
    ) -> None:
        self.records = [record for record in records if record.cells]
        self.overview_size = overview_size
        self.tile_size = tile_size
        self.seed = seed
        self.training = training

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _gaussian(
        shape: tuple[int, int],
        points: list[tuple[float, float]],
        classes: list[int | None],
        sizes: list[tuple[float, float]],
        quality: list[float | None],
    ) -> dict[str, torch.Tensor]:
        height, width = shape
        center = np.zeros((1, height, width), np.float32)
        class_map = np.zeros((height, width), np.int64)
        class_valid = np.zeros((1, height, width), np.float32)
        instance_valid = np.zeros((1, height, width), np.float32)
        offset = np.zeros((2, height, width), np.float32)
        size_map = np.zeros((2, height, width), np.float32)
        quality_map = np.zeros((1, height, width), np.float32)
        quality_valid = np.zeros((1, height, width), np.float32)
        yy, xx = np.mgrid[:height, :width]
        for (x, y), class_index, (box_w, box_h), quality_value in zip(
            points, classes, sizes, quality
        ):
            ix, iy = int(np.clip(round(x), 0, width - 1)), int(np.clip(round(y), 0, height - 1))
            radius = max(1.5, min(6.0, 0.15 * math.sqrt(max(1.0, box_w * box_h))))
            gaussian = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * radius * radius))
            center[0] = np.maximum(center[0], gaussian.astype(np.float32))
            instance_valid[0, iy, ix] = 1.0
            if class_index is not None:
                class_map[iy, ix] = class_index
                class_valid[0, iy, ix] = 1.0
            offset[:, iy, ix] = (x - ix, y - iy)
            size_map[:, iy, ix] = (box_w, box_h)
            if quality_value is not None:
                quality_map[0, iy, ix] = quality_value
                quality_valid[0, iy, ix] = 1.0
        return {
            "center": torch.from_numpy(center),
            "class": torch.from_numpy(class_map),
            "class_valid": torch.from_numpy(class_valid),
            "instance_valid": torch.from_numpy(instance_valid),
            "offset": torch.from_numpy(offset),
            "size": torch.from_numpy(size_map),
            "clinical_quality": torch.from_numpy(quality_map),
            "quality_valid": torch.from_numpy(quality_valid),
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        image = read_rgb(record.image_path)
        height, width = image.shape[:2]
        rng = random.Random(self.seed + index + int(self.training) * 10_000_019)
        focal_cell = rng.choice(record.cells)
        focal_center = cell_center(focal_cell)
        tile, tile_box = square_crop(image, focal_center, self.tile_size)
        x1, y1, x2, y2 = tile_box
        tile_cells = [
            cell
            for cell in record.cells
            if x1 <= cell_center(cell)[0] < x2 and y1 <= cell_center(cell)[1] < y2
        ]
        overview_points, overview_classes, overview_sizes, overview_quality = [], [], [], []
        scale_x, scale_y = self.overview_size / width / 16.0, self.overview_size / height / 16.0
        for cell in record.cells:
            if cell.label not in DIAGNOSES and cell.label not in {"INFL", "ENDO"}:
                continue
            cx, cy = cell_center(cell)
            side = crop_side(cell)
            overview_points.append((cx * scale_x, cy * scale_y))
            overview_classes.append(
                DIAGNOSIS_TO_INDEX[cell.label] if cell.label in DIAGNOSES else None
            )
            overview_sizes.append((side * scale_x, side * scale_y))
            overview_quality.append(None)
        native_points, native_classes, native_sizes, native_quality = [], [], [], []
        native_out = self.tile_size // 8
        for cell in tile_cells:
            if cell.label not in DIAGNOSES and cell.label not in {"INFL", "ENDO"}:
                continue
            cx, cy = cell_center(cell)
            side = crop_side(cell)
            native_points.append(((cx - x1) / 8.0, (cy - y1) / 8.0))
            native_classes.append(
                DIAGNOSIS_TO_INDEX[cell.label] if cell.label in DIAGNOSES else None
            )
            native_sizes.append((side / 8.0, side / 8.0))
            negative = cell.label not in DIAGNOSES or bool(cell.confounders)
            native_quality.append(0.0 if negative else 1.0)
        return {
            "overview": image_tensor(image, self.overview_size),
            "native_tiles": image_tensor(tile, self.tile_size).unsqueeze(0),
            "tile_boxes_normalized": torch.tensor(
                [[x1 / width, y1 / height, x2 / width, y2 / height]], dtype=torch.float32
            ),
            "target": {
                "overview": self._gaussian(
                    (self.overview_size // 16, self.overview_size // 16),
                    overview_points,
                    overview_classes,
                    overview_sizes,
                    overview_quality,
                ),
                "native": {
                    key: value.unsqueeze(0)
                    for key, value in self._gaussian(
                        (native_out, native_out),
                        native_points,
                        native_classes,
                        native_sizes,
                        native_quality,
                    ).items()
                },
            },
            "record_id": record.record_id,
        }


class SegmentationDataset(Dataset[dict[str, Any]]):
    def __init__(self, records: Iterable[CytologyRecord], crop_size: int, training: bool) -> None:
        self.items = [
            (record, cell)
            for record in records
            for cell in record.cells
            if cell.metadata.get("nucleus_polygon")
        ]
        self.crop_size = crop_size
        self.training = training

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record, cell = self.items[index]
        image = read_rgb(record.image_path)
        center = cell_center(cell)
        side = crop_side(cell, self.crop_size)
        crop, (x1, y1, x2, y2) = square_crop(image, center, side)
        scale_x, scale_y = self.crop_size / crop.shape[1], self.crop_size / crop.shape[0]
        nucleus_polygon = _polygon(cell.metadata.get("nucleus_polygon"))
        cytoplasm_polygon = _polygon(cell.metadata.get("cytoplasm_polygon"))
        nucleus = np.zeros((self.crop_size, self.crop_size), np.uint8)
        cell_mask = np.zeros_like(nucleus)
        for polygon, target in ((nucleus_polygon, nucleus), (cytoplasm_polygon, cell_mask)):
            if polygon is None:
                continue
            local = polygon.copy()
            local[:, 0] = (local[:, 0] - x1) * scale_x
            local[:, 1] = (local[:, 1] - y1) * scale_y
            cv2.fillPoly(target, [np.round(local).astype(np.int32)], 1)
        if not np.any(cell_mask):
            cell_mask = nucleus.copy()
        boundary = cv2.morphologyEx(cell_mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        inside = cv2.distanceTransform(cell_mask, cv2.DIST_L2, 5)
        outside = cv2.distanceTransform(1 - cell_mask, cv2.DIST_L2, 5)
        signed = inside / max(1e-6, inside.max()) - outside / max(1e-6, outside.max())
        yy, xx = np.mgrid[: self.crop_size, : self.crop_size]
        center_local = ((center[0] - x1) * scale_x, (center[1] - y1) * scale_y)
        offset_x = (center_local[0] - xx) / self.crop_size
        offset_y = (center_local[1] - yy) / self.crop_size
        center_prior = np.exp(
            -((xx - center_local[0]) ** 2 + (yy - center_local[1]) ** 2) / (2 * 12.0**2)
        )
        return {
            "image": image_tensor(crop, self.crop_size),
            "center_prior": torch.from_numpy(center_prior[None].astype(np.float32)),
            "target": {
                "nucleus": torch.from_numpy(nucleus[None].astype(np.float32)),
                "cell": torch.from_numpy(cell_mask[None].astype(np.float32)),
                "boundary": torch.from_numpy(boundary[None].astype(np.float32)),
                "signed_distance": torch.from_numpy(signed[None].astype(np.float32)),
                "center_offset": torch.from_numpy(
                    np.stack([offset_x, offset_y]).astype(np.float32)
                ),
            },
            "record_id": record.record_id,
        }


class SemAlignDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        records: Iterable[CytologyRecord],
        roi_count: int,
        roi_size: int = 256,
        dataset_to_index: dict[str, int] | None = None,
    ) -> None:
        self.records = [record for record in records if record.diagnosis in DIAGNOSES]
        self.roi_count = roi_count
        self.roi_size = roi_size
        datasets = sorted({record.dataset for record in self.records})
        self.dataset_to_index = dataset_to_index or {name: idx for idx, name in enumerate(datasets)}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        image = read_rgb(record.image_path)
        height, width = image.shape[:2]
        cells = sorted(
            record.cells,
            key=lambda cell: (cell.reader_count, cell.agreement or 0.0, cell.annotation_id),
            reverse=True,
        )
        cell_only = record.annotation_level in {"cell_crop", "multifocus_cell"}
        if cell_only:
            centers = [(width / 2.0, height / 2.0)]
            cells = cells[:1]
        else:
            centers = [cell_center(cell) for cell in cells[: self.roi_count]]
            if len(centers) < self.roi_count:
                centers.extend(grid_centers(width, height, self.roi_count - len(centers)))
        rois, roi_mask = [], []
        phenotype = np.full(self.roi_count, -1, np.int64)
        phenotype_valid = np.zeros(self.roi_count, bool)
        evidence = np.zeros((self.roi_count, len(MORPHOLOGY_EVIDENCE)), np.float32)
        evidence_valid = np.zeros_like(evidence, bool)
        confounder = np.zeros((self.roi_count, len(CONFOUNDERS)), np.float32)
        confounder_valid = np.zeros_like(confounder, bool)
        clinical_quality = np.zeros(self.roi_count, np.float32)
        clinical_quality_valid = np.zeros(self.roi_count, bool)
        roi_diagnosis = np.zeros(self.roi_count, np.int64)
        roi_diagnosis_valid = np.zeros(self.roi_count, bool)
        for roi_index, center in enumerate(centers[: self.roi_count]):
            cell = cells[roi_index] if roi_index < len(cells) else None
            side = crop_side(cell, self.roi_size) if cell else self.roi_size * 2
            crop, _ = square_crop(image, center, side)
            rois.append(training_image_tensor(crop, self.roi_size, record.split == "train"))
            roi_mask.append(True)
            if cell and cell.phenotype in CELL_PHENOTYPES:
                phenotype[roi_index] = CELL_PHENOTYPES.index(cell.phenotype)
                phenotype_valid[roi_index] = True
            if cell:
                if cell.label in DIAGNOSES:
                    roi_diagnosis[roi_index] = DIAGNOSIS_TO_INDEX[cell.label]
                    roi_diagnosis_valid[roi_index] = True
                for name, value in cell.evidence.items():
                    if name in MORPHOLOGY_EVIDENCE and value is not None:
                        evidence[roi_index, MORPHOLOGY_EVIDENCE.index(name)] = float(value)
                        evidence_valid[roi_index, MORPHOLOGY_EVIDENCE.index(name)] = True
                for name, value in cell.confounders.items():
                    if name in CONFOUNDERS and value is not None:
                        confounder[roi_index, CONFOUNDERS.index(name)] = float(value)
                if cell.label in DIAGNOSES or cell.confounders:
                    confounder_valid[roi_index, :] = True
                    clinical_quality[roi_index] = float(
                        cell.label in DIAGNOSES and not cell.confounders
                    )
                    clinical_quality_valid[roi_index] = True
            elif cell_only and roi_index == 0:
                roi_diagnosis[roi_index] = DIAGNOSIS_TO_INDEX[str(record.diagnosis)]
                roi_diagnosis_valid[roi_index] = True
                confounder_valid[roi_index, :] = True
                clinical_quality[roi_index] = 1.0
                clinical_quality_valid[roi_index] = True
        while len(rois) < self.roi_count:
            rois.append(torch.zeros(3, self.roi_size, self.roi_size, dtype=torch.float32))
            roi_mask.append(False)
        diagnosis = DIAGNOSIS_TO_INDEX[str(record.diagnosis)]
        return {
            "rois": torch.stack(rois),
            "target": {
                "roi_mask": torch.tensor(roi_mask, dtype=torch.bool),
                "diagnosis": torch.tensor(diagnosis, dtype=torch.long),
                "binary": torch.tensor(int(diagnosis > 0), dtype=torch.long),
                "phenotype": torch.from_numpy(phenotype),
                "phenotype_valid": torch.from_numpy(phenotype_valid),
                "evidence": torch.from_numpy(evidence),
                "evidence_valid": torch.from_numpy(evidence_valid),
                "confounder": torch.from_numpy(confounder),
                "confounder_valid": torch.from_numpy(confounder_valid),
                "clinical_quality": torch.from_numpy(clinical_quality),
                "clinical_quality_valid": torch.from_numpy(clinical_quality_valid),
                "roi_diagnosis": torch.from_numpy(roi_diagnosis),
                "roi_diagnosis_valid": torch.from_numpy(roi_diagnosis_valid),
                "domain": torch.tensor(self.dataset_to_index[record.dataset], dtype=torch.long),
            },
            "record_id": record.record_id,
            "group_id": record.group_id,
        }


class DoctorROIDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        feedback_path: str | Path,
        roi_size: int = 256,
        split: str = "train",
        require_quality: bool = False,
    ) -> None:
        self.rows = [
            row
            for row in read_jsonl(feedback_path)
            if row.get("training_eligible")
            and (not require_quality or row.get("clinical_quality_target") is not None)
            and row.get("feedback_split") == split
            and row.get("roi_image_path")
            and Path(row["roi_image_path"]).exists()
        ]
        self.roi_size = roi_size
        self.training = split == "train"

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        confounder = np.zeros(len(CONFOUNDERS), np.float32)
        confounder_valid = np.zeros(len(CONFOUNDERS), np.float32)
        for name, value in (row.get("confounder_targets") or {}).items():
            if name in CONFOUNDERS:
                confounder[CONFOUNDERS.index(name)] = float(value)
        for name in row.get("confounder_valid") or []:
            if name in CONFOUNDERS:
                confounder_valid[CONFOUNDERS.index(name)] = 1.0
        evidence = np.zeros(len(MORPHOLOGY_EVIDENCE), np.float32)
        evidence_valid = np.zeros(len(MORPHOLOGY_EVIDENCE), np.float32)
        for name, value in (row.get("evidence_targets") or {}).items():
            if name in MORPHOLOGY_EVIDENCE:
                evidence[MORPHOLOGY_EVIDENCE.index(name)] = float(value)
        for name in row.get("evidence_valid") or []:
            if name in MORPHOLOGY_EVIDENCE:
                evidence_valid[MORPHOLOGY_EVIDENCE.index(name)] = 1.0
        phenotype_name = row.get("phenotype_target")
        phenotype_valid = bool(
            row.get("phenotype_valid") and phenotype_name in CELL_PHENOTYPES
        )
        quality_valid = row.get("clinical_quality_target") is not None
        return {
            "roi": training_image_tensor(
                read_rgb(row["roi_image_path"]), self.roi_size, self.training
            ),
            "target": torch.tensor(
                float(row.get("clinical_quality_target") or 0.0), dtype=torch.float32
            ),
            "target_valid": torch.tensor(quality_valid, dtype=torch.bool),
            "diagnosis": torch.tensor(DIAGNOSIS_TO_INDEX[row["diagnosis"]], dtype=torch.long),
            "diagnosis_support_target": torch.tensor(
                float(row.get("diagnosis_support_target") or 0.0), dtype=torch.float32
            ),
            "diagnosis_support_valid": torch.tensor(
                row.get("diagnosis_support_target") is not None, dtype=torch.bool
            ),
            "report_suitability_target": torch.tensor(
                float(row.get("report_suitability_target") or 0.0), dtype=torch.float32
            ),
            "report_suitability_valid": torch.tensor(
                row.get("report_suitability_target") is not None, dtype=torch.bool
            ),
            "confounder": torch.from_numpy(confounder),
            "confounder_valid": torch.from_numpy(confounder_valid),
            "phenotype": torch.tensor(
                CELL_PHENOTYPES.index(phenotype_name) if phenotype_valid else 0,
                dtype=torch.long,
            ),
            "phenotype_valid": torch.tensor(phenotype_valid, dtype=torch.bool),
            "evidence": torch.from_numpy(evidence),
            "evidence_valid": torch.from_numpy(evidence_valid),
        }


class ROIBagDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        roi_manifest: str | Path,
        split: str | Iterable[str],
        roi_count: int,
        roi_size: int = 256,
        dataset_to_index: dict[str, int] | None = None,
        weak_evidence_weight: float = 0.35,
        training: bool | None = None,
        exclude_conflict_groups: bool = False,
    ) -> None:
        split_names = {split} if isinstance(split, str) else {str(value) for value in split}
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in read_jsonl(roi_manifest):
            if row.get("split") in split_names and row.get("diagnosis") in DIAGNOSES:
                grouped.setdefault(str(row["record_id"]), []).append(row)
        if exclude_conflict_groups:
            labels_by_group: dict[str, set[str]] = {}
            for rows in grouped.values():
                group_id = str(rows[0]["group_id"])
                labels_by_group.setdefault(group_id, set()).add(str(rows[0]["diagnosis"]))
            conflicts = {
                group_id for group_id, labels in labels_by_group.items() if len(labels) > 1
            }
            grouped = {
                record_id: rows
                for record_id, rows in grouped.items()
                if str(rows[0]["group_id"]) not in conflicts
            }
        self.groups = sorted(grouped.items())
        self.roi_count = roi_count
        self.roi_size = roi_size
        self.training = bool(training) if training is not None else split_names == {"train"}
        self.weak_evidence_weight = weak_evidence_weight
        datasets = sorted({str(rows[0]["dataset"]) for _, rows in self.groups})
        self.dataset_to_index = dataset_to_index or {name: index for index, name in enumerate(datasets)}
        self.records = [
            SimpleNamespace(
                diagnosis=rows[0]["diagnosis"],
                dataset=rows[0]["dataset"],
                group_id=rows[0]["group_id"],
            )
            for _, rows in self.groups
        ]

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record_id, rows = self.groups[index]
        ranked_rows = rank_roi_rows(rows)
        if self.training and len(ranked_rows) > self.roi_count:
            anchor_count = max(1, self.roi_count // 2)
            anchors = ranked_rows[:anchor_count]
            remainder = ranked_rows[anchor_count:]
            rows = anchors + random.sample(
                remainder,
                k=min(self.roi_count - anchor_count, len(remainder)),
            )
        else:
            rows = ranked_rows[: self.roi_count]
        rois = []
        roi_mask = np.zeros(self.roi_count, bool)
        phenotype = np.full(self.roi_count, -1, np.int64)
        phenotype_valid = np.zeros(self.roi_count, bool)
        evidence = np.zeros((self.roi_count, len(MORPHOLOGY_EVIDENCE)), np.float32)
        evidence_valid = np.zeros_like(evidence, np.float32)
        confounder = np.zeros((self.roi_count, len(CONFOUNDERS)), np.float32)
        confounder_valid = np.zeros_like(confounder, np.float32)
        clinical_quality = np.zeros(self.roi_count, np.float32)
        clinical_quality_valid = np.zeros(self.roi_count, np.float32)
        roi_diagnosis = np.zeros(self.roi_count, np.int64)
        roi_diagnosis_valid = np.zeros(self.roi_count, np.float32)
        coordinates = np.zeros((self.roi_count, 2), np.float32)
        source_boxes = [
            row.get("source_box_xyxy") or row.get("locator_box_xyxy")
            for row in rows
        ]
        valid_boxes = [
            [float(value) for value in box]
            for box in source_boxes
            if isinstance(box, (list, tuple)) and len(box) == 4
        ]
        coordinate_extent_x = max(
            [max(box[0], box[2]) for box in valid_boxes] or [1.0]
        )
        coordinate_extent_y = max(
            [max(box[1], box[3]) for box in valid_boxes] or [1.0]
        )
        for roi_index, row in enumerate(rows):
            rois.append(
                training_image_tensor(
                    read_rgb(row["crop_path"]), self.roi_size, self.training
                )
            )
            roi_mask[roi_index] = True
            box = row.get("source_box_xyxy") or row.get("locator_box_xyxy")
            if isinstance(box, (list, tuple)) and len(box) == 4:
                x1, y1, x2, y2 = (float(value) for value in box)
                coordinates[roi_index] = np.clip(
                    [
                        0.5 * (x1 + x2) / max(1.0, coordinate_extent_x),
                        0.5 * (y1 + y2) / max(1.0, coordinate_extent_y),
                    ],
                    0.0,
                    1.0,
                )
            source_weight = (
                self.weak_evidence_weight
                if str(row.get("evidence_source", "")).startswith("training_NILM_calibrated")
                else 1.0
            )
            for name, value in (row.get("evidence") or {}).items():
                if name in MORPHOLOGY_EVIDENCE:
                    position = MORPHOLOGY_EVIDENCE.index(name)
                    evidence[roi_index, position] = float(value)
                    evidence_valid[roi_index, position] = source_weight
            direct_label = row.get("roi_diagnosis_label")
            if direct_label in DIAGNOSES:
                roi_diagnosis[roi_index] = DIAGNOSIS_TO_INDEX[str(direct_label)]
                roi_diagnosis_valid[roi_index] = 1.0
            if row.get("direct_confounder_valid"):
                confounder_valid[roi_index, :] = 1.0
                for name, value in (row.get("direct_confounders") or {}).items():
                    if name in CONFOUNDERS:
                        confounder[roi_index, CONFOUNDERS.index(name)] = float(value)
            direct_quality = row.get("direct_clinical_quality_target")
            if direct_quality is not None:
                clinical_quality[roi_index] = float(direct_quality)
                clinical_quality_valid[roi_index] = 1.0
        while len(rois) < self.roi_count:
            rois.append(torch.zeros(3, self.roi_size, self.roi_size, dtype=torch.float32))
        diagnosis = DIAGNOSIS_TO_INDEX[str(rows[0]["diagnosis"])]
        dataset = str(rows[0]["dataset"])
        return {
            "rois": torch.stack(rois),
            "target": {
                "roi_mask": torch.from_numpy(roi_mask),
                "diagnosis": torch.tensor(diagnosis, dtype=torch.long),
                "binary": torch.tensor(int(diagnosis > 0), dtype=torch.long),
                "phenotype": torch.from_numpy(phenotype),
                "phenotype_valid": torch.from_numpy(phenotype_valid),
                "evidence": torch.from_numpy(evidence),
                "evidence_valid": torch.from_numpy(evidence_valid),
                "confounder": torch.from_numpy(confounder),
                "confounder_valid": torch.from_numpy(confounder_valid),
                "clinical_quality": torch.from_numpy(clinical_quality),
                "clinical_quality_valid": torch.from_numpy(clinical_quality_valid),
                "roi_diagnosis": torch.from_numpy(roi_diagnosis),
                "roi_diagnosis_valid": torch.from_numpy(roi_diagnosis_valid),
                "domain": torch.tensor(self.dataset_to_index[dataset], dtype=torch.long),
            },
            "coordinates": torch.from_numpy(coordinates),
            "record_id": record_id,
            "group_id": str(rows[0]["group_id"]),
        }


def diagnosis_sampler(
    records: list[CytologyRecord],
    weights: dict[str, float],
    seed: int,
    dataset_diagnosis_weights: dict[str, dict[str, float]] | None = None,
    balance_groups: bool = False,
) -> WeightedRandomSampler:
    domain_weights = dataset_diagnosis_weights or {}
    group_counts = Counter(str(record.group_id) for record in records)
    sample_weights = [
        float(weights.get(str(record.diagnosis), 1.0))
        * float(
            domain_weights.get(str(record.dataset), {}).get(
                str(record.diagnosis), 1.0
            )
        )
        / (group_counts[str(record.group_id)] if balance_groups else 1)
        for record in records
    ]
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True, generator=generator)
