from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot

import numpy as np


@dataclass(slots=True)
class ROICandidate:
    roi_id: str
    source_image_id: str
    box_xyxy: tuple[float, float, float, float]
    score: float
    diagnosis: str
    clinical_quality: float
    confounder_probability: float
    embedding: np.ndarray | None = None
    source_path: str | None = None
    diagnosis_label_source: str = "model_prediction"
    confounders: dict[str, int | None] = field(default_factory=dict)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box_xyxy
        return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def box_iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def cosine_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator > 0 else 0.0


def select_distinct_rois(
    candidates: list[ROICandidate],
    count: int,
    image_size: tuple[int, int],
    max_iou: float = 0.15,
    min_center_distance_fraction: float = 0.20,
    max_cosine_similarity: float = 0.96,
) -> list[ROICandidate]:
    """Select traceable ROIs while rejecting coordinate and visual duplicates."""
    width, height = image_size
    min_distance = min(width, height) * min_center_distance_fraction
    ranked = sorted(
        candidates,
        key=lambda item: (
            item.score * item.clinical_quality * (1.0 - item.confounder_probability),
            item.roi_id,
        ),
        reverse=True,
    )
    selected: list[ROICandidate] = []
    seen_ids: set[tuple[str, str]] = set()
    for candidate in ranked:
        identity = (candidate.source_image_id, candidate.roi_id)
        if identity in seen_ids:
            continue
        duplicate = False
        for existing in selected:
            if candidate.source_image_id != existing.source_image_id:
                continue
            distance = hypot(
                candidate.center[0] - existing.center[0],
                candidate.center[1] - existing.center[1],
            )
            if (
                box_iou(candidate.box_xyxy, existing.box_xyxy) > max_iou
                or distance < min_distance
                or cosine_similarity(candidate.embedding, existing.embedding) > max_cosine_similarity
            ):
                duplicate = True
                break
        if duplicate:
            continue
        selected.append(candidate)
        seen_ids.add(identity)
        if len(selected) == count:
            break
    return selected
