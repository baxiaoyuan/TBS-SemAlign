from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed


def reconstruct_instances(
    nucleus_probability: np.ndarray,
    cell_probability: np.ndarray,
    boundary_probability: np.ndarray,
    nucleus_threshold: float = 0.55,
    cell_threshold: float = 0.45,
    min_area: int = 48,
) -> np.ndarray:
    nucleus = nucleus_probability >= nucleus_threshold
    cell = cell_probability >= cell_threshold
    cell = cv2.morphologyEx(cell.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    markers, _ = ndi.label(nucleus)
    energy = -(cell_probability - 0.75 * boundary_probability)
    instances = watershed(energy, markers=markers, mask=cell)
    output = np.zeros_like(instances, dtype=np.int32)
    next_id = 1
    for instance_id in np.unique(instances):
        if instance_id == 0:
            continue
        mask = instances == instance_id
        if int(mask.sum()) < min_area:
            continue
        output[mask] = next_id
        next_id += 1
    return output

