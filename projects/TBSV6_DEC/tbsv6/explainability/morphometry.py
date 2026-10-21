from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import cv2
import numpy as np
from scipy import ndimage as ndi


def _largest_component(mask: np.ndarray) -> np.ndarray:
    labels, count = ndi.label(mask)
    if count == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = ndi.sum(mask, labels, index=np.arange(1, count + 1))
    return labels == int(np.argmax(sizes) + 1)


def _perimeter(mask: np.ndarray) -> float:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return float(sum(cv2.arcLength(contour, True) for contour in contours))


def measure_morphology(
    image_rgb: np.ndarray,
    nucleus_probability: np.ndarray,
    cell_probability: np.ndarray,
    pixel_size_um: float | None = None,
) -> dict[str, float | int | bool]:
    nucleus = _largest_component(nucleus_probability >= 0.5)
    cell = _largest_component(cell_probability >= 0.45)
    if not np.any(cell):
        cell = nucleus.copy()
    nucleus_area_px = float(nucleus.sum())
    cell_area_px = float(cell.sum())
    nc_ratio = nucleus_area_px / max(1.0, cell_area_px)
    perimeter = _perimeter(nucleus)
    irregularity = perimeter * perimeter / max(1e-6, 4.0 * np.pi * nucleus_area_px)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    optical_density = -np.log((gray + 1.0) / 256.0)
    nuclear_od = float(np.mean(optical_density[nucleus])) if np.any(nucleus) else 0.0
    local_mean = cv2.GaussianBlur(optical_density, (0, 0), 2.0)
    chromatin_residual = np.abs(optical_density - local_mean)
    chromatin_coarseness = (
        float(np.mean(chromatin_residual[nucleus])) if np.any(nucleus) else 0.0
    )
    ring = cell & ~ndi.binary_dilation(nucleus, iterations=2)
    outer = ndi.binary_dilation(cell, iterations=5) & ~cell
    ring_intensity = float(np.mean(gray[ring])) if np.any(ring) else float(np.mean(gray))
    outer_intensity = float(np.mean(gray[outer])) if np.any(outer) else float(np.mean(gray))
    halo_contrast = (ring_intensity - outer_intensity) / 255.0
    nucleus_components, nucleus_count = ndi.label(nucleus_probability >= 0.5)
    component_sizes = ndi.sum(
        nucleus_probability >= 0.5,
        nucleus_components,
        index=np.arange(1, nucleus_count + 1),
    )
    meaningful_nuclei = int(np.sum(component_sizes >= max(12.0, 0.08 * max(component_sizes, default=1))))
    scale = float(pixel_size_um**2) if pixel_size_um else 1.0
    return {
        "nucleus_area_px": nucleus_area_px,
        "cell_area_px": cell_area_px,
        "nucleus_area": nucleus_area_px * scale,
        "cell_area": cell_area_px * scale,
        "nc_ratio": nc_ratio,
        "nuclear_optical_density": nuclear_od,
        "nuclear_irregularity": irregularity,
        "chromatin_coarseness": chromatin_coarseness,
        "perinuclear_halo_contrast": halo_contrast,
        "meaningful_nucleus_count": meaningful_nuclei,
        "segmentation_valid": bool(nucleus_area_px >= 12 and cell_area_px >= nucleus_area_px),
    }


def calibrate_evidence_thresholds(
    rows: Iterable[dict[str, Any]],
    reference_diagnosis: str = "NILM",
    quantile: float = 0.90,
) -> dict[str, float]:
    reference = [
        row["morphometry"]
        for row in rows
        if row.get("split") == "train"
        and row.get("diagnosis") == reference_diagnosis
        and row.get("morphometry", {}).get("segmentation_valid")
    ]
    if len(reference) < 30:
        raise RuntimeError(
            f"Evidence calibration requires at least 30 valid training {reference_diagnosis} ROIs; found {len(reference)}"
        )
    mapping = {
        "nuclear_enlargement": "nucleus_area",
        "hyperchromasia": "nuclear_optical_density",
        "high_nc_ratio": "nc_ratio",
        "irregular_nuclear_membrane": "nuclear_irregularity",
        "coarse_chromatin": "chromatin_coarseness",
        "perinuclear_halo": "perinuclear_halo_contrast",
    }
    return {
        evidence: float(np.quantile([float(row[metric]) for row in reference], quantile))
        for evidence, metric in mapping.items()
    }


def evidence_from_morphometry(
    metrics: dict[str, Any],
    thresholds: dict[str, float],
) -> dict[str, int]:
    mapping = {
        "nuclear_enlargement": "nucleus_area",
        "hyperchromasia": "nuclear_optical_density",
        "high_nc_ratio": "nc_ratio",
        "irregular_nuclear_membrane": "nuclear_irregularity",
        "coarse_chromatin": "chromatin_coarseness",
        "perinuclear_halo": "perinuclear_halo_contrast",
    }
    evidence = {
        name: int(float(metrics[metric]) >= float(thresholds[name]))
        for name, metric in mapping.items()
    }
    evidence["binucleation_multinucleation"] = int(
        int(metrics.get("meaningful_nucleus_count", 0)) >= 2
    )
    evidence["cell_crowding"] = int(float(metrics.get("local_cell_density", 0.0)) >= 0.65)
    return evidence

