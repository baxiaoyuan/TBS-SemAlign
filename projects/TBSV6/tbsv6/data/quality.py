from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(slots=True)
class QualityDecision:
    eligible: bool
    reasons: list[str]
    metrics: dict[str, float | int | bool]


def _relative_sharpness(gray: np.ndarray) -> float:
    """Measure high-frequency retention relative to a controlled reblurred image."""
    height, width = gray.shape
    scale = min(1.0, 1024.0 / max(height, width))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    source = gray.astype(np.float32)
    gx = cv2.Sobel(source, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(source, cv2.CV_32F, 0, 1, ksize=3)
    source_energy = float(np.mean(gx * gx + gy * gy))
    if source_energy <= 1e-8:
        return 0.0
    reblurred = cv2.GaussianBlur(source, (0, 0), 1.2)
    gx = cv2.Sobel(reblurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(reblurred, cv2.CV_32F, 0, 1, ksize=3)
    reblurred_energy = float(np.mean(gx * gx + gy * gy))
    return float(np.clip(1.0 - reblurred_energy / source_energy, 0.0, 1.0))


def _circle_boundary_coverage(gray: np.ndarray, x: int, y: int, radius: int) -> float:
    margin = int(np.ceil(1.3 * radius)) + 1
    if (
        x - margin < 0
        or y - margin < 0
        or x + margin >= gray.shape[1]
        or y + margin >= gray.shape[0]
    ):
        return 0.0
    angles = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
    samples = []
    for radial_scale in (0.65, 0.75, 0.92, 1.0, 1.08, 1.2, 1.3):
        xx = np.rint(x + radius * radial_scale * np.cos(angles)).astype(int)
        yy = np.rint(y + radius * radial_scale * np.sin(angles)).astype(int)
        samples.append(gray[yy, xx].astype(np.float32))
    radial = np.stack(samples)
    inner_reference = np.mean(radial[:2], axis=0)
    edge_minimum = np.min(radial[2:5], axis=0)
    edge_maximum = np.max(radial[2:5], axis=0)
    outer_reference = np.mean(radial[5:], axis=0)
    dark_edge = (edge_minimum < inner_reference - 8.0) & (
        edge_minimum < outer_reference - 8.0
    )
    bright_edge = (edge_maximum > inner_reference + 8.0) & (
        edge_maximum > outer_reference + 8.0
    )
    return max(float(np.mean(dark_edge)), float(np.mean(bright_edge)))


def _bubble_features(image_bgr: np.ndarray) -> tuple[int, float]:
    height, width = image_bgr.shape[:2]
    scale = min(1.0, 768.0 / max(height, width))
    small = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]
    gray = cv2.GaussianBlur(gray, (7, 7), 1.4)
    min_radius = max(12, min(gray.shape) // 50)
    max_radius = max(min_radius + 2, min(gray.shape) // 5)
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.4,
        minDist=max(24, min_radius * 2),
        param1=100,
        param2=42,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None:
        return 0, 0.0
    accepted_circles: list[tuple[int, int, int, float]] = []
    for x, y, radius in np.round(circles[0]).astype(int):
        inner = np.zeros(gray.shape, dtype=np.uint8)
        ring = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(inner, (x, y), max(2, int(radius * 0.65)), 255, -1)
        cv2.circle(ring, (x, y), radius, 255, max(2, int(radius * 0.12)))
        interior = gray[inner > 0]
        boundary = gray[ring > 0]
        if interior.size and boundary.size:
            low_texture = float(np.std(interior)) < 22.0
            ring_contrast = abs(float(np.mean(boundary)) - float(np.mean(interior))) > 8.0
            bright_interior = float(np.mean(interior)) >= 175.0
            low_interior_saturation = float(np.mean(saturation[inner > 0])) <= 38.0
            closed_boundary = _circle_boundary_coverage(gray, x, y, radius) >= 0.65
            if (
                low_texture
                and ring_contrast
                and bright_interior
                and low_interior_saturation
                and closed_boundary
            ):
                duplicate = any(
                    np.hypot(x - old_x, y - old_y) < 0.4 * max(radius, old_radius)
                    and abs(radius - old_radius) < 0.5 * max(radius, old_radius)
                    for old_x, old_y, old_radius, _ in accepted_circles
                )
                if not duplicate:
                    accepted_circles.append(
                        (x, y, radius, float(np.pi * (radius / scale) ** 2))
                    )
    fraction = min(
        1.0,
        sum(area for _, _, _, area in accepted_circles) / float(height * width),
    )
    return len(accepted_circles), fraction


def compute_quality_metrics_image(image: np.ndarray) -> dict[str, float | int | bool]:
    """Measure resolution, focus, exposure, stain, tissue, and air-bubble burden."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected a BGR image with shape HxWx3, received {image.shape}")
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))
    laplacian_variance = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    relative_sharpness = _relative_sharpness(gray)
    overexposed = float(np.mean(gray >= 248))
    underexposed = float(np.mean(gray <= 12))
    saturation_mean = float(np.mean(hsv[:, :, 1]))
    optical_density = -np.log((image.astype(np.float32) + 1.0) / 256.0)
    tissue_fraction = float(np.mean(np.mean(optical_density, axis=2) > 0.08))
    bubble_count, bubble_fraction = _bubble_features(image)
    return {
        "width": int(width),
        "height": int(height),
        "focus_tenengrad": tenengrad,
        "laplacian_variance": laplacian_variance,
        "relative_sharpness": relative_sharpness,
        "overexposed_fraction": overexposed,
        "underexposed_fraction": underexposed,
        "saturation_mean": saturation_mean,
        "tissue_fraction": tissue_fraction,
        "bubble_count": int(bubble_count),
        "bubble_fraction": bubble_fraction,
    }


def compute_quality_metrics(path: str | Path) -> dict[str, float | int | bool]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return compute_quality_metrics_image(image)


def apply_hard_gate(metrics: dict[str, Any], config: dict[str, Any]) -> QualityDecision:
    reasons: list[str] = []
    checks = (
        (metrics["width"] >= config["min_width"], "resolution_width"),
        (metrics["height"] >= config["min_height"], "resolution_height"),
        (
            metrics["relative_sharpness"] >= config["min_relative_sharpness"],
            "focus_relative_sharpness",
        ),
        (
            metrics["overexposed_fraction"] <= config["max_overexposed_fraction"],
            "overexposure",
        ),
        (
            metrics["underexposed_fraction"] <= config["max_underexposed_fraction"],
            "underexposure",
        ),
        (metrics["tissue_fraction"] >= config["min_tissue_fraction"], "tissue_fraction"),
        (metrics["saturation_mean"] >= config["min_saturation_mean"], "stain_saturation"),
        (metrics["bubble_fraction"] <= config["max_bubble_fraction"], "air_bubble_area"),
        (metrics["bubble_count"] <= config["max_bubble_count"], "air_bubble_count"),
    )
    reasons.extend(reason for passed, reason in checks if not passed)
    return QualityDecision(eligible=len(reasons) == 0, reasons=reasons, metrics=dict(metrics))
