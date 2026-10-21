from __future__ import annotations

import cv2
import numpy as np

from tbsv6.data.quality import _bubble_features, compute_quality_metrics_image


def test_relative_sharpness_decreases_after_controlled_blur() -> None:
    image = np.full((512, 512, 3), 235, np.uint8)
    for position in range(32, 480, 32):
        cv2.line(image, (position, 16), (position, 496), (60, 80, 120), 3)
        cv2.line(image, (16, position), (496, position), (60, 80, 120), 3)
    blurred = cv2.GaussianBlur(image, (0, 0), 2.0)

    sharp_score = float(compute_quality_metrics_image(image)["relative_sharpness"])
    blurred_score = float(compute_quality_metrics_image(blurred)["relative_sharpness"])

    assert sharp_score > 0.22
    assert sharp_score > blurred_score + 0.15


def test_bubble_detector_requires_a_closed_refractile_boundary() -> None:
    scattered = np.full((512, 512, 3), 235, np.uint8)
    for x, y in ((90, 110), (180, 340), (310, 150), (420, 390), (380, 260)):
        cv2.ellipse(scattered, (x, y), (18, 11), 25, 0, 360, (80, 65, 90), -1)
    assert _bubble_features(scattered)[0] == 0

    bubble = np.full((512, 512, 3), 235, np.uint8)
    cv2.circle(bubble, (256, 256), 92, (70, 70, 70), 10)
    cv2.circle(bubble, (256, 256), 82, (242, 242, 242), -1)
    count, fraction = _bubble_features(bubble)
    assert count == 1
    assert fraction > 0.0
