from __future__ import annotations

import math
from typing import Any

import numpy as np


def build_case_adapter_feature(
    case_probability: np.ndarray,
    ordinal_severity: float,
    roi_probability: np.ndarray,
    evidence_probability: np.ndarray,
    confounder_probability: np.ndarray,
    clinical_quality: np.ndarray,
) -> np.ndarray:
    """Build the fixed, morphology-facing feature vector for RIVA case calibration."""
    feature: list[float] = [
        *np.log(np.maximum(np.asarray(case_probability, dtype=np.float64), 1e-8)).tolist(),
        float(ordinal_severity),
    ]
    roi_probability = np.asarray(roi_probability, dtype=np.float64)
    for class_index in range(roi_probability.shape[1]):
        values = np.sort(roi_probability[:, class_index])[::-1]
        feature.extend(
            [
                float(values[0]),
                float(values[: min(4, len(values))].mean()),
                float(values[: min(8, len(values))].mean()),
                float(values.mean()),
                float(values.std()),
            ]
        )
    evidence_probability = np.asarray(evidence_probability, dtype=np.float64)
    confounder_probability = np.asarray(confounder_probability, dtype=np.float64)
    clinical_quality = np.asarray(clinical_quality, dtype=np.float64)
    feature.extend(evidence_probability.max(axis=0).tolist())
    feature.extend(evidence_probability.mean(axis=0).tolist())
    feature.extend(confounder_probability.max(axis=0).tolist())
    feature.extend(confounder_probability.mean(axis=0).tolist())
    feature.extend(np.quantile(clinical_quality, [0.0, 0.25, 0.5, 0.75, 1.0]).tolist())
    return np.asarray(feature, dtype=np.float64)


def build_roi_adapter_feature(
    roi_probability: np.ndarray,
    evidence_probability: np.ndarray,
    confounder_probability: np.ndarray,
    clinical_quality: float,
) -> np.ndarray:
    """Build the fixed 23-value feature vector for the cross-fit RIVA ROI head."""
    return np.concatenate(
        [
            np.asarray(roi_probability, dtype=np.float64),
            np.asarray(evidence_probability, dtype=np.float64),
            np.asarray(confounder_probability, dtype=np.float64),
            np.asarray([clinical_quality], dtype=np.float64),
        ]
    )


def linear_adapter_probability(feature: np.ndarray, adapter: dict[str, Any]) -> float:
    values = np.asarray(feature, dtype=np.float64)
    mean = np.asarray(adapter["mean"], dtype=np.float64)
    scale = np.asarray(adapter["scale"], dtype=np.float64)
    coefficient = np.asarray(adapter["coefficient"], dtype=np.float64)
    standardized = (values - mean) / np.maximum(scale, 1e-12)
    logit = float(standardized @ coefficient + float(adapter["intercept"]))
    if logit >= 0:
        return float(1.0 / (1.0 + math.exp(-logit)))
    exponential = math.exp(logit)
    return float(exponential / (1.0 + exponential))


def threshold_centered_probability(score: float, threshold: float) -> float:
    """Map the validated operating threshold to probability 0.5."""
    score = float(np.clip(score, 1e-6, 1.0 - 1e-6))
    threshold = float(np.clip(threshold, 1e-6, 1.0 - 1e-6))
    logit = math.log(score / (1.0 - score)) - math.log(threshold / (1.0 - threshold))
    return float(1.0 / (1.0 + math.exp(-logit)))


def promote_scc_probability(
    base_probability: np.ndarray,
    adapter_score: float,
    threshold: float,
) -> np.ndarray:
    """Compose NILM screening with the cross-fit SCC-vs-other positive head."""
    base = np.asarray(base_probability, dtype=np.float64)
    nilm_probability = float(base[0])
    positive_total = max(0.0, 1.0 - nilm_probability)
    scc_fraction = threshold_centered_probability(adapter_score, threshold)
    non_scc = np.maximum(base[1:3], 1e-8)
    non_scc /= non_scc.sum()
    output = np.zeros(4, dtype=np.float64)
    output[0] = nilm_probability
    output[1:3] = positive_total * (1.0 - scc_fraction) * non_scc
    output[3] = positive_total * scc_fraction
    output /= output.sum()
    return output
