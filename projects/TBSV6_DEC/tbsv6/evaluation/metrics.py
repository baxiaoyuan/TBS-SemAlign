from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import ndimage as ndi
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    prediction = probabilities.argmax(axis=1)
    one_hot = np.eye(probabilities.shape[1], dtype=np.float32)[y_true]
    result = {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "macro_f1": float(f1_score(y_true, prediction, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, prediction, average="macro", zero_division=0)),
    }
    try:
        result["macro_auroc"] = float(
            roc_auc_score(one_hot, probabilities, average="macro", multi_class="ovr")
        )
    except ValueError:
        result["macro_auroc"] = float("nan")
    for class_index in range(probabilities.shape[1]):
        result[f"class_{class_index}_recall"] = float(
            recall_score(y_true == class_index, prediction == class_index, zero_division=0)
        )
        result[f"class_{class_index}_f1"] = float(
            f1_score(y_true == class_index, prediction == class_index, zero_division=0)
        )
    return result


def binary_screening_metrics(y_true_four: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    true_positive = y_true_four > 0
    positive_probability = probabilities[:, 1:].sum(axis=1)
    predicted_positive = positive_probability >= 0.5
    tp = int(np.sum(true_positive & predicted_positive))
    tn = int(np.sum(~true_positive & ~predicted_positive))
    fp = int(np.sum(~true_positive & predicted_positive))
    fn = int(np.sum(true_positive & ~predicted_positive))
    return {
        "sensitivity": tp / max(1, tp + fn),
        "specificity": tn / max(1, tn + fp),
        "binary_accuracy": (tp + tn) / max(1, tp + tn + fp + fn),
        "binary_auroc": float(roc_auc_score(true_positive.astype(int), positive_probability)),
    }


def calibration_metrics(
    y_true: np.ndarray, probabilities: np.ndarray, bins: int = 15
) -> dict[str, float]:
    """Return multiclass Brier score, negative log-likelihood, and top-label ECE.

    The Brier score is the unscaled sum over classes (range 0--2). ECE uses
    equal-width confidence bins and the maximum class probability.
    """
    if bins <= 0:
        raise ValueError("bins must be positive")
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or len(y_true) != len(probabilities):
        raise ValueError("Expected aligned 1-D targets and 2-D probabilities")
    one_hot = np.eye(probabilities.shape[1], dtype=np.float64)[y_true]
    brier = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
    true_probability = probabilities[np.arange(len(y_true)), y_true]
    nll = float(-np.mean(np.log(np.clip(true_probability, 1e-12, 1.0))))
    prediction = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = prediction == y_true
    bin_index = np.minimum((confidence * bins).astype(np.int64), bins - 1)
    ece = 0.0
    for index in range(bins):
        selected = bin_index == index
        if not np.any(selected):
            continue
        ece += float(np.mean(selected)) * abs(
            float(np.mean(correct[selected])) - float(np.mean(confidence[selected]))
        )
    return {
        "multiclass_brier": brier,
        "multiclass_nll": nll,
        f"top_label_ece_{bins}bin": ece,
    }


def dice_iou(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    prediction = prediction.astype(bool)
    target = target.astype(bool)
    intersection = int(np.sum(prediction & target))
    union = int(np.sum(prediction | target))
    return {
        "dice": (2 * intersection) / max(1, int(prediction.sum()) + int(target.sum())),
        "iou": intersection / max(1, union),
    }


def boundary_f1(prediction: np.ndarray, target: np.ndarray, tolerance: int = 2) -> float:
    structure = np.ones((3, 3), dtype=bool)
    p = prediction.astype(bool)
    t = target.astype(bool)
    p_boundary = p ^ ndi.binary_erosion(p, structure=structure)
    t_boundary = t ^ ndi.binary_erosion(t, structure=structure)
    p_match = p_boundary & ndi.binary_dilation(t_boundary, iterations=tolerance)
    t_match = t_boundary & ndi.binary_dilation(p_boundary, iterations=tolerance)
    precision = p_match.sum() / max(1, p_boundary.sum())
    recall = t_match.sum() / max(1, t_boundary.sum())
    return float(2 * precision * recall / max(1e-12, precision + recall))


def grouped_bootstrap_ci(
    group_ids: np.ndarray,
    metric: Callable[[np.ndarray], float],
    repetitions: int = 2000,
    confidence: float = 0.95,
    seed: int = 260826,
) -> tuple[float, float, float]:
    unique = np.unique(group_ids)
    rng = np.random.default_rng(seed)
    point = float(metric(np.arange(len(group_ids))))
    samples: list[float] = []
    index_by_group = {group: np.flatnonzero(group_ids == group) for group in unique}
    for _ in range(repetitions):
        sampled_groups = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([index_by_group[group] for group in sampled_groups])
        samples.append(float(metric(indices)))
    alpha = (1.0 - confidence) / 2.0
    return point, float(np.quantile(samples, alpha)), float(np.quantile(samples, 1.0 - alpha))
