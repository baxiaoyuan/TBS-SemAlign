from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import confusion_matrix

from tbsv6.evaluation.metrics import calibration_metrics, classification_metrics


def validate_probability_table(
    targets: Sequence[int] | np.ndarray,
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    *,
    class_count: int | None = None,
    row_sum_tolerance: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate a labelled probability table without silently repairing it."""
    y_true = np.asarray(targets, dtype=np.int64)
    probability = np.asarray(probabilities, dtype=np.float64)
    if y_true.ndim != 1 or probability.ndim != 2:
        raise ValueError("Expected 1-D targets and 2-D probabilities")
    if len(y_true) != len(probability) or len(y_true) == 0:
        raise ValueError("Targets and probabilities must be non-empty and aligned")
    if class_count is not None and probability.shape[1] != int(class_count):
        raise ValueError(
            f"Expected {int(class_count)} probability columns, got {probability.shape[1]}"
        )
    if not np.all(np.isfinite(probability)):
        raise ValueError("Probabilities must all be finite")
    if np.any(probability < 0.0) or np.any(probability > 1.0):
        raise ValueError("Probabilities must be within [0, 1]")
    row_sums = probability.sum(axis=1)
    if not np.allclose(row_sums, 1.0, rtol=0.0, atol=float(row_sum_tolerance)):
        maximum_error = float(np.max(np.abs(row_sums - 1.0)))
        raise ValueError(
            "Probability rows must sum to one; "
            f"maximum absolute error was {maximum_error:.6g}"
        )
    if np.any(y_true < 0) or np.any(y_true >= probability.shape[1]):
        raise ValueError("Targets must index the probability columns")
    return y_true, probability


def temperature_scale(
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    temperature: float,
) -> np.ndarray:
    """Apply scalar temperature scaling to already-normalized probabilities."""
    probability = np.asarray(probabilities, dtype=np.float64)
    if probability.ndim != 2 or probability.shape[0] == 0:
        raise ValueError("Probabilities must have shape [samples, classes]")
    if not np.isfinite(temperature) or float(temperature) <= 0.0:
        raise ValueError("temperature must be finite and positive")
    if not np.all(np.isfinite(probability)) or np.any(probability < 0.0):
        raise ValueError("Probabilities must be finite and non-negative")
    logits = np.log(np.clip(probability, 1e-12, 1.0)) / float(temperature)
    logits -= logits.max(axis=1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / scaled.sum(axis=1, keepdims=True)


def fit_temperature_scaler(
    targets: Sequence[int] | np.ndarray,
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    *,
    minimum: float = 0.05,
    maximum: float = 20.0,
) -> dict[str, Any]:
    """Fit one temperature by validation-set multiclass NLL only.

    Optimizing log-temperature keeps the domain positive. There is no random
    component, class-specific bias, or evaluation-set selection in this fit.
    """
    y_true, probability = validate_probability_table(targets, probabilities)
    if not 0.0 < float(minimum) < float(maximum):
        raise ValueError("Expected 0 < minimum < maximum for temperature bounds")

    def objective(log_temperature: float) -> float:
        scaled = temperature_scale(probability, float(np.exp(log_temperature)))
        true_probability = scaled[np.arange(len(y_true)), y_true]
        return float(-np.mean(np.log(np.clip(true_probability, 1e-12, 1.0))))

    result = minimize_scalar(
        objective,
        bounds=(float(np.log(minimum)), float(np.log(maximum))),
        method="bounded",
        options={"xatol": 1e-12, "maxiter": 1000},
    )
    if not bool(result.success) or not np.isfinite(result.fun):
        raise RuntimeError(f"Temperature fitting failed: {result.message}")
    temperature = float(np.exp(float(result.x)))
    before = calibration_metrics(y_true, probability, bins=15)
    after_probability = temperature_scale(probability, temperature)
    after = calibration_metrics(y_true, after_probability, bins=15)
    return {
        "method": "scalar_temperature_scaling",
        "selection_objective": "multiclass_nll",
        "temperature": temperature,
        "bounds": {"minimum": float(minimum), "maximum": float(maximum)},
        "optimizer": "scipy.optimize.minimize_scalar_bounded_log_temperature",
        "optimizer_success": True,
        "optimizer_iterations": int(result.nfev),
        "validation_before": before,
        "validation_after": after,
    }


def reliability_diagram_data(
    targets: Sequence[int] | np.ndarray,
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    *,
    bins: int = 15,
    class_index: int | None = None,
) -> dict[str, Any]:
    """Return equal-width top-label or one-vs-rest reliability-bin data."""
    if int(bins) <= 0:
        raise ValueError("bins must be positive")
    y_true, probability = validate_probability_table(targets, probabilities)
    if class_index is None:
        prediction = probability.argmax(axis=1)
        confidence = probability.max(axis=1)
        outcome = (prediction == y_true).astype(np.float64)
        mode = "top_label"
    else:
        if not 0 <= int(class_index) < probability.shape[1]:
            raise ValueError("class_index is outside the probability columns")
        confidence = probability[:, int(class_index)]
        outcome = (y_true == int(class_index)).astype(np.float64)
        mode = "one_vs_rest"

    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    # Keep this identical to ``calibration_metrics``; clipping assigns confidence==1
    # to the final bin without floating-point edge discrepancies from linspace.
    indices = np.minimum((confidence * int(bins)).astype(np.int64), int(bins) - 1)
    rows: list[dict[str, Any]] = []
    ece = 0.0
    for index in range(int(bins)):
        selected = indices == index
        count = int(selected.sum())
        if count:
            mean_confidence = float(np.mean(confidence[selected]))
            observed_frequency = float(np.mean(outcome[selected]))
            absolute_gap = abs(observed_frequency - mean_confidence)
            contribution = (count / len(y_true)) * absolute_gap
            ece += contribution
        else:
            mean_confidence = None
            observed_frequency = None
            absolute_gap = None
            contribution = 0.0
        rows.append(
            {
                "bin_index": index,
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "upper_inclusive": index == int(bins) - 1,
                "count": count,
                "mean_confidence": mean_confidence,
                "observed_frequency": observed_frequency,
                "absolute_gap": absolute_gap,
                "ece_contribution": float(contribution),
            }
        )
    return {
        "mode": mode,
        "class_index": None if class_index is None else int(class_index),
        "bins": int(bins),
        "binning": "equal_width_[lower,upper)_last_closed",
        "support": int(len(y_true)),
        "ece": float(ece),
        "rows": rows,
    }


def confusion_matrix_data(
    targets: Sequence[int] | np.ndarray,
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Return count/row-normalized matrices and per-class operating statistics."""
    y_true, probability = validate_probability_table(
        targets, probabilities, class_count=len(class_names)
    )
    prediction = probability.argmax(axis=1)
    counts = confusion_matrix(y_true, prediction, labels=np.arange(len(class_names)))
    support = counts.sum(axis=1)
    row_normalized = np.divide(
        counts,
        support[:, None],
        out=np.zeros_like(counts, dtype=np.float64),
        where=support[:, None] > 0,
    )
    per_class = []
    for index, name in enumerate(class_names):
        true_positive = int(counts[index, index])
        false_negative = int(support[index] - true_positive)
        predicted_support = int(counts[:, index].sum())
        false_positive = int(predicted_support - true_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        precision = true_positive / max(1, true_positive + false_positive)
        f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
        per_class.append(
            {
                "class_index": index,
                "class_name": str(name),
                "support": int(support[index]),
                "predicted_support": predicted_support,
                "true_positive": true_positive,
                "false_negative": false_negative,
                "false_positive": false_positive,
                "recall": float(recall),
                "precision": float(precision),
                "f1": float(f1),
            }
        )
    return {
        "class_names": [str(value) for value in class_names],
        "decision_rule": "argmax_after_locked_calibration",
        "counts": counts.astype(int).tolist(),
        "row_normalized": row_normalized.tolist(),
        "per_class": per_class,
    }


def diagnostic_metrics(
    targets: Sequence[int] | np.ndarray,
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    *,
    bins: int = 15,
) -> dict[str, float]:
    y_true, probability = validate_probability_table(targets, probabilities)
    return {
        **classification_metrics(y_true, probability),
        **calibration_metrics(y_true, probability, bins=int(bins)),
    }


def plot_reliability_diagram(
    targets: Sequence[int] | np.ndarray,
    raw_probabilities: Sequence[Sequence[float]] | np.ndarray,
    calibrated_probabilities: Sequence[Sequence[float]] | np.ndarray,
    output: str,
    *,
    bins: int = 15,
    highlighted_class_index: int = 1,
    highlighted_class_name: str = "LSIL",
    title: str = "Calibration reliability",
) -> None:
    """Render top-label and highlighted-class reliability without GUI state."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y_true, raw = validate_probability_table(targets, raw_probabilities)
    _, calibrated = validate_probability_table(targets, calibrated_probabilities)
    panels = [
        (
            "Top-label reliability",
            reliability_diagram_data(y_true, raw, bins=bins),
            reliability_diagram_data(y_true, calibrated, bins=bins),
        ),
        (
            f"{highlighted_class_name} one-vs-rest reliability",
            reliability_diagram_data(
                y_true, raw, bins=bins, class_index=highlighted_class_index
            ),
            reliability_diagram_data(
                y_true, calibrated, bins=bins, class_index=highlighted_class_index
            ),
        ),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), constrained_layout=True)
    colors = {"Raw": "#5b6f9f", "Temperature-scaled": "#d97706"}
    for axis, (panel_title, raw_data, calibrated_data) in zip(axes, panels):
        axis.plot([0, 1], [0, 1], linestyle="--", color="#777777", linewidth=1)
        for label, data in (("Raw", raw_data), ("Temperature-scaled", calibrated_data)):
            rows = [row for row in data["rows"] if row["count"] > 0]
            axis.plot(
                [float(row["mean_confidence"]) for row in rows],
                [float(row["observed_frequency"]) for row in rows],
                marker="o",
                markersize=4,
                linewidth=1.8,
                color=colors[label],
                label=f"{label} (ECE={100.0 * float(data['ece']):.2f}%)",
            )
        axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability", ylabel="Observed frequency")
        axis.set_title(panel_title, fontweight="bold" if highlighted_class_name in panel_title else None)
        axis.grid(alpha=0.2)
        axis.legend(loc="upper left", fontsize=8)
    figure.suptitle(title, fontsize=13)
    figure.savefig(output, dpi=180, metadata={"Software": "TBSV6 locked evaluator"})
    plt.close(figure)


def plot_confusion_matrix(
    matrix: dict[str, Any],
    output: str,
    *,
    highlighted_class_index: int = 1,
    title: str = "Per-class confusion matrix",
) -> None:
    """Render count and row-normalized matrices, visually marking LSIL."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    names = [str(value) for value in matrix["class_names"]]
    counts = np.asarray(matrix["counts"], dtype=np.int64)
    normalized = np.asarray(matrix["row_normalized"], dtype=np.float64)
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), constrained_layout=True)
    for axis, values, panel_title, value_format in (
        (axes[0], counts, "Counts", "d"),
        (axes[1], normalized, "Row-normalized", ".2f"),
    ):
        image = axis.imshow(values, cmap="Blues", vmin=0.0)
        axis.set_xticks(np.arange(len(names)), names, rotation=30, ha="right")
        axis.set_yticks(np.arange(len(names)), names)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_title(panel_title)
        cutoff = float(values.max()) * 0.55 if values.size else 0.0
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                value = values[row, column]
                label = format(int(value), value_format) if value_format == "d" else format(float(value), value_format)
                axis.text(
                    column,
                    row,
                    label,
                    ha="center",
                    va="center",
                    color="white" if float(value) > cutoff else "#111111",
                    fontsize=9,
                )
        index = int(highlighted_class_index)
        axis.add_patch(Rectangle((-0.5, index - 0.5), len(names), 1, fill=False, edgecolor="#d97706", linewidth=2))
        axis.add_patch(Rectangle((index - 0.5, -0.5), 1, len(names), fill=False, edgecolor="#d97706", linewidth=2))
        axis.get_xticklabels()[index].set_color("#b45309")
        axis.get_yticklabels()[index].set_color("#b45309")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle(title, fontsize=13)
    figure.savefig(output, dpi=180, metadata={"Software": "TBSV6 locked evaluator"})
    plt.close(figure)
