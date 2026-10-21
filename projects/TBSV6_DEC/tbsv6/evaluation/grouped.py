from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np

from tbsv6.evaluation.metrics import classification_metrics


def aggregate_group_predictions(
    targets: Sequence[int] | np.ndarray,
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    group_ids: Sequence[str] | np.ndarray,
    *,
    method: str = "mean_probability",
    conflict_policy: str = "exclude",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Aggregate repeated records into leakage-safe source groups.

    Conflicting labels are never silently resolved. The default excludes them and
    reports their identifiers; ``majority`` and ``max_severity`` are available
    only for explicitly declared sensitivity analyses.
    """
    y = np.asarray(targets, dtype=np.int64)
    probability = np.asarray(probabilities, dtype=np.float64)
    groups = np.asarray(group_ids, dtype=object)
    if len(y) != len(probability) or len(y) != len(groups):
        raise ValueError("targets, probabilities, and group_ids must have equal length")
    if probability.ndim != 2:
        raise ValueError("probabilities must have shape [records, classes]")
    if method not in {"mean_probability", "geometric_mean", "median_probability", "max_confidence"}:
        raise ValueError(f"Unsupported aggregation method: {method}")
    if conflict_policy not in {"exclude", "majority", "max_severity"}:
        raise ValueError(f"Unsupported conflict policy: {conflict_policy}")

    index_by_group: dict[str, list[int]] = defaultdict(list)
    for index, group_id in enumerate(groups.tolist()):
        index_by_group[str(group_id)].append(index)

    grouped_targets: list[int] = []
    grouped_probabilities: list[np.ndarray] = []
    kept_group_ids: list[str] = []
    conflicts: list[dict[str, Any]] = []
    group_sizes: list[int] = []
    for group_id in sorted(index_by_group):
        indices = np.asarray(index_by_group[group_id], dtype=np.int64)
        labels = y[indices]
        counts = Counter(labels.tolist())
        if len(counts) > 1:
            conflicts.append(
                {
                    "group_id": group_id,
                    "label_counts": {str(key): int(value) for key, value in sorted(counts.items())},
                    "record_count": int(len(indices)),
                }
            )
            if conflict_policy == "exclude":
                continue
        if conflict_policy == "max_severity":
            target = int(labels.max())
        else:
            # Tie-breaking is deterministic and favors the lower-severity class.
            target = int(sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0])

        values = probability[indices]
        if method == "mean_probability":
            aggregated = values.mean(axis=0)
        elif method == "geometric_mean":
            aggregated = np.exp(np.log(np.clip(values, 1e-12, 1.0)).mean(axis=0))
        elif method == "median_probability":
            aggregated = np.median(values, axis=0)
        else:
            aggregated = values[np.max(values, axis=1).argmax()]
        aggregated = aggregated / max(1e-12, float(aggregated.sum()))
        grouped_targets.append(target)
        grouped_probabilities.append(aggregated)
        kept_group_ids.append(group_id)
        group_sizes.append(int(len(indices)))

    audit = {
        "input_records": int(len(y)),
        "input_groups": int(len(index_by_group)),
        "evaluated_groups": int(len(kept_group_ids)),
        "excluded_conflict_groups": int(
            len(conflicts) if conflict_policy == "exclude" else 0
        ),
        "conflict_policy": conflict_policy,
        "aggregation_method": method,
        "conflicts": conflicts,
        "group_size_min": int(min(group_sizes)) if group_sizes else 0,
        "group_size_median": float(np.median(group_sizes)) if group_sizes else 0.0,
        "group_size_max": int(max(group_sizes)) if group_sizes else 0,
    }
    class_count = probability.shape[1]
    grouped_array = (
        np.stack(grouped_probabilities)
        if grouped_probabilities
        else np.empty((0, class_count), dtype=np.float64)
    )
    return (
        np.asarray(grouped_targets, dtype=np.int64),
        grouped_array,
        np.asarray(kept_group_ids, dtype=object),
        audit,
    )


def aggregate_group_predictions_positive_mil(
    targets: Sequence[int] | np.ndarray,
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    positive_probabilities: Sequence[float] | np.ndarray,
    group_ids: Sequence[str] | np.ndarray,
    *,
    conflict_policy: str = "exclude",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Aggregate repeated records with a fixed positive-evidence MIL rule.

    A single-record group retains its diagnosis probability unchanged. For a
    multi-record group, the screening probability is the maximum positive
    probability across records, while positive subtype probabilities are
    averaged with the record-level positive probability as weight. This encodes
    the clinical rule that one convincing positive field can make a multi-field
    specimen positive without perturbing ordinary single-record cases.
    """
    y = np.asarray(targets, dtype=np.int64)
    probability = np.asarray(probabilities, dtype=np.float64)
    positive = np.asarray(positive_probabilities, dtype=np.float64)
    groups = np.asarray(group_ids, dtype=object)
    if len(y) != len(probability) or len(y) != len(positive) or len(y) != len(groups):
        raise ValueError(
            "targets, probabilities, positive_probabilities, and group_ids must have equal length"
        )
    if probability.ndim != 2 or probability.shape[1] < 2:
        raise ValueError("probabilities must have shape [records, classes] with at least two classes")
    if positive.ndim != 1:
        raise ValueError("positive_probabilities must have shape [records]")
    if np.any((positive < 0.0) | (positive > 1.0)):
        raise ValueError("positive_probabilities must be within [0, 1]")
    if conflict_policy not in {"exclude", "majority", "max_severity"}:
        raise ValueError(f"Unsupported conflict policy: {conflict_policy}")

    index_by_group: dict[str, list[int]] = defaultdict(list)
    for index, group_id in enumerate(groups.tolist()):
        index_by_group[str(group_id)].append(index)

    grouped_targets: list[int] = []
    grouped_probabilities: list[np.ndarray] = []
    kept_group_ids: list[str] = []
    conflicts: list[dict[str, Any]] = []
    group_sizes: list[int] = []
    for group_id in sorted(index_by_group):
        indices = np.asarray(index_by_group[group_id], dtype=np.int64)
        labels = y[indices]
        counts = Counter(labels.tolist())
        if len(counts) > 1:
            conflicts.append(
                {
                    "group_id": group_id,
                    "label_counts": {str(key): int(value) for key, value in sorted(counts.items())},
                    "record_count": int(len(indices)),
                }
            )
            if conflict_policy == "exclude":
                continue
        target = (
            int(labels.max())
            if conflict_policy == "max_severity"
            else int(sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0])
        )

        values = probability[indices]
        if len(indices) == 1:
            aggregated = values[0]
        else:
            screening_probability = float(positive[indices].max())
            subtype = values[:, 1:]
            subtype = subtype / np.maximum(subtype.sum(axis=1, keepdims=True), 1e-12)
            subtype = np.average(
                subtype,
                axis=0,
                weights=np.maximum(positive[indices], 1e-6),
            )
            aggregated = np.concatenate(
                ([1.0 - screening_probability], screening_probability * subtype)
            )
        aggregated = aggregated / max(1e-12, float(aggregated.sum()))
        grouped_targets.append(target)
        grouped_probabilities.append(aggregated)
        kept_group_ids.append(group_id)
        group_sizes.append(int(len(indices)))

    audit = {
        "input_records": int(len(y)),
        "input_groups": int(len(index_by_group)),
        "evaluated_groups": int(len(kept_group_ids)),
        "excluded_conflict_groups": int(
            len(conflicts) if conflict_policy == "exclude" else 0
        ),
        "conflict_policy": conflict_policy,
        "aggregation_method": "single_record_identity_positive_mil",
        "multi_record_screening": "maximum_positive_probability",
        "multi_record_subtype": "positive_probability_weighted_mean",
        "conflicts": conflicts,
        "group_size_min": int(min(group_sizes)) if group_sizes else 0,
        "group_size_median": float(np.median(group_sizes)) if group_sizes else 0.0,
        "group_size_max": int(max(group_sizes)) if group_sizes else 0,
    }
    class_count = probability.shape[1]
    grouped_array = (
        np.stack(grouped_probabilities)
        if grouped_probabilities
        else np.empty((0, class_count), dtype=np.float64)
    )
    return (
        np.asarray(grouped_targets, dtype=np.int64),
        grouped_array,
        np.asarray(kept_group_ids, dtype=object),
        audit,
    )


def grouped_classification_metrics(
    targets: Sequence[int] | np.ndarray,
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    group_ids: Sequence[str] | np.ndarray,
    *,
    method: str = "mean_probability",
    conflict_policy: str = "exclude",
) -> tuple[dict[str, float], dict[str, Any]]:
    grouped_target, grouped_probability, _, audit = aggregate_group_predictions(
        targets,
        probabilities,
        group_ids,
        method=method,
        conflict_policy=conflict_policy,
    )
    if len(grouped_target) == 0:
        raise ValueError("No evaluable groups remain after applying the conflict policy")
    return classification_metrics(grouped_target, grouped_probability), audit


def bootstrap_grouped_classification(
    grouped_targets: np.ndarray,
    grouped_probabilities: np.ndarray,
    *,
    repetitions: int = 2000,
    confidence: float = 0.95,
    seed: int = 260826,
) -> dict[str, dict[str, float]]:
    """Percentile bootstrap CIs over already independent groups."""
    targets = np.asarray(grouped_targets, dtype=np.int64)
    probabilities = np.asarray(grouped_probabilities, dtype=np.float64)
    if len(targets) == 0:
        raise ValueError("At least one group is required for bootstrap evaluation")
    point = classification_metrics(targets, probabilities)
    metric_names = ("accuracy", "balanced_accuracy", "macro_f1", "macro_recall", "macro_auroc")
    samples = {name: [] for name in metric_names}
    rng = np.random.default_rng(seed)
    for _ in range(int(repetitions)):
        indices = rng.integers(0, len(targets), size=len(targets))
        result = classification_metrics(targets[indices], probabilities[indices])
        for name in metric_names:
            if np.isfinite(result[name]):
                samples[name].append(float(result[name]))
    alpha = (1.0 - float(confidence)) / 2.0
    return {
        name: {
            "point": float(point[name]),
            "lower": float(np.quantile(values, alpha)) if values else float("nan"),
            "upper": float(np.quantile(values, 1.0 - alpha)) if values else float("nan"),
        }
        for name, values in samples.items()
    }
