#!/usr/bin/env python3
"""Fit a regularized source-aware class-bias calibrator on validation groups.

The script has no test-set argument.  It reports stratified cross-fitted
validation metrics and then fits one locked calibrator on all validation groups
for a later, separate confirmation command.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold

from tbsv6.evaluation.metrics import classification_metrics
from tbsv6.io import atomic_write_json, read_jsonl


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


def _group_validation(
    prediction_path: str | Path,
    split_manifest: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    metadata = {str(row["record_id"]): row for row in read_jsonl(split_manifest)}
    grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in read_jsonl(prediction_path):
        grouped[str(row["group_id"])].append(row)
    group_ids: list[str] = []
    targets: list[int] = []
    probabilities: list[np.ndarray] = []
    domain_names: list[str] = []
    excluded_conflicts: list[str] = []
    for group_id, rows in sorted(grouped.items()):
        labels = {int(row["target"]) for row in rows}
        if len(labels) != 1:
            excluded_conflicts.append(group_id)
            continue
        domains = {
            str(metadata[str(row["record_id"])]["dataset"])
            for row in rows
        }
        if len(domains) != 1:
            raise ValueError(f"Group {group_id} spans multiple data sources: {domains}")
        group_ids.append(group_id)
        targets.append(next(iter(labels)))
        probabilities.append(
            np.mean(
                [np.asarray(row["diagnosis_probability"], dtype=np.float64) for row in rows],
                axis=0,
            )
        )
        domain_names.append(next(iter(domains)))
    domains = sorted(set(domain_names))
    domain_to_index = {name: index for index, name in enumerate(domains)}
    return (
        np.asarray(targets, dtype=np.int64),
        np.asarray(probabilities, dtype=np.float64),
        np.asarray([domain_to_index[name] for name in domain_names], dtype=np.int64),
        domains,
        excluded_conflicts,
    )


def _fit_biases(
    log_probability: np.ndarray,
    target: np.ndarray,
    domain: np.ndarray,
    domain_count: int,
    regularization: float,
) -> np.ndarray:
    counts = np.bincount(target, minlength=log_probability.shape[1])
    class_weight = len(target) / (len(counts) * np.maximum(counts, 1))

    def objective(flat_bias: np.ndarray) -> float:
        bias = flat_bias.reshape(domain_count, log_probability.shape[1])
        probability = _softmax(log_probability + bias[domain])
        nll = -np.mean(
            class_weight[target]
            * np.log(np.clip(probability[np.arange(len(target)), target], 1e-12, 1.0))
        )
        return float(nll + float(regularization) * np.mean(bias**2))

    result = minimize(
        objective,
        np.zeros(domain_count * log_probability.shape[1], dtype=np.float64),
        method="L-BFGS-B",
    )
    if not result.success:
        raise RuntimeError(f"Calibrator optimization failed: {result.message}")
    return result.x.reshape(domain_count, log_probability.shape[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--regularization", type=float, default=0.3)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=260826)
    args = parser.parse_args()

    target, probability, domain, domains, conflicts = _group_validation(
        args.validation, args.split_manifest
    )
    log_probability = np.log(np.clip(probability, 1e-12, 1.0))
    splitter = StratifiedKFold(
        n_splits=int(args.folds), shuffle=True, random_state=int(args.seed)
    )
    cross_fitted = np.zeros_like(probability)
    for train_index, held_out_index in splitter.split(log_probability, target):
        bias = _fit_biases(
            log_probability[train_index],
            target[train_index],
            domain[train_index],
            len(domains),
            float(args.regularization),
        )
        cross_fitted[held_out_index] = _softmax(
            log_probability[held_out_index] + bias[domain[held_out_index]]
        )
    fitted_bias = _fit_biases(
        log_probability,
        target,
        domain,
        len(domains),
        float(args.regularization),
    )
    result = {
        "protocol": {
            "fit_split": "validation",
            "test_predictions_read": False,
            "evaluation": f"{int(args.folds)}-fold stratified cross-fitted validation groups",
            "regularization": float(args.regularization),
            "seed": int(args.seed),
            "class_weight": "balanced",
            "feature": "known data-source class intercept only",
        },
        "domains": domains,
        "class_biases": fitted_bias.tolist(),
        "cross_fitted_metrics": classification_metrics(target, cross_fitted),
        "support_groups": int(len(target)),
        "excluded_conflict_groups": conflicts,
        "source_validation_prediction": str(Path(args.validation).resolve()),
        "source_split_manifest": str(Path(args.split_manifest).resolve()),
    }
    atomic_write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
