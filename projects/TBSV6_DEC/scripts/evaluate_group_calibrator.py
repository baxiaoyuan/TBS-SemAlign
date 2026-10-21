#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tbsv6.evaluation.grouped import (
    aggregate_group_predictions,
    bootstrap_grouped_classification,
)
from tbsv6.evaluation.metrics import classification_metrics
from tbsv6.io import atomic_write_json, atomic_write_jsonl, read_jsonl


def _record_features(row: dict[str, Any]) -> np.ndarray:
    case_probability = np.asarray(row["diagnosis_probability"], dtype=np.float64)
    roi_probability = np.asarray(row["roi_diagnosis_probability"], dtype=np.float64)
    attention = np.asarray(row["attention"], dtype=np.float64)
    valid = min(int(row.get("valid_roi_count", len(roi_probability))), len(roi_probability))
    roi_probability = roi_probability[:valid]
    attention = attention[:valid]
    attention = attention / max(1e-12, float(attention.sum()))
    weighted_roi_probability = (roi_probability * attention[:, None]).sum(axis=0)
    maximum_roi_probability = roi_probability.max(axis=0)
    return np.concatenate(
        [
            np.log(np.clip(case_probability, 1e-8, 1.0)),
            maximum_roi_probability,
            weighted_roi_probability,
            np.asarray(row["dec_compatibility"], dtype=np.float64),
            np.asarray(row["dec_support"], dtype=np.float64),
        ]
    )


def _group_arrays(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target = np.asarray([row["target"] for row in rows], dtype=np.int64)
    probability = np.asarray(
        [row["diagnosis_probability"] for row in rows], dtype=np.float64
    )
    group_id = np.asarray([row["group_id"] for row in rows], dtype=object)
    group_target, _, kept_group_ids, _ = aggregate_group_predictions(
        target,
        probability,
        group_id,
        method="mean_probability",
        conflict_policy="exclude",
    )
    feature = np.stack([_record_features(row) for row in rows])
    group_features = []
    for kept_group_id in kept_group_ids:
        group_features.append(feature[group_id == kept_group_id].mean(axis=0))
    return group_target, np.stack(group_features), kept_group_ids


def _model(c_value: float, class_weight: str | None, seed: int):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=float(c_value),
            class_weight=class_weight,
            max_iter=5000,
            random_state=seed,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validation-fitted group evidence calibrator with nested CV selection"
    )
    parser.add_argument("--validation", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=260834)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    args = parser.parse_args()

    validation_rows = list(read_jsonl(args.validation))
    test_rows = list(read_jsonl(args.test))
    val_target, val_feature, val_groups = _group_arrays(validation_rows)
    test_target, test_feature, test_groups = _group_arrays(test_rows)

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    candidates = []
    for class_weight in (None, "balanced"):
        for c_value in (0.001, 0.01, 0.1, 1.0, 10.0):
            oof_probability = np.zeros((len(val_target), 4), dtype=np.float64)
            for train_index, holdout_index in folds.split(val_feature, val_target):
                model = _model(c_value, class_weight, args.seed)
                model.fit(val_feature[train_index], val_target[train_index])
                oof_probability[holdout_index] = model.predict_proba(
                    val_feature[holdout_index]
                )
            prediction = oof_probability.argmax(axis=1)
            candidates.append(
                {
                    "C": c_value,
                    "class_weight": class_weight or "none",
                    "macro_f1": float(
                        f1_score(val_target, prediction, average="macro", zero_division=0)
                    ),
                    "balanced_accuracy": float(
                        balanced_accuracy_score(val_target, prediction)
                    ),
                    "accuracy": float(np.mean(prediction == val_target)),
                }
            )
    selected = max(
        candidates,
        key=lambda row: (
            row["macro_f1"],
            row["balanced_accuracy"],
            row["accuracy"],
            -float(row["C"]),
            row["class_weight"] == "none",
        ),
    )
    class_weight = None if selected["class_weight"] == "none" else "balanced"
    model = _model(float(selected["C"]), class_weight, args.seed)
    model.fit(val_feature, val_target)
    test_probability = model.predict_proba(test_feature)
    metrics = classification_metrics(test_target, test_probability)
    metrics["bootstrap_ci"] = bootstrap_grouped_classification(
        test_target,
        test_probability,
        repetitions=args.bootstrap_repetitions,
        seed=args.seed,
    )
    result = {
        "protocol": {
            "training_split": "validation groups only",
            "hyperparameter_selection": "5-fold stratified validation CV",
            "evaluation_split": "held-out test groups",
            "test_used_for_selection": False,
            "features": [
                "case log-probability",
                "maximum ROI class probability",
                "attention-weighted ROI class probability",
                "DEC compatibility",
                "DEC support",
            ],
            "seed": args.seed,
        },
        "validation_candidates": candidates,
        "selected": selected,
        "test": metrics,
        "support": {
            "validation_groups": int(len(val_groups)),
            "test_groups": int(len(test_groups)),
        },
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output / "metrics.json", result)
    atomic_write_jsonl(
        output / "test_group_predictions.jsonl",
        [
            {
                "group_id": str(group_id),
                "target": int(target),
                "diagnosis_probability": probability.tolist(),
            }
            for group_id, target, probability in zip(
                test_groups, test_target, test_probability
            )
        ],
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
