#!/usr/bin/env python3
"""Summarize validation-only DEC reweighting runs without reading test data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np


SEEDS = (260830, 260831, 260832)
ARRAY_FIELDS = (
    "diagnosis_probability",
    "dec_support",
    "dec_sufficiency",
    "dec_contradiction",
    "dec_compatibility",
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def rows(path: Path) -> list[dict[str, Any]]:
    result = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not result or {str(row.get("split")) for row in result} != {"val"}:
        raise RuntimeError(f"Expected non-empty validation predictions: {path}")
    return result


def aggregate(items: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in items:
        grouped[str(row["group_id"])].append(row)
    valid = []
    for group_id in sorted(grouped):
        group_rows = grouped[group_id]
        targets = {int(row["target"]) for row in group_rows}
        if len(targets) == 1:
            valid.append((group_id, next(iter(targets)), group_rows))
    if not valid:
        raise RuntimeError("No evaluable validation groups")
    output: dict[str, np.ndarray] = {
        "group_id": np.asarray([entry[0] for entry in valid], dtype=object),
        "target": np.asarray([entry[1] for entry in valid], dtype=np.int64),
    }
    for field in ARRAY_FIELDS:
        matrix = []
        for _, _, group_rows in valid:
            values = np.asarray([row[field] for row in group_rows], dtype=np.float64)
            if values.ndim != 2 or values.shape[1] != 4 or not np.all(np.isfinite(values)):
                raise RuntimeError(f"Invalid {field}")
            matrix.append(values.mean(axis=0))
        output[field] = np.stack(matrix)
    probability = output["diagnosis_probability"]
    probability /= probability.sum(axis=1, keepdims=True)
    return output


def macro_f1(target: np.ndarray, predicted: np.ndarray) -> float:
    values = []
    for label in range(4):
        true_positive = int(np.sum((target == label) & (predicted == label)))
        false_positive = int(np.sum((target != label) & (predicted == label)))
        false_negative = int(np.sum((target == label) & (predicted != label)))
        denominator = 2 * true_positive + false_positive + false_negative
        values.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(values))


def summarize_one(prediction: Path, checkpoint: Path) -> dict[str, Any]:
    if not prediction.is_file() or not checkpoint.is_file():
        raise FileNotFoundError(f"Missing prediction/checkpoint: {prediction}, {checkpoint}")
    checkpoint_sha = digest(checkpoint)
    items = rows(prediction)
    row_checkpoint_sha = {str(row.get("checkpoint_sha256", "")) for row in items}
    if row_checkpoint_sha != {checkpoint_sha}:
        raise RuntimeError(f"Prediction/checkpoint SHA mismatch: {prediction}")
    grouped = aggregate(items)
    target = grouped["target"]
    probability = grouped["diagnosis_probability"]
    predicted = probability.argmax(axis=1)
    index = np.arange(len(target))
    compatibility = grouped["dec_compatibility"]
    target_alternative = compatibility.copy()
    target_alternative[index, target] = -np.inf
    target_margin = compatibility[index, target] - target_alternative.max(axis=1)
    predicted_alternative = compatibility.copy()
    predicted_alternative[index, predicted] = -np.inf
    predicted_margin = compatibility[index, predicted] - predicted_alternative.max(axis=1)
    sufficiency = grouped["dec_sufficiency"][index, predicted]
    contradiction = grouped["dec_contradiction"][index, predicted]
    normalized_margin = np.clip(0.5 + 0.5 * predicted_margin, 0.0, 1.0)
    qualification = np.minimum.reduce((sufficiency, 1.0 - contradiction, normalized_margin))
    keep = max(1, int(math.ceil(0.8 * len(qualification))))
    threshold = float(np.sort(qualification)[::-1][keep - 1])
    return {
        "support_groups": int(len(target)),
        "case_macro_f1": macro_f1(target, predicted),
        "compatibility_accuracy": float(np.mean(compatibility.argmax(axis=1) == target)),
        "target_margin_mean": float(np.mean(target_margin)),
        "predicted_support_mean": float(np.mean(grouped["dec_support"][index, predicted])),
        "predicted_sufficiency_mean": float(np.mean(sufficiency)),
        "predicted_contradiction_mean": float(np.mean(contradiction)),
        "qualification_q20_for_80pct_coverage": threshold,
        "prediction_sha256": digest(prediction),
        "checkpoint_sha256": checkpoint_sha,
    }


def mean_sd(values: list[float]) -> dict[str, float]:
    return {"mean": mean(values), "sd": stdev(values) if len(values) > 1 else 0.0}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    per_seed = []
    for seed in SEEDS:
        run = args.candidate_root / f"seed_{seed}"
        per_seed.append(
            {
                "seed": seed,
                **summarize_one(
                    run / "val_dec_predictions.jsonl", run / "checkpoint" / "best.pt"
                ),
            }
        )
    metric_names = (
        "case_macro_f1",
        "compatibility_accuracy",
        "target_margin_mean",
        "predicted_support_mean",
        "predicted_sufficiency_mean",
        "predicted_contradiction_mean",
        "qualification_q20_for_80pct_coverage",
    )
    payload = {
        "status": "validation_only_complete",
        "test_predictions_read": False,
        "selection_boundary": (
            "Exploratory candidate may proceed to a frozen test only if validation Macro-F1 "
            "does not fall by more than 0.5 percentage points versus the registered default, "
            "and compatibility or target margin improves."
        ),
        "per_seed": per_seed,
        "summary": {
            name: mean_sd([float(item[name]) for item in per_seed]) for name in metric_names
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

