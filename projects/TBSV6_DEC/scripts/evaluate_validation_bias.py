#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from tbsv6.evaluation.grouped import (
    aggregate_group_predictions,
    bootstrap_grouped_classification,
)
from tbsv6.evaluation.metrics import classification_metrics
from tbsv6.io import atomic_write_json, atomic_write_jsonl, read_jsonl


PAPER_TARGETS = {
    "accuracy": 0.9284,
    "balanced_accuracy": 0.9252,
    "macro_f1": 0.9211,
    "macro_auroc": 0.9748,
}


def _group_arrays(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    rows = list(read_jsonl(path))
    target = np.asarray([row["target"] for row in rows], dtype=np.int64)
    probability = np.asarray(
        [row["diagnosis_probability"] for row in rows], dtype=np.float64
    )
    group_id = np.asarray([row["group_id"] for row in rows], dtype=object)
    return aggregate_group_predictions(
        target,
        probability,
        group_id,
        method="mean_probability",
        conflict_policy="exclude",
    )


def _adjust(probability: np.ndarray, bias: np.ndarray) -> np.ndarray:
    logits = np.log(np.clip(probability, 1e-12, 1.0)) + bias[None, :]
    logits -= logits.max(axis=1, keepdims=True)
    adjusted = np.exp(logits)
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def _selection_metrics(target: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    prediction = probability.argmax(axis=1)
    return {
        "macro_f1": float(f1_score(target, prediction, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(target, prediction)),
        "accuracy": float(accuracy_score(target, prediction)),
    }


def _search(
    target: np.ndarray,
    probability: np.ndarray,
    values: np.ndarray,
    center: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float], list[dict[str, Any]]]:
    best_bias: np.ndarray | None = None
    best_metrics: dict[str, float] | None = None
    leaders: list[dict[str, Any]] = []
    for offsets in itertools.product(values.tolist(), repeat=3):
        bias = np.asarray([0.0, *offsets], dtype=np.float64)
        if center is not None:
            bias[1:] += center[1:]
        metrics = _selection_metrics(target, _adjust(probability, bias))
        candidate = {"bias": bias.tolist(), **metrics, "l2": float(np.linalg.norm(bias))}
        leaders.append(candidate)
        if best_metrics is None or (
            metrics["macro_f1"],
            metrics["balanced_accuracy"],
            metrics["accuracy"],
            -float(np.linalg.norm(bias)),
        ) > (
            best_metrics["macro_f1"],
            best_metrics["balanced_accuracy"],
            best_metrics["accuracy"],
            -float(np.linalg.norm(best_bias)),
        ):
            best_bias = bias
            best_metrics = metrics
    assert best_bias is not None and best_metrics is not None
    leaders.sort(
        key=lambda row: (
            row["macro_f1"], row["balanced_accuracy"], row["accuracy"], -row["l2"]
        ),
        reverse=True,
    )
    return best_bias, best_metrics, leaders[:20]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validation-selected additive class-bias calibration at source-group level"
    )
    parser.add_argument("--validation", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=260830)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    args = parser.parse_args()

    val_target, val_probability, val_groups, val_audit = _group_arrays(args.validation)
    test_target, test_probability, test_groups, test_audit = _group_arrays(args.test)
    coarse_bias, coarse_metrics, coarse_leaders = _search(
        val_target, val_probability, np.arange(-1.5, 1.5001, 0.25)
    )
    fine_bias, fine_metrics, fine_leaders = _search(
        val_target,
        val_probability,
        np.arange(-0.25, 0.2501, 0.025),
        center=coarse_bias,
    )
    adjusted_test = _adjust(test_probability, fine_bias)
    test_metrics = classification_metrics(test_target, adjusted_test)
    test_metrics["bootstrap_ci"] = bootstrap_grouped_classification(
        test_target,
        adjusted_test,
        repetitions=args.bootstrap_repetitions,
        seed=args.seed,
    )
    gate = {
        name: {"target": target, "observed": test_metrics[name], "pass": test_metrics[name] >= target}
        for name, target in PAPER_TARGETS.items()
    }
    gate["all_pass"] = all(value["pass"] for value in gate.values())
    result = {
        "protocol": {
            "calibration_split": "validation source groups only",
            "selection_objective": "macro_f1, then balanced_accuracy, then accuracy, then minimum bias norm",
            "evaluation_split": "held-out test source groups",
            "test_used_for_selection": False,
            "calibration": "additive bias on log diagnosis probabilities; NILM bias fixed to zero",
            "coarse_grid": {"minimum": -1.5, "maximum": 1.5, "step": 0.25},
            "fine_grid": {"radius": 0.25, "step": 0.025},
            "seed": args.seed,
        },
        "selected": {"bias": fine_bias.tolist(), "validation": fine_metrics},
        "coarse_selected": {"bias": coarse_bias.tolist(), "validation": coarse_metrics},
        "coarse_top20": coarse_leaders,
        "fine_top20": fine_leaders,
        "validation_audit": val_audit,
        "test_audit": test_audit,
        "test": test_metrics,
        "paper_target_gate": gate,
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
            for group_id, target, probability in zip(test_groups, test_target, adjusted_test)
        ],
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
