#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from evaluate_dec import evaluate
from tbsv6.evaluation.grouped import aggregate_group_predictions
from tbsv6.io import atomic_write_json, atomic_write_jsonl, read_jsonl


def _domain(record_id: str) -> str:
    return str(record_id).split(":", 1)[0]


def _present_class_metrics(rows: list[dict[str, Any]]) -> tuple[float, float, float]:
    target, probability, _, _ = aggregate_group_predictions(
        [row["target"] for row in rows],
        [row["diagnosis_probability"] for row in rows],
        [row["group_id"] for row in rows],
    )
    prediction = probability.argmax(axis=1)
    classes = np.unique(target)
    recalls, f1_values = [], []
    for class_index in classes:
        tp = int(np.sum((target == class_index) & (prediction == class_index)))
        fp = int(np.sum((target != class_index) & (prediction == class_index)))
        fn = int(np.sum((target == class_index) & (prediction != class_index)))
        recalls.append(tp / max(1, tp + fn))
        f1_values.append(2 * tp / max(1, 2 * tp + fp + fn))
    return (
        float(np.mean(f1_values)),
        float(np.mean(recalls)),
        float(np.mean(target == prediction)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Select one frozen model per data domain")
    parser.add_argument("--validation", nargs="+", required=True)
    parser.add_argument("--test", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=260826)
    args = parser.parse_args()
    if len(args.validation) != len(args.test):
        raise ValueError("Validation and test member counts must match")
    validation = [list(read_jsonl(path)) for path in args.validation]
    test = [list(read_jsonl(path)) for path in args.test]
    domains = sorted({_domain(row["record_id"]) for row in validation[0]})
    selection: dict[str, int] = {}
    audit = []
    for domain in domains:
        candidates = []
        for member_index, rows in enumerate(validation):
            score = _present_class_metrics(
                [row for row in rows if _domain(row["record_id"]) == domain]
            )
            candidates.append(
                {
                    "member": member_index,
                    "present_macro_f1": score[0],
                    "present_balanced_accuracy": score[1],
                    "accuracy": score[2],
                }
            )
        selected = max(
            candidates,
            key=lambda row: (
                row["present_macro_f1"],
                row["present_balanced_accuracy"],
                row["accuracy"],
                -row["member"],
            ),
        )
        selection[domain] = int(selected["member"])
        audit.append({"domain": domain, "candidates": candidates, "selected": selected})

    def choose(members: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
        by_member = [
            {str(row["record_id"]): row for row in rows} for rows in members
        ]
        rows = []
        for record_id in sorted(by_member[0]):
            member = selection[_domain(record_id)]
            row = dict(by_member[member][record_id])
            row["domain_selected_member"] = member
            rows.append(row)
        return rows

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    validation_path = output / "val_domain_predictions.jsonl"
    test_path = output / "test_domain_predictions.jsonl"
    atomic_write_jsonl(validation_path, choose(validation))
    atomic_write_jsonl(test_path, choose(test))
    metrics = evaluate(
        validation_path,
        test_path,
        output / "metrics.json",
        aggregation="mean_probability",
        conflict_policy="exclude",
        bootstrap_repetitions=args.bootstrap_repetitions,
        seed=args.seed,
    )
    result = {
        "validation_selection": audit,
        "selected_member_by_domain": selection,
        "member_validation_paths": args.validation,
        "member_test_paths": args.test,
        "paper_target_gate": metrics["paper_target_gate"],
    }
    atomic_write_json(output / "selection.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
