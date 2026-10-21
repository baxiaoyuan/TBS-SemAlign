#!/usr/bin/env python3
"""Evaluate the fixed single-record/MIL group rule without parameter search."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import numpy as np

from evaluate_dec import PAPER_TARGETS
from tbsv6.evaluation.grouped import (
    aggregate_group_predictions_positive_mil,
    bootstrap_grouped_classification,
)
from tbsv6.evaluation.metrics import classification_metrics
from tbsv6.io import atomic_write_json, file_digest, read_jsonl


def evaluate_positive_mil(
    predictions: str | Path,
    output: str | Path,
    *,
    split_name: str,
    bootstrap_repetitions: int = 2000,
    seed: int = 260853,
) -> dict:
    """Evaluate the registered fixed positive-MIL rule without tuning parameters."""
    rows = list(read_jsonl(predictions))
    target, probability, group_ids, audit = aggregate_group_predictions_positive_mil(
        [int(row["target"]) for row in rows],
        [row["diagnosis_probability"] for row in rows],
        [float(row["binary_probability"][1]) for row in rows],
        [str(row["group_id"]) for row in rows],
        conflict_policy="exclude",
    )
    metrics = classification_metrics(target, probability)
    gate = {
        name: {
            "target": float(value),
            "observed": float(metrics[name]),
            "pass": bool(metrics[name] >= value),
        }
        for name, value in PAPER_TARGETS.items()
    }
    result = {
        "protocol": {
            "split": str(split_name),
            "parameter_search": False,
            "aggregation": "single_record_identity_positive_mil",
            "multi_record_screening": "maximum_positive_probability",
            "multi_record_subtype": "positive_probability_weighted_mean",
            "conflict_policy": "exclude",
            "prediction_sha256": file_digest(predictions),
        },
        "metrics": {**metrics, "support_groups": int(len(group_ids))},
        "paper_target_gate": {**gate, "all_pass": bool(all(x["pass"] for x in gate.values()))},
        "bootstrap_95_ci": bootstrap_grouped_classification(
            target,
            probability,
            repetitions=int(bootstrap_repetitions),
            seed=int(seed),
        ),
        "audit": audit,
    }
    atomic_write_json(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split-name", required=True)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=260853)
    args = parser.parse_args()

    result = evaluate_positive_mil(
        args.predictions,
        args.output,
        split_name=args.split_name,
        bootstrap_repetitions=args.bootstrap_repetitions,
        seed=args.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
