#!/usr/bin/env python3
"""Screen case-level prototype fusion weights on validation groups only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate_dec import _arrays, _dec_adjusted_probability, _select_alpha
from export_dec_predictions import export_predictions
from tbsv6.config import load_yaml
from tbsv6.evaluation.grouped import aggregate_group_predictions
from tbsv6.evaluation.metrics import classification_metrics
from tbsv6.io import atomic_write_json, read_jsonl


def _group_metrics(path: Path) -> dict[str, float | int]:
    arrays = _arrays(list(read_jsonl(path)))
    alpha, _ = _select_alpha(arrays, "mean_probability", "exclude")
    probability = _dec_adjusted_probability(arrays, alpha)
    target, grouped_probability, _, audit = aggregate_group_predictions(
        arrays["target"],
        probability,
        arrays["group_id"],
        method="mean_probability",
        conflict_policy="exclude",
    )
    return {
        **classification_metrics(target, grouped_probability),
        "dec_alpha": float(alpha),
        "support_groups": int(len(target)),
        "excluded_conflict_groups": int(audit["excluded_conflict_groups"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.025, 0.05, 0.1, 0.2])
    parser.add_argument("--roi-count", type=int, default=24)
    parser.add_argument("--tta", type=int, choices=[1, 4, 8], default=1)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    base_config = load_yaml(args.config)
    candidates = []
    for weight in args.weights:
        config = dict(base_config)
        config["semalign"] = dict(base_config["semalign"])
        config["semalign"]["roi_per_field"] = int(args.roi_count)
        config["semalign"]["case_prototype_weight"] = float(weight)
        prediction_path = output / f"val_weight{weight:g}_roi{args.roi_count}_tta{args.tta}.jsonl"
        export_predictions(
            config,
            args.checkpoint,
            "val",
            prediction_path,
            tta=int(args.tta),
        )
        metrics = _group_metrics(prediction_path)
        candidates.append(
            {
                "case_prototype_weight": float(weight),
                "roi_per_field": int(args.roi_count),
                "tta_views": int(args.tta),
                "prediction_path": str(prediction_path.resolve()),
                **metrics,
            }
        )

    selected = max(
        candidates,
        key=lambda row: (
            float(row["macro_f1"]),
            float(row["balanced_accuracy"]),
            float(row["accuracy"]),
            -abs(float(row["case_prototype_weight"])),
        ),
    )
    result = {
        "protocol": {
            "selection_split": "validation",
            "test_predictions_read": False,
            "group_aggregation": "mean_probability",
            "group_conflict_policy": "exclude",
        },
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "candidates": candidates,
        "selected": selected,
    }
    atomic_write_json(output / "validation_case_prototype_screen.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
