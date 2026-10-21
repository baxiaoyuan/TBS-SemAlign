#!/usr/bin/env python3
"""Screen ROI bag sizes using validation groups only.

This command deliberately has no test-set argument.  It exports validation
predictions for each requested ROI count and ranks the candidates using grouped
validation metrics, so architecture/inference choices can be locked before a
confirmatory evaluation.
"""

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
    metrics = classification_metrics(target, grouped_probability)
    return {
        **metrics,
        "dec_alpha": float(alpha),
        "support_groups": int(len(target)),
        "excluded_conflict_groups": int(audit["excluded_conflict_groups"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--roi-counts", type=int, nargs="+", default=[16, 24, 32, 48, 64])
    parser.add_argument("--tta", type=int, choices=[1, 4, 8], default=4)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    base_config = load_yaml(args.config)
    candidates = []
    for roi_count in args.roi_counts:
        config = dict(base_config)
        config["semalign"] = dict(base_config["semalign"])
        config["semalign"]["roi_per_field"] = int(roi_count)
        prediction_path = output / f"val_roi{roi_count}_tta{args.tta}.jsonl"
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
                "roi_per_field": int(roi_count),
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
            -int(row["roi_per_field"]),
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
    atomic_write_json(output / "validation_roi_screen.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
