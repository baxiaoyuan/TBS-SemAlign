#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import yaml

from evaluate_dec import _arrays, _dec_adjusted_probability, _select_alpha, evaluate
from export_dec_predictions import export_predictions
from tbsv6.config import deep_merge, load_yaml
from tbsv6.evaluation.grouped import aggregate_group_predictions
from tbsv6.evaluation.metrics import classification_metrics
from tbsv6.io import atomic_write_json, read_jsonl
from tbsv6.training.engine import train_semproto


def _evaluate_validation_only(prediction_path: Path, output_path: Path) -> dict:
    arrays = _arrays(list(read_jsonl(prediction_path)))
    alpha, alpha_search = _select_alpha(arrays, "mean_probability", "exclude")
    probability = _dec_adjusted_probability(arrays, alpha)
    target, grouped_probability, group_ids, audit = aggregate_group_predictions(
        arrays["target"],
        probability,
        arrays["group_id"],
        method="mean_probability",
        conflict_policy="exclude",
    )
    result = {
        "protocol": {
            "evaluation_split": "validation",
            "test_predictions_read": False,
            "aggregation": "mean_probability",
            "conflict_policy": "exclude",
            "dec_alpha_selected_on_validation": float(alpha),
        },
        "metrics": {
            **classification_metrics(target, grouped_probability),
            "support_groups": int(len(group_ids)),
        },
        "audit": audit,
        "validation_alpha_search": alpha_search,
    }
    atomic_write_json(output_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate one isolated DEC run")
    parser.add_argument("--base-config", default="configs/train.yaml")
    parser.add_argument(
        "--override", nargs="+", default=["configs/dec_finetune_override.yaml"]
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Train and export validation predictions without reading or evaluating test data.",
    )
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = load_yaml(args.base_config)
    for override_path in args.override:
        config = deep_merge(config, load_yaml(override_path))
    if args.seed is not None:
        config["seed"] = int(args.seed)
    resolved = output / "resolved_config.yaml"
    resolved.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    checkpoint_dir = output / "checkpoint"
    checkpoint_kind = str(config["semalign"].get("evaluation_checkpoint", "best"))
    if checkpoint_kind not in {"best", "last"}:
        raise ValueError("semalign.evaluation_checkpoint must be best or last")
    checkpoint = checkpoint_dir / f"{checkpoint_kind}.pt"
    train_metrics = (
        {"status": "skipped", "checkpoint": str(checkpoint)}
        if args.skip_train
        else train_semproto(config, checkpoint_dir)
    )
    if not checkpoint.exists():
        raise FileNotFoundError(f"DEC checkpoint not found: {checkpoint}")

    validation_path = output / "val_dec_predictions.jsonl"
    validation_export = export_predictions(config, checkpoint, "val", validation_path)
    if args.validation_only:
        validation_evaluation = _evaluate_validation_only(
            validation_path, output / "validation_metrics.json"
        )
        print(
            json.dumps(
                {
                    "train": train_metrics,
                    "validation_export": validation_export,
                    "validation_evaluation": validation_evaluation,
                    "test_export": {"status": "not_run", "reason": "validation_only"},
                    "evaluation_checkpoint": checkpoint_kind,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    test_path = output / "test_dec_predictions.jsonl"
    test_export = export_predictions(config, checkpoint, "test", test_path)
    evaluation = evaluate(
        validation_path,
        test_path,
        output / "metrics.json",
        aggregation=str(config["semalign"].get("group_aggregation", "mean_probability")),
        conflict_policy=str(config["semalign"].get("group_conflict_policy", "exclude")),
        bootstrap_repetitions=int(config["evaluation"].get("bootstrap_repetitions", 2000)),
        seed=int(config["seed"]),
    )
    print(
        json.dumps(
            {
                "train": train_metrics,
                "validation_export": validation_export,
                "test_export": test_export,
                "paper_target_gate": evaluation["paper_target_gate"],
                "evaluation_checkpoint": checkpoint_kind,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
