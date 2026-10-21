#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) in sys.path:
    sys.path.remove(str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from tbsv6.config import load_yaml
from tbsv6.models.unicas import (
    SHA256_PATTERN,
    UNICAS_BACKBONE,
    UNICAS_FEATURE_DIMENSION,
    UNICAS_INPUT_SIZE,
    UNICAS_EXPLORATORY_AGGREGATORS,
    UNICAS_SINGLE_AGGREGATOR,
    canonical_sha256,
    official_unicas_parameters,
    sha256_file,
    unicas_transform_fingerprint,
    validate_unicas_comparison_config,
)


LOCKED_MIL_FIELDS = (
    "roi_count",
    "hidden_dim",
    "train_batch_size",
    "epochs",
    "minimum_epochs",
    "early_stopping_patience",
    "learning_rate",
    "weight_decay",
    "label_smoothing",
    "case_class_weights",
    "selection_metric",
    "seeds",
    "clam_k_sample",
    "clam_subtyping",
    "clam_instance_loss_weight",
    "group_aggregation",
    "group_conflict_policy",
    "bootstrap_repetitions",
    "confidence_level",
)


def audit_configs(
    baseline: dict[str, Any], unicas: dict[str, Any], *, require_weight: bool
) -> dict[str, Any]:
    validate_unicas_comparison_config(unicas, require_weight_sha256=require_weight)
    mismatches = {
        field: {"baseline": baseline.get(field), "unicas": unicas.get(field)}
        for field in LOCKED_MIL_FIELDS
        if baseline.get(field) != unicas.get(field)
    }
    encoder = unicas["feature_encoder"]
    checks = {
        "same_mil_protocol": not mismatches,
        "official_backbone_name": unicas["backbone"] == UNICAS_BACKBONE,
        "official_input_size": int(encoder["input_size"]) == UNICAS_INPUT_SIZE,
        "official_output_dimension": int(encoder["output_dimension"])
        == UNICAS_FEATURE_DIMENSION,
        "source_revision_is_commit": bool(
            re.fullmatch(r"[0-9a-f]{40}", str(encoder["source_revision"]))
        ),
        "seeds_locked": unicas["seeds"] == [260830, 260831, 260832],
        "aggregation_protocol_registered": (
            (
                unicas.get("aggregation_protocol", "fixed_conv_mil")
                == "fixed_conv_mil"
                and unicas["models"] == UNICAS_SINGLE_AGGREGATOR
            )
            or (
                unicas.get("aggregation_protocol")
                == "exploratory_multi_aggregator"
                and unicas["models"] == UNICAS_EXPLORATORY_AGGREGATORS
            )
        ),
        "splits_locked_by_runner": True,
    }
    return {
        "checks": checks,
        "all_static_checks_pass": all(checks.values()),
        "mil_field_mismatches": mismatches,
        "architecture_parameters": official_unicas_parameters(),
        "transform_fingerprint": unicas_transform_fingerprint(),
        "protocol_fingerprint": canonical_sha256(
            {field: unicas[field] for field in LOCKED_MIL_FIELDS}
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Static, CPU-only audit of the UniCAS MIL integration"
    )
    parser.add_argument("--baseline-config", default="configs/mil_comparison.yaml")
    parser.add_argument(
        "--unicas-config", default="configs/mil_comparison_unicas.yaml"
    )
    parser.add_argument("--weights", help="Optional checkpoint path for SHA verification")
    parser.add_argument("--require-weight", action="store_true")
    args = parser.parse_args()

    baseline = load_yaml(args.baseline_config)
    unicas = load_yaml(args.unicas_config)
    result = audit_configs(baseline, unicas, require_weight=args.require_weight)
    encoder = unicas["feature_encoder"]
    weight_path = Path(args.weights or encoder["checkpoint_path"])
    expected_sha256 = str(encoder["expected_weight_sha256"]).lower()
    weight = {
        "path": str(weight_path),
        "exists": weight_path.is_file(),
        "expected_sha256_configured": bool(SHA256_PATTERN.fullmatch(expected_sha256)),
        "observed_sha256": None,
        "sha256_matches": None,
    }
    if weight_path.is_file():
        observed = sha256_file(weight_path)
        weight["observed_sha256"] = observed
        weight["sha256_matches"] = observed == expected_sha256
    if args.require_weight and not (
        weight["exists"]
        and weight["expected_sha256_configured"]
        and weight["sha256_matches"]
    ):
        result["all_static_checks_pass"] = False
    result["weight_preflight"] = weight
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_static_checks_pass"]:
        raise SystemExit("UniCAS integration audit failed")


if __name__ == "__main__":
    main()
