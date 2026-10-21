#!/usr/bin/env python3
"""Freeze and summarize the registered DEC evidence-validity comparison.

The command is deliberately split into two stages. ``freeze-thresholds`` reads
only validation predictions, fixes one Full-DEC validation threshold per seed,
and records config/checkpoint/prediction hashes. ``summarize`` verifies that
registry before reading test predictions. Model-derived DEC scores are never
treated as clinical evidence-validity labels.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import numpy as np
import yaml

from tbsv6.io import atomic_write_json, atomic_write_jsonl, file_digest, read_jsonl


PROTOCOL = "dec_evidence_validity_comparison_v2"
ROLE = "retrospective_internal_dec_mechanism_comparison"
GROUP_CONFLICT_POLICY = "exclude_entire_group_if_multiple_targets"
FINAL_SEEDS = (260830, 260831, 260832)
VARIANT_ORDER = (
    "without_dec",
    "support_only",
    "without_sufficiency",
    "without_contradiction",
    "full_dec",
)
VARIANT_LABELS = {
    "without_dec": "w/o DEC",
    "support_only": "Support only",
    "without_sufficiency": "w/o Sufficiency",
    "without_contradiction": "w/o Contradiction",
    "full_dec": "Full DEC",
}
REGISTERED_COMPONENTS = {
    "without_dec": {
        "dec_loss": 0.0,
        "support_weight": 0.55,
        "sufficiency_weight": 0.35,
        "contradiction_weight": 0.10,
    },
    "support_only": {
        "dec_loss": 0.35,
        "support_weight": 0.55,
        "sufficiency_weight": 0.0,
        "contradiction_weight": 0.0,
    },
    "without_sufficiency": {
        "dec_loss": 0.35,
        "support_weight": 0.55,
        "sufficiency_weight": 0.0,
        "contradiction_weight": 0.10,
    },
    "without_contradiction": {
        "dec_loss": 0.35,
        "support_weight": 0.55,
        "sufficiency_weight": 0.35,
        "contradiction_weight": 0.0,
    },
    "full_dec": {
        "dec_loss": 0.35,
        "support_weight": 0.55,
        "sufficiency_weight": 0.35,
        "contradiction_weight": 0.10,
    },
}
REQUIRED_PREDICTION_ARRAYS = (
    "diagnosis_probability",
    "dec_support",
    "dec_sufficiency",
    "dec_contradiction",
    "dec_compatibility",
)
THRESHOLD_SCORE = (
    "minimum_predicted_sufficiency_noncontradiction_normalized_compatibility_margin"
)
THRESHOLD_REFERENCE = "full_dec"
THRESHOLD_SELECTION = "full_dec_validation_target_coverage_order_statistic"
GOLD_PROVENANCE = {
    "source_type": "independent_clinician_consensus",
    "blinded_to_variant": True,
    "model_outputs_used_for_annotation": False,
    "frozen_before_test_analysis": True,
}


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"Required JSON artifact is missing: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read JSON artifact {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected a JSON object: {path}")
    return value


def _read_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"Suite manifest is missing: {path}")
    try:
        if path.suffix.lower() == ".json":
            value = json.loads(path.read_text(encoding="utf-8"))
        else:
            value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, yaml.YAMLError) as exc:
        raise RuntimeError(f"Cannot read suite manifest {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"Suite manifest must be a mapping: {path}")
    return value


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(text)
        temporary = handle.name
    os.replace(temporary, path)


def _resolve(base: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError(f"{label} must be a non-empty path string")
    path = Path(value)
    return (path if path.is_absolute() else base / path).resolve()


def _nested_float(config: Mapping[str, Any], keys: Sequence[str], label: str) -> float:
    value: Any = config
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            raise RuntimeError(f"Resolved config is missing {label}")
        value = value[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"Resolved config value {label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise RuntimeError(f"Resolved config value {label} must be finite")
    return result


def _load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"Resolved config is missing: {path}")
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise RuntimeError(f"Cannot read resolved config {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"Resolved config must be a mapping: {path}")
    return value


def _validate_variant_config(
    config: Mapping[str, Any],
    variant: str,
    seed: int,
    path: Path,
    expected_initial_checkpoint: Path,
) -> None:
    if config.get("seed") != seed:
        raise RuntimeError(
            f"Resolved config seed mismatch for {variant}/seed_{seed}: "
            f"observed={config.get('seed')!r}, path={path}"
        )
    observed = {
        "dec_loss": _nested_float(config, ("semalign", "losses", "dec"), "semalign.losses.dec"),
        "support_weight": _nested_float(
            config, ("semalign", "dec", "support_weight"), "semalign.dec.support_weight"
        ),
        "sufficiency_weight": _nested_float(
            config,
            ("semalign", "dec", "sufficiency_weight"),
            "semalign.dec.sufficiency_weight",
        ),
        "contradiction_weight": _nested_float(
            config,
            ("semalign", "dec", "contradiction_weight"),
            "semalign.dec.contradiction_weight",
        ),
    }
    expected = REGISTERED_COMPONENTS[variant]
    for name, expected_value in expected.items():
        if not math.isclose(observed[name], expected_value, rel_tol=0.0, abs_tol=1e-12):
            raise RuntimeError(
                f"Unregistered DEC component for {variant}/seed_{seed}/{name}: "
                f"expected={expected_value}, observed={observed[name]}"
            )
    configured_initial = config.get("semalign", {}).get("initial_checkpoint")
    if not isinstance(configured_initial, str):
        raise RuntimeError(
            f"Resolved config is missing semalign.initial_checkpoint: {path}"
        )
    initial_path = Path(configured_initial)
    if not initial_path.is_absolute():
        initial_path = REPOSITORY_ROOT / initial_path
    if initial_path.resolve() != expected_initial_checkpoint.resolve():
        raise RuntimeError(
            f"Common initial checkpoint mismatch for {variant}/seed_{seed}: "
            f"expected={expected_initial_checkpoint}, observed={initial_path.resolve()}"
        )


def _normalized_control_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Remove only the registered between-arm fields and bookkeeping metadata."""
    value = copy.deepcopy(dict(config))
    value.pop("seed", None)
    value.pop("ablation", None)
    experiment = value.get("experiment")
    if isinstance(experiment, dict):
        for key in ("id", "label", "variant"):
            experiment.pop(key, None)
    semalign = value.get("semalign")
    if isinstance(semalign, dict):
        losses = semalign.get("losses")
        if isinstance(losses, dict):
            losses.pop("dec", None)
        dec = semalign.get("dec")
        if isinstance(dec, dict):
            for key in (
                "support_weight",
                "sufficiency_weight",
                "contradiction_weight",
            ):
                dec.pop(key, None)
    return value


def _config_fingerprint(config: Mapping[str, Any]) -> str:
    payload = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _run_index(
    manifest: Mapping[str, Any], manifest_path: Path
) -> dict[tuple[str, int], dict[str, Any]]:
    if manifest.get("schema_version") != 2:
        raise RuntimeError("Manifest schema_version must equal 2")
    if manifest.get("protocol") != PROTOCOL or manifest.get("role") != ROLE:
        raise RuntimeError(f"Manifest must declare protocol={PROTOCOL} and role={ROLE}")
    if manifest.get("independent_confirmation") is not False:
        raise RuntimeError("Manifest must explicitly declare independent_confirmation=false")
    if manifest.get("variants") != list(VARIANT_ORDER):
        raise RuntimeError(f"Manifest variants must equal {list(VARIANT_ORDER)}")
    if manifest.get("seeds") != list(FINAL_SEEDS):
        raise RuntimeError(f"Manifest seeds must equal {list(FINAL_SEEDS)}")
    training = manifest.get("training")
    if not isinstance(training, Mapping):
        raise RuntimeError("Manifest training registration is missing")
    if training.get("require_fresh_training") is not True:
        raise RuntimeError("training.require_fresh_training must be true")
    if training.get("test_export_after_threshold_freeze") is not True:
        raise RuntimeError("training.test_export_after_threshold_freeze must be true")
    _resolve(
        manifest_path.parent,
        training.get("common_initial_checkpoint"),
        "training.common_initial_checkpoint",
    )
    threshold = manifest.get("threshold")
    if not isinstance(threshold, Mapping):
        raise RuntimeError("Manifest threshold configuration is missing")
    required_threshold = {
        "reference_variant": THRESHOLD_REFERENCE,
        "score": THRESHOLD_SCORE,
        "selection_rule": THRESHOLD_SELECTION,
    }
    for key, expected in required_threshold.items():
        if threshold.get(key) != expected:
            raise RuntimeError(
                f"Manifest threshold.{key} must be {expected!r}, "
                f"observed={threshold.get(key)!r}"
            )
    coverage = threshold.get("target_coverage")
    if isinstance(coverage, bool) or not isinstance(coverage, (int, float)):
        raise RuntimeError("threshold.target_coverage must be numeric")
    if not (0.0 < float(coverage) <= 1.0):
        raise RuntimeError("threshold.target_coverage must lie in (0, 1]")

    runs = manifest.get("runs")
    if not isinstance(runs, list):
        raise RuntimeError("Manifest runs must be a list")
    expected_keys = {(variant, seed) for variant in VARIANT_ORDER for seed in FINAL_SEEDS}
    indexed: dict[tuple[str, int], dict[str, Any]] = {}
    base = manifest_path.parent
    for item in runs:
        if not isinstance(item, Mapping):
            raise RuntimeError("Every manifest run must be a mapping")
        variant = str(item.get("variant", ""))
        seed = item.get("seed")
        if variant not in VARIANT_ORDER or isinstance(seed, bool) or not isinstance(seed, int):
            raise RuntimeError(f"Invalid run identity: variant={variant!r}, seed={seed!r}")
        key = (variant, int(seed))
        if key in indexed:
            raise RuntimeError(f"Duplicate manifest run: {variant}/seed_{seed}")
        indexed[key] = {
            "variant": variant,
            "seed": int(seed),
            "config": _resolve(base, item.get("config"), f"{key}/config"),
            "checkpoint": _resolve(base, item.get("checkpoint"), f"{key}/checkpoint"),
            "validation_predictions": _resolve(
                base, item.get("validation_predictions"), f"{key}/validation_predictions"
            ),
            "test_predictions": _resolve(
                base, item.get("test_predictions"), f"{key}/test_predictions"
            ),
        }
    observed_keys = set(indexed)
    if observed_keys != expected_keys:
        raise RuntimeError(
            "Manifest must contain exactly 15 registered runs: "
            f"missing={sorted(expected_keys - observed_keys)}, "
            f"extra={sorted(observed_keys - expected_keys)}"
        )
    return indexed


def _training_registration(
    manifest: Mapping[str, Any], base: Path, *, require_exists: bool
) -> dict[str, Any]:
    training = manifest["training"]
    path = _resolve(
        base,
        training.get("common_initial_checkpoint"),
        "training.common_initial_checkpoint",
    )
    if require_exists and not path.is_file():
        raise RuntimeError(f"Registered common initial checkpoint is missing: {path}")
    return {
        "require_fresh_training": True,
        "test_export_after_threshold_freeze": True,
        "common_initial_checkpoint_path": str(path),
        "common_initial_checkpoint_sha256": file_digest(path) if require_exists else None,
    }


def _prediction_matrix(rows: Sequence[Mapping[str, Any]], name: str) -> np.ndarray:
    try:
        values = np.asarray([row[name] for row in rows], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Invalid or missing prediction field {name}") from exc
    if values.ndim != 2 or values.shape[1] != 4:
        raise RuntimeError(f"{name} must have shape [records, 4], observed={values.shape}")
    if not np.all(np.isfinite(values)):
        raise RuntimeError(f"{name} must contain only finite values")
    if name == "diagnosis_probability":
        if np.any(values < 0.0) or not np.allclose(
            values.sum(axis=1), 1.0, rtol=1e-5, atol=1e-6
        ):
            raise RuntimeError("diagnosis_probability must be non-negative and sum to one")
    if name in {"dec_support", "dec_sufficiency", "dec_contradiction"} and (
        np.any(values < 0.0) or np.any(values > 1.0)
    ):
        raise RuntimeError(f"{name} must lie in [0, 1]")
    return values


def _load_prediction_rows(
    path: Path,
    *,
    split: str,
    checkpoint: Path,
    checkpoint_sha256: str,
) -> list[dict[str, Any]]:
    if not path.is_file():
        raise RuntimeError(f"Prediction artifact is missing: {path}")
    try:
        rows = list(read_jsonl(path))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot read prediction artifact {path}: {exc}") from exc
    if not rows:
        raise RuntimeError(f"Prediction artifact is empty: {path}")
    if {str(row.get("split", "")) for row in rows} != {split}:
        raise RuntimeError(f"Prediction split mismatch in {path}; expected={split}")
    record_ids = [str(row.get("record_id", "")) for row in rows]
    if any(not value for value in record_ids) or len(record_ids) != len(set(record_ids)):
        raise RuntimeError(f"record_id must be non-empty and unique in {path}")
    group_ids = [str(row.get("group_id", "")) for row in rows]
    if any(not value for value in group_ids):
        raise RuntimeError(f"group_id must be non-empty in {path}")
    targets = [row.get("target") for row in rows]
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value not in range(4)
        for value in targets
    ):
        raise RuntimeError(f"target must be an integer in 0..3 in {path}")
    tta_values = {row.get("tta_views") for row in rows}
    if len(tta_values) != 1:
        raise RuntimeError(f"tta_views must be constant within {path}")
    tta_value = next(iter(tta_values))
    if isinstance(tta_value, bool) or not isinstance(tta_value, int) or tta_value not in {1, 4, 8}:
        raise RuntimeError(f"tta_views must be one of 1, 4, or 8 in {path}")
    for name in REQUIRED_PREDICTION_ARRAYS:
        _prediction_matrix(rows, name)
    row_hashes = {str(row.get("checkpoint_sha256", "")) for row in rows}
    if row_hashes != {checkpoint_sha256}:
        raise RuntimeError(
            f"Predictions are not bound to checkpoint SHA-256 in {path}: {sorted(row_hashes)}"
        )
    row_paths = {Path(str(row.get("checkpoint", ""))).resolve() for row in rows}
    if row_paths != {checkpoint.resolve()}:
        raise RuntimeError(
            f"Predictions reference an unexpected checkpoint in {path}: "
            f"{sorted(map(str, row_paths))}"
        )
    return rows


def _aggregate_groups(
    rows: Sequence[Mapping[str, Any]],
    *,
    conflict_policy: str = GROUP_CONFLICT_POLICY,
) -> dict[str, np.ndarray]:
    if conflict_policy != GROUP_CONFLICT_POLICY:
        raise RuntimeError(
            "Unsupported group conflict policy: "
            f"expected={GROUP_CONFLICT_POLICY!r}, observed={conflict_policy!r}"
        )
    grouped: dict[str, list[int]] = {}
    targets = np.asarray([row["target"] for row in rows], dtype=np.int64)
    group_ids = np.asarray([str(row["group_id"]) for row in rows], dtype=object)
    for index, group_id in enumerate(group_ids.tolist()):
        grouped.setdefault(group_id, []).append(index)
    conflicting = sorted(
        group_id
        for group_id, indices in grouped.items()
        if len(np.unique(targets[np.asarray(indices, dtype=np.int64)])) != 1
    )
    conflicting_set = set(conflicting)
    ordered = [group_id for group_id in sorted(grouped) if group_id not in conflicting_set]
    if not ordered:
        raise RuntimeError("No evaluable groups remain after excluding target conflicts")
    result: dict[str, np.ndarray] = {
        "group_id": np.asarray(ordered, dtype=object),
        "target": np.empty(len(ordered), dtype=np.int64),
        "excluded_conflicting_group_id": np.asarray(conflicting, dtype=object),
    }
    matrices = {name: _prediction_matrix(rows, name) for name in REQUIRED_PREDICTION_ARRAYS}
    for output_index, group_id in enumerate(ordered):
        indices = np.asarray(grouped[group_id], dtype=np.int64)
        result["target"][output_index] = int(targets[indices[0]])
    for name, matrix in matrices.items():
        result[name] = np.stack(
            [
                matrix[np.asarray(grouped[group_id], dtype=np.int64)].mean(axis=0)
                for group_id in ordered
            ]
        )
    probabilities = result["diagnosis_probability"]
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return result


def _conflict_audit(grouped: Mapping[str, np.ndarray]) -> dict[str, Any]:
    values = [str(value) for value in grouped["excluded_conflicting_group_id"].tolist()]
    return {
        "policy": GROUP_CONFLICT_POLICY,
        "excluded_group_count": len(values),
        "excluded_group_ids": values,
        "excluded_group_ids_sha256": hashlib.sha256(
            "\n".join(values).encode("utf-8")
        ).hexdigest(),
    }


def _group_conflict_policy(manifest: Mapping[str, Any]) -> str:
    grouping = manifest.get("grouping")
    if not isinstance(grouping, Mapping):
        raise RuntimeError("Suite manifest must register grouping policy")
    if grouping.get("unit") != "group_id":
        raise RuntimeError("Suite manifest grouping unit must be group_id")
    policy = str(grouping.get("conflict_policy") or "")
    if policy != GROUP_CONFLICT_POLICY:
        raise RuntimeError(
            "Suite manifest group conflict policy mismatch: "
            f"expected={GROUP_CONFLICT_POLICY!r}, observed={policy!r}"
        )
    return policy


def _group_target_sha256(grouped: Mapping[str, np.ndarray]) -> str:
    text = "\n".join(
        f"{group_id}\t{int(target)}"
        for group_id, target in zip(grouped["group_id"].tolist(), grouped["target"].tolist())
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _predicted_margin(grouped: Mapping[str, np.ndarray]) -> np.ndarray:
    probability = grouped["diagnosis_probability"]
    compatibility = grouped["dec_compatibility"]
    predicted = probability.argmax(axis=1)
    index = np.arange(len(predicted))
    selected = compatibility[index, predicted]
    alternative = compatibility.copy()
    alternative[index, predicted] = -np.inf
    return selected - alternative.max(axis=1)


def _qualification_components(grouped: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    predicted = grouped["diagnosis_probability"].argmax(axis=1)
    index = np.arange(len(predicted))
    sufficiency = grouped["dec_sufficiency"][index, predicted]
    contradiction = grouped["dec_contradiction"][index, predicted]
    margin = _predicted_margin(grouped)
    # Registered DEC component weights keep compatibility differences within
    # [-1, 1]. Clipping is retained as a defensive bound for floating error.
    normalized_margin = np.clip(0.5 + 0.5 * margin, 0.0, 1.0)
    score = np.minimum.reduce((sufficiency, 1.0 - contradiction, normalized_margin))
    return {
        "predicted_class_sufficiency": sufficiency,
        "predicted_class_contradiction": contradiction,
        "predicted_class_compatibility_margin": margin,
        "normalized_predicted_class_compatibility_margin": normalized_margin,
        "qualification_score": score,
    }


def _target_margin(grouped: Mapping[str, np.ndarray]) -> np.ndarray:
    target = grouped["target"]
    compatibility = grouped["dec_compatibility"]
    index = np.arange(len(target))
    selected = compatibility[index, target]
    alternative = compatibility.copy()
    alternative[index, target] = -np.inf
    return selected - alternative.max(axis=1)


def _coverage_threshold(scores: np.ndarray, target_coverage: float) -> tuple[float, float]:
    if scores.ndim != 1 or len(scores) == 0 or not np.all(np.isfinite(scores)):
        raise RuntimeError("Validation qualification scores must be a non-empty finite vector")
    keep = max(1, int(math.ceil(float(target_coverage) * len(scores))))
    threshold = float(np.sort(scores)[::-1][keep - 1])
    realized = float(np.mean(scores >= threshold))
    if realized + 1e-12 < float(target_coverage):
        raise RuntimeError("Threshold selection failed to attain registered validation coverage")
    return threshold, realized


def _verify_controlled_configs(
    configs: Mapping[tuple[str, int], Mapping[str, Any]]
) -> dict[int, str]:
    fingerprints: dict[int, str] = {}
    for seed in FINAL_SEEDS:
        values = {
            variant: _config_fingerprint(_normalized_control_config(configs[(variant, seed)]))
            for variant in VARIANT_ORDER
        }
        if len(set(values.values())) != 1:
            raise RuntimeError(
                f"Non-DEC configuration differs across controlled arms for seed {seed}: {values}"
            )
        fingerprints[seed] = next(iter(values.values()))
    if len(set(fingerprints.values())) != 1:
        raise RuntimeError(
            "Non-seed, non-DEC configuration differs across registered seeds: "
            f"{fingerprints}"
        )
    return fingerprints


def _gold_registration(manifest: Mapping[str, Any], base: Path) -> dict[str, Any]:
    value = manifest.get("independent_gold")
    if value is None:
        return {
            "status": "not_provided",
            "hard_confounder_fpr": "NA",
            "evidence_qualified_accuracy": "NA",
            "reason": "No independently annotated clinician gold file was registered.",
        }
    if not isinstance(value, Mapping):
        raise RuntimeError("independent_gold must be null or a mapping")
    provenance = value.get("provenance")
    if provenance != GOLD_PROVENANCE:
        raise RuntimeError(
            "Independent gold provenance is not the registered blinded clinician protocol: "
            f"expected={GOLD_PROVENANCE}, observed={provenance!r}"
        )
    path = _resolve(base, value.get("path"), "independent_gold.path")
    if not path.is_file():
        raise RuntimeError(f"Registered independent gold file is missing: {path}")
    return {
        "status": "registered_external_gold",
        "path": str(path),
        "sha256": file_digest(path),
        "provenance": dict(provenance),
    }


def freeze_thresholds(manifest_path: str | Path, registry_path: str | Path) -> dict[str, Any]:
    manifest_file = Path(manifest_path).resolve()
    manifest = _read_mapping(manifest_file)
    conflict_policy = _group_conflict_policy(manifest)
    runs = _run_index(manifest, manifest_file)
    target_coverage = float(manifest["threshold"]["target_coverage"])
    training = _training_registration(
        manifest, manifest_file.parent, require_exists=True
    )
    initial_checkpoint = Path(training["common_initial_checkpoint_path"])
    configs: dict[tuple[str, int], dict[str, Any]] = {}
    grouped_runs: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    artifact_audit: dict[str, Any] = {}
    for variant in VARIANT_ORDER:
        for seed in FINAL_SEEDS:
            key = (variant, seed)
            item = runs[key]
            config = _load_config(item["config"])
            _validate_variant_config(
                config,
                variant,
                seed,
                item["config"],
                initial_checkpoint,
            )
            configs[key] = config
            checkpoint = item["checkpoint"]
            if not checkpoint.is_file():
                raise RuntimeError(f"Checkpoint is missing: {checkpoint}")
            checkpoint_sha256 = file_digest(checkpoint)
            rows = _load_prediction_rows(
                item["validation_predictions"],
                split="val",
                checkpoint=checkpoint,
                checkpoint_sha256=checkpoint_sha256,
            )
            grouped_runs[key] = _aggregate_groups(
                rows,
                conflict_policy=conflict_policy,
            )
            run_key = f"{variant}/seed_{seed}"
            artifact_audit[run_key] = {
                "config_path": str(item["config"]),
                "config_sha256": file_digest(item["config"]),
                "checkpoint_path": str(checkpoint),
                "checkpoint_sha256": checkpoint_sha256,
                "validation_predictions_path": str(item["validation_predictions"]),
                "validation_predictions_sha256": file_digest(item["validation_predictions"]),
                "validation_records": len(rows),
                "validation_input_groups": len({str(row["group_id"]) for row in rows}),
                "validation_groups": len(grouped_runs[key]["target"]),
                "validation_group_target_sha256": _group_target_sha256(grouped_runs[key]),
                "group_conflict_audit": _conflict_audit(grouped_runs[key]),
                "tta_views": int(rows[0]["tta_views"]),
            }
    control_fingerprints = _verify_controlled_configs(configs)
    reference = grouped_runs[(VARIANT_ORDER[0], FINAL_SEEDS[0])]
    reference_ids = reference["group_id"].tolist()
    reference_targets = reference["target"].tolist()
    for key, grouped in grouped_runs.items():
        if (
            grouped["group_id"].tolist() != reference_ids
            or grouped["target"].tolist() != reference_targets
            or grouped["excluded_conflicting_group_id"].tolist()
            != reference["excluded_conflicting_group_id"].tolist()
        ):
            raise RuntimeError(f"Validation group identity/target mismatch for {key}")

    thresholds: dict[str, Any] = {}
    for seed in FINAL_SEEDS:
        qualification = _qualification_components(
            grouped_runs[(THRESHOLD_REFERENCE, seed)]
        )
        score = qualification["qualification_score"]
        threshold, realized = _coverage_threshold(score, target_coverage)
        thresholds[str(seed)] = {
            "threshold": threshold,
            "reference_variant": THRESHOLD_REFERENCE,
            "score": THRESHOLD_SCORE,
            "selection_rule": THRESHOLD_SELECTION,
            "target_coverage": target_coverage,
            "realized_validation_coverage": realized,
            "validation_groups": len(score),
        }
    script_path = Path(__file__).resolve()
    result = {
        "status": "validation_thresholds_frozen_before_test_summary",
        "protocol": PROTOCOL,
        "role": ROLE,
        "independent_confirmation": False,
        "claim_boundary": (
            "The threshold is a Full-DEC validation-score operating point, not an "
            "independent clinical evidence-validity gold standard."
        ),
        "variants": list(VARIANT_ORDER),
        "seeds": list(FINAL_SEEDS),
        "manifest_path": str(manifest_file),
        "manifest_sha256": file_digest(manifest_file),
        "summarizer_path": str(script_path),
        "summarizer_sha256": file_digest(script_path),
        "grouping": {
            "unit": "group_id",
            "conflict_policy": conflict_policy,
            "validation_conflicts": _conflict_audit(reference),
        },
        "validation_common_group_target_sha256": _group_target_sha256(reference),
        "control_config_fingerprints": {
            str(key): value for key, value in control_fingerprints.items()
        },
        "training": training,
        "validation_artifacts": artifact_audit,
        "independent_gold": _gold_registration(manifest, manifest_file.parent),
        "thresholds": thresholds,
    }
    registry = Path(registry_path).resolve()
    if registry.exists():
        if _read_json_object(registry) != result:
            raise RuntimeError("Existing threshold registry differs; use a new output path")
    else:
        atomic_write_json(registry, result)
    return result


def _verify_frozen_registry(
    manifest_path: Path, registry_path: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[tuple[str, int], dict[str, Any]]]:
    manifest = _read_mapping(manifest_path)
    conflict_policy = _group_conflict_policy(manifest)
    runs = _run_index(manifest, manifest_path)
    registry = _read_json_object(registry_path)
    if registry.get("status") != "validation_thresholds_frozen_before_test_summary":
        raise RuntimeError("Threshold registry does not have the registered frozen status")
    if registry.get("protocol") != PROTOCOL or registry.get("role") != ROLE:
        raise RuntimeError("Threshold registry protocol/role mismatch")
    if registry.get("independent_confirmation") is not False:
        raise RuntimeError("Threshold registry must declare independent_confirmation=false")
    registry_grouping = registry.get("grouping")
    if not isinstance(registry_grouping, Mapping):
        raise RuntimeError("Threshold registry is missing grouping policy")
    if registry_grouping.get("unit") != "group_id" or registry_grouping.get(
        "conflict_policy"
    ) != conflict_policy:
        raise RuntimeError("Threshold registry grouping policy mismatch")
    if (
        registry.get("variants") != list(VARIANT_ORDER)
        or registry.get("seeds") != list(FINAL_SEEDS)
    ):
        raise RuntimeError("Threshold registry variant/seed set mismatch")
    if registry.get("manifest_sha256") != file_digest(manifest_path):
        raise RuntimeError("Suite manifest changed after threshold freeze")
    if Path(str(registry.get("manifest_path", ""))).resolve() != manifest_path.resolve():
        raise RuntimeError("Threshold registry references a different suite manifest path")
    script_path = Path(__file__).resolve()
    if registry.get("summarizer_sha256") != file_digest(script_path):
        raise RuntimeError("Summarizer code changed after threshold freeze")
    if Path(str(registry.get("summarizer_path", ""))).resolve() != script_path:
        raise RuntimeError("Threshold registry references a different summarizer path")
    expected_gold = _gold_registration(manifest, manifest_path.parent)
    if registry.get("independent_gold") != expected_gold:
        raise RuntimeError("Independent gold registration changed after threshold freeze")
    expected_training = _training_registration(
        manifest, manifest_path.parent, require_exists=True
    )
    if registry.get("training") != expected_training:
        raise RuntimeError("Common initial-checkpoint registration changed after freeze")
    initial_checkpoint = Path(expected_training["common_initial_checkpoint_path"])
    expected_keys = {f"{variant}/seed_{seed}" for variant in VARIANT_ORDER for seed in FINAL_SEEDS}
    artifacts = registry.get("validation_artifacts")
    if not isinstance(artifacts, Mapping) or set(artifacts) != expected_keys:
        raise RuntimeError("Frozen validation artifact registry is incomplete")
    configs: dict[tuple[str, int], dict[str, Any]] = {}
    grouped: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for variant in VARIANT_ORDER:
        for seed in FINAL_SEEDS:
            key = (variant, seed)
            run_key = f"{variant}/seed_{seed}"
            item = runs[key]
            frozen = artifacts[run_key]
            for name, path_key in (
                ("config_sha256", "config"),
                ("checkpoint_sha256", "checkpoint"),
                ("validation_predictions_sha256", "validation_predictions"),
            ):
                observed = file_digest(item[path_key])
                if frozen.get(name) != observed:
                    raise RuntimeError(f"Frozen artifact changed for {run_key}/{name}")
            config = _load_config(item["config"])
            _validate_variant_config(
                config,
                variant,
                seed,
                item["config"],
                initial_checkpoint,
            )
            configs[key] = config
            rows = _load_prediction_rows(
                item["validation_predictions"],
                split="val",
                checkpoint=item["checkpoint"],
                checkpoint_sha256=frozen["checkpoint_sha256"],
            )
            grouped[key] = _aggregate_groups(
                rows,
                conflict_policy=conflict_policy,
            )
            if frozen.get("tta_views") != int(rows[0]["tta_views"]):
                raise RuntimeError(f"Frozen validation TTA changed for {run_key}")
            if frozen.get("validation_group_target_sha256") != _group_target_sha256(grouped[key]):
                raise RuntimeError(f"Frozen validation groups changed for {run_key}")
            if frozen.get("group_conflict_audit") != _conflict_audit(grouped[key]):
                raise RuntimeError(f"Frozen validation conflict audit changed for {run_key}")
    fingerprints = _verify_controlled_configs(configs)
    if registry.get("control_config_fingerprints") != {
        str(key): value for key, value in fingerprints.items()
    }:
        raise RuntimeError("Controlled-config fingerprints changed after threshold freeze")
    reference = grouped[(VARIANT_ORDER[0], FINAL_SEEDS[0])]
    if registry.get("validation_common_group_target_sha256") != _group_target_sha256(reference):
        raise RuntimeError("Frozen common validation group/target identity changed")
    if registry_grouping.get("validation_conflicts") != _conflict_audit(reference):
        raise RuntimeError("Frozen common validation conflict exclusion changed")
    for key, values in grouped.items():
        if (
            values["group_id"].tolist() != reference["group_id"].tolist()
            or values["target"].tolist() != reference["target"].tolist()
            or values["excluded_conflicting_group_id"].tolist()
            != reference["excluded_conflicting_group_id"].tolist()
        ):
            raise RuntimeError(f"Validation group identity/target mismatch for {key}")
    target_coverage = float(manifest["threshold"]["target_coverage"])
    for seed in FINAL_SEEDS:
        qualification = _qualification_components(
            grouped[(THRESHOLD_REFERENCE, seed)]
        )
        threshold, realized = _coverage_threshold(
            qualification["qualification_score"],
            target_coverage,
        )
        frozen = registry.get("thresholds", {}).get(str(seed), {})
        expected_metadata = {
            "reference_variant": THRESHOLD_REFERENCE,
            "score": THRESHOLD_SCORE,
            "selection_rule": THRESHOLD_SELECTION,
            "target_coverage": target_coverage,
            "validation_groups": len(grouped[(THRESHOLD_REFERENCE, seed)]["target"]),
        }
        for name, expected in expected_metadata.items():
            if frozen.get(name) != expected:
                raise RuntimeError(
                    f"Frozen threshold metadata mismatch for seed {seed}/{name}: "
                    f"expected={expected!r}, observed={frozen.get(name)!r}"
                )
        if not math.isclose(
            float(frozen.get("threshold", math.nan)),
            threshold,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise RuntimeError(f"Frozen validation threshold mismatch for seed {seed}")
        if not math.isclose(
            float(frozen.get("realized_validation_coverage", math.nan)),
            realized,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise RuntimeError(f"Frozen validation coverage mismatch for seed {seed}")
    return manifest, registry, runs


def _macro_f1(target: np.ndarray, prediction: np.ndarray) -> float:
    if set(target.tolist()) != set(range(4)):
        raise RuntimeError("Case Macro-F1 requires all four target classes")
    values = []
    for class_index in range(4):
        true_positive = int(np.sum((target == class_index) & (prediction == class_index)))
        false_positive = int(np.sum((target != class_index) & (prediction == class_index)))
        false_negative = int(np.sum((target == class_index) & (prediction != class_index)))
        denominator = 2 * true_positive + false_positive + false_negative
        values.append(0.0 if denominator == 0 else 2.0 * true_positive / denominator)
    return float(np.mean(values))


def _load_gold(registration: Mapping[str, Any]) -> dict[str, dict[str, dict[str, Any]]] | None:
    if registration.get("status") == "not_provided":
        return None
    path = Path(str(registration.get("path", "")))
    if file_digest(path) != registration.get("sha256"):
        raise RuntimeError("Independent gold file changed after threshold freeze")
    result: dict[str, dict[str, dict[str, Any]]] = {"val": {}, "test": {}}
    try:
        rows = list(read_jsonl(path))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot read independent gold {path}: {exc}") from exc
    for row in rows:
        split = row.get("split")
        group_id = str(row.get("group_id", ""))
        target = row.get("target")
        if split not in result or not group_id:
            raise RuntimeError("Independent gold requires split in {val,test} and group_id")
        if group_id in result[split]:
            raise RuntimeError(f"Duplicate independent-gold group: {split}/{group_id}")
        if isinstance(target, bool) or not isinstance(target, int) or target not in range(4):
            raise RuntimeError(f"Invalid independent-gold target for {split}/{group_id}")
        sufficient = row.get("evidence_sufficient")
        contradiction = row.get("critical_contradiction")
        if (sufficient is None) != (contradiction is None):
            raise RuntimeError(
                "Evidence gold must provide both sufficient and contradiction or neither: "
                f"{split}/{group_id}"
            )
        if sufficient is not None and (
            not isinstance(sufficient, bool) or not isinstance(contradiction, bool)
        ):
            raise RuntimeError(f"Evidence gold values must be booleans: {split}/{group_id}")
        hard = row.get("hard_confounder")
        if hard is not None and not isinstance(hard, bool):
            raise RuntimeError(f"hard_confounder must be boolean or null: {split}/{group_id}")
        result[split][group_id] = {
            "target": target,
            "evidence_sufficient": sufficient,
            "critical_contradiction": contradiction,
            "hard_confounder": hard,
        }
    return result


def _external_metrics(
    grouped: Mapping[str, np.ndarray],
    prediction: np.ndarray,
    gold: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, Any]:
    if gold is None:
        return {
            "hard_confounder_fpr": {
                "status": "not_estimable",
                "value": None,
                "support": 0,
                "reason": "Independent clinician hard-confounder labels were not registered.",
            },
            "evidence_qualified_accuracy": {
                "status": "not_estimable",
                "value": None,
                "support": 0,
                "reason": (
                    "Independent clinician evidence-sufficiency and critical-contradiction "
                    "labels were not registered."
                ),
            },
        }
    hard_values: list[bool] = []
    evidence_values: list[bool] = []
    for index, group_id in enumerate(grouped["group_id"].tolist()):
        item = gold.get(str(group_id))
        if item is None:
            continue
        target = int(grouped["target"][index])
        if item["target"] != target:
            raise RuntimeError(f"Independent-gold target mismatch for test group {group_id}")
        if item["hard_confounder"] is True and target == 0:
            hard_values.append(int(prediction[index]) != 0)
        if item["evidence_sufficient"] is not None:
            evidence_valid = bool(item["evidence_sufficient"]) and not bool(
                item["critical_contradiction"]
            )
            evidence_values.append(bool(int(prediction[index]) == target) and evidence_valid)
    return {
        "hard_confounder_fpr": {
            "status": "external_gold" if hard_values else "not_estimable",
            "value": float(np.mean(hard_values)) if hard_values else None,
            "support": len(hard_values),
            "definition": (
                "positive case prediction among independently labelled "
                "hard-confounder NILM groups"
            ),
        },
        "evidence_qualified_accuracy": {
            "status": "external_gold" if evidence_values else "not_estimable",
            "value": float(np.mean(evidence_values)) if evidence_values else None,
            "support": len(evidence_values),
            "definition": (
                "case correct AND clinician evidence sufficient AND no clinician "
                "critical contradiction, "
                "divided by independently evidence-labelled groups"
            ),
        },
    }


def _run_metrics(
    grouped: Mapping[str, np.ndarray],
    threshold: float,
    gold: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, Any]:
    target = grouped["target"]
    probability = grouped["diagnosis_probability"]
    prediction = probability.argmax(axis=1)
    correct = prediction == target
    qualification = _qualification_components(grouped)
    accepted = qualification["qualification_score"] >= float(threshold)
    external = _external_metrics(grouped, prediction, gold)
    compatibility = grouped["dec_compatibility"]
    proxy_joint = float(np.mean(correct & accepted))
    selective = float(np.mean(correct[accepted])) if accepted.any() else None
    return {
        "support_groups": int(len(target)),
        "case_macro_f1": _macro_f1(target, prediction),
        "compatibility_accuracy": float(np.mean(compatibility.argmax(axis=1) == target)),
        "target_margin_mean": float(np.mean(_target_margin(grouped))),
        "hard_confounder_fpr": external["hard_confounder_fpr"],
        "evidence_qualified_accuracy": external["evidence_qualified_accuracy"],
        "rejection_rate": float(np.mean(~accepted)),
        "validation_fixed_threshold": float(threshold),
        "internal_proxy": {
            "status": "model_internal_not_clinical_gold",
            "joint_correct_and_model_accepted_rate": proxy_joint,
            "case_accuracy_among_model_accepted": selective,
            "accepted_groups": int(accepted.sum()),
            "definition": (
                "Acceptance jointly uses predicted-class sufficiency, contradiction, "
                "and DEC compatibility margin at the frozen Full-DEC validation "
                "threshold; it is not evidence-validity accuracy."
            ),
        },
    }


def _group_result_rows(
    grouped: Mapping[str, np.ndarray],
    *,
    variant: str,
    seed: int,
    threshold: float,
    gold: Mapping[str, Mapping[str, Any]] | None,
    config_sha256: str,
    checkpoint_sha256: str,
    test_predictions_sha256: str,
) -> list[dict[str, Any]]:
    target = grouped["target"]
    probability = grouped["diagnosis_probability"]
    compatibility = grouped["dec_compatibility"]
    prediction = probability.argmax(axis=1)
    qualification = _qualification_components(grouped)
    predicted_margin = qualification["predicted_class_compatibility_margin"]
    target_margin = _target_margin(grouped)
    rows: list[dict[str, Any]] = []
    for index, group_id in enumerate(grouped["group_id"].tolist()):
        label = None if gold is None else gold.get(str(group_id))
        if label is not None and label["target"] != int(target[index]):
            raise RuntimeError(f"Independent-gold target mismatch for test group {group_id}")
        rows.append(
            {
                "variant": variant,
                "seed": int(seed),
                "group_id": str(group_id),
                "target": int(target[index]),
                "prediction": int(prediction[index]),
                "correct": bool(prediction[index] == target[index]),
                "diagnosis_probability": probability[index].tolist(),
                "dec_compatibility": compatibility[index].tolist(),
                "predicted_class_compatibility_margin": float(predicted_margin[index]),
                "predicted_class_sufficiency": float(
                    qualification["predicted_class_sufficiency"][index]
                ),
                "predicted_class_contradiction": float(
                    qualification["predicted_class_contradiction"][index]
                ),
                "normalized_predicted_class_compatibility_margin": float(
                    qualification[
                        "normalized_predicted_class_compatibility_margin"
                    ][index]
                ),
                "qualification_score": float(qualification["qualification_score"][index]),
                "target_compatibility_margin": float(target_margin[index]),
                "validation_fixed_threshold": float(threshold),
                "model_accepted": bool(
                    qualification["qualification_score"][index] >= float(threshold)
                ),
                "hard_confounder_gold": None if label is None else label["hard_confounder"],
                "evidence_sufficient_gold": (
                    None if label is None else label["evidence_sufficient"]
                ),
                "critical_contradiction_gold": (
                    None if label is None else label["critical_contradiction"]
                ),
                "config_sha256": config_sha256,
                "checkpoint_sha256": checkpoint_sha256,
                "test_predictions_sha256": test_predictions_sha256,
            }
        )
    return rows


def _mean_sd(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": float(statistics.fmean(values)),
        "sample_sd": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "n_seeds": len(values),
    }


def analyze(
    manifest_path: str | Path, registry_path: str | Path
) -> dict[str, Any]:
    manifest_file = Path(manifest_path).resolve()
    registry_file = Path(registry_path).resolve()
    manifest, registry, runs = _verify_frozen_registry(manifest_file, registry_file)
    conflict_policy = _group_conflict_policy(manifest)
    gold_all = _load_gold(registry["independent_gold"])
    gold_test = None if gold_all is None else gold_all["test"]
    grouped_runs: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    run_results: dict[str, Any] = {}
    test_audit: dict[str, Any] = {}
    group_results: list[dict[str, Any]] = []
    for variant in VARIANT_ORDER:
        for seed in FINAL_SEEDS:
            key = (variant, seed)
            item = runs[key]
            checkpoint_sha256 = file_digest(item["checkpoint"])
            rows = _load_prediction_rows(
                item["test_predictions"],
                split="test",
                checkpoint=item["checkpoint"],
                checkpoint_sha256=checkpoint_sha256,
            )
            frozen_tta = registry["validation_artifacts"][
                f"{variant}/seed_{seed}"
            ]["tta_views"]
            if int(rows[0]["tta_views"]) != int(frozen_tta):
                raise RuntimeError(
                    f"Validation/test TTA mismatch for {variant}/seed_{seed}"
                )
            grouped = _aggregate_groups(
                rows,
                conflict_policy=conflict_policy,
            )
            grouped_runs[key] = grouped
            threshold = float(registry["thresholds"][str(seed)]["threshold"])
            run_key = f"{variant}/seed_{seed}"
            run_results[run_key] = _run_metrics(grouped, threshold, gold_test)
            config_sha256 = file_digest(item["config"])
            test_predictions_sha256 = file_digest(item["test_predictions"])
            test_audit[run_key] = {
                "config_sha256": config_sha256,
                "checkpoint_sha256": checkpoint_sha256,
                "test_predictions_path": str(item["test_predictions"]),
                "test_predictions_sha256": test_predictions_sha256,
                "test_records": len(rows),
                "test_input_groups": len({str(row["group_id"]) for row in rows}),
                "test_groups": len(grouped["target"]),
                "test_group_target_sha256": _group_target_sha256(grouped),
                "group_conflict_audit": _conflict_audit(grouped),
                "tta_views": int(rows[0]["tta_views"]),
            }
            group_results.extend(
                _group_result_rows(
                    grouped,
                    variant=variant,
                    seed=seed,
                    threshold=threshold,
                    gold=gold_test,
                    config_sha256=config_sha256,
                    checkpoint_sha256=checkpoint_sha256,
                    test_predictions_sha256=test_predictions_sha256,
                )
            )
    reference = grouped_runs[(VARIANT_ORDER[0], FINAL_SEEDS[0])]
    for key, grouped in grouped_runs.items():
        if grouped["group_id"].tolist() != reference["group_id"].tolist():
            raise RuntimeError(f"Test group identity mismatch for {key}")
        if grouped["target"].tolist() != reference["target"].tolist():
            raise RuntimeError(f"Test target mismatch for {key}")
        if (
            grouped["excluded_conflicting_group_id"].tolist()
            != reference["excluded_conflicting_group_id"].tolist()
        ):
            raise RuntimeError(f"Test conflict exclusion mismatch for {key}")
    summaries: dict[str, Any] = {}
    for variant in VARIANT_ORDER:
        values = [run_results[f"{variant}/seed_{seed}"] for seed in FINAL_SEEDS]
        external_summary: dict[str, Any] = {}
        for metric in ("hard_confounder_fpr", "evidence_qualified_accuracy"):
            metric_values = [item[metric] for item in values]
            available = [
                float(item["value"])
                for item in metric_values
                if item["value"] is not None
            ]
            if len(available) == len(FINAL_SEEDS):
                external_summary[metric] = {
                    "status": "external_gold",
                    **_mean_sd(available),
                    "support_per_seed": [int(item["support"]) for item in metric_values],
                }
            else:
                external_summary[metric] = {
                    "status": "not_estimable",
                    "mean": None,
                    "sample_sd": None,
                    "n_seeds": len(available),
                    "support_per_seed": [int(item["support"]) for item in metric_values],
                }
        summaries[variant] = {
            "label": VARIANT_LABELS[variant],
            "case_macro_f1": _mean_sd([float(item["case_macro_f1"]) for item in values]),
            "compatibility_accuracy": {
                "status": "internal_proxy",
                **_mean_sd([float(item["compatibility_accuracy"]) for item in values]),
            },
            "target_margin_mean": {
                "status": "internal_proxy",
                **_mean_sd([float(item["target_margin_mean"]) for item in values]),
            },
            **external_summary,
            "rejection_rate": {
                "status": "internal_validation_fixed_operating_point",
                **_mean_sd([float(item["rejection_rate"]) for item in values]),
            },
            "internal_proxy_joint_correct_and_accepted": {
                "status": "internal_proxy_not_evidence_accuracy",
                **_mean_sd(
                    [
                        float(item["internal_proxy"]["joint_correct_and_model_accepted_rate"])
                        for item in values
                    ]
                ),
            },
        }
    result = {
        "status": "complete",
        "protocol": {
            "name": PROTOCOL,
            "role": ROLE,
            "independent_confirmation": False,
            "case_f1_probability": "raw hierarchical case-head diagnosis_probability",
            "group_aggregation": "mean within independent group_id",
            "group_conflict_policy": conflict_policy,
            "threshold_score": THRESHOLD_SCORE,
            "deployment_qualification": (
                "minimum of predicted-class sufficiency, one minus predicted-class "
                "contradiction, and normalized predicted-class compatibility margin"
            ),
            "threshold_reference": THRESHOLD_REFERENCE,
            "threshold_selection": THRESHOLD_SELECTION,
            "thresholds_selected_on": "validation only",
            "test_used_for_threshold_selection": False,
            "claim_boundary": (
                "Compatibility, margin, rejection, and accepted-case proxy values are "
                "model-internal. Hard-confounder FPR and Evidence-qualified Accuracy are "
                "reported only with frozen independent clinician labels."
            ),
        },
        "input_audit": {
            "manifest_path": str(manifest_file),
            "manifest_sha256": file_digest(manifest_file),
            "threshold_registry_path": str(registry_file),
            "threshold_registry_sha256": file_digest(registry_file),
            "summarizer_path": str(Path(__file__).resolve()),
            "summarizer_sha256": file_digest(Path(__file__).resolve()),
            "test_common_group_target_sha256": _group_target_sha256(reference),
            "test_conflicts": _conflict_audit(reference),
            "test_groups": len(reference["target"]),
            "independent_gold": registry["independent_gold"],
            "training": registry["training"],
            "validation_artifacts": registry["validation_artifacts"],
            "test_artifacts": test_audit,
        },
        "thresholds": registry["thresholds"],
        "runs": run_results,
        "group_results": group_results,
        "variant_summaries": summaries,
    }
    return result


def _format_summary(value: Mapping[str, Any], *, percent: bool) -> str:
    mean = value.get("mean")
    spread = value.get("sample_sd")
    if mean is None:
        return "NA"
    factor = 100.0 if percent else 1.0
    return f"{factor * float(mean):.2f} ± {factor * float(spread):.2f}"


def render_markdown(result: Mapping[str, Any]) -> str:
    lines = [
        "# DEC evidence-validity comparison",
        "",
        "> **Claim boundary:** Compatibility, target margin and rejection are internal DEC "
        "measurements. A validation-derived model threshold is not a clinician gold standard. "
        "Hard-confounder FPR and Evidence-qualified Accuracy remain NA unless a frozen, blinded "
        "independent clinician reference is registered.",
        "",
        "Values are mean ± sample SD across the three registered seeds. Case F1 is computed "
        "from raw case-head probabilities on identical independent source groups.",
        "",
        "| Variant | Case F1 ↑ (%) | Compatibility Accuracy ↑ (%) | Mean margin ↑ | "
        "Hard-confounder FPR ↓ (%) | Evidence-qualified Accuracy ↑ (%) | Rejection ↓ (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in VARIANT_ORDER:
        item = result["variant_summaries"][variant]
        lines.append(
            f"| {item['label']} | "
            f"{_format_summary(item['case_macro_f1'], percent=True)} | "
            f"{_format_summary(item['compatibility_accuracy'], percent=True)}† | "
            f"{_format_summary(item['target_margin_mean'], percent=False)}† | "
            f"{_format_summary(item['hard_confounder_fpr'], percent=True)} | "
            f"{_format_summary(item['evidence_qualified_accuracy'], percent=True)} | "
            f"{_format_summary(item['rejection_rate'], percent=True)}† |"
        )
    lines.extend(
        [
            "",
            "† Internal model metric or internal validation-fixed operating point; it is not "
            "direct evidence-validity accuracy.",
            "",
            "## Frozen validation thresholds",
            "",
            "Thresholds use only the Full DEC validation deployment-qualification score. "
            "That score is the minimum of predicted-class sufficiency, one minus "
            "predicted-class contradiction, and normalized predicted-class compatibility "
            "margin. "
            "For each seed, the registered order statistic attains at least the prespecified "
            "validation coverage; the same seed-specific threshold is then applied unchanged "
            "to every variant on test.",
            "",
            "| Seed | Threshold | Target coverage | Realized validation coverage |",
            "|---:|---:|---:|---:|",
        ]
    )
    for seed in FINAL_SEEDS:
        item = result["thresholds"][str(seed)]
        lines.append(
            f"| {seed} | {float(item['threshold']):.6f} | "
            f"{100 * float(item['target_coverage']):.2f}% | "
            f"{100 * float(item['realized_validation_coverage']):.2f}% |"
        )
    proxy = result["variant_summaries"]
    lines.extend(
        [
            "",
            "## Internal selective proxy (not for the Evidence-qualified Accuracy column)",
            "",
            "`Correct AND model-accepted` is retained only for diagnostics. It must not be "
            "renamed Evidence-qualified Accuracy or cited as clinician validation.",
            "",
            "| Variant | Correct AND model-accepted (%) |",
            "|---|---:|",
        ]
    )
    for variant in VARIANT_ORDER:
        item = proxy[variant]
        lines.append(
            f"| {item['label']} | "
            f"{_format_summary(item['internal_proxy_joint_correct_and_accepted'], percent=True)}† |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Threshold registry SHA-256: "
            f"`{result['input_audit']['threshold_registry_sha256']}`.",
            "- Common test group/target SHA-256: "
            f"`{result['input_audit']['test_common_group_target_sha256']}`.",
            "- Groups with conflicting record-level targets were excluded in full using the "
            f"pre-registered `{GROUP_CONFLICT_POLICY}` rule: "
            f"{result['input_audit']['test_conflicts']['excluded_group_count']} test groups.",
            "- All five variants × three seeds, resolved configs, checkpoints, validation "
            "predictions and test predictions were checked. Prediction rows were required to "
            "bind the exact checkpoint path and SHA-256.",
            "- This retrospective mechanism comparison is not independent confirmation or "
            "external validation.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_outputs(result: Mapping[str, Any], output_dir: str | Path) -> dict[str, str]:
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "dec_evidence_validity_summary.json"
    csv_path = output / "dec_evidence_validity_summary.csv"
    markdown_path = output / "dec_evidence_validity_summary.md"
    group_path = output / "dec_evidence_validity_group_results.jsonl"
    atomic_write_json(json_path, dict(result))
    rows: list[dict[str, Any]] = []
    for variant in VARIANT_ORDER:
        item = result["variant_summaries"][variant]
        rows.append(
            {
                "variant": variant,
                "label": item["label"],
                "case_macro_f1_mean": item["case_macro_f1"]["mean"],
                "case_macro_f1_sample_sd": item["case_macro_f1"]["sample_sd"],
                "compatibility_accuracy_mean": item["compatibility_accuracy"]["mean"],
                "compatibility_accuracy_status": item["compatibility_accuracy"]["status"],
                "target_margin_mean": item["target_margin_mean"]["mean"],
                "target_margin_status": item["target_margin_mean"]["status"],
                "hard_confounder_fpr_mean": item["hard_confounder_fpr"]["mean"],
                "hard_confounder_fpr_status": item["hard_confounder_fpr"]["status"],
                "evidence_qualified_accuracy_mean": item["evidence_qualified_accuracy"]["mean"],
                "evidence_qualified_accuracy_status": item["evidence_qualified_accuracy"]["status"],
                "rejection_rate_mean": item["rejection_rate"]["mean"],
                "rejection_rate_status": item["rejection_rate"]["status"],
                "internal_proxy_joint_correct_and_accepted_mean": item[
                    "internal_proxy_joint_correct_and_accepted"
                ]["mean"],
            }
        )
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=output, delete=False
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        temporary = handle.name
    os.replace(temporary, csv_path)
    atomic_write_jsonl(group_path, result["group_results"])
    _atomic_write_text(markdown_path, render_markdown(result))
    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "markdown": str(markdown_path),
        "group_jsonl": str(group_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", required=True, choices=("freeze-thresholds", "summarize")
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--threshold-registry", required=True)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    if args.stage == "freeze-thresholds":
        result = freeze_thresholds(args.manifest, args.threshold_registry)
    else:
        if not args.output_dir:
            parser.error("--output-dir is required for --stage summarize")
        result = analyze(args.manifest, args.threshold_registry)
        result = {"summary": result, "outputs": write_outputs(result, args.output_dir)}
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
