#!/usr/bin/env python3
"""Audit and summarize the frozen four-arm equal-supervision experiment.

This command is intentionally fail closed.  It will not emit a paper table unless
the complete registered suite exists, the pre-test freeze registry is unchanged,
every registered artifact matches its SHA-256 digest, and every arm/seed evaluates
the same historical groups with identical targets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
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

from scripts.compare_historical_test_predictions import (
    CALIBRATION_METRICS,
    CLASS_RECALL_METRICS,
    DIAGNOSTIC_METRICS,
    GroupedRun,
    exact_mcnemar,
    hierarchical_paired_bootstrap,
)
from tbsv6.evaluation.equal_supervision import EXPECTED_VARIANTS
from tbsv6.evaluation.grouped import aggregate_group_predictions_positive_mil
from tbsv6.evaluation.metrics import (
    binary_screening_metrics,
    calibration_metrics,
    classification_metrics,
)
from tbsv6.io import atomic_write_json, file_digest, read_jsonl


FINAL_SEEDS = (260830, 260831, 260832)
PROTOCOL = "equal_supervision_historical_semantic_stage_v1"
ROLE = "historical_semantic_stage_controlled_comparison"
OUTPUT_STEM = "equal_supervision_historical_summary"

VARIANT_LABELS = {
    "flat_multitask_independent": "Flat multi-task (independent heads)",
    "hierarchical_independent_heads": "Hierarchical independent heads",
    "hierarchical_learned_prototypes": "Hierarchical learned prototypes",
    "hierarchical_learned_prototypes_dec": "Hierarchical learned prototypes + DEC",
}

PRIMARY_CONTRASTS = (
    (
        "flat_to_hierarchical_independent",
        "flat_multitask_independent",
        "hierarchical_independent_heads",
    ),
    (
        "hierarchical_independent_to_learned_prototypes",
        "hierarchical_independent_heads",
        "hierarchical_learned_prototypes",
    ),
    (
        "learned_prototypes_to_dec",
        "hierarchical_learned_prototypes",
        "hierarchical_learned_prototypes_dec",
    ),
)

FROZEN_ARTIFACT_PATHS = {
    "resolved_config": "resolved_config.yaml",
    "run_protocol": "run_protocol.json",
    "checkpoint": "checkpoint/best.pt",
    "checkpoint_success": "checkpoint/SUCCESS.json",
    "validation_predictions": "val_predictions.jsonl",
    "validation_metrics": "validation_metrics.json",
}


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"Required audit artifact is missing: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read audit artifact {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected a JSON object: {path}")
    return value


def _expected_run_keys() -> tuple[str, ...]:
    return tuple(
        f"{variant}/seed_{seed}"
        for variant in EXPECTED_VARIANTS
        for seed in FINAL_SEEDS
    )


def _require_exact_members(
    observed: Sequence[Any], expected: Sequence[Any], label: str
) -> None:
    observed_values = list(observed)
    expected_values = list(expected)
    if observed_values != expected_values:
        raise RuntimeError(
            f"{label} must equal the registered ordered values: "
            f"expected={expected_values}, observed={observed_values}"
        )


def _require_exact_run_keys(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RuntimeError(f"{label} must be a JSON object")
    expected = set(_expected_run_keys())
    observed = set(value)
    if observed != expected:
        raise RuntimeError(
            f"{label} must contain exactly the 12 registered runs: "
            f"missing={sorted(expected - observed)}, extra={sorted(observed - expected)}"
        )
    return value


def _verify_digest(path: Path, expected: Any, label: str) -> str:
    if not path.is_file():
        raise RuntimeError(f"{label} is missing: {path}")
    observed = file_digest(path)
    if not isinstance(expected, str) or observed != expected:
        raise RuntimeError(
            f"SHA-256 mismatch for {label}: expected={expected!r}, observed={observed}"
        )
    return observed


def _load_prediction_rows(path: Path) -> list[dict[str, Any]]:
    try:
        rows = list(read_jsonl(path))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot read prediction artifact {path}: {exc}") from exc
    if not rows:
        raise RuntimeError(f"Prediction artifact is empty: {path}")
    return rows


def _verify_checkpoint_binding(
    rows: Sequence[Mapping[str, Any]],
    *,
    checkpoint_path: Path,
    checkpoint_sha256: str,
    label: str,
) -> None:
    row_hashes = {str(row.get("checkpoint_sha256", "")) for row in rows}
    if row_hashes != {checkpoint_sha256}:
        raise RuntimeError(
            f"{label} is not bound to the frozen checkpoint digest: {sorted(row_hashes)}"
        )
    row_paths = {Path(str(row.get("checkpoint", ""))).resolve() for row in rows}
    if row_paths != {checkpoint_path.resolve()}:
        raise RuntimeError(
            f"{label} references an unexpected checkpoint path: "
            f"{sorted(map(str, row_paths))}"
        )


def verify_frozen_complete_suite(results_root: str | Path) -> dict[str, Any]:
    """Verify both registries and all 12 frozen/test run artifacts."""
    root = Path(results_root).resolve()
    freeze_path = root / "frozen_suite.json"
    complete_path = root / "historical_test_complete.json"
    frozen = _read_json_object(freeze_path)
    complete = _read_json_object(complete_path)

    if frozen.get("status") != "frozen_before_historical_test":
        raise RuntimeError("frozen_suite.json does not have the frozen-before-test status")
    if complete.get("status") != "historical_test_complete":
        raise RuntimeError(
            "historical_test_complete.json does not declare historical_test_complete"
        )
    if frozen.get("protocol") != PROTOCOL or frozen.get("role") != ROLE:
        raise RuntimeError(
            "Frozen suite is not the registered historical semantic-stage protocol"
        )
    if frozen.get("independent_confirmation") is not False:
        raise RuntimeError("Frozen suite must explicitly set independent_confirmation=false")
    _require_exact_members(frozen.get("variants", []), tuple(EXPECTED_VARIANTS), "variants")
    _require_exact_members(frozen.get("seeds", []), FINAL_SEEDS, "seeds")

    freeze_sha256 = _verify_digest(
        freeze_path,
        complete.get("freeze_registry_sha256"),
        "freeze registry referenced by historical_test_complete.json",
    )
    if complete.get("runtime_environment") != frozen.get("runtime_environment"):
        raise RuntimeError("Freeze and historical-test runtime environments differ")

    suite_plan_path = root / "suite_plan.json"
    suite_plan_sha256 = _verify_digest(
        suite_plan_path,
        frozen.get("suite_plan_sha256"),
        "suite plan referenced by frozen_suite.json",
    )
    plan = _read_json_object(suite_plan_path)
    if plan.get("protocol") != PROTOCOL or plan.get("role") != ROLE:
        raise RuntimeError("suite_plan.json protocol/role does not match the registry")
    if plan.get("independent_confirmation") is not False:
        raise RuntimeError("suite_plan.json must set independent_confirmation=false")
    if plan.get("runtime_environment") != frozen.get("runtime_environment"):
        raise RuntimeError("Plan, freeze, and historical-test runtime environments differ")
    _require_exact_members(plan.get("variants", []), tuple(EXPECTED_VARIANTS), "plan variants")
    _require_exact_members(plan.get("seeds", []), FINAL_SEEDS, "plan seeds")

    frozen_runs = _require_exact_run_keys(frozen.get("runs"), "frozen_suite.runs")
    completed_runs = _require_exact_run_keys(
        complete.get("runs"), "historical_test_complete.runs"
    )
    discovered = {
        str(path.relative_to(root))
        for path in root.glob("*/seed_*")
        if path.is_dir()
    }
    expected_directories = set(_expected_run_keys())
    if discovered != expected_directories:
        raise RuntimeError(
            "On-disk run directories do not equal the registered suite: "
            f"missing={sorted(expected_directories - discovered)}, "
            f"extra={sorted(discovered - expected_directories)}"
        )

    run_audit: dict[str, Any] = {}
    for run_key in _expected_run_keys():
        run_directory = root / run_key
        frozen_hashes = frozen_runs[run_key]
        if not isinstance(frozen_hashes, dict):
            raise RuntimeError(f"Frozen artifact registry is malformed for {run_key}")
        if set(frozen_hashes) != set(FROZEN_ARTIFACT_PATHS):
            raise RuntimeError(
                f"Frozen artifact keys are incomplete for {run_key}: "
                f"expected={sorted(FROZEN_ARTIFACT_PATHS)}, "
                f"observed={sorted(frozen_hashes)}"
            )
        observed_frozen_hashes = {
            name: _verify_digest(
                run_directory / relative,
                frozen_hashes[name],
                f"{run_key}/{name}",
            )
            for name, relative in FROZEN_ARTIFACT_PATHS.items()
        }

        protocol = _read_json_object(run_directory / "run_protocol.json")
        variant, seed_text = run_key.split("/seed_", maxsplit=1)
        if (
            protocol.get("protocol") != PROTOCOL
            or protocol.get("variant") != variant
            or protocol.get("seed") != int(seed_text)
            or protocol.get("suite_plan_sha256") != suite_plan_sha256
            or protocol.get("resolved_config_sha256")
            != observed_frozen_hashes["resolved_config"]
            or protocol.get("runtime_environment") != frozen.get("runtime_environment")
        ):
            raise RuntimeError(f"Run protocol identity/fingerprint mismatch for {run_key}")

        validation_metrics = _read_json_object(
            run_directory / "validation_metrics.json"
        )
        if (
            validation_metrics.get("protocol", {}).get("prediction_sha256")
            != observed_frozen_hashes["validation_predictions"]
        ):
            raise RuntimeError(
                f"Validation metrics are not bound to validation predictions for {run_key}"
            )
        checkpoint_path = run_directory / "checkpoint" / "best.pt"
        validation_rows = _load_prediction_rows(run_directory / "val_predictions.jsonl")
        if {str(row.get("split", "")) for row in validation_rows} != {"val"}:
            raise RuntimeError(f"Validation predictions have an invalid split for {run_key}")
        _verify_checkpoint_binding(
            validation_rows,
            checkpoint_path=checkpoint_path,
            checkpoint_sha256=observed_frozen_hashes["checkpoint"],
            label=f"{run_key}/val_predictions.jsonl",
        )

        completed_hashes = completed_runs[run_key]
        expected_test_keys = {
            "historical_test_predictions",
            "historical_test_metrics",
        }
        if not isinstance(completed_hashes, dict) or set(completed_hashes) != expected_test_keys:
            raise RuntimeError(
                f"Historical-test artifact registry is malformed for {run_key}"
            )
        test_predictions_path = run_directory / "historical_test_predictions.jsonl"
        test_metrics_path = run_directory / "historical_test_metrics.json"
        prediction_sha256 = _verify_digest(
            test_predictions_path,
            completed_hashes["historical_test_predictions"],
            f"{run_key}/historical_test_predictions",
        )
        metrics_sha256 = _verify_digest(
            test_metrics_path,
            completed_hashes["historical_test_metrics"],
            f"{run_key}/historical_test_metrics",
        )
        test_metrics = _read_json_object(test_metrics_path)
        metric_protocol = test_metrics.get("protocol", {})
        registered_protocol_values = {
            "split": "historical_test",
            "parameter_search": False,
            "aggregation": "single_record_identity_positive_mil",
            "conflict_policy": "exclude",
            "prediction_sha256": prediction_sha256,
        }
        for name, expected in registered_protocol_values.items():
            if metric_protocol.get(name) != expected:
                raise RuntimeError(
                    f"Historical-test metric protocol mismatch for {run_key}/{name}: "
                    f"expected={expected!r}, observed={metric_protocol.get(name)!r}"
                )
        test_rows = _load_prediction_rows(test_predictions_path)
        if {str(row.get("split", "")) for row in test_rows} != {"test"}:
            raise RuntimeError(f"Historical-test predictions have an invalid split for {run_key}")
        _verify_checkpoint_binding(
            test_rows,
            checkpoint_path=checkpoint_path,
            checkpoint_sha256=observed_frozen_hashes["checkpoint"],
            label=f"{run_key}/historical_test_predictions.jsonl",
        )
        run_audit[run_key] = {
            "frozen_artifacts": observed_frozen_hashes,
            "historical_test_predictions": prediction_sha256,
            "historical_test_metrics": metrics_sha256,
            "historical_test_records": len(test_rows),
        }

    return {
        "status": "pass",
        "results_root": str(root),
        "registered_run_count": len(run_audit),
        "frozen_suite_sha256": freeze_sha256,
        "historical_test_complete_sha256": file_digest(complete_path),
        "suite_plan_sha256": suite_plan_sha256,
        "runtime_environment": frozen.get("runtime_environment"),
        "runs": run_audit,
    }


def _probability_matrix(rows: Sequence[Mapping[str, Any]], name: str) -> np.ndarray:
    try:
        value = np.asarray([row[name] for row in rows], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Invalid or missing {name} in saved predictions") from exc
    if value.ndim != 2 or value.shape[1] != 4:
        raise RuntimeError(f"{name} must have shape [records, 4], observed={value.shape}")
    if not np.all(np.isfinite(value)) or np.any(value < 0.0):
        raise RuntimeError(f"{name} must contain finite non-negative values")
    sums = value.sum(axis=1)
    if not np.allclose(sums, 1.0, rtol=1e-5, atol=1e-6):
        raise RuntimeError(f"{name} rows must sum to one")
    return value / sums[:, None]


def _positive_probabilities(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    try:
        value = np.asarray([row["binary_probability"] for row in rows], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("Invalid or missing binary_probability in saved predictions") from exc
    if value.ndim != 2 or value.shape[1] != 2:
        raise RuntimeError(
            f"binary_probability must have shape [records, 2], observed={value.shape}"
        )
    if not np.all(np.isfinite(value)) or np.any(value < 0.0):
        raise RuntimeError("binary_probability must contain finite non-negative values")
    if not np.allclose(value.sum(axis=1), 1.0, rtol=1e-5, atol=1e-6):
        raise RuntimeError("binary_probability rows must sum to one")
    return value[:, 1]


def _assert_saved_metrics_match(
    saved: Mapping[str, Any], recomputed: Mapping[str, float], groups: int, run_key: str
) -> None:
    values = saved.get("metrics")
    if not isinstance(values, dict):
        raise RuntimeError(f"Saved metrics object is missing for {run_key}")
    for name in (*DIAGNOSTIC_METRICS, *CLASS_RECALL_METRICS):
        observed = values.get(name)
        expected = recomputed[name]
        if not isinstance(observed, (int, float)) or not math.isclose(
            float(observed), float(expected), rel_tol=1e-10, abs_tol=1e-12
        ):
            raise RuntimeError(
                f"Saved/recomputed metric mismatch for {run_key}/{name}: "
                f"saved={observed!r}, recomputed={expected}"
            )
    if values.get("support_groups") != groups:
        raise RuntimeError(
            f"Saved/recomputed group-count mismatch for {run_key}: "
            f"saved={values.get('support_groups')!r}, recomputed={groups}"
        )


def load_equal_supervision_run(
    results_root: str | Path, variant: str, seed: int
) -> GroupedRun:
    """Load one registered run and recompute its group-level measurements."""
    run_key = f"{variant}/seed_{seed}"
    run_directory = Path(results_root).resolve() / run_key
    path = run_directory / "historical_test_predictions.jsonl"
    rows = _load_prediction_rows(path)
    try:
        targets = np.asarray([row["target"] for row in rows], dtype=np.int64)
        group_ids = np.asarray([str(row["group_id"]) for row in rows], dtype=object)
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Invalid target/group_id in {path}") from exc
    if np.any((targets < 0) | (targets >= 4)):
        raise RuntimeError(f"Targets must be integer class indices 0..3: {path}")
    probabilities = _probability_matrix(rows, "diagnosis_probability")
    positive_probabilities = _positive_probabilities(rows)
    grouped_target, grouped_probability, grouped_ids, audit = (
        aggregate_group_predictions_positive_mil(
            targets,
            probabilities,
            positive_probabilities,
            group_ids,
            conflict_policy="exclude",
        )
    )
    if len(grouped_target) == 0:
        raise RuntimeError(f"No evaluable groups remain for {run_key}")
    values = classification_metrics(grouped_target, grouped_probability)
    calibration = calibration_metrics(grouped_target, grouped_probability, bins=15)
    if not all(math.isfinite(float(value)) for value in calibration.values()):
        raise RuntimeError(f"Non-finite calibration metric for {run_key}")
    saved_metrics = _read_json_object(run_directory / "historical_test_metrics.json")
    _assert_saved_metrics_match(saved_metrics, values, len(grouped_ids), run_key)
    binary = binary_screening_metrics(grouped_target, grouped_probability)
    return GroupedRun(
        model=variant,
        seed=int(seed),
        path=path,
        targets=grouped_target,
        probabilities=grouped_probability,
        group_ids=grouped_ids,
        metrics={name: float(values[name]) for name in DIAGNOSTIC_METRICS},
        binary_metrics={name: float(value) for name, value in binary.items()},
        class_recall={name: float(values[name]) for name in CLASS_RECALL_METRICS},
        calibration={name: float(calibration[name]) for name in CALIBRATION_METRICS},
        audit=audit,
    )


def _assert_common_groups_and_targets(
    loaded: Mapping[str, Mapping[int, GroupedRun]]
) -> tuple[np.ndarray, np.ndarray]:
    reference = loaded[next(iter(EXPECTED_VARIANTS))][FINAL_SEEDS[0]]
    reference_ids = reference.group_ids.tolist()
    for variant in EXPECTED_VARIANTS:
        for seed in FINAL_SEEDS:
            candidate = loaded[variant][seed]
            candidate_ids = candidate.group_ids.tolist()
            if candidate_ids != reference_ids:
                reference_set = set(reference_ids)
                candidate_set = set(candidate_ids)
                raise RuntimeError(
                    f"Historical group identity mismatch for {variant}/seed_{seed}: "
                    f"missing={sorted(reference_set - candidate_set)[:10]}, "
                    f"extra={sorted(candidate_set - reference_set)[:10]}, "
                    f"order_equal={candidate_ids == reference_ids}"
                )
            if not np.array_equal(candidate.targets, reference.targets):
                mismatch = int(np.flatnonzero(candidate.targets != reference.targets)[0])
                raise RuntimeError(
                    f"Historical target mismatch for {variant}/seed_{seed}, "
                    f"group={reference.group_ids[mismatch]}"
                )
            if candidate.probabilities.shape != reference.probabilities.shape:
                raise RuntimeError(
                    f"Class probability shape mismatch for {variant}/seed_{seed}"
                )
    return reference.group_ids, reference.targets


def _mean_sample_sd(values: Sequence[float]) -> dict[str, float]:
    if len(values) != len(FINAL_SEEDS):
        raise RuntimeError(
            f"Expected exactly {len(FINAL_SEEDS)} seed values, observed={len(values)}"
        )
    return {
        "mean": float(statistics.fmean(values)),
        "sample_sd": float(statistics.stdev(values)),
    }


def _group_target_sha256(group_ids: np.ndarray, targets: np.ndarray) -> str:
    payload = "".join(
        f"{group_id}\t{int(target)}\n"
        for group_id, target in zip(group_ids.tolist(), targets.tolist())
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def analyze_equal_supervision(
    results_root: str | Path,
    *,
    bootstrap_repetitions: int = 2000,
    confidence: float = 0.95,
    bootstrap_seed: int = 260826,
) -> dict[str, Any]:
    if bootstrap_repetitions <= 0:
        raise ValueError("bootstrap_repetitions must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    registry_audit = verify_frozen_complete_suite(results_root)
    root = Path(results_root).resolve()
    loaded = {
        variant: {
            seed: load_equal_supervision_run(root, variant, seed)
            for seed in FINAL_SEEDS
        }
        for variant in EXPECTED_VARIANTS
    }
    group_ids, targets = _assert_common_groups_and_targets(loaded)

    summaries: dict[str, Any] = {}
    for variant in EXPECTED_VARIANTS:
        runs = [loaded[variant][seed] for seed in FINAL_SEEDS]
        summaries[variant] = {
            "label": VARIANT_LABELS[variant],
            "seeds": list(FINAL_SEEDS),
            "groups_per_seed": [int(len(run.targets)) for run in runs],
            "diagnostic_metrics": {
                name: _mean_sample_sd([run.metrics[name] for run in runs])
                for name in DIAGNOSTIC_METRICS
            },
            "calibration_metrics": {
                name: _mean_sample_sd([run.calibration[name] for run in runs])
                for name in CALIBRATION_METRICS
            },
            "class_recall": {
                name: _mean_sample_sd([run.class_recall[name] for run in runs])
                for name in CLASS_RECALL_METRICS
            },
        }

    contrasts: dict[str, Any] = {}
    for contrast_id, reference_variant, candidate_variant in PRIMARY_CONTRASTS:
        pairs = [
            (loaded[reference_variant][seed], loaded[candidate_variant][seed])
            for seed in FINAL_SEEDS
        ]
        contrasts[contrast_id] = {
            "reference": reference_variant,
            "candidate": candidate_variant,
            "direction": "candidate_minus_reference",
            "matched_seeds": list(FINAL_SEEDS),
            "paired_difference": hierarchical_paired_bootstrap(
                pairs,
                repetitions=int(bootstrap_repetitions),
                confidence=float(confidence),
                seed=int(bootstrap_seed),
            ),
            "mcnemar_by_seed": [
                exact_mcnemar(reference, candidate)
                for reference, candidate in pairs
            ],
            "mcnemar_pooling": {
                "pooled_p_value": None,
                "reason": (
                    "The same historical groups recur across seeds; per-seed exact "
                    "McNemar tests are reported without pooling."
                ),
            },
        }

    script_path = Path(__file__).resolve()
    return {
        "title": "Four-arm equal-supervision historical semantic-stage comparison",
        "protocol": {
            "id": PROTOCOL,
            "role": ROLE,
            "historical_test": True,
            "independent_confirmation": False,
            "warning": (
                "Retrospective historical semantic-stage controlled comparison; not "
                "an independent confirmation or external validation result."
            ),
            "variants": list(EXPECTED_VARIANTS),
            "seeds": list(FINAL_SEEDS),
            "group_aggregation": "single_record_identity_positive_mil",
            "group_conflict_policy": "exclude",
            "pairing_requirement": (
                "exact ordered group identifiers and identical targets across all "
                "four variants and all three seeds"
            ),
            "bootstrap": (
                "paired hierarchical percentile bootstrap: resample seeds, then "
                "paired groups within each sampled seed"
            ),
            "bootstrap_repetitions": int(bootstrap_repetitions),
            "bootstrap_confidence": float(confidence),
            "bootstrap_seed": int(bootstrap_seed),
            "mcnemar": (
                "two-sided exact McNemar test separately for each seed; no pooled "
                "test across repeated historical groups"
            ),
            "calibration": (
                "recomputed from grouped probabilities: 15-bin equal-width top-label "
                "ECE, unscaled multiclass Brier, and multiclass NLL"
            ),
        },
        "input_audit": {
            **registry_audit,
            "summarizer_path": str(script_path),
            "summarizer_sha256": file_digest(script_path),
            "common_evaluated_groups": int(len(group_ids)),
            "common_group_target_sha256": _group_target_sha256(group_ids, targets),
        },
        "variant_summaries": summaries,
        "primary_adjacent_contrasts": contrasts,
    }


def _format_percent(values: Mapping[str, float]) -> str:
    return f"{100.0 * values['mean']:.2f} ± {100.0 * values['sample_sd']:.2f}"


def _format_difference(values: Mapping[str, Any]) -> str:
    point = 100.0 * float(values["point"])
    if values["lower"] is None or values["upper"] is None:
        return f"{point:+.2f} [CI unavailable]"
    return (
        f"{point:+.2f} "
        f"[{100.0 * float(values['lower']):+.2f}, "
        f"{100.0 * float(values['upper']):+.2f}]"
    )


def render_markdown(result: Mapping[str, Any]) -> str:
    protocol = result["protocol"]
    audit = result["input_audit"]
    summaries = result["variant_summaries"]
    contrasts = result["primary_adjacent_contrasts"]
    lines = [
        "# Four-arm equal-supervision historical semantic-stage comparison",
        "",
        "> **Claim boundary:** This is a retrospective historical semantic-stage "
        "controlled comparison. It is not an independent confirmation or external "
        "validation result.",
        "",
        "## Audit gate",
        "",
        f"- Registry status: `{audit['status']}`; all 12 registered runs verified.",
        f"- Seeds: {', '.join(map(str, protocol['seeds']))}.",
        f"- Common evaluated groups per run: {audit['common_evaluated_groups']}.",
        f"- Frozen suite SHA-256: `{audit['frozen_suite_sha256']}`.",
        f"- Historical-test completion SHA-256: "
        f"`{audit['historical_test_complete_sha256']}`.",
        f"- Common group/target SHA-256: `{audit['common_group_target_sha256']}`.",
        "- Every frozen config, run protocol, checkpoint, completion marker, validation "
        "prediction/metric file, and historical-test prediction/metric file matches its "
        "registered SHA-256 digest.",
        "- Saved diagnostic metrics were independently recomputed from the registered "
        "prediction files before this table was produced.",
        "",
        "## Diagnostic performance",
        "",
        "Values are mean ± sample SD across the three registered seeds.",
        "",
        "| Variant | Accuracy (%) | Balanced Accuracy (%) | Macro-F1 (%) | "
        "Macro-AUROC (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for variant in EXPECTED_VARIANTS:
        summary = summaries[variant]
        diagnostic = summary["diagnostic_metrics"]
        lines.append(
            f"| {summary['label']} | "
            + " | ".join(_format_percent(diagnostic[name]) for name in DIAGNOSTIC_METRICS)
            + " |"
        )

    lines.extend(
        [
            "",
            "## Calibration",
            "",
            "Calibration is recomputed on grouped historical-test predictions.",
            "",
            "| Variant | ECE15 | Multiclass Brier | NLL |",
            "|---|---:|---:|---:|",
        ]
    )
    for variant in EXPECTED_VARIANTS:
        summary = summaries[variant]
        calibration = summary["calibration_metrics"]
        lines.append(
            f"| {summary['label']} | "
            + " | ".join(
                f"{calibration[name]['mean']:.4f} ± "
                f"{calibration[name]['sample_sd']:.4f}"
                for name in CALIBRATION_METRICS
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Per-class recall",
            "",
            "| Variant | NILM (%) | LSIL (%) | HSIL (%) | SCC (%) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for variant in EXPECTED_VARIANTS:
        summary = summaries[variant]
        recall = summary["class_recall"]
        lines.append(
            f"| {summary['label']} | "
            + " | ".join(_format_percent(recall[name]) for name in CLASS_RECALL_METRICS)
            + " |"
        )

    lines.extend(
        [
            "",
            "## Pre-registered adjacent contrasts",
            "",
            "Differences are candidate minus reference in percentage points; brackets "
            f"are {100.0 * protocol['bootstrap_confidence']:.0f}% seed-then-group paired "
            "percentile-bootstrap intervals.",
            "",
            "| Contrast | Δ Accuracy (pp) | Δ Balanced Accuracy (pp) | "
            "Δ Macro-F1 (pp) | Δ Macro-AUROC (pp) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for contrast_id, _, _ in PRIMARY_CONTRASTS:
        comparison = contrasts[contrast_id]
        difference = comparison["paired_difference"]
        label = (
            f"{VARIANT_LABELS[comparison['reference']]} → "
            f"{VARIANT_LABELS[comparison['candidate']]}"
        )
        lines.append(
            f"| {label} | "
            + " | ".join(
                _format_difference(difference[name]) for name in DIAGNOSTIC_METRICS
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Exact McNemar checks",
            "",
            "Each p-value is a two-sided exact test within one seed. The same historical "
            "groups recur across seeds, so no pooled McNemar p-value is calculated.",
            "",
            "| Contrast | Seed | Candidate only correct | Reference only correct | "
            "Discordant | Exact p |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for contrast_id, _, _ in PRIMARY_CONTRASTS:
        comparison = contrasts[contrast_id]
        label = (
            f"{VARIANT_LABELS[comparison['reference']]} → "
            f"{VARIANT_LABELS[comparison['candidate']]}"
        )
        for row in comparison["mcnemar_by_seed"]:
            lines.append(
                f"| {label} | {row['seed']} | {row['candidate_only_correct']} | "
                f"{row['reference_only_correct']} | {row['discordant']} | "
                f"{row['exact_two_sided_p']:.6g} |"
            )

    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "The adjacent contrasts isolate the registered mechanism changes under matched "
            "supervision and training protocol on the historical cohort. They do not by "
            "themselves establish independent generalization, external validity, or direct "
            "clinical evidence quality.",
        ]
    )
    return "\n".join(lines) + "\n"


def _csv_rows(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant, summary in result["variant_summaries"].items():
        for section, row_type in (
            ("diagnostic_metrics", "absolute_diagnostic"),
            ("calibration_metrics", "calibration"),
            ("class_recall", "class_recall"),
        ):
            for metric, values in summary[section].items():
                rows.append(
                    {
                        "row_type": row_type,
                        "contrast": "",
                        "variant": variant,
                        "reference": "",
                        "candidate": "",
                        "seed": "",
                        "metric": metric,
                        "value": values["mean"],
                        "sample_sd": values["sample_sd"],
                        "ci_lower": "",
                        "ci_upper": "",
                        "p_value": "",
                        "candidate_only_correct": "",
                        "reference_only_correct": "",
                    }
                )
    for contrast_id, comparison in result["primary_adjacent_contrasts"].items():
        for metric, values in comparison["paired_difference"].items():
            rows.append(
                {
                    "row_type": "paired_difference",
                    "contrast": contrast_id,
                    "variant": "",
                    "reference": comparison["reference"],
                    "candidate": comparison["candidate"],
                    "seed": "",
                    "metric": metric,
                    "value": values["point"],
                    "sample_sd": "",
                    "ci_lower": values["lower"] if values["lower"] is not None else "",
                    "ci_upper": values["upper"] if values["upper"] is not None else "",
                    "p_value": "",
                    "candidate_only_correct": "",
                    "reference_only_correct": "",
                }
            )
        for row in comparison["mcnemar_by_seed"]:
            rows.append(
                {
                    "row_type": "mcnemar_exact",
                    "contrast": contrast_id,
                    "variant": "",
                    "reference": comparison["reference"],
                    "candidate": comparison["candidate"],
                    "seed": row["seed"],
                    "metric": "classification_correctness",
                    "value": "",
                    "sample_sd": "",
                    "ci_lower": "",
                    "ci_upper": "",
                    "p_value": row["exact_two_sided_p"],
                    "candidate_only_correct": row["candidate_only_correct"],
                    "reference_only_correct": row["reference_only_correct"],
                }
            )
    return rows


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(text)
        temporary = handle.name
    os.replace(temporary, path)


def write_outputs(result: Mapping[str, Any], output_dir: str | Path) -> dict[str, str]:
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / f"{OUTPUT_STEM}.json"
    csv_path = output / f"{OUTPUT_STEM}.csv"
    markdown_path = output / f"{OUTPUT_STEM}.md"
    atomic_write_json(json_path, result)
    fieldnames = [
        "row_type",
        "contrast",
        "variant",
        "reference",
        "candidate",
        "seed",
        "metric",
        "value",
        "sample_sd",
        "ci_lower",
        "ci_upper",
        "p_value",
        "candidate_only_correct",
        "reference_only_correct",
    ]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(_csv_rows(result))
    _atomic_write_text(csv_path, buffer.getvalue())
    _atomic_write_text(markdown_path, render_markdown(result))
    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "markdown": str(markdown_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        required=True,
        help="Frozen equal-supervision result root",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--bootstrap-seed", type=int, default=260826)
    args = parser.parse_args()
    result = analyze_equal_supervision(
        args.results_root,
        bootstrap_repetitions=args.bootstrap_repetitions,
        confidence=args.confidence,
        bootstrap_seed=args.bootstrap_seed,
    )
    paths = write_outputs(result, args.output_dir)
    print(json.dumps({"status": "complete", "outputs": paths}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
