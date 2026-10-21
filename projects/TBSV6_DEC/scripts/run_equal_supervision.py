#!/usr/bin/env python3
"""Run the registered four-arm historical semantic-stage comparison in phases.

The runner deliberately has no generic override option. It first trains and
evaluates every arm on validation, then freezes all checkpoint/config hashes.
Historical test export is a separate phase that is rejected until the complete
three-seed suite has been frozen.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

# PyTorch deterministic CUDA kernels require this to be set before torch is
# imported or CUDA is initialized. A single registered value avoids mixing
# environments across variants, seeds or resumed stages.
REQUIRED_CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def _configure_cublas_workspace_config() -> str:
    observed = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if observed is None:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = REQUIRED_CUBLAS_WORKSPACE_CONFIG
        return REQUIRED_CUBLAS_WORKSPACE_CONFIG
    if observed != REQUIRED_CUBLAS_WORKSPACE_CONFIG:
        raise RuntimeError(
            "CUBLAS_WORKSPACE_CONFIG conflicts with the registered equal-supervision "
            f"value: observed={observed!r}, required={REQUIRED_CUBLAS_WORKSPACE_CONFIG!r}"
        )
    return observed


ACTIVE_CUBLAS_WORKSPACE_CONFIG = _configure_cublas_workspace_config()

# Always resolve project modules from this exact checkout, not from a stale
# editable/site-packages installation on the training server.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import yaml

from tbsv6.config import load_yaml
from tbsv6.constants import CELL_PHENOTYPES, CONFOUNDERS, DIAGNOSES, MORPHOLOGY_EVIDENCE
from tbsv6.data.roi_linkage import rank_roi_rows
from tbsv6.evaluation.equal_supervision import (
    EXPECTED_VARIANTS,
    audit_equal_supervision_configs,
    resolve_seed_suite,
)
from tbsv6.io import atomic_write_json, file_digest, read_jsonl


FINAL_SEEDS = (260830, 260831, 260832)
DEFAULT_CONFIGS = (
    "configs/equal_supervision_flat_multitask_independent.yaml",
    "configs/equal_supervision_hierarchical_independent_heads.yaml",
    "configs/equal_supervision_hierarchical_learned_prototypes.yaml",
    "configs/equal_supervision_hierarchical_learned_prototypes_dec.yaml",
)
CRITICAL_CODE_PATHS = (
    "tbsv6/config.py",
    "tbsv6/constants.py",
    "tbsv6/data/datasets.py",
    "tbsv6/data/__init__.py",
    "tbsv6/data/roi_linkage.py",
    "tbsv6/data/schema.py",
    "tbsv6/dec.py",
    "tbsv6/evaluation/equal_supervision.py",
    "tbsv6/evaluation/grouped.py",
    "tbsv6/evaluation/metrics.py",
    "tbsv6/evaluation/run.py",
    "tbsv6/io.py",
    "tbsv6/models/blocks.py",
    "tbsv6/models/__init__.py",
    "tbsv6/models/diagnosis.py",
    "tbsv6/models/factory.py",
    "tbsv6/models/semproto.py",
    "tbsv6/training/engine.py",
    "tbsv6/training/losses.py",
    "tbsv6/training/runtime.py",
    "scripts/evaluate_positive_mil.py",
    "scripts/evaluate_dec.py",
    "scripts/export_dec_predictions.py",
    "scripts/run_equal_supervision.py",
)


def _repository_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPOSITORY_ROOT / path


def _output_path(value: str | Path) -> Path:
    return _repository_path(value).resolve()


def _atomic_write_yaml(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        yaml.safe_dump(value, handle, allow_unicode=True, sort_keys=False)
        temporary = handle.name
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _line_count(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(bool(line.strip()) for line in handle)


def _empty_label_counts() -> dict[str, int]:
    return {
        "diagnosis": 0,
        "binary": 0,
        "positive_subtype": 0,
        "roi_diagnosis": 0,
        "phenotype": 0,
        "evidence": 0,
        "confounder": 0,
        "clinical_ranker": 0,
        "ordinal": 0,
        "domain_adversarial": 0,
    }


def _group_overlap(groups: dict[str, set[str]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        values = sorted(groups.get(left, set()) & groups.get(right, set()))
        result[f"{left}_{right}"] = {
            "count": len(values),
            "examples": values[:20],
        }
    return result


def _assert_no_group_overlap(
    overlap: dict[str, dict[str, Any]], source: str
) -> None:
    failures = {
        name: value["count"]
        for name, value in overlap.items()
        if int(value["count"]) > 0
    }
    if failures:
        raise RuntimeError(f"Group leakage detected in {source}: {failures}")


def _split_manifest_audit(path: Path, semantic_roi_count: int) -> dict[str, Any]:
    split_names = ("train", "val", "test")
    eligible_rows = [
        row
        for row in read_jsonl(path)
        if str(row.get("split", "")) in split_names
        and row.get("quality_eligible") is True
        and row.get("diagnosis") in DIAGNOSES
    ]
    raw_groups: dict[str, set[str]] = {name: set() for name in split_names}
    for row in eligible_rows:
        raw_groups[str(row["split"])].add(str(row.get("group_id", "")))
    raw_overlap = _group_overlap(raw_groups)
    _assert_no_group_overlap(raw_overlap, "split_manifest")

    train_labels_by_group: dict[str, set[str]] = {}
    for row in eligible_rows:
        if row["split"] == "train":
            train_labels_by_group.setdefault(str(row.get("group_id", "")), set()).add(
                str(row["diagnosis"])
            )
    conflict_groups = {
        group_id for group_id, values in train_labels_by_group.items() if len(values) > 1
    }
    filtered_rows = [
        row
        for row in eligible_rows
        if row["split"] != "train" or str(row.get("group_id", "")) not in conflict_groups
    ]

    groups: dict[str, set[str]] = {name: set() for name in split_names}
    records: dict[str, int] = {name: 0 for name in ("train", "val", "test")}
    labels = {name: _empty_label_counts() for name in ("train", "val", "test")}
    for row in filtered_rows:
        split = str(row.get("split", ""))
        diagnosis = row.get("diagnosis")
        records[split] += 1
        groups[split].add(str(row.get("group_id", "")))
        counts = labels[split]
        counts["diagnosis"] += 1
        counts["binary"] += 1
        counts["ordinal"] += 1
        counts["domain_adversarial"] += 1
        if diagnosis != "NILM":
            counts["positive_subtype"] += 1

        cells = sorted(
            row.get("cells") or [],
            key=lambda cell: (
                int(cell.get("reader_count", 1)),
                float(cell.get("agreement") or 0.0),
                str(cell.get("annotation_id", "")),
            ),
            reverse=True,
        )
        cell_only = row.get("annotation_level") in {"cell_crop", "multifocus_cell"}
        if cell_only:
            cells = cells[:1]
        else:
            cells = cells[:semantic_roi_count]
        for cell in cells:
            if cell.get("label") in DIAGNOSES:
                counts["roi_diagnosis"] += 1
            if cell.get("phenotype") in CELL_PHENOTYPES:
                counts["phenotype"] += 1
            evidence = cell.get("evidence") or {}
            counts["evidence"] += sum(
                name in MORPHOLOGY_EVIDENCE and value is not None
                for name, value in evidence.items()
            )
            confounders = cell.get("confounders") or {}
            if cell.get("label") in DIAGNOSES or confounders:
                # SemAlignDataset exposes every confounder dimension as valid in
                # this situation, with absent entries serving as negatives.
                counts["confounder"] += len(CONFOUNDERS)
                counts["clinical_ranker"] += 1
        if cell_only and not cells:
            # This exactly mirrors SemAlignDataset's label fallback for a
            # multifocus/cell-crop record with no explicit CellAnnotation.
            counts["roi_diagnosis"] += 1
            counts["confounder"] += len(CONFOUNDERS)
            counts["clinical_ranker"] += 1

    overlap = _group_overlap(groups)
    return {
        "count_semantics": "post_training_conflict_filter_effective_semalign_labels",
        "excluded_training_conflict_groups": len(conflict_groups),
        "eligible_records_by_split": records,
        "groups_by_split": {name: len(values) for name, values in groups.items()},
        "raw_group_overlap": raw_overlap,
        "post_filter_group_overlap": overlap,
        "semantic_pretrain_valid_labels_by_split": labels,
        "semantic_pretrain_roi_count": int(semantic_roi_count),
    }


def _roi_manifest_audit(path: Path, roi_count: int) -> dict[str, Any]:
    split_names = ("train", "val", "test")
    source_rows = [
        row
        for row in read_jsonl(path)
        if str(row.get("split", "")) in split_names
        and row.get("diagnosis") in DIAGNOSES
    ]
    raw_groups: dict[str, set[str]] = {name: set() for name in split_names}
    for row in source_rows:
        raw_groups[str(row["split"])].add(str(row.get("group_id", "")))
    raw_overlap = _group_overlap(raw_groups)
    _assert_no_group_overlap(raw_overlap, "roi_manifest")

    train_labels_by_group: dict[str, set[str]] = {}
    for row in source_rows:
        if row["split"] == "train":
            train_labels_by_group.setdefault(str(row.get("group_id", "")), set()).add(
                str(row["diagnosis"])
            )
    conflict_groups = {
        group_id for group_id, values in train_labels_by_group.items() if len(values) > 1
    }
    filtered_rows = [
        row
        for row in source_rows
        if row["split"] != "train" or str(row.get("group_id", "")) not in conflict_groups
    ]

    groups: dict[str, set[str]] = {name: set() for name in split_names}
    records: dict[str, set[str]] = {name: set() for name in groups}
    rows: dict[str, int] = {name: 0 for name in groups}
    row_labels = {name: _empty_label_counts() for name in groups}
    record_diagnosis: dict[str, dict[str, str]] = {name: {} for name in groups}
    grouped_rows: dict[str, dict[str, list[dict[str, Any]]]] = {
        name: {} for name in groups
    }
    for row in filtered_rows:
        split = str(row.get("split", ""))
        record_id = str(row.get("record_id", ""))
        group_id = str(row.get("group_id", ""))
        diagnosis = str(row["diagnosis"])
        rows[split] += 1
        records[split].add(record_id)
        groups[split].add(group_id)
        record_diagnosis[split].setdefault(record_id, diagnosis)
        grouped_rows[split].setdefault(record_id, []).append(row)
        counts = row_labels[split]
        if row.get("roi_diagnosis_label") in DIAGNOSES:
            counts["roi_diagnosis"] += 1
        counts["evidence"] += sum(
            name in MORPHOLOGY_EVIDENCE and value is not None
            for name, value in (row.get("evidence") or {}).items()
        )
        if row.get("direct_confounder_valid"):
            counts["confounder"] += len(CONFOUNDERS)
        if row.get("direct_clinical_quality_target") is not None:
            counts["clinical_ranker"] += 1

    for split, diagnoses in record_diagnosis.items():
        counts = row_labels[split]
        counts["diagnosis"] = len(diagnoses)
        counts["binary"] = len(diagnoses)
        counts["positive_subtype"] = sum(value != "NILM" for value in diagnoses.values())
        counts["ordinal"] = len(diagnoses)
        counts["domain_adversarial"] = len(diagnoses)

    topk_labels = {name: _empty_label_counts() for name in groups}
    for split, by_record in grouped_rows.items():
        selected_rows = [
            row
            for values in by_record.values()
            for row in rank_roi_rows(values, roi_count)
        ]
        counts = topk_labels[split]
        diagnoses = record_diagnosis[split]
        counts["diagnosis"] = len(diagnoses)
        counts["binary"] = len(diagnoses)
        counts["positive_subtype"] = sum(value != "NILM" for value in diagnoses.values())
        counts["ordinal"] = len(diagnoses)
        counts["domain_adversarial"] = len(diagnoses)
        for row in selected_rows:
            if row.get("roi_diagnosis_label") in DIAGNOSES:
                counts["roi_diagnosis"] += 1
            counts["evidence"] += sum(
                name in MORPHOLOGY_EVIDENCE and value is not None
                for name, value in (row.get("evidence") or {}).items()
            )
            if row.get("direct_confounder_valid"):
                counts["confounder"] += len(CONFOUNDERS)
            if row.get("direct_clinical_quality_target") is not None:
                counts["clinical_ranker"] += 1
    overlap = _group_overlap(groups)
    return {
        "count_semantics": (
            "post_training_conflict_filter; available counts are pre-sampling, "
            f"ranked_top{roi_count} is exact for val/test but only a deterministic reference "
            f"for train because train uses top{max(1, roi_count // 2)} anchors plus "
            "seeded random remainder"
        ),
        "excluded_training_conflict_groups": len(conflict_groups),
        "roi_rows_by_split": rows,
        "records_by_split": {name: len(values) for name, values in records.items()},
        "groups_by_split": {name: len(values) for name, values in groups.items()},
        "raw_group_overlap": raw_overlap,
        "post_filter_group_overlap": overlap,
        "available_pre_sampling_valid_labels_by_split": row_labels,
        f"ranked_top{roi_count}_valid_labels_by_split": topk_labels,
    }


def _data_audit(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    paths: dict[str, tuple[str, Path]] = {}
    for name in ("split_manifest", "roi_manifest"):
        configured = str(config["data"][name])
        path = _repository_path(configured).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Registered {name} does not exist: {path}")
        paths[name] = (configured, path)
    result: dict[str, dict[str, Any]] = {}
    for name, (configured, path) in paths.items():
        result[name] = {
            "configured_path": configured,
            "resolved_path": str(path),
            "sha256": file_digest(path),
            "nonempty_rows": _line_count(path),
        }
    result["split_manifest"].update(
        _split_manifest_audit(
            paths["split_manifest"][1],
            int(config["semalign"]["semantic_pretrain_roi_count"]),
        )
    )
    result["roi_manifest"].update(
        _roi_manifest_audit(
            paths["roi_manifest"][1], int(config["semalign"]["roi_per_field"])
        )
    )
    return result


def _code_audit() -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for configured in CRITICAL_CODE_PATHS:
        path = _repository_path(configured).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Critical protocol code is missing: {path}")
        result[configured] = {"resolved_path": str(path), "sha256": file_digest(path)}
    return result


def _runtime_environment() -> dict[str, str]:
    value = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if value != REQUIRED_CUBLAS_WORKSPACE_CONFIG:
        raise RuntimeError(
            "CUBLAS_WORKSPACE_CONFIG changed after runner initialization: "
            f"expected={REQUIRED_CUBLAS_WORKSPACE_CONFIG!r}, observed={value!r}"
        )
    return {"CUBLAS_WORKSPACE_CONFIG": value}


def _assert_runtime_environment(plan: dict[str, Any]) -> None:
    observed = _runtime_environment()
    expected = plan.get("runtime_environment")
    if observed != expected:
        raise RuntimeError(
            f"Runtime environment differs from suite plan: expected={expected!r}, "
            f"observed={observed!r}"
        )


def _load_source_configs(paths: list[str]) -> tuple[list[dict[str, Any]], list[Path]]:
    resolved_paths = [_repository_path(path).resolve() for path in paths]
    configs = [load_yaml(path) for path in resolved_paths]
    audit_equal_supervision_configs(configs)
    return configs, resolved_paths


def _seed_suites(
    source_configs: list[dict[str, Any]], seeds: list[int]
) -> dict[int, list[dict[str, Any]]]:
    if len(set(seeds)) != len(seeds):
        raise ValueError("--seeds must not contain duplicates")
    return {
        int(seed): resolve_seed_suite(source_configs, int(seed))
        for seed in sorted(seeds)
    }


def _variant_index(configs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(config["experiment"]["id"]): config for config in configs}


def _run_directory(output_root: Path, variant: str, seed: int) -> Path:
    return output_root / variant / f"seed_{seed}"


def _historical_test_artifacts(
    output_root: Path, suites: dict[int, list[dict[str, Any]]]
) -> list[Path]:
    del suites  # The whole output root is embargoed, including unrequested seeds.
    return sorted(output_root.rglob("historical_test*")) if output_root.exists() else []


def _reject_historical_test_artifacts(
    output_root: Path, suites: dict[int, list[dict[str, Any]]], stage: str
) -> None:
    artifacts = _historical_test_artifacts(output_root, suites)
    if artifacts:
        raise RuntimeError(
            f"{stage} is blocked because historical test artifacts already exist: "
            f"{[str(path) for path in artifacts]}"
        )


def _ensure_resolved_config(path: Path, config: dict[str, Any]) -> None:
    if path.exists():
        observed = load_yaml(path)
        if observed != config:
            raise RuntimeError(
                f"Refusing to reuse {path}: existing resolved config differs"
            )
        return
    _atomic_write_yaml(path, config)


def _ensure_suite_plan(path: Path, plan: dict[str, Any]) -> str:
    if path.exists():
        if _read_json(path) != plan:
            raise RuntimeError(
                "Existing suite_plan.json differs from the current code/data/config/seed "
                "plan; use a new output root"
            )
    else:
        atomic_write_json(path, plan)
    return file_digest(path)


def _ensure_run_protocol(
    run_directory: Path,
    config: dict[str, Any],
    suite_plan_sha256: str,
) -> None:
    resolved_path = run_directory / "resolved_config.yaml"
    payload = {
        "protocol": str(config["experiment"]["protocol"]),
        "variant": str(config["experiment"]["id"]),
        "seed": int(config["seed"]),
        "suite_plan_sha256": str(suite_plan_sha256),
        "resolved_config_sha256": file_digest(resolved_path),
        "runtime_environment": _runtime_environment(),
    }
    path = run_directory / "run_protocol.json"
    if path.exists() and _read_json(path) != payload:
        raise RuntimeError(f"Run protocol fingerprint changed: {run_directory}")
    if not path.exists():
        atomic_write_json(path, payload)


def _artifact_hashes(
    run_directory: Path, suite_plan_sha256: str
) -> dict[str, str]:
    paths = {
        "resolved_config": run_directory / "resolved_config.yaml",
        "run_protocol": run_directory / "run_protocol.json",
        "checkpoint": run_directory / "checkpoint" / "best.pt",
        "checkpoint_success": run_directory / "checkpoint" / "SUCCESS.json",
        "validation_predictions": run_directory / "val_predictions.jsonl",
        "validation_metrics": run_directory / "validation_metrics.json",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise RuntimeError(f"Run is not validation-complete; missing={missing}")
    hashes = {name: file_digest(path) for name, path in paths.items()}
    protocol = _read_json(paths["run_protocol"])
    if protocol.get("suite_plan_sha256") != suite_plan_sha256:
        raise RuntimeError(f"Run belongs to another suite plan: {run_directory}")
    if protocol.get("resolved_config_sha256") != hashes["resolved_config"]:
        raise RuntimeError(f"Run protocol/config hash mismatch: {run_directory}")
    if protocol.get("runtime_environment") != _runtime_environment():
        raise RuntimeError(f"Run protocol/runtime environment mismatch: {run_directory}")
    metrics = _read_json(paths["validation_metrics"])
    expected_prediction_hash = metrics.get("protocol", {}).get("prediction_sha256")
    if expected_prediction_hash != hashes["validation_predictions"]:
        raise RuntimeError(
            f"Validation metric/prediction hash mismatch in {run_directory}"
        )
    prediction_rows = list(read_jsonl(paths["validation_predictions"]))
    if not prediction_rows:
        raise RuntimeError(f"Validation prediction file is empty: {run_directory}")
    checkpoint_paths = {
        Path(str(row.get("checkpoint", ""))).resolve() for row in prediction_rows
    }
    if checkpoint_paths != {paths["checkpoint"].resolve()}:
        raise RuntimeError(
            f"Validation predictions reference unexpected checkpoints: {checkpoint_paths}"
        )
    checkpoint_hashes = {
        str(row.get("checkpoint_sha256", "")) for row in prediction_rows
    }
    if checkpoint_hashes != {hashes["checkpoint"]}:
        raise RuntimeError(
            f"Validation predictions are not bound to the frozen checkpoint: "
            f"{run_directory}"
        )
    return hashes


def _suite_plan(
    source_paths: list[Path],
    suites: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    first_seed = next(iter(suites))
    return {
        "protocol": "equal_supervision_historical_semantic_stage_v1",
        "role": "historical_semantic_stage_controlled_comparison",
        "independent_confirmation": False,
        "implicit_overrides": [],
        "seeds": list(suites),
        "variants": list(EXPECTED_VARIANTS),
        "source_configs": [
            {"path": str(path), "sha256": file_digest(path)} for path in source_paths
        ],
        "runtime_environment": _runtime_environment(),
        "config_audit_by_seed": {
            str(seed): audit_equal_supervision_configs(configs)
            for seed, configs in suites.items()
        },
        "data_audit": _data_audit(suites[first_seed][0]),
        "critical_code_audit": _code_audit(),
        "staging": {
            "train_val": (
                "all requested variant-by-seed runs; historical test is not used for "
                "fitting, selection, prediction export, or evaluation"
            ),
            "freeze": "requires all three registered seeds and freezes all validation artifacts",
            "test": "requires an unchanged complete freeze registry before any test export",
        },
    }


def _train_validation_suite(
    output_root: Path,
    suites: dict[int, list[dict[str, Any]]],
    suite_plan_sha256: str,
    plan: dict[str, Any],
) -> dict[str, Any]:
    _assert_runtime_environment(plan)
    _reject_historical_test_artifacts(output_root, suites, "train-val")
    if (output_root / "frozen_suite.json").exists():
        raise RuntimeError("Suite is frozen; refusing to train or mutate validation runs")

    # Lazy imports keep plan/config auditing independent of the GPU stack.
    from evaluate_positive_mil import evaluate_positive_mil
    from export_dec_predictions import export_predictions
    from tbsv6.training.engine import train_semproto

    completed: dict[str, Any] = {}
    for seed, configs in suites.items():
        indexed = _variant_index(configs)
        for variant in EXPECTED_VARIANTS:
            config = indexed[variant]
            run_directory = _run_directory(output_root, variant, seed)
            run_directory.mkdir(parents=True, exist_ok=True)
            resolved_path = run_directory / "resolved_config.yaml"
            _ensure_resolved_config(resolved_path, config)
            _ensure_run_protocol(run_directory, config, suite_plan_sha256)
            checkpoint_directory = run_directory / "checkpoint"
            success_path = checkpoint_directory / "SUCCESS.json"
            checkpoint_path = checkpoint_directory / "best.pt"
            if not success_path.exists():
                if checkpoint_directory.exists() and any(checkpoint_directory.iterdir()):
                    raise RuntimeError(
                        f"Incomplete checkpoint directory requires manual review: "
                        f"{checkpoint_directory}"
                    )
                train_semproto(config, checkpoint_directory)
            if not checkpoint_path.is_file() or not success_path.is_file():
                raise RuntimeError(f"Training did not complete: {run_directory}")

            validation_predictions = run_directory / "val_predictions.jsonl"
            if not validation_predictions.exists():
                export_predictions(
                    config,
                    checkpoint_path,
                    "val",
                    validation_predictions,
                    tta=int(config["evaluation"]["tta_views"]),
                )
            validation_metrics = run_directory / "validation_metrics.json"
            if not validation_metrics.exists():
                evaluate_positive_mil(
                    validation_predictions,
                    validation_metrics,
                    split_name="validation",
                    bootstrap_repetitions=int(
                        config["evaluation"]["bootstrap_repetitions"]
                    ),
                    seed=int(seed),
                )
            completed[f"{variant}/seed_{seed}"] = _artifact_hashes(
                run_directory, suite_plan_sha256
            )

    result = {
        "status": "validation_complete",
        "historical_test_predictions_exported": False,
        "runtime_environment": _runtime_environment(),
        "runs": completed,
    }
    atomic_write_json(output_root / "train_val_complete.json", result)
    return result


def _build_freeze_payload(
    output_root: Path,
    suites: dict[int, list[dict[str, Any]]],
    plan: dict[str, Any],
) -> dict[str, Any]:
    _assert_runtime_environment(plan)
    if tuple(sorted(suites)) != FINAL_SEEDS:
        raise RuntimeError(
            "Freeze/test require the registered final seeds: "
            f"{list(FINAL_SEEDS)}; observed={sorted(suites)}"
        )
    runs: dict[str, Any] = {}
    suite_plan_sha256 = file_digest(output_root / "suite_plan.json")
    for seed, configs in suites.items():
        indexed = _variant_index(configs)
        for variant in EXPECTED_VARIANTS:
            run_directory = _run_directory(output_root, variant, seed)
            resolved = run_directory / "resolved_config.yaml"
            if not resolved.is_file() or load_yaml(resolved) != indexed[variant]:
                raise RuntimeError(
                    f"Missing or mismatched resolved config: {run_directory}"
                )
            runs[f"{variant}/seed_{seed}"] = _artifact_hashes(
                run_directory, suite_plan_sha256
            )
    return {
        "status": "frozen_before_historical_test",
        "protocol": plan["protocol"],
        "role": plan["role"],
        "independent_confirmation": False,
        "seeds": list(FINAL_SEEDS),
        "variants": list(EXPECTED_VARIANTS),
        "suite_plan_sha256": suite_plan_sha256,
        "source_configs": plan["source_configs"],
        "data_audit": plan["data_audit"],
        "critical_code_audit": plan["critical_code_audit"],
        "runtime_environment": plan["runtime_environment"],
        "runs": runs,
    }


def _freeze_suite(
    output_root: Path,
    suites: dict[int, list[dict[str, Any]]],
    plan: dict[str, Any],
) -> dict[str, Any]:
    _assert_runtime_environment(plan)
    _reject_historical_test_artifacts(output_root, suites, "freeze")
    payload = _build_freeze_payload(output_root, suites, plan)
    freeze_path = output_root / "frozen_suite.json"
    if freeze_path.exists() and _read_json(freeze_path) != payload:
        raise RuntimeError("Existing freeze registry differs; refusing to overwrite it")
    atomic_write_json(freeze_path, payload)
    return payload


def _test_suite(
    output_root: Path,
    suites: dict[int, list[dict[str, Any]]],
    plan: dict[str, Any],
) -> dict[str, Any]:
    _assert_runtime_environment(plan)
    freeze_path = output_root / "frozen_suite.json"
    if not freeze_path.is_file():
        raise RuntimeError("Run --stage freeze before historical test export")
    expected_freeze = _build_freeze_payload(output_root, suites, plan)
    if _read_json(freeze_path) != expected_freeze:
        raise RuntimeError(
            "Frozen config/checkpoint/validation hashes changed; test export is blocked"
        )

    # Import only after the complete freeze has been verified. No individual run
    # can expose historical test output while another comparator remains unfrozen.
    from evaluate_positive_mil import evaluate_positive_mil
    from export_dec_predictions import export_predictions

    completed: dict[str, Any] = {}
    for seed, configs in suites.items():
        indexed = _variant_index(configs)
        for variant in EXPECTED_VARIANTS:
            config = indexed[variant]
            run_directory = _run_directory(output_root, variant, seed)
            checkpoint_path = run_directory / "checkpoint" / "best.pt"
            predictions_path = run_directory / "historical_test_predictions.jsonl"
            metrics_path = run_directory / "historical_test_metrics.json"
            if not predictions_path.exists():
                export_predictions(
                    config,
                    checkpoint_path,
                    "test",
                    predictions_path,
                    tta=int(config["evaluation"]["tta_views"]),
                )
            if not metrics_path.exists():
                evaluate_positive_mil(
                    predictions_path,
                    metrics_path,
                    split_name="historical_test",
                    bootstrap_repetitions=int(
                        config["evaluation"]["bootstrap_repetitions"]
                    ),
                    seed=int(seed),
                )
            metrics = _read_json(metrics_path)
            prediction_hash = file_digest(predictions_path)
            if metrics.get("protocol", {}).get("prediction_sha256") != prediction_hash:
                raise RuntimeError(
                    f"Historical test metric/prediction mismatch: {run_directory}"
                )
            prediction_rows = list(read_jsonl(predictions_path))
            if not prediction_rows:
                raise RuntimeError(
                    f"Historical test prediction file is empty: {run_directory}"
                )
            checkpoint_hash = file_digest(checkpoint_path)
            checkpoint_hashes = {
                str(row.get("checkpoint_sha256", "")) for row in prediction_rows
            }
            checkpoint_paths = {
                Path(str(row.get("checkpoint", ""))).resolve()
                for row in prediction_rows
            }
            if checkpoint_hashes != {checkpoint_hash} or checkpoint_paths != {
                checkpoint_path.resolve()
            }:
                raise RuntimeError(
                    f"Historical test predictions are not bound to the frozen "
                    f"checkpoint: {run_directory}"
                )
            completed[f"{variant}/seed_{seed}"] = {
                "historical_test_predictions": prediction_hash,
                "historical_test_metrics": file_digest(metrics_path),
            }
    result = {
        "status": "historical_test_complete",
        "freeze_registry_sha256": file_digest(freeze_path),
        "runtime_environment": _runtime_environment(),
        "runs": completed,
    }
    atomic_write_json(output_root / "historical_test_complete.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", required=True, choices=("plan", "train-val", "freeze", "test")
    )
    parser.add_argument("--configs", nargs=4, default=list(DEFAULT_CONFIGS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(FINAL_SEEDS))
    parser.add_argument(
        "--output-root", default="results/equal_supervision_historical"
    )
    args = parser.parse_args()

    # Dataset/training code historically interprets registered relative paths
    # from the repository root.
    os.chdir(REPOSITORY_ROOT)
    output_root = _output_path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    source_configs, source_paths = _load_source_configs(args.configs)
    suites = _seed_suites(source_configs, args.seeds)
    plan = _suite_plan(source_paths, suites)
    suite_plan_sha256 = _ensure_suite_plan(output_root / "suite_plan.json", plan)

    if args.stage == "plan":
        result: dict[str, Any] = plan
    elif args.stage == "train-val":
        result = _train_validation_suite(
            output_root, suites, suite_plan_sha256, plan
        )
    elif args.stage == "freeze":
        result = _freeze_suite(output_root, suites, plan)
    else:
        result = _test_suite(output_root, suites, plan)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
