#!/usr/bin/env python3
"""Run the registered MIL-aggregator + identical-TBS-head comparison.

The suite has five logical aggregator lanes, with at most two active at once.
Within each lane the three registered seeds run serially, so a seed is never
silently dropped after a failure. Historical test predictions are inaccessible
until all 15 train/validation runs have been frozen by content hash.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

REQUIRED_CUBLAS_WORKSPACE_CONFIG = ":4096:8"
_observed_cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
if _observed_cublas is None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = REQUIRED_CUBLAS_WORKSPACE_CONFIG
elif _observed_cublas != REQUIRED_CUBLAS_WORKSPACE_CONFIG:
    raise RuntimeError(
        "CUBLAS_WORKSPACE_CONFIG conflicts with the registered MIL+TBS protocol: "
        f"observed={_observed_cublas!r}, required={REQUIRED_CUBLAS_WORKSPACE_CONFIG!r}"
    )
ACTIVE_CUBLAS_WORKSPACE_CONFIG = os.environ["CUBLAS_WORKSPACE_CONFIG"]

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import yaml

from tbsv6.config import deep_merge, load_yaml
from tbsv6.io import atomic_write_json, file_digest


PROTOCOL = "mil_tbs_same_explanation_head_v1"
ROLE = "historical_internal_aggregator_controlled_comparison"
FINAL_SEEDS = (260830, 260831, 260832)
COMMON_CONFIG = "configs/mil_tbs_same_head_common.yaml"
LANES = {
    "mean_mil": "configs/mil_tbs_mean_mil.yaml",
    "abmil": "configs/mil_tbs_abmil.yaml",
    "clam_style": "configs/mil_tbs_clam_style.yaml",
    "dsmil_style": "configs/mil_tbs_dsmil_style.yaml",
    "conv_mil": "configs/mil_tbs_conv_mil.yaml",
}
EXPECTED_FIDELITY = {
    "mean_mil": "exact_aggregator_definition",
    "abmil": "standard_gated_attention_aggregator",
    "clam_style": "style_not_full_clam",
    "dsmil_style": "style_not_full_dsmil",
    "conv_mil": "project_conv_mil_aggregator",
}
ALLOWED_LANE_DIFFERENCES = {
    "experiment.id",
    "experiment.label",
    "experiment.algorithm_fidelity",
    "semalign.case_aggregator",
}
TRAIN_VAL_ARTIFACTS = (
    "resolved_config.yaml",
    "checkpoint/SUCCESS.json",
    "checkpoint/best.pt",
    "val_dec_predictions.jsonl",
    "validation_metrics.json",
)
TEST_ARTIFACTS = ("test_dec_predictions.jsonl", "metrics.json")
CRITICAL_CODE_PATHS = (
    "tbsv6/config.py",
    "tbsv6/constants.py",
    "tbsv6/data/datasets.py",
    "tbsv6/dec.py",
    "tbsv6/evaluation/grouped.py",
    "tbsv6/evaluation/metrics.py",
    "tbsv6/models/blocks.py",
    "tbsv6/models/factory.py",
    "tbsv6/models/semproto.py",
    "tbsv6/models/tbs_mil_aggregators.py",
    "tbsv6/training/engine.py",
    "tbsv6/training/losses.py",
    "scripts/evaluate_dec.py",
    "scripts/export_dec_predictions.py",
    "scripts/run_dec_experiment.py",
    "scripts/run_mil_tbs_same_head.py",
)


def _path(value: str | Path) -> Path:
    value = Path(value)
    return value if value.is_absolute() else REPOSITORY_ROOT / value


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(value, dict):
        return {prefix: value}
    result: dict[str, Any] = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        result.update(_flatten(item, name))
    return result


def resolve_configs(seed: int | None = None) -> dict[str, dict[str, Any]]:
    common = load_yaml(_path(COMMON_CONFIG))
    result = {
        lane: deep_merge(common, load_yaml(_path(config_path)))
        for lane, config_path in LANES.items()
    }
    if seed is not None:
        for config in result.values():
            config["seed"] = int(seed)
    return result


def audit_configs(configs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if tuple(configs) != tuple(LANES):
        raise ValueError(f"Expected registered lane order {tuple(LANES)}, got {tuple(configs)}")
    reference_flat = _flatten(configs["mean_mil"])
    differences: dict[str, list[str]] = {}
    for lane, config in configs.items():
        experiment = config.get("experiment", {})
        stage = config.get("semalign", {})
        if experiment.get("protocol") != PROTOCOL or experiment.get("role") != ROLE:
            raise ValueError(f"{lane}: protocol identity is not registered")
        if stage.get("case_aggregator") != lane:
            raise ValueError(f"{lane}: semalign.case_aggregator must equal the lane name")
        if experiment.get("algorithm_fidelity") != EXPECTED_FIDELITY[lane]:
            raise ValueError(f"{lane}: algorithm_fidelity is incorrect")
        if stage.get("use_doctor_feedback") is not False:
            raise ValueError(f"{lane}: doctor feedback must be disabled")
        if stage.get("initial_checkpoint") is not None:
            raise ValueError(f"{lane}: warm starts are forbidden")
        if float(stage.get("mil_clam_instance_loss_weight", -1)) != 0.3:
            raise ValueError(f"{lane}: CLAM-style auxiliary-loss weight must be 0.3")
        if float(stage.get("mil_dsmil_dual_stream_loss_weight", -1)) != 0.3:
            raise ValueError(f"{lane}: DSMIL-style auxiliary-loss weight must be 0.3")
        for name in (
            "doctor_ranker_pretrain_epochs",
            "doctor_replay_weight",
            "doctor_confounder_replay_weight",
            "doctor_roi_diagnosis_replay_weight",
        ):
            if float(stage.get(name, -1)) != 0.0:
                raise ValueError(f"{lane}: {name} must be zero")
        if config.get("runtime", {}).get("deterministic") is not True:
            raise ValueError(f"{lane}: deterministic runtime must be enabled")
        if config.get("evaluation", {}).get("historical_test_evaluated_after_freeze") is not True:
            raise ValueError(f"{lane}: test-after-freeze guard is missing")
        flat = _flatten(config)
        changed = sorted(
            key
            for key in set(reference_flat) | set(flat)
            if reference_flat.get(key) != flat.get(key)
        )
        unregistered = set(changed) - ALLOWED_LANE_DIFFERENCES
        if unregistered:
            raise ValueError(f"{lane}: unregistered config differences: {sorted(unregistered)}")
        differences[lane] = changed
    return {
        "status": "pass",
        "protocol": PROTOCOL,
        "role": ROLE,
        "lanes": list(LANES),
        "seeds": list(FINAL_SEEDS),
        "doctor_feedback_training": False,
        "warm_start": False,
        "same_data_labels_training_budget_and_dec": True,
        "allowed_lane_differences": sorted(ALLOWED_LANE_DIFFERENCES),
        "observed_lane_differences": differences,
        "naming_guard": {
            "clam_style_is_full_clam": False,
            "dsmil_style_is_full_dsmil": False,
        },
    }


def _data_hashes(config: dict[str, Any]) -> dict[str, str]:
    result = {}
    # train_semproto consumes split_manifest and roi_manifest.  data.manifest is
    # retained for schema compatibility but is deliberately neither opened nor
    # required, because it is not part of this training/evaluation path.
    for name in ("split_manifest", "roi_manifest"):
        path = _path(config["data"][name])
        if not path.is_file():
            raise FileNotFoundError(f"Required registered data artifact is missing: {path}")
        result[name] = file_digest(path)
    return result


def _code_hashes() -> dict[str, str]:
    result = {}
    for name in (*CRITICAL_CODE_PATHS, COMMON_CONFIG, *LANES.values()):
        path = _path(name)
        if not path.is_file():
            raise FileNotFoundError(f"Required code/config artifact is missing: {path}")
        result[name] = file_digest(path)
    return result


def _implementation_contract_audit() -> dict[str, Any]:
    def function_node(path: str, name: str) -> tuple[str, ast.FunctionDef]:
        source = _path(path).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=path)
        node = next(
            (item for item in ast.walk(tree) if isinstance(item, ast.FunctionDef) and item.name == name),
            None,
        )
        if node is None:
            raise RuntimeError(f"Required production function is missing: {path}:{name}")
        return source, node

    _, engine = function_node("tbsv6/training/engine.py", "train_semproto")
    _, auxiliary = function_node("tbsv6/training/engine.py", "_mil_auxiliary_loss")
    auxiliary_constants = {
        node.value
        for node in ast.walk(auxiliary)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    model_calls = [
        node
        for node in ast.walk(engine)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "model"
    ]
    target_forward = any(
        any(keyword.arg == "diagnosis_target" for keyword in call.keywords)
        for call in model_calls
    )
    required_engine_constants = {
        "mil_instance_loss",
        "mil_bag_logits",
        "mil_critical_instance_logits",
        "mil_clam_instance_loss_weight",
        "mil_dsmil_dual_stream_loss_weight",
    }
    engine_missing = sorted(required_engine_constants - auxiliary_constants)
    auxiliary_calls = [
        node
        for node in ast.walk(engine)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_mil_auxiliary_loss"
    ]

    _, factory = function_node("tbsv6/models/factory.py", "build_semproto")
    constructor_calls = [
        node
        for node in ast.walk(factory)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "TBSSemProto"
    ]
    constructor_keywords = {
        keyword.arg for call in constructor_calls for keyword in call.keywords if keyword.arg
    }
    required_factory_keywords = {
        "case_aggregator", "mil_clam_k_sample", "mil_clam_subtyping", "mil_conv_topk"
    }
    factory_missing = sorted(required_factory_keywords - constructor_keywords)

    semproto_source = _path("tbsv6/models/semproto.py").read_text(encoding="utf-8")
    semproto_tree = ast.parse(semproto_source, filename="tbsv6/models/semproto.py")
    semproto_class = next(
        (
            node
            for node in semproto_tree.body
            if isinstance(node, ast.ClassDef) and node.name == "TBSSemProto"
        ),
        None,
    )
    if semproto_class is None:
        raise RuntimeError("Required production class is missing: TBSSemProto")
    semproto_init = next(
        (
            node
            for node in semproto_class.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        ),
        None,
    )
    if semproto_init is None:
        raise RuntimeError("Required production constructor is missing: TBSSemProto.__init__")
    semproto_args = {argument.arg for argument in (*semproto_init.args.args, *semproto_init.args.kwonlyargs)}
    required_semproto_args = required_factory_keywords
    semproto_missing = sorted(required_semproto_args - semproto_args)
    failures = {
        "engine_missing_prediction_or_weight_keys": engine_missing,
        "engine_missing_diagnosis_target_forward": not target_forward,
        "engine_missing_auxiliary_loss_call": not bool(auxiliary_calls),
        "factory_missing_constructor_keywords": factory_missing,
        "semproto_missing_constructor_arguments": semproto_missing,
    }
    failures = {name: value for name, value in failures.items() if value}
    if failures:
        raise RuntimeError(
            "MIL+TBS implementation contract is incomplete; refusing to plan an "
            f"experiment with inactive auxiliary branches: {failures}"
        )
    return {
        "status": "pass",
        "clam_style_auxiliary_supervision_active": True,
        "dsmil_style_dual_stream_supervision_active": True,
    }


def suite_plan() -> dict[str, Any]:
    configs = resolve_configs()
    audit = audit_configs(configs)
    return {
        "schema_version": 1,
        "status": "planned",
        "protocol": PROTOCOL,
        "role": ROLE,
        "audit": audit,
        "implementation_contract": _implementation_contract_audit(),
        "runtime_environment": {
            "CUBLAS_WORKSPACE_CONFIG": ACTIVE_CUBLAS_WORKSPACE_CONFIG,
        },
        "config_sha256_by_lane": {
            lane: _canonical_hash(config) for lane, config in configs.items()
        },
        "data_sha256": _data_hashes(configs["mean_mil"]),
        "code_sha256": _code_hashes(),
        "run_matrix": [
            {"lane": lane, "seed": seed} for lane in LANES for seed in FINAL_SEEDS
        ],
        "execution": {
            "parallel_unit": "aggregator_lane",
            "logical_lanes": 5,
            "maximum_parallel_lanes": 2,
            "memory_gate": "two_concurrent_one_seed_pilot_before_remaining_runs",
            "serial_unit_within_lane": "seed",
            "serial_seeds_per_lane": 3,
            "maximum_concurrent_training_processes": 2,
        },
        "data_identity": {
            "hashed_consumed_paths": ["data.split_manifest", "data.roi_manifest"],
            "manifest_path_unconsumed": configs["mean_mil"]["data"].get("manifest"),
            "missing_unconsumed_manifest_allowed": True,
        },
        "doctor_data": {
            "used_for_training": False,
            "opened_or_hashed_by_runner": False,
        },
    }


def _write_or_verify_plan(output_root: Path) -> dict[str, Any]:
    plan = suite_plan()
    path = output_root / "suite_plan.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != plan:
            raise RuntimeError("Existing suite plan differs from current data/code/config; use a new root")
    else:
        if any(output_root.iterdir()) if output_root.exists() else False:
            raise RuntimeError("Output root is non-empty but has no suite_plan.json")
        atomic_write_json(path, plan)
    return plan


def _verify_plan(output_root: Path) -> dict[str, Any]:
    path = output_root / "suite_plan.json"
    if not path.is_file():
        raise RuntimeError("Run --stage plan first")
    saved = json.loads(path.read_text(encoding="utf-8"))
    current = suite_plan()
    if saved != current:
        raise RuntimeError("Data, code or configuration changed after plan; use a new output root")
    return saved


def _selected_attempt(seed_root: Path) -> Path | None:
    pointer = seed_root / "selected_attempt.json"
    if not pointer.is_file():
        return None
    value = json.loads(pointer.read_text(encoding="utf-8"))
    attempt = seed_root / str(value["attempt"])
    if not (attempt / "TRAIN_VAL_COMPLETE.json").is_file():
        raise RuntimeError(f"Selected attempt is incomplete: {attempt}")
    return attempt


def _new_attempt(seed_root: Path) -> Path:
    existing = sorted(seed_root.glob("attempt_*")) if seed_root.exists() else []
    attempt = seed_root / f"attempt_{len(existing) + 1:03d}"
    if attempt.exists():
        raise RuntimeError(f"Refusing to reuse attempt path: {attempt}")
    attempt.mkdir(parents=True)
    return attempt


def _artifact_hashes(root: Path, names: tuple[str, ...]) -> dict[str, str]:
    result = {}
    for name in names:
        path = root / name
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Required artifact is absent or empty: {path}")
        result[name] = file_digest(path)
    return result


def _run_command(command: list[str], log_path: Path, environment: dict[str, str]) -> None:
    with log_path.open("w", encoding="utf-8") as handle:
        subprocess.run(
            command,
            cwd=REPOSITORY_ROOT,
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=True,
        )


def train_val_lane(output_root: Path, lane: str, only_seed: int | None = None) -> None:
    _verify_plan(output_root)
    if (output_root / "frozen_suite.json").exists():
        raise RuntimeError("Suite is frozen; training is forbidden")
    environment = dict(os.environ)
    environment.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seeds = (only_seed,) if only_seed is not None else FINAL_SEEDS
    for seed in seeds:
        seed_root = output_root / lane / f"seed_{seed}"
        if _selected_attempt(seed_root) is not None:
            continue
        attempt = _new_attempt(seed_root)
        command = [
            sys.executable,
            str(_path("scripts/run_dec_experiment.py")),
            "--base-config",
            str(_path(COMMON_CONFIG)),
            "--override",
            str(_path(LANES[lane])),
            "--output",
            str(attempt),
            "--seed",
            str(seed),
            "--validation-only",
        ]
        try:
            _run_command(command, attempt / "train_val.log", environment)
            hashes = _artifact_hashes(attempt, TRAIN_VAL_ARTIFACTS)
            resolved = load_yaml(attempt / "resolved_config.yaml")
            audit_configs({lane_name: deep_merge(config, {"seed": seed}) for lane_name, config in resolve_configs().items()})
            if resolved != resolve_configs(seed)[lane]:
                raise RuntimeError("Resolved training config differs from the registered lane config")
            complete = {
                "status": "train_val_complete", "lane": lane, "seed": seed,
                "sha256": hashes,
                "runtime_environment": {"CUBLAS_WORKSPACE_CONFIG": ACTIVE_CUBLAS_WORKSPACE_CONFIG},
            }
            atomic_write_json(attempt / "TRAIN_VAL_COMPLETE.json", complete)
            atomic_write_json(seed_root / "selected_attempt.json", {"attempt": attempt.name, **complete})
        except Exception as exc:
            atomic_write_json(attempt / "FAILED.json", {"stage": "train-val", "error": repr(exc)})
            raise
    if only_seed is None:
        atomic_write_json(output_root / f"LANE_TRAIN_VAL_COMPLETE_{lane}.json", {"lane": lane, "seeds": list(FINAL_SEEDS)})


def freeze_suite(output_root: Path) -> None:
    plan = _verify_plan(output_root)
    if (output_root / "frozen_suite.json").exists():
        raise RuntimeError("Suite is already frozen")
    runs = []
    for lane in LANES:
        for seed in FINAL_SEEDS:
            attempt = _selected_attempt(output_root / lane / f"seed_{seed}")
            if attempt is None:
                raise RuntimeError(f"Missing successful train/validation run: {lane} seed {seed}")
            for name in TEST_ARTIFACTS:
                if (attempt / name).exists():
                    raise RuntimeError(f"Historical test was opened before freeze: {attempt / name}")
            hashes = _artifact_hashes(attempt, TRAIN_VAL_ARTIFACTS)
            complete = json.loads((attempt / "TRAIN_VAL_COMPLETE.json").read_text(encoding="utf-8"))
            if hashes != complete["sha256"]:
                raise RuntimeError(f"Train/validation artifact changed after completion: {attempt}")
            if complete.get("runtime_environment") != plan["runtime_environment"]:
                raise RuntimeError(f"Runtime environment changed during training: {attempt}")
            runs.append({"lane": lane, "seed": seed, "attempt": str(attempt.relative_to(output_root)), "sha256": hashes})
    atomic_write_json(
        output_root / "frozen_suite.json",
        {
            "status": "frozen_before_historical_test",
            "plan_sha256": _canonical_hash(plan),
            "runtime_environment": plan["runtime_environment"],
            "runs": runs,
        },
    )


def _frozen_runs(output_root: Path) -> list[dict[str, Any]]:
    plan = _verify_plan(output_root)
    path = output_root / "frozen_suite.json"
    if not path.is_file():
        raise RuntimeError("Run --stage freeze before test export")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if frozen.get("plan_sha256") != _canonical_hash(plan):
        raise RuntimeError("Frozen suite is not bound to the current plan")
    if frozen.get("runtime_environment") != suite_plan()["runtime_environment"]:
        raise RuntimeError("Runtime environment changed after suite freeze")
    for run in frozen.get("runs", []):
        attempt = output_root / run["attempt"]
        if _artifact_hashes(attempt, TRAIN_VAL_ARTIFACTS) != run["sha256"]:
            raise RuntimeError(f"Frozen artifact mismatch: {attempt}")
    return list(frozen["runs"])


def test_lane(output_root: Path, lane: str, only_seed: int | None = None) -> None:
    runs = [run for run in _frozen_runs(output_root) if run["lane"] == lane]
    if len(runs) != len(FINAL_SEEDS):
        raise RuntimeError(f"Frozen lane is incomplete: {lane}")
    environment = dict(os.environ)
    environment.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if only_seed is not None:
        runs = [run for run in runs if int(run["seed"]) == int(only_seed)]
    for run in runs:
        attempt = output_root / run["attempt"]
        complete_path = attempt / "TEST_COMPLETE.json"
        if complete_path.exists():
            _artifact_hashes(attempt, TEST_ARTIFACTS)
            continue
        export_command = [
            sys.executable,
            str(_path("scripts/export_dec_predictions.py")),
            "--config", str(attempt / "resolved_config.yaml"),
            "--checkpoint", str(attempt / "checkpoint/best.pt"),
            "--split", "test",
            "--output", str(attempt / "test_dec_predictions.jsonl"),
            "--tta", "1",
        ]
        evaluate_command = [
            sys.executable,
            str(_path("scripts/evaluate_dec.py")),
            "--validation", str(attempt / "val_dec_predictions.jsonl"),
            "--test", str(attempt / "test_dec_predictions.jsonl"),
            "--output", str(attempt / "metrics.json"),
            "--aggregation", "mean_probability",
            "--conflict-policy", "exclude",
            "--bootstrap-repetitions", "2000",
            "--seed", str(run["seed"]),
        ]
        try:
            _run_command(export_command, attempt / "test_export.log", environment)
            _run_command(evaluate_command, attempt / "test_evaluate.log", environment)
            hashes = _artifact_hashes(attempt, TEST_ARTIFACTS)
            _frozen_runs(output_root)
            atomic_write_json(
                complete_path,
                {
                    "status": "test_complete", "sha256": hashes,
                    "runtime_environment": {"CUBLAS_WORKSPACE_CONFIG": ACTIVE_CUBLAS_WORKSPACE_CONFIG},
                },
            )
        except Exception as exc:
            atomic_write_json(attempt / "TEST_FAILED.json", {"stage": "test", "error": repr(exc)})
            raise
    if only_seed is None:
        atomic_write_json(output_root / f"LANE_TEST_COMPLETE_{lane}.json", {"lane": lane, "seeds": list(FINAL_SEEDS)})


def _metric_rows(output_root: Path) -> list[dict[str, Any]]:
    rows = []
    for run in _frozen_runs(output_root):
        attempt = output_root / run["attempt"]
        complete_path = attempt / "TEST_COMPLETE.json"
        if not complete_path.is_file():
            raise RuntimeError(f"Test run is incomplete: {attempt}")
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        if complete.get("sha256") != _artifact_hashes(attempt, TEST_ARTIFACTS):
            raise RuntimeError(f"Test artifact changed after completion: {attempt}")
        if complete.get("runtime_environment") != suite_plan()["runtime_environment"]:
            raise RuntimeError(f"Runtime environment changed during test: {attempt}")
        payload = json.loads((attempt / "metrics.json").read_text(encoding="utf-8"))
        case = payload["group_level"]["unadjusted"]
        dec = payload["dec"]["test_group"]
        rows.append(
            {
                "lane": run["lane"],
                "seed": run["seed"],
                "accuracy": case["accuracy"],
                "balanced_accuracy": case["balanced_accuracy"],
                "macro_f1": case["macro_f1"],
                "macro_auroc": case["macro_auroc"],
                "compatibility_accuracy": dec["compatibility_accuracy"],
                "target_margin_mean": dec["target_margin_mean"],
                "rejection_rate": dec["dec_evidence_abstention_rate_at_0_5"],
                "attempt": run["attempt"],
            }
        )
    return rows


def finalize(output_root: Path) -> None:
    rows = _metric_rows(output_root)
    if len(rows) != len(LANES) * len(FINAL_SEEDS):
        raise RuntimeError("Expected exactly 15 completed runs")
    summary_dir = output_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(summary_dir / "per_seed_metrics.json", rows)
    with (summary_dir / "per_seed_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    means = []
    metric_names = [
        "accuracy", "balanced_accuracy", "macro_f1", "macro_auroc",
        "compatibility_accuracy", "target_margin_mean", "rejection_rate",
    ]
    for lane in LANES:
        selected = [row for row in rows if row["lane"] == lane]
        means.append({"lane": lane, **{name: sum(float(row[name]) for row in selected) / len(selected) for name in metric_names}})
    atomic_write_json(summary_dir / "mean_metrics.json", means)
    lines = [
        "# MIL aggregators + identical TBS explanation head",
        "",
        "Doctor review data were disabled and were not used for training.",
        "CLAM-style and DSMIL-style are project implementations, not full reproductions.",
        "",
        "| Aggregator | Accuracy | Balanced accuracy | Macro-F1 | AUROC | Compatibility | Margin | Rejection↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in means:
        lines.append(
            f"| {row['lane']} | {row['accuracy']:.4f} | {row['balanced_accuracy']:.4f} | "
            f"{row['macro_f1']:.4f} | {row['macro_auroc']:.4f} | "
            f"{row['compatibility_accuracy']:.4f} | {row['target_margin_mean']:.4f} | "
            f"{row['rejection_rate']:.4f} |"
        )
    (summary_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    atomic_write_json(
        output_root / "SUITE_COMPLETE.json",
        {"status": "complete", "runs": len(rows), "summary_sha256": file_digest(summary_dir / "per_seed_metrics.json")},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=("plan", "train-val", "freeze", "test", "finalize"))
    parser.add_argument("--output-root", default="results/mil_tbs_same_head_20260911")
    parser.add_argument("--lane", choices=tuple(LANES))
    parser.add_argument("--only-seed", type=int, choices=FINAL_SEEDS)
    args = parser.parse_args()
    output_root = _path(args.output_root).resolve()
    if args.stage in {"train-val", "test"} and args.lane is None:
        parser.error(f"--lane is required for --stage {args.stage}")
    if args.stage == "plan":
        value = _write_or_verify_plan(output_root)
    elif args.stage == "train-val":
        train_val_lane(output_root, str(args.lane), args.only_seed); value = {"status": "complete", "lane": args.lane, "seed": args.only_seed}
    elif args.stage == "freeze":
        freeze_suite(output_root); value = {"status": "frozen"}
    elif args.stage == "test":
        test_lane(output_root, str(args.lane), args.only_seed); value = {"status": "complete", "lane": args.lane, "seed": args.only_seed}
    else:
        finalize(output_root); value = {"status": "complete", "runs": 15}
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
