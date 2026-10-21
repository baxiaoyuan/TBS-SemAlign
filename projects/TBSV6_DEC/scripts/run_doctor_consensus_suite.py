#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

EXPECTED_CUBLAS = ":4096:8"
existing_cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
if existing_cublas not in {None, EXPECTED_CUBLAS}:
    raise RuntimeError(
        f"CUBLAS_WORKSPACE_CONFIG must be {EXPECTED_CUBLAS}, got {existing_cublas}"
    )
os.environ["CUBLAS_WORKSPACE_CONFIG"] = EXPECTED_CUBLAS

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tbsv6.config import deep_merge, load_yaml
from tbsv6.io import atomic_write_json, read_jsonl

SEEDS = (260830, 260831, 260832)
CRITICAL_CODE = (
    "tbsv6/data/doctor_feedback_v2.py",
    "tbsv6/data/datasets.py",
    "tbsv6/models/semproto.py",
    "tbsv6/models/factory.py",
    "tbsv6/training/engine.py",
    "tbsv6/training/losses.py",
    "tbsv6/dec.py",
    "scripts/run_dec_experiment.py",
    "scripts/export_dec_predictions.py",
    "scripts/evaluate_dec.py",
    "scripts/run_doctor_consensus_suite.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(
            command,
            cwd=REPOSITORY_ROOT,
            env=os.environ.copy(),
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if process.returncode != 0:
        raise RuntimeError(f"Command failed ({process.returncode}); see {log_path}")


def _doctor_audit(feedback_path: Path) -> dict[str, Any]:
    rows = list(read_jsonl(feedback_path))
    train_groups = {
        str(row["source_group_id"]) for row in rows if row["feedback_split"] == "train"
    }
    val_groups = {
        str(row["source_group_id"]) for row in rows if row["feedback_split"] == "val"
    }
    if train_groups & val_groups:
        raise RuntimeError("Doctor train/validation group overlap")
    if len(train_groups) != 150 or len(val_groups) != 38:
        raise RuntimeError("Unexpected doctor consensus group counts")
    return {
        "rows": len(rows),
        "train_groups": len(train_groups),
        "validation_groups": len(val_groups),
        "group_overlap": 0,
        "sha256": _sha256(feedback_path),
    }


def _plan(base: Path, override: Path, output: Path) -> dict[str, Any]:
    config = deep_merge(load_yaml(base), load_yaml(override))
    feedback = REPOSITORY_ROOT / str(config["data"]["doctor_roi_feedback"])
    summary = feedback.parent / "summary.json"
    if not feedback.exists() or not summary.exists():
        raise FileNotFoundError("Doctor consensus artifact is incomplete")
    summary_payload = json.loads(summary.read_text(encoding="utf-8"))
    if summary_payload.get("raw_web_files_modified") is not False:
        raise RuntimeError("Doctor snapshot does not attest read-only raw Web inputs")
    if summary_payload.get("policy") != "two_reader_exact_consensus_only":
        raise RuntimeError("Unexpected doctor consensus policy")
    if config["semalign"].get("use_doctor_feedback") is not True:
        raise RuntimeError("Doctor feedback is not enabled")
    if float(config["semalign"].get("doctor_evidence_replay_weight", -1)) != 0.0:
        raise RuntimeError("Sparse doctor Evidence labels must remain evaluation-only")
    if float(config["semalign"].get("doctor_confounder_replay_weight", -1)) != 0.0:
        raise RuntimeError("Sparse doctor Confounder labels must remain evaluation-only")
    plan = {
        "protocol": "doctor_consensus_v2_auxiliary_training",
        "seeds": list(SEEDS),
        "base_config": {"path": str(base), "sha256": _sha256(base)},
        "override_config": {"path": str(override), "sha256": _sha256(override)},
        "doctor_consensus": _doctor_audit(feedback),
        "doctor_summary_sha256": _sha256(summary),
        "runtime_environment": {"CUBLAS_WORKSPACE_CONFIG": EXPECTED_CUBLAS},
        "critical_code_sha256": {
            name: _sha256(REPOSITORY_ROOT / name) for name in CRITICAL_CODE
        },
        "test_predictions_exported_before_freeze": False,
    }
    atomic_write_json(output / "suite_plan.json", plan)
    return plan


def _train_one(seed: int, base: Path, override: Path, output: Path) -> None:
    run = output / f"seed_{seed}"
    command = [
        sys.executable,
        "scripts/run_dec_experiment.py",
        "--base-config",
        str(base),
        "--override",
        str(override),
        "--output",
        str(run),
        "--seed",
        str(seed),
        "--validation-only",
    ]
    _run(command, run / "train_val.log")


def _freeze(output: Path, plan: dict[str, Any]) -> dict[str, Any]:
    artifacts: dict[str, Any] = {}
    for seed in SEEDS:
        run = output / f"seed_{seed}"
        forbidden = (run / "test_dec_predictions.jsonl", run / "metrics.json")
        if any(path.exists() for path in forbidden):
            raise RuntimeError(f"Historical-test artifact exists before freeze for seed {seed}")
        required = {
            "checkpoint": run / "checkpoint" / "best.pt",
            "validation_predictions": run / "val_dec_predictions.jsonl",
            "validation_metrics": run / "validation_metrics.json",
            "resolved_config": run / "resolved_config.yaml",
        }
        missing = [str(path) for path in required.values() if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Incomplete seed {seed}: {missing}")
        artifacts[str(seed)] = {
            name: {"path": str(path.resolve()), "sha256": _sha256(path)}
            for name, path in required.items()
        }
    frozen = {
        "status": "frozen_before_historical_test",
        "suite_plan_sha256": _sha256(output / "suite_plan.json"),
        "runtime_environment": plan["runtime_environment"],
        "artifacts": artifacts,
    }
    atomic_write_json(output / "frozen_suite.json", frozen)
    return frozen


def _test_one(seed: int, output: Path) -> None:
    run = output / f"seed_{seed}"
    config = run / "resolved_config.yaml"
    checkpoint = run / "checkpoint" / "best.pt"
    test_predictions = run / "test_dec_predictions.jsonl"
    _run(
        [
            sys.executable,
            "scripts/export_dec_predictions.py",
            "--config",
            str(config),
            "--checkpoint",
            str(checkpoint),
            "--split",
            "test",
            "--tta",
            "1",
            "--output",
            str(test_predictions),
        ],
        run / "test_export.log",
    )
    _run(
        [
            sys.executable,
            "scripts/evaluate_dec.py",
            "--validation",
            str(run / "val_dec_predictions.jsonl"),
            "--test",
            str(test_predictions),
            "--output",
            str(run / "metrics.json"),
            "--aggregation",
            "mean_probability",
            "--conflict-policy",
            "exclude",
            "--bootstrap-repetitions",
            "2000",
            "--seed",
            str(seed),
        ],
        run / "test_evaluation.log",
    )


def _summary(output: Path, frozen: dict[str, Any]) -> None:
    rows = []
    for seed in SEEDS:
        path = output / f"seed_{seed}" / "metrics.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        metric = payload["group_level"]["unadjusted"]
        dec = payload["dec"]["test_group"]
        rows.append(
            {
                "seed": seed,
                "accuracy": metric["accuracy"],
                "balanced_accuracy": metric["balanced_accuracy"],
                "macro_f1": metric["macro_f1"],
                "macro_auroc": metric["macro_auroc"],
                "compatibility_accuracy": dec["compatibility_accuracy"],
                "target_margin_mean": dec["target_margin_mean"],
                "metrics_sha256": _sha256(path),
            }
        )
    keys = (
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "macro_auroc",
        "compatibility_accuracy",
        "target_margin_mean",
    )
    means = {key: sum(row[key] for row in rows) / len(rows) for key in keys}
    atomic_write_json(
        output / "suite_complete.json",
        {
            "status": "complete",
            "frozen_suite_sha256": _sha256(output / "frozen_suite.json"),
            "runtime_environment": frozen["runtime_environment"],
            "per_seed": rows,
            "mean": means,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-config",
        default="configs/equal_supervision_hierarchical_learned_prototypes_dec.yaml",
    )
    parser.add_argument(
        "--override-config", default="configs/doctor_consensus_v2_override.yaml"
    )
    parser.add_argument(
        "--output-root", default="results/doctor_consensus_v2_20260912"
    )
    parser.add_argument("--max-parallel", type=int, default=2)
    args = parser.parse_args()
    os.chdir(REPOSITORY_ROOT)
    base = Path(args.base_config)
    override = Path(args.override_config)
    output = Path(args.output_root)
    if output.exists():
        raise FileExistsError(f"Fresh output root required: {output}")
    if args.max_parallel not in {1, 2}:
        raise ValueError("max-parallel must be 1 or 2")
    output.mkdir(parents=True)
    plan = _plan(base, override, output)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_parallel) as executor:
        futures = [executor.submit(_train_one, seed, base, override, output) for seed in SEEDS]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    frozen = _freeze(output, plan)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_parallel) as executor:
        futures = [executor.submit(_test_one, seed, output) for seed in SEEDS]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    _summary(output, frozen)


if __name__ == "__main__":
    main()
