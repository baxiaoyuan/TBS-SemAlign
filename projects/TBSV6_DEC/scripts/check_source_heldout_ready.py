#!/usr/bin/env python3
"""Fail-closed server preflight and suite-level train/validation freeze gate."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tbsv6.evaluation.source_heldout import (
    ELIGIBLE_STATUS,
    PROTOCOL_ROLE,
    code_bundle,
    file_sha256,
)
from tbsv6.io import atomic_write_json


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _verify_artifacts(directory: Path, completion: dict[str, Any]) -> None:
    for name, digest in completion["artifact_sha256"].items():
        path = directory / name
        if not path.is_file() or file_sha256(path) != digest:
            raise RuntimeError(f"Frozen artifact is missing or changed: {path}")


def _verify_completion_identity(
    completion: dict[str, Any], *, source: str, model: str, seed: int
) -> None:
    expected_artifacts = {
        "run_protocol.json",
        "history.jsonl",
        "best.pt",
        "validation_group_predictions.jsonl",
        "validation_metrics.json",
    }
    checks = {
        "protocol_role": completion.get("protocol_role") == PROTOCOL_ROLE,
        "stage": completion.get("stage") == "train-val-complete-heldout-unopened",
        "heldout_source": str(completion.get("heldout_source")) == source,
        "model": str(completion.get("model")) == model,
        "seed": int(completion.get("seed", -1)) == int(seed),
        "heldout_cache_opened": completion.get("heldout_cache_opened") is False,
        "heldout_used_for_selection": completion.get(
            "heldout_used_for_model_or_epoch_selection"
        )
        is False,
        "artifact_registry": set(completion.get("artifact_sha256", {}))
        == expected_artifacts,
    }
    if not all(checks.values()):
        raise RuntimeError(
            "Train-val completion identity/provenance failed: "
            + ", ".join(sorted(name for name, passed in checks.items() if not passed))
        )


def _base_checks(root: Path, config_path: Path) -> tuple[dict[str, Any], str]:
    plan_path = root / "protocol_plan.json"
    if not plan_path.is_file():
        raise FileNotFoundError(f"Protocol plan is missing: {plan_path}")
    plan = _read_object(plan_path)
    if plan.get("protocol_role") != PROTOCOL_ROLE:
        raise RuntimeError("Protocol root has the wrong experiment role")
    if file_sha256(config_path) != str(plan.get("config_sha256")):
        raise RuntimeError("Registered source-held-out config changed")
    current_code = code_bundle(REPOSITORY_ROOT)
    if current_code["sha256"] != str(plan.get("code_bundle", {}).get("sha256")):
        raise RuntimeError("Critical source-held-out code changed after protocol freeze")
    return plan, file_sha256(plan_path)


def _fold_directory(root: Path, source: str) -> Path:
    # Registered source IDs are restricted to safe identifiers by the config.
    safe_characters = (
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
    )
    if not source or any(character not in safe_characters for character in source):
        raise ValueError(f"Unsafe registered source ID: {source!r}")
    return root / f"source_{source}"


def _train_val_preflight(root: Path, plan: dict[str, Any], plan_sha256: str) -> dict[str, Any]:
    if (root / "suite_train_val_frozen.json").exists():
        raise RuntimeError("The suite is already frozen; no further train-val runs may start")
    ready_runs = 0
    completed_runs = 0
    na_folds = 0
    for fold in plan["fold_plan"]["folds"]:
        source = str(fold["heldout_source"])
        directory = _fold_directory(root, source)
        manifest_path = directory / "fold_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Fold manifest is missing: {manifest_path}")
        manifest = _read_object(manifest_path)
        manifest_checks = {
            "plan": manifest.get("protocol_plan_sha256") == plan_sha256,
            "source": str(manifest.get("heldout_source")) == source,
            "status": manifest.get("status") == fold["status"],
            "fold_assignment": str(manifest.get("fold_assignment_sha256"))
            == str(fold["fold_assignment_sha256"]),
        }
        if fold["status"] == ELIGIBLE_STATUS:
            manifest_checks.update(
                {
                    "distributions": manifest.get("distributions")
                    == fold["distributions"],
                    "group_overlap": manifest.get("group_overlap")
                    == fold["group_overlap"],
                }
            )
        if not all(manifest_checks.values()):
            raise RuntimeError(
                f"Fold manifest differs from the registered plan for {source}: "
                + ", ".join(
                    sorted(name for name, passed in manifest_checks.items() if not passed)
                )
            )
        if fold["status"] != ELIGIBLE_STATUS:
            na_folds += 1
            if manifest.get("training_or_evaluation_permitted") is not False:
                raise RuntimeError(f"NA fold is incorrectly runnable: {source}")
            continue
        caches = {str(row["split"]): row for row in manifest["derived_caches"]}
        if set(caches) != {"train", "validation", "heldout"}:
            raise RuntimeError(f"Fold cache registry is incomplete: {source}")
        # Deliberately do not stat, hash, or open caches["heldout"] here.
        for split in ("train", "validation"):
            path = Path(caches[split]["path"])
            if not path.is_file() or file_sha256(path) != caches[split]["sha256"]:
                raise RuntimeError(f"Development cache is missing or changed: {path}")
        for model in plan["registered_models"]:
            for seed in plan["registered_seeds"]:
                ready_runs += 1
                run_dir = directory / "runs" / f"{model}_seed{int(seed)}"
                completion_path = run_dir / "train_val_complete.json"
                heldout_artifacts = (
                    run_dir / "heldout_group_predictions.jsonl",
                    run_dir / "heldout_metrics.json",
                    run_dir / "evaluation_complete.json",
                )
                if any(path.exists() for path in heldout_artifacts):
                    raise RuntimeError(
                        "Held-out output exists before the complete suite freeze: "
                        f"{run_dir}"
                    )
                if completion_path.is_file():
                    completion = _read_object(completion_path)
                    _verify_completion_identity(
                        completion, source=source, model=str(model), seed=int(seed)
                    )
                    _verify_artifacts(run_dir, completion)
                    completed_runs += 1
    if ready_runs == 0:
        raise RuntimeError(
            "No source fold passed the registered four-class support gate; "
            "train-val execution is not permitted"
        )
    return {
        "stage": "train-val-preflight",
        "ready_registered_runs": ready_runs,
        "already_completed_runs": completed_runs,
        "na_folds": na_folds,
        "heldout_cache_opened_by_preflight": False,
        "safe_to_start_or_continue_train_val": True,
    }


def _freeze_payload(root: Path, plan: dict[str, Any], plan_sha256: str) -> dict[str, Any]:
    runs = []
    for fold in plan["fold_plan"]["folds"]:
        if fold["status"] != ELIGIBLE_STATUS:
            continue
        source = str(fold["heldout_source"])
        directory = _fold_directory(root, source)
        for model in plan["registered_models"]:
            for seed in plan["registered_seeds"]:
                run_dir = directory / "runs" / f"{model}_seed{int(seed)}"
                completion_path = run_dir / "train_val_complete.json"
                if not completion_path.is_file():
                    raise RuntimeError(
                        "Cannot freeze before every registered train-val run completes: "
                        f"{completion_path}"
                    )
                completion = _read_object(completion_path)
                _verify_completion_identity(
                    completion, source=source, model=str(model), seed=int(seed)
                )
                _verify_artifacts(run_dir, completion)
                if any(
                    (run_dir / name).exists()
                    for name in (
                        "heldout_group_predictions.jsonl",
                        "heldout_metrics.json",
                        "evaluation_complete.json",
                    )
                ):
                    raise RuntimeError(f"Held-out artifacts predate suite freeze: {run_dir}")
                runs.append(
                    {
                        "heldout_source": source,
                        "model": str(model),
                        "seed": int(seed),
                        "run_directory": str(run_dir.resolve()),
                        "train_val_complete_sha256": file_sha256(completion_path),
                        "artifact_sha256": completion["artifact_sha256"],
                    }
                )
    if not runs:
        raise RuntimeError(
            "Cannot freeze an empty source-held-out suite: no source fold passed "
            "the registered four-class support gate"
        )
    return {
        "schema_version": 1,
        "protocol_role": PROTOCOL_ROLE,
        "stage": "complete_registered_train_val_suite_frozen_before_any_heldout_open",
        "protocol_plan_sha256": plan_sha256,
        "config_sha256": str(plan["config_sha256"]),
        "code_bundle_sha256": str(plan["code_bundle"]["sha256"]),
        "all_registered_train_val_runs_complete": True,
        "heldout_cache_opened_while_freezing": False,
        "registered_run_count": len(runs),
        "runs": runs,
    }


def _ensure_freeze(path: Path, value: dict[str, Any]) -> str:
    if path.exists():
        if _read_object(path) != value:
            raise RuntimeError("Existing suite_train_val_frozen.json differs")
    else:
        atomic_write_json(path, value)
    return file_sha256(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check source-held-out server readiness without starting a GPU job"
    )
    parser.add_argument("--protocol-root", required=True)
    parser.add_argument("--config", default="configs/source_heldout_fixed_roi.yaml")
    parser.add_argument("--stage", choices=("train-val", "freeze"), required=True)
    args = parser.parse_args()
    root = Path(args.protocol_root).resolve()
    config_path = Path(args.config).resolve()
    plan, plan_sha256 = _base_checks(root, config_path)
    free_bytes = int(shutil.disk_usage(root).free)
    required_free_bytes = int(
        plan["resource_estimate"].get("run_artifact_disk_reserve_bytes", 0)
    )
    if free_bytes < required_free_bytes:
        raise RuntimeError(
            "Insufficient free disk for the registered run-artifact reserve: "
            f"free={free_bytes}, required={required_free_bytes}"
        )
    if args.stage == "train-val":
        result = _train_val_preflight(root, plan, plan_sha256)
    else:
        freeze = _freeze_payload(root, plan, plan_sha256)
        freeze_path = root / "suite_train_val_frozen.json"
        result = {
            "stage": "freeze",
            "suite_train_val_frozen": str(freeze_path),
            "suite_train_val_frozen_sha256": _ensure_freeze(freeze_path, freeze),
            "registered_run_count": int(freeze["registered_run_count"]),
            "heldout_cache_opened_by_preflight": False,
            "safe_to_start_heldout_evaluation": True,
        }
    result.update(
        {
            "protocol_role": PROTOCOL_ROLE,
            "protocol_plan_sha256": plan_sha256,
            "free_disk_bytes": free_bytes,
            "required_free_disk_bytes": required_free_bytes,
            "free_disk_check_passed": True,
            "resource_estimate": plan["resource_estimate"],
            "gpu_process_started": False,
        }
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
