#!/usr/bin/env python3
"""Fail-closed summary for the registered source-held-out MIL suite."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import numpy as np

from tbsv6.constants import DIAGNOSES
from tbsv6.evaluation.calibration_diagnostics import confusion_matrix_data, temperature_scale
from tbsv6.evaluation.metrics import (
    binary_screening_metrics,
    calibration_metrics,
    classification_metrics,
)
from tbsv6.evaluation.source_heldout import (
    ELIGIBLE_STATUS,
    PROTOCOL_DISPLAY_NAME,
    PROTOCOL_ROLE,
    code_bundle,
    file_sha256,
)
from tbsv6.io import atomic_write_json, read_jsonl


RAW_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "macro_auroc",
    "binary_accuracy",
    "sensitivity",
    "specificity",
    "binary_auroc",
    "top_label_ece_15bin",
    "multiclass_brier",
    "multiclass_nll",
)


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _assert_close(saved: dict[str, Any], observed: dict[str, float], source: str) -> None:
    for name, value in observed.items():
        if name not in saved:
            raise RuntimeError(f"Saved metrics omit {name!r}: {source}")
        if not np.isclose(float(saved[name]), float(value), rtol=1e-9, atol=1e-10):
            raise RuntimeError(
                f"Saved metric {name!r} cannot be reproduced for {source}: "
                f"saved={saved[name]!r}, observed={value!r}"
            )


def _prediction_audit(
    path: Path,
    metrics: dict[str, Any],
    heldout_source: str,
) -> tuple[list[dict[str, Any]], str]:
    rows = list(read_jsonl(path))
    if not rows:
        raise RuntimeError(f"Prediction file is empty: {path}")
    group_ids = [str(row["group_id"]) for row in rows]
    if len(group_ids) != len(set(group_ids)):
        raise RuntimeError(f"Prediction file repeats group IDs: {path}")
    if {str(row["dataset"]) for row in rows} != {heldout_source}:
        raise RuntimeError(f"Prediction file contains the wrong source: {path}")
    checkpoint_hashes = {str(row["checkpoint_sha256"]) for row in rows}
    cache_hashes = {str(row["cache_sha256"]) for row in rows}
    if checkpoint_hashes != {str(metrics["checkpoint_sha256"])}:
        raise RuntimeError(f"Predictions are not bound to the saved checkpoint: {path}")
    if cache_hashes != {str(metrics["heldout_cache_sha256"])}:
        raise RuntimeError(f"Predictions are not bound to the held-out cache: {path}")
    targets = np.asarray([int(row["target"]) for row in rows], dtype=np.int64)
    raw = np.asarray([row["diagnosis_probability"] for row in rows], dtype=np.float64)
    scaled = np.asarray(
        [row["calibrated_diagnosis_probability"] for row in rows], dtype=np.float64
    )
    if raw.shape != scaled.shape or raw.shape[1] != len(DIAGNOSES):
        raise RuntimeError(f"Prediction probability shapes are invalid: {path}")
    if not np.allclose(raw.sum(axis=1), 1.0, rtol=0.0, atol=1e-7):
        raise RuntimeError(f"Raw prediction rows do not sum to one: {path}")
    expected_scaled = temperature_scale(raw, float(metrics["validation_fitted_temperature"]))
    if not np.allclose(scaled, expected_scaled, rtol=1e-9, atol=1e-10):
        raise RuntimeError(f"Saved calibrated probabilities cannot be reproduced: {path}")
    raw_observed = classification_metrics(targets, raw)
    raw_observed.update(binary_screening_metrics(targets, raw))
    raw_observed.update(calibration_metrics(targets, raw, bins=15))
    scaled_observed = classification_metrics(targets, scaled)
    scaled_observed.update(binary_screening_metrics(targets, scaled))
    scaled_observed.update(calibration_metrics(targets, scaled, bins=15))
    _assert_close(metrics["raw_primary_metrics"], raw_observed, str(path))
    _assert_close(metrics["temperature_scaled_secondary_metrics"], scaled_observed, str(path))
    observed_matrix = confusion_matrix_data(targets, raw, DIAGNOSES)
    observed_matrix["decision_rule"] = "argmax_raw_primary_probability"
    if observed_matrix != metrics["confusion_matrix"]:
        raise RuntimeError(f"Confusion matrix cannot be reproduced: {path}")
    ordered_rows = sorted(rows, key=lambda value: value["group_id"])
    identity = "\n".join(
        f"{row['group_id']}\t{int(row['target'])}" for row in ordered_rows
    )
    import hashlib

    return rows, hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _run_row(
    run_dir: Path,
    *,
    source: str,
    model: str,
    seed: int,
    plan_sha256: str,
    manifest_sha256: str,
    code_sha256: str,
    config_sha256: str,
) -> tuple[dict[str, Any], str]:
    train_complete_path = run_dir / "train_val_complete.json"
    eval_complete_path = run_dir / "evaluation_complete.json"
    metrics_path = run_dir / "heldout_metrics.json"
    predictions_path = run_dir / "heldout_group_predictions.jsonl"
    for path in (train_complete_path, eval_complete_path, metrics_path, predictions_path):
        if not path.is_file():
            raise RuntimeError(f"Registered run is incomplete: {path}")
    train_complete = _read_object(train_complete_path)
    eval_complete = _read_object(eval_complete_path)
    for completion, prefix in (
        (train_complete, "train-val"),
        (eval_complete, "heldout"),
    ):
        for name, digest in completion["artifact_sha256"].items():
            path = run_dir / name
            if not path.is_file() or file_sha256(path) != digest:
                raise RuntimeError(f"Changed {prefix} artifact: {path}")
    metrics = _read_object(metrics_path)
    expected = {
        "protocol_role": metrics.get("protocol_role") == PROTOCOL_ROLE,
        "source": str(metrics.get("heldout_source")) == source,
        "model": str(metrics.get("model")) == model,
        "seed": int(metrics.get("seed", -1)) == int(seed),
        "plan": str(metrics.get("protocol_plan_sha256")) == plan_sha256,
        "manifest": str(metrics.get("fold_manifest_sha256")) == manifest_sha256,
        "code": str(metrics.get("code_bundle_sha256")) == code_sha256,
        "config": str(metrics.get("config_sha256")) == config_sha256,
        "not_selected": metrics.get("evaluation_was_used_for_selection") is False,
        "checkpoint_frozen": eval_complete.get("checkpoint_frozen_before_heldout_open")
        is True,
    }
    if not all(expected.values()):
        raise RuntimeError(
            f"Run provenance failed for {run_dir}: "
            + ", ".join(sorted(name for name, passed in expected.items() if not passed))
        )
    rows, identity_sha256 = _prediction_audit(predictions_path, metrics, source)
    raw = metrics["raw_primary_metrics"]
    scaled = metrics["temperature_scaled_secondary_metrics"]
    lsil = metrics["lsil_analysis"]
    result = {
        "heldout_source": source,
        "model": model,
        "seed": int(seed),
        "groups": len(rows),
        "group_target_identity_sha256": identity_sha256,
        "checkpoint_sha256": str(metrics["checkpoint_sha256"]),
        "metrics_path": str(metrics_path.resolve()),
        **{name: float(raw[name]) for name in RAW_METRICS},
        "temperature_scaled_top_label_ece_15bin": float(
            scaled["top_label_ece_15bin"]
        ),
        "temperature_scaled_multiclass_brier": float(scaled["multiclass_brier"]),
        "temperature_scaled_multiclass_nll": float(scaled["multiclass_nll"]),
        "lsil_support": int(lsil["support"]),
        "lsil_recall": float(lsil["recall"]),
        "lsil_precision": float(lsil["precision"]),
        "lsil_f1": float(lsil["f1"]),
    }
    return result, identity_sha256


def _summaries(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in runs:
        grouped.setdefault((row["heldout_source"], row["model"]), []).append(row)
    metric_names = list(RAW_METRICS) + [
        "temperature_scaled_top_label_ece_15bin",
        "temperature_scaled_multiclass_brier",
        "temperature_scaled_multiclass_nll",
        "lsil_recall",
        "lsil_precision",
        "lsil_f1",
    ]
    result = []
    for (source, model), rows in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "heldout_source": source,
            "model": model,
            "seeds": len(rows),
            "seed_ids": sorted(int(row["seed"]) for row in rows),
            "groups": int(rows[0]["groups"]),
            "lsil_support": int(rows[0]["lsil_support"]),
        }
        for name in metric_names:
            values = [float(row[name]) for row in rows]
            summary[f"{name}_mean"] = statistics.fmean(values)
            summary[f"{name}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        result.append(summary)
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]], defaults: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else defaults
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _markdown(
    summaries: list[dict[str, Any]],
    na_folds: list[dict[str, Any]],
    run_count: int,
) -> str:
    lines = [
        f"# {PROTOCOL_DISPLAY_NAME} diagnosis results",
        "",
        "These results use frozen ConvNeXt ROI features and newly trained MIL heads. "
        "They are source-held-out at the fixed-ROI semantic stage and must not be "
        "described as end-to-end external validation.",
        "",
        f"Audited completed runs: **{run_count}**.",
        "",
        "| Held-out source | Model | Seeds | Groups | Macro-F1 | Macro-AUROC | "
        "ECE ↓ | Brier ↓ | LSIL recall |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['heldout_source']} | {row['model']} | {row['seeds']} | "
            f"{row['groups']} | "
            f"{100 * row['macro_f1_mean']:.2f} ± {100 * row['macro_f1_std']:.2f} | "
            f"{100 * row['macro_auroc_mean']:.2f} ± {100 * row['macro_auroc_std']:.2f} | "
            f"{100 * row['top_label_ece_15bin_mean']:.2f} ± "
            f"{100 * row['top_label_ece_15bin_std']:.2f} | "
            f"{row['multiclass_brier_mean']:.4f} ± {row['multiclass_brier_std']:.4f} | "
            f"{100 * row['lsil_recall_mean']:.2f} ± {100 * row['lsil_recall_std']:.2f} |"
        )
    lines.extend(["", "## Ineligible source folds", ""])
    if not na_folds:
        lines.append("All registered source folds met the pre-registered class-support gate.")
    else:
        lines.extend(
            [
                "| Held-out source | Status | Insufficient split/class cells |",
                "|---|---|---|",
            ]
        )
        for fold in na_folds:
            reasons = "; ".join(
                f"{row['split']}/{row['class_name']}={row['observed_groups']}<"
                f"{row['minimum_groups']}"
                for row in fold["na_reasons"]
            )
            lines.append(f"| {fold['heldout_source']} | NA | {reasons} |")
    lines.extend(
        [
            "",
            "Raw, uncalibrated probabilities are primary. Scalar temperature scaling is "
            "fit only on non-held-out validation groups and is reported as a secondary "
            "calibration analysis. Every run retains the checkpoint, configuration, code, "
            "cache and per-group prediction hashes.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit and summarize the complete source-held-out diagnosis suite"
    )
    parser.add_argument("--protocol-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    root = Path(args.protocol_root).resolve()
    output = Path(args.output_dir).resolve()
    plan_path = root / "protocol_plan.json"
    plan = _read_object(plan_path)
    if plan.get("protocol_role") != PROTOCOL_ROLE:
        raise RuntimeError("Not a registered source-held-out plan")
    plan_sha256 = file_sha256(plan_path)
    current_code = code_bundle(REPOSITORY_ROOT)
    if current_code["sha256"] != plan["code_bundle"]["sha256"]:
        raise RuntimeError("Critical code changed after the protocol was frozen")

    runs = []
    na_folds = []
    identities: dict[str, str] = {}
    for fold in plan["fold_plan"]["folds"]:
        source = str(fold["heldout_source"])
        fold_dir = root / f"source_{source}"
        manifest_path = fold_dir / "fold_manifest.json"
        if not manifest_path.is_file():
            raise RuntimeError(f"Fold manifest is missing: {manifest_path}")
        manifest = _read_object(manifest_path)
        manifest_sha256 = file_sha256(manifest_path)
        if fold["status"] != ELIGIBLE_STATUS:
            if manifest.get("status") != fold["status"] or manifest.get("na_reasons") != fold[
                "na_reasons"
            ]:
                raise RuntimeError(f"NA fold manifest differs from protocol plan: {source}")
            na_folds.append(
                {
                    "heldout_source": source,
                    "status": str(fold["status"]),
                    "na_reasons": list(fold["na_reasons"]),
                }
            )
            continue
        for model in plan["registered_models"]:
            for seed in plan["registered_seeds"]:
                row, identity = _run_row(
                    fold_dir / "runs" / f"{model}_seed{int(seed)}",
                    source=source,
                    model=str(model),
                    seed=int(seed),
                    plan_sha256=plan_sha256,
                    manifest_sha256=manifest_sha256,
                    code_sha256=str(plan["code_bundle"]["sha256"]),
                    config_sha256=str(plan["config_sha256"]),
                )
                if source in identities and identities[source] != identity:
                    raise RuntimeError(
                        f"Held-out group/target identity differs across runs for {source}"
                    )
                identities[source] = identity
                runs.append(row)
    summaries = _summaries(runs)
    expected_runs = sum(
        fold["status"] == ELIGIBLE_STATUS for fold in plan["fold_plan"]["folds"]
    ) * len(plan["registered_models"]) * len(plan["registered_seeds"])
    if len(runs) != expected_runs:
        raise RuntimeError(f"Expected {expected_runs} runs, audited {len(runs)}")

    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "protocol_role": PROTOCOL_ROLE,
        "protocol_display_name": PROTOCOL_DISPLAY_NAME,
        "claim_boundary": plan["claim_boundary"],
        "protocol_plan_sha256": plan_sha256,
        "code_bundle_sha256": str(plan["code_bundle"]["sha256"]),
        "complete_registered_suite": True,
        "runs": runs,
        "summary": summaries,
        "na_folds": na_folds,
    }
    atomic_write_json(output / "source_heldout_summary.json", payload)
    _write_csv(output / "source_heldout_runs.csv", runs, ["heldout_source", "model", "seed"])
    _write_csv(
        output / "source_heldout_summary.csv",
        summaries,
        ["heldout_source", "model", "seeds"],
    )
    (output / "source_heldout_summary.md").write_text(
        _markdown(summaries, na_folds, len(runs)), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "runs": len(runs),
                "eligible_sources": len(identities),
                "na_sources": len(na_folds),
                "output": str(output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
