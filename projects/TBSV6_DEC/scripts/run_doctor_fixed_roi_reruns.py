#!/usr/bin/env python3
"""Run checkpoint-bound inference on the immutable doctor-displayed ROI set."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml


VARIANTS = (
    "without_dec",
    "support_only",
    "without_sufficiency",
    "without_contradiction",
    "full_dec",
)
SEEDS = (260830, 260831, 260832)


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _valid_prediction(path: Path, checkpoint: Path) -> bool:
    if not path.exists() or not checkpoint.exists():
        return False
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return (
        len(rows) == 200
        and len({str(row["record_id"]) for row in rows}) == 200
        and {str(row.get("checkpoint_sha256")) for row in rows} == {_digest(checkpoint)}
        and {int(row.get("valid_roi_count", -1)) for row in rows} == {6}
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite-root", type=Path, required=True)
    parser.add_argument("--fixed-roi-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    fixed_manifest = args.fixed_roi_manifest.resolve()
    if not fixed_manifest.exists():
        raise FileNotFoundError(fixed_manifest)
    fixed_rows = [line for line in fixed_manifest.read_text().splitlines() if line.strip()]
    if len(fixed_rows) != 1200:
        raise RuntimeError(f"Expected 1,200 fixed displayed ROI rows, found {len(fixed_rows)}")

    completed = []
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(repository)
    environment.setdefault("CUDA_VISIBLE_DEVICES", "0")
    for variant in VARIANTS:
        for seed in SEEDS:
            source = args.suite_root / "runs" / variant / f"seed_{seed}"
            checkpoint = source / "checkpoint" / "best.pt"
            source_config = source / "resolved_config.yaml"
            if not checkpoint.exists() or not source_config.exists():
                raise FileNotFoundError(f"Missing source artifact under {source}")
            destination = args.output_root / variant / f"seed_{seed}"
            destination.mkdir(parents=True, exist_ok=True)
            prediction = destination / "fixed6_predictions.jsonl"
            config_path = destination / "resolved_fixed6_config.yaml"
            config = yaml.safe_load(source_config.read_text())
            config["data"]["roi_manifest"] = str(fixed_manifest)
            config["runtime"]["workers"] = 2
            config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            if not _valid_prediction(prediction, checkpoint):
                subprocess.run(
                    [
                        sys.executable,
                        str(repository / "scripts" / "export_dec_predictions.py"),
                        "--config",
                        str(config_path),
                        "--checkpoint",
                        str(checkpoint),
                        "--split",
                        "review",
                        "--tta",
                        "1",
                        "--output",
                        str(prediction),
                    ],
                    cwd=repository,
                    env=environment,
                    check=True,
                )
            if not _valid_prediction(prediction, checkpoint):
                raise RuntimeError(f"Prediction audit failed: {prediction}")
            completed.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "checkpoint": str(checkpoint.resolve()),
                    "checkpoint_sha256": _digest(checkpoint),
                    "config": str(config_path.resolve()),
                    "config_sha256": _digest(config_path),
                    "predictions": str(prediction.resolve()),
                    "predictions_sha256": _digest(prediction),
                }
            )
    payload = {
        "status": "complete",
        "role": "fixed_doctor_displayed_roi_inference_not_variant_specific_reader_study",
        "live_web_mutated": False,
        "fixed_roi_manifest": str(fixed_manifest),
        "fixed_roi_manifest_sha256": _digest(fixed_manifest),
        "runs": completed,
    }
    complete_path = args.output_root / "fixed6_reruns_complete.json"
    complete_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "runs": len(completed)}, indent=2))


if __name__ == "__main__":
    main()
