#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the complete TBSV6 training and report pipeline")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["cccid_v2", "riva", "apcdata", "lbc", "bmt", "sipakmed"],
    )
    parser.add_argument("--start-at")
    parser.add_argument("--stop-after")
    args = parser.parse_args()
    python = sys.executable
    stages = [
        (
            "doctor_consensus",
            [python, "scripts/import_doctor_reviews.py"],
            Path("data/processed/doctor_reviews/summary.json"),
        ),
        (
            "manifest",
            [python, "scripts/build_manifest.py", "--datasets", *args.datasets],
            Path("data/interim/manifests/all.summary.json"),
        ),
        (
            "quality_gate",
            [python, "scripts/run_quality_gate.py"],
            Path("data/processed/manifests/quality_screened.summary.json"),
        ),
        (
            "split",
            [python, "scripts/split_manifest.py"],
            Path("data/processed/manifests/splits.summary.json"),
        ),
        (
            "report_capacity",
            [python, "scripts/audit_report_capacity.py"],
            Path("data/processed/manifests/report_capacity.json"),
        ),
        (
            "locator",
            [python, "scripts/train_locator.py"],
            Path("results/main/locator/SUCCESS.json"),
        ),
        (
            "segmenter",
            [python, "scripts/train_segmenter.py"],
            Path("results/main/segmenter/SUCCESS.json"),
        ),
        (
            "materialize_rois",
            [python, "scripts/materialize_rois.py"],
            Path("data/processed/rois/summary.json"),
        ),
        (
            "semproto",
            [python, "scripts/train_semproto.py"],
            Path("results/main/semproto/SUCCESS.json"),
        ),
        (
            "evaluation",
            [python, "scripts/evaluate_all.py"],
            Path("results/main/metrics.json"),
        ),
        (
            "report_gate_calibration",
            [python, "scripts/calibrate_report_gate.py"],
            Path("results/main/report_gate_calibration.json"),
        ),
        (
            "riva_crossfit_features",
            [python, "scripts/extract_riva_crossfit_features.py"],
            Path("results/main/riva_roi_adapter_features.jsonl"),
        ),
        (
            "riva_crossfit_adapters",
            [python, "scripts/train_riva_crossfit_adapters.py"],
            Path("results/main/riva_crossfit_adapters.json"),
        ),
        (
            "report_pool",
            [python, "scripts/generate_report_pool.py"],
            Path("results/reports/strict_4x50/manifest.json"),
        ),
    ]
    names = [stage[0] for stage in stages]
    if args.start_at and args.start_at not in names:
        raise KeyError(f"Unknown --start-at {args.start_at}; choose from {names}")
    if args.stop_after and args.stop_after not in names:
        raise KeyError(f"Unknown --stop-after {args.stop_after}; choose from {names}")
    active = args.start_at is None
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    for name, command, marker in stages:
        if name == args.start_at:
            active = True
        if not active:
            continue
        timestamp = datetime.now(timezone.utc).isoformat()
        print(f"[{timestamp}] stage={name} command={' '.join(command)}", flush=True)
        log_path = log_dir / f"pipeline_{name}.log"
        with log_path.open("a", encoding="utf-8") as log:
            environment = dict(os.environ)
            environment.setdefault("PYTHONUNBUFFERED", "1")
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=environment,
            )
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            return_code = process.wait()
        if return_code:
            raise SystemExit(f"stage {name} failed with exit code {return_code}; inspect {log_path}")
        if not marker.exists():
            raise RuntimeError(f"stage {name} completed without required marker {marker}")
        if name == args.stop_after:
            break


if __name__ == "__main__":
    main()
