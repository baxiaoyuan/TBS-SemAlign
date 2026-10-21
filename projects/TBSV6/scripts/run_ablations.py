#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from tbsv6.config import deep_merge, load_yaml
from tbsv6.io import atomic_write_json


def _run(command: list[str], log_path: Path, *, required: bool = True) -> bool:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"$ {' '.join(command)}", flush=True)
    environment = dict(os.environ)
    environment.setdefault("PYTHONUNBUFFERED", "1")
    with log_path.open("a", encoding="utf-8") as log:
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
    if return_code and required:
        raise RuntimeError(f"Command failed with exit code {return_code}: {' '.join(command)}")
    return return_code == 0


def _resolved_config(
    base: dict[str, Any],
    variant: dict[str, Any],
    seed: int,
    run_dir: Path,
) -> dict[str, Any]:
    config = deep_merge(base, variant.get("override") or {})
    config["seed"] = int(seed)
    config.setdefault("ablation", {})
    config["ablation"].update(
        {
            "id": variant["id"],
            "label": variant["label"],
            "component": variant["component"],
            "reference": variant["reference"],
            "seed": int(seed),
        }
    )
    if variant["component"] == "semproto":
        config["roi_selection"]["calibration_path"] = str(
            (run_dir / "report_gate_calibration.json").resolve()
        )
        config["report_pool"]["domain_adapter_path"] = str(
            (run_dir / "riva_crossfit_adapters.json").resolve()
        )
    return config


def _commands(
    python: str,
    component: str,
    config_path: Path,
    run_dir: Path,
) -> tuple[list[str], list[str], Path]:
    checkpoint_dir = run_dir / "checkpoint"
    checkpoint = checkpoint_dir / "best.pt"
    if component == "locator":
        train = [python, "scripts/train_locator.py", "--config", str(config_path), "--output", str(checkpoint_dir)]
    elif component == "segmenter":
        train = [python, "scripts/train_segmenter.py", "--config", str(config_path), "--output", str(checkpoint_dir)]
    else:
        train = [python, "scripts/train_semproto.py", "--config", str(config_path), "--output", str(checkpoint_dir)]
    evaluate = [
        python,
        "scripts/evaluate_ablation.py",
        "--component",
        component,
        "--config",
        str(config_path),
        "--checkpoint",
        str(checkpoint),
        "--output",
        str(run_dir / "metrics.json"),
    ]
    return train, evaluate, checkpoint


def _semantic_report_audit(
    python: str,
    config_path: Path,
    checkpoint: Path,
    run_dir: Path,
) -> dict[str, bool]:
    stages = {
        "calibration": [
            python,
            "scripts/calibrate_report_gate.py",
            "--config",
            str(config_path),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(run_dir / "report_gate_calibration.json"),
        ],
        "riva_features": [
            python,
            "scripts/extract_riva_crossfit_features.py",
            "--config",
            str(config_path),
            "--checkpoint",
            str(checkpoint),
            "--case-output",
            str(run_dir / "riva_adapter_features.jsonl"),
            "--roi-output",
            str(run_dir / "riva_roi_adapter_features.jsonl"),
        ],
        "riva_adapters": [
            python,
            "scripts/train_riva_crossfit_adapters.py",
            "--case-features",
            str(run_dir / "riva_adapter_features.jsonl"),
            "--roi-features",
            str(run_dir / "riva_roi_adapter_features.jsonl"),
            "--output",
            str(run_dir / "riva_crossfit_adapters.json"),
        ],
        "report_capacity": [
            python,
            "scripts/generate_report_pool.py",
            "--config",
            str(config_path),
            "--checkpoint",
            str(checkpoint),
            "--roi-manifest",
            "data/processed/rois/roi_manifest.jsonl",
            "--output",
            str(run_dir / "report_audit"),
            "--audit-only",
        ],
    }
    status: dict[str, bool] = {}
    for name, command in stages.items():
        if name == "riva_adapters" and not status.get("riva_features", False):
            status[name] = False
            continue
        if name == "report_capacity" and not (
            status.get("calibration", False) and status.get("riva_adapters", False)
        ):
            status[name] = False
            continue
        status[name] = _run(command, run_dir / f"{name}.log", required=False)
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TBSV6 ablations serially on one GPU")
    parser.add_argument("--base-config", default="configs/train.yaml")
    parser.add_argument("--registry", default="configs/ablations.yaml")
    parser.add_argument("--output", default="results/ablations/tbsv6_explainability")
    parser.add_argument("--seeds", nargs="+", type=int, default=[260826])
    parser.add_argument("--groups", nargs="+", default=[])
    parser.add_argument("--only", nargs="+", default=[])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()

    base = load_yaml(args.base_config)
    registry = load_yaml(args.registry)
    variants = registry.get("variants") or []
    if args.groups:
        variants = [variant for variant in variants if variant["group"] in set(args.groups)]
    if args.only:
        variants = [variant for variant in variants if variant["id"] in set(args.only)]
    if not variants:
        raise RuntimeError("No ablation variants were selected")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    python = sys.executable
    suite_status: dict[str, Any] = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "base_config": str(Path(args.base_config).resolve()),
        "registry": str(Path(args.registry).resolve()),
        "seeds": args.seeds,
        "runs": {},
    }
    for variant in variants:
        for seed in args.seeds:
            run_key = f"{variant['id']}/seed_{seed}"
            run_dir = output / "runs" / variant["id"] / f"seed_{seed}"
            metrics_path = run_dir / "metrics.json"
            if args.resume and metrics_path.exists():
                print(f"resume: keeping completed {run_key}", flush=True)
                suite_status["runs"][run_key] = {"status": "reused", "metrics": str(metrics_path)}
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            config = _resolved_config(base, variant, seed, run_dir)
            config_path = run_dir / "resolved_config.yaml"
            config_path.write_text(
                yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            metadata = {
                "variant": variant,
                "seed": seed,
                "started_at": datetime.now(timezone.utc).isoformat(),
            }
            atomic_write_json(run_dir / "metadata.json", metadata)
            try:
                train, evaluate, checkpoint = _commands(
                    python, variant["component"], config_path, run_dir
                )
                _run(train, run_dir / "train.log")
                _run(evaluate, run_dir / "evaluate.log")
                report_status = (
                    _semantic_report_audit(python, config_path, checkpoint, run_dir)
                    if variant["component"] == "semproto"
                    else {}
                )
                suite_status["runs"][run_key] = {
                    "status": "completed",
                    "metrics": str(metrics_path),
                    "report_audit": report_status,
                }
            except Exception as exc:
                suite_status["runs"][run_key] = {"status": "failed", "error": str(exc)}
                atomic_write_json(output / "status.json", suite_status)
                if args.fail_fast:
                    raise
            atomic_write_json(output / "status.json", suite_status)

    suite_status["finished_at"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(output / "status.json", suite_status)
    _run(
        [
            python,
            "scripts/summarize_ablations.py",
            "--registry",
            args.registry,
            "--root",
            str(output),
        ],
        output / "summarize.log",
    )


if __name__ == "__main__":
    main()
