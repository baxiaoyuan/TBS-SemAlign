#!/usr/bin/env python3
"""Create or sequentially execute the registered source-held-out run matrix."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tbsv6.evaluation.source_heldout import ELIGIBLE_STATUS, PROTOCOL_ROLE, file_sha256
from tbsv6.io import atomic_write_json


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _commands(
    protocol_root: Path,
    config_path: Path,
    stage: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    plan_path = protocol_root / "protocol_plan.json"
    plan = _read_object(plan_path)
    if plan.get("protocol_role") != PROTOCOL_ROLE:
        raise RuntimeError("protocol_plan.json is not a source-held-out protocol")
    rows = []
    na_folds = []
    runner = REPOSITORY_ROOT / "scripts" / "run_source_heldout.py"
    for fold in plan["fold_plan"]["folds"]:
        source = str(fold["heldout_source"])
        fold_dir = protocol_root / f"source_{source}"
        if fold["status"] != ELIGIBLE_STATUS:
            na_folds.append(
                {
                    "heldout_source": source,
                    "status": fold["status"],
                    "na_reasons": fold["na_reasons"],
                }
            )
            continue
        manifest_path = fold_dir / "fold_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Eligible fold is not materialized: {manifest_path}. "
                "Run prepare_source_heldout.py --stage materialize first."
            )
        for model in plan["registered_models"]:
            for seed in plan["registered_seeds"]:
                output = fold_dir / "runs" / f"{model}_seed{int(seed)}"
                command = [
                    sys.executable,
                    "-u",
                    str(runner),
                    "--stage",
                    stage,
                    "--fold-dir",
                    str(fold_dir),
                    "--config",
                    str(config_path),
                    "--model",
                    str(model),
                    "--seed",
                    str(int(seed)),
                    "--output",
                    str(output),
                ]
                rows.append(
                    {
                        "heldout_source": source,
                        "model": str(model),
                        "seed": int(seed),
                        "stage": stage,
                        "output": str(output),
                        "command": command,
                    }
                )
    metadata = {
        "schema_version": 1,
        "protocol_role": PROTOCOL_ROLE,
        "protocol_plan": str(plan_path.resolve()),
        "protocol_plan_sha256": file_sha256(plan_path),
        "config": str(config_path.resolve()),
        "config_sha256": file_sha256(config_path),
        "stage": stage,
        "run_count": len(rows),
        "resource_estimate": plan["resource_estimate"],
    }
    if not rows:
        raise RuntimeError(
            "No registered source-held-out runs are eligible; refusing an empty "
            f"{stage} suite"
        )
    return rows, na_folds, metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plan or sequentially execute the registered source-held-out suite"
    )
    parser.add_argument("--protocol-root", required=True)
    parser.add_argument("--config", default="configs/source_heldout_fixed_roi.yaml")
    parser.add_argument("--stage", choices=("train-val", "evaluate"), required=True)
    parser.add_argument("--output-plan")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually run the commands sequentially; omitted means dry-run only",
    )
    args = parser.parse_args()
    protocol_root = Path(args.protocol_root).resolve()
    config_path = Path(args.config).resolve()
    rows, na_folds, metadata = _commands(protocol_root, config_path, args.stage)
    payload = {**metadata, "runs": rows, "na_folds": na_folds, "execute": bool(args.execute)}
    if args.output_plan:
        atomic_write_json(Path(args.output_plan), payload)
    if args.execute:
        for row in rows:
            subprocess.run(row["command"], cwd=REPOSITORY_ROOT, check=True)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
