#!/usr/bin/env python3
"""Fail-closed three-seed summary for the fixed CLIP-text semantic baseline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


SEEDS = (260830, 260831, 260832)
METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "macro_auroc")
GROUP_CONFLICT_POLICY = "exclude_entire_group_if_multiple_targets"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def prediction_identity(
    path: Path, checkpoint_sha256: str
) -> tuple[dict[str, int], list[str]]:
    targets_by_group: dict[str, set[int]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("checkpoint_sha256") != checkpoint_sha256:
                raise RuntimeError(f"Prediction/checkpoint SHA mismatch: {path}")
            group = str(row["group_id"])
            target = int(row["target"])
            targets_by_group.setdefault(group, set()).add(target)
    if not targets_by_group:
        raise RuntimeError(f"Empty prediction file: {path}")
    conflicting_groups = sorted(
        group for group, targets in targets_by_group.items() if len(targets) > 1
    )
    identity = {
        group: next(iter(targets))
        for group, targets in targets_by_group.items()
        if len(targets) == 1
    }
    if not identity:
        raise RuntimeError(f"No unambiguous groups remain after exclusion: {path}")
    return identity, conflicting_groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    root = Path(args.results_root).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    common_identity: dict[str, int] | None = None
    common_conflicting_groups: list[str] | None = None
    artifact_hashes: dict[str, str] = {}
    for seed in SEEDS:
        run = root / f"seed_{seed}"
        checkpoint = run / "checkpoint" / "best.pt"
        prediction = run / "test_dec_predictions.jsonl"
        metrics_path = run / "test_raw_metrics.json"
        config = run / "resolved_config.yaml"
        for path in (checkpoint, prediction, metrics_path, config):
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(path)
            artifact_hashes[str(path)] = file_sha256(path)
        checkpoint_sha = artifact_hashes[str(checkpoint)]
        identity, conflicting_groups = prediction_identity(prediction, checkpoint_sha)
        if common_identity is None:
            common_identity = identity
            common_conflicting_groups = conflicting_groups
        elif identity != common_identity:
            raise RuntimeError("Generic semantic test group/target identity differs across seeds")
        elif conflicting_groups != common_conflicting_groups:
            raise RuntimeError("Generic semantic conflicting groups differ across seeds")
        with metrics_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload["protocol"]["prediction_sha256"] != artifact_hashes[str(prediction)]:
            raise RuntimeError(f"Metric/prediction SHA mismatch: {metrics_path}")
        audit = payload.get("audit", {})
        audit_checks = {
            "conflict_policy": audit.get("conflict_policy") == "exclude",
            "excluded_conflict_groups": int(audit.get("excluded_conflict_groups", -1))
            == len(conflicting_groups),
            "evaluated_groups": int(audit.get("evaluated_groups", -1)) == len(identity),
            "support_groups": int(payload["metrics"].get("support_groups", -1))
            == len(identity),
        }
        failed = [name for name, passed in audit_checks.items() if not passed]
        if failed:
            raise RuntimeError(
                f"Metric grouping audit does not match the registered exclusion rule: "
                f"{metrics_path}: {failed}"
            )
        row = {"seed": seed, **{name: float(payload["metrics"][name]) for name in METRICS}}
        rows.append(row)

    summary = {
        name: {
            "mean": statistics.fmean(row[name] for row in rows),
            "sample_sd": statistics.stdev(row[name] for row in rows),
        }
        for name in METRICS
    }
    result = {
        "schema_version": 2,
        "protocol_role": "historical_semantic_stage_generic_text_control",
        "method": "OpenAI-CLIP-text-geometry anchored hierarchical alignment",
        "seeds": list(SEEDS),
        "groups": len(common_identity or {}),
        "grouping": {
            "unit": "group_id",
            "conflict_policy": GROUP_CONFLICT_POLICY,
            "excluded_conflicting_group_count": len(common_conflicting_groups or []),
            "excluded_conflicting_group_ids": common_conflicting_groups or [],
            "excluded_conflicting_group_ids_sha256": canonical_sha256(
                common_conflicting_groups or []
            ),
            "kept_group_target_sha256": canonical_sha256(common_identity or {}),
        },
        "per_seed": rows,
        "summary": summary,
        "artifact_sha256": artifact_hashes,
        "clinical_evidence_validity": "not_evaluated",
    }
    json_path = output / "generic_semantic_summary.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (output / "generic_semantic_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=("seed", *METRICS))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Generic semantic alignment: three-seed historical summary",
        "",
        "This is a semantic-stage control, not a clinical evidence-validity result.",
        (
            f"Groups with conflicting record-level targets were excluded in full: "
            f"{len(common_conflicting_groups or [])}."
        ),
        "",
        "| Metric | Mean | Sample SD |",
        "|---|---:|---:|",
    ]
    for name in METRICS:
        lines.append(f"| {name} | {summary[name]['mean']:.6f} | {summary[name]['sample_sd']:.6f} |")
    (output / "generic_semantic_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
