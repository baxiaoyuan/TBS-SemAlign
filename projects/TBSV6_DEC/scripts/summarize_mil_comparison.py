#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from tbsv6.io import atomic_write_json


METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "macro_auroc")
BINARY_METRICS = ("binary_accuracy", "sensitivity", "specificity", "binary_auroc")
CLASS_METRICS = tuple(f"class_{index}_recall" for index in range(4))
CALIBRATION_METRICS = (
    "top_label_ece_15bin",
    "multiclass_brier",
    "multiclass_nll",
)
ALL_METRICS = METRICS + BINARY_METRICS + CLASS_METRICS + CALIBRATION_METRICS


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize fixed-feature MIL baselines")
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    root = Path(args.results_root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    runs = []
    for path in sorted(root.glob("*_seed*/metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        row = {
            "model": payload["model"],
            "seed": int(payload["seed"]),
            "best_epoch": int(payload["training"]["best_epoch"]),
            "metrics_path": str(path.resolve()),
            "backbone": str(payload.get("protocol", {}).get("backbone", "unknown")),
            "feature_protocol": str(
                payload.get("protocol", {}).get("feature_protocol", "unknown")
            ),
        }
        result_metrics = payload["group_level"]["metrics"]
        row.update({name: float(result_metrics[name]) for name in ALL_METRICS})
        runs.append(row)
    grouped = {}
    for row in runs:
        grouped.setdefault(row["model"], []).append(row)
    summaries = []
    for model, rows in sorted(grouped.items()):
        summary = {"model": model, "seeds": len(rows)}
        summary["seed_ids"] = sorted(int(row["seed"]) for row in rows)
        for name in ALL_METRICS:
            values = [row[name] for row in rows]
            summary[f"{name}_mean"] = statistics.fmean(values)
            summary[f"{name}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        summaries.append(summary)
    atomic_write_json(output / "runs.json", runs)
    atomic_write_json(output / "summary.json", summaries)
    with (output / "runs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(runs[0]) if runs else ["model", "seed"])
        writer.writeheader()
        writer.writerows(runs)
    backbones = sorted({row["backbone"] for row in runs})
    feature_protocols = sorted({row["feature_protocol"] for row in runs})
    if len(backbones) != 1 or len(feature_protocols) != 1:
        raise RuntimeError(
            "Refusing to summarize mixed feature protocols: "
            f"backbones={backbones}, feature_protocols={feature_protocols}"
        )
    backbone = backbones[0] if backbones else "unknown"
    feature_protocol = feature_protocols[0] if feature_protocols else "unknown"
    lines = [
        "# Fixed-feature MIL comparison",
        "",
        f"Frozen backbone: `{backbone}`. Feature protocol: `{feature_protocol}`. "
        "Epoch selection uses validation source groups only; test results are "
        "aggregated over independent source groups.",
        "",
        "| Model | Seeds | Accuracy | Balanced Accuracy | Macro-F1 | Macro-AUROC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        values = [
            f"{100 * row[f'{name}_mean']:.2f} ± {100 * row[f'{name}_std']:.2f}"
            for name in METRICS
        ]
        lines.append(f"| {row['model']} | {row['seeds']} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "## Binary screening metrics",
            "",
            "| Model | Binary Accuracy | Sensitivity | Specificity | Binary AUROC |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in summaries:
        values = [
            f"{100 * row[f'{name}_mean']:.2f} ± {100 * row[f'{name}_std']:.2f}"
            for name in BINARY_METRICS
        ]
        lines.append(f"| {row['model']} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "## Class recall",
            "",
            "| Model | NILM | LSIL | HSIL | SCC |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in summaries:
        values = [
            f"{100 * row[f'{name}_mean']:.2f} ± {100 * row[f'{name}_std']:.2f}"
            for name in CLASS_METRICS
        ]
        lines.append(f"| {row['model']} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "## Calibration",
            "",
            "ECE is top-label expected calibration error with 15 equal-width bins. "
            "The multiclass Brier score is the unscaled sum over four classes.",
            "",
            "| Model | ECE ↓ (%) | Brier ↓ | NLL ↓ |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in summaries:
        values = [
            f"{100 * row['top_label_ece_15bin_mean']:.2f} ± "
            f"{100 * row['top_label_ece_15bin_std']:.2f}",
            f"{row['multiclass_brier_mean']:.4f} ± "
            f"{row['multiclass_brier_std']:.4f}",
            f"{row['multiclass_nll_mean']:.4f} ± "
            f"{row['multiclass_nll_std']:.4f}",
        ]
        lines.append(f"| {row['model']} | " + " | ".join(values) + " |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"runs": len(runs), "models": len(summaries)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
