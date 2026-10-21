#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any


PRIMARY_METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "macro_auroc")
PAPER_TARGETS = {
    "accuracy": 0.9284,
    "balanced_accuracy": 0.9252,
    "macro_f1": 0.9211,
    "macro_auroc": 0.9748,
}


def _variant(name: str) -> str:
    return re.sub(r"_seed\d+$", "", name)


def _seed(name: str) -> int | None:
    match = re.search(r"_seed(\d+)$", name)
    return int(match.group(1)) if match else None


def _run_row(directory: Path) -> dict[str, Any]:
    metrics_path = directory / "metrics.json"
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    group = payload["group_level"]["dec_adjusted"]
    dec = payload.get("dec", {}).get("test_group", {})
    row: dict[str, Any] = {
        "variant": _variant(directory.name),
        "run": directory.name,
        "seed": _seed(directory.name),
        "metrics_path": str(metrics_path.resolve()),
    }
    row.update({name: float(group[name]) for name in PRIMARY_METRICS})
    for class_index in range(4):
        row[f"class_{class_index}_recall"] = float(group[f"class_{class_index}_recall"])
        row[f"class_{class_index}_f1"] = float(group[f"class_{class_index}_f1"])
    for name in (
        "compatibility_accuracy",
        "target_margin_mean",
        "target_sufficiency_mean",
        "target_contradiction_mean",
        "evidence_sufficient_rate_at_0_5",
        "evidence_contradiction_rate_at_0_5",
        "dec_evidence_abstention_rate_at_0_5",
    ):
        row[name] = float(dec[name]) if name in dec else None
    return row


def _is_dec_run(directory: Path) -> bool:
    metrics_path = directory / "metrics.json"
    if not metrics_path.exists():
        return False
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    group = payload.get("group_level")
    return isinstance(group, dict) and isinstance(group.get("dec_adjusted"), dict)


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["variant"]), []).append(row)
    result = []
    metric_names = [
        *PRIMARY_METRICS,
        *(f"class_{index}_recall" for index in range(4)),
        "compatibility_accuracy",
        "target_margin_mean",
        "target_sufficiency_mean",
        "target_contradiction_mean",
        "evidence_sufficient_rate_at_0_5",
        "evidence_contradiction_rate_at_0_5",
        "dec_evidence_abstention_rate_at_0_5",
    ]
    for variant, items in sorted(grouped.items()):
        summary: dict[str, Any] = {"variant": variant, "runs": len(items)}
        for name in metric_names:
            values = [float(item[name]) for item in items if item.get(name) is not None]
            summary[f"{name}_mean"] = statistics.fmean(values) if values else None
            summary[f"{name}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0 if values else None
        summary["all_paper_targets_pass"] = all(
            summary[f"{name}_mean"] is not None
            and summary[f"{name}_mean"] >= target
            for name, target in PAPER_TARGETS.items()
        )
        result.append(summary)
    return result


def _markdown(summary: list[dict[str, Any]]) -> str:
    lines = [
        "# DEC experiment summary",
        "",
        "All values are independent source-group-level results. Values are mean ± sample standard deviation across available seeds.",
        "",
        "| Variant | Seeds | Accuracy | Balanced accuracy | Macro-F1 | Macro-AUROC | All paper gates |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in summary:
        cells = []
        for name in PRIMARY_METRICS:
            mean = row[f"{name}_mean"]
            std = row[f"{name}_std"]
            cells.append(f"{100.0 * mean:.2f} ± {100.0 * std:.2f}" if mean is not None else "NA")
        lines.append(
            f"| {row['variant']} | {row['runs']} | {' | '.join(cells)} | "
            f"{'yes' if row['all_paper_targets_pass'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "Paper gates: Accuracy 92.84%, Balanced Accuracy 92.52%, Macro-F1 92.11%, Macro-AUROC 97.48%.",
            "DEC sufficiency/contradiction rates use descriptive 0.5 thresholds and are not clinical operating points.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize completed grouped DEC runs")
    parser.add_argument("--results-root", default="results/dec")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    root = Path(args.results_root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = [
        _run_row(directory)
        for directory in sorted(root.iterdir())
        if directory.is_dir() and _is_dec_run(directory)
    ]
    summary = _aggregate(rows)
    (output / "runs.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fieldnames = sorted({key for row in rows for key in row})
    with (output / "runs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.md").write_text(_markdown(summary), encoding="utf-8")
    print(json.dumps({"runs": len(rows), "variants": len(summary)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
