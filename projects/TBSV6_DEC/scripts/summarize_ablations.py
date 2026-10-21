#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from tbsv6.config import load_yaml
from tbsv6.io import atomic_write_json


METRICS = {
    "locator": (
        "locator.precision",
        "locator.recall",
        "locator.f1",
        "locator.average_precision",
        "locator.positive_field_recall_at_6",
        "locator.matched_class_accuracy",
    ),
    "segmenter": (
        "segmenter.nucleus_dice",
        "segmenter.nucleus_iou",
        "segmenter.cell_dice",
        "segmenter.cell_iou",
        "segmenter.boundary_f1",
    ),
    "semproto": (
        "diagnosis.accuracy",
        "diagnosis.balanced_accuracy",
        "diagnosis.macro_f1",
        "diagnosis.macro_recall",
        "diagnosis.macro_auroc",
        "diagnosis.binary_accuracy",
        "diagnosis.binary_auroc",
        "diagnosis.sensitivity",
        "diagnosis.specificity",
        "diagnosis.class_1_recall",
        "diagnosis.class_2_recall",
        "diagnosis.class_3_recall",
        "roi_semantics.macro_f1",
        "roi_semantics.macro_recall",
        "clinical_ranker.f1",
        "clinical_ranker.auroc",
        "confounder.accuracy",
        "confounder.macro_auroc",
        "semantic_consistency.consistency_rate",
        "confusion_subsets.public_phenotypes.inflammatory_to_positive.false_positive_rate",
        "confusion_subsets.public_phenotypes.atrophic_to_hsil_scc.false_positive_rate",
        "confusion_subsets.public_phenotypes.repair_to_lsil_hsil.false_positive_rate",
        "confusion_subsets.public_phenotypes.metaplastic_to_lsil_hsil.false_positive_rate",
    ),
}


def _get(payload: dict[str, Any], dotted: str) -> float:
    value: Any = payload
    for key in dotted.split("."):
        if not isinstance(value, dict) or key not in value:
            return float("nan")
        value = value[key]
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _format(value: float, spread: float, count: int, lower_is_better: bool = False) -> str:
    if not math.isfinite(value):
        return "NE"
    marker = "↓" if lower_is_better else "↑"
    if count > 1 and math.isfinite(spread):
        return f"{100 * value:.2f}±{100 * spread:.2f}{marker}"
    return f"{100 * value:.2f}{marker}"


def _report_capacity(run_dir: Path) -> dict[str, float]:
    path = run_dir / "report_audit" / "release_gate.json"
    if not path.exists():
        return {}
    audit = json.loads(path.read_text(encoding="utf-8"))
    available = audit.get("available") or {}
    values = [float(available.get(label, 0)) for label in ("NILM", "LSIL", "HSIL", "SCC")]
    return {
        "report_capacity.minimum_class": min(values),
        "report_capacity.total": sum(values),
        "report_capacity.gate_passed": float(audit.get("gate_passed") is True),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate TBSV6 ablation runs")
    parser.add_argument("--registry", default="configs/ablations.yaml")
    parser.add_argument("--root", default="results/ablations/tbsv6_explainability")
    args = parser.parse_args()
    registry = load_yaml(args.registry)
    variants = {variant["id"]: variant for variant in registry["variants"]}
    root = Path(args.root)
    raw: dict[str, list[dict[str, float]]] = defaultdict(list)
    for metrics_path in sorted((root / "runs").glob("*/seed_*/metrics.json")):
        variant_id = metrics_path.parents[1].name
        if variant_id not in variants:
            continue
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        row = {name: _get(payload, name) for name in METRICS[variants[variant_id]["component"]]}
        row.update(_report_capacity(metrics_path.parent))
        raw[variant_id].append(row)

    summary: dict[str, Any] = {"variants": {}}
    csv_rows: list[dict[str, Any]] = []
    for variant_id, variant in variants.items():
        runs = raw.get(variant_id, [])
        metric_names = sorted({name for row in runs for name in row})
        aggregated: dict[str, Any] = {}
        for metric_name in metric_names:
            values = [row[metric_name] for row in runs if math.isfinite(row.get(metric_name, float("nan")))]
            aggregated[metric_name] = {
                "mean": mean(values) if values else float("nan"),
                "std": stdev(values) if len(values) > 1 else 0.0 if values else float("nan"),
                "n": len(values),
            }
        summary["variants"][variant_id] = {
            "component": variant["component"],
            "group": variant["group"],
            "label": variant["label"],
            "reference": variant["reference"],
            "runs": len(runs),
            "metrics": aggregated,
        }

    for variant_id, item in summary["variants"].items():
        reference = summary["variants"].get(item["reference"], {})
        reference_metrics = reference.get("metrics", {})
        for metric_name, stats in item["metrics"].items():
            reference_mean = reference_metrics.get(metric_name, {}).get("mean", float("nan"))
            stats["delta_from_reference"] = (
                stats["mean"] - reference_mean
                if math.isfinite(stats["mean"]) and math.isfinite(reference_mean)
                else float("nan")
            )
            csv_rows.append(
                {
                    "variant": variant_id,
                    "label": item["label"],
                    "component": item["component"],
                    "group": item["group"],
                    "metric": metric_name,
                    **stats,
                }
            )
    atomic_write_json(root / "summary.json", summary)
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("variant", "label", "component", "group", "metric", "mean", "std", "n", "delta_from_reference"),
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    lines = ["# TBSV6 ablation tables", "", "Values are mean±SD across completed seeds. NE denotes not estimable.", ""]
    table_specs = {
        "localization": (
            "Localization ablation",
            ("locator.recall", "locator.average_precision", "locator.positive_field_recall_at_6", "locator.matched_class_accuracy"),
        ),
        "segmentation": (
            "Segmentation ablation",
            ("segmenter.nucleus_dice", "segmenter.cell_dice", "segmenter.boundary_f1"),
        ),
        "four_layer": (
            "Four-layer pathology ablation",
            ("diagnosis.macro_f1", "diagnosis.macro_recall", "diagnosis.class_3_recall", "roi_semantics.macro_f1", "confounder.macro_auroc", "semantic_consistency.consistency_rate", "report_capacity.minimum_class"),
        ),
        "semantic_mechanism": (
            "Explainability mechanism ablation",
            ("diagnosis.macro_f1", "diagnosis.class_3_recall", "roi_semantics.macro_f1", "clinical_ranker.auroc", "confounder.macro_auroc", "semantic_consistency.consistency_rate", "confusion_subsets.public_phenotypes.inflammatory_to_positive.false_positive_rate"),
        ),
    }
    for group, (title, metrics) in table_specs.items():
        rows = [(variant_id, item) for variant_id, item in summary["variants"].items() if item["group"] == group]
        if not rows:
            continue
        lines.extend([f"## {title}", "", "| Variant | " + " | ".join(metrics) + " |", "|---|" + "---:|" * len(metrics)])
        for _, item in rows:
            cells = []
            for metric in metrics:
                stats = item["metrics"].get(metric, {"mean": float("nan"), "std": float("nan"), "n": 0})
                cells.append(
                    _format(
                        stats["mean"],
                        stats["std"],
                        stats["n"],
                        lower_is_better="false_positive_rate" in metric,
                    )
                )
            lines.append("| " + item["label"] + " | " + " | ".join(cells) + " |")
        lines.append("")
    (root / "paper_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"variants_with_results": len(raw), "root": str(root)}, indent=2))


if __name__ == "__main__":
    main()
