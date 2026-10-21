#!/usr/bin/env python3
"""Evaluate five DEC variants against the immutable two-reader fixed-ROI snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any, Iterable

from tbsv6.constants import CONFOUNDERS, DIAGNOSES, MORPHOLOGY_EVIDENCE


VARIANTS = (
    "without_dec",
    "support_only",
    "without_sufficiency",
    "without_contradiction",
    "full_dec",
)
SEEDS = (260830, 260831, 260832)
READERS = ("doctor1", "doctor2")
SHARED_EVIDENCE = (
    "hyperchromasia",
    "high_nc_ratio",
    "irregular_nuclear_membrane",
    "coarse_chromatin",
    "binucleation_multinucleation",
)
CONFOUNDER_MAP = {
    "inflammation": ("inflammation",),
    "repair": ("repair",),
    "metaplasia": ("metaplasia",),
    "mucus_debris": ("blood_mucus", "debris"),
    "out_of_focus": ("out_of_focus",),
    "cell_overlap": ("overlap",),
    "poor_stain": ("low_quality",),
    "non_epithelial": ("non_epithelial_dominant",),
}
HARD_CONFOUNDERS = (
    "mucus_debris",
    "out_of_focus",
    "cell_overlap",
    "poor_stain",
    "non_epithelial",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _load_reviews(root: Path, supplement: bool) -> dict[tuple[str, str], dict]:
    pattern = (
        "supplements/reviewers/*/cases/*.json"
        if supplement
        else "reviewers/*/cases/*.json"
    )
    rows = {}
    for path in root.glob(pattern):
        row = json.loads(path.read_text())
        rows[(str(row["report_id"]), str(row["reviewer"]))] = row
    return rows


def _classification_metrics(target: list[int], prediction: list[int]) -> dict[str, float]:
    accuracy = sum(a == b for a, b in zip(target, prediction, strict=True)) / len(target)
    f1_values = []
    for label in range(len(DIAGNOSES)):
        tp = sum(a == label and b == label for a, b in zip(target, prediction, strict=True))
        fp = sum(a != label and b == label for a, b in zip(target, prediction, strict=True))
        fn = sum(a == label and b != label for a, b in zip(target, prediction, strict=True))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1_values.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return {"accuracy": accuracy, "macro_f1": sum(f1_values) / len(f1_values)}


def _binary_counts(pairs: Iterable[tuple[bool, bool]]) -> dict[str, float | int | None]:
    tp = fp = tn = fn = 0
    for truth, prediction in pairs:
        if truth and prediction:
            tp += 1
        elif truth:
            fn += 1
        elif prediction:
            fp += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {
        "support": tp + fp + tn + fn,
        "positive_support": tp + fn,
        "negative_support": fp + tn,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": (tp + tn) / (tp + fp + tn + fn) if tp + fp + tn + fn else None,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fp / (fp + tn) if fp + tn else None,
    }


def _doctor_qualified(row: dict) -> bool:
    return row["evidence_sufficiency"] == "sufficient" and row["contradiction_level"] != "strong"


def _evaluate_run(
    predictions: list[dict],
    manifest_by_record: dict[str, dict],
    display_by_source_roi: dict[tuple[str, str], str],
    initial: dict[tuple[str, str], dict],
    supplement: dict[tuple[str, str], dict],
) -> dict[str, Any]:
    if len(predictions) != 200 or len({str(row["record_id"]) for row in predictions}) != 200:
        raise RuntimeError("A fixed-ROI prediction file must contain exactly 200 unique records")
    if set(str(row["record_id"]) for row in predictions) != set(manifest_by_record):
        raise RuntimeError("Prediction records differ from the reader-study manifest")
    targets, predicted = [], []
    compatibility_correct = []
    margins = []
    clinical = {reader: [] for reader in READERS}
    clinical["strict_two_reader"] = []
    doctor_compatibility: dict[str, list[tuple[bool, bool]]] = {reader: [] for reader in READERS}
    doctor_compatibility["strict_two_reader"] = []
    evidence_pairs: dict[str, list[tuple[bool, bool]]] = {reader: [] for reader in READERS}
    evidence_pairs["strict_two_reader"] = []
    hard_confounder_pairs: dict[str, list[tuple[bool, bool]]] = {reader: [] for reader in READERS}
    hard_confounder_pairs["strict_two_reader"] = []
    evidence_index = {name: index for index, name in enumerate(MORPHOLOGY_EVIDENCE)}
    confounder_index = {name: index for index, name in enumerate(CONFOUNDERS)}

    for row in predictions:
        record_id = str(row["record_id"])
        report = manifest_by_record[record_id]
        target = DIAGNOSES.index(str(report["label"]))
        if int(row["target"]) != target:
            raise RuntimeError(f"Target mismatch for {record_id}")
        probability = [float(value) for value in row["diagnosis_probability"]]
        prediction = max(range(len(probability)), key=probability.__getitem__)
        targets.append(target)
        predicted.append(prediction)
        compatibility = [float(value) for value in row["dec_compatibility"]]
        compatibility_correct.append(max(range(len(compatibility)), key=compatibility.__getitem__) == target)
        margins.append(compatibility[target] - max(value for index, value in enumerate(compatibility) if index != target))
        report_id = str(report["report_id"])
        qualified = {reader: _doctor_qualified(supplement[(report_id, reader)]) for reader in READERS}
        for reader in READERS:
            clinical[reader].append(prediction == target and qualified[reader])
        clinical["strict_two_reader"].append(
            prediction == target and all(qualified[reader] for reader in READERS)
        )
        model_compatible = compatibility[prediction] >= 0.5
        for reader in READERS:
            doctor_value = supplement[(report_id, reader)]["overall_compatibility"]
            if doctor_value in {"compatible", "incompatible"}:
                doctor_compatibility[reader].append((doctor_value == "compatible", model_compatible))
        values = [supplement[(report_id, reader)]["overall_compatibility"] for reader in READERS]
        if values[0] == values[1] and values[0] in {"compatible", "incompatible"}:
            doctor_compatibility["strict_two_reader"].append((values[0] == "compatible", model_compatible))

        metadata = row["roi_metadata"]
        if int(row["valid_roi_count"]) != 6 or len(metadata) != 6:
            raise RuntimeError(f"Expected six valid fixed ROIs for {record_id}")
        doctor_rois = {
            reader: {
                item["roi_id"]: item for item in supplement[(report_id, reader)]["roi_reviews"]
            }
            for reader in READERS
        }
        evidence_probability = row["evidence_probability"]
        confounder_probability = row["confounder_probability"]
        for roi_index, roi_meta in enumerate(metadata):
            source_roi_id = str(roi_meta["roi_id"])
            display_roi_id = display_by_source_roi[(record_id, source_roi_id)]
            for label in SHARED_EVIDENCE:
                model_positive = float(evidence_probability[roi_index][evidence_index[label]]) >= 0.5
                reader_values = {}
                for reader in READERS:
                    doctor = doctor_rois[reader][display_roi_id]
                    if doctor["evidence_assessability"] == "yes":
                        reader_values[reader] = label in set(doctor.get("evidence_present") or [])
                        evidence_pairs[reader].append((reader_values[reader], model_positive))
                if len(reader_values) == 2 and reader_values[READERS[0]] == reader_values[READERS[1]]:
                    evidence_pairs["strict_two_reader"].append(
                        (reader_values[READERS[0]], model_positive)
                    )
            for label in HARD_CONFOUNDERS:
                model_positive = max(
                    float(confounder_probability[roi_index][confounder_index[name]])
                    for name in CONFOUNDER_MAP[label]
                ) >= 0.5
                reader_values = {}
                for reader in READERS:
                    doctor = doctor_rois[reader][display_roi_id]
                    if doctor["confounder_assessability"] == "yes":
                        reader_values[reader] = label in set(doctor.get("confounders_present") or [])
                        hard_confounder_pairs[reader].append((reader_values[reader], model_positive))
                if len(reader_values) == 2 and reader_values[READERS[0]] == reader_values[READERS[1]]:
                    hard_confounder_pairs["strict_two_reader"].append(
                        (reader_values[READERS[0]], model_positive)
                    )

    result: dict[str, Any] = _classification_metrics(targets, predicted)
    result.update(
        {
            "internal_compatibility_accuracy": sum(compatibility_correct) / len(compatibility_correct),
            "mean_true_target_compatibility_margin": sum(margins) / len(margins),
            "evidence_qualified_accuracy": {
                key: sum(values) / len(values) for key, values in clinical.items()
            },
            "doctor_compatibility_agreement_at_fixed_0_5": {
                key: _binary_counts(values) for key, values in doctor_compatibility.items()
            },
            "shared_evidence_micro_at_fixed_0_5": {
                key: _binary_counts(values) for key, values in evidence_pairs.items()
            },
            "hard_confounder_micro_at_fixed_0_5": {
                key: _binary_counts(values) for key, values in hard_confounder_pairs.items()
            },
        }
    )
    return result


def _mean_sd(values: list[float | None]) -> dict[str, float | int | None]:
    valid = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return {
        "n_seeds": len(valid),
        "mean": statistics.mean(valid) if valid else None,
        "sd": statistics.stdev(valid) if len(valid) > 1 else 0.0 if valid else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviews-root", type=Path, required=True)
    parser.add_argument("--report-manifest", type=Path, required=True)
    parser.add_argument("--roi-linkage", type=Path, required=True)
    parser.add_argument("--predictions-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reports = json.loads(args.report_manifest.read_text())["reports"]
    manifest_by_record = {str(row["source_record_id"]): row for row in reports}
    if len(manifest_by_record) != 200:
        raise RuntimeError("Reader-study manifest must contain 200 unique source records")
    linkages = _read_jsonl(args.roi_linkage)
    display_by_source_roi = {
        (str(row["source_record_id"]), str(row["source_roi_id"])): str(row["display_roi_id"])
        for row in linkages
    }
    if len(display_by_source_roi) != 1200:
        raise RuntimeError("ROI linkage must contain 1,200 unique source ROI slots")
    initial = _load_reviews(args.reviews_root, supplement=False)
    supplement = _load_reviews(args.reviews_root, supplement=True)
    run_rows = []
    for variant in VARIANTS:
        for seed in SEEDS:
            path = args.predictions_root / variant / f"seed_{seed}" / "fixed6_predictions.jsonl"
            if not path.exists():
                raise FileNotFoundError(path)
            predictions = _read_jsonl(path)
            checkpoint_hashes = {str(row.get("checkpoint_sha256")) for row in predictions}
            if len(checkpoint_hashes) != 1 or "None" in checkpoint_hashes:
                raise RuntimeError(f"Predictions are not checkpoint-bound: {path}")
            run_rows.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "predictions": str(path.resolve()),
                    "predictions_sha256": _sha256(path),
                    "checkpoint_sha256": next(iter(checkpoint_hashes)),
                    "metrics": _evaluate_run(
                        predictions,
                        manifest_by_record,
                        display_by_source_roi,
                        initial,
                        supplement,
                    ),
                }
            )
    aggregate = {}
    for variant in VARIANTS:
        selected = [row["metrics"] for row in run_rows if row["variant"] == variant]
        aggregate[variant] = {
            "accuracy": _mean_sd([row["accuracy"] for row in selected]),
            "macro_f1": _mean_sd([row["macro_f1"] for row in selected]),
            "internal_compatibility_accuracy": _mean_sd(
                [row["internal_compatibility_accuracy"] for row in selected]
            ),
            "mean_true_target_compatibility_margin": _mean_sd(
                [row["mean_true_target_compatibility_margin"] for row in selected]
            ),
            "strict_evidence_qualified_accuracy": _mean_sd(
                [row["evidence_qualified_accuracy"]["strict_two_reader"] for row in selected]
            ),
            "strict_shared_evidence_micro_f1": _mean_sd(
                [row["shared_evidence_micro_at_fixed_0_5"]["strict_two_reader"]["f1"] for row in selected]
            ),
            "strict_hard_confounder_fpr": _mean_sd(
                [row["hard_confounder_micro_at_fixed_0_5"]["strict_two_reader"]["fpr"] for row in selected]
            ),
        }
    payload = {
        "status": "complete",
        "role": "fixed_displayed_roi_doctor_aligned_secondary_analysis",
        "thresholds": {"evidence": 0.5, "confounder": 0.5, "compatibility": 0.5},
        "important_limitations": [
            "The same six Full-system-displayed ROIs are used for every variant.",
            "This does not compare each variant's own Top-6 selection.",
            "The 200 reports were correctness/confidence/gate selected and are not an untouched test set.",
            "Reader disagreements remain separate; strict metrics exclude label-level disagreements.",
        ],
        "inputs": {
            "report_manifest_sha256": _sha256(args.report_manifest),
            "roi_linkage_sha256": _sha256(args.roi_linkage),
        },
        "runs": run_rows,
        "aggregate": aggregate,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "doctor_aligned_model_metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    lines = [
        "# Doctor-aligned fixed-ROI DEC comparison",
        "",
        "| Variant | Case F1 | Compat. Acc | Mean margin | Hard-conf FPR | Evidence-qualified Acc | Evidence micro-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in VARIANTS:
        values = aggregate[variant]
        def cell(key: str, percent: bool = True) -> str:
            mean, sd = values[key]["mean"], values[key]["sd"]
            if mean is None:
                return "NA"
            scale = 100 if percent else 1
            return f"{scale * mean:.2f} ± {scale * sd:.2f}" 
        lines.append(
            f"| {variant} | {cell('macro_f1')} | {cell('internal_compatibility_accuracy')} | "
            f"{cell('mean_true_target_compatibility_margin', False)} | {cell('strict_hard_confounder_fpr')} | "
            f"{cell('strict_evidence_qualified_accuracy')} | {cell('strict_shared_evidence_micro_f1')} |"
        )
    lines.extend(
        [
            "",
            "All values are three-seed mean ± SD. Hard-confounder FPR, Evidence-qualified Accuracy, and "
            "Evidence micro-F1 use the strict two-reader evaluable subset. The six ROIs are fixed to those "
            "shown in the original Full-system reports, so only the first three columns are independent of "
            "that display selection. These results must not be described as a variant-specific Top-6 reader study.",
            "",
        ]
    )
    (args.output_dir / "doctor_aligned_model_metrics.md").write_text("\n".join(lines))
    print(json.dumps({"status": "complete", "runs": len(run_rows)}, indent=2))


if __name__ == "__main__":
    main()
