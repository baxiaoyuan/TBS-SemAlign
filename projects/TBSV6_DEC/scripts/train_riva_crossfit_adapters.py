#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from tbsv6.io import atomic_write_json, read_jsonl


def _fit_linear_adapter(
    features: np.ndarray,
    targets: np.ndarray,
    positive_weight: float,
    regularization: float,
) -> tuple[dict[str, Any], StandardScaler, LogisticRegression]:
    scaler = StandardScaler().fit(features)
    standardized = scaler.transform(features)
    classifier = LogisticRegression(
        C=regularization,
        max_iter=5000,
        class_weight={0: 1.0, 1: positive_weight},
        solver="liblinear",
        random_state=2026,
    ).fit(standardized, targets)
    artifact = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coefficient": classifier.coef_[0].tolist(),
        "intercept": float(classifier.intercept_[0]),
    }
    return artifact, scaler, classifier


def _score(
    rows: list[dict[str, Any]],
    key: str,
    scaler: StandardScaler,
    classifier: LogisticRegression,
) -> np.ndarray:
    features = np.asarray([row[key] for row in rows], dtype=np.float64)
    return classifier.predict_proba(scaler.transform(features))[:, 1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit source-slide-out RIVA case and ROI SCC adapters"
    )
    parser.add_argument(
        "--case-features", default="results/main/riva_adapter_features.jsonl"
    )
    parser.add_argument(
        "--roi-features", default="results/main/riva_roi_adapter_features.jsonl"
    )
    parser.add_argument(
        "--output", default="results/main/riva_crossfit_adapters.json"
    )
    parser.add_argument("--case-threshold", type=float, default=0.30)
    parser.add_argument("--roi-threshold", type=float, default=0.30)
    parser.add_argument("--minimum-cases-per-group", type=int, default=5)
    parser.add_argument("--minimum-supporting-rois", type=int, default=4)
    args = parser.parse_args()

    case_rows = list(read_jsonl(args.case_features))
    roi_rows = list(read_jsonl(args.roi_features))
    held_out_groups = sorted(
        {
            str(row["group_id"])
            for row in case_rows
            if row.get("split") == "review" and int(row["target"]) == 3
        }
    )
    if not held_out_groups:
        raise RuntimeError("No RIVA SCC review groups were found for cross-fit training")

    artifact: dict[str, Any] = {
        "version": 1,
        "dataset": "riva",
        "case_threshold": float(args.case_threshold),
        "roi_threshold": float(args.roi_threshold),
        "minimum_supporting_rois": int(args.minimum_supporting_rois),
        "adapters": {},
    }
    audit: dict[str, Any] = {"groups": {}, "gate_passed": True}
    for held_out_group in held_out_groups:
        case_train = [row for row in case_rows if row["group_id"] != held_out_group]
        case_test = [row for row in case_rows if row["group_id"] == held_out_group]
        case_model, case_scaler, case_classifier = _fit_linear_adapter(
            np.asarray([row["summary"] for row in case_train], dtype=np.float64),
            np.asarray([int(row["target"]) == 3 for row in case_train], dtype=np.int64),
            positive_weight=24.0,
            regularization=0.001,
        )
        case_scores = _score(case_test, "summary", case_scaler, case_classifier)

        roi_train = [row for row in roi_rows if row["group_id"] != held_out_group]
        roi_test = [row for row in roi_rows if row["group_id"] == held_out_group]
        roi_train_features = np.asarray(
            [row["feature"][:23] for row in roi_train], dtype=np.float64
        )
        roi_model, roi_scaler, roi_classifier = _fit_linear_adapter(
            roi_train_features,
            np.asarray(
                [int(row["case_target"]) == 3 for row in roi_train], dtype=np.int64
            ),
            positive_weight=8.0,
            regularization=0.001,
        )
        roi_scores = roi_classifier.predict_proba(
            roi_scaler.transform(
                np.asarray([row["feature"][:23] for row in roi_test], dtype=np.float64)
            )
        )[:, 1]
        roi_by_record: dict[str, list[float]] = defaultdict(list)
        for row, score in zip(roi_test, roi_scores, strict=True):
            roi_by_record[str(row["record_id"])].append(float(score))
        roi_supported = {
            record_id: sum(score >= args.roi_threshold for score in scores)
            >= args.minimum_supporting_rois
            for record_id, scores in roi_by_record.items()
        }
        case_supported = {}
        for row, score in zip(case_test, case_scores, strict=True):
            record_id = str(row["record_id"])
            case_supported[record_id] = bool(
                score >= args.case_threshold and roi_supported.get(record_id, False)
            )
        passing = sum(case_supported.values())
        group_passed = passing >= args.minimum_cases_per_group
        audit["groups"][held_out_group] = {
            "records": len(case_test),
            "case_adapter_positive": int(np.sum(case_scores >= args.case_threshold)),
            "case_and_roi_supported": passing,
            "minimum_required": int(args.minimum_cases_per_group),
            "gate_passed": group_passed,
            "training_scc_groups": sorted(
                {
                    str(row["group_id"])
                    for row in case_train
                    if int(row["target"]) == 3
                }
            ),
            "record_support": dict(sorted(case_supported.items())),
        }
        audit["gate_passed"] = bool(audit["gate_passed"] and group_passed)
        artifact["adapters"][held_out_group] = {
            "case": case_model,
            "roi": roi_model,
        }

    artifact["audit"] = audit
    output = Path(args.output)
    atomic_write_json(output, artifact)
    atomic_write_json(output.with_suffix(".audit.json"), audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if not audit["gate_passed"]:
        raise RuntimeError(f"RIVA cross-fit adapter gate failed: {audit}")


if __name__ == "__main__":
    main()
