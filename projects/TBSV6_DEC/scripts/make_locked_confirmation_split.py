#!/usr/bin/env python3
"""Create a deterministic source/class-stratified confirmation split.

Only clean groups from the original training split are eligible for the new
confirmation set. The original validation split remains validation, the old
test split is marked historical_test, and review records remain review.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
from typing import Any

from tbsv6.constants import DIAGNOSIS_TO_INDEX
from tbsv6.io import atomic_write_json, atomic_write_jsonl, file_digest, read_jsonl


def _rank(seed: int, group_id: str) -> str:
    return hashlib.sha256(f"{seed}\x1f{group_id}".encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--roi-input", required=True)
    parser.add_argument("--roi-output", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=260854)
    args = parser.parse_args()
    if not 0.0 < float(args.fraction) < 1.0:
        raise ValueError("fraction must be within (0, 1)")

    rows = list(read_jsonl(args.input))
    source_roi_rows = list(read_jsonl(args.roi_input))
    roi_group_ids = {
        str(row["group_id"])
        for row in source_roi_rows
        if str(row.get("diagnosis")) in DIAGNOSIS_TO_INDEX
    }
    grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        grouped[str(row["group_id"])].append(row)

    strata: dict[tuple[str, int], list[str]] = collections.defaultdict(list)
    conflicts: list[str] = []
    unlabeled: list[str] = []
    missing_roi: list[str] = []
    for group_id, group_rows in sorted(grouped.items()):
        if {str(row["split"]) for row in group_rows} != {"train"}:
            continue
        if group_id not in roi_group_ids:
            missing_roi.append(group_id)
            continue
        diagnoses = {str(row.get("diagnosis")) for row in group_rows}
        if not diagnoses or not diagnoses.issubset(DIAGNOSIS_TO_INDEX):
            unlabeled.append(group_id)
            continue
        labels = {int(DIAGNOSIS_TO_INDEX[value]) for value in diagnoses}
        datasets = {str(row["dataset"]) for row in group_rows}
        if len(labels) != 1 or len(datasets) != 1:
            conflicts.append(group_id)
            continue
        strata[(next(iter(datasets)), next(iter(labels)))].append(group_id)

    confirmation_groups: set[str] = set()
    stratum_audit: dict[str, dict[str, int]] = {}
    for (dataset, label), group_ids in sorted(strata.items()):
        ranked = sorted(group_ids, key=lambda group_id: (_rank(args.seed, group_id), group_id))
        count = max(1, int(round(len(ranked) * float(args.fraction))))
        selected = ranked[:count]
        confirmation_groups.update(selected)
        stratum_audit[f"{dataset}|{label}"] = {
            "eligible_groups": len(ranked),
            "confirmation_groups": len(selected),
        }

    output_rows = []
    split_by_record_id: dict[str, str] = {}
    record_counts: collections.Counter[str] = collections.Counter()
    group_counts: dict[str, set[str]] = collections.defaultdict(set)
    for row in rows:
        item = dict(row)
        original_split = str(item["split"])
        group_id = str(item["group_id"])
        if original_split == "train" and group_id in confirmation_groups:
            item["split"] = "test"
        elif original_split == "test":
            item["split"] = "historical_test"
        output_rows.append(item)
        split_by_record_id[str(item["record_id"])] = str(item["split"])
        record_counts[str(item["split"])] += 1
        group_counts[str(item["split"])].add(group_id)

    atomic_write_jsonl(args.output, output_rows)
    roi_rows = []
    roi_record_counts: collections.Counter[str] = collections.Counter()
    for row in source_roi_rows:
        item = dict(row)
        record_id = str(item["record_id"])
        if record_id not in split_by_record_id:
            raise ValueError(f"ROI record is absent from split manifest: {record_id}")
        item["split"] = split_by_record_id[record_id]
        roi_rows.append(item)
        roi_record_counts[str(item["split"])] += 1
    atomic_write_jsonl(args.roi_output, roi_rows)
    audit = {
        "protocol": {
            "source_split": str(Path(args.input).resolve()),
            "seed": int(args.seed),
            "fraction": float(args.fraction),
            "eligibility": "clean groups in original train split only",
            "stratification": "dataset x diagnosis_index",
            "old_validation_role": "validation_for_early_stopping_and_dec_selection",
            "old_test_role": "historical_test_excluded_from_training_and_confirmation",
            "review_role": "unchanged_and_unused",
        },
        "strata": stratum_audit,
        "conflicting_train_groups_not_selected": conflicts,
        "unlabeled_train_groups_not_selected": unlabeled,
        "diagnostic_train_groups_without_roi_not_selected": missing_roi,
        "record_counts": dict(sorted(record_counts.items())),
        "roi_counts": dict(sorted(roi_record_counts.items())),
        "group_counts": {key: len(value) for key, value in sorted(group_counts.items())},
        "confirmation_group_ids_sha256": hashlib.sha256(
            "\n".join(sorted(confirmation_groups)).encode()
        ).hexdigest(),
        "output_sha256": file_digest(args.output),
        "roi_output_sha256": file_digest(args.roi_output),
    }
    atomic_write_json(args.audit, audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
