#!/usr/bin/env python3
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from tbsv6.config import load_yaml
from tbsv6.constants import DIAGNOSES
from tbsv6.data.schema import load_records
from tbsv6.io import atomic_write_json


def main() -> None:
    config = load_yaml("configs/train.yaml")
    records = load_records(config["data"]["split_manifest"])
    quota = {label: int(config["report_pool"]["class_quota"][label]) for label in DIAGNOSES}
    cap = int(config["report_pool"]["max_reports_per_source_group"])
    classes = {}
    gate_passed = True
    for label in DIAGNOSES:
        fields = [
            record
            for record in records
            if record.split == "review"
            and record.diagnosis == label
            and record.quality_eligible is True
            and record.provenance.get("report_pool_eligible", True)
        ]
        group_counts = Counter(record.group_id for record in fields)
        capacity = sum(min(count, cap) for count in group_counts.values())
        classes[label] = {
            "source_fields": len(fields),
            "source_groups": len(group_counts),
            "capacity_with_group_cap": capacity,
            "quota": quota[label],
            "datasets": dict(sorted(Counter(record.dataset for record in fields).items())),
        }
        gate_passed &= capacity >= quota[label]
    result = {
        "gate_passed": gate_passed,
        "report_unit": "unique source field",
        "maximum_reports_per_source_group": cap,
        "classes": classes,
    }
    output = Path("data/processed/manifests/report_capacity.json")
    atomic_write_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not gate_passed:
        raise RuntimeError(f"The strict 4x50 report source capacity gate failed: {result}")


if __name__ == "__main__":
    main()

