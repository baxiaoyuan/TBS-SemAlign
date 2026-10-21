#!/usr/bin/env python3
"""Apply a locked source-aware class-bias calibrator to grouped predictions."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

import numpy as np

from tbsv6.io import atomic_write_jsonl, read_jsonl


AVERAGED_FIELDS = (
    "dec_compatibility",
    "dec_support",
    "dec_sufficiency",
    "dec_contradiction",
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max()
    values = np.exp(shifted)
    return values / values.sum()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--calibrator", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    calibration = json.loads(Path(args.calibrator).read_text(encoding="utf-8"))
    domains = [str(value) for value in calibration["domains"]]
    domain_to_index = {name: index for index, name in enumerate(domains)}
    biases = np.asarray(calibration["class_biases"], dtype=np.float64)
    metadata = {str(row["record_id"]): row for row in read_jsonl(args.split_manifest)}
    grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in read_jsonl(args.predictions):
        grouped[str(row["group_id"])].append(row)

    output_rows = []
    for group_id, rows in sorted(grouped.items()):
        labels = {int(row["target"]) for row in rows}
        if len(labels) != 1:
            continue
        source_names = {
            str(metadata[str(row["record_id"])]["dataset"])
            for row in rows
        }
        if len(source_names) != 1:
            raise ValueError(f"Group {group_id} spans multiple data sources: {source_names}")
        source = next(iter(source_names))
        if source not in domain_to_index:
            raise ValueError(f"Calibrator has no locked bias for source {source}")
        base_probability = np.mean(
            [np.asarray(row["diagnosis_probability"], dtype=np.float64) for row in rows],
            axis=0,
        )
        calibrated = _softmax(
            np.log(np.clip(base_probability, 1e-12, 1.0))
            + biases[domain_to_index[source]]
        )
        output_row: dict[str, Any] = {
            "record_id": f"group:{group_id}",
            "group_id": group_id,
            "target": next(iter(labels)),
            "dataset": source,
            "diagnosis_probability": calibrated.tolist(),
            "calibrator": str(Path(args.calibrator).resolve()),
        }
        for field in AVERAGED_FIELDS:
            output_row[field] = np.mean(
                [np.asarray(row[field], dtype=np.float64) for row in rows], axis=0
            ).tolist()
        output_rows.append(output_row)
    atomic_write_jsonl(args.output, output_rows)
    print(
        json.dumps(
            {
                "status": "complete",
                "groups": len(output_rows),
                "output": str(Path(args.output).resolve()),
                "calibrator": str(Path(args.calibrator).resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
