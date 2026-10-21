#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import repeat
from pathlib import Path

from tbsv6.config import load_yaml
from tbsv6.data.quality import apply_hard_gate, compute_quality_metrics
from tbsv6.data.schema import load_records, save_records
from tbsv6.io import atomic_write_json


CELL_LEVELS = {"cell_crop", "multifocus_cell", "phenotype_crop"}


def _screen_record(record, profiles):
    metrics = compute_quality_metrics(record.image_path)
    if record.dataset == "sipakmed" and record.annotation_level == "mask":
        profile_name = "segmentation_field"
    else:
        profile_name = "cell" if record.annotation_level in CELL_LEVELS else "field"
    return record, profile_name, apply_hard_gate(metrics, profiles[profile_name])


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply focus, stain, resolution, and bubble gates")
    parser.add_argument("--manifest", default="data/interim/manifests/all.jsonl")
    parser.add_argument("--config", default="configs/quality_gate.yaml")
    parser.add_argument("--output", default="data/processed/manifests/quality_screened.jsonl")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    config = load_yaml(args.config)
    profiles = config["hard_gate_profiles"]
    output = []
    reason_counts: Counter[str] = Counter()
    dataset_status: Counter[str] = Counter()
    diagnosis_status: Counter[str] = Counter()
    records = load_records(args.manifest)
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        screened = executor.map(
            _screen_record,
            records,
            repeat(profiles),
            chunksize=8,
        )
        for index, (record, profile_name, decision) in enumerate(screened, start=1):
            provenance = dict(record.provenance)
            provenance["quality_gate_profile"] = profile_name
            provenance["quality_gate_reasons"] = decision.reasons
            output.append(
                replace(
                    record,
                    quality_metrics=decision.metrics,
                    quality_eligible=decision.eligible,
                    provenance=provenance,
                )
            )
            status = "eligible" if decision.eligible else "rejected"
            dataset_status[f"{record.dataset}:{status}"] += 1
            diagnosis_status[f"{record.diagnosis or 'auxiliary'}:{status}"] += 1
            reason_counts.update(decision.reasons)
            if index % 250 == 0 or index == len(records):
                print(
                    f"quality_screened={index}/{len(records)} "
                    f"eligible={sum(item.quality_eligible is True for item in output)}",
                    flush=True,
                )
    save_records(args.output, output)
    summary = {
        "records": len(output),
        "eligible": sum(r.quality_eligible is True for r in output),
        "rejected": sum(r.quality_eligible is False for r in output),
        "reasons": dict(reason_counts.most_common()),
        "dataset_status": dict(sorted(dataset_status.items())),
        "diagnosis_status": dict(sorted(diagnosis_status.items())),
    }
    atomic_write_json(Path(args.output).with_suffix(".summary.json"), summary)
    print(summary)


if __name__ == "__main__":
    main()
