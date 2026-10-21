#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from tbsv6.config import load_yaml
from tbsv6.data.schema import load_records, save_records
from tbsv6.data.splitting import reserve_review_pool, stratified_group_split
from tbsv6.io import atomic_write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Reserve 200 reports and create group-isolated splits")
    parser.add_argument("--manifest", default="data/processed/manifests/quality_screened.jsonl")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--output", default="data/processed/manifests/splits.jsonl")
    args = parser.parse_args()
    config = load_yaml(args.config)
    records = load_records(args.manifest)
    eligible = [record for record in records if record.quality_eligible is True]
    reserved, quota = reserve_review_pool(
        eligible,
        per_class=int(config["report_pool"]["per_class"]),
        seed=int(config["seed"]),
        buffer_multiplier=int(config["report_pool"]["candidate_buffer_multiplier"]),
        minimum_model_groups_per_class=3
        * int(config["data"]["minimum_per_class_per_split"]),
        max_reports_per_source_group=int(
            config["report_pool"]["max_reports_per_source_group"]
        ),
        minimum_localization_groups_per_class=int(
            config["report_pool"]["minimum_localization_groups_per_class"]
        ),
        minimum_field_groups_per_class=config["report_pool"][
            "minimum_field_groups_per_class"
        ],
    )
    split = stratified_group_split(
        reserved,
        train_fraction=float(config["data"]["train_fraction"]),
        val_fraction=float(config["data"]["val_fraction"]),
        seed=int(config["seed"]),
        minimum_per_class_per_split=int(config["data"]["minimum_per_class_per_split"]),
    )
    save_records(args.output, split)
    counts = Counter((record.split, record.diagnosis or "auxiliary") for record in split)
    summary = {
        "records": len(split),
        "review_quota": quota,
        "counts": {f"{key[0]}:{key[1]}": value for key, value in sorted(counts.items())},
        "groups": len({record.group_id for record in split}),
    }
    atomic_write_json(Path(args.output).with_suffix(".summary.json"), summary)
    print(summary)


if __name__ == "__main__":
    main()
