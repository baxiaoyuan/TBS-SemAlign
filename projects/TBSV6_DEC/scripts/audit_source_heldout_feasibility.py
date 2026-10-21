#!/usr/bin/env python3
"""Read-only source/class feasibility audit for legacy or schema-v2 caches.

Legacy caches are accepted only to count independent groups. This script has no
training entry point and its output explicitly forbids model use.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import torch

from tbsv6.config import load_yaml
from tbsv6.constants import DIAGNOSES
from tbsv6.evaluation.source_heldout import (
    CachedRecord,
    build_fold_plan,
    file_sha256,
)
from tbsv6.io import atomic_write_json


def _load_descriptors(
    cache_dir: Path, splits: list[str]
) -> tuple[list[CachedRecord], list[dict[str, Any]]]:
    records = []
    caches = []
    for split in splits:
        path = cache_dir / f"{split}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Feasibility cache is missing: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        required = ("targets", "record_ids", "group_ids", "datasets")
        missing = [name for name in required if name not in payload]
        if missing:
            raise ValueError(f"Cache {path} lacks identity fields: {missing}")
        count = len(payload["targets"])
        if any(len(payload[name]) != count for name in required):
            raise ValueError(f"Cache identity fields are misaligned: {path}")
        for index in range(count):
            records.append(
                CachedRecord(
                    record_id=str(payload["record_ids"][index]),
                    group_id=str(payload["group_ids"][index]),
                    dataset=str(payload["datasets"][index]),
                    target=int(payload["targets"][index]),
                    cache_id=split,
                    cache_index=index,
                    original_split=split,
                )
            )
        caches.append(
            {
                "split": split,
                "path": str(path.resolve()),
                "sha256": file_sha256(path),
                "cache_schema_version": int(payload.get("cache_schema_version", 1)),
                "records": count,
            }
        )
    return records, caches


def _raw_group_audit(records: list[CachedRecord]) -> dict[str, Any]:
    groups: dict[str, list[CachedRecord]] = defaultdict(list)
    for row in records:
        groups[row.group_id].append(row)
    conflicts = 0
    cross_source = 0
    valid_counts: dict[str, Counter[int]] = defaultdict(Counter)
    for rows in groups.values():
        sources = {row.dataset for row in rows}
        targets = {row.target for row in rows}
        if len(sources) > 1:
            cross_source += 1
            continue
        if len(targets) > 1:
            conflicts += 1
            continue
        valid_counts[next(iter(sources))][next(iter(targets))] += 1
    return {
        "records": len(records),
        "groups": len(groups),
        "label_conflict_groups": conflicts,
        "cross_source_groups": cross_source,
        "valid_groups_by_source_class": {
            source: {
                name: int(counts.get(index, 0))
                for index, name in enumerate(DIAGNOSES)
            }
            for source, counts in sorted(valid_counts.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only LOSO feasibility audit; never permits training from v1"
    )
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--cache-splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--config", default="configs/source_heldout_fixed_roi.yaml")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cache_dir = Path(args.cache_dir).resolve()
    config_path = Path(args.config).resolve()
    config = load_yaml(config_path)
    records, caches = _load_descriptors(cache_dir, list(args.cache_splits))
    raw = _raw_group_audit(records)
    if raw["cross_source_groups"]:
        raise RuntimeError("Cross-source groups make LOSO feasibility undefined")
    plan = build_fold_plan(
        records,
        expected_sources=config["expected_sources"],
        class_names=config["class_names"],
        validation_fraction=float(config["validation_fraction"]),
        split_seed=int(config["split_seed"]),
        minimum_train_groups_per_class=int(
            config["minimum_support"]["train_groups_per_class"]
        ),
        minimum_validation_groups_per_class=int(
            config["minimum_support"]["validation_groups_per_class"]
        ),
        minimum_heldout_groups_per_class=int(
            config["minimum_support"]["heldout_groups_per_class"]
        ),
    )
    result = {
        "schema_version": 1,
        "role": "read_only_legacy_cache_source_heldout_feasibility",
        "training_permitted_from_this_audit": False,
        "legacy_v1_cache_must_not_be_used_for_training": True,
        "config_sha256": file_sha256(config_path),
        "input_caches": caches,
        "raw_audit": raw,
        "fold_feasibility": [
            {
                "heldout_source": fold["heldout_source"],
                "status": fold["status"],
                "na_reasons": fold["na_reasons"],
                "distributions": fold["distributions"],
            }
            for fold in plan["folds"]
        ],
        "eligible_sources": [
            fold["heldout_source"]
            for fold in plan["folds"]
            if fold["status"] == "eligible"
        ],
    }
    atomic_write_json(Path(args.output), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
