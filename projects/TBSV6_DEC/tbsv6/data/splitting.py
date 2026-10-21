from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import replace
from typing import Iterable

from tbsv6.constants import DIAGNOSES
from tbsv6.data.schema import CytologyRecord


def _group_label(records: list[CytologyRecord]) -> str | None:
    labels = [r.diagnosis for r in records if r.diagnosis in DIAGNOSES]
    if not labels:
        return None
    return max(labels, key=DIAGNOSES.index)


def reserve_review_pool(
    records: Iterable[CytologyRecord],
    per_class: int,
    seed: int,
    buffer_multiplier: int = 1,
    minimum_model_groups_per_class: int = 24,
    max_reports_per_source_group: int = 1,
    minimum_localization_groups_per_class: int = 3,
    minimum_field_groups_per_class: int | dict[str, int] = 15,
) -> tuple[list[CytologyRecord], dict[str, int]]:
    """Reserve report-capable groups while retaining annotation-rich localization data."""
    grouped: dict[str, list[CytologyRecord]] = defaultdict(list)
    for record in records:
        grouped[record.group_id].append(record)

    rng = random.Random(seed)
    label_groups: dict[str, list[str]] = defaultdict(list)
    candidates: dict[str, dict[str, dict[str, int]]] = defaultdict(dict)
    for group_id, group_records in grouped.items():
        label = _group_label(group_records)
        if label is None:
            continue
        label_groups[label].append(group_id)
        eligible = [
            r
            for r in group_records
            if r.diagnosis == label
            and r.quality_eligible is True
            and PathLikeSpatialEligibility.has_source_coordinates(r)
        ]
        if eligible:
            direct_cells = sum(
                len(record.cells)
                for record in eligible
                if record.annotation_level in {"point", "box", "mask"}
            )
            candidates[label][group_id] = {
                "report_capacity": min(len(eligible), max_reports_per_source_group),
                "direct_cells": direct_cells,
                "field_only": int(
                    all(record.annotation_level == "field" for record in eligible)
                ),
            }

    review_groups: set[str] = set()
    counts: dict[str, int] = {}
    for label in DIAGNOSES:
        minimum_field_groups = int(
            minimum_field_groups_per_class.get(label, 0)
            if isinstance(minimum_field_groups_per_class, dict)
            else minimum_field_groups_per_class
        )
        all_groups = sorted(label_groups[label])
        candidate_stats = candidates[label]
        total_capacity = sum(
            item["report_capacity"] for item in candidate_stats.values()
        )
        if total_capacity < per_class:
            raise RuntimeError(
                f"{label} requires report capacity {per_class}; only {total_capacity} "
                "quality-eligible source fields remain after coordinate and group-cap gates"
            )
        if len(all_groups) < minimum_model_groups_per_class + 1:
            raise RuntimeError(
                f"{label} requires at least {minimum_model_groups_per_class} "
                f"model-development groups; only {len(all_groups)} groups are available"
            )

        randomized_tie_break = {group_id: rng.random() for group_id in candidate_stats}
        ordered = sorted(
            candidate_stats,
            key=lambda group_id: (
                candidate_stats[group_id]["direct_cells"] > 0,
                candidate_stats[group_id]["direct_cells"],
                randomized_tie_break[group_id],
                group_id,
            ),
        )
        direct_groups = {
            group_id
            for group_id, item in candidate_stats.items()
            if item["direct_cells"] > 0
        }
        field_groups = {
            group_id
            for group_id, item in candidate_stats.items()
            if item["field_only"] == 1
        }
        target_capacity = per_class * max(1, buffer_multiplier)
        chosen: list[str] = []
        chosen_capacity = 0
        remaining_model_groups = len(all_groups)
        remaining_localization_groups = len(direct_groups)
        remaining_field_groups = len(field_groups)
        for group_id in ordered:
            if chosen_capacity >= target_capacity:
                break
            is_localization_group = group_id in direct_groups
            is_field_group = group_id in field_groups
            if remaining_model_groups - 1 < minimum_model_groups_per_class:
                continue
            if (
                is_localization_group
                and remaining_localization_groups - 1
                < minimum_localization_groups_per_class
            ):
                continue
            if (
                is_field_group
                and remaining_field_groups - 1 < minimum_field_groups
            ):
                continue
            chosen.append(group_id)
            chosen_capacity += candidate_stats[group_id]["report_capacity"]
            remaining_model_groups -= 1
            remaining_localization_groups -= int(is_localization_group)
            remaining_field_groups -= int(is_field_group)

        if chosen_capacity < per_class:
            raise RuntimeError(
                f"{label} retains {minimum_model_groups_per_class} model groups and "
                f"{minimum_localization_groups_per_class} localization groups plus "
                f"{minimum_field_groups} field groups, leaving "
                f"report capacity {chosen_capacity}; required capacity is {per_class}"
            )
        review_groups.update(chosen)
        counts[label] = chosen_capacity

    output = [replace(r, split="review") if r.group_id in review_groups else r for r in records]
    return output, counts


class PathLikeSpatialEligibility:
    @staticmethod
    def has_source_coordinates(record: CytologyRecord) -> bool:
        if record.annotation_level == "field":
            return True
        if record.annotation_level in {"point", "box", "mask"} and record.cells:
            return True
        return bool(record.parent_image_id and record.cells)


def stratified_group_split(
    records: Iterable[CytologyRecord],
    train_fraction: float,
    val_fraction: float,
    seed: int,
    minimum_per_class_per_split: int = 1,
) -> list[CytologyRecord]:
    if train_fraction <= 0 or val_fraction <= 0 or train_fraction + val_fraction >= 1:
        raise ValueError("Split fractions must leave positive train, validation, and test partitions")
    records = list(records)
    grouped: dict[str, list[CytologyRecord]] = defaultdict(list)
    for record in records:
        grouped[record.group_id].append(record)

    rng = random.Random(seed)
    label_groups: dict[str | None, list[str]] = defaultdict(list)
    for group_id, group_records in grouped.items():
        if any(r.split == "review" for r in group_records):
            continue
        label_groups[_group_label(group_records)].append(group_id)

    assignment: dict[str, str] = {}
    for label, group_ids in label_groups.items():
        group_ids = sorted(group_ids)
        rng.shuffle(group_ids)
        n = len(group_ids)
        required = minimum_per_class_per_split if label in DIAGNOSES else 1
        if n < 3 * required:
            raise RuntimeError(
                f"Split requires {required} {label or 'auxiliary'} groups in each of train/val/test; "
                f"only {n} groups remain after review reservation"
            )
        n_val = max(required, int(round(n * val_fraction)))
        n_test = max(required, int(round(n * (1.0 - train_fraction - val_fraction))))
        n_train = n - n_val - n_test
        if n_train < required:
            shortfall = required - n_train
            reducible_val = max(0, n_val - required)
            reduction = min(shortfall, reducible_val)
            n_val -= reduction
            shortfall -= reduction
            n_test -= min(shortfall, max(0, n_test - required))
            n_train = n - n_val - n_test
        target_counts = {"train": n_train, "val": n_val, "test": n_test}
        localization_groups = [
            group_id
            for group_id in group_ids
            if any(
                record.diagnosis == label
                and record.annotation_level in {"point", "box", "mask"}
                and bool(record.cells)
                for record in grouped[group_id]
            )
        ]
        rng.shuffle(localization_groups)
        assigned_groups: set[str] = set()
        if label in DIAGNOSES and len(localization_groups) >= 3:
            for split_name, group_id in zip(
                ("train", "val", "test"), localization_groups[:3]
            ):
                assignment[group_id] = split_name
                assigned_groups.add(group_id)
                target_counts[split_name] -= 1
        field_groups = [
            group_id
            for group_id in group_ids
            if group_id not in assigned_groups
            and any(
                record.diagnosis == label and record.annotation_level == "field"
                for record in grouped[group_id]
            )
        ]
        rng.shuffle(field_groups)
        if label in DIAGNOSES and len(field_groups) >= 3:
            for split_name, group_id in zip(("train", "val", "test"), field_groups[:3]):
                assignment[group_id] = split_name
                assigned_groups.add(group_id)
                target_counts[split_name] -= 1
        remaining = [group_id for group_id in group_ids if group_id not in assigned_groups]
        offset = 0
        for split_name in ("train", "val", "test"):
            count = target_counts[split_name]
            for group_id in remaining[offset : offset + count]:
                assignment[group_id] = split_name
            offset += count

    output: list[CytologyRecord] = []
    for record in records:
        split = record.split if record.split == "review" else assignment[record.group_id]
        output.append(replace(record, split=split))
    assert_group_isolation(output)
    return output


def assert_group_isolation(records: Iterable[CytologyRecord]) -> None:
    group_splits: dict[str, set[str]] = defaultdict(set)
    for record in records:
        group_splits[record.group_id].add(record.split)
    leaked = {group: splits for group, splits in group_splits.items() if len(splits) > 1}
    if leaked:
        example = next(iter(leaked.items()))
        raise RuntimeError(f"Group leakage detected: {example}")
