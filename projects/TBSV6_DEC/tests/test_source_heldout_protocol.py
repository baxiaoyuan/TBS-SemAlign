from __future__ import annotations

from collections import Counter

import pytest

from tbsv6.evaluation.source_heldout import (
    CRITICAL_CODE_PATHS,
    ELIGIBLE_STATUS,
    NA_STATUS,
    CachedRecord,
    assert_fold_isolation,
    build_fold_plan,
    build_group_catalog,
)


CLASSES = ("NILM", "LSIL", "HSIL", "SCC")
SOURCES = ("apcdata", "cccid_v2", "lbc", "riva")


def test_critical_bundle_covers_import_wiring_and_roi_linkage() -> None:
    assert "tbsv6/models/__init__.py" in CRITICAL_CODE_PATHS
    assert "tbsv6/data/roi_linkage.py" in CRITICAL_CODE_PATHS


def _records(
    *,
    groups_per_source_class: int = 12,
    records_per_group: int = 2,
) -> list[CachedRecord]:
    rows = []
    cache_index = 0
    for source in SOURCES:
        for target, class_name in enumerate(CLASSES):
            for group_index in range(groups_per_source_class):
                group_id = f"{source}:{class_name}:g{group_index:02d}"
                for record_index in range(records_per_group):
                    rows.append(
                        CachedRecord(
                            record_id=f"{group_id}:r{record_index}",
                            group_id=group_id,
                            dataset=source,
                            target=target,
                            cache_id="all",
                            cache_index=cache_index,
                            original_split="all",
                        )
                    )
                    cache_index += 1
    return rows


def _plan(records: list[CachedRecord]) -> dict:
    return build_fold_plan(
        records,
        expected_sources=SOURCES,
        class_names=CLASSES,
        validation_fraction=0.2,
        split_seed=260901,
        minimum_train_groups_per_class=8,
        minimum_validation_groups_per_class=2,
        minimum_heldout_groups_per_class=8,
    )


def test_every_eligible_fold_is_full_group_and_full_source_held_out() -> None:
    records = _records()
    plan = _plan(records)
    by_record = {row.record_id: row for row in records}
    for fold in plan["folds"]:
        assert fold["status"] == ELIGIBLE_STATUS
        assert_fold_isolation(fold)
        source = fold["heldout_source"]
        train_ids = fold["assignment_record_ids"]["train"]
        validation_ids = fold["assignment_record_ids"]["validation"]
        heldout_ids = fold["assignment_record_ids"]["heldout"]
        assert source not in {by_record[value].dataset for value in train_ids}
        assert source not in {by_record[value].dataset for value in validation_ids}
        assert {by_record[value].dataset for value in heldout_ids} == {source}

        assignment_by_group = {}
        for split, group_ids in fold["assignment_group_ids"].items():
            for group_id in group_ids:
                assert group_id not in assignment_by_group
                assignment_by_group[group_id] = split
        records_by_group = Counter(row.group_id for row in records)
        assigned_records_by_group = Counter(
            by_record[record_id].group_id
            for values in fold["assignment_record_ids"].values()
            for record_id in values
        )
        assert assigned_records_by_group == records_by_group


def test_fold_assignment_is_deterministic_and_seed_sensitive() -> None:
    records = _records()
    first = _plan(records)
    second = _plan(list(reversed(records)))
    assert first == second
    changed = build_fold_plan(
        records,
        expected_sources=SOURCES,
        class_names=CLASSES,
        validation_fraction=0.2,
        split_seed=260902,
        minimum_train_groups_per_class=8,
        minimum_validation_groups_per_class=2,
        minimum_heldout_groups_per_class=8,
    )
    assert first != changed


def test_insufficient_source_by_class_is_na_instead_of_eligible() -> None:
    records = [
        row
        for row in _records()
        if not (row.dataset == "riva" and row.target == 3 and "g00" not in row.group_id)
    ]
    plan = _plan(records)
    fold = next(row for row in plan["folds"] if row["heldout_source"] == "riva")
    assert fold["status"] == NA_STATUS
    assert any(
        reason["split"] == "heldout"
        and reason["class_name"] == "SCC"
        and reason["observed_groups"] == 1
        for reason in fold["na_reasons"]
    )


def test_label_conflict_is_excluded_as_a_complete_group() -> None:
    records = _records()
    conflict = "cccid_v2:NILM:g00"
    replaced = []
    for row in records:
        if row.group_id == conflict and row.record_id.endswith(":r1"):
            row = CachedRecord(**{**row.to_dict(), "target": 1})
        replaced.append(row)
    plan = _plan(replaced)
    assert plan["excluded_label_conflict_group_count"] == 1
    assert plan["excluded_label_conflict_groups"][0]["group_id"] == conflict
    for fold in plan["folds"]:
        assert all(
            conflict not in group_ids
            for group_ids in fold["assignment_group_ids"].values()
        )


def test_cross_source_group_fails_closed() -> None:
    records = _records(groups_per_source_class=1, records_per_group=1)
    first = records[0]
    records.append(
        CachedRecord(
            record_id="foreign-record",
            group_id=first.group_id,
            dataset="riva",
            target=first.target,
            cache_id="all",
            cache_index=999,
            original_split="all",
        )
    )
    with pytest.raises(ValueError, match="spans multiple datasets"):
        build_group_catalog(records, class_count=4)


def test_duplicate_record_identity_fails_closed() -> None:
    records = _records(groups_per_source_class=1, records_per_group=1)
    records.append(records[0])
    with pytest.raises(ValueError, match="Duplicate record_id"):
        build_group_catalog(records, class_count=4)


def test_unregistered_source_fails_closed() -> None:
    records = _records()
    records.append(
        CachedRecord(
            record_id="unexpected:r0",
            group_id="unexpected:g0",
            dataset="unexpected",
            target=0,
            cache_id="all",
            cache_index=999999,
            original_split="all",
        )
    )
    with pytest.raises(ValueError, match="unregistered source IDs"):
        _plan(records)


def test_observed_complete_v1_support_profile_yields_two_candidate_folds() -> None:
    observed = {
        "apcdata": (28, 16, 3, 0),
        "cccid_v2": (345, 157, 140, 195),
        "lbc": (507, 20, 62, 15),
        "riva": (1, 57, 37, 2),
    }
    rows = []
    for source, counts in observed.items():
        for target, count in enumerate(counts):
            for index in range(count):
                group_id = f"{source}:class{target}:group{index}"
                rows.append(
                    CachedRecord(
                        record_id=f"{group_id}:record",
                        group_id=group_id,
                        dataset=source,
                        target=target,
                        cache_id="legacy_read_only",
                        cache_index=len(rows),
                        original_split="legacy_read_only",
                    )
                )
    plan = build_fold_plan(
        rows,
        expected_sources=SOURCES,
        class_names=CLASSES,
        validation_fraction=0.15,
        split_seed=260901,
        minimum_train_groups_per_class=8,
        minimum_validation_groups_per_class=2,
        minimum_heldout_groups_per_class=8,
    )
    status = {row["heldout_source"]: row["status"] for row in plan["folds"]}
    assert status == {
        "apcdata": NA_STATUS,
        "cccid_v2": ELIGIBLE_STATUS,
        "lbc": ELIGIBLE_STATUS,
        "riva": NA_STATUS,
    }
