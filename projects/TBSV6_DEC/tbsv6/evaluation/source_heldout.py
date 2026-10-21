from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


PROTOCOL_ROLE = "fixed_roi_semantic_stage_source_held_out"
PROTOCOL_DISPLAY_NAME = "fixed-ROI semantic-stage source-held-out"
ELIGIBLE_STATUS = "eligible"
NA_STATUS = "NA_insufficient_source_by_class_support"

# This is deliberately a file bundle rather than a Git commit. The distributed
# training copy used for this project does not always retain .git, while every
# executable path that can change a result must still be frozen and auditable.
CRITICAL_CODE_PATHS = (
    "tbsv6/config.py",
    "tbsv6/constants.py",
    "tbsv6/io.py",
    "tbsv6/data/roi_linkage.py",
    "tbsv6/models/__init__.py",
    "tbsv6/models/mil_baselines.py",
    "tbsv6/training/runtime.py",
    "tbsv6/evaluation/grouped.py",
    "tbsv6/evaluation/metrics.py",
    "tbsv6/evaluation/calibration_diagnostics.py",
    "tbsv6/evaluation/source_heldout.py",
    "scripts/prepare_source_heldout.py",
    "scripts/audit_source_heldout_feasibility.py",
    "scripts/check_source_heldout_ready.py",
    "scripts/run_source_heldout.py",
    "scripts/run_source_heldout_suite.py",
    "scripts/summarize_source_heldout.py",
)


@dataclass(frozen=True)
class CachedRecord:
    """Identity-only view of one record in a frozen-feature cache."""

    record_id: str
    group_id: str
    dataset: str
    target: int
    cache_id: str
    cache_index: int
    original_split: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def canonical_json_digest(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def code_bundle(root: str | Path) -> dict[str, Any]:
    root_path = Path(root).resolve()
    files: list[dict[str, str]] = []
    for relative in CRITICAL_CODE_PATHS:
        path = root_path / relative
        if not path.is_file():
            raise FileNotFoundError(f"Critical source-held-out code is missing: {path}")
        files.append({"path": relative, "sha256": file_sha256(path)})
    return {
        "hash_type": "canonical_sha256_of_critical_file_sha256s",
        "files": files,
        "sha256": canonical_json_digest(files),
    }


def _stable_order_key(split_seed: int, group_id: str) -> tuple[str, str]:
    digest = hashlib.sha256(f"{int(split_seed)}\x1f{group_id}".encode("utf-8")).hexdigest()
    return digest, group_id


def _count_groups(
    group_ids: Iterable[str],
    catalog: dict[str, dict[str, Any]],
    class_names: Sequence[str],
) -> dict[str, Any]:
    by_source: dict[str, Counter[int]] = defaultdict(Counter)
    records_by_source: Counter[str] = Counter()
    total_records = 0
    selected = sorted(set(str(value) for value in group_ids))
    for group_id in selected:
        item = catalog[group_id]
        source = str(item["dataset"])
        target = int(item["target"])
        count = len(item["records"])
        by_source[source][target] += 1
        records_by_source[source] += count
        total_records += count
    per_source = {}
    for source in sorted(by_source):
        per_source[source] = {
            "groups": {
                str(name): int(by_source[source].get(index, 0))
                for index, name in enumerate(class_names)
            },
            "records": int(records_by_source[source]),
        }
    totals = Counter[int]()
    for counts in by_source.values():
        totals.update(counts)
    return {
        "groups_total": len(selected),
        "records_total": int(total_records),
        "groups_by_class": {
            str(name): int(totals.get(index, 0))
            for index, name in enumerate(class_names)
        },
        "by_source": per_source,
    }


def build_group_catalog(
    records: Sequence[CachedRecord],
    *,
    class_count: int,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Validate identities and return label-consistent, single-source groups.

    A source-held-out claim is undefined when one group spans source IDs, so
    that condition fails closed. Label-conflicting groups are excluded as a
    whole and reported rather than silently assigned a majority label.
    """

    if int(class_count) <= 1:
        raise ValueError("class_count must be at least two")
    if not records:
        raise ValueError("At least one cached record is required")

    record_ids: set[str] = set()
    grouped: dict[str, list[CachedRecord]] = defaultdict(list)
    for record in records:
        if not record.record_id or not record.group_id or not record.dataset:
            raise ValueError("record_id, group_id, and dataset must be non-empty")
        if record.record_id in record_ids:
            raise ValueError(f"Duplicate record_id across input caches: {record.record_id!r}")
        if not 0 <= int(record.target) < int(class_count):
            raise ValueError(
                f"Target {record.target} for {record.record_id!r} is outside "
                f"[0, {int(class_count) - 1}]"
            )
        record_ids.add(record.record_id)
        grouped[record.group_id].append(record)

    catalog: dict[str, dict[str, Any]] = {}
    conflicts: list[dict[str, Any]] = []
    for group_id in sorted(grouped):
        rows = grouped[group_id]
        sources = sorted({row.dataset for row in rows})
        if len(sources) != 1:
            raise ValueError(
                "A source-held-out group spans multiple datasets: "
                f"group={group_id!r}, datasets={sources}"
            )
        targets = Counter(int(row.target) for row in rows)
        if len(targets) != 1:
            conflicts.append(
                {
                    "group_id": group_id,
                    "dataset": sources[0],
                    "record_count": len(rows),
                    "target_counts": {
                        str(key): int(value) for key, value in sorted(targets.items())
                    },
                    "action": "excluded_as_complete_group",
                }
            )
            continue
        catalog[group_id] = {
            "group_id": group_id,
            "dataset": sources[0],
            "target": int(next(iter(targets))),
            "records": [row.to_dict() for row in rows],
            "original_splits": sorted({row.original_split for row in rows}),
        }
    if not catalog:
        raise ValueError("No label-consistent groups remain")
    return catalog, conflicts


def _validation_groups(
    catalog: dict[str, dict[str, Any]],
    development_group_ids: Sequence[str],
    *,
    fraction: float,
    split_seed: int,
) -> set[str]:
    if not 0.0 < float(fraction) < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5")
    strata: dict[tuple[str, int], list[str]] = defaultdict(list)
    for group_id in development_group_ids:
        item = catalog[str(group_id)]
        strata[(str(item["dataset"]), int(item["target"]))].append(str(group_id))
    selected: set[str] = set()
    for group_ids in strata.values():
        ordered = sorted(
            group_ids,
            key=lambda value: _stable_order_key(split_seed, value),
        )
        # A singleton stratum remains in training. For larger strata, preserve
        # at least one training group and select at least one validation group.
        if len(ordered) < 2:
            continue
        count = int(math.floor(len(ordered) * float(fraction) + 0.5))
        count = min(len(ordered) - 1, max(1, count))
        selected.update(ordered[:count])
    return selected


def _minimum_failures(
    split_name: str,
    counts: dict[str, Any],
    minimum: int,
    class_names: Sequence[str],
) -> list[dict[str, Any]]:
    failures = []
    for name in class_names:
        observed = int(counts["groups_by_class"].get(str(name), 0))
        if observed < int(minimum):
            failures.append(
                {
                    "split": split_name,
                    "class_name": str(name),
                    "observed_groups": observed,
                    "minimum_groups": int(minimum),
                }
            )
    return failures


def build_fold_plan(
    records: Sequence[CachedRecord],
    *,
    expected_sources: Sequence[str],
    class_names: Sequence[str],
    validation_fraction: float,
    split_seed: int,
    minimum_train_groups_per_class: int,
    minimum_validation_groups_per_class: int,
    minimum_heldout_groups_per_class: int,
) -> dict[str, Any]:
    """Build deterministic full-group folds without consulting model output."""

    names = tuple(str(value) for value in class_names)
    if len(names) != len(set(names)) or len(names) < 2:
        raise ValueError("class_names must contain at least two unique names")
    sources = tuple(str(value) for value in expected_sources)
    if not sources or len(sources) != len(set(sources)):
        raise ValueError("expected_sources must be non-empty and unique")
    for minimum in (
        minimum_train_groups_per_class,
        minimum_validation_groups_per_class,
        minimum_heldout_groups_per_class,
    ):
        if int(minimum) < 1:
            raise ValueError("All minimum group counts must be positive")

    raw_discovered_sources = sorted({str(record.dataset) for record in records})
    unexpected_sources = sorted(set(raw_discovered_sources) - set(sources))
    if unexpected_sources:
        raise ValueError(
            "Cache contains unregistered source IDs: " + ", ".join(unexpected_sources)
        )
    catalog, conflicts = build_group_catalog(records, class_count=len(names))
    discovered_sources = sorted({str(item["dataset"]) for item in catalog.values()})

    folds = []
    all_groups = set(catalog)
    for heldout_source in sources:
        heldout_groups = {
            group_id
            for group_id, item in catalog.items()
            if str(item["dataset"]) == heldout_source
        }
        development_groups = sorted(all_groups - heldout_groups)
        validation_groups = _validation_groups(
            catalog,
            development_groups,
            fraction=float(validation_fraction),
            split_seed=int(split_seed),
        )
        train_groups = set(development_groups) - validation_groups

        overlap = {
            "train_validation": sorted(train_groups & validation_groups),
            "train_heldout": sorted(train_groups & heldout_groups),
            "validation_heldout": sorted(validation_groups & heldout_groups),
        }
        if any(overlap.values()):
            raise AssertionError(f"Internal group-isolation failure: {overlap}")
        development_sources = {
            str(catalog[group_id]["dataset"])
            for group_id in train_groups | validation_groups
        }
        if heldout_source in development_sources:
            raise AssertionError(f"Held-out source leaked into development: {heldout_source}")

        assignment_groups = {
            "train": sorted(train_groups),
            "validation": sorted(validation_groups),
            "heldout": sorted(heldout_groups),
        }
        assignment_records = {
            split: sorted(
                str(record["record_id"])
                for group_id in group_ids
                for record in catalog[group_id]["records"]
            )
            for split, group_ids in assignment_groups.items()
        }
        distributions = {
            split: _count_groups(group_ids, catalog, names)
            for split, group_ids in assignment_groups.items()
        }
        failures = []
        failures.extend(
            _minimum_failures(
                "train", distributions["train"], minimum_train_groups_per_class, names
            )
        )
        failures.extend(
            _minimum_failures(
                "validation",
                distributions["validation"],
                minimum_validation_groups_per_class,
                names,
            )
        )
        failures.extend(
            _minimum_failures(
                "heldout",
                distributions["heldout"],
                minimum_heldout_groups_per_class,
                names,
            )
        )
        status = ELIGIBLE_STATUS if not failures else NA_STATUS
        fold_identity = {
            "heldout_source": heldout_source,
            "split_seed": int(split_seed),
            "assignment_group_ids": assignment_groups,
            "assignment_record_ids": assignment_records,
        }
        folds.append(
            {
                "heldout_source": heldout_source,
                "status": status,
                "na_reasons": failures,
                "assignment_group_ids": assignment_groups,
                "assignment_record_ids": assignment_records,
                "distributions": distributions,
                "group_overlap": {key: len(value) for key, value in overlap.items()},
                "heldout_source_in_train_or_validation": False,
                "fold_assignment_sha256": canonical_json_digest(fold_identity),
            }
        )

    return {
        "protocol_role": PROTOCOL_ROLE,
        "protocol_display_name": PROTOCOL_DISPLAY_NAME,
        "claim_boundary": (
            "This is a frozen-ROI, fixed-feature semantic-stage source-held-out "
            "diagnosis experiment; it is not end-to-end external validation."
        ),
        "split_rule": "deterministic_hash_within_development_source_by_class",
        "split_seed": int(split_seed),
        "validation_fraction": float(validation_fraction),
        "class_names": list(names),
        "expected_sources": list(sources),
        "raw_discovered_sources": raw_discovered_sources,
        "discovered_sources": discovered_sources,
        "excluded_label_conflict_groups": conflicts,
        "excluded_label_conflict_group_count": len(conflicts),
        "valid_group_count": len(catalog),
        "valid_record_count": sum(len(item["records"]) for item in catalog.values()),
        "minimum_support": {
            "train_groups_per_class": int(minimum_train_groups_per_class),
            "validation_groups_per_class": int(minimum_validation_groups_per_class),
            "heldout_groups_per_class": int(minimum_heldout_groups_per_class),
        },
        "folds": folds,
    }


def assert_fold_isolation(fold: dict[str, Any]) -> None:
    assignments = fold["assignment_group_ids"]
    train = set(assignments["train"])
    validation = set(assignments["validation"])
    heldout = set(assignments["heldout"])
    if train & validation or train & heldout or validation & heldout:
        raise ValueError("Fold contains group overlap")
    if bool(fold.get("heldout_source_in_train_or_validation", True)):
        raise ValueError("Fold audit says held-out source entered development")
