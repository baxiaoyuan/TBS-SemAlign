#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from evaluate_dec import _arrays, evaluate
from tbsv6.evaluation.grouped import aggregate_group_predictions
from tbsv6.evaluation.metrics import classification_metrics
from tbsv6.io import atomic_write_json, atomic_write_jsonl, read_jsonl


AVERAGED_FIELDS = (
    "diagnosis_probability",
    "binary_probability",
    "dec_compatibility",
    "dec_support",
    "dec_sufficiency",
    "dec_contradiction",
)


def _load_aligned(paths: list[str]) -> list[dict[str, dict[str, Any]]]:
    members = []
    for path in paths:
        rows = list(read_jsonl(path))
        mapping = {str(row["record_id"]): row for row in rows}
        if len(mapping) != len(rows):
            raise ValueError(f"Duplicate record_id in {path}")
        members.append(mapping)
    reference = set(members[0])
    for path, member in zip(paths[1:], members[1:]):
        if set(member) != reference:
            raise ValueError(f"Record IDs are not aligned: {path}")
    return members


def _ensemble_rows(
    members: list[dict[str, dict[str, Any]]], member_indices: tuple[int, ...]
) -> list[dict[str, Any]]:
    rows = []
    for record_id in sorted(members[0]):
        selected = [members[index][record_id] for index in member_indices]
        reference = selected[0]
        if any(
            int(row["target"]) != int(reference["target"])
            or str(row["group_id"]) != str(reference["group_id"])
            for row in selected[1:]
        ):
            raise ValueError(f"Target/group mismatch for {record_id}")
        row = {
            "record_id": record_id,
            "group_id": str(reference["group_id"]),
            "target": int(reference["target"]),
            "ensemble_members": list(member_indices),
        }
        for field in AVERAGED_FIELDS:
            row[field] = np.mean(
                [np.asarray(item[field], dtype=np.float64) for item in selected], axis=0
            ).tolist()
        rows.append(row)
    return rows


def _validation_score(rows: list[dict[str, Any]]) -> dict[str, float]:
    arrays = _arrays(rows)
    target, probability, _, _ = aggregate_group_predictions(
        arrays["target"], arrays["probability"], arrays["group_id"]
    )
    return classification_metrics(target, probability)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validation-selected equal-weight DEC ensemble")
    parser.add_argument("--validation", nargs="+", required=True)
    parser.add_argument("--test", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=260826)
    parser.add_argument(
        "--fixed-all-members",
        action="store_true",
        help="Use every supplied member without validation subset selection.",
    )
    args = parser.parse_args()
    if len(args.validation) != len(args.test):
        raise ValueError("Validation and test member counts must match")

    validation_members = _load_aligned(args.validation)
    test_members = _load_aligned(args.test)
    candidates = []
    if args.fixed_all_members:
        indices = tuple(range(len(validation_members)))
        selected = {
            "members": list(indices),
            **_validation_score(_ensemble_rows(validation_members, indices)),
        }
        candidates.append(selected)
    else:
        for count in range(1, len(validation_members) + 1):
            for indices in itertools.combinations(range(len(validation_members)), count):
                metrics = _validation_score(_ensemble_rows(validation_members, indices))
                candidates.append({"members": list(indices), **metrics})
        selected = max(
            candidates,
            key=lambda row: (
                row["macro_f1"],
                row["balanced_accuracy"],
                row["accuracy"],
                len(row["members"]),
            ),
        )
    selected_indices = tuple(int(value) for value in selected["members"])

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    validation_path = output / "val_ensemble_predictions.jsonl"
    test_path = output / "test_ensemble_predictions.jsonl"
    atomic_write_jsonl(
        validation_path, _ensemble_rows(validation_members, selected_indices)
    )
    atomic_write_jsonl(test_path, _ensemble_rows(test_members, selected_indices))
    result = evaluate(
        validation_path,
        test_path,
        output / "metrics.json",
        aggregation="mean_probability",
        conflict_policy="exclude",
        bootstrap_repetitions=args.bootstrap_repetitions,
        seed=args.seed,
    )
    selection = {
        "member_validation_paths": args.validation,
        "member_test_paths": args.test,
        "candidate_validation_metrics": candidates,
        "selected_members": list(selected_indices),
        "selected_validation_metrics": selected,
        "selection_protocol": (
            "fixed_all_members" if args.fixed_all_members else "validation_selected_subset"
        ),
        "paper_target_gate": result["paper_target_gate"],
    }
    atomic_write_json(output / "ensemble_selection.json", selection)
    print(json.dumps(selection, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
