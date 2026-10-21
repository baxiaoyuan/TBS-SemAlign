from __future__ import annotations

import numpy as np

from tbsv6.evaluation.grouped import (
    aggregate_group_predictions,
    bootstrap_grouped_classification,
)


def test_group_aggregation_excludes_conflicting_labels() -> None:
    target = np.asarray([0, 0, 1, 2])
    probability = np.asarray(
        [
            [0.9, 0.1, 0.0, 0.0],
            [0.7, 0.3, 0.0, 0.0],
            [0.2, 0.8, 0.0, 0.0],
            [0.0, 0.0, 0.9, 0.1],
        ]
    )
    groups = np.asarray(["a", "a", "b", "b"])
    y, p, kept, audit = aggregate_group_predictions(
        target, probability, groups, conflict_policy="exclude"
    )
    assert y.tolist() == [0]
    assert kept.tolist() == ["a"]
    assert np.allclose(p[0], [0.8, 0.2, 0.0, 0.0])
    assert audit["excluded_conflict_groups"] == 1
    assert audit["conflicts"][0]["group_id"] == "b"


def test_group_aggregation_has_explicit_max_severity_sensitivity_rule() -> None:
    target = np.asarray([0, 1])
    probability = np.asarray([[0.8, 0.2], [0.3, 0.7]])
    y, _, _, audit = aggregate_group_predictions(
        target,
        probability,
        np.asarray(["same", "same"]),
        conflict_policy="max_severity",
    )
    assert y.tolist() == [1]
    assert audit["excluded_conflict_groups"] == 0


def test_group_bootstrap_returns_point_and_interval() -> None:
    target = np.asarray([0, 1, 2, 3])
    probability = np.eye(4)
    result = bootstrap_grouped_classification(
        target, probability, repetitions=20, seed=7
    )
    assert result["accuracy"]["point"] == 1.0
    assert result["accuracy"]["lower"] == 1.0
    assert result["accuracy"]["upper"] == 1.0
