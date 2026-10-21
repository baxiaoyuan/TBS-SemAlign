import numpy as np

from tbsv6.evaluation.grouped import aggregate_group_predictions_positive_mil


def test_single_record_is_unchanged_and_multi_record_uses_positive_evidence() -> None:
    target, probability, group_ids, audit = aggregate_group_predictions_positive_mil(
        targets=[3, 1, 1],
        probabilities=[
            [0.10, 0.05, 0.15, 0.70],
            [0.99, 0.005, 0.003, 0.002],
            [0.05, 0.85, 0.08, 0.02],
        ],
        positive_probabilities=[0.90, 0.01, 0.95],
        group_ids=["single", "multi", "multi"],
    )
    assert group_ids.tolist() == ["multi", "single"]
    assert target.tolist() == [1, 3]
    assert int(probability[0].argmax()) == 1
    assert np.allclose(probability[1], [0.10, 0.05, 0.15, 0.70])
    assert audit["aggregation_method"] == "single_record_identity_positive_mil"


def test_positive_mil_excludes_conflicting_groups() -> None:
    target, probability, group_ids, audit = aggregate_group_predictions_positive_mil(
        targets=[0, 1],
        probabilities=[[0.8, 0.1, 0.05, 0.05], [0.1, 0.8, 0.05, 0.05]],
        positive_probabilities=[0.1, 0.9],
        group_ids=["conflict", "conflict"],
    )
    assert target.size == 0
    assert probability.shape == (0, 4)
    assert group_ids.size == 0
    assert audit["excluded_conflict_groups"] == 1
