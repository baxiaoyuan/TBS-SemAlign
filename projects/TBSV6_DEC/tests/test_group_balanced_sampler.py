from __future__ import annotations

from types import SimpleNamespace

import pytest

from tbsv6.data.datasets import diagnosis_sampler


def test_group_balancing_equalizes_total_weight_within_class() -> None:
    records = [
        SimpleNamespace(diagnosis="SCC", dataset="source", group_id="repeated"),
        SimpleNamespace(diagnosis="SCC", dataset="source", group_id="repeated"),
        SimpleNamespace(diagnosis="SCC", dataset="source", group_id="single"),
        SimpleNamespace(diagnosis="NILM", dataset="source", group_id="normal"),
    ]
    sampler = diagnosis_sampler(
        records,
        {"NILM": 1.0, "SCC": 4.0},
        seed=7,
        balance_groups=True,
    )
    values = sampler.weights.tolist()
    assert values[0] == pytest.approx(2.0)
    assert values[1] == pytest.approx(2.0)
    assert values[2] == pytest.approx(4.0)
    assert values[3] == pytest.approx(1.0)
    assert values[0] + values[1] == pytest.approx(values[2])
