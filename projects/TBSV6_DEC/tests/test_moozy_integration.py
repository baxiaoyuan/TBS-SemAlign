from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scripts.cache_moozy_case_features import _case_rows, _slide
from tbsv6.config import load_yaml
from tbsv6.models.moozy import build_cache_identity, validate_moozy_config


ROOT = Path(__file__).resolve().parents[1]


def test_registered_moozy_protocol() -> None:
    config = load_yaml(ROOT / "configs/mil_comparison_moozy.yaml")
    assert validate_moozy_config(config)["output_dimension"] == 768
    assert build_cache_identity(config)["adaptation"] == (
        "selected_roi_record_as_slide_group_as_case_v1"
    )


def test_moozy_rejects_unregistered_seed() -> None:
    config = load_yaml(ROOT / "configs/mil_comparison_moozy.yaml")
    config["seeds"] = [1]
    with pytest.raises(ValueError, match="seeds"):
        validate_moozy_config(config)


def test_group_conflicts_are_excluded_and_slide_geometry_is_finite() -> None:
    payload = {
        "features": torch.randn(3, 3, 384),
        "mask": torch.tensor([[True, True, False], [True, False, False], [True, True, True]]),
        "coordinates": torch.rand(3, 3, 2),
        "targets": torch.tensor([0, 1, 2]),
        "record_ids": ["a", "b", "c"],
        "group_ids": ["conflict", "conflict", "clean"],
    }
    assert _case_rows(payload) == [("clean", 2, [2])]
    slide = _slide(payload, 2)
    assert slide["x"].shape == (1, 3, 384)
    assert slide["coords"].shape == (1, 3, 2)
    assert torch.isfinite(slide["coords"]).all()
