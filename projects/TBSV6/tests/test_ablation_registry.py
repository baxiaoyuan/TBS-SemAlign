from __future__ import annotations

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")


def test_ablation_registry_has_valid_references_and_unique_ids() -> None:
    root = Path(__file__).resolve().parents[1]
    payload = yaml.safe_load((root / "configs" / "ablations.yaml").read_text(encoding="utf-8"))
    variants = payload["variants"]
    identifiers = [variant["id"] for variant in variants]
    assert len(identifiers) == len(set(identifiers))
    available = set(identifiers)
    assert all(variant["reference"] in available for variant in variants)
    assert {variant["component"] for variant in variants} == {"locator", "segmenter", "semproto"}
    assert "sem_no_consistency_loss" in available
    assert "sem_no_confounder_layer" in available
    assert {"four_layer_diagnosis", "four_layer_cell", "four_layer_evidence", "four_layer_full"} <= available
