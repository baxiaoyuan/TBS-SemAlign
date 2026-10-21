from __future__ import annotations

import ast
from copy import deepcopy
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

from tbsv6.evaluation.equal_supervision import (
    ALLOWED_VARIANT_PATHS,
    EXPECTED_VARIANTS,
    audit_equal_supervision_configs,
    resolve_seed_suite,
)


CONFIG_NAMES = (
    "equal_supervision_flat_multitask_independent.yaml",
    "equal_supervision_hierarchical_independent_heads.yaml",
    "equal_supervision_hierarchical_learned_prototypes.yaml",
    "equal_supervision_hierarchical_learned_prototypes_dec.yaml",
)


def _configs() -> list[dict]:
    root = Path(__file__).resolve().parents[1]
    return [
        yaml.safe_load((root / "configs" / name).read_text(encoding="utf-8"))
        for name in CONFIG_NAMES
    ]


def test_equal_supervision_configs_are_fully_expanded_and_audited() -> None:
    result = audit_equal_supervision_configs(_configs())
    assert result["status"] == "pass"
    assert result["protocol"] == "equal_supervision_historical_semantic_stage_v1"
    assert result["role"] == "historical_semantic_stage_controlled_comparison"
    assert result["variant_order"] == list(EXPECTED_VARIANTS)
    observed_changes = {
        path
        for changes in result["differences_from_flat_reference"].values()
        for path in changes
    }
    assert observed_changes <= ALLOWED_VARIANT_PATHS
    assert result["direct_loss_weights"]["evidence"] == 0.70
    for config in _configs():
        assert config["data"]["split_manifest"] == "data/processed/manifests/splits.jsonl"
        assert config["data"]["roi_manifest"] == "data/processed/rois/roi_manifest.jsonl"
        assert config["semalign"]["reset_seed_after_model_init"] is True
        assert config["semalign"]["evaluation_checkpoint"] == "best"
        assert config["semalign"]["save_last_checkpoint"] is False
        assert config["evaluation"]["historical_test_evaluated_after_freeze"] is True
        assert "confirmation_evaluated_after_freeze" not in config["evaluation"]


def test_equal_supervision_audit_rejects_direct_loss_changes() -> None:
    configs = _configs()
    configs[1] = deepcopy(configs[1])
    configs[1]["semalign"]["losses"]["evidence"] = 0.71
    with pytest.raises(ValueError, match="non-registered protocol fields"):
        audit_equal_supervision_configs(configs)


def test_equal_supervision_audit_rejects_warm_start_or_doctor_feedback() -> None:
    for path, value in (
        (("semalign", "initial_checkpoint"), "results/full/best.pt"),
        (("semalign", "use_doctor_feedback"), True),
    ):
        configs = _configs()
        configs[0] = deepcopy(configs[0])
        configs[0][path[0]][path[1]] = value
        with pytest.raises(ValueError, match="protocol invariant"):
            audit_equal_supervision_configs(configs)


def test_seed_suite_is_safely_cloned_and_reaudited() -> None:
    source = _configs()
    resolved = resolve_seed_suite(source, 260830)
    assert all(config["seed"] == 260830 for config in resolved)
    assert all(config["seed"] == 260854 for config in source)
    assert audit_equal_supervision_configs(resolved)["status"] == "pass"


@pytest.mark.parametrize("seed", (0, -1, True))
def test_seed_suite_rejects_invalid_seed(seed: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        resolve_seed_suite(_configs(), seed)


def test_semproto_training_honors_save_last_checkpoint_switch() -> None:
    root = Path(__file__).resolve().parents[1]
    engine_path = root / "tbsv6" / "training" / "engine.py"
    source = engine_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "train_semproto"
    )
    function_source = ast.get_source_segment(source, function) or ""
    assert 'if bool(stage.get("save_last_checkpoint", True)):' in function_source
    assert 'save_checkpoint(output / "last.pt"' in function_source
