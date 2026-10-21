from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import os
import textwrap
from pathlib import Path

import pytest


pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("sklearn")
pytest.importorskip("yaml")


def _load_runner():
    root = Path(__file__).resolve().parents[1]
    path = root / "scripts" / "run_source_heldout.py"
    spec = importlib.util.spec_from_file_location("run_source_heldout", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = _load_runner()


def _loaded_splits(function) -> set[str]:
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    values = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name) or node.func.id != "_load_derived":
            continue
        for keyword in node.keywords:
            if keyword.arg == "expected_split" and isinstance(keyword.value, ast.Constant):
                values.add(str(keyword.value.value))
    return values


def test_train_val_has_no_heldout_cache_load_path() -> None:
    assert _loaded_splits(runner._train_val) == {"train", "validation"}
    assert _loaded_splits(runner._evaluate) == {"heldout"}


def test_evaluation_requires_complete_suite_freeze(tmp_path: Path) -> None:
    fold = tmp_path / "source_cccid_v2"
    fold.mkdir()
    output = fold / "runs" / "mean_mil_seed260830"
    output.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="complete registered train-val suite"):
        runner._validate_suite_freeze(
            fold,
            plan_sha256="plan",
            plan={"config_sha256": "config", "code_bundle": {"sha256": "code"}},
            output=output,
            source="cccid_v2",
            model_name="mean_mil",
            seed=260830,
        )


def test_evaluation_rejects_partial_suite_freeze(tmp_path: Path) -> None:
    fold = tmp_path / "source_cccid_v2"
    output = fold / "runs" / "mean_mil_seed260830"
    output.mkdir(parents=True)
    completion = output / "train_val_complete.json"
    completion.write_text("{}", encoding="utf-8")
    freeze = {
        "protocol_role": runner.PROTOCOL_ROLE,
        "stage": "complete_registered_train_val_suite_frozen_before_any_heldout_open",
        "protocol_plan_sha256": "plan",
        "config_sha256": "config",
        "code_bundle_sha256": "code",
        "all_registered_train_val_runs_complete": True,
        "heldout_cache_opened_while_freezing": False,
        "registered_run_count": 1,
        "runs": [
            {
                "heldout_source": "cccid_v2",
                "model": "mean_mil",
                "seed": 260830,
                "train_val_complete_sha256": runner.file_sha256(completion),
            }
        ],
    }
    (tmp_path / "suite_train_val_frozen.json").write_text(
        json.dumps(freeze), encoding="utf-8"
    )
    plan = {
        "config_sha256": "config",
        "code_bundle": {"sha256": "code"},
        "registered_models": ["mean_mil", "clam"],
        "registered_seeds": [260830],
        "fold_plan": {
            "folds": [{"heldout_source": "cccid_v2", "status": runner.ELIGIBLE_STATUS}]
        },
    }
    with pytest.raises(RuntimeError, match="exact registered"):
        runner._validate_suite_freeze(
            fold,
            plan_sha256="plan",
            plan=plan,
            output=output,
            source="cccid_v2",
            model_name="mean_mil",
            seed=260830,
        )


def test_determinism_environment_defaults_and_rejects_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    assert runner._configure_determinism_environment() == ":4096:8"
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    with pytest.raises(RuntimeError, match="conflicts with the registered"):
        runner._configure_determinism_environment()


def test_runner_has_no_checkpoint_override_cli() -> None:
    source = (Path(__file__).resolve().parents[1] / "scripts" / "run_source_heldout.py").read_text(
        encoding="utf-8"
    )
    assert 'parser.add_argument("--checkpoint"' not in source
    assert "historical_mixed_source_checkpoint_reuse_permitted\": False" in source


def test_preparation_rejects_partial_cache_split_override() -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "prepare_source_heldout.py"
    ).read_text(encoding="utf-8")
    assert 'REQUIRED_CACHE_SPLITS = ("train", "val", "test")' in source
    assert "tuple(args.cache_splits) != REQUIRED_CACHE_SPLITS" in source
