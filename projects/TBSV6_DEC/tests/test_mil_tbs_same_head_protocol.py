from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

pytest.importorskip("yaml")


def _load_runner():
    root = Path(__file__).resolve().parents[1]
    path = root / "scripts" / "run_mil_tbs_same_head.py"
    spec = importlib.util.spec_from_file_location("run_mil_tbs_same_head", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = _load_runner()


def test_registered_configs_pass_and_only_change_aggregator_identity() -> None:
    configs = runner.resolve_configs()
    result = runner.audit_configs(configs)
    assert result["status"] == "pass"
    assert result["lanes"] == [
        "mean_mil",
        "abmil",
        "clam_style",
        "dsmil_style",
        "conv_mil",
    ]
    assert result["doctor_feedback_training"] is False
    assert result["warm_start"] is False
    assert result["same_data_labels_training_budget_and_dec"] is True


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("semalign", "use_doctor_feedback"), True, "doctor feedback"),
        (("semalign", "initial_checkpoint"), "old.pt", "warm starts"),
        (("semalign", "doctor_replay_weight"), 0.1, "must be zero"),
        (("semalign", "epochs"), 41, "unregistered config differences"),
        (("data", "split_manifest"), "other.jsonl", "unregistered config differences"),
    ],
)
def test_protocol_fails_closed_on_training_advantage(
    path: tuple[str, str], value: object, message: str
) -> None:
    configs = deepcopy(runner.resolve_configs())
    configs["abmil"][path[0]][path[1]] = value
    with pytest.raises(ValueError, match=message):
        runner.audit_configs(configs)


def test_clam_and_dsmil_cannot_be_mislabeled_as_full_reproductions() -> None:
    configs = deepcopy(runner.resolve_configs())
    configs["clam_style"]["experiment"]["algorithm_fidelity"] = "full_clam"
    with pytest.raises(ValueError, match="algorithm_fidelity"):
        runner.audit_configs(configs)
    configs = deepcopy(runner.resolve_configs())
    configs["dsmil_style"]["semalign"]["case_aggregator"] = "dsmil"
    with pytest.raises(ValueError, match="case_aggregator"):
        runner.audit_configs(configs)


def test_failed_attempt_is_preserved_and_retry_gets_a_new_directory(tmp_path: Path) -> None:
    seed_root = tmp_path / "mean_mil" / "seed_260830"
    first = runner._new_attempt(seed_root)
    (first / "FAILED.json").write_text("{}\n", encoding="utf-8")
    second = runner._new_attempt(seed_root)
    assert first.name == "attempt_001"
    assert second.name == "attempt_002"
    assert (first / "FAILED.json").is_file()


def test_selected_attempt_must_have_completion_marker(tmp_path: Path) -> None:
    attempt = tmp_path / "attempt_001"
    attempt.mkdir()
    (tmp_path / "selected_attempt.json").write_text(
        json.dumps({"attempt": attempt.name}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="incomplete"):
        runner._selected_attempt(tmp_path)


def test_test_stage_requires_a_frozen_suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "_verify_plan", lambda _: {})
    with pytest.raises(RuntimeError, match="freeze"):
        runner._frozen_runs(tmp_path)


def test_launcher_is_two_concurrent_lanes_not_fifteen_processes() -> None:
    root = Path(__file__).resolve().parents[1]
    source = (root / "scripts" / "start_mil_tbs_same_head_suite.sh").read_text(
        encoding="utf-8"
    )
    assert 'MAX_PARALLEL="${MIL_TBS_MAX_PARALLEL:-2}"' in source
    assert "--only-seed \"$SEED\"" in source
    assert "run_pair train-val mean_mil abmil" in source
    assert "run_pair train-val clam_style dsmil_style" in source
    assert "run_pair train-val conv_mil" in source


def test_runner_rejects_conflicting_cublas_environment(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ)
    environment["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "run_mil_tbs_same_head.py"), "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "conflicts with the registered MIL+TBS protocol" in result.stderr
