from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("yaml")

from tbsv6.constants import CONFOUNDERS
from tbsv6.io import file_digest


def _load_runner():
    root = Path(__file__).resolve().parents[1]
    path = root / "scripts" / "run_equal_supervision.py"
    spec = importlib.util.spec_from_file_location("run_equal_supervision", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = _load_runner()


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_cublas_workspace_config_defaults_to_registered_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    observed = runner._configure_cublas_workspace_config()
    assert observed == ":4096:8"
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


def test_cublas_workspace_config_rejects_conflicting_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    with pytest.raises(RuntimeError, match="conflicts with the registered"):
        runner._configure_cublas_workspace_config()


def test_suite_plan_locks_actual_runtime_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[1]
    source_paths = [root / name for name in runner.DEFAULT_CONFIGS]
    source_configs = [runner.load_yaml(path) for path in source_paths]
    suites = runner._seed_suites(source_configs, [260830])
    monkeypatch.setattr(runner, "_data_audit", lambda _: {"status": "fixture"})
    monkeypatch.setattr(runner, "_code_audit", lambda: {"status": "fixture"})
    plan = runner._suite_plan(source_paths, suites)
    assert plan["runtime_environment"] == {
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8"
    }


def test_runner_help_resolves_this_checkout_from_arbitrary_cwd(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "run_equal_supervision.py"), "--help"],
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--stage" in result.stdout


def test_runner_process_rejects_conflicting_cublas_before_start(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    environment["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "run_equal_supervision.py"), "--help"],
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "conflicts with the registered equal-supervision value" in result.stderr


def test_data_audit_reports_post_conflict_labels_and_zero_overlap(tmp_path: Path) -> None:
    split_path = tmp_path / "splits.jsonl"
    _write_jsonl(
        split_path,
        [
            {
                "split": "train",
                "quality_eligible": True,
                "diagnosis": "NILM",
                "group_id": "g_train",
                "annotation_level": "field",
                "cells": [
                    {
                        "annotation_id": "c1",
                        "reader_count": 2,
                        "label": "NILM",
                        "phenotype": "superficial_intermediate",
                        "evidence": {},
                        "confounders": {},
                    }
                ],
            },
            {
                "split": "train",
                "quality_eligible": True,
                "diagnosis": "LSIL",
                "group_id": "g_conflict",
                "annotation_level": "field",
                "cells": [],
            },
            {
                "split": "train",
                "quality_eligible": True,
                "diagnosis": "HSIL",
                "group_id": "g_conflict",
                "annotation_level": "field",
                "cells": [],
            },
            {
                "split": "val",
                "quality_eligible": True,
                "diagnosis": "HSIL",
                "group_id": "g_val",
                "annotation_level": "cell_crop",
                "cells": [],
            },
            {
                "split": "test",
                "quality_eligible": True,
                "diagnosis": "SCC",
                "group_id": "g_test",
                "annotation_level": "multifocus_cell",
                "cells": [],
            },
        ],
    )
    audit = runner._split_manifest_audit(split_path, semantic_roi_count=4)
    assert audit["excluded_training_conflict_groups"] == 1
    assert audit["eligible_records_by_split"]["train"] == 1
    assert audit["raw_group_overlap"]["train_test"]["count"] == 0
    assert audit["semantic_pretrain_valid_labels_by_split"]["train"]["phenotype"] == 1
    val_counts = audit["semantic_pretrain_valid_labels_by_split"]["val"]
    assert val_counts["roi_diagnosis"] == 1
    assert val_counts["confounder"] == len(CONFOUNDERS)
    assert val_counts["clinical_ranker"] == 1

    roi_path = tmp_path / "roi.jsonl"
    _write_jsonl(
        roi_path,
        [
            {
                "split": "train",
                "diagnosis": "NILM",
                "record_id": "r_train",
                "group_id": "g_train",
                "roi_id": "R1",
                "locator_score": 1.0,
                "clinical_quality": 1.0,
                "confounder_probability": 0.0,
                "roi_diagnosis_label": "NILM",
                "evidence": {"nuclear_enlargement": 1},
            },
            {
                "split": "train",
                "diagnosis": "LSIL",
                "record_id": "r_conflict_a",
                "group_id": "g_conflict",
                "roi_id": "R1",
            },
            {
                "split": "train",
                "diagnosis": "HSIL",
                "record_id": "r_conflict_b",
                "group_id": "g_conflict",
                "roi_id": "R1",
            },
            {
                "split": "val",
                "diagnosis": "HSIL",
                "record_id": "r_val",
                "group_id": "g_val",
                "roi_id": "R1",
                "direct_confounder_valid": True,
                "direct_clinical_quality_target": 1.0,
            },
            {
                "split": "test",
                "diagnosis": "SCC",
                "record_id": "r_test",
                "group_id": "g_test",
                "roi_id": "R1",
            },
        ],
    )
    roi_audit = runner._roi_manifest_audit(roi_path, roi_count=24)
    assert roi_audit["excluded_training_conflict_groups"] == 1
    assert roi_audit["records_by_split"]["train"] == 1
    assert roi_audit["raw_group_overlap"]["train_val"]["count"] == 0
    assert (
        roi_audit["ranked_top24_valid_labels_by_split"]["val"]["confounder"]
        == len(CONFOUNDERS)
    )


def test_data_audit_rejects_cross_split_group_overlap(tmp_path: Path) -> None:
    path = tmp_path / "overlap.jsonl"
    _write_jsonl(
        path,
        [
            {
                "split": "train",
                "quality_eligible": True,
                "diagnosis": "NILM",
                "group_id": "leaked",
                "annotation_level": "field",
                "cells": [],
            },
            {
                "split": "test",
                "quality_eligible": True,
                "diagnosis": "NILM",
                "group_id": "leaked",
                "annotation_level": "field",
                "cells": [],
            },
        ],
    )
    with pytest.raises(RuntimeError, match="Group leakage"):
        runner._split_manifest_audit(path, semantic_roi_count=4)


def test_train_or_freeze_rejects_preexisting_historical_test_artifact(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "arm" / "seed_1" / "historical_test_metrics.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="historical test artifacts already exist"):
        runner._reject_historical_test_artifacts(tmp_path, {}, "freeze")


def test_freeze_rejects_nonfinal_seed_set(tmp_path: Path) -> None:
    plan = {"runtime_environment": runner._runtime_environment()}
    with pytest.raises(RuntimeError, match="registered final seeds"):
        runner._build_freeze_payload(tmp_path, {260830: []}, plan)


def test_code_audit_changes_when_critical_code_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = tmp_path / "critical.py"
    code.write_text("VERSION = 1\n", encoding="utf-8")
    monkeypatch.setattr(runner, "REPOSITORY_ROOT", tmp_path)
    monkeypatch.setattr(runner, "CRITICAL_CODE_PATHS", ("critical.py",))
    before = runner._code_audit()
    code.write_text("VERSION = 2\n", encoding="utf-8")
    after = runner._code_audit()
    assert before != after


def test_suite_plan_is_write_once(tmp_path: Path) -> None:
    path = tmp_path / "suite_plan.json"
    digest = runner._ensure_suite_plan(path, {"version": 1})
    assert digest == file_digest(path)
    assert runner._ensure_suite_plan(path, {"version": 1}) == digest
    with pytest.raises(RuntimeError, match="suite_plan.json differs"):
        runner._ensure_suite_plan(path, {"version": 2})


def test_validation_prediction_must_bind_checkpoint_digest(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    checkpoint = checkpoint_dir / "best.pt"
    checkpoint.write_bytes(b"checkpoint-v1")
    (checkpoint_dir / "SUCCESS.json").write_text("{}\n", encoding="utf-8")
    resolved_config = tmp_path / "resolved_config.yaml"
    resolved_config.write_text("seed: 1\n", encoding="utf-8")
    suite_plan_sha256 = "suite-plan-digest"
    (tmp_path / "run_protocol.json").write_text(
        json.dumps(
            {
                "suite_plan_sha256": suite_plan_sha256,
                "resolved_config_sha256": file_digest(resolved_config),
                "runtime_environment": {
                    "CUBLAS_WORKSPACE_CONFIG": ":4096:8"
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    predictions = tmp_path / "val_predictions.jsonl"
    _write_jsonl(
        predictions,
        [
            {
                "checkpoint": str(checkpoint.resolve()),
                "checkpoint_sha256": "wrong-digest",
            }
        ],
    )
    (tmp_path / "validation_metrics.json").write_text(
        json.dumps(
            {"protocol": {"prediction_sha256": file_digest(predictions)}}
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="not bound to the frozen checkpoint"):
        runner._artifact_hashes(tmp_path, suite_plan_sha256)
