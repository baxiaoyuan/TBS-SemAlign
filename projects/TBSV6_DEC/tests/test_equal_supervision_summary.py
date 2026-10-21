from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("sklearn")

from tbsv6.evaluation.metrics import classification_metrics
from tbsv6.io import file_digest


def _load_summarizer():
    root = Path(__file__).resolve().parents[1]
    path = root / "scripts" / "summarize_equal_supervision.py"
    spec = importlib.util.spec_from_file_location("summarize_equal_supervision", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


summary = _load_summarizer()


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _probability(prediction: int, confidence: float) -> list[float]:
    values = np.full(4, (1.0 - confidence) / 3.0, dtype=np.float64)
    values[prediction] = confidence
    return values.tolist()


def _prediction_rows(
    checkpoint: Path,
    checkpoint_sha256: str,
    *,
    variant_index: int,
    seed_index: int,
    split: str,
) -> list[dict]:
    rows: list[dict] = []
    # Four examples per class keeps all classes represented in most bootstrap samples.
    error_budget = max(0, 6 - (2 * variant_index) + (seed_index % 2))
    for index in range(16):
        target = index % 4
        incorrect = index < error_budget
        prediction = (target + 1) % 4 if incorrect else target
        diagnosis = _probability(prediction, 0.76 + 0.02 * seed_index)
        positive = float(sum(diagnosis[1:]))
        rows.append(
            {
                "record_id": f"record_{index:02d}",
                "group_id": f"group_{index:02d}",
                "target": target,
                "diagnosis_probability": diagnosis,
                "binary_probability": [1.0 - positive, positive],
                "checkpoint": str(checkpoint.resolve()),
                "checkpoint_sha256": checkpoint_sha256,
                "split": split,
                "tta_views": 1,
            }
        )
    return rows


def _metric_payload(predictions: Path, rows: list[dict], split: str) -> dict:
    targets = np.asarray([row["target"] for row in rows], dtype=np.int64)
    probabilities = np.asarray(
        [row["diagnosis_probability"] for row in rows], dtype=np.float64
    )
    values = classification_metrics(targets, probabilities)
    return {
        "protocol": {
            "split": split,
            "parameter_search": False,
            "aggregation": "single_record_identity_positive_mil",
            "multi_record_screening": "maximum_positive_probability",
            "multi_record_subtype": "positive_probability_weighted_mean",
            "conflict_policy": "exclude",
            "prediction_sha256": file_digest(predictions),
        },
        "metrics": {**values, "support_groups": len(rows)},
    }


def _build_complete_suite(root: Path) -> None:
    runtime = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    plan_path = root / "suite_plan.json"
    _write_json(
        plan_path,
        {
            "protocol": summary.PROTOCOL,
            "role": summary.ROLE,
            "independent_confirmation": False,
            "variants": list(summary.EXPECTED_VARIANTS),
            "seeds": list(summary.FINAL_SEEDS),
            "runtime_environment": runtime,
        },
    )
    plan_sha256 = file_digest(plan_path)
    frozen_runs: dict[str, dict[str, str]] = {}
    completed_runs: dict[str, dict[str, str]] = {}
    for variant_index, variant in enumerate(summary.EXPECTED_VARIANTS):
        for seed_index, seed in enumerate(summary.FINAL_SEEDS):
            run_key = f"{variant}/seed_{seed}"
            run_directory = root / run_key
            checkpoint = run_directory / "checkpoint" / "best.pt"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_bytes(f"{variant}:{seed}:checkpoint".encode("utf-8"))
            checkpoint_sha256 = file_digest(checkpoint)
            _write_json(run_directory / "checkpoint" / "SUCCESS.json", {"status": "success"})
            resolved = run_directory / "resolved_config.yaml"
            resolved.write_text(f"seed: {seed}\nvariant: {variant}\n", encoding="utf-8")
            _write_json(
                run_directory / "run_protocol.json",
                {
                    "protocol": summary.PROTOCOL,
                    "variant": variant,
                    "seed": seed,
                    "suite_plan_sha256": plan_sha256,
                    "resolved_config_sha256": file_digest(resolved),
                    "runtime_environment": runtime,
                },
            )

            validation_rows = _prediction_rows(
                checkpoint,
                checkpoint_sha256,
                variant_index=variant_index,
                seed_index=seed_index,
                split="val",
            )
            validation_predictions = run_directory / "val_predictions.jsonl"
            _write_jsonl(validation_predictions, validation_rows)
            validation_metrics = run_directory / "validation_metrics.json"
            _write_json(
                validation_metrics,
                _metric_payload(validation_predictions, validation_rows, "validation"),
            )

            test_rows = _prediction_rows(
                checkpoint,
                checkpoint_sha256,
                variant_index=variant_index,
                seed_index=seed_index,
                split="test",
            )
            test_predictions = run_directory / "historical_test_predictions.jsonl"
            _write_jsonl(test_predictions, test_rows)
            test_metrics = run_directory / "historical_test_metrics.json"
            _write_json(
                test_metrics,
                _metric_payload(test_predictions, test_rows, "historical_test"),
            )

            frozen_runs[run_key] = {
                name: file_digest(run_directory / relative)
                for name, relative in summary.FROZEN_ARTIFACT_PATHS.items()
            }
            completed_runs[run_key] = {
                "historical_test_predictions": file_digest(test_predictions),
                "historical_test_metrics": file_digest(test_metrics),
            }

    freeze_path = root / "frozen_suite.json"
    _write_json(
        freeze_path,
        {
            "status": "frozen_before_historical_test",
            "protocol": summary.PROTOCOL,
            "role": summary.ROLE,
            "independent_confirmation": False,
            "seeds": list(summary.FINAL_SEEDS),
            "variants": list(summary.EXPECTED_VARIANTS),
            "suite_plan_sha256": plan_sha256,
            "runtime_environment": runtime,
            "runs": frozen_runs,
        },
    )
    _write_json(
        root / "historical_test_complete.json",
        {
            "status": "historical_test_complete",
            "freeze_registry_sha256": file_digest(freeze_path),
            "runtime_environment": runtime,
            "runs": completed_runs,
        },
    )


def _refresh_completed_test_hashes(root: Path, run_key: str) -> None:
    prediction_path = root / run_key / "historical_test_predictions.jsonl"
    metrics_path = root / run_key / "historical_test_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["protocol"]["prediction_sha256"] = file_digest(prediction_path)
    _write_json(metrics_path, metrics)
    complete_path = root / "historical_test_complete.json"
    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    complete["runs"][run_key] = {
        "historical_test_predictions": file_digest(prediction_path),
        "historical_test_metrics": file_digest(metrics_path),
    }
    _write_json(complete_path, complete)


def test_complete_suite_produces_only_registered_adjacent_comparisons(tmp_path: Path) -> None:
    _build_complete_suite(tmp_path)
    result = summary.analyze_equal_supervision(
        tmp_path,
        bootstrap_repetitions=80,
        confidence=0.95,
        bootstrap_seed=7,
    )
    assert result["protocol"]["role"] == summary.ROLE
    assert result["protocol"]["independent_confirmation"] is False
    assert result["input_audit"]["registered_run_count"] == 12
    assert result["input_audit"]["common_evaluated_groups"] == 16
    assert list(result["variant_summaries"]) == list(summary.EXPECTED_VARIANTS)
    assert list(result["primary_adjacent_contrasts"]) == [
        item[0] for item in summary.PRIMARY_CONTRASTS
    ]
    for comparison in result["primary_adjacent_contrasts"].values():
        assert len(comparison["mcnemar_by_seed"]) == 3
        assert comparison["mcnemar_pooling"]["pooled_p_value"] is None
        assert comparison["paired_difference"]["accuracy"]["valid_repetitions"] == 80
    for variant in summary.EXPECTED_VARIANTS:
        values = result["variant_summaries"][variant]
        assert "sample_sd" in values["diagnostic_metrics"]["accuracy"]
        assert set(values["calibration_metrics"]) == set(summary.CALIBRATION_METRICS)
        assert set(values["class_recall"]) == set(summary.CLASS_RECALL_METRICS)

    markdown = summary.render_markdown(result)
    assert "not an independent confirmation" in markdown
    assert "no pooled McNemar p-value" in markdown
    paths = summary.write_outputs(result, tmp_path / "summary")
    assert all(Path(path).is_file() for path in paths.values())


def test_refuses_without_both_freeze_and_completion_registries(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="frozen_suite.json"):
        summary.analyze_equal_supervision(tmp_path, bootstrap_repetitions=2)
    _write_json(tmp_path / "frozen_suite.json", {})
    with pytest.raises(RuntimeError, match="historical_test_complete.json"):
        summary.analyze_equal_supervision(tmp_path, bootstrap_repetitions=2)


def test_refuses_prediction_changed_after_completion(tmp_path: Path) -> None:
    _build_complete_suite(tmp_path)
    run_key = f"flat_multitask_independent/seed_{summary.FINAL_SEEDS[0]}"
    path = tmp_path / run_key / "historical_test_predictions.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        summary.analyze_equal_supervision(tmp_path, bootstrap_repetitions=2)


def test_refuses_unregistered_seed_list_even_if_completion_references_new_freeze(
    tmp_path: Path,
) -> None:
    _build_complete_suite(tmp_path)
    freeze_path = tmp_path / "frozen_suite.json"
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    frozen["seeds"] = [*summary.FINAL_SEEDS, 999999]
    _write_json(freeze_path, frozen)
    complete_path = tmp_path / "historical_test_complete.json"
    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    complete["freeze_registry_sha256"] = file_digest(freeze_path)
    _write_json(complete_path, complete)
    with pytest.raises(RuntimeError, match="registered ordered values"):
        summary.analyze_equal_supervision(tmp_path, bootstrap_repetitions=2)


def test_refuses_plan_freeze_runtime_environment_mismatch(tmp_path: Path) -> None:
    _build_complete_suite(tmp_path)
    plan_path = tmp_path / "suite_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["runtime_environment"] = {"CUBLAS_WORKSPACE_CONFIG": ":16:8"}
    _write_json(plan_path, plan)
    frozen_path = tmp_path / "frozen_suite.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    frozen["suite_plan_sha256"] = file_digest(plan_path)
    _write_json(frozen_path, frozen)
    complete_path = tmp_path / "historical_test_complete.json"
    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    complete["freeze_registry_sha256"] = file_digest(frozen_path)
    _write_json(complete_path, complete)
    with pytest.raises(RuntimeError, match="runtime environments differ"):
        summary.analyze_equal_supervision(tmp_path, bootstrap_repetitions=2)


def test_refuses_group_identity_mismatch_after_valid_artifact_rehash(tmp_path: Path) -> None:
    _build_complete_suite(tmp_path)
    run_key = f"hierarchical_independent_heads/seed_{summary.FINAL_SEEDS[1]}"
    path = tmp_path / run_key / "historical_test_predictions.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["group_id"] = "a_different_group"
    _write_jsonl(path, rows)
    _refresh_completed_test_hashes(tmp_path, run_key)
    with pytest.raises(RuntimeError, match="group identity mismatch"):
        summary.analyze_equal_supervision(tmp_path, bootstrap_repetitions=2)


def test_refuses_saved_metric_not_reproducible_from_predictions(tmp_path: Path) -> None:
    _build_complete_suite(tmp_path)
    run_key = f"hierarchical_learned_prototypes/seed_{summary.FINAL_SEEDS[2]}"
    metrics_path = tmp_path / run_key / "historical_test_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["metrics"]["macro_f1"] += 0.01
    _write_json(metrics_path, metrics)
    complete_path = tmp_path / "historical_test_complete.json"
    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    complete["runs"][run_key]["historical_test_metrics"] = file_digest(metrics_path)
    _write_json(complete_path, complete)
    with pytest.raises(RuntimeError, match="Saved/recomputed metric mismatch"):
        summary.analyze_equal_supervision(tmp_path, bootstrap_repetitions=2)
