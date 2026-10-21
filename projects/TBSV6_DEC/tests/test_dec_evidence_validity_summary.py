from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

yaml = pytest.importorskip("yaml")

from tbsv6.io import file_digest


def _load_summary():
    root = Path(__file__).resolve().parents[1]
    path = root / "scripts" / "summarize_dec_evidence_validity.py"
    spec = importlib.util.spec_from_file_location("summarize_dec_evidence_validity", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


summary = _load_summary()


def test_registered_manifest_has_exact_explicit_runs_and_repo_relative_paths() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest_path = root / "configs" / "dec_evidence_validity_suite.yaml"
    manifest = summary._read_mapping(manifest_path)
    runs = summary._run_index(manifest, manifest_path)
    assert manifest["protocol"] == "dec_evidence_validity_comparison_v2"
    assert manifest["grouping"] == {
        "unit": "group_id",
        "conflict_policy": summary.GROUP_CONFLICT_POLICY,
    }
    assert len(runs) == 15
    assert set(runs) == {
        (variant, seed)
        for variant in summary.VARIANT_ORDER
        for seed in summary.FINAL_SEEDS
    }
    expected_root = (root / "results" / "dec_evidence_validity_20260908").resolve()
    for (variant, seed), run in runs.items():
        run_root = expected_root / "runs" / variant / f"seed_{seed}"
        assert run["config"] == run_root / "resolved_config.yaml"
        assert run["checkpoint"] == run_root / "checkpoint" / "best.pt"
        assert run["validation_predictions"] == run_root / "val_dec_predictions.jsonl"
        assert run["test_predictions"] == run_root / "test_dec_predictions.jsonl"


def _write_json(path: Path, value: object) -> None:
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


def _probability(prediction: int, confidence: float = 0.82) -> list[float]:
    values = np.full(4, (1.0 - confidence) / 3.0, dtype=np.float64)
    values[prediction] = confidence
    return values.tolist()


def _rows(
    checkpoint: Path,
    checkpoint_sha256: str,
    *,
    variant_index: int,
    seed_index: int,
    split: str,
) -> list[dict]:
    rows: list[dict] = []
    for index in range(12):
        target = index % 4
        wrong = index < max(0, 4 - variant_index + (seed_index % 2))
        prediction = (target + 1) % 4 if wrong else target
        compatibility = np.full(4, 0.12, dtype=np.float64)
        compatibility[prediction] = 0.30 + 0.025 * index + 0.002 * seed_index
        rows.append(
            {
                "record_id": f"record_{index:02d}",
                "group_id": f"group_{index:02d}",
                "target": target,
                "split": split,
                "tta_views": 1,
                "checkpoint": str(checkpoint.resolve()),
                "checkpoint_sha256": checkpoint_sha256,
                "diagnosis_probability": _probability(prediction),
                "dec_support": [0.1, 0.2, 0.3, 0.4],
                "dec_sufficiency": [0.4, 0.5, 0.6, 0.7],
                "dec_contradiction": [0.3, 0.2, 0.1, 0.0],
                "dec_compatibility": compatibility.tolist(),
            }
        )
    return rows


def _config(variant: str, seed: int, initial_checkpoint: Path) -> dict:
    registered = summary.REGISTERED_COMPONENTS[variant]
    return {
        "seed": seed,
        "runtime": {"deterministic": True},
        "data": {"split_manifest": "same.jsonl"},
        "semalign": {
            "epochs": 4,
            "initial_checkpoint": str(initial_checkpoint.resolve()),
            "losses": {"diagnosis": 1.0, "dec": registered["dec_loss"]},
            "dec": {
                "topk": 4,
                "margin": 0.15,
                "support_weight": registered["support_weight"],
                "sufficiency_weight": registered["sufficiency_weight"],
                "contradiction_weight": registered["contradiction_weight"],
            },
        },
        "ablation": {"id": variant, "label": summary.VARIANT_LABELS[variant]},
    }


def _build_suite(
    root: Path,
    *,
    include_test: bool,
    include_gold: bool = False,
) -> tuple[Path, Path]:
    initial_checkpoint = root / "common_initial_checkpoint.pt"
    initial_checkpoint.write_bytes(b"common-initial-checkpoint")
    runs = []
    for variant_index, variant in enumerate(summary.VARIANT_ORDER):
        for seed_index, seed in enumerate(summary.FINAL_SEEDS):
            run = root / "runs" / variant / f"seed_{seed}"
            config_path = run / "resolved_config.yaml"
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(
                yaml.safe_dump(
                    _config(variant, seed, initial_checkpoint), sort_keys=False
                ),
                encoding="utf-8",
            )
            checkpoint = run / "checkpoint" / "best.pt"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_bytes(f"{variant}:{seed}:checkpoint".encode("utf-8"))
            checkpoint_sha256 = file_digest(checkpoint)
            validation = run / "val_dec_predictions.jsonl"
            test = run / "test_dec_predictions.jsonl"
            _write_jsonl(
                validation,
                _rows(
                    checkpoint,
                    checkpoint_sha256,
                    variant_index=variant_index,
                    seed_index=seed_index,
                    split="val",
                ),
            )
            if include_test:
                _write_jsonl(
                    test,
                    _rows(
                        checkpoint,
                        checkpoint_sha256,
                        variant_index=variant_index,
                        seed_index=seed_index,
                        split="test",
                    ),
                )
            runs.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "config": str(config_path.relative_to(root)),
                    "checkpoint": str(checkpoint.relative_to(root)),
                    "validation_predictions": str(validation.relative_to(root)),
                    "test_predictions": str(test.relative_to(root)),
                }
            )
    independent_gold = None
    if include_gold:
        gold_path = root / "independent_gold.jsonl"
        gold_rows = []
        for split in ("val", "test"):
            for index in range(12):
                gold_rows.append(
                    {
                        "split": split,
                        "group_id": f"group_{index:02d}",
                        "target": index % 4,
                        "evidence_sufficient": index % 3 != 0,
                        "critical_contradiction": index % 5 == 0,
                        "hard_confounder": index in {0, 4, 8},
                    }
                )
        _write_jsonl(gold_path, gold_rows)
        independent_gold = {
            "path": str(gold_path.relative_to(root)),
            "provenance": dict(summary.GOLD_PROVENANCE),
        }
    manifest = {
        "schema_version": 2,
        "protocol": summary.PROTOCOL,
        "role": summary.ROLE,
        "independent_confirmation": False,
        "grouping": {
            "unit": "group_id",
            "conflict_policy": summary.GROUP_CONFLICT_POLICY,
        },
        "variants": list(summary.VARIANT_ORDER),
        "seeds": list(summary.FINAL_SEEDS),
        "training": {
            "require_fresh_training": True,
            "test_export_after_threshold_freeze": True,
            "common_initial_checkpoint": str(initial_checkpoint.relative_to(root)),
        },
        "threshold": {
            "reference_variant": summary.THRESHOLD_REFERENCE,
            "score": summary.THRESHOLD_SCORE,
            "selection_rule": summary.THRESHOLD_SELECTION,
            "target_coverage": 0.80,
        },
        "independent_gold": independent_gold,
        "runs": runs,
    }
    manifest_path = root / "suite_manifest.json"
    _write_json(manifest_path, manifest)
    return manifest_path, root / "threshold_registry.json"


def _materialize_test_predictions(root: Path) -> None:
    for variant_index, variant in enumerate(summary.VARIANT_ORDER):
        for seed_index, seed in enumerate(summary.FINAL_SEEDS):
            run = root / "runs" / variant / f"seed_{seed}"
            checkpoint = run / "checkpoint" / "best.pt"
            _write_jsonl(
                run / "test_dec_predictions.jsonl",
                _rows(
                    checkpoint,
                    file_digest(checkpoint),
                    variant_index=variant_index,
                    seed_index=seed_index,
                    split="test",
                ),
            )


def test_freeze_does_not_require_or_read_test_predictions_and_summary_marks_missing_gold_na(
    tmp_path: Path,
) -> None:
    manifest, registry = _build_suite(tmp_path, include_test=False)
    frozen = summary.freeze_thresholds(manifest, registry)
    assert frozen["status"] == "validation_thresholds_frozen_before_test_summary"
    assert frozen["independent_gold"]["status"] == "not_provided"
    for seed in summary.FINAL_SEEDS:
        assert frozen["thresholds"][str(seed)]["target_coverage"] == 0.80
        assert frozen["thresholds"][str(seed)]["realized_validation_coverage"] >= 0.80

    _materialize_test_predictions(tmp_path)
    result = summary.analyze(manifest, registry)
    assert list(result["variant_summaries"]) == list(summary.VARIANT_ORDER)
    assert len(result["runs"]) == 15
    for variant in summary.VARIANT_ORDER:
        item = result["variant_summaries"][variant]
        assert item["hard_confounder_fpr"]["status"] == "not_estimable"
        assert item["hard_confounder_fpr"]["mean"] is None
        assert item["evidence_qualified_accuracy"]["status"] == "not_estimable"
        assert item["evidence_qualified_accuracy"]["mean"] is None
        assert item["compatibility_accuracy"]["status"] == "internal_proxy"
        assert item["rejection_rate"]["status"] == "internal_validation_fixed_operating_point"
        for seed in summary.FINAL_SEEDS:
            run = result["runs"][f"{variant}/seed_{seed}"]
            assert run["validation_fixed_threshold"] == frozen["thresholds"][str(seed)][
                "threshold"
            ]
    markdown = summary.render_markdown(result)
    assert "NA" in markdown
    assert "not a clinician gold standard" in markdown
    assert "not for the Evidence-qualified Accuracy column" in markdown
    outputs = summary.write_outputs(result, tmp_path / "summary")
    assert all(Path(path).is_file() for path in outputs.values())


def test_registered_independent_gold_enables_only_external_columns(tmp_path: Path) -> None:
    manifest, registry = _build_suite(
        tmp_path, include_test=True, include_gold=True
    )
    summary.freeze_thresholds(manifest, registry)
    result = summary.analyze(manifest, registry)
    for variant in summary.VARIANT_ORDER:
        item = result["variant_summaries"][variant]
        assert item["hard_confounder_fpr"]["status"] == "external_gold"
        assert item["hard_confounder_fpr"]["support_per_seed"] == [3, 3, 3]
        assert item["evidence_qualified_accuracy"]["status"] == "external_gold"
        assert item["evidence_qualified_accuracy"]["support_per_seed"] == [12, 12, 12]
        assert item["internal_proxy_joint_correct_and_accepted"]["status"] == (
            "internal_proxy_not_evidence_accuracy"
        )


def test_deployment_qualification_uses_predicted_class_and_all_three_components() -> None:
    grouped = {
        "target": np.asarray([3], dtype=np.int64),
        "diagnosis_probability": np.asarray([[0.05, 0.80, 0.10, 0.05]]),
        "dec_compatibility": np.asarray([[0.10, 0.50, 0.20, 0.00]]),
        "dec_sufficiency": np.asarray([[0.90, 0.40, 0.80, 0.95]]),
        "dec_contradiction": np.asarray([[0.05, 0.30, 0.05, 0.00]]),
    }
    values = summary._qualification_components(grouped)
    # Prediction is class 1: margin=0.30, normalized margin=0.65. The minimum
    # of sufficiency 0.40, non-contradiction 0.70 and margin 0.65 is 0.40.
    assert values["predicted_class_sufficiency"].tolist() == [0.40]
    assert values["predicted_class_contradiction"].tolist() == [0.30]
    assert values["predicted_class_compatibility_margin"].tolist() == pytest.approx([0.30])
    assert values["qualification_score"].tolist() == pytest.approx([0.40])
    # Changing the test target must not alter deployment acceptance.
    grouped["target"] = np.asarray([0], dtype=np.int64)
    changed = summary._qualification_components(grouped)
    assert changed["qualification_score"].tolist() == pytest.approx([0.40])


def test_group_aggregation_excludes_entire_conflicting_group() -> None:
    rows = _rows(
        Path("/tmp/checkpoint.pt"),
        "0" * 64,
        variant_index=0,
        seed_index=0,
        split="val",
    )
    rows[1]["group_id"] = rows[0]["group_id"]
    grouped = summary._aggregate_groups(rows)
    assert grouped["excluded_conflicting_group_id"].tolist() == ["group_00"]
    assert "group_00" not in grouped["group_id"].tolist()
    assert len(grouped["group_id"]) == 10
    audit = summary._conflict_audit(grouped)
    assert audit["policy"] == summary.GROUP_CONFLICT_POLICY
    assert audit["excluded_group_count"] == 1


def test_group_aggregation_rejects_unregistered_conflict_policy() -> None:
    with pytest.raises(RuntimeError, match="Unsupported group conflict policy"):
        summary._aggregate_groups([], conflict_policy="majority_vote")


def test_refuses_old_predictions_without_checkpoint_digest(tmp_path: Path) -> None:
    manifest, registry = _build_suite(tmp_path, include_test=False)
    path = (
        tmp_path
        / "runs"
        / summary.VARIANT_ORDER[0]
        / f"seed_{summary.FINAL_SEEDS[0]}"
        / "val_dec_predictions.jsonl"
    )
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row.pop("checkpoint_sha256")
    _write_jsonl(path, rows)
    with pytest.raises(RuntimeError, match="not bound to checkpoint SHA-256"):
        summary.freeze_thresholds(manifest, registry)


def test_refuses_non_dec_config_difference_across_controlled_arms(tmp_path: Path) -> None:
    manifest, registry = _build_suite(tmp_path, include_test=False)
    path = (
        tmp_path
        / "runs"
        / "support_only"
        / f"seed_{summary.FINAL_SEEDS[0]}"
        / "resolved_config.yaml"
    )
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["semalign"]["epochs"] = 99
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Non-DEC configuration differs"):
        summary.freeze_thresholds(manifest, registry)


def test_refuses_validation_change_after_threshold_freeze(tmp_path: Path) -> None:
    manifest, registry = _build_suite(tmp_path, include_test=True)
    summary.freeze_thresholds(manifest, registry)
    path = (
        tmp_path
        / "runs"
        / "full_dec"
        / f"seed_{summary.FINAL_SEEDS[0]}"
        / "val_dec_predictions.jsonl"
    )
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Frozen artifact changed"):
        summary.analyze(manifest, registry)


def test_refuses_test_group_mismatch(tmp_path: Path) -> None:
    manifest, registry = _build_suite(tmp_path, include_test=True)
    summary.freeze_thresholds(manifest, registry)
    path = (
        tmp_path
        / "runs"
        / "support_only"
        / f"seed_{summary.FINAL_SEEDS[1]}"
        / "test_dec_predictions.jsonl"
    )
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["group_id"] = "different_group"
    _write_jsonl(path, rows)
    with pytest.raises(RuntimeError, match="Test group identity mismatch"):
        summary.analyze(manifest, registry)


def test_refuses_gold_that_does_not_declare_blinded_independent_provenance(
    tmp_path: Path,
) -> None:
    manifest, registry = _build_suite(
        tmp_path, include_test=False, include_gold=True
    )
    value = json.loads(manifest.read_text(encoding="utf-8"))
    value["independent_gold"]["provenance"]["model_outputs_used_for_annotation"] = True
    _write_json(manifest, value)
    with pytest.raises(RuntimeError, match="provenance"):
        summary.freeze_thresholds(manifest, registry)
