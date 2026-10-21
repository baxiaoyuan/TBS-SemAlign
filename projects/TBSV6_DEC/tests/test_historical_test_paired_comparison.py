import json
from pathlib import Path

import numpy as np
import pytest

from scripts.compare_historical_test_predictions import (
    _bootstrap_metric_values,
    analyze,
    discover_runs,
    write_outputs,
)
from tbsv6.evaluation.metrics import classification_metrics


def _write_predictions(path: Path, predictions: list[int], *, omit_last: bool = False) -> None:
    targets = [0, 1, 2, 3]
    rows = []
    for index, (target, prediction) in enumerate(zip(targets, predictions)):
        probability = [0.02, 0.02, 0.02, 0.02]
        probability[prediction] = 0.94
        rows.append(
            {
                "record_id": f"r{index}",
                "group_id": f"g{index}",
                "target": target,
                "diagnosis_probability": probability,
            }
        )
    if omit_last:
        rows.pop()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def test_fast_bootstrap_metrics_match_canonical_metrics() -> None:
    rng = np.random.default_rng(260908)
    targets = np.repeat(np.arange(4), [19, 11, 9, 7])
    probabilities = rng.dirichlet(np.ones(4), size=len(targets))
    canonical = classification_metrics(targets, probabilities)
    fast = _bootstrap_metric_values(targets, probabilities)
    for name in ("accuracy", "balanced_accuracy", "macro_f1", "macro_auroc"):
        assert fast[name] == pytest.approx(canonical[name], abs=1e-12)


def test_fast_bootstrap_metrics_match_with_tied_scores() -> None:
    targets = np.repeat(np.arange(4), 4)
    probabilities = np.asarray(
        [[0.4, 0.3, 0.2, 0.1], [0.4, 0.3, 0.2, 0.1]] * 8,
        dtype=np.float64,
    )
    canonical = classification_metrics(targets, probabilities)
    fast = _bootstrap_metric_values(targets, probabilities)
    for name in ("accuracy", "balanced_accuracy", "macro_f1", "macro_auroc"):
        assert fast[name] == pytest.approx(canonical[name], abs=1e-12)


def test_paired_comparison_outputs_metrics_calibration_bootstrap_and_mcnemar(
    tmp_path: Path,
) -> None:
    root = tmp_path / "runs"
    for seed in (11, 12):
        _write_predictions(
            root / f"conv_mil_seed{seed}" / "test_predictions.jsonl",
            [0, 0, 2, 3],
        )
        _write_predictions(
            root / f"mean_mil_seed{seed}" / "test_predictions.jsonl",
            [0, 1, 2, 3],
        )
    paths = discover_runs(root)
    result = analyze(
        paths,
        reference_model="conv_mil",
        repetitions=40,
        bootstrap_seed=7,
    )

    assert result["protocol"]["matched_seeds"] == [11, 12]
    comparison = result["paired_comparisons"]["mean_mil"]
    assert comparison["paired_difference_candidate_minus_reference"]["accuracy"][
        "point"
    ] == pytest.approx(0.25)
    assert comparison["mcnemar_by_seed"][0]["candidate_only_correct"] == 1
    assert comparison["mcnemar_by_seed"][0]["reference_only_correct"] == 0
    assert comparison["mcnemar_by_seed"][0]["exact_two_sided_p"] == pytest.approx(1.0)
    assert "top_label_ece_15bin" in result["model_summaries"]["mean_mil"][
        "calibration_metrics"
    ]
    assert "binary_accuracy" in result["model_summaries"]["mean_mil"][
        "binary_metrics"
    ]
    assert "class_3_recall" in result["model_summaries"]["mean_mil"][
        "class_recall"
    ]

    outputs = write_outputs(result, tmp_path / "summary")
    assert all(Path(path).is_file() for path in outputs.values())
    markdown = Path(outputs["markdown"]).read_text(encoding="utf-8")
    assert "historical test set" in markdown
    assert "not independent confirmation" in markdown


def test_paired_comparison_rejects_nonidentical_groups(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    _write_predictions(
        root / "conv_mil_seed11" / "test_predictions.jsonl", [0, 1, 2, 3]
    )
    _write_predictions(
        root / "mean_mil_seed11" / "test_predictions.jsonl",
        [0, 1, 2, 3],
        omit_last=True,
    )

    with pytest.raises(ValueError, match="Group mismatch"):
        analyze(discover_runs(root), reference_model="conv_mil", repetitions=5)


def test_external_prediction_template_is_discovered(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    _write_predictions(
        tmp_path / "external" / "full_dec_seed11" / "test_dec_predictions.jsonl",
        [0, 1, 2, 3],
    )

    paths = discover_runs(
        tmp_path / "empty",
        ["tbs_semalign=external/full_dec_seed{seed}/test_dec_predictions.jsonl"],
    )

    assert list(paths["tbs_semalign"]) == [11]
    assert paths["tbs_semalign"][11].name == "test_dec_predictions.jsonl"
