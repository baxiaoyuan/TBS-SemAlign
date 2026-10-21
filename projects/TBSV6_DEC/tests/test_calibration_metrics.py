import numpy as np
import pytest

from tbsv6.evaluation.metrics import calibration_metrics


def test_calibration_metrics_perfect_predictions() -> None:
    truth = np.asarray([0, 1, 2, 3])
    probability = np.eye(4, dtype=np.float64)
    metrics = calibration_metrics(truth, probability, bins=10)
    assert metrics["multiclass_brier"] == pytest.approx(0.0)
    assert metrics["multiclass_nll"] == pytest.approx(0.0)
    assert metrics["top_label_ece_10bin"] == pytest.approx(0.0)


def test_calibration_metrics_uniform_predictions() -> None:
    truth = np.asarray([0, 1, 2, 3])
    probability = np.full((4, 4), 0.25, dtype=np.float64)
    metrics = calibration_metrics(truth, probability, bins=4)
    assert metrics["multiclass_brier"] == pytest.approx(0.75)
    assert metrics["multiclass_nll"] == pytest.approx(np.log(4.0))
    assert metrics["top_label_ece_4bin"] == pytest.approx(0.0)


def test_calibration_metrics_rejects_invalid_bins() -> None:
    with pytest.raises(ValueError, match="bins must be positive"):
        calibration_metrics(np.asarray([0]), np.asarray([[1.0, 0.0]]), bins=0)
