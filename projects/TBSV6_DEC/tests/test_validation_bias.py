import numpy as np

from scripts.evaluate_validation_bias import _adjust


def test_additive_bias_preserves_probability_rows_and_moves_target_class() -> None:
    probability = np.asarray([[0.4, 0.3, 0.2, 0.1]], dtype=np.float64)
    adjusted = _adjust(probability, np.asarray([0.0, 0.0, 0.0, 1.0]))
    np.testing.assert_allclose(adjusted.sum(axis=1), 1.0)
    assert adjusted[0, 3] > probability[0, 3]
