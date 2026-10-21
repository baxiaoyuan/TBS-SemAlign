import numpy as np

from tbsv6.models.riva_crossfit import (
    build_case_adapter_feature,
    build_roi_adapter_feature,
    linear_adapter_probability,
    promote_scc_probability,
)


def test_crossfit_feature_shapes_and_linear_probability() -> None:
    roi_probability = np.full((6, 4), 0.25, dtype=np.float64)
    evidence = np.full((6, 8), 0.2, dtype=np.float64)
    confounder = np.full((6, 10), 0.1, dtype=np.float64)
    quality = np.linspace(0.5, 1.0, 6)
    case_feature = build_case_adapter_feature(
        np.asarray([0.1, 0.2, 0.3, 0.4]),
        0.8,
        roi_probability,
        evidence,
        confounder,
        quality,
    )
    roi_feature = build_roi_adapter_feature(
        roi_probability[0], evidence[0], confounder[0], quality[0]
    )
    assert case_feature.shape == (66,)
    assert roi_feature.shape == (23,)
    adapter = {
        "mean": np.zeros(23).tolist(),
        "scale": np.ones(23).tolist(),
        "coefficient": np.zeros(23).tolist(),
        "intercept": 0.0,
    }
    assert linear_adapter_probability(roi_feature, adapter) == 0.5


def test_scc_promotion_preserves_binary_probability() -> None:
    base = np.asarray([0.1, 0.1, 0.75, 0.05])
    promoted = promote_scc_probability(base, adapter_score=0.6, threshold=0.3)
    assert np.isclose(promoted.sum(), 1.0)
    assert np.isclose(promoted[0], base[0])
    assert int(np.argmax(promoted)) == 3
