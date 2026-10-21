from __future__ import annotations

import numpy as np
import torch

from tbsv6.evaluation.run import _numpy_float


def test_numpy_float_converts_bfloat16_to_float32() -> None:
    tensor = torch.tensor([0.25, 0.75], dtype=torch.bfloat16)

    converted = _numpy_float(tensor)

    assert converted.dtype == np.float32
    np.testing.assert_allclose(converted, np.asarray([0.25, 0.75], dtype=np.float32))
