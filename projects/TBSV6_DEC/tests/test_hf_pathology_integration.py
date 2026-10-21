from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scripts.run_mil_baseline import CachedBagDataset, _validate_hf_pathology_cache_set
from tbsv6.config import load_yaml
from tbsv6.models.hf_pathology import (
    build_cache_identity,
    canonical_sha256,
    validate_hf_pathology_config,
)


ROOT = Path(__file__).resolve().parents[1]


def _config(name: str) -> dict:
    value = load_yaml(ROOT / "configs" / name)
    value["feature_encoder"]["expected_weight_sha256"] = "1" * 64
    value["feature_encoder"]["expected_config_sha256"] = "2" * 64
    if "expected_transform_sha256" in value["feature_encoder"]:
        value["feature_encoder"]["expected_transform_sha256"] = canonical_sha256(
            value["feature_encoder"].get(
                "transform_spec",
                {
                    "resize_shorter_edge": 224,
                    "center_crop": [224, 224],
                    "convert_rgb": True,
                    "to_tensor_scale": "uint8_to_float_0_1",
                    "normalize_mean": [0.5, 0.5, 0.5],
                    "normalize_std": [0.5, 0.5, 0.5],
                    "interpolation": "bicubic",
                },
            )
        )
    else:
        value["feature_encoder"]["expected_processor_sha256"] = "3" * 64
    return value


@pytest.mark.parametrize(
    ("filename", "kind", "dimension"),
    [
        ("mil_comparison_midnight.yaml", "midnight", 3072),
        ("mil_comparison_phikon_v2.yaml", "phikon_v2", 1024),
        ("mil_comparison_plip.yaml", "plip", 512),
    ],
)
def test_registered_official_models(filename: str, kind: str, dimension: int) -> None:
    config = _config(filename)
    registered = validate_hf_pathology_config(config, require_hashes=True)
    assert registered["feature_dimension"] == dimension
    assert build_cache_identity(config)["kind"] == kind


def test_foundation_comparison_rejects_model_sweep() -> None:
    config = _config("mil_comparison_plip.yaml")
    config["models"] = ["mean_mil", "conv_mil"]
    with pytest.raises(ValueError, match="isolate the encoder"):
        validate_hf_pathology_config(config, require_hashes=True)


def test_runner_rejects_wrong_cache_identity(tmp_path: Path) -> None:
    config = _config("mil_comparison_plip.yaml")
    identity = build_cache_identity(config)
    payload = {
        "features": torch.zeros(1, 1, 512),
        "mask": torch.ones(1, 1, dtype=torch.bool),
        "coordinates": torch.zeros(1, 1, 2),
        "targets": torch.zeros(1, dtype=torch.long),
        "record_ids": ["record"],
        "group_ids": ["group"],
        "datasets": ["source"],
        "feature_dimension": 512,
        "backbone": config["backbone"],
        "cache_identity": identity,
        "cache_identity_sha256": "wrong",
        "weight_sha256": identity["weight_sha256"],
        "transform_fingerprint": identity["processor_sha256"],
        "roi_manifest_sha256": "manifest",
    }
    datasets = {}
    for split in ("train", "val", "test"):
        path = tmp_path / f"{split}.pt"
        torch.save({**payload, "split": split}, path)
        datasets[split] = CachedBagDataset(path)
    with pytest.raises(ValueError, match="identity"):
        _validate_hf_pathology_cache_set(datasets, config)
    assert canonical_sha256(identity) != "wrong"
