from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.cache_unicas_features import (
    _cache_lock,
    _completed_metadata,
    _prepare_output_dir,
    _validate_existing_split,
)
from scripts.check_unicas_integration import audit_configs
from scripts.run_mil_baseline import _validate_unicas_cache_set
from tbsv6.config import load_yaml
from tbsv6.models.unicas import (
    UNICAS_FEATURE_DIMENSION,
    build_cache_identity,
    build_unicas_encoder,
    canonical_sha256,
    official_unicas_parameters,
    sha256_file,
    unicas_transform_fingerprint,
    unicas_transform_spec,
    validate_unicas_comparison_config,
)


ROOT = Path(__file__).resolve().parents[1]


def _configured_unicas() -> dict:
    comparison = load_yaml(ROOT / "configs" / "mil_comparison_unicas.yaml")
    comparison["feature_encoder"]["expected_weight_sha256"] = "a" * 64
    return comparison


@pytest.mark.parametrize(
    "script_name", ["check_unicas_integration.py", "cache_unicas_features.py"]
)
def test_unicas_script_help_uses_current_checkout_from_arbitrary_cwd(
    tmp_path: Path, script_name: str
) -> None:
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script_name), "--help"],
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_unicas_architecture_and_transform_are_locked() -> None:
    params = official_unicas_parameters()
    assert params["img_size"] == 224
    assert params["embed_dim"] == 1024
    assert params["patch_size"] == 16
    assert params["depth"] == 24
    assert unicas_transform_spec()["resize_size"] == [224, 224]
    assert len(unicas_transform_fingerprint()) == 64


def test_unicas_config_locks_conv_mil_and_shared_training_protocol() -> None:
    baseline = load_yaml(ROOT / "configs" / "mil_comparison.yaml")
    unicas = load_yaml(ROOT / "configs" / "mil_comparison_unicas.yaml")
    result = audit_configs(baseline, unicas, require_weight=False)
    assert result["all_static_checks_pass"]
    assert result["mil_field_mismatches"] == {}
    assert unicas["models"] == ["conv_mil"]


def test_unicas_exploratory_multi_aggregator_protocol_is_explicit() -> None:
    comparison = load_yaml(
        ROOT / "configs" / "mil_comparison_unicas_multi_aggregator.yaml"
    )
    validate_unicas_comparison_config(comparison, require_weight_sha256=True)
    assert comparison["aggregation_protocol"] == "exploratory_multi_aggregator"
    assert comparison["models"] == [
        "mean_mil",
        "abmil",
        "clam",
        "conv_mil",
        "transformer_mil",
    ]


def test_unicas_rejects_unregistered_model_sweep() -> None:
    comparison = _configured_unicas()
    comparison["models"] = ["mean_mil", "conv_mil"]
    with pytest.raises(ValueError, match="models"):
        validate_unicas_comparison_config(comparison, require_weight_sha256=True)


def test_unicas_config_rejects_convnext_or_256_input() -> None:
    comparison = _configured_unicas()
    comparison["backbone"] = "convnextv2_tiny.fcmae_ft_in22k_in1k"
    comparison["roi_size"] = 256
    with pytest.raises(ValueError, match="backbone.*roi_size"):
        validate_unicas_comparison_config(comparison, require_weight_sha256=True)


def test_cache_identity_changes_with_weight_hash_and_locks_directory(
    tmp_path: Path,
) -> None:
    first = build_cache_identity("1" * 64)
    second = build_cache_identity("2" * 64)
    assert first["backbone"] == second["backbone"]
    assert first["identity_schema_version"] == "mil_feature_cache_identity.v2"
    assert len(first["architecture_fingerprint"]) == 64
    assert canonical_sha256(first) != canonical_sha256(second)
    cache_dir = tmp_path / "cache"
    first_lock = {"cache_identity": first}
    _prepare_output_dir(cache_dir, first_lock)
    assert json.loads((cache_dir / "cache_identity.json").read_text()) == first_lock
    with pytest.raises(RuntimeError, match="different identity"):
        _prepare_output_dir(cache_dir, {"cache_identity": second})


def test_completed_cache_rerun_preserves_load_report_and_metadata(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    lock = {"cache_identity": build_cache_identity("3" * 64)}
    rows = []
    for split in ("train", "val", "test"):
        path = cache_dir / f"{split}.pt"
        path.write_bytes(f"synthetic-{split}".encode())
        rows.append({"split": split, "sha256": sha256_file(path)})
    metadata = {
        "cache_identity": lock,
        "encoder_load_report": {"missing_keys": [], "unexpected_keys": []},
        "caches": rows,
    }
    serialized = json.dumps(metadata, sort_keys=True)
    (cache_dir / "metadata.json").write_text(serialized)
    observed = _completed_metadata(
        cache_dir, lock, ["train", "val", "test"]
    )
    assert observed == metadata
    assert (cache_dir / "metadata.json").read_text() == serialized


def test_runner_rejects_convnext_cache_for_unicas() -> None:
    comparison = _configured_unicas()
    payload = {
        "split": "train",
        "backbone": "convnextv2_tiny.fcmae_ft_in22k_in1k",
        "features": torch.zeros(1, 1, UNICAS_FEATURE_DIMENSION),
        "feature_dimension": UNICAS_FEATURE_DIMENSION,
        "input_size": 224,
        "roi_manifest_sha256": "manifest",
    }
    datasets = {
        split: SimpleNamespace(payload={**payload, "split": split})
        for split in ("train", "val", "test")
    }
    with pytest.raises(ValueError, match="incompatible"):
        _validate_unicas_cache_set(datasets, comparison)


def test_runner_accepts_only_consistent_unicas_identity() -> None:
    comparison = _configured_unicas()
    identity = build_cache_identity("a" * 64)
    payload = {
        "backbone": comparison["backbone"],
        "features": torch.zeros(1, 1, UNICAS_FEATURE_DIMENSION),
        "feature_dimension": UNICAS_FEATURE_DIMENSION,
        "input_size": 224,
        "roi_manifest_sha256": "same-manifest",
        "cache_identity": identity,
        "cache_identity_sha256": canonical_sha256(identity),
        "weight_sha256": "a" * 64,
        "transform_fingerprint": unicas_transform_fingerprint(),
        "encoder_load_report": {
            "weight_sha256": "a" * 64,
            "timm_version": "1.0.7",
            "architecture_parameters": official_unicas_parameters(),
            "missing_keys": [],
            "unexpected_keys": [],
        },
    }
    datasets = {
        split: SimpleNamespace(payload={**payload, "split": split})
        for split in ("train", "val", "test")
    }
    audit = _validate_unicas_cache_set(datasets, comparison)
    assert audit is not None
    assert audit["cache_identity"] == identity
    assert audit["roi_manifest_sha256"] == "same-manifest"


def test_partial_cache_resume_preserves_complete_metadata(tmp_path: Path) -> None:
    comparison = _configured_unicas()
    cache_lock = _cache_lock(comparison, "a" * 64, "1.0.7")
    roi_metadata = [[{"roi_key": "record::roi"}]]
    payload = {
        "split": "train",
        "backbone": comparison["backbone"],
        "features": torch.zeros(1, 1, UNICAS_FEATURE_DIMENSION),
        "mask": torch.ones(1, 1, dtype=torch.bool),
        "coordinates": torch.zeros(1, 1, 2),
        "targets": torch.zeros(1, dtype=torch.long),
        "record_ids": ["record"],
        "group_ids": ["group"],
        "datasets": ["dataset"],
        "feature_dimension": UNICAS_FEATURE_DIMENSION,
        "input_size": 224,
        "weight_sha256": "a" * 64,
        "cache_identity": cache_lock["cache_identity"],
        "cache_identity_sha256": cache_lock["cache_identity_sha256"],
        "transform_fingerprint": cache_lock["transform_fingerprint"],
        "roi_manifest_sha256": "manifest-sha",
        "roi_metadata": roi_metadata,
        "roi_metadata_sha256": canonical_sha256({"rows": roi_metadata}),
        "encoder_load_report": {
            "weight_sha256": "a" * 64,
            "timm_version": "1.0.7",
            "architecture_parameters": official_unicas_parameters(),
            "missing_keys": [],
            "unexpected_keys": [],
        },
    }
    # Match the cache implementation's digest (canonical JSON of the list).
    from tbsv6.data.roi_linkage import metadata_digest

    payload["roi_metadata_sha256"] = metadata_digest(roi_metadata)
    path = tmp_path / "train.pt"
    torch.save(payload, path)
    row, _ = _validate_existing_split(path, "train", cache_lock)
    assert row["records"] == 1
    assert row["valid_rois"] == 1
    assert row["roi_manifest_sha256"] == "manifest-sha"
    assert row["roi_metadata_sha256"] == payload["roi_metadata_sha256"]


def test_official_loader_verifies_hash_and_uses_raw_state_dict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "UniCAS.pth"
    torch.save({"weight": torch.tensor([3.0])}, checkpoint)

    class FakeVisionTransformer(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.kwargs = kwargs
            self.weight = torch.nn.Parameter(torch.zeros(1))

    fake_timm = SimpleNamespace(
        __version__="1.0.7",
        models=SimpleNamespace(VisionTransformer=FakeVisionTransformer),
        layers=SimpleNamespace(mlp=SimpleNamespace(GluMlp=object)),
    )
    monkeypatch.setitem(sys.modules, "timm", fake_timm)
    model, report = build_unicas_encoder(
        checkpoint,
        expected_weight_sha256=sha256_file(checkpoint),
    )
    torch.testing.assert_close(model.weight, torch.tensor([3.0]))
    assert report["missing_keys"] == []
    assert report["unexpected_keys"] == []
    assert model.kwargs["img_size"] == 224
    assert model.kwargs["embed_dim"] == 1024

    nested = tmp_path / "nested.pth"
    torch.save({"state_dict": {"weight": torch.tensor([3.0])}}, nested)
    with pytest.raises(TypeError, match="string-to-tensor"):
        build_unicas_encoder(nested, expected_weight_sha256=sha256_file(nested))

    incompatible = tmp_path / "incompatible.pth"
    torch.save({"other": torch.tensor([3.0])}, incompatible)
    with pytest.raises(RuntimeError, match="incompatible keys"):
        build_unicas_encoder(
            incompatible, expected_weight_sha256=sha256_file(incompatible)
        )
