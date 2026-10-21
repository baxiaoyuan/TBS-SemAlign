from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any


SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Mapping[str, Any]) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def validate_moozy_config(comparison: Mapping[str, Any]) -> dict[str, Any]:
    encoder = comparison.get("feature_encoder")
    if not isinstance(encoder, Mapping) or encoder.get("provider") != "moozy_official":
        raise ValueError("MOOZY config requires feature_encoder.provider=moozy_official")
    expected = {
        "repository_id": "AtlasAnalyticsLab/MOOZY",
        "revision": "cb117d58a03e19c82b13f34e386397d3042c84f4",
        "package_version": "0.1.1",
        "patch_repository_id": "1aurent/vit_small_patch8_224.lunit_dino",
        "patch_revision": "c23bc01cfbe022bc1f2a8a9306125a07818e4eb4",
        "output_dimension": 768,
        "adaptation": "selected_roi_record_as_slide_group_as_case_v1",
    }
    errors = [
        f"{name} must be {value!r}, got {encoder.get(name)!r}"
        for name, value in expected.items()
        if encoder.get(name) != value
    ]
    for name in (
        "expected_weight_sha256",
        "expected_package_sha256",
        "expected_patch_weight_sha256",
        "expected_patch_config_sha256",
    ):
        if not SHA256_PATTERN.fullmatch(str(encoder.get(name, "")).lower()):
            errors.append(f"{name} must be a verified SHA-256")
    if comparison.get("models") != ["frozen_mlp"]:
        errors.append("models must be ['frozen_mlp'] for the native MOOZY embedding probe")
    if comparison.get("seeds") != [260830, 260831, 260832]:
        errors.append("seeds must be [260830, 260831, 260832]")
    if errors:
        raise ValueError("Invalid MOOZY comparison config: " + "; ".join(errors))
    return dict(expected)


def build_cache_identity(comparison: Mapping[str, Any]) -> dict[str, Any]:
    registered = validate_moozy_config(comparison)
    encoder = comparison["feature_encoder"]
    return {
        "identity_schema_version": "moozy_case_feature_cache.v1",
        "provider": "moozy_official",
        **registered,
        "weight_sha256": str(encoder["expected_weight_sha256"]).lower(),
        "package_sha256": str(encoder["expected_package_sha256"]).lower(),
        "patch_weight_sha256": str(encoder["expected_patch_weight_sha256"]).lower(),
        "patch_config_sha256": str(encoder["expected_patch_config_sha256"]).lower(),
        "geometry": {
            "coordinates": "normalized_roi_centers_scaled_by_sqrt_valid_roi_count",
            "patch_size": 1.0,
        },
    }


def verify_moozy_files(comparison: Mapping[str, Any]) -> dict[str, str]:
    validate_moozy_config(comparison)
    encoder = comparison["feature_encoder"]
    paths = {
        "weight": Path(str(encoder["weight_path"])),
        "package": Path(str(encoder["package_path"])),
        "patch_weight": Path(str(encoder["patch_weight_path"])),
        "patch_config": Path(str(encoder["patch_config_path"])),
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    observed = {name: file_sha256(path) for name, path in paths.items()}
    expected = {
        "weight": str(encoder["expected_weight_sha256"]),
        "package": str(encoder["expected_package_sha256"]),
        "patch_weight": str(encoder["expected_patch_weight_sha256"]),
        "patch_config": str(encoder["expected_patch_config_sha256"]),
    }
    if observed != expected:
        raise ValueError(f"MOOZY official file SHA mismatch: {observed}")
    return observed
