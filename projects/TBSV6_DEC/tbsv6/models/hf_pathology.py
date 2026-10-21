from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any


SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
REGISTERED_MODELS = {
    "lunit_dino": {
        "repository_id": "1aurent/vit_small_patch8_224.lunit_dino",
        "revision": "c23bc01cfbe022bc1f2a8a9306125a07818e4eb4",
        "model_class": "timm.vit_small_patch8_224",
        "processor_class": "timm.data.create_transform",
        "weight_filename": "model.safetensors",
        "feature_dimension": 384,
        "input_size": 224,
        "transform_spec": {
            "input_size": [3, 224, 224],
            "interpolation": "bicubic",
            "crop_pct": 0.9,
            "crop_mode": "center",
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
    },
    "midnight": {
        "repository_id": "kaiko-ai/midnight",
        "revision": "adc6b15679c981cce6f9b018bbad09d16eeeda9f",
        "model_class": "transformers.AutoModel",
        "processor_class": "torchvision.transforms.v2.Compose",
        "weight_filename": "model.safetensors",
        "feature_dimension": 3072,
        "input_size": 224,
        "transform_spec": {
            "resize_shorter_edge": 224,
            "center_crop": [224, 224],
            "convert_rgb": True,
            "to_tensor_scale": "uint8_to_float_0_1",
            "normalize_mean": [0.5, 0.5, 0.5],
            "normalize_std": [0.5, 0.5, 0.5],
            "interpolation": "bicubic",
        },
    },
    "phikon_v2": {
        "repository_id": "owkin/phikon-v2",
        "revision": "2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd",
        "model_class": "transformers.AutoModel",
        "processor_class": "transformers.AutoImageProcessor",
        "weight_filename": "model.safetensors",
        "feature_dimension": 1024,
        "input_size": 224,
    },
    "plip": {
        "repository_id": "vinid/plip",
        "revision": "67ade53ddd32195868f422585f72698ef5d15094",
        "model_class": "transformers.CLIPModel",
        "processor_class": "transformers.CLIPImageProcessor",
        "weight_filename": "pytorch_model.bin",
        "feature_dimension": 512,
        "input_size": 224,
    },
}


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Mapping[str, Any]) -> str:
    serialized = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def validate_hf_pathology_config(
    comparison: Mapping[str, Any], *, require_hashes: bool
) -> dict[str, Any]:
    encoder = comparison.get("feature_encoder")
    if not isinstance(encoder, Mapping):
        raise ValueError("Hugging Face pathology config requires feature_encoder")
    if encoder.get("provider") != "huggingface_official":
        raise ValueError("feature_encoder.provider must be huggingface_official")
    kind = str(encoder.get("kind", ""))
    if kind not in REGISTERED_MODELS:
        raise ValueError(f"Unregistered pathology foundation model: {kind!r}")
    registered = REGISTERED_MODELS[kind]
    exact = {
        "repository_id": registered["repository_id"],
        "revision": registered["revision"],
        "model_class": registered["model_class"],
        "processor_class": registered["processor_class"],
        "weight_filename": registered["weight_filename"],
        "output_dimension": registered["feature_dimension"],
        "input_size": registered["input_size"],
    }
    errors = [
        f"{name} must be {expected!r}, got {encoder.get(name)!r}"
        for name, expected in exact.items()
        if encoder.get(name) != expected
    ]
    if comparison.get("models") != ["conv_mil"]:
        errors.append("models must be ['conv_mil'] to isolate the encoder comparison")
    if comparison.get("seeds") != [260830, 260831, 260832]:
        errors.append("seeds must be [260830, 260831, 260832]")
    if int(comparison.get("roi_size", 0)) != int(registered["input_size"]):
        errors.append("roi_size differs from the registered input size")
    if require_hashes:
        hash_fields = ["expected_weight_sha256", "expected_config_sha256"]
        hash_fields.append(
            "expected_transform_sha256"
            if "transform_spec" in registered
            else "expected_processor_sha256"
        )
        for field in hash_fields:
            value = str(encoder.get(field, "")).lower()
            if not SHA256_PATTERN.fullmatch(value):
                errors.append(f"{field} must be a verified SHA-256")
    if errors:
        raise ValueError("Invalid Hugging Face pathology config: " + "; ".join(errors))
    return dict(registered)


def build_cache_identity(comparison: Mapping[str, Any]) -> dict[str, Any]:
    registered = validate_hf_pathology_config(comparison, require_hashes=True)
    encoder = comparison["feature_encoder"]
    return {
        "identity_schema_version": "hf_pathology_feature_cache.v2",
        "provider": "huggingface_official",
        "kind": str(encoder["kind"]),
        "repository_id": registered["repository_id"],
        "revision": registered["revision"],
        "model_class": registered["model_class"],
        "processor_class": registered["processor_class"],
        "feature_dimension": registered["feature_dimension"],
        "input_size": registered["input_size"],
        "weight_sha256": str(encoder["expected_weight_sha256"]).lower(),
        "config_sha256": str(encoder["expected_config_sha256"]).lower(),
        "processor_sha256": str(
            encoder.get("expected_processor_sha256")
            or encoder.get("expected_transform_sha256")
        ).lower(),
        "transform_spec": registered.get("transform_spec"),
    }


def verify_local_snapshot(
    comparison: Mapping[str, Any], model_dir: str | Path
) -> dict[str, Any]:
    registered = validate_hf_pathology_config(comparison, require_hashes=True)
    encoder = comparison["feature_encoder"]
    root = Path(model_dir)
    paths: dict[str, Path] = {
        "weight": root / str(registered["weight_filename"]),
        "config": root / "config.json",
    }
    if "transform_spec" not in registered:
        paths["processor"] = root / "preprocessor_config.json"
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete official model snapshot: {missing}")
    observed = {name: file_sha256(path) for name, path in paths.items()}
    expected: dict[str, str] = {
        "weight": str(encoder["expected_weight_sha256"]).lower(),
        "config": str(encoder["expected_config_sha256"]).lower(),
    }
    if "transform_spec" in registered:
        transform_sha = canonical_sha256(registered["transform_spec"])
        configured_sha = str(encoder["expected_transform_sha256"]).lower()
        if transform_sha != configured_sha:
            raise ValueError(
                "Registered deterministic transform SHA mismatch: "
                f"observed={transform_sha}, configured={configured_sha}"
            )
        observed["processor"] = transform_sha
        expected["processor"] = configured_sha
    else:
        expected["processor"] = str(encoder["expected_processor_sha256"]).lower()
    if observed != expected:
        raise ValueError(f"Official model snapshot SHA mismatch: {observed}")
    return {
        "model_dir": str(root.resolve()),
        "files": {name: str(path.resolve()) for name, path in paths.items()},
        "sha256": observed,
        "registered": registered,
    }
