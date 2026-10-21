from __future__ import annotations

import functools
import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch


UNICAS_BACKBONE = "unicas_vit_large_patch16_224"
UNICAS_INPUT_SIZE = 224
UNICAS_FEATURE_DIMENSION = 1024
# UniCAS declares timm==1.0.5, but neither PyPI nor the official timm tag
# registry contains that release. Use the first published successor and bind
# the exact architecture/load report into every cache identity.
UNICAS_OFFICIAL_TIMM_VERSION = "1.0.7"
UNICAS_SOURCE_REPOSITORY = "https://github.com/peter-fei/UniCAS"
UNICAS_SOURCE_REVISION = "523c005648def2f59edfc032b8113f2951082f3a"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
UNICAS_SINGLE_AGGREGATOR = ["conv_mil"]
UNICAS_EXPLORATORY_AGGREGATORS = [
    "mean_mil",
    "abmil",
    "clam",
    "conv_mil",
    "transformer_mil",
]


def sha256_file(path: str | Path) -> str:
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


def official_unicas_parameters() -> dict[str, Any]:
    """Return the serializable part of the architecture published by UniCAS."""
    return {
        "patch_size": 16,
        "embed_dim": UNICAS_FEATURE_DIMENSION,
        "depth": 24,
        "num_heads": 16,
        "init_values": 1e-5,
        "mlp_ratio": 2.671875 * 2,
        "mlp_layer": "timm.layers.mlp.GluMlp(gate_last=False)",
        "act_layer": "torch.nn.SiLU",
        "no_embed_class": False,
        "img_size": UNICAS_INPUT_SIZE,
        "num_classes": 0,
        "in_chans": 3,
    }


def unicas_transform_spec() -> dict[str, Any]:
    """Exact deterministic transform used by ROIBagDataset for UniCAS caching."""
    return {
        "implementation": "tbsv6.data.datasets.image_tensor",
        "rgb_conversion": "PIL.Image.convert(RGB)",
        "resize_size": [UNICAS_INPUT_SIZE, UNICAS_INPUT_SIZE],
        "resize_interpolation": "cv2.INTER_AREA",
        "value_scale": "uint8_to_float32_div_255",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "layout": "CHW",
        "augmentation": False,
    }


def unicas_transform_fingerprint() -> str:
    return canonical_sha256(unicas_transform_spec())


def build_cache_identity(weight_sha256: str) -> dict[str, str]:
    normalized = str(weight_sha256).lower()
    if not SHA256_PATTERN.fullmatch(normalized):
        raise ValueError("UniCAS weight SHA-256 must be 64 lowercase hexadecimal characters")
    return {
        "identity_schema_version": "mil_feature_cache_identity.v2",
        "backbone": UNICAS_BACKBONE,
        "weight_sha256": normalized,
        "architecture_fingerprint": canonical_sha256(official_unicas_parameters()),
        "source_revision": UNICAS_SOURCE_REVISION,
        "timm_version": UNICAS_OFFICIAL_TIMM_VERSION,
        "transform_fingerprint": unicas_transform_fingerprint(),
    }


def validate_unicas_comparison_config(
    comparison: Mapping[str, Any], *, require_weight_sha256: bool
) -> None:
    errors: list[str] = []
    encoder = comparison.get("feature_encoder")
    if not isinstance(encoder, Mapping):
        raise ValueError("UniCAS comparison config requires a feature_encoder mapping")
    aggregation_protocol = str(
        comparison.get("aggregation_protocol", "fixed_conv_mil")
    )
    if aggregation_protocol == "fixed_conv_mil":
        expected_models = UNICAS_SINGLE_AGGREGATOR
    elif aggregation_protocol == "exploratory_multi_aggregator":
        expected_models = UNICAS_EXPLORATORY_AGGREGATORS
    else:
        errors.append(f"unregistered aggregation_protocol: {aggregation_protocol!r}")
        expected_models = None
    exact = {
        "backbone": (comparison.get("backbone"), UNICAS_BACKBONE),
        "pretrained": (comparison.get("pretrained"), True),
        "roi_size": (comparison.get("roi_size"), UNICAS_INPUT_SIZE),
        "models": (comparison.get("models"), expected_models),
        "seeds": (comparison.get("seeds"), [260830, 260831, 260832]),
        "group_aggregation": (
            comparison.get("group_aggregation"),
            "mean_probability",
        ),
        "group_conflict_policy": (
            comparison.get("group_conflict_policy"),
            "exclude",
        ),
        "provider": (encoder.get("provider"), "unicas_official"),
        "architecture": (
            encoder.get("architecture"),
            "timm.models.VisionTransformer",
        ),
        "source_repository": (
            encoder.get("source_repository"),
            UNICAS_SOURCE_REPOSITORY,
        ),
        "source_revision": (
            encoder.get("source_revision"),
            UNICAS_SOURCE_REVISION,
        ),
        "input_size": (encoder.get("input_size"), UNICAS_INPUT_SIZE),
        "output_dimension": (
            encoder.get("output_dimension"),
            UNICAS_FEATURE_DIMENSION,
        ),
        "expected_timm_version": (
            str(encoder.get("expected_timm_version")),
            UNICAS_OFFICIAL_TIMM_VERSION,
        ),
        "load_strict": (encoder.get("load_strict"), False),
        "reject_load_incompatibilities": (
            encoder.get("reject_load_incompatibilities"),
            True,
        ),
    }
    for name, (observed, expected) in exact.items():
        if observed != expected:
            errors.append(f"{name} must be {expected!r}, got {observed!r}")
    if encoder.get("transform") != unicas_transform_spec():
        errors.append("feature_encoder.transform differs from the locked UniCAS transform")
    if int(comparison.get("feature_batch_size", 0)) < 1:
        errors.append("feature_batch_size must be positive")
    if int(comparison.get("encoder_microbatch_size", 0)) < 1:
        errors.append("encoder_microbatch_size must be positive")
    expected_sha = str(encoder.get("expected_weight_sha256", "")).lower()
    if require_weight_sha256 and not SHA256_PATTERN.fullmatch(expected_sha):
        errors.append(
            "feature_encoder.expected_weight_sha256 must be replaced with the verified "
            "64-character SHA-256 before feature extraction"
        )
    if errors:
        raise ValueError("Invalid UniCAS comparison config: " + "; ".join(errors))


def build_unicas_encoder(
    checkpoint_path: str | Path,
    *,
    expected_weight_sha256: str,
    expected_timm_version: str = UNICAS_OFFICIAL_TIMM_VERSION,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Build the official UniCAS ViT and load a trusted raw state-dict checkpoint."""
    import timm

    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"UniCAS checkpoint does not exist: {path}")
    actual_sha256 = sha256_file(path)
    if actual_sha256 != str(expected_weight_sha256).lower():
        raise ValueError(
            "UniCAS checkpoint SHA-256 mismatch: "
            f"expected {expected_weight_sha256}, observed {actual_sha256}"
        )
    if str(timm.__version__) != str(expected_timm_version):
        raise RuntimeError(
            "UniCAS must be extracted in the locked official timm environment: "
            f"expected {expected_timm_version}, observed {timm.__version__}"
        )
    params = official_unicas_parameters()
    model = timm.models.VisionTransformer(
        patch_size=params["patch_size"],
        embed_dim=params["embed_dim"],
        depth=params["depth"],
        num_heads=params["num_heads"],
        init_values=params["init_values"],
        mlp_ratio=params["mlp_ratio"],
        mlp_layer=functools.partial(timm.layers.mlp.GluMlp, gate_last=False),
        act_layer=torch.nn.SiLU,
        no_embed_class=params["no_embed_class"],
        img_size=params["img_size"],
        num_classes=params["num_classes"],
        in_chans=params["in_chans"],
    )
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        safe_weights_only = True
    except TypeError:  # PyTorch 2.0.1 is the version named by the official project.
        state = torch.load(path, map_location="cpu")
        safe_weights_only = False
    if not isinstance(state, Mapping) or not state:
        raise TypeError("Official UniCAS checkpoint is assumed to be a non-empty raw state dict")
    if not all(isinstance(name, str) and torch.is_tensor(value) for name, value in state.items()):
        raise TypeError("Official UniCAS checkpoint must contain only string-to-tensor entries")
    incompatible = model.load_state_dict(state, strict=False)
    missing_keys = list(incompatible.missing_keys)
    unexpected_keys = list(incompatible.unexpected_keys)
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            "UniCAS strict=False load produced incompatible keys; inspect the official "
            f"checkpoint before proceeding (missing={missing_keys}, unexpected={unexpected_keys})"
        )
    load_report = {
        "checkpoint_path": str(path.resolve()),
        "weight_sha256": actual_sha256,
        "timm_version": str(timm.__version__),
        "torch_version": str(torch.__version__),
        "weights_only_load": safe_weights_only,
        "load_strict": False,
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "architecture_parameters": params,
    }
    return model, load_report
