from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from collections.abc import Iterable, Mapping
from typing import Any


EXPECTED_VARIANTS: dict[str, dict[str, Any]] = {
    "flat_multitask_independent": {
        "semalign.semantic_head_mode": "independent",
        "semalign.use_clinical_quality_gate": False,
        "semalign.use_confounder_gate": False,
        "semalign.use_diagnosis_prototypes": False,
        "semalign.use_topk_case_evidence": False,
        "semalign.losses.dec": 0.0,
    },
    "hierarchical_independent_heads": {
        "semalign.semantic_head_mode": "independent",
        "semalign.use_clinical_quality_gate": True,
        "semalign.use_confounder_gate": True,
        "semalign.use_diagnosis_prototypes": False,
        "semalign.use_topk_case_evidence": True,
        "semalign.losses.dec": 0.0,
    },
    "hierarchical_learned_prototypes": {
        "semalign.semantic_head_mode": "prototype",
        "semalign.use_clinical_quality_gate": True,
        "semalign.use_confounder_gate": True,
        "semalign.use_diagnosis_prototypes": True,
        "semalign.use_topk_case_evidence": True,
        "semalign.losses.dec": 0.0,
    },
    "hierarchical_learned_prototypes_dec": {
        "semalign.semantic_head_mode": "prototype",
        "semalign.use_clinical_quality_gate": True,
        "semalign.use_confounder_gate": True,
        "semalign.use_diagnosis_prototypes": True,
        "semalign.use_topk_case_evidence": True,
        "semalign.losses.dec": 0.25,
    },
}

ALLOWED_VARIANT_PATHS = frozenset(
    {
        "experiment.id",
        "experiment.label",
        "semalign.semantic_head_mode",
        "semalign.use_clinical_quality_gate",
        "semalign.use_confounder_gate",
        "semalign.use_diagnosis_prototypes",
        "semalign.use_topk_case_evidence",
        "semalign.losses.dec",
    }
)

DIRECT_LOSS_NAMES = (
    "diagnosis",
    "binary",
    "positive_subtype",
    "roi_diagnosis",
    "phenotype",
    "evidence",
    "confounder",
    "clinical_ranker",
    "ordinal",
    "domain_adversarial",
)

SAFETY_INVARIANTS: dict[str, Any] = {
    "experiment.protocol": "equal_supervision_historical_semantic_stage_v1",
    "experiment.role": "historical_semantic_stage_controlled_comparison",
    "experiment.config_resolution": "full_config_no_override",
    "data.split_manifest": "data/processed/manifests/splits.jsonl",
    "data.roi_manifest": "data/processed/rois/roi_manifest.jsonl",
    "semalign.initial_checkpoint": None,
    "semalign.pretrained": True,
    "semalign.use_doctor_feedback": False,
    "semalign.doctor_ranker_pretrain_epochs": 0,
    "semalign.doctor_replay_weight": 0.0,
    "semalign.doctor_confounder_replay_weight": 0.0,
    "semalign.doctor_roi_diagnosis_replay_weight": 0.0,
    "semalign.reset_seed_after_model_init": True,
    "semalign.semantic_pretrain_epochs": 5,
    "semalign.semantic_pretrain_roi_count": 4,
    "semalign.case_prototype_weight": 0.0,
    "semalign.use_grade_specialists": False,
    "semalign.losses.prototype": 0.0,
    "semalign.selection_metric": "group_positive_mil_balanced_accuracy",
    "semalign.evaluation_checkpoint": "best",
    "semalign.save_last_checkpoint": False,
    "semalign.group_conflict_policy": "exclude",
    "evaluation.comparison_probability": "unadjusted",
    "evaluation.tta_views": 1,
    "evaluation.historical_test_evaluated_after_freeze": True,
}


def _flatten(value: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, Mapping):
            flat.update(_flatten(item, path))
        else:
            flat[path] = item
    return flat


def _stable_hash(flat: Mapping[str, Any]) -> str:
    encoded = json.dumps(flat, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_equal_key_sets(flattened: Mapping[str, Mapping[str, Any]]) -> None:
    reference_id = next(iter(EXPECTED_VARIANTS))
    reference_keys = set(flattened[reference_id])
    for variant_id, flat in flattened.items():
        missing = sorted(reference_keys - set(flat))
        extra = sorted(set(flat) - reference_keys)
        if missing or extra:
            raise ValueError(
                f"{variant_id} is not fully expanded like {reference_id}: "
                f"missing={missing}, extra={extra}"
            )


def audit_equal_supervision_configs(
    configs: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate that four resolved configs differ only by pre-registered mechanisms.

    This audit checks protocol/config equality. Dataset label-exposure counts and file
    hashes must additionally be produced on the server where the manifests exist.
    """
    indexed: dict[str, Mapping[str, Any]] = {}
    for config in configs:
        experiment = config.get("experiment")
        if not isinstance(experiment, Mapping) or not experiment.get("id"):
            raise ValueError("Every config must define experiment.id")
        variant_id = str(experiment["id"])
        if variant_id in indexed:
            raise ValueError(f"Duplicate equal-supervision variant: {variant_id}")
        indexed[variant_id] = config

    expected_ids = set(EXPECTED_VARIANTS)
    observed_ids = set(indexed)
    if observed_ids != expected_ids:
        raise ValueError(
            "Equal-supervision suite must contain exactly four variants: "
            f"missing={sorted(expected_ids - observed_ids)}, "
            f"unexpected={sorted(observed_ids - expected_ids)}"
        )

    flattened = {variant_id: _flatten(indexed[variant_id]) for variant_id in EXPECTED_VARIANTS}
    _require_equal_key_sets(flattened)

    for variant_id, expected in EXPECTED_VARIANTS.items():
        flat = flattened[variant_id]
        for path, value in expected.items():
            if flat.get(path) != value:
                raise ValueError(
                    f"{variant_id} has invalid {path}: {flat.get(path)!r} != {value!r}"
                )
        for path, value in SAFETY_INVARIANTS.items():
            if flat.get(path) != value:
                raise ValueError(
                    f"{variant_id} violates protocol invariant {path}: "
                    f"{flat.get(path)!r} != {value!r}"
                )

    reference_id = next(iter(EXPECTED_VARIANTS))
    reference = flattened[reference_id]
    differences: dict[str, dict[str, dict[str, Any]]] = {}
    for variant_id, flat in flattened.items():
        current: dict[str, dict[str, Any]] = {}
        for path in sorted(reference):
            if flat[path] != reference[path]:
                current[path] = {"reference": reference[path], "observed": flat[path]}
        unexpected = sorted(set(current) - ALLOWED_VARIANT_PATHS)
        if unexpected:
            raise ValueError(
                f"{variant_id} changes non-registered protocol fields: {unexpected}"
            )
        differences[variant_id] = current

    direct_loss_weights = {
        name: reference[f"semalign.losses.{name}"] for name in DIRECT_LOSS_NAMES
    }
    invariant_payload = {
        path: value for path, value in reference.items() if path not in ALLOWED_VARIANT_PATHS
    }
    return {
        "status": "pass",
        "protocol": "equal_supervision_historical_semantic_stage_v1",
        "role": "historical_semantic_stage_controlled_comparison",
        "variant_order": list(EXPECTED_VARIANTS),
        "allowed_variant_paths": sorted(ALLOWED_VARIANT_PATHS),
        "differences_from_flat_reference": differences,
        "direct_loss_weights": direct_loss_weights,
        "common_protocol_sha256": _stable_hash(invariant_payload),
        "limitations": [
            "This audit compares resolved YAML values, not manifest contents.",
            "Server preflight must also verify split/ROI hashes and per-task valid-label counts.",
        ],
    }


def resolve_seed_suite(
    configs: Iterable[Mapping[str, Any]], seed: int
) -> list[dict[str, Any]]:
    """Clone and re-audit a complete four-variant suite for one matched seed."""
    if isinstance(seed, bool) or int(seed) <= 0:
        raise ValueError("seed must be a positive integer")
    resolved: list[dict[str, Any]] = []
    for config in configs:
        cloned = deepcopy(dict(config))
        cloned["seed"] = int(seed)
        resolved.append(cloned)
    audit_equal_supervision_configs(resolved)
    return resolved
