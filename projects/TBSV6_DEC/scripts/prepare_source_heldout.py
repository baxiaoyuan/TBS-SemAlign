#!/usr/bin/env python3
"""Freeze and optionally materialize fixed-feature source-held-out folds.

This script is intentionally separate from model training. It may inspect cache
metadata and labels to establish feasibility, but it never constructs, selects,
or evaluates a model. Eligible folds are written into three physical cache
files so that the training process need not open held-out features before its
checkpoint has been selected and frozen on validation data.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import torch

from tbsv6.config import load_yaml
from tbsv6.constants import DIAGNOSES
from tbsv6.data.roi_linkage import ROI_LINKAGE_SCHEMA_VERSION, metadata_digest
from tbsv6.evaluation.source_heldout import (
    ELIGIBLE_STATUS,
    PROTOCOL_DISPLAY_NAME,
    PROTOCOL_ROLE,
    CachedRecord,
    build_fold_plan,
    canonical_json_digest,
    code_bundle,
    file_sha256,
)
from tbsv6.io import atomic_write_json


REQUIRED_CACHE_FIELDS = (
    "features",
    "mask",
    "coordinates",
    "targets",
    "record_ids",
    "group_ids",
    "datasets",
    "roi_metadata",
)
TENSOR_FIELDS = ("features", "mask", "coordinates", "targets")
ALIGNED_LIST_FIELDS = ("record_ids", "group_ids", "datasets", "roi_metadata")
SHARED_CACHE_FIELDS = (
    "cache_schema_version",
    "backbone",
    "pretrained",
    "feature_dimension",
    "timm_version",
    "deterministic_preprocessing",
    "roi_manifest_path",
    "roi_manifest_sha256",
)
REQUIRED_CACHE_SPLITS = ("train", "val", "test")


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _source_slug(source: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(source)).strip("._")
    if not value:
        raise ValueError(f"Cannot construct an output directory for source {source!r}")
    return value


def _cache_path(cache_dir: Path, split: str) -> Path:
    path = cache_dir / f"{split}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Required source cache does not exist: {path}")
    return path.resolve()


def _inventory(cache_dir: Path, splits: list[str]) -> dict[str, Any]:
    rows = []
    for split in splits:
        path = cache_dir / f"{split}.pt"
        if not path.is_file():
            rows.append(
                {
                    "split": split,
                    "path": str(path.resolve()),
                    "status": "missing",
                    "ready": False,
                }
            )
            continue
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            schema = int(payload.get("cache_schema_version", 0))
            required = all(field in payload for field in REQUIRED_CACHE_FIELDS)
            rows.append(
                {
                    "split": split,
                    "path": str(path.resolve()),
                    "status": "ready" if schema == 2 and required else "incompatible",
                    "ready": schema == 2 and required,
                    "cache_schema_version": schema,
                    "has_datasets": "datasets" in payload,
                    "has_roi_metadata": "roi_metadata" in payload,
                    "records": int(len(payload.get("record_ids", []))),
                    "bytes": int(path.stat().st_size),
                    "sha256": file_sha256(path),
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "split": split,
                    "path": str(path.resolve()),
                    "status": "unreadable",
                    "ready": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    ready = all(row["ready"] for row in rows)
    regeneration_splits = [str(row["split"]) for row in rows if not row["ready"]]
    existing_incompatible = any(
        row["status"] in {"incompatible", "unreadable"} for row in rows
    )
    regeneration_output = (
        cache_dir.parent / "source_heldout_feature_cache_v2"
        if existing_incompatible
        else cache_dir
    )
    return {
        "protocol_role": PROTOCOL_ROLE,
        "cache_dir": str(cache_dir.resolve()),
        "splits": rows,
        "all_schema_v2_inputs_ready": ready,
        "model_training_permitted": ready,
        "safe_regeneration_command": None
        if ready
        else [
            sys.executable,
            "-u",
            str(REPOSITORY_ROOT / "scripts" / "cache_mil_features.py"),
            "--base-config",
            str(REPOSITORY_ROOT / "configs" / "train.yaml"),
            "--comparison-config",
            str(REPOSITORY_ROOT / "configs" / "mil_comparison.yaml"),
            "--output-dir",
            str(regeneration_output.resolve()),
            "--splits",
            *regeneration_splits,
        ],
        "regeneration_splits": regeneration_splits,
        "regeneration_requires_new_output_directory": existing_incompatible,
        "regeneration_starts_gpu_feature_extraction": True,
    }


def _linkage_digest(row: dict[str, Any]) -> str:
    value = dict(row)
    observed = str(value.pop("linkage_sha256", ""))
    expected = canonical_json_digest(value)
    if observed != expected:
        raise ValueError(
            "roi_metadata linkage_sha256 is invalid for "
            f"{row.get('record_id')!r}/{row.get('roi_id')!r}"
        )
    return expected


def _validate_cache(
    path: Path,
    *,
    split: str,
    expected_backbone: str,
    expected_pretrained: bool,
    expected_roi_count: int,
) -> tuple[dict[str, Any], dict[str, Any], list[CachedRecord]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Cache is not a mapping: {path}")
    missing = [name for name in REQUIRED_CACHE_FIELDS if name not in payload]
    if missing:
        raise ValueError(f"Cache {path} is missing required fields: {missing}")
    if int(payload.get("cache_schema_version", 0)) != ROI_LINKAGE_SCHEMA_VERSION:
        raise ValueError(
            f"Cache {path} must use schema v{ROI_LINKAGE_SCHEMA_VERSION}; "
            f"observed {payload.get('cache_schema_version')!r}"
        )
    if str(payload.get("backbone")) != str(expected_backbone):
        raise ValueError(f"Cache {path} uses an unexpected backbone")
    if bool(payload.get("pretrained")) != bool(expected_pretrained):
        raise ValueError(f"Cache {path} uses an unexpected pretrained setting")
    if not bool(payload.get("deterministic_preprocessing", False)):
        raise ValueError(f"Cache {path} is not marked deterministic_preprocessing")
    if str(payload.get("split")) != str(split):
        raise ValueError(
            f"Cache split metadata differs from its registered input: {path}, "
            f"expected={split!r}, observed={payload.get('split')!r}"
        )

    count = len(payload["targets"])
    if count == 0:
        raise ValueError(f"Cache is empty: {path}")
    for name in REQUIRED_CACHE_FIELDS:
        if len(payload[name]) != count:
            raise ValueError(f"Cache field {name!r} is not aligned in {path}")
    if payload["features"].ndim != 3:
        raise ValueError(f"features must have shape [record, roi, dimension]: {path}")
    if int(payload["features"].shape[1]) != int(expected_roi_count):
        raise ValueError(
            f"Cache {path} has {int(payload['features'].shape[1])} ROI slots; "
            f"expected {int(expected_roi_count)}"
        )
    if payload["mask"].ndim != 2 or tuple(payload["mask"].shape) != tuple(
        payload["features"].shape[:2]
    ):
        raise ValueError(f"mask is not aligned with features: {path}")
    if payload["coordinates"].ndim != 3 or tuple(
        payload["coordinates"].shape[:2]
    ) != tuple(payload["features"].shape[:2]):
        raise ValueError(f"coordinates are not aligned with features: {path}")
    if int(payload["feature_dimension"]) != int(payload["features"].shape[-1]):
        raise ValueError(f"feature_dimension does not match tensor shape: {path}")
    observed_metadata_digest = metadata_digest(payload["roi_metadata"])
    if str(payload.get("roi_metadata_sha256", "")) != observed_metadata_digest:
        raise ValueError(f"roi_metadata_sha256 is invalid: {path}")

    records: list[CachedRecord] = []
    valid_rois = 0
    for index in range(count):
        record_id = str(payload["record_ids"][index])
        group_id = str(payload["group_ids"][index])
        dataset = str(payload["datasets"][index])
        metadata = payload["roi_metadata"][index]
        if not isinstance(metadata, list):
            raise ValueError(f"roi_metadata[{index}] is not a list in {path}")
        valid = payload["mask"][index].bool()
        valid_count = len(metadata)
        if valid_count < 1:
            raise ValueError(f"Record {record_id!r} has no valid ROI slots in {path}")
        if valid_count > len(valid):
            raise ValueError(f"More ROI metadata rows than feature slots in {path}")
        if not bool(valid[:valid_count].all()) or bool(valid[valid_count:].any()):
            raise ValueError(
                f"mask and roi_metadata disagree for record {record_id!r} in {path}"
            )
        valid_rois += valid_count
        for row in metadata:
            if str(row.get("record_id")) != record_id:
                raise ValueError(f"ROI metadata record_id mismatch in {path}")
            if str(row.get("group_id")) != group_id:
                raise ValueError(f"ROI metadata group_id mismatch in {path}")
            if str(row.get("dataset")) != dataset:
                raise ValueError(f"ROI metadata dataset mismatch in {path}")
            _linkage_digest(row)
        records.append(
            CachedRecord(
                record_id=record_id,
                group_id=group_id,
                dataset=dataset,
                target=int(payload["targets"][index]),
                cache_id=str(split),
                cache_index=index,
                original_split=str(split),
            )
        )

    digest = file_sha256(path)
    audit = {
        "cache_id": str(split),
        "path": str(path),
        "sha256": digest,
        "bytes": int(path.stat().st_size),
        "records": count,
        "valid_rois": int(valid_rois),
        "cache_schema_version": int(payload["cache_schema_version"]),
        "roi_metadata_sha256": observed_metadata_digest,
        "roi_manifest_sha256": str(payload.get("roi_manifest_sha256", "")),
        "backbone": str(payload["backbone"]),
        "pretrained": bool(payload["pretrained"]),
        "feature_dimension": int(payload["feature_dimension"]),
        "all_checks_pass": True,
    }
    return payload, audit, records


def _assert_shared_cache_identity(payloads: dict[str, dict[str, Any]]) -> None:
    first_name = next(iter(payloads))
    first = payloads[first_name]
    for name, payload in payloads.items():
        for field in SHARED_CACHE_FIELDS:
            if payload.get(field) != first.get(field):
                raise ValueError(
                    f"Input cache {name!r} differs from {first_name!r} on {field!r}"
                )
        if tuple(payload["features"].shape[1:]) != tuple(first["features"].shape[1:]):
            raise ValueError(f"Input cache {name!r} has a different feature tensor shape")
        if tuple(payload["coordinates"].shape[1:]) != tuple(
            first["coordinates"].shape[1:]
        ):
            raise ValueError(f"Input cache {name!r} has a different coordinate shape")


def _resource_estimate(
    config: dict[str, Any],
    cache_audits: list[dict[str, Any]],
    eligible_fold_count: int,
) -> dict[str, Any]:
    models = list(config["models"])
    seeds = list(config["seeds"])
    runs = int(eligible_fold_count * len(models) * len(seeds))
    bounds = config["resource_estimate"]["gpu_minutes_per_run_range"]
    input_bytes = sum(int(row["bytes"]) for row in cache_audits)
    return {
        "planning_only_not_a_runtime_measurement": True,
        "eligible_folds": int(eligible_fold_count),
        "models_per_fold": len(models),
        "seeds_per_model": len(seeds),
        "total_training_runs": runs,
        "sequential_gpu_minutes_range": [
            float(runs * float(bounds[0])),
            float(runs * float(bounds[1])),
        ],
        "derived_cache_disk_upper_bound_bytes": int(input_bytes * eligible_fold_count),
        "input_cache_bytes": int(input_bytes),
        "recommended_gpu_concurrency": int(
            config["resource_estimate"].get("recommended_gpu_concurrency", 1)
        ),
        "run_artifact_disk_reserve_bytes": int(
            float(config["resource_estimate"]["run_artifact_disk_reserve_gb"])
            * (1024**3)
        ),
        "schema_v2_feature_cache_generation": {
            "needed_only_when_train_or_validation_v2_is_missing": True,
            "gpu_minutes_range": list(
                config["resource_estimate"]["schema_v2_feature_cache_gpu_minutes_range"]
            ),
            "expected_records_from_existing_v1_inventory": int(
                config["resource_estimate"]["schema_v2_feature_cache_expected_records"]
            ),
            "expected_valid_rois_from_existing_v1_inventory": int(
                config["resource_estimate"]["schema_v2_feature_cache_expected_valid_rois"]
            ),
            "recommended_disk_reserve_gb": float(
                config["resource_estimate"]["schema_v2_feature_cache_reserve_gb"]
            ),
        },
        "notes": (
            "Fixed-feature MIL heads only; run one eligible fold/model/seed pilot "
            "before scheduling the complete suite."
        ),
    }


def _load_and_plan(
    config_path: Path,
    cache_dir: Path,
    cache_splits: list[str],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    config = load_yaml(config_path)
    if str(config.get("protocol_role")) != PROTOCOL_ROLE:
        raise ValueError(
            f"Config protocol_role must be {PROTOCOL_ROLE!r}, "
            f"got {config.get('protocol_role')!r}"
        )
    if list(config.get("models", [])) != ["mean_mil", "clam", "conv_mil"]:
        raise ValueError("Registered models must be exactly mean_mil, clam, conv_mil")
    if list(config.get("seeds", [])) != [260830, 260831, 260832]:
        raise ValueError("Registered seeds must be exactly 260830, 260831, 260832")
    if list(config.get("class_names", [])) != list(DIAGNOSES):
        raise ValueError(f"class_names must be exactly {list(DIAGNOSES)}")

    payloads: dict[str, dict[str, Any]] = {}
    cache_audits = []
    records: list[CachedRecord] = []
    for split in cache_splits:
        path = _cache_path(cache_dir, split)
        payload, audit, rows = _validate_cache(
            path,
            split=split,
            expected_backbone=str(config["backbone"]),
            expected_pretrained=bool(config["pretrained"]),
            expected_roi_count=int(config["roi_count"]),
        )
        payloads[split] = payload
        cache_audits.append(audit)
        records.extend(rows)
    _assert_shared_cache_identity(payloads)

    fold_plan = build_fold_plan(
        records,
        expected_sources=config["expected_sources"],
        class_names=config["class_names"],
        validation_fraction=float(config["validation_fraction"]),
        split_seed=int(config["split_seed"]),
        minimum_train_groups_per_class=int(
            config["minimum_support"]["train_groups_per_class"]
        ),
        minimum_validation_groups_per_class=int(
            config["minimum_support"]["validation_groups_per_class"]
        ),
        minimum_heldout_groups_per_class=int(
            config["minimum_support"]["heldout_groups_per_class"]
        ),
    )
    eligible = sum(row["status"] == ELIGIBLE_STATUS for row in fold_plan["folds"])
    code = code_bundle(REPOSITORY_ROOT)
    plan = {
        "schema_version": 1,
        "protocol_role": PROTOCOL_ROLE,
        "protocol_display_name": PROTOCOL_DISPLAY_NAME,
        "claim_boundary": fold_plan["claim_boundary"],
        "no_end_to_end_external_validation_claim": True,
        "config_path": str(config_path.resolve()),
        "config_sha256": file_sha256(config_path),
        "code_bundle": code,
        "input_caches": cache_audits,
        "input_cache_set_sha256": canonical_json_digest(cache_audits),
        "fold_plan": fold_plan,
        "registered_models": list(config["models"]),
        "registered_seeds": [int(value) for value in config["seeds"]],
        "selection": {
            "split": "validation_from_non_heldout_sources_only",
            "metric": str(config["selection_metric"]),
            "heldout_used_for_model_or_epoch_selection": False,
        },
        "resource_estimate": _resource_estimate(config, cache_audits, eligible),
    }
    return plan, payloads, config


def _ensure_write_once(path: Path, value: dict[str, Any]) -> str:
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != value:
            raise RuntimeError(
                f"{path} already exists but differs from the current inputs; "
                "use a new output root"
            )
    else:
        atomic_write_json(path, value)
    return file_sha256(path)


def _record_locator(payloads: dict[str, dict[str, Any]]) -> dict[str, tuple[str, int]]:
    result: dict[str, tuple[str, int]] = {}
    for cache_id, payload in payloads.items():
        for index, record_id in enumerate(payload["record_ids"]):
            key = str(record_id)
            if key in result:
                raise ValueError(f"Duplicate record_id across input caches: {key!r}")
            result[key] = (cache_id, index)
    return result


def _materialize_cache(
    output: Path,
    *,
    payloads: dict[str, dict[str, Any]],
    record_ids: list[str],
    locator: dict[str, tuple[str, int]],
    derived_split: str,
    heldout_source: str,
    plan_sha256: str,
    fold_assignment_sha256: str,
    input_cache_audits: list[dict[str, Any]],
) -> dict[str, Any]:
    if not record_ids:
        raise ValueError(f"Cannot materialize an empty {derived_split} cache")
    selected = [locator[str(record_id)] for record_id in record_ids]
    first_payload = payloads[selected[0][0]]
    derived: dict[str, Any] = {
        field: first_payload.get(field) for field in SHARED_CACHE_FIELDS
    }
    for field in TENSOR_FIELDS:
        derived[field] = torch.cat(
            [payloads[cache_id][field][index : index + 1] for cache_id, index in selected],
            dim=0,
        )
    for field in ALIGNED_LIST_FIELDS:
        derived[field] = [
            payloads[cache_id][field][index] for cache_id, index in selected
        ]
    derived.update(
        {
            "split": derived_split,
            "derived_split": derived_split,
            "heldout_source": heldout_source,
            "protocol_role": PROTOCOL_ROLE,
            "protocol_display_name": PROTOCOL_DISPLAY_NAME,
            "protocol_plan_sha256": plan_sha256,
            "fold_assignment_sha256": fold_assignment_sha256,
            "source_cache_inputs": input_cache_audits,
            "source_cache_id_by_record": [value[0] for value in selected],
            "source_cache_index_by_record": [int(value[1]) for value in selected],
            "roi_metadata_sha256": metadata_digest(derived["roi_metadata"]),
        }
    )
    _atomic_torch_save(output, derived)
    return {
        "split": derived_split,
        "path": str(output.resolve()),
        "sha256": file_sha256(output),
        "bytes": int(output.stat().st_size),
        "records": len(record_ids),
        "groups": len(set(str(value) for value in derived["group_ids"])),
        "datasets": sorted(set(str(value) for value in derived["datasets"])),
        "roi_metadata_sha256": str(derived["roi_metadata_sha256"]),
        "cache_schema_version": int(derived["cache_schema_version"]),
    }


def _materialize_folds(
    plan: dict[str, Any],
    payloads: dict[str, dict[str, Any]],
    output_root: Path,
    plan_sha256: str,
) -> None:
    locator = _record_locator(payloads)
    for fold in plan["fold_plan"]["folds"]:
        source = str(fold["heldout_source"])
        directory = output_root / f"source_{_source_slug(source)}"
        directory.mkdir(parents=True, exist_ok=True)
        manifest_path = directory / "fold_manifest.json"
        if fold["status"] != ELIGIBLE_STATUS:
            manifest = {
                "schema_version": 1,
                "protocol_role": PROTOCOL_ROLE,
                "protocol_plan_sha256": plan_sha256,
                "heldout_source": source,
                "status": fold["status"],
                "na_reasons": fold["na_reasons"],
                "fold_assignment_sha256": fold["fold_assignment_sha256"],
                "derived_caches": [],
                "training_or_evaluation_permitted": False,
            }
            _ensure_write_once(manifest_path, manifest)
            continue
        if manifest_path.exists():
            # A completed fold is immutable; verify it rather than rewriting
            # large cache files or permitting a partial provenance change.
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if str(manifest.get("protocol_plan_sha256")) != plan_sha256:
                raise RuntimeError(f"Existing fold manifest is bound to another plan: {directory}")
            for cache in manifest.get("derived_caches", []):
                cache_path = Path(cache["path"])
                if not cache_path.is_file() or file_sha256(cache_path) != cache["sha256"]:
                    raise RuntimeError(
                        f"Existing derived cache failed hash validation: {cache_path}"
                    )
            continue
        caches = []
        for split in ("train", "validation", "heldout"):
            caches.append(
                _materialize_cache(
                    directory / f"{split}.pt",
                    payloads=payloads,
                    record_ids=list(fold["assignment_record_ids"][split]),
                    locator=locator,
                    derived_split=split,
                    heldout_source=source,
                    plan_sha256=plan_sha256,
                    fold_assignment_sha256=str(fold["fold_assignment_sha256"]),
                    input_cache_audits=list(plan["input_caches"]),
                )
            )
        cache_by_split = {str(row["split"]): row for row in caches}
        if source in set(cache_by_split["train"]["datasets"]):
            raise AssertionError("Held-out source entered the physical train cache")
        if source in set(cache_by_split["validation"]["datasets"]):
            raise AssertionError("Held-out source entered the physical validation cache")
        if set(cache_by_split["heldout"]["datasets"]) != {source}:
            raise AssertionError("Physical held-out cache contains another source")
        manifest = {
            "schema_version": 1,
            "protocol_role": PROTOCOL_ROLE,
            "protocol_display_name": PROTOCOL_DISPLAY_NAME,
            "claim_boundary": plan["claim_boundary"],
            "protocol_plan_sha256": plan_sha256,
            "config_sha256": plan["config_sha256"],
            "code_bundle_sha256": plan["code_bundle"]["sha256"],
            "input_cache_set_sha256": plan["input_cache_set_sha256"],
            "heldout_source": source,
            "status": fold["status"],
            "na_reasons": [],
            "fold_assignment_sha256": fold["fold_assignment_sha256"],
            "distributions": fold["distributions"],
            "group_overlap": fold["group_overlap"],
            "heldout_source_in_train_or_validation": False,
            "derived_caches": caches,
            "training_or_evaluation_permitted": True,
        }
        _ensure_write_once(manifest_path, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze and materialize fixed-ROI source-held-out feature folds"
    )
    parser.add_argument(
        "--config", default="configs/source_heldout_fixed_roi.yaml"
    )
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--cache-splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--output-root", required=True)
    parser.add_argument(
        "--stage", choices=("inventory", "plan", "materialize"), default="inventory"
    )
    args = parser.parse_args()

    # The protocol is defined over the complete historical cache inventory.
    # Do not let a caller accidentally turn a test-only (or otherwise partial)
    # cache into a nominal source-held-out plan by overriding --cache-splits.
    if tuple(args.cache_splits) != REQUIRED_CACHE_SPLITS:
        raise ValueError(
            "source-held-out inventory, planning, and materialization require "
            f"exactly {list(REQUIRED_CACHE_SPLITS)}; observed {list(args.cache_splits)}"
        )

    config_path = Path(args.config).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    if args.stage == "inventory":
        result = _inventory(cache_dir, list(REQUIRED_CACHE_SPLITS))
        atomic_write_json(output_root / "cache_readiness.json", result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not result["all_schema_v2_inputs_ready"]:
            raise SystemExit(2)
        return
    plan, payloads, _ = _load_and_plan(
        config_path, cache_dir, list(REQUIRED_CACHE_SPLITS)
    )
    plan_path = output_root / "protocol_plan.json"
    plan_sha256 = _ensure_write_once(plan_path, plan)
    if args.stage == "materialize":
        _materialize_folds(plan, payloads, output_root, plan_sha256)
    result = {
        "protocol_plan": str(plan_path),
        "protocol_plan_sha256": plan_sha256,
        "stage": args.stage,
        "eligible_folds": sum(
            row["status"] == ELIGIBLE_STATUS for row in plan["fold_plan"]["folds"]
        ),
        "na_folds": sum(
            row["status"] != ELIGIBLE_STATUS for row in plan["fold_plan"]["folds"]
        ),
        "resource_estimate": plan["resource_estimate"],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
