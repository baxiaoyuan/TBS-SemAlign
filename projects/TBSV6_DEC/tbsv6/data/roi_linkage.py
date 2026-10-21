from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

ROI_LINKAGE_SCHEMA_VERSION = 2


class ROIBacklinkError(ValueError):
    """Raised when cached feature slots cannot be tied to manifest ROIs exactly."""


def roi_selection_score(row: dict[str, Any]) -> float:
    """Return the deterministic candidate score used by ``ROIBagDataset``."""

    return (
        float(row.get("locator_score", 0.0))
        * float(row.get("clinical_quality", 0.0))
        * (1.0 - float(row.get("confounder_probability", 0.0)))
    )


def rank_roi_rows(
    rows: Iterable[dict[str, Any]], limit: int | None = None
) -> list[dict[str, Any]]:
    """Use the exact deterministic inference-time ordering for an ROI bag."""

    ranked = sorted(
        rows,
        key=lambda row: (roi_selection_score(row), str(row.get("roi_id"))),
        reverse=True,
    )
    return ranked if limit is None else ranked[: int(limit)]


def _box(row: dict[str, Any]) -> tuple[str, list[float]]:
    for field in ("source_box_xyxy", "locator_box_xyxy", "box_xyxy"):
        value = row.get(field)
        if isinstance(value, (list, tuple)) and len(value) == 4:
            box = [float(item) for item in value]
            if all(math.isfinite(item) for item in box):
                return field, box
    raise ROIBacklinkError(
        "ROI is missing a finite four-coordinate source_box_xyxy, "
        "locator_box_xyxy, or box_xyxy"
    )


def canonical_roi_metadata(
    row: dict[str, Any],
    *,
    expected_record_id: str,
    require_crop_exists: bool = True,
) -> dict[str, Any]:
    """Create the immutable metadata bound to one cached feature slot.

    No identifier or coordinate is inferred. Missing fields are an explicit export
    blocker because silently reconstructing them could attach a model score to the
    wrong image region.
    """

    record_id = str(row.get("record_id") or "")
    if record_id != str(expected_record_id):
        raise ROIBacklinkError(
            f"ROI record_id mismatch: expected {expected_record_id!r}, got {record_id!r}"
        )
    roi_id = str(row.get("roi_id") or "")
    if not roi_id or roi_id == "None":
        raise ROIBacklinkError(f"Record {record_id!r} contains an ROI without roi_id")
    crop_path = str(row.get("crop_path") or "")
    if not crop_path:
        raise ROIBacklinkError(
            f"ROI {record_id!r}/{roi_id!r} does not contain crop_path"
        )
    if require_crop_exists and not Path(crop_path).is_file():
        raise ROIBacklinkError(
            f"ROI {record_id!r}/{roi_id!r} crop does not exist: {crop_path}"
        )
    box_source, box_xyxy = _box(row)
    roi_key = f"{record_id}::{roi_id}"
    metadata: dict[str, Any] = {
        "roi_key": roi_key,
        "roi_id": roi_id,
        "record_id": record_id,
        "group_id": str(row.get("group_id") or ""),
        "dataset": str(row.get("dataset") or ""),
        "diagnosis": str(row.get("diagnosis") or ""),
        "crop_path": crop_path,
        "box_source": box_source,
        "box_xyxy": box_xyxy,
        "candidate_input_score": roi_selection_score(row),
    }
    for field in ("image_path", "source_image_path"):
        if row.get(field):
            metadata[field] = str(row[field])
    canonical = json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    metadata["linkage_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return metadata


def metadata_digest(rows: Sequence[Sequence[dict[str, Any]]]) -> str:
    canonical = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_dataset_roi_metadata(
    groups: Sequence[tuple[str, list[dict[str, Any]]]],
    roi_count: int,
    *,
    require_crop_exists: bool = True,
) -> list[list[dict[str, Any]]]:
    result: list[list[dict[str, Any]]] = []
    seen_keys: set[str] = set()
    for record_id, rows in groups:
        selected = rank_roi_rows(rows, roi_count)
        metadata = [
            canonical_roi_metadata(
                row,
                expected_record_id=str(record_id),
                require_crop_exists=require_crop_exists,
            )
            for row in selected
        ]
        keys = [str(item["roi_key"]) for item in metadata]
        if len(keys) != len(set(keys)):
            raise ROIBacklinkError(f"Record {record_id!r} contains duplicate roi_id values")
        overlap = seen_keys.intersection(keys)
        if overlap:
            raise ROIBacklinkError(
                f"ROI keys are not globally unique; first duplicate: {min(overlap)}"
            )
        seen_keys.update(keys)
        result.append(metadata)
    return result


def validate_cached_roi_linkage(
    payload: dict[str, Any],
    *,
    groups: Sequence[tuple[str, list[dict[str, Any]]]],
    roi_count: int,
    roi_manifest_sha256: str,
    require_crop_exists: bool = True,
) -> dict[str, Any]:
    """Validate every feature slot against the exact current manifest selection."""

    errors: list[str] = []
    if int(payload.get("cache_schema_version", 0)) < ROI_LINKAGE_SCHEMA_VERSION:
        errors.append(
            "cache_schema_version is older than 2 and has no auditable per-slot ROI linkage"
        )
    if str(payload.get("roi_manifest_sha256") or "") != str(roi_manifest_sha256):
        errors.append("roi_manifest_sha256 differs from the manifest used for export")
    expected_record_ids = [str(record_id) for record_id, _ in groups]
    if list(payload.get("record_ids") or []) != expected_record_ids:
        errors.append("record_ids or their order differ from the current manifest")
    try:
        expected = build_dataset_roi_metadata(
            groups,
            roi_count,
            require_crop_exists=require_crop_exists,
        )
    except ROIBacklinkError as exc:
        errors.append(str(exc))
        expected = []
    cached = payload.get("roi_metadata")
    if not isinstance(cached, list):
        errors.append("cache does not contain roi_metadata")
        cached = []
    if expected and cached != expected:
        errors.append("cached per-slot ROI metadata differs from the current manifest")
    expected_digest = metadata_digest(expected) if expected else ""
    if expected and str(payload.get("roi_metadata_sha256") or "") != expected_digest:
        errors.append("roi_metadata_sha256 does not match the selected ROI slots")
    mask = payload.get("mask")
    if mask is None or getattr(mask, "ndim", None) != 2:
        errors.append("cache mask is missing or is not two-dimensional")
    elif tuple(mask.shape) != (len(expected_record_ids), int(roi_count)):
        errors.append("cache mask shape does not match record count and roi_count")
    elif expected:
        for index, metadata in enumerate(expected):
            valid_count = len(metadata)
            valid = mask[index].bool()
            if not bool(valid[:valid_count].all()) or bool(valid[valid_count:].any()):
                errors.append(
                    f"mask slots do not align with roi_metadata for record {expected_record_ids[index]!r}"
                )
                break
    if errors:
        raise ROIBacklinkError("; ".join(errors))
    return {
        "cache_schema_version": int(payload["cache_schema_version"]),
        "roi_manifest_sha256": str(roi_manifest_sha256),
        "roi_metadata_sha256": expected_digest,
        "records": len(expected_record_ids),
        "linked_rois": sum(len(items) for items in expected),
        "all_checks_pass": True,
    }
