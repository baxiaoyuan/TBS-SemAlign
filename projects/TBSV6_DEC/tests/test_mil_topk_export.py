import json
from pathlib import Path

import pytest
import torch

from scripts.export_mil_topk import export_topk
from tbsv6.data.roi_linkage import (
    ROI_LINKAGE_SCHEMA_VERSION,
    ROIBacklinkError,
    build_dataset_roi_metadata,
    metadata_digest,
    validate_cached_roi_linkage,
)
from tbsv6.io import file_digest
from tbsv6.models import build_mil_baseline


def _fixture_rows(tmp_path: Path) -> list[dict]:
    rows = []
    for index, score in enumerate((0.1, 0.9, 0.5, 0.3)):
        crop = tmp_path / f"crop-{index}.jpg"
        crop.write_bytes(b"not-decoded-by-this-export")
        rows.append(
            {
                "record_id": "record-1",
                "group_id": "group-1",
                "dataset": "synthetic",
                "diagnosis": "NILM",
                "split": "test",
                "roi_id": f"roi-{index}",
                "crop_path": str(crop),
                "source_box_xyxy": [index, index + 1, index + 2, index + 3],
                "locator_score": score,
                "clinical_quality": 1.0,
                "confounder_probability": 0.0,
            }
        )
    return rows


def _write_manifest(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_old_cache_is_rejected_for_roi_export(tmp_path: Path) -> None:
    rows = _fixture_rows(tmp_path)
    groups = [("record-1", rows)]
    with pytest.raises(ROIBacklinkError, match="older than 2"):
        validate_cached_roi_linkage(
            {
                "record_ids": ["record-1"],
                "mask": torch.tensor([[True, True, True, True]]),
            },
            groups=groups,
            roi_count=4,
            roi_manifest_sha256="manifest-digest",
        )


def test_linkage_rejects_changed_slot_metadata(tmp_path: Path) -> None:
    rows = _fixture_rows(tmp_path)
    groups = [("record-1", rows)]
    metadata = build_dataset_roi_metadata(groups, 4)
    payload = {
        "cache_schema_version": ROI_LINKAGE_SCHEMA_VERSION,
        "record_ids": ["record-1"],
        "mask": torch.tensor([[True, True, True, True]]),
        "roi_manifest_sha256": "manifest-digest",
        "roi_metadata": metadata,
        "roi_metadata_sha256": metadata_digest(metadata),
    }
    changed = [dict(row) for row in rows]
    changed[0] = {**changed[0], "source_box_xyxy": [99, 99, 100, 100]}
    with pytest.raises(ROIBacklinkError, match="per-slot ROI metadata"):
        validate_cached_roi_linkage(
            payload,
            groups=[("record-1", changed)],
            roi_count=4,
            roi_manifest_sha256="manifest-digest",
        )


def test_mean_mil_topk_export_writes_all_candidates_and_selected_subset(
    tmp_path: Path,
) -> None:
    rows = _fixture_rows(tmp_path)
    manifest = tmp_path / "roi_manifest.jsonl"
    _write_manifest(manifest, rows)
    groups = [("record-1", rows)]
    metadata = build_dataset_roi_metadata(groups, 4)
    comparison = {
        "backbone": "synthetic-backbone",
        "pretrained": True,
        "roi_count": 4,
        "roi_size": 16,
        "hidden_dim": 8,
        "clam_k_sample": 2,
        "clam_subtyping": True,
    }
    payload = {
        "cache_schema_version": ROI_LINKAGE_SCHEMA_VERSION,
        "features": torch.randn(1, 4, 6),
        "mask": torch.tensor([[True, True, True, True]]),
        "coordinates": torch.zeros(1, 4, 2),
        "targets": torch.tensor([0]),
        "record_ids": ["record-1"],
        "group_ids": ["group-1"],
        "datasets": ["synthetic"],
        "split": "test",
        "backbone": "synthetic-backbone",
        "pretrained": True,
        "feature_dimension": 6,
        "roi_manifest_sha256": file_digest(manifest),
        "roi_metadata": metadata,
        "roi_metadata_sha256": metadata_digest(metadata),
    }
    cache = tmp_path / "test.pt"
    torch.save(payload, cache)
    model = build_mil_baseline("mean_mil", 6, 8, 4)
    checkpoint = tmp_path / "best.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "model_name": "mean_mil",
            "seed": 123,
            "comparison_config": comparison,
        },
        checkpoint,
    )
    output = tmp_path / "candidates.jsonl"
    audit = export_topk(
        base_config={
            "data": {"roi_manifest": str(manifest)},
            "semalign": {"weak_evidence_weight": 0.35},
            "runtime": {"accelerator": "cpu", "precision": "fp32"},
        },
        comparison=comparison,
        cache_path=cache,
        checkpoint_path=checkpoint,
        split="test",
        output_path=output,
        top_k=2,
        requested_model="mean_mil",
        batch_size=1,
    )
    candidates = [json.loads(line) for line in output.read_text().splitlines()]
    selected = [
        json.loads(line)
        for line in Path(audit["topk_output"]).read_text().splitlines()
    ]
    assert len(candidates) == 4
    assert len(selected) == 2
    assert all(row["selection_scope"] == "record_id_bag" for row in candidates)
    assert all(row["score_kind"] == "uniform_mean_pooling_weight" for row in candidates)
    assert [row["roi_key"] for row in selected] == sorted(
        row["roi_key"] for row in selected
    )
    assert audit["linkage_audit"]["all_checks_pass"] is True
    assert audit["clinical_interpretation_status"] == "not_evaluated"
