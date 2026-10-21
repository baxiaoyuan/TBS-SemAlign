from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.export_semproto_topk import export_semproto_topk
from tbsv6.io import atomic_write_json, atomic_write_jsonl, file_digest, read_jsonl


def _fixture(tmp_path: Path) -> dict[str, Path]:
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"fixture-checkpoint")
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    reference = tmp_path / "reference.jsonl"
    reference_rows = []
    for slot, roi_id in enumerate(("R1", "R2", "R3")):
        reference_rows.append(
            {
                "roi_key": f"record-a::{roi_id}",
                "roi_id": roi_id,
                "record_id": "record-a",
                "group_id": "group-a",
                "dataset": "fixture",
                "diagnosis": "NILM",
                "crop_path": f"/fixture/{roi_id}.jpg",
                "box_source": "source_box_xyxy",
                "box_xyxy": [slot, slot + 1, slot + 2, slot + 3],
                "candidate_input_score": 1.0 - slot / 10,
                "linkage_sha256": f"link-{slot}",
                "cache_slot": slot,
                "split": "test",
                "target": 0,
            }
        )
    atomic_write_jsonl(reference, reference_rows)
    reference_audit = tmp_path / "reference.audit.json"
    atomic_write_json(
        reference_audit,
        {
            "candidate_output_sha256": file_digest(reference),
            "candidate_rows": 3,
            "split": "test",
            "linkage_audit": {
                "cache_schema_version": 2,
                "linked_rois": 3,
                "all_checks_pass": True,
            },
        },
    )
    predictions = tmp_path / "predictions.jsonl"
    atomic_write_jsonl(
        predictions,
        [
            {
                "record_id": "record-a",
                "group_id": "group-a",
                "target": 0,
                # Prediction is class 1. Ranking must not use the class-0 target.
                "diagnosis_probability": [0.10, 0.80, 0.05, 0.05],
                "attention": [0.50, 0.30, 0.20],
                "roi_diagnosis_probability": [
                    [0.90, 0.05, 0.03, 0.02],
                    [0.05, 0.90, 0.03, 0.02],
                    [0.05, 0.80, 0.10, 0.05],
                ],
                "clinical_quality_probability": [1.0, 1.0, 0.5],
                "confounder_probability": [
                    [0.0, 0.0],
                    [0.0, 0.0],
                    [0.5, 0.1],
                ],
                "valid_roi_count": 3,
                "roi_metadata": [
                    {
                        "roi_id": row["roi_id"],
                        "crop_path": row["crop_path"],
                        "source_box_xyxy": row["box_xyxy"],
                    }
                    for row in reference_rows
                ],
                "checkpoint_sha256": checkpoint_sha,
                "split": "test",
            }
        ],
    )
    return {
        "checkpoint": checkpoint,
        "reference": reference,
        "reference_audit": reference_audit,
        "predictions": predictions,
    }


def test_semproto_topk_uses_predicted_class_and_exact_reference_slots(
    tmp_path: Path,
) -> None:
    paths = _fixture(tmp_path)
    output = tmp_path / "candidates.jsonl"
    audit = export_semproto_topk(
        predictions_path=paths["predictions"],
        reference_candidates_path=paths["reference"],
        reference_audit_path=paths["reference_audit"],
        checkpoint_path=paths["checkpoint"],
        output_path=output,
        split="test",
        seed=260830,
        top_k=2,
    )
    rows = list(read_jsonl(output))
    selected = list(read_jsonl(tmp_path / "candidates.top2.jsonl"))
    assert [row["roi_id"] for row in rows] == ["R2", "R3", "R1"]
    assert [row["roi_id"] for row in selected] == ["R2", "R3"]
    assert all(row["predicted_class"] == 1 for row in rows)
    assert all(row["target"] == 0 for row in rows)
    assert all(row["ranking_uses_target"] is False for row in rows)
    assert rows[0]["model_score"] == pytest.approx(0.30 * 0.90 * 2.0)
    assert rows[1]["model_score"] == pytest.approx(
        0.20 * 0.80 * 2.0 * 0.5 * (1.0 - 0.5)
    )
    assert rows[2]["model_score"] == pytest.approx(0.50 * 0.05 * 0.10)
    assert audit["strict_audit"] is True
    assert audit["candidate_pool_equivalence"]["slot_order_exact"] is True
    assert audit["deduplication_performed"] is False


def test_semproto_topk_rejects_unbound_legacy_predictions(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    rows = list(read_jsonl(paths["predictions"]))
    rows[0].pop("checkpoint_sha256")
    atomic_write_jsonl(paths["predictions"], rows)
    with pytest.raises(ValueError, match="cryptographically bound"):
        export_semproto_topk(
            predictions_path=paths["predictions"],
            reference_candidates_path=paths["reference"],
            reference_audit_path=paths["reference_audit"],
            checkpoint_path=paths["checkpoint"],
            output_path=tmp_path / "candidates.jsonl",
            split="test",
            seed=260830,
        )


def test_semproto_topk_rejects_roi_slot_mismatch(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    rows = list(read_jsonl(paths["predictions"]))
    rows[0]["roi_metadata"][1]["source_box_xyxy"] = [99, 99, 100, 100]
    atomic_write_jsonl(paths["predictions"], rows)
    with pytest.raises(ValueError, match="ROI slot 1 differs in box_xyxy"):
        export_semproto_topk(
            predictions_path=paths["predictions"],
            reference_candidates_path=paths["reference"],
            reference_audit_path=paths["reference_audit"],
            checkpoint_path=paths["checkpoint"],
            output_path=tmp_path / "candidates.jsonl",
            split="test",
            seed=260830,
        )


def test_semproto_topk_rejects_unverified_reference_audit(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    audit = json.loads(paths["reference_audit"].read_text(encoding="utf-8"))
    audit["candidate_output_sha256"] = "0" * 64
    atomic_write_json(paths["reference_audit"], audit)
    with pytest.raises(ValueError, match="SHA-256"):
        export_semproto_topk(
            predictions_path=paths["predictions"],
            reference_candidates_path=paths["reference"],
            reference_audit_path=paths["reference_audit"],
            checkpoint_path=paths["checkpoint"],
            output_path=tmp_path / "candidates.jsonl",
            split="test",
            seed=260830,
        )
