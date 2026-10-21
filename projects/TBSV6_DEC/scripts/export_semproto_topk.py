#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tbsv6.constants import DIAGNOSES
from tbsv6.io import atomic_write_json, atomic_write_jsonl, file_digest, read_jsonl


SCORE_KINDS = (
    "gated_attention_weight",
    "predicted_case_class_roi_probability",
    "semproto_report_utility_no_rejection_no_dedup",
)

_LINKAGE_FIELDS = (
    "roi_key",
    "roi_id",
    "record_id",
    "group_id",
    "dataset",
    "diagnosis",
    "crop_path",
    "box_source",
    "box_xyxy",
    "candidate_input_score",
    "linkage_sha256",
)


def _topk_path(output: Path, top_k: int) -> Path:
    if output.suffix:
        return output.with_name(f"{output.stem}.top{top_k}{output.suffix}")
    return output.with_name(f"{output.name}.top{top_k}.jsonl")


def _finite_float(value: Any, *, field: str, record_id: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{record_id}: {field} is not numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{record_id}: {field} is not finite")
    return result


def _finite_vector(
    value: Any,
    *,
    field: str,
    record_id: str,
    expected_length: int | None = None,
) -> list[float]:
    if not isinstance(value, list):
        raise ValueError(f"{record_id}: {field} is not a list")
    result = [
        _finite_float(item, field=f"{field}[{index}]", record_id=record_id)
        for index, item in enumerate(value)
    ]
    if expected_length is not None and len(result) != expected_length:
        raise ValueError(
            f"{record_id}: {field} has length {len(result)}, expected {expected_length}"
        )
    return result


def _argmax(values: list[float]) -> int:
    # Python's max is stable, matching torch.argmax's first-index tie behavior.
    return max(range(len(values)), key=values.__getitem__)


def _canonical_box(metadata: dict[str, Any], *, record_id: str) -> list[float]:
    value = metadata.get("source_box_xyxy")
    if value is None:
        value = metadata.get("locator_box_xyxy")
    if value is None:
        value = metadata.get("box_xyxy")
    return _finite_vector(
        value,
        field="roi_metadata.box_xyxy",
        record_id=record_id,
        expected_length=4,
    )


def _reference_by_record(
    rows: list[dict[str, Any]], *, expected_split: str
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_roi_keys: set[str] = set()
    for row in rows:
        record_id = str(row.get("record_id") or "")
        roi_key = str(row.get("roi_key") or "")
        if not record_id or not roi_key:
            raise ValueError("reference candidates contain a missing record_id or roi_key")
        if str(row.get("split") or "") != expected_split:
            raise ValueError(f"reference split differs for {roi_key}")
        if roi_key in seen_roi_keys:
            raise ValueError(f"duplicate reference roi_key: {roi_key}")
        seen_roi_keys.add(roi_key)
        grouped[record_id].append(row)
    for record_id, record_rows in grouped.items():
        record_rows.sort(key=lambda row: int(row.get("cache_slot", -1)))
        observed = [int(row.get("cache_slot", -1)) for row in record_rows]
        if observed != list(range(len(record_rows))):
            raise ValueError(f"{record_id}: reference cache_slot values are not contiguous")
    return dict(grouped)


def _validate_reference_audit(
    *,
    reference_path: Path,
    audit_path: Path,
    reference_count: int,
    expected_split: str,
) -> dict[str, Any]:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    observed_sha = file_digest(reference_path)
    if audit.get("candidate_output_sha256") != observed_sha:
        raise ValueError("reference candidate SHA-256 differs from its audit record")
    if int(audit.get("candidate_rows", -1)) != reference_count:
        raise ValueError("reference candidate count differs from its audit record")
    if str(audit.get("split") or "") != expected_split:
        raise ValueError("reference audit split differs from the requested split")
    linkage = audit.get("linkage_audit")
    if not isinstance(linkage, dict) or linkage.get("all_checks_pass") is not True:
        raise ValueError("reference audit does not contain a passing ROI-linkage audit")
    if int(linkage.get("cache_schema_version", 0)) < 2:
        raise ValueError("reference audit predates cache schema v2 ROI linkage")
    if int(linkage.get("linked_rois", -1)) != reference_count:
        raise ValueError("reference linkage count differs from the candidate count")
    return audit


def _validate_prediction_linkage(
    prediction: dict[str, Any], reference: list[dict[str, Any]], *, split: str
) -> None:
    record_id = str(prediction.get("record_id") or "")
    if str(prediction.get("split") or "") != split:
        raise ValueError(f"{record_id}: prediction split differs from {split!r}")
    valid_count = int(prediction.get("valid_roi_count", -1))
    if valid_count != len(reference):
        raise ValueError(
            f"{record_id}: prediction has {valid_count} valid ROIs, "
            f"reference has {len(reference)}"
        )
    metadata = prediction.get("roi_metadata")
    if not isinstance(metadata, list) or len(metadata) != valid_count:
        raise ValueError(f"{record_id}: prediction ROI metadata length is invalid")
    if str(prediction.get("group_id") or "") != str(reference[0].get("group_id") or ""):
        raise ValueError(f"{record_id}: group_id differs from the reference pool")
    if int(prediction.get("target", -1)) != int(reference[0].get("target", -2)):
        raise ValueError(f"{record_id}: target differs from the reference pool")
    for slot, (observed, expected) in enumerate(zip(metadata, reference)):
        observed_box = _canonical_box(observed, record_id=record_id)
        expected_box = _finite_vector(
            expected.get("box_xyxy"),
            field="reference.box_xyxy",
            record_id=record_id,
            expected_length=4,
        )
        checks = {
            "roi_id": str(observed.get("roi_id") or "")
            == str(expected.get("roi_id") or ""),
            "crop_path": str(observed.get("crop_path") or "")
            == str(expected.get("crop_path") or ""),
            "box_xyxy": observed_box == expected_box,
        }
        if not all(checks.values()):
            failed = ", ".join(name for name, passed in checks.items() if not passed)
            raise ValueError(f"{record_id}: ROI slot {slot} differs in {failed}")


def _score_rows(
    prediction: dict[str, Any],
    reference: list[dict[str, Any]],
    *,
    score_kind: str,
    model_label: str,
    seed: int,
    top_k: int,
    split: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    record_id = str(prediction["record_id"])
    valid_count = len(reference)
    case_probability = _finite_vector(
        prediction.get("diagnosis_probability"),
        field="diagnosis_probability",
        record_id=record_id,
    )
    if len(case_probability) != len(DIAGNOSES):
        raise ValueError(
            f"{record_id}: diagnosis_probability has {len(case_probability)} classes, "
            f"expected {len(DIAGNOSES)}"
        )
    predicted_class = _argmax(case_probability)
    attention = _finite_vector(
        prediction.get("attention"),
        field="attention",
        record_id=record_id,
        expected_length=valid_count,
    )
    roi_probability_raw = prediction.get("roi_diagnosis_probability")
    if not isinstance(roi_probability_raw, list) or len(roi_probability_raw) != valid_count:
        raise ValueError(f"{record_id}: roi_diagnosis_probability length is invalid")
    roi_probability = [
        _finite_vector(
            value,
            field=f"roi_diagnosis_probability[{slot}]",
            record_id=record_id,
            expected_length=len(case_probability),
        )
        for slot, value in enumerate(roi_probability_raw)
    ]
    quality = _finite_vector(
        prediction.get("clinical_quality_probability"),
        field="clinical_quality_probability",
        record_id=record_id,
        expected_length=valid_count,
    )
    confounder_raw = prediction.get("confounder_probability")
    if not isinstance(confounder_raw, list) or len(confounder_raw) != valid_count:
        raise ValueError(f"{record_id}: confounder_probability length is invalid")
    confounder = []
    for slot, value in enumerate(confounder_raw):
        vector = _finite_vector(
            value,
            field=f"confounder_probability[{slot}]",
            record_id=record_id,
        )
        if not vector:
            raise ValueError(f"{record_id}: confounder_probability[{slot}] is empty")
        confounder.append(max(vector))
    probability_values = (
        case_probability
        + attention
        + quality
        + confounder
        + [value for vector in roi_probability for value in vector]
    )
    if any(value < 0.0 or value > 1.0 for value in probability_values):
        raise ValueError(f"{record_id}: a probability-like score is outside [0, 1]")
    if abs(sum(case_probability) - 1.0) > 1e-3:
        raise ValueError(f"{record_id}: diagnosis_probability does not sum to one")
    if abs(sum(attention) - 1.0) > 1e-3:
        raise ValueError(f"{record_id}: attention does not sum to one")
    if any(abs(sum(vector) - 1.0) > 1e-3 for vector in roi_probability):
        raise ValueError(f"{record_id}: an ROI diagnosis probability does not sum to one")

    candidates: list[dict[str, Any]] = []
    for slot, expected in enumerate(reference):
        roi_predicted_class = _argmax(roi_probability[slot])
        predicted_class_probability = roi_probability[slot][predicted_class]
        target_priority = 2.0 if roi_predicted_class == predicted_class else 0.10
        report_pre_dedup_score = (
            attention[slot]
            * max(1e-4, predicted_class_probability)
            * target_priority
        )
        report_utility = (
            report_pre_dedup_score * quality[slot] * (1.0 - confounder[slot])
        )
        if score_kind == "gated_attention_weight":
            model_score = attention[slot]
        elif score_kind == "predicted_case_class_roi_probability":
            model_score = predicted_class_probability
        elif score_kind == "semproto_report_utility_no_rejection_no_dedup":
            model_score = report_utility
        else:
            raise ValueError(f"unsupported score_kind: {score_kind}")
        linkage = {field: expected[field] for field in _LINKAGE_FIELDS if field in expected}
        candidates.append(
            {
                **linkage,
                "record_id": record_id,
                "group_id": str(prediction["group_id"]),
                "target": int(prediction["target"]),
                "predicted_class": int(predicted_class),
                "diagnosis_probability": case_probability,
                "model": model_label,
                "seed": int(seed),
                "split": split,
                "selection_scope": "record_id_bag",
                "score_kind": score_kind,
                "model_score": float(model_score),
                "cache_slot": int(slot),
                "gated_attention_weight": float(attention[slot]),
                "predicted_case_class_roi_probability": float(
                    predicted_class_probability
                ),
                "roi_predicted_class": int(roi_predicted_class),
                "clinical_quality_probability": float(quality[slot]),
                "max_confounder_probability": float(confounder[slot]),
                "semproto_report_pre_dedup_score": float(report_pre_dedup_score),
                "semproto_report_utility": float(report_utility),
                "ranking_uses_target": False,
                "requested_top_k": int(top_k),
            }
        )
    ranked = sorted(
        candidates,
        key=lambda row: (-float(row["model_score"]), str(row["roi_key"])),
    )
    selected: list[dict[str, Any]] = []
    for rank, row in enumerate(ranked, 1):
        row["rank_within_record"] = int(rank)
        row["selected_top_k"] = bool(rank <= min(top_k, valid_count))
        if row["selected_top_k"]:
            selected.append(row)
    return ranked, selected


def export_semproto_topk(
    *,
    predictions_path: str | Path,
    reference_candidates_path: str | Path,
    reference_audit_path: str | Path,
    checkpoint_path: str | Path,
    output_path: str | Path,
    split: str,
    seed: int,
    score_kind: str = "semproto_report_utility_no_rejection_no_dedup",
    top_k: int = 6,
    model_label: str = "full_dec",
) -> dict[str, Any]:
    """Export fixed-pool SemProto rankings from complete prediction rows.

    The reference candidates must be an already audited schema-v2 MIL export.
    This establishes that SemProto and all MIL comparators operate on the exact
    same ROI slots.  The test target is retained only for later evaluation and is
    never read by the ranking formula.
    """

    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if score_kind not in SCORE_KINDS:
        raise ValueError(f"unsupported score_kind: {score_kind}")
    predictions_path = Path(predictions_path)
    reference_candidates_path = Path(reference_candidates_path)
    reference_audit_path = Path(reference_audit_path)
    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)

    reference_rows = list(read_jsonl(reference_candidates_path))
    reference = _reference_by_record(reference_rows, expected_split=split)
    reference_audit = _validate_reference_audit(
        reference_path=reference_candidates_path,
        audit_path=reference_audit_path,
        reference_count=len(reference_rows),
        expected_split=split,
    )
    prediction_rows = list(read_jsonl(predictions_path))
    prediction_by_record: dict[str, dict[str, Any]] = {}
    for row in prediction_rows:
        record_id = str(row.get("record_id") or "")
        if not record_id or record_id in prediction_by_record:
            raise ValueError(f"missing or duplicate prediction record_id: {record_id!r}")
        prediction_by_record[record_id] = row
    if set(prediction_by_record) != set(reference):
        missing = sorted(set(reference) - set(prediction_by_record))[:3]
        extra = sorted(set(prediction_by_record) - set(reference))[:3]
        raise ValueError(
            f"prediction/reference record sets differ; missing={missing}, extra={extra}"
        )

    checkpoint_sha256 = file_digest(checkpoint_path)
    declared_hashes = {
        str(row.get("checkpoint_sha256") or "") for row in prediction_rows
    }
    if declared_hashes != {checkpoint_sha256}:
        raise ValueError(
            "prediction rows are not cryptographically bound to the supplied checkpoint; "
            "regenerate them with the current scripts/export_dec_predictions.py"
        )

    all_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    for record_id in sorted(reference):
        prediction = prediction_by_record[record_id]
        _validate_prediction_linkage(prediction, reference[record_id], split=split)
        ranked, selected = _score_rows(
            prediction,
            reference[record_id],
            score_kind=score_kind,
            model_label=model_label,
            seed=seed,
            top_k=top_k,
            split=split,
        )
        all_rows.extend(ranked)
        selected_rows.extend(selected)

    topk_output = _topk_path(output_path, top_k)
    atomic_write_jsonl(output_path, all_rows)
    atomic_write_jsonl(topk_output, selected_rows)
    formula = {
        "gated_attention_weight": "attention_i",
        "predicted_case_class_roi_probability": "P_roi(argmax(P_case) | ROI_i)",
        "semproto_report_utility_no_rejection_no_dedup": (
            "attention_i * max(1e-4, P_roi(predicted_case_class | ROI_i)) * "
            "(2.0 if ROI_argmax == predicted_case_class else 0.10) * "
            "clinical_quality_i * (1 - max_confounder_i)"
        ),
    }[score_kind]
    audit = {
        "status": "complete",
        "strict_audit": True,
        "clinical_interpretation_status": "not_evaluated",
        "warning": (
            "This export contains fixed-pool model rankings only. It does not establish "
            "clinical Precision@6, lesion recall, Evidence accuracy/F1, or doctor support. "
            "DEC compatibility is bag/class-level and is not used as a per-ROI score."
        ),
        "model": model_label,
        "seed": int(seed),
        "score_kind": score_kind,
        "score_formula": formula,
        "split": split,
        "selection_scope": "record_id_bag",
        "requested_top_k": int(top_k),
        "records": len(prediction_rows),
        "candidate_rows": len(all_rows),
        "selected_rows": len(selected_rows),
        "ranking_uses_target": False,
        "hard_quality_or_confounder_rejection": False,
        "deduplication_performed": False,
        "candidate_pool_equivalence": {
            "record_set_exact": True,
            "slot_order_exact": True,
            "roi_id_exact": True,
            "crop_path_exact": True,
            "box_xyxy_exact": True,
            "reference_linkage_audit": reference_audit["linkage_audit"],
        },
        "predictions_path": str(predictions_path.resolve()),
        "predictions_sha256": file_digest(predictions_path),
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": checkpoint_sha256,
        "reference_candidates_path": str(reference_candidates_path.resolve()),
        "reference_candidates_sha256": file_digest(reference_candidates_path),
        "reference_audit_path": str(reference_audit_path.resolve()),
        "reference_audit_sha256": file_digest(reference_audit_path),
        "candidate_output": str(output_path.resolve()),
        "candidate_output_sha256": file_digest(output_path),
        "topk_output": str(topk_output.resolve()),
        "topk_output_sha256": file_digest(topk_output),
    }
    audit_path = output_path.with_name(f"{output_path.stem}.audit.json")
    audit["audit_output"] = str(audit_path.resolve())
    atomic_write_json(audit_path, audit)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export auditable fixed-pool Top-k ROI rankings from SemProto/DEC "
            "prediction rows"
        )
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--reference-candidates", required=True)
    parser.add_argument("--reference-audit", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=["train", "val", "test", "review"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--score-kind", choices=SCORE_KINDS, default=SCORE_KINDS[-1])
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--model-label", default="full_dec")
    args = parser.parse_args()
    result = export_semproto_topk(
        predictions_path=args.predictions,
        reference_candidates_path=args.reference_candidates,
        reference_audit_path=args.reference_audit,
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        split=args.split,
        seed=args.seed,
        score_kind=args.score_kind,
        top_k=args.top_k,
        model_label=args.model_label,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
