from __future__ import annotations

import base64
import json
from pathlib import Path

from tbsv6.data.doctor_feedback_v2 import build_current_doctor_consensus


JPEG = b"\xff\xd8fixture-jpeg\xff\xd9"


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _primary(report_id: str, reviewer: str, status: str) -> dict:
    return {
        "schema_version": "tbsv6_report_review_v1",
        "report_id": report_id,
        "reviewer": reviewer,
        "label": "NILM",
        "diagnosis_acceptable": "yes",
        "review_conclusion": "meets_clinical_requirements",
        "revision": 2,
        "roi_reviews": [
            {"roi_id": f"R{index}", "status": status, "issue": "none"}
            for index in range(1, 7)
        ],
    }


def _supplement(report_id: str, reviewer: str, phenotype: str) -> dict:
    return {
        "schema_version": "tbsv6_dec_supplement_v1",
        "report_id": report_id,
        "reviewer": reviewer,
        "label": "NILM",
        "evidence_sufficiency": "sufficient",
        "contradiction_level": "none",
        "strongest_alternative_diagnosis": "none",
        "target_vs_alternative": "target_stronger",
        "overall_compatibility": "compatible",
        "revision": 3,
        "roi_reviews": [
            {
                "roi_id": f"R{index}",
                "corrected_cell_type": phenotype,
                "evidence_assessability": "yes",
                "evidence_present": ["high_nc_ratio"],
                "confounder_assessability": "yes",
                "confounders_present": ["inflammation"],
            }
            for index in range(1, 7)
        ],
    }


def _html() -> str:
    encoded = base64.b64encode(JPEG).decode()
    return "".join(
        f"<article class='roi-card'><div class='roi-image'>"
        f"<img src='data:image/jpeg;base64,{encoded}'></div><h3>R{index}</h3></article>"
        for index in range(1, 7)
    )


def test_current_schema_exact_consensus_and_group_split(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    reviews = tmp_path / "reviews"
    manifest_rows = []
    for report_id, group in (("NILM_001", "group-a"), ("NILM_002", "group-b")):
        filename = f"{report_id}.html"
        manifest_rows.append(
            {
                "report_id": report_id,
                "filename": filename,
                "label": "NILM",
                "source_group_id": group,
                "source_record_id": f"record-{group}",
            }
        )
        reports.mkdir(parents=True, exist_ok=True)
        (reports / filename).write_text(_html(), encoding="utf-8")
        for reviewer in ("doctor1", "doctor2"):
            _write(
                reviews / "reviewers" / reviewer / "cases" / f"{report_id}.json",
                _primary(report_id, reviewer, "supports"),
            )
            _write(
                reviews
                / "supplements"
                / "reviewers"
                / reviewer
                / "cases"
                / f"{report_id}.json",
                _supplement(report_id, reviewer, "normal_squamous_epithelial"),
            )
    _write(reports / "manifest.json", {"reports": manifest_rows})

    output = tmp_path / "derived"
    summary = build_current_doctor_consensus(reports, reviews, output)
    rows = [json.loads(line) for line in (output / "roi_consensus.jsonl").read_text().splitlines()]
    assert summary["raw_web_files_modified"] is False
    assert summary["roi_rows"] == 12
    assert summary["phenotype_valid"] == 12
    assert summary["evidence_valid_entries"] == 60
    assert summary["confounder_valid_entries"] == 84
    assert {row["feedback_split"] for row in rows} == {"train", "val"}
    assert not (
        {row["source_group_id"] for row in rows if row["feedback_split"] == "train"}
        & {row["source_group_id"] for row in rows if row["feedback_split"] == "val"}
    )
    assert all(row["phenotype_target"] == "superficial_intermediate" for row in rows)
    assert all(row["diagnosis_support_target"] == 1 for row in rows)
    assert all(Path(row["roi_image_path"]).read_bytes() == JPEG for row in rows)


def test_reader_disagreement_and_ambiguous_cell_are_not_forced(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    reviews = tmp_path / "reviews"
    report_id = "NILM_001"
    reports.mkdir(parents=True)
    (reports / f"{report_id}.html").write_text(_html(), encoding="utf-8")
    _write(
        reports / "manifest.json",
        {
            "reports": [
                {
                    "report_id": report_id,
                    "filename": f"{report_id}.html",
                    "label": "NILM",
                    "source_group_id": "group-a",
                    "source_record_id": "record-a",
                }
            ]
        },
    )
    _write(
        reviews / "reviewers/doctor1/cases" / f"{report_id}.json",
        _primary(report_id, "doctor1", "supports"),
    )
    _write(
        reviews / "reviewers/doctor2/cases" / f"{report_id}.json",
        _primary(report_id, "doctor2", "does_not_support"),
    )
    for reviewer in ("doctor1", "doctor2"):
        _write(
            reviews / "supplements/reviewers" / reviewer / "cases" / f"{report_id}.json",
            _supplement(report_id, reviewer, "abnormal_glandular_epithelial"),
        )
    output = tmp_path / "derived"
    build_current_doctor_consensus(reports, reviews, output)
    row = json.loads((output / "roi_consensus.jsonl").read_text().splitlines()[0])
    assert row["diagnosis_support_target"] is None
    assert row["phenotype_target"] is None
    assert row["phenotype_valid"] is False
