from __future__ import annotations

import csv
import io
import json

from fastapi.testclient import TestClient

from scripts.serve_strict_report_review import SESSION_COOKIE, _encode_session, create_app


def _original_review() -> dict:
    return {
        "overview_readable": "yes",
        "roi_coordinates_correct": "yes",
        "roi_nonoverlap": "yes",
        "diagnosis_acceptable": "yes",
        "epithelial_roi_count": "6",
        "supporting_roi_count": "5",
        "cell_semantics_correct": "yes",
        "morphology_evidence_correct": "yes",
        "issues": [],
        "roi_reviews": [
            {"roi_id": f"R{index}", "status": "supports", "issue": "none"}
            for index in range(1, 7)
        ],
        "review_conclusion": "meets_clinical_requirements",
        "comment": "original answer",
    }


def _supplement() -> dict:
    return {
        "evidence_sufficiency": "sufficient",
        "missing_required_evidence": [],
        "contradiction_level": "none",
        "strongest_alternative_diagnosis": "none",
        "alternative_supporting_roi_count": "0",
        "target_vs_alternative": "target_stronger",
        "overall_compatibility": "compatible",
        "compatibility_confidence": "5",
        "supplement_comment": "new fields only",
        "roi_reviews": [
            {
                "roi_id": f"R{index}",
                "corrected_cell_type": "dysplastic_hsil",
                "evidence_assessability": "yes",
                "evidence_present": ["high_nc_ratio", "hyperchromasia"],
                "confounder_assessability": "yes",
                "confounders_present": [],
            }
            for index in range(1, 7)
        ],
    }


def test_original_and_dec_supplement_are_locked_and_stored_separately(tmp_path) -> None:
    reports = tmp_path / "reports"
    annotations = tmp_path / "reviews"
    reports.mkdir()
    (reports / "HSIL_001.html").write_text("<html>report</html>", encoding="utf-8")
    (reports / "manifest.json").write_text(
        json.dumps(
            {
                "reports": [
                    {
                        "report_id": "HSIL_001",
                        "filename": "HSIL_001.html",
                        "label": "HSIL",
                        "model_prediction": "HSIL",
                        "confidence": 0.98,
                        "source_group_id": "group-1",
                        "source_record_id": "record-1",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    client = TestClient(
        create_app(reports, annotations, {"doctor": "password"}, "secret")
    )
    client.cookies.set(SESSION_COOKIE, _encode_session("doctor", "secret"))

    before_original = client.get("/supplement/HSIL_001", follow_redirects=False)
    assert before_original.status_code == 303
    assert before_original.headers["location"] == "/case/HSIL_001"
    unreviewed_case = client.get("/case/HSIL_001")
    assert unreviewed_case.status_code == 200
    assert unreviewed_case.text.count("<h2>原复核内容</h2>") == 1
    assert unreviewed_case.text.count("<h2>补充复核内容</h2>") == 1
    assert "请先保存上方“原复核内容”" in unreviewed_case.text

    saved_original = client.post("/api/reviews/HSIL_001", json=_original_review())
    assert saved_original.status_code == 200
    original_path = annotations / "reviewers" / "doctor" / "cases" / "HSIL_001.json"
    original_bytes = original_path.read_bytes()

    locked_original = client.post("/api/reviews/HSIL_001", json=_original_review())
    assert locked_original.status_code == 409
    assert original_path.read_bytes() == original_bytes

    case = client.get("/case/HSIL_001")
    assert case.status_code == 200
    assert case.text.count("<h2>原复核内容</h2>") == 1
    assert case.text.count("<h2>补充复核内容</h2>") == 1
    assert "仅填写原复核中未采集的内容" in case.text
    assert "总览图可判读" not in case.text

    saved_supplement = client.post("/api/supplements/HSIL_001", json=_supplement())
    assert saved_supplement.status_code == 200
    supplement_path = (
        annotations
        / "supplements"
        / "reviewers"
        / "doctor"
        / "cases"
        / "HSIL_001.json"
    )
    assert supplement_path.exists()
    assert original_path.read_bytes() == original_bytes
    supplement_bytes = supplement_path.read_bytes()

    locked_supplement = client.post(
        "/api/supplements/HSIL_001", json=_supplement()
    )
    assert locked_supplement.status_code == 409
    assert supplement_path.read_bytes() == supplement_bytes

    completed = client.get("/supplement/HSIL_001")
    assert completed.status_code == 200
    assert "本份补充复核已完成并锁定" in completed.text
    assert "supplement-form" not in completed.text

    roi_export = client.get("/export/supplement-roi-csv")
    assert roi_export.status_code == 200
    rows = list(csv.DictReader(io.StringIO(roi_export.text)))
    assert len(rows) == 6
    assert {row["roi_id"] for row in rows} == {f"R{i}" for i in range(1, 7)}
