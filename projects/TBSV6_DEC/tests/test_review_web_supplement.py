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


def test_original_and_dec_supplement_can_be_edited_and_overwritten(tmp_path) -> None:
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
    assert saved_original.json()["revision"] == 1
    original_path = annotations / "reviewers" / "doctor" / "cases" / "HSIL_001.json"
    original_bytes = original_path.read_bytes()

    corrected_original = _original_review()
    corrected_original["diagnosis_acceptable"] = "no"
    corrected_original["comment"] = "corrected original answer"
    overwritten_original = client.post(
        "/api/reviews/HSIL_001", json=corrected_original
    )
    assert overwritten_original.status_code == 200
    assert overwritten_original.json()["revision"] == 2
    assert original_path.read_bytes() != original_bytes
    current_original = json.loads(original_path.read_text(encoding="utf-8"))
    assert current_original["diagnosis_acceptable"] == "no"
    assert current_original["comment"] == "corrected original answer"
    assert current_original["revision"] == 2
    original_events = (
        annotations / "reviewers" / "doctor" / "events.jsonl"
    ).read_text(encoding="utf-8").splitlines()
    assert len(original_events) == 2

    original_edit_page = client.get("/case/HSIL_001?edit_original=true")
    assert original_edit_page.status_code == 200
    assert "review-form" in original_edit_page.text
    assert "修改字段后将自动保存并覆盖当前记录" in original_edit_page.text
    assert "scheduleSave" in original_edit_page.text

    case = client.get("/case/HSIL_001")
    assert case.status_code == 200
    assert case.text.count("<h2>原复核内容</h2>") == 1
    assert case.text.count("<h2>补充复核内容</h2>") == 1
    assert "仅填写原复核中未采集的内容" in case.text
    assert "修改原复核内容" in case.text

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
    assert json.loads(original_path.read_text(encoding="utf-8"))["revision"] == 2
    supplement_bytes = supplement_path.read_bytes()

    corrected_supplement = _supplement()
    corrected_supplement["compatibility_confidence"] = "4"
    corrected_supplement["supplement_comment"] = "corrected supplement answer"
    overwritten_supplement = client.post(
        "/api/supplements/HSIL_001", json=corrected_supplement
    )
    assert overwritten_supplement.status_code == 200
    assert overwritten_supplement.json()["revision"] == 2
    assert supplement_path.read_bytes() != supplement_bytes
    current_supplement = json.loads(supplement_path.read_text(encoding="utf-8"))
    assert current_supplement["compatibility_confidence"] == 4
    assert current_supplement["supplement_comment"] == "corrected supplement answer"
    assert current_supplement["revision"] == 2
    supplement_events = (
        annotations / "supplements" / "reviewers" / "doctor" / "events.jsonl"
    ).read_text(encoding="utf-8").splitlines()
    assert len(supplement_events) == 2

    completed = client.get("/supplement/HSIL_001")
    assert completed.status_code == 200
    assert "补充复核已完成，可直接更正" in completed.text
    assert "supplement-form" in completed.text
    assert "corrected supplement answer" in completed.text
    assert "scheduleSave" in completed.text

    roi_export = client.get("/export/supplement-roi-csv")
    assert roi_export.status_code == 200
    rows = list(csv.DictReader(io.StringIO(roi_export.text)))
    assert len(rows) == 6
    assert {row["roi_id"] for row in rows} == {f"R{i}" for i in range(1, 7)}
