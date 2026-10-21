import json
from pathlib import Path

from tbsv6.data.doctor_feedback import build_consensus
from tbsv6.io import read_jsonl


def _review(account: str, positive: bool) -> dict:
    roi = {
        "roi_id": "R1",
        "is_epithelial": "yes" if positive else "no",
        "supports_diagnosis": "yes" if positive else "no",
        "clarity": "clear" if positive else "artifact",
        "acceptance": "accepted" if positive else "rejected",
        "comment": "",
    }
    return {
        "version": "TBSV3",
        "case_id": "LSIL_001",
        "target_label": "LSIL",
        "model_prediction": "LSIL",
        "clinical_verdict": "accepted" if positive else "rejected",
        "corrected_diagnosis": "LSIL",
        "problem_reasons": [],
        "roi_reviews": [roi],
        "reviewer_account": account,
    }


def test_two_reader_consensus_and_hidden_file_exclusion(tmp_path: Path) -> None:
    reviewers = tmp_path / "reviewers"
    for account in ("doctor1", "doctor2"):
        case_dir = reviewers / account / "cases" / "TBSV3"
        case_dir.mkdir(parents=True)
        (case_dir / "LSIL_001.json").write_text(
            json.dumps(_review(account, positive=True)), encoding="utf-8"
        )
        hidden = case_dir / ".ipynb_checkpoints"
        hidden.mkdir()
        (hidden / "stale.json").write_text("{}", encoding="utf-8")
    output = tmp_path / "output"
    summary = build_consensus(reviewers, output)
    rows = list(read_jsonl(output / "roi_consensus.jsonl"))
    assert summary["shared_reports"] == 1
    assert summary["roi_positive"] == 1
    assert rows[0]["clinical_quality_target"] == 1
    assert rows[0]["training_eligible"] is True


def test_either_reader_can_define_hard_negative(tmp_path: Path) -> None:
    reviewers = tmp_path / "reviewers"
    values = {"doctor1": True, "doctor2": False}
    for account, positive in values.items():
        case_dir = reviewers / account / "cases" / "TBSV3"
        case_dir.mkdir(parents=True)
        (case_dir / "LSIL_001.json").write_text(
            json.dumps(_review(account, positive=positive)), encoding="utf-8"
        )
    output = tmp_path / "output"
    summary = build_consensus(reviewers, output)
    rows = list(read_jsonl(output / "roi_consensus.jsonl"))
    assert summary["roi_hard_negative"] == 1
    assert rows[0]["clinical_quality_target"] == 0

