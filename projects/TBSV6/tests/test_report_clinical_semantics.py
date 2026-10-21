import pytest

from tbsv6.reporting.generator import (
    DIAGNOSIS_EVIDENCE,
    _morphology_candidates,
    _morphology_text,
    _semantic_candidate,
)


def test_hsil_semantic_candidate_cannot_be_koilocyte() -> None:
    probabilities = {
        "koilocyte": 0.99,
        "high_grade_dysplastic": 0.41,
    }
    name, chinese, score = _semantic_candidate("HSIL", probabilities)
    assert name == "high_grade_dysplastic"
    assert chinese == "高级别异型鳞状细胞"
    assert score == 0.41


def test_scc_morphology_uses_only_clinically_compatible_names() -> None:
    probabilities = {
        "perinuclear_halo": 0.99,
        "hyperchromasia": 0.82,
        "coarse_chromatin": 0.73,
        "high_nc_ratio": 0.62,
    }
    selected = _morphology_candidates("SCC", probabilities)
    assert selected
    assert all(name in DIAGNOSIS_EVIDENCE["SCC"] for name, _, _ in selected)
    assert all(name != "perinuclear_halo" for name, _, _ in selected)


def test_nilm_reports_absence_of_combined_atypia() -> None:
    text, match, strong = _morphology_text(
        "NILM", {"nuclear_enlargement": 0.12, "high_nc_ratio": 0.18}
    )
    assert text == "未检出明确异型形态证据组合"
    assert match == pytest.approx(0.82)
    assert strong is True


def test_low_confidence_positive_evidence_is_marked_weak() -> None:
    probabilities = {name: 0.2 for name in DIAGNOSIS_EVIDENCE["LSIL"]}
    selected = _morphology_candidates("LSIL", probabilities)
    assert len(selected) == 2
    assert all(strong is False for _, _, strong in selected)
