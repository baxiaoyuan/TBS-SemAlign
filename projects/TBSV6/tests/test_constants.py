from tbsv6.constants import normalize_diagnosis


def test_normalize_four_class_aliases() -> None:
    assert normalize_diagnosis("NILM") == "NILM"
    assert normalize_diagnosis("low-grade squamous intraepithelial lesion") == "LSIL"
    assert normalize_diagnosis("high_squamous_intra-epithelial_lesion") == "HSIL"
    assert normalize_diagnosis("Squamous cell carcinoma") == "SCC"
    assert normalize_diagnosis("ASC-US") is None

