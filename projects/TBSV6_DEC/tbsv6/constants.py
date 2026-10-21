from __future__ import annotations

import re

DIAGNOSES = ("NILM", "LSIL", "HSIL", "SCC")
DIAGNOSIS_TO_INDEX = {name: idx for idx, name in enumerate(DIAGNOSES)}

CELL_PHENOTYPES = (
    "superficial_intermediate",
    "parabasal_basal",
    "glandular",
    "metaplastic",
    "repair",
    "atrophic",
    "koilocyte",
    "low_grade_dysplastic",
    "high_grade_dysplastic",
    "squamous_carcinoma",
    "inflammatory",
    "non_epithelial",
)

MORPHOLOGY_EVIDENCE = (
    "nuclear_enlargement",
    "hyperchromasia",
    "high_nc_ratio",
    "irregular_nuclear_membrane",
    "coarse_chromatin",
    "perinuclear_halo",
    "binucleation_multinucleation",
    "cell_crowding",
)

CONFOUNDERS = (
    "inflammation",
    "repair",
    "metaplasia",
    "blood_mucus",
    "debris",
    "out_of_focus",
    "air_bubble",
    "low_quality",
    "overlap",
    "non_epithelial_dominant",
)

POSITIVE_DIAGNOSES = frozenset({"LSIL", "HSIL", "SCC"})

LABEL_ALIASES = {
    "NEGATIVE": "NILM",
    "NORMAL": "NILM",
    "NILM": "NILM",
    "LOW SQUAMOUS INTRA EPITHELIAL LESION": "LSIL",
    "LOW GRADE SQUAMOUS INTRAEPITHELIAL LESION": "LSIL",
    "LSIL": "LSIL",
    "HIGH SQUAMOUS INTRA EPITHELIAL LESION": "HSIL",
    "HIGH GRADE SQUAMOUS INTRAEPITHELIAL LESION": "HSIL",
    "HSIL": "HSIL",
    "SQUAMOUS CELL CARCINOMA": "SCC",
    "SCC": "SCC",
}


def normalize_diagnosis(value: str | None) -> str | None:
    if value is None:
        return None
    key = re.sub(r"[-_/]+", " ", str(value).strip().upper())
    key = " ".join(key.split())
    return LABEL_ALIASES.get(key)
