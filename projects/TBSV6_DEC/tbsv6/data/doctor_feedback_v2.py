from __future__ import annotations

import base64
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tbsv6.constants import CELL_PHENOTYPES, CONFOUNDERS, DIAGNOSES, MORPHOLOGY_EVIDENCE
from tbsv6.io import atomic_write_json, atomic_write_jsonl


SCHEMA_VERSION = "tbsv6_doctor_consensus_v2"

CELL_TYPE_MAP = {
    "normal_squamous_epithelial": "superficial_intermediate",
    "basal_parabasal": "parabasal_basal",
    "normal_glandular_epithelial": "glandular",
    "koilocyte_lsil": "koilocyte",
    "dysplastic_hsil": "high_grade_dysplastic",
    "scc": "squamous_carcinoma",
    "inflammatory": "inflammatory",
    "non_epithelial": "non_epithelial",
}

EVIDENCE_MAP = {
    "hyperchromasia": "hyperchromasia",
    "high_nc_ratio": "high_nc_ratio",
    "irregular_nuclear_membrane": "irregular_nuclear_membrane",
    "coarse_chromatin": "coarse_chromatin",
    "binucleation_multinucleation": "binucleation_multinucleation",
}

CONFOUNDER_MAP = {
    "inflammation": "inflammation",
    "repair": "repair",
    "metaplasia": "metaplasia",
    "cell_overlap": "overlap",
    "out_of_focus": "out_of_focus",
    "non_epithelial": "non_epithelial_dominant",
    "poor_stain": "low_quality",
}

EPITHELIAL_PHENOTYPES = frozenset(
    {
        "superficial_intermediate",
        "parabasal_basal",
        "glandular",
        "koilocyte",
        "high_grade_dysplastic",
        "squamous_carcinoma",
    }
)
NON_EVIDENCE_TYPES = frozenset({"inflammatory", "non_epithelial", "unassessable"})

_ROI_CARD = re.compile(
    r"<article\s+class=['\"]roi-card['\"]>(.*?)</article>", re.DOTALL | re.IGNORECASE
)
_ROI_ID = re.compile(r"<h3>\s*(R[1-6])\s*</h3>", re.IGNORECASE)
_JPEG_DATA = re.compile(
    r"<img\s+src=['\"]data:image/jpeg;base64,([^'\"]+)['\"]",
    re.DOTALL | re.IGNORECASE,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _index_cases(root: Path, reviewer: str) -> dict[str, Path]:
    case_dir = root / reviewer / "cases"
    return {path.stem: path for path in sorted(case_dir.glob("*.json"))}


def _roi_index(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("roi_id")): row for row in payload.get("roi_reviews", [])}


def _extract_roi_jpegs(html_path: Path) -> dict[str, bytes]:
    text = html_path.read_text(encoding="utf-8")
    output: dict[str, bytes] = {}
    for card in _ROI_CARD.findall(text):
        roi_match = _ROI_ID.search(card)
        image_match = _JPEG_DATA.search(card)
        if not roi_match or not image_match:
            raise ValueError(f"Malformed ROI card in {html_path}")
        roi_id = roi_match.group(1).upper()
        if roi_id in output:
            raise ValueError(f"Duplicate {roi_id} in {html_path}")
        try:
            payload = base64.b64decode(image_match.group(1), validate=True)
        except ValueError as error:
            raise ValueError(f"Invalid base64 for {roi_id} in {html_path}") from error
        if not payload.startswith(b"\xff\xd8") or not payload.endswith(b"\xff\xd9"):
            raise ValueError(f"Invalid JPEG for {roi_id} in {html_path}")
        output[roi_id] = payload
    expected = {f"R{index}" for index in range(1, 7)}
    if set(output) != expected:
        raise ValueError(f"Expected R1-R6 in {html_path}, found {sorted(output)}")
    return output


def _assign_group_splits(reports: list[dict[str, Any]]) -> dict[str, str]:
    labels_by_group: dict[str, set[str]] = defaultdict(set)
    for report in reports:
        labels_by_group[str(report["source_group_id"])].add(str(report["label"]))
    conflicts = {group: labels for group, labels in labels_by_group.items() if len(labels) != 1}
    if conflicts:
        raise ValueError(f"Diagnosis-conflicting doctor groups: {sorted(conflicts)}")
    groups_by_label: dict[str, list[str]] = defaultdict(list)
    for group, labels in labels_by_group.items():
        groups_by_label[next(iter(labels))].append(group)
    split: dict[str, str] = {}
    for label, groups in sorted(groups_by_label.items()):
        ranked = sorted(
            groups,
            key=lambda group: hashlib.sha256(
                f"doctor-consensus-v2|{label}|{group}".encode()
            ).hexdigest(),
        )
        validation_count = max(1, round(len(ranked) * 0.2))
        for index, group in enumerate(ranked):
            split[group] = "val" if index < validation_count else "train"
    return split


def _binary_consensus(
    left: set[str], right: set[str], mapping: dict[str, str], universe: tuple[str, ...]
) -> tuple[dict[str, int], list[str]]:
    targets = {name: 0 for name in universe}
    valid: list[str] = []
    for source, target in mapping.items():
        left_value = source in left
        right_value = source in right
        if left_value == right_value:
            targets[target] = int(left_value)
            valid.append(target)
    return targets, valid


def _report_consensus(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "diagnosis_acceptable",
        "evidence_sufficiency",
        "contradiction_level",
        "strongest_alternative_diagnosis",
        "target_vs_alternative",
        "overall_compatibility",
        "review_conclusion",
    )
    output: dict[str, Any] = {}
    for field in fields:
        a, b = left.get(field), right.get(field)
        output[field] = a if a == b and a not in {None, "", "uncertain"} else None
    return output


def build_current_doctor_consensus(
    reports_root: str | Path,
    reviews_root: str | Path,
    output_root: str | Path,
    reviewers: tuple[str, str] = ("doctor1", "doctor2"),
) -> dict[str, Any]:
    """Build a read-only, two-reader exact-consensus training snapshot.

    Raw Web files are never changed. Displayed ROI JPEGs are copied from the immutable
    report HTML into ``output_root`` and bound to their source files by SHA-256.
    """

    reports = Path(reports_root).resolve()
    reviews = Path(reviews_root).resolve()
    output = Path(output_root).resolve()
    manifest_path = reports / "manifest.json"
    manifest = _read(manifest_path)
    manifest_rows = manifest.get("reports", [])
    report_index = {str(row["report_id"]): row for row in manifest_rows}
    if len(report_index) != len(manifest_rows) or not report_index:
        raise ValueError("Report manifest has duplicate or zero report IDs")
    split_by_group = _assign_group_splits(manifest_rows)

    primary = {reviewer: _index_cases(reviews / "reviewers", reviewer) for reviewer in reviewers}
    supplements = {
        reviewer: _index_cases(reviews / "supplements" / "reviewers", reviewer)
        for reviewer in reviewers
    }
    expected = set(report_index)
    for reviewer in reviewers:
        if set(primary[reviewer]) != expected or set(supplements[reviewer]) != expected:
            raise ValueError(f"Incomplete doctor records for {reviewer}")

    image_root = output / "roi_images"
    image_root.mkdir(parents=True, exist_ok=True)
    roi_rows: list[dict[str, Any]] = []
    report_rows: list[dict[str, Any]] = []
    input_files = [manifest_path]
    exclusions: Counter[str] = Counter()

    for report_id, trace in sorted(report_index.items()):
        html_path = reports / str(trace["filename"])
        images = _extract_roi_jpegs(html_path)
        input_files.append(html_path)
        primary_payloads = [_read(primary[r][report_id]) for r in reviewers]
        supplement_payloads = [_read(supplements[r][report_id]) for r in reviewers]
        input_files.extend(primary[r][report_id] for r in reviewers)
        input_files.extend(supplements[r][report_id] for r in reviewers)
        label = str(trace["label"])
        if label not in DIAGNOSES:
            raise ValueError(f"Unsupported label {label} for {report_id}")
        for payload in primary_payloads + supplement_payloads:
            if payload.get("report_id") != report_id or payload.get("label") != label:
                raise ValueError(f"Review identity mismatch for {report_id}")
        group_id = str(trace["source_group_id"])
        split = split_by_group[group_id]
        report_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "report_id": report_id,
                "diagnosis": label,
                "source_group_id": group_id,
                "source_record_id": trace["source_record_id"],
                "feedback_split": split,
                "consensus": _report_consensus(
                    primary_payloads[0] | supplement_payloads[0],
                    primary_payloads[1] | supplement_payloads[1],
                ),
                "review_revisions": {
                    reviewer: {
                        "primary": primary_payloads[index].get("revision"),
                        "supplement": supplement_payloads[index].get("revision"),
                    }
                    for index, reviewer in enumerate(reviewers)
                },
            }
        )
        primary_rois = [_roi_index(payload) for payload in primary_payloads]
        supplement_rois = [_roi_index(payload) for payload in supplement_payloads]
        for roi_id in (f"R{index}" for index in range(1, 7)):
            if any(roi_id not in index for index in primary_rois + supplement_rois):
                raise ValueError(f"Missing {roi_id} review for {report_id}")
            a_primary, b_primary = primary_rois[0][roi_id], primary_rois[1][roi_id]
            a_supp, b_supp = supplement_rois[0][roi_id], supplement_rois[1][roi_id]
            status_a, status_b = a_primary.get("status"), b_primary.get("status")
            support_target = None
            if status_a == status_b == "supports":
                support_target = 1
            elif status_a == status_b == "does_not_support":
                support_target = 0

            source_cell_a = str(a_supp.get("corrected_cell_type") or "")
            source_cell_b = str(b_supp.get("corrected_cell_type") or "")
            phenotype_target = None
            if source_cell_a == source_cell_b:
                phenotype_target = CELL_TYPE_MAP.get(source_cell_a)
                if phenotype_target is None:
                    exclusions[f"cell_type:{source_cell_a or 'empty'}"] += 1
            else:
                exclusions["cell_type:reader_disagreement"] += 1

            evidence_targets = {name: 0 for name in MORPHOLOGY_EVIDENCE}
            evidence_valid: list[str] = []
            if (
                a_supp.get("evidence_assessability")
                == b_supp.get("evidence_assessability")
                == "yes"
            ):
                evidence_targets, evidence_valid = _binary_consensus(
                    set(a_supp.get("evidence_present") or []),
                    set(b_supp.get("evidence_present") or []),
                    EVIDENCE_MAP,
                    MORPHOLOGY_EVIDENCE,
                )
            else:
                exclusions["evidence:not_jointly_assessable"] += 1

            confounder_targets = {name: 0 for name in CONFOUNDERS}
            confounder_valid: list[str] = []
            if (
                a_supp.get("confounder_assessability")
                == b_supp.get("confounder_assessability")
                == "yes"
            ):
                confounder_targets, confounder_valid = _binary_consensus(
                    set(a_supp.get("confounders_present") or []),
                    set(b_supp.get("confounders_present") or []),
                    CONFOUNDER_MAP,
                    CONFOUNDERS,
                )
            else:
                exclusions["confounder:not_jointly_assessable"] += 1

            clinical_quality_target = None
            if phenotype_target in EPITHELIAL_PHENOTYPES and evidence_valid:
                clinical_quality_target = 1
            elif (
                source_cell_a == source_cell_b
                and source_cell_a in NON_EVIDENCE_TYPES
            ) or (
                a_supp.get("evidence_assessability")
                == b_supp.get("evidence_assessability")
                == "no"
            ):
                clinical_quality_target = 0

            jpeg = images[roi_id]
            image_path = image_root / f"{report_id}_{roi_id}.jpg"
            image_path.write_bytes(jpeg)
            roi_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "report_id": report_id,
                    "roi_id": roi_id,
                    "source_group_id": group_id,
                    "source_record_id": trace["source_record_id"],
                    "diagnosis": label,
                    "feedback_split": split,
                    "roi_image_path": str(image_path),
                    "roi_image_sha256": hashlib.sha256(jpeg).hexdigest(),
                    "report_html_sha256": _sha256(html_path),
                    "clinical_quality_target": clinical_quality_target,
                    "diagnosis_support_target": support_target,
                    "report_suitability_target": support_target,
                    "phenotype_target": phenotype_target,
                    "phenotype_valid": phenotype_target is not None,
                    "evidence_targets": evidence_targets,
                    "evidence_valid": evidence_valid,
                    "confounder_targets": confounder_targets,
                    "confounder_valid": confounder_valid,
                    "training_eligible": any(
                        (
                            clinical_quality_target is not None,
                            support_target is not None,
                            phenotype_target is not None,
                            bool(evidence_valid),
                            bool(confounder_valid),
                        )
                    ),
                    "review_revisions": {
                        reviewer: {
                            "primary": primary_payloads[index].get("revision"),
                            "supplement": supplement_payloads[index].get("revision"),
                        }
                        for index, reviewer in enumerate(reviewers)
                    },
                }
            )

    atomic_write_jsonl(output / "report_consensus.jsonl", report_rows)
    atomic_write_jsonl(output / "roi_consensus.jsonl", roi_rows)
    file_hashes = {str(path): _sha256(path) for path in sorted(set(input_files))}
    summary = {
        "schema_version": SCHEMA_VERSION,
        "policy": "two_reader_exact_consensus_only",
        "raw_web_files_modified": False,
        "reports": len(report_rows),
        "source_groups": len({row["source_group_id"] for row in report_rows}),
        "roi_rows": len(roi_rows),
        "split_reports": dict(Counter(row["feedback_split"] for row in report_rows)),
        "split_groups": dict(
            Counter(split_by_group[group] for group in split_by_group)
        ),
        "clinical_quality_valid": sum(
            row["clinical_quality_target"] is not None for row in roi_rows
        ),
        "support_valid": sum(row["diagnosis_support_target"] is not None for row in roi_rows),
        "phenotype_valid": sum(row["phenotype_valid"] for row in roi_rows),
        "evidence_valid_entries": sum(len(row["evidence_valid"]) for row in roi_rows),
        "confounder_valid_entries": sum(len(row["confounder_valid"]) for row in roi_rows),
        "training_eligible": sum(row["training_eligible"] for row in roi_rows),
        "excluded_or_ambiguous": dict(sorted(exclusions.items())),
        "input_sha256": file_hashes,
        "output_sha256": {},
    }
    atomic_write_json(output / "summary.json", summary)
    summary["output_sha256"] = {
        "report_consensus.jsonl": _sha256(output / "report_consensus.jsonl"),
        "roi_consensus.jsonl": _sha256(output / "roi_consensus.jsonl"),
    }
    atomic_write_json(output / "summary.json", summary)
    return summary
