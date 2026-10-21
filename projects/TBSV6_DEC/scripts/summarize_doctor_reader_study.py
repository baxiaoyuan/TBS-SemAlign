#!/usr/bin/env python3
"""Audit and summarize the two-reader report study without mutating Web data."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable

import cv2
from PIL import Image


DIAGNOSES = ("NILM", "LSIL", "HSIL", "SCC")
REVIEWERS = ("doctor1", "doctor2")
ROI_IDS = tuple(f"R{index}" for index in range(1, 7))
HARD_CONFOUNDERS = {
    "cell_overlap",
    "mucus_debris",
    "non_epithelial",
    "out_of_focus",
    "poor_stain",
}
INITIAL_FIELDS = (
    "overview_readable",
    "roi_coordinates_correct",
    "roi_nonoverlap",
    "diagnosis_acceptable",
    "cell_semantics_correct",
    "morphology_evidence_correct",
    "review_conclusion",
)
SUPPLEMENT_FIELDS = (
    "evidence_sufficiency",
    "contradiction_level",
    "strongest_alternative_diagnosis",
    "target_vs_alternative",
    "overall_compatibility",
    "compatibility_confidence",
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_reviews(root: Path, supplement: bool) -> tuple[dict[tuple[str, str], dict], list[Path]]:
    pattern = (
        "supplements/reviewers/*/cases/*.json"
        if supplement
        else "reviewers/*/cases/*.json"
    )
    rows: dict[tuple[str, str], dict] = {}
    files = sorted(root.glob(pattern))
    for path in files:
        row = _read_json(path)
        key = (str(row["report_id"]), str(row["reviewer"]))
        if key in rows:
            raise RuntimeError(f"Duplicate review key: {key}")
        rows[key] = row
    return rows, files


def _cohen_kappa(first: list[str], second: list[str]) -> dict[str, float | int | None]:
    if len(first) != len(second):
        raise ValueError("Paired ratings have different lengths")
    if not first:
        return {"n": 0, "agreement": None, "kappa": None}
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    ca, cb = Counter(first), Counter(second)
    expected = sum(ca[key] * cb[key] for key in set(ca) | set(cb)) / (n * n)
    kappa = None if math.isclose(expected, 1.0) else (observed - expected) / (1 - expected)
    return {"n": n, "agreement": observed, "kappa": kappa}


def _wilson(successes: int, total: int) -> dict[str, float | int | None]:
    if total == 0:
        return {"successes": successes, "total": total, "rate": None, "ci95": None}
    z = 1.959963984540054
    value = successes / total
    denominator = 1 + z * z / total
    center = (value + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(value * (1 - value) / total + z * z / (4 * total * total))
    radius /= denominator
    return {
        "successes": successes,
        "total": total,
        "rate": value,
        "ci95": [max(0.0, center - radius), min(1.0, center + radius)],
    }


def _rendered_crop_sha(path: Path) -> str:
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Unreadable crop: {path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    height, width = image_rgb.shape[:2]
    if width > 520:
        scale = 520 / width
        image_rgb = cv2.resize(
            image_rgb,
            (520, int(round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    buffer = BytesIO()
    Image.fromarray(image_rgb).save(buffer, format="JPEG", quality=90, optimize=True)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def _extract_displayed_roi_hashes(path: Path) -> dict[str, str]:
    html = path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"<img src='data:image/jpeg;base64,([^']+)' alt='(R[1-6])'>"
    )
    rows: dict[str, str] = {}
    for encoded, roi_id in pattern.findall(html):
        if roi_id in rows:
            raise RuntimeError(f"Duplicate displayed ROI {roi_id} in {path}")
        rows[roi_id] = hashlib.sha256(base64.b64decode(encoded)).hexdigest()
    if tuple(sorted(rows)) != ROI_IDS:
        raise RuntimeError(f"Expected R1-R6 in {path}, found {sorted(rows)}")
    return rows


def _load_relevant_rois(path: Path, record_ids: set[str]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            record_id = str(row["record_id"])
            if record_id in record_ids:
                grouped[record_id].append(row)
    if set(grouped) != record_ids:
        missing = sorted(record_ids - set(grouped))
        raise RuntimeError(f"ROI manifest misses report records: {missing[:5]}")
    return grouped


def _link_displayed_rois(
    reports: list[dict], report_dir: Path, roi_manifest: Path
) -> list[dict]:
    grouped = _load_relevant_rois(
        roi_manifest, {str(row["source_record_id"]) for row in reports}
    )
    result = []
    for report in reports:
        record_id = str(report["source_record_id"])
        candidate_by_hash: dict[str, list[dict]] = defaultdict(list)
        for row in grouped[record_id]:
            candidate_by_hash[_rendered_crop_sha(Path(row["crop_path"]))].append(row)
        displayed = _extract_displayed_roi_hashes(report_dir / str(report["filename"]))
        for display_roi_id in ROI_IDS:
            matches = candidate_by_hash[displayed[display_roi_id]]
            if len(matches) != 1:
                raise RuntimeError(
                    f"{report['report_id']} {display_roi_id}: expected one exact crop match, "
                    f"found {len(matches)}"
                )
            row = matches[0]
            result.append(
                {
                    "report_id": report["report_id"],
                    "display_roi_id": display_roi_id,
                    "label": report["label"],
                    "source_record_id": record_id,
                    "source_group_id": report["source_group_id"],
                    "source_roi_id": row["roi_id"],
                    "source_box_xyxy": row["source_box_xyxy"],
                    "crop_path": row["crop_path"],
                    "displayed_jpeg_sha256": displayed[display_roi_id],
                    "crop_file_sha256": _sha256(Path(row["crop_path"])),
                }
            )
    return result


def _paired_values(
    rows: dict[tuple[str, str], dict], report_ids: Iterable[str], field: str
) -> tuple[list[str], list[str]]:
    first, second = [], []
    for report_id in report_ids:
        a = rows[(report_id, REVIEWERS[0])].get(field)
        b = rows[(report_id, REVIEWERS[1])].get(field)
        if a not in (None, "") and b not in (None, ""):
            first.append(str(a))
            second.append(str(b))
    return first, second


def _reader_endpoint(row: dict) -> dict[str, bool]:
    correct = str(row["model_prediction"]) == str(row["label"])
    sufficient = row["evidence_sufficiency"] == "sufficient"
    no_strong_contradiction = row["contradiction_level"] != "strong"
    compatible = row["overall_compatibility"] == "compatible"
    return {
        "model_correct": correct,
        "evidence_sufficient": sufficient,
        "no_strong_contradiction": no_strong_contradiction,
        "overall_compatible": compatible,
        "evidence_qualified_correct": correct and sufficient and no_strong_contradiction,
    }


def _summarize(
    reports: list[dict], initial: dict[tuple[str, str], dict], supplement: dict[tuple[str, str], dict]
) -> dict:
    report_ids = [str(row["report_id"]) for row in reports]
    agreement = {}
    for field in INITIAL_FIELDS:
        agreement[f"initial.{field}"] = _cohen_kappa(*_paired_values(initial, report_ids, field))
    for field in SUPPLEMENT_FIELDS:
        agreement[f"supplement.{field}"] = _cohen_kappa(
            *_paired_values(supplement, report_ids, field)
        )

    roi_first, roi_second = [], []
    for report_id in report_ids:
        by_reviewer = []
        for reviewer in REVIEWERS:
            by_reviewer.append(
                {row["roi_id"]: row for row in initial[(report_id, reviewer)]["roi_reviews"]}
            )
        for roi_id in ROI_IDS:
            roi_first.append(str(by_reviewer[0][roi_id]["status"]))
            roi_second.append(str(by_reviewer[1][roi_id]["status"]))
    agreement["initial.roi_status"] = _cohen_kappa(roi_first, roi_second)

    endpoints: dict[str, Any] = {"by_reader": {}, "strict_two_reader": {}, "per_class": {}}
    for reviewer in REVIEWERS:
        values = [_reader_endpoint(supplement[(report_id, reviewer)]) for report_id in report_ids]
        endpoints["by_reader"][reviewer] = {
            key: _wilson(sum(value[key] for value in values), len(values)) for key in values[0]
        }
    paired = [
        (
            _reader_endpoint(supplement[(report_id, REVIEWERS[0])]),
            _reader_endpoint(supplement[(report_id, REVIEWERS[1])]),
        )
        for report_id in report_ids
    ]
    for key in paired[0][0]:
        endpoints["strict_two_reader"][key] = _wilson(
            sum(first[key] and second[key] for first, second in paired), len(paired)
        )
    for label in DIAGNOSES:
        selected = [
            report_id
            for report_id in report_ids
            if supplement[(report_id, REVIEWERS[0])]["label"] == label
        ]
        endpoints["per_class"][label] = {}
        for reviewer in REVIEWERS:
            values = [_reader_endpoint(supplement[(report_id, reviewer)]) for report_id in selected]
            endpoints["per_class"][label][reviewer] = {
                key: _wilson(sum(value[key] for value in values), len(values)) for key in values[0]
            }

    roi_metrics = {}
    for reviewer in REVIEWERS:
        support = 0
        total = 0
        any_confounded = 0
        any_hard_confounded = 0
        for report_id in report_ids:
            initial_rois = initial[(report_id, reviewer)]["roi_reviews"]
            supplement_rois = supplement[(report_id, reviewer)]["roi_reviews"]
            support += sum(row["status"] == "supports" for row in initial_rois)
            total += len(initial_rois)
            confounders = [set(row.get("confounders_present") or []) for row in supplement_rois]
            any_confounded += any(confounder for confounder in confounders)
            any_hard_confounded += any(confounder & HARD_CONFOUNDERS for confounder in confounders)
        roi_metrics[reviewer] = {
            "support_precision_at_6": _wilson(support, total),
            "top6_any_confounder_intrusion": _wilson(any_confounded, len(report_ids)),
            "top6_hard_confounder_intrusion": _wilson(any_hard_confounded, len(report_ids)),
        }
    return {"agreement": agreement, "clinical_endpoints": endpoints, "roi_metrics": roi_metrics}


def _format_rate(metric: dict) -> str:
    if metric["rate"] is None:
        return "NA"
    low, high = metric["ci95"]
    return f"{100 * metric['rate']:.1f}% ({100 * low:.1f}–{100 * high:.1f}%)"


def _write_markdown(path: Path, summary: dict, audit: dict) -> None:
    lines = [
        "# Two-reader doctor review summary",
        "",
        "This is a read-only snapshot analysis. The live Web annotation directory was not modified.",
        "",
        f"- Reports: {audit['report_count']} (50 per class)",
        f"- Initial reviews: {audit['initial_review_count']}",
        f"- Supplement reviews: {audit['supplement_review_count']}",
        f"- Exact displayed ROI linkages: {audit['roi_linkage_count']}",
        f"- Incomplete initial review records: {audit['incomplete_initial_count']}",
        "",
        "## Clinical endpoints",
        "",
        "| Endpoint | Reader 1 | Reader 2 | Strict two-reader agreement |",
        "|---|---:|---:|---:|",
    ]
    clinical = summary["clinical_endpoints"]
    for key in (
        "model_correct",
        "evidence_sufficient",
        "no_strong_contradiction",
        "overall_compatible",
        "evidence_qualified_correct",
    ):
        lines.append(
            f"| {key} | {_format_rate(clinical['by_reader']['doctor1'][key])} | "
            f"{_format_rate(clinical['by_reader']['doctor2'][key])} | "
            f"{_format_rate(clinical['strict_two_reader'][key])} |"
        )
    lines.extend(
        [
            "",
            "The strict evidence-qualified endpoint requires a correct displayed diagnosis, sufficient "
            "evidence, and no strong contradiction from both readers. This selected report cohort is "
            "not an untouched diagnostic test cohort.",
            "",
            "## Agreement",
            "",
            "| Field | N | Raw agreement | Cohen kappa |",
            "|---|---:|---:|---:|",
        ]
    )
    for key, value in summary["agreement"].items():
        agreement = "NA" if value["agreement"] is None else f"{value['agreement']:.3f}"
        kappa = "NA" if value["kappa"] is None else f"{value['kappa']:.3f}"
        lines.append(f"| {key} | {value['n']} | {agreement} | {kappa} |")
    lines.extend(
        [
            "",
            "## Scope limitations",
            "",
            "- Reports were selected after model correctness, confidence, quality, and confounder gates; "
            "rates must not be presented as unbiased diagnostic accuracy.",
            "- The annotations directly evaluate the displayed Full-system reports. They do not provide "
            "reader labels for variant-specific Top-6 selections, so they cannot by themselves establish "
            "a fair five-variant reader comparison.",
            "- Top-6 confounder intrusion is report-level intrusion, not hard-confounder FPR. FPR requires "
            "a preregistered negative denominator and a model prediction threshold on the same ROI set.",
            "- Reader-specific values and disagreements are retained; no disagreement is silently overwritten.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviews-root", type=Path, required=True)
    parser.add_argument("--report-manifest", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--roi-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    manifest = _read_json(args.report_manifest)
    reports = list(manifest["reports"])
    if len(reports) != 200 or Counter(row["label"] for row in reports) != Counter(
        {label: 50 for label in DIAGNOSES}
    ):
        raise RuntimeError("Reader-study manifest is not the locked 4x50 cohort")
    if len({row["report_id"] for row in reports}) != 200:
        raise RuntimeError("Report IDs are not unique")

    initial, initial_files = _load_reviews(args.reviews_root, supplement=False)
    supplement, supplement_files = _load_reviews(args.reviews_root, supplement=True)
    expected = {(str(row["report_id"]), reviewer) for row in reports for reviewer in REVIEWERS}
    if set(initial) != expected or set(supplement) != expected:
        raise RuntimeError("Initial/supplement reviews are not an exact 200 x 2 grid")
    for key in expected:
        report_id, _ = key
        expected_label = next(row["label"] for row in reports if row["report_id"] == report_id)
        for rows in (initial, supplement):
            row = rows[key]
            if row["label"] != expected_label:
                raise RuntimeError(f"Label mismatch for {key}")
            if [entry["roi_id"] for entry in row["roi_reviews"]] != list(ROI_IDS):
                raise RuntimeError(f"ROI slots are not R1-R6 for {key}")

    incomplete_initial = []
    for key, row in sorted(initial.items()):
        missing = [field for field in INITIAL_FIELDS if row.get(field) in (None, "")]
        missing.extend(
            field
            for field in ("epithelial_roi_count", "supporting_roi_count")
            if row.get(field) in (None, "")
        )
        if missing:
            incomplete_initial.append({"report_id": key[0], "reviewer": key[1], "missing": missing})

    linkages = _link_displayed_rois(reports, args.report_dir, args.roi_manifest)
    summary = _summarize(reports, initial, supplement)
    audit = {
        "status": "usable_with_declared_limitations",
        "live_web_mutated": False,
        "report_count": len(reports),
        "initial_review_count": len(initial),
        "supplement_review_count": len(supplement),
        "roi_linkage_count": len(linkages),
        "incomplete_initial_count": len(incomplete_initial),
        "incomplete_initial": incomplete_initial,
        "review_revisions_greater_than_one": sum(
            int(row.get("revision", 1)) > 1 for row in list(initial.values()) + list(supplement.values())
        ),
        "source_hashes": {
            "report_manifest": _sha256(args.report_manifest),
            "roi_manifest": _sha256(args.roi_manifest),
            "initial_review_files": {str(path): _sha256(path) for path in initial_files},
            "supplement_review_files": {str(path): _sha256(path) for path in supplement_files},
            "report_html_files": {
                str(args.report_dir / row["filename"]): _sha256(args.report_dir / row["filename"])
                for row in reports
            },
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "input_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "reader_study_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "roi_linkage.jsonl").open("w", encoding="utf-8") as handle:
        for row in linkages:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    _write_markdown(args.output_dir / "reader_study_summary.md", summary, audit)
    print(json.dumps({**{k: audit[k] for k in audit if k != "source_hashes"}, "output": str(args.output_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
