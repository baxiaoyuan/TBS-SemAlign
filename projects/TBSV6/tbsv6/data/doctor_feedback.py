from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from tbsv6.constants import CONFOUNDERS, DIAGNOSES
from tbsv6.io import atomic_write_json, atomic_write_jsonl, stable_id


def _case_files(root: Path, account: str) -> dict[str, Path]:
    cases = root / account / "cases"
    output: dict[str, Path] = {}
    for path in cases.rglob("*.json"):
        relative = path.relative_to(cases)
        if any(part.startswith(".") for part in relative.parts):
            continue
        output[str(relative)] = path
    return output


def _read(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _roi_index(case: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item.get("roi_id")): item for item in case.get("roi_reviews", [])}


def _negative_roi_signal(review: dict[str, Any]) -> bool:
    return (
        review.get("acceptance") == "rejected"
        or review.get("clarity") in {"blurry", "artifact"}
        or review.get("is_epithelial") == "no"
        or review.get("supports_diagnosis") == "no"
    )


def _positive_roi_signal(review: dict[str, Any]) -> bool:
    return (
        review.get("acceptance") == "accepted"
        and review.get("clarity") in {"clear", "acceptable"}
        and review.get("is_epithelial") == "yes"
        and review.get("supports_diagnosis") == "yes"
    )


def _technical_quality_target(left: dict[str, Any], right: dict[str, Any]) -> int | None:
    clear = all(
        review.get("clarity") in {"clear", "acceptable"} for review in (left, right)
    )
    epithelial = all(review.get("is_epithelial") == "yes" for review in (left, right))
    technical_failure = any(
        review.get("clarity") in {"blurry", "artifact"}
        or review.get("is_epithelial") == "no"
        for review in (left, right)
    )
    if clear and epithelial:
        return 1
    if technical_failure:
        return 0
    return None


def _diagnosis_support_target(left: dict[str, Any], right: dict[str, Any]) -> int | None:
    if all(review.get("supports_diagnosis") == "yes" for review in (left, right)):
        return 1
    if any(review.get("supports_diagnosis") == "no" for review in (left, right)):
        return 0
    return None


def _doctor_confounder_targets(
    left: dict[str, Any], right: dict[str, Any], technical_target: int | None
) -> tuple[dict[str, int], list[str]]:
    targets = {name: 0 for name in CONFOUNDERS}
    valid: set[str] = set(CONFOUNDERS if technical_target == 1 else [])
    comments = " ".join(str(review.get("comment") or "") for review in (left, right))
    mappings = {
        "inflammation": ("炎", "inflamm"),
        "repair": ("修复", "repair"),
        "metaplasia": ("化生", "metaplas"),
        "blood_mucus": ("血", "黏液", "粘液", "mucus", "blood"),
        "debris": ("碎屑", "debris"),
        "out_of_focus": ("模糊", "不清", "失焦", "blurry", "focus"),
        "air_bubble": ("气泡", "bubble"),
        "low_quality": ("低质量", "artifact"),
        "overlap": ("重叠", "overlap"),
        "non_epithelial_dominant": (
            "非上皮",
            "炎细胞",
            "组织细胞",
            "裸核",
            "non-epithelial",
        ),
    }
    lowered = comments.lower()
    for name, tokens in mappings.items():
        if any(token.lower() in lowered for token in tokens):
            targets[name] = 1
            valid.add(name)
    for review in (left, right):
        clarity = review.get("clarity")
        if clarity == "blurry":
            targets["out_of_focus"] = 1
            valid.add("out_of_focus")
        elif clarity == "artifact":
            targets["low_quality"] = 1
            valid.add("low_quality")
        if review.get("is_epithelial") == "no":
            targets["non_epithelial_dominant"] = 1
            valid.add("non_epithelial_dominant")
    return targets, sorted(valid)


def build_consensus(
    reviewers_root: str | Path,
    output_dir: str | Path,
    accounts: tuple[str, str] = ("doctor1", "doctor2"),
    trace_manifest: str | Path | None = None,
    published_root: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(reviewers_root)
    output = Path(output_dir)
    first_files = _case_files(root, accounts[0])
    second_files = _case_files(root, accounts[1])
    common = sorted(set(first_files) & set(second_files))
    if not common:
        raise RuntimeError("No shared reviewed cases were found")

    report_rows: list[dict[str, Any]] = []
    roi_rows: list[dict[str, Any]] = []
    verdict_pairs: Counter[tuple[str, str]] = Counter()
    target_counts: Counter[str] = Counter()
    trace_index: dict[tuple[str, str], dict[str, Any]] = {}
    if trace_manifest is not None:
        trace_path = Path(trace_manifest)
        if trace_path.exists():
            trace_payload = _read(trace_path)
            trace_index = {
                (str(item.get("version")), str(item.get("case_id"))): item
                for item in trace_payload.get("reports", [])
            }
    published = Path(published_root).resolve() if published_root is not None else None

    for relative in common:
        a = _read(first_files[relative])
        b = _read(second_files[relative])
        if a.get("target_label") != b.get("target_label"):
            raise ValueError(f"Reviewer target mismatch: {relative}")
        target = str(a.get("target_label"))
        if target not in DIAGNOSES:
            raise ValueError(f"Unsupported reviewed target {target}: {relative}")
        target_counts[target] += 1
        verdict_pair = (str(a.get("clinical_verdict")), str(b.get("clinical_verdict")))
        verdict_pairs[verdict_pair] += 1
        corrected_a = str(a.get("corrected_diagnosis", ""))
        corrected_b = str(b.get("corrected_diagnosis", ""))
        corrected_consensus = (
            corrected_a if corrected_a == corrected_b and corrected_a in DIAGNOSES else None
        )
        trace = trace_index.get((str(a.get("version")), str(a.get("case_id"))), {})
        report_rows.append(
            {
                "review_key": relative,
                "version": a.get("version"),
                "case_id": a.get("case_id"),
                "target_label": target,
                "model_prediction": a.get("model_prediction"),
                "reviewer_verdicts": {accounts[0]: verdict_pair[0], accounts[1]: verdict_pair[1]},
                "verdict_agreement": verdict_pair[0] == verdict_pair[1],
                "corrected_diagnosis_consensus": corrected_consensus,
                "diagnosis_training_eligible": corrected_consensus is not None,
                "problem_reasons": sorted(
                    set(a.get("problem_reasons") or []) | set(b.get("problem_reasons") or [])
                ),
                "source_image": trace.get("source_image"),
                "source_sample_id": trace.get("source_sample_id"),
            }
        )

        roi_a, roi_b = _roi_index(a), _roi_index(b)
        for roi_id in sorted(set(roi_a) & set(roi_b)):
            left, right = roi_a[roi_id], roi_b[roi_id]
            positive = _positive_roi_signal(left) and _positive_roi_signal(right)
            negative = _negative_roi_signal(left) or _negative_roi_signal(right)
            report_suitability_target = 1 if positive else 0 if negative else None
            technical_target = _technical_quality_target(left, right)
            support_target = _diagnosis_support_target(left, right)
            confounder_targets, confounder_valid = _doctor_confounder_targets(
                left, right, technical_target
            )
            roi_image_path = None
            if published is not None:
                candidate = (
                    published
                    / str(a.get("version"))
                    / "assets"
                    / str(a.get("case_id"))
                    / f"{roi_id}.jpg"
                )
                if candidate.exists():
                    roi_image_path = str(candidate.resolve())
            roi_rows.append(
                {
                    "review_key": relative,
                    "version": a.get("version"),
                    "case_id": a.get("case_id"),
                    "roi_id": roi_id,
                    "diagnosis": target,
                    "clinical_quality_target": technical_target,
                    "technical_quality_target": technical_target,
                    "diagnosis_support_target": support_target,
                    "report_suitability_target": report_suitability_target,
                    "confounder_targets": confounder_targets,
                    "confounder_valid": confounder_valid,
                    "training_eligible": any(
                        value is not None
                        for value in (
                            technical_target,
                            support_target,
                            report_suitability_target,
                        )
                    )
                    or bool(confounder_valid),
                    "feedback_split": "val"
                    if int(stable_id(relative, length=8), 16) % 5 == 0
                    else "train",
                    "roi_image_path": roi_image_path,
                    "source_image": trace.get("source_image"),
                    "source_sample_id": trace.get("source_sample_id"),
                    "reviewers": {accounts[0]: left, accounts[1]: right},
                    "consensus": {
                        "accepted": positive,
                        "hard_negative": negative,
                        "clear": left.get("clarity") in {"clear", "acceptable"}
                        and right.get("clarity") in {"clear", "acceptable"},
                        "epithelial": left.get("is_epithelial") == "yes"
                        and right.get("is_epithelial") == "yes",
                        "supports_diagnosis": left.get("supports_diagnosis") == "yes"
                        and right.get("supports_diagnosis") == "yes",
                    },
                }
            )

    output.mkdir(parents=True, exist_ok=True)
    atomic_write_jsonl(output / "report_consensus.jsonl", report_rows)
    atomic_write_jsonl(output / "roi_consensus.jsonl", roi_rows)
    summary = {
        "shared_reports": len(common),
        "report_rows": len(report_rows),
        "roi_rows": len(roi_rows),
        "diagnosis_training_eligible": sum(r["diagnosis_training_eligible"] for r in report_rows),
        "roi_training_eligible": sum(r["training_eligible"] for r in roi_rows),
        "roi_positive": sum(r["technical_quality_target"] == 1 for r in roi_rows),
        "roi_hard_negative": sum(r["technical_quality_target"] == 0 for r in roi_rows),
        "diagnosis_support_positive": sum(
            r["diagnosis_support_target"] == 1 for r in roi_rows
        ),
        "diagnosis_support_negative": sum(
            r["diagnosis_support_target"] == 0 for r in roi_rows
        ),
        "report_suitable": sum(r["report_suitability_target"] == 1 for r in roi_rows),
        "roi_images_resolved": sum(bool(r.get("roi_image_path")) for r in roi_rows),
        "target_counts": dict(sorted(target_counts.items())),
        "verdict_pairs": {"|".join(pair): count for pair, count in sorted(verdict_pairs.items())},
        "policy": {
            "technical_quality_positive": "both reviewers find the ROI clear or acceptable and epithelial",
            "technical_quality_negative": "either reviewer identifies blur, artifact, or non-epithelial content",
            "diagnosis_support": "support for the target diagnosis is supervised independently from technical quality",
            "confounders": "explicit reviewer fields and comments provide typed confounder supervision",
            "uncertain": "remaining disagreements stay outside the corresponding supervised target",
        },
    }
    atomic_write_json(output / "summary.json", summary)
    return summary
