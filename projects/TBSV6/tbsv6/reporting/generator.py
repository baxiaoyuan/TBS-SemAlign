from __future__ import annotations

import base64
import html
import json
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from tbsv6.constants import CELL_PHENOTYPES, CONFOUNDERS, DIAGNOSES, MORPHOLOGY_EVIDENCE
from tbsv6.data.datasets import image_tensor, read_rgb
from tbsv6.io import atomic_write_json, read_jsonl
from tbsv6.models import TBSSemProto, build_semproto, hierarchical_diagnosis_probability
from tbsv6.models.riva_crossfit import (
    build_case_adapter_feature,
    build_roi_adapter_feature,
    linear_adapter_probability,
    promote_scc_probability,
)
from tbsv6.models.roi_selection import ROICandidate, select_distinct_rois
from tbsv6.training.runtime import autocast_context, resolve_device

EVIDENCE_ZH = {
    "nuclear_enlargement": "核增大",
    "hyperchromasia": "核深染",
    "high_nc_ratio": "高 N/C 比",
    "irregular_nuclear_membrane": "核膜不规则",
    "coarse_chromatin": "染色质粗糙",
    "perinuclear_halo": "核周空晕",
    "binucleation_multinucleation": "双核/多核",
    "cell_crowding": "细胞拥挤",
}
CONFOUNDER_ZH = {
    "inflammation": "炎症",
    "repair": "修复",
    "metaplasia": "化生",
    "blood_mucus": "血液/黏液",
    "debris": "碎屑",
    "out_of_focus": "失焦",
    "air_bubble": "气泡",
    "low_quality": "低质量",
    "overlap": "严重重叠",
    "non_epithelial_dominant": "非上皮细胞主导",
}

PHENOTYPE_ZH = {
    "superficial_intermediate": "成熟表层/中层鳞状细胞",
    "parabasal_basal": "底层/旁基底细胞",
    "glandular": "腺细胞",
    "metaplastic": "化生细胞",
    "repair": "修复细胞",
    "atrophic": "萎缩型细胞",
    "koilocyte": "挖空细胞",
    "low_grade_dysplastic": "低级别异型鳞状细胞",
    "high_grade_dysplastic": "高级别异型鳞状细胞",
    "squamous_carcinoma": "鳞状细胞癌细胞",
    "inflammatory": "炎症细胞",
    "non_epithelial": "非上皮细胞",
}

# The semantic search space is constrained by the case diagnosis.  The displayed
# result remains a model candidate, but clinically incompatible phenotype names
# are never presented as supporting evidence for that diagnosis.
DIAGNOSIS_PHENOTYPES = {
    "NILM": ("superficial_intermediate", "glandular", "metaplastic"),
    "LSIL": ("koilocyte", "low_grade_dysplastic"),
    "HSIL": ("high_grade_dysplastic",),
    "SCC": ("squamous_carcinoma",),
}

DIAGNOSIS_EVIDENCE = {
    "NILM": (),
    "LSIL": (
        "perinuclear_halo",
        "nuclear_enlargement",
        "binucleation_multinucleation",
        "hyperchromasia",
        "irregular_nuclear_membrane",
        "coarse_chromatin",
    ),
    "HSIL": (
        "high_nc_ratio",
        "hyperchromasia",
        "irregular_nuclear_membrane",
        "coarse_chromatin",
        "nuclear_enlargement",
        "cell_crowding",
    ),
    "SCC": (
        "nuclear_enlargement",
        "hyperchromasia",
        "high_nc_ratio",
        "irregular_nuclear_membrane",
        "coarse_chromatin",
        "cell_crowding",
    ),
}

TBS_DIAGNOSIS_TEXT = {
    "NILM": (
        "未见上皮内病变或恶性细胞（NILM）。模型在当前病例中未形成支持 "
        "LSIL、HSIL 或 SCC 的稳定异型形态组合；最终阴性结论仍需结合全片筛查。"
    ),
    "LSIL": (
        "低级别鳞状上皮内病变（LSIL）。重点复核挖空细胞或低级别异型鳞状细胞，"
        "以及核增大、核深染、核膜不规则、核周空晕和双核/多核等相互支持的形态组合。"
    ),
    "HSIL": (
        "高级别鳞状上皮内病变（HSIL）。重点复核高级别异型鳞状细胞及高 N/C 比、"
        "核深染、核膜不规则、染色质粗糙、核增大和细胞拥挤等相互支持的形态组合。"
    ),
    "SCC": (
        "鳞状细胞癌（SCC）。重点复核恶性鳞状细胞及显著核增大、核深染、高 N/C 比、"
        "核膜不规则、染色质粗糙和细胞拥挤等相互支持的形态组合。"
    ),
}

MICROSCOPY_TEXT = {
    "NILM": (
        "模型优先展示染色清晰、质量门控通过且可回溯原图坐标的成熟鳞状、腺性或化生细胞候选。"
        "请确认六个区域均为可判读上皮细胞，并排除炎症、修复、非上皮细胞和低质量背景。"
    ),
    "LSIL": (
        "模型关注区域以挖空细胞或低级别异型鳞状细胞候选为主。请在总览图和 ROI 中核实"
        "核周空晕是否边界清楚、核是否增大深染，以及双核/多核和核膜不规则是否真实存在。"
    ),
    "HSIL": (
        "模型关注区域以高级别异型鳞状细胞候选为主。请核实细胞是否染色清晰、胞质减少、"
        "N/C 比升高，并确认核深染、核膜不规则及粗糙染色质不是重叠、退变或失焦造成。"
    ),
    "SCC": (
        "模型关注区域以鳞状细胞癌细胞候选为主。请核实显著核异型、深染粗糙染色质、"
        "不规则核膜及拥挤排列是否在多个独立 ROI 中重复出现，并结合肿瘤性背景综合判断。"
    ),
}

COUNTEREVIDENCE_TEXT = {
    "NILM": "若任一 ROI 出现明确核增大、高 N/C 比、核膜不规则和粗糙染色质组合，应重新评估阴性结论。",
    "LSIL": "若缺少可靠核周空晕或低级别核异型，或出现持续高 N/C 比和明显粗糙染色质，应分别考虑 NILM/反应性改变或更高级别病变。",
    "HSIL": "若所示细胞以成熟大胞质细胞、挖空改变或反应性细胞为主，且缺少高 N/C 比和高级别核异型，需下调或重新判断诊断。",
    "SCC": "若缺少显著恶性核异型、粗糙染色质及多个独立区域的重复支持，应重点排除 HSIL、退变细胞和重叠伪影。",
}

RECOMMENDATION_TEXT = {
    "NILM": "建议结合全片筛查及临床资料确认阴性结论；任一可疑阳性区域均应由病理医生重新框选和标注。",
    "LSIL": "建议结合 HPV 状态、年龄及随访资料综合判断，并由病理医生确认挖空改变和低级别核异型。",
    "HSIL": "建议结合 HPV 状态及组织学结果综合判定，优先确认六个区域是否存在与 HSIL 一致的高级别核异型。",
    "SCC": "建议结合临床、阴道镜及组织病理学结果尽快综合判定，并确认六个区域是否具备一致的恶性鳞状细胞形态。",
}


def _semantic_candidate(
    diagnosis: str, phenotype_probability: dict[str, float]
) -> tuple[str, str, float]:
    allowed = DIAGNOSIS_PHENOTYPES[diagnosis]
    name = max(allowed, key=lambda item: phenotype_probability.get(item, 0.0))
    return name, PHENOTYPE_ZH[name], float(phenotype_probability.get(name, 0.0))


def _morphology_candidates(
    diagnosis: str,
    evidence_probability: dict[str, float],
    *,
    threshold: float = 0.5,
    maximum: int = 3,
) -> list[tuple[str, float, bool]]:
    if diagnosis == "NILM":
        return []
    ranked = sorted(
        (
            (name, float(evidence_probability.get(name, 0.0)))
            for name in DIAGNOSIS_EVIDENCE[diagnosis]
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    strong = [(name, score, True) for name, score in ranked if score >= threshold]
    if strong:
        return strong[:maximum]
    return [(name, score, False) for name, score in ranked[: min(2, maximum)]]


def _morphology_text(
    diagnosis: str, evidence_probability: dict[str, float]
) -> tuple[str, float, bool]:
    if diagnosis == "NILM":
        atypia = max(
            (float(evidence_probability.get(name, 0.0)) for name in MORPHOLOGY_EVIDENCE),
            default=0.0,
        )
        return "未检出明确异型形态证据组合", 1.0 - atypia, atypia < 0.5
    selected = _morphology_candidates(diagnosis, evidence_probability)
    text = "、".join(f"{EVIDENCE_ZH[name]}（{score:.3f}）" for name, score, _ in selected)
    match = float(np.mean([score for _, score, _ in selected])) if selected else 0.0
    return text, match, bool(selected and all(strong for _, _, strong in selected))


def _data_uri(image_rgb: np.ndarray, max_width: int = 1400, quality: int = 90) -> str:
    height, width = image_rgb.shape[:2]
    if width > max_width:
        scale = max_width / width
        image_rgb = cv2.resize(
            image_rgb, (max_width, int(round(height * scale))), interpolation=cv2.INTER_AREA
        )
    buffer = BytesIO()
    Image.fromarray(image_rgb).save(buffer, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _load_model(checkpoint: str | Path, config: dict[str, Any], device: torch.device) -> TBSSemProto:
    stage = config["semalign"]
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    state = payload.get("model", payload)
    domain_count = int(state["domain.2.weight"].shape[0])
    model = build_semproto(stage, domain_count, pretrained=False).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _candidate_case(
    record_id: str,
    rows: list[dict[str, Any]],
    model: TBSSemProto,
    config: dict[str, Any],
    device: torch.device,
    precision: str,
    gate_thresholds: dict[str, float],
    crossfit_adapters: dict[str, Any] | None = None,
    rejection_audit: Counter[str] | None = None,
) -> dict[str, Any] | None:
    target_label = str(rows[0].get("diagnosis", "unknown")) if rows else "unknown"

    def reject(reason: str) -> None:
        if rejection_audit is not None:
            rejection_audit[f"{target_label}:{reason}"] += 1

    rows = [
        row
        for row in rows
        if row.get("traceable")
        and row.get("roi_quality_eligible") is True
        and row.get("morphometry", {}).get("segmentation_valid")
        and Path(row["crop_path"]).exists()
    ]
    if len(rows) < int(config["semalign"]["report_roi_count"]):
        reject("fewer_than_six_traceable_quality_rois")
        return None
    rows = sorted(rows, key=lambda row: float(row.get("locator_score", 0.0)), reverse=True)[
        : int(
            config["semalign"].get(
                "report_candidate_count", config["semalign"]["roi_per_field"]
            )
        )
    ]
    rois = torch.stack([image_tensor(read_rgb(row["crop_path"]), 256) for row in rows])
    mask = torch.ones(1, len(rows), dtype=torch.bool, device=device)
    with torch.inference_mode(), autocast_context(device, precision):
        prediction = model(rois[None].to(device), mask)
    case_probability = (
        hierarchical_diagnosis_probability(
            prediction["diagnosis_logits"], prediction["binary_logits"]
        )[0]
        .cpu()
        .numpy()
    )
    roi_class = torch.softmax(prediction["diagnosis_roi_logits"].float(), -1)[0].cpu().numpy()
    attention = prediction["attention"].float()[0].cpu().numpy()
    quality = torch.sigmoid(prediction["clinical_quality_logits"].float())[0].cpu().numpy()
    phenotype = torch.softmax(prediction["phenotype_logits"].float(), -1)[0].cpu().numpy()
    evidence = torch.sigmoid(prediction["evidence_logits"].float())[0].cpu().numpy()
    confounder = torch.sigmoid(prediction["confounder_logits"].float())[0].cpu().numpy()
    embeddings = prediction["embeddings"].float()[0].cpu().numpy()
    target_label = str(rows[0]["diagnosis"])
    group_id = str(rows[0]["group_id"])
    dataset = str(rows[0]["dataset"])
    adapter_bundle = None
    if crossfit_adapters and dataset == crossfit_adapters.get("dataset"):
        adapter_bundle = crossfit_adapters.get("adapters", {}).get(group_id)
    case_adapter_score = None
    if adapter_bundle is not None:
        case_feature = build_case_adapter_feature(
            case_probability,
            float(torch.sigmoid(prediction["ordinal_severity"].float())[0].cpu()),
            roi_class,
            evidence,
            confounder,
            quality,
        )
        case_adapter_score = linear_adapter_probability(
            case_feature, adapter_bundle["case"]
        )
        case_threshold = float(crossfit_adapters["case_threshold"])
        if case_adapter_score >= case_threshold:
            case_probability = promote_scc_probability(
                case_probability, case_adapter_score, case_threshold
            )
    predicted_index = int(np.argmax(case_probability))
    predicted_label = DIAGNOSES[predicted_index]
    if config["report_pool"]["require_correct_prediction"] and predicted_label != target_label:
        reject(f"case_prediction_{predicted_label}")
        return None
    candidates = []
    row_by_id = {}
    quality_passed = 0
    confounder_passed = 0
    target_index = DIAGNOSES.index(target_label)
    for index, row in enumerate(rows):
        adjusted_roi_probability = roi_class[index]
        roi_adapter_score = None
        if adapter_bundle is not None:
            roi_feature = build_roi_adapter_feature(
                roi_class[index], evidence[index], confounder[index], quality[index]
            )
            roi_adapter_score = linear_adapter_probability(
                roi_feature, adapter_bundle["roi"]
            )
            roi_threshold = float(crossfit_adapters["roi_threshold"])
            if roi_adapter_score >= roi_threshold:
                adjusted_roi_probability = promote_scc_probability(
                    roi_class[index], roi_adapter_score, roi_threshold
                )
        roi_target_probability = float(adjusted_roi_probability[target_index])
        roi_prediction = DIAGNOSES[int(np.argmax(adjusted_roi_probability))]
        if (
            adapter_bundle is not None
            and roi_adapter_score is not None
            and roi_adapter_score >= float(crossfit_adapters["roi_threshold"])
        ):
            roi_prediction = "SCC"
        target_priority = 2.0 if roi_prediction == target_label else 0.10
        candidate = ROICandidate(
            roi_id=str(row["roi_id"]),
            source_image_id=record_id,
            box_xyxy=tuple(float(value) for value in row["source_box_xyxy"]),
            score=(
                float(attention[index])
                * max(1e-4, roi_target_probability)
                * target_priority
            ),
            diagnosis=roi_prediction,
            clinical_quality=float(quality[index]),
            confounder_probability=float(np.max(confounder[index])),
            embedding=embeddings[index],
            source_path=str(row["crop_path"]),
        )
        quality_ok = candidate.clinical_quality >= float(
            gate_thresholds["min_clinical_quality"]
        )
        confounder_ok = candidate.confounder_probability <= float(
            gate_thresholds["max_confounder_probability"]
        )
        quality_passed += int(quality_ok)
        confounder_passed += int(confounder_ok)
        if quality_ok and confounder_ok:
            candidates.append(candidate)
            row_by_id[candidate.roi_id] = (row, index)
    if len(candidates) < int(config["semalign"]["report_roi_count"]):
        if quality_passed < int(config["semalign"]["report_roi_count"]):
            reject("fewer_than_six_doctor_calibrated_quality_rois")
        if confounder_passed < int(config["semalign"]["report_roi_count"]):
            reject("fewer_than_six_confounder_safe_rois")
        reject("fewer_than_six_model_quality_rois")
        return None
    overview = read_rgb(rows[0]["overview_path"])
    selected = select_distinct_rois(
        candidates,
        int(config["semalign"]["report_roi_count"]),
        (overview.shape[1], overview.shape[0]),
        max_iou=float(config["roi_selection"]["max_iou"]),
        min_center_distance_fraction=float(config["roi_selection"]["min_center_distance_fraction"]),
        max_cosine_similarity=float(config["roi_selection"]["max_cosine_similarity"]),
    )
    if len(selected) != int(config["semalign"]["report_roi_count"]):
        reject("fewer_than_six_distinct_rois")
        return None
    support_count = sum(candidate.diagnosis == target_label for candidate in selected)
    required_support = 6 if target_label == "NILM" else int(config["roi_selection"]["positive_minimum"])
    if support_count < required_support:
        reject(f"insufficient_label_support_{support_count}_of_{required_support}")
        return None
    selected_rows = []
    for display_index, candidate in enumerate(selected, 1):
        row, source_index = row_by_id[candidate.roi_id]
        selected_rows.append(
            {
                **row,
                "display_roi_id": f"R{display_index}",
                "model_roi_diagnosis": candidate.diagnosis,
                "attention": candidate.score,
                "clinical_quality": candidate.clinical_quality,
                "phenotype_probability": {
                    name: float(phenotype[source_index, idx])
                    for idx, name in enumerate(CELL_PHENOTYPES)
                },
                "evidence_probability": {
                    name: float(evidence[source_index, idx])
                    for idx, name in enumerate(MORPHOLOGY_EVIDENCE)
                },
                "confounder_probability": {
                    name: float(confounder[source_index, idx])
                    for idx, name in enumerate(CONFOUNDERS)
                },
            }
        )
    if rejection_audit is not None:
        rejection_audit[f"{target_label}:accepted"] += 1
    return {
        "record_id": record_id,
        "group_id": str(rows[0]["group_id"]),
        "target_label": target_label,
        "predicted_label": predicted_label,
        "probabilities": {label: float(case_probability[idx]) for idx, label in enumerate(DIAGNOSES)},
        "confidence": float(case_probability[target_index]),
        "overview": overview,
        "rows": selected_rows,
        "gate_thresholds": gate_thresholds,
        "crossfit_adapter": (
            {
                "dataset": dataset,
                "held_out_group": group_id,
                "case_score": case_adapter_score,
            }
            if adapter_bundle is not None
            else None
        ),
    }


def _render_report(case: dict[str, Any], report_id: str) -> str:
    label = case["target_label"]
    polarity = "阴性" if label == "NILM" else "阳性"
    overview = case["overview"]
    annotated = overview.copy()
    for row in case["rows"]:
        x1, y1, x2, y2 = [int(round(value)) for value in row["source_box_xyxy"]]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (220, 35, 35), max(2, overview.shape[1] // 600))
        cv2.putText(
            annotated,
            row["display_roi_id"],
            (x1, max(18, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (220, 35, 35),
            2,
            cv2.LINE_AA,
        )
    probability_cells = "".join(
        f"<div class='metric'><b>{name}</b><span>{value:.4f}</span></div>"
        for name, value in case["probabilities"].items()
    )
    semantic_counts: Counter[str] = Counter()
    evidence_counts: Counter[str] = Counter()
    confounder_counts: Counter[str] = Counter()
    roi_cards: list[str] = []
    evidence_rows: list[str] = []
    support_count = 0
    maximum_attention = max(
        (float(row["attention"]) for row in case["rows"]), default=0.0
    )
    for row in case["rows"]:
        roi_diagnosis = str(row["model_roi_diagnosis"])
        supports_case = roi_diagnosis == label
        support_count += int(supports_case)
        _, semantic_text, semantic_score = _semantic_candidate(
            roi_diagnosis, row["phenotype_probability"]
        )
        morphology_text, morphology_match, morphology_strong = _morphology_text(
            roi_diagnosis, row["evidence_probability"]
        )
        morphology_items = _morphology_candidates(
            roi_diagnosis, row["evidence_probability"]
        )
        normalized_attention = (
            float(row["attention"]) / maximum_attention if maximum_attention > 0 else 0.0
        )
        semantic_counts[semantic_text] += 1
        for name, _, strong in morphology_items:
            if strong:
                evidence_counts[EVIDENCE_ZH[name]] += 1

        confounder_items = sorted(
            (
                (name, float(probability))
                for name, probability in row["confounder_probability"].items()
                if probability >= 0.5
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        for name, _ in confounder_items:
            confounder_counts[CONFOUNDER_ZH[name]] += 1
        confounder_text = (
            "、".join(f"{CONFOUNDER_ZH[name]}（{score:.3f}）" for name, score in confounder_items)
            or "未检出主要混淆项"
        )
        support_text = "支持病例诊断" if supports_case else f"ROI 类别为 {roi_diagnosis}，需作为反证复核"
        evidence_status = "达到模型证据阈值" if morphology_strong else "低置信候选，需医生确认"
        if roi_diagnosis == "NILM":
            evidence_status = "未形成明确异型证据组合" if morphology_strong else "存在异型信号，需重点复核"
        explanation = (
            f"{row['display_roi_id']} 的诊断约束细胞语义候选为“{semantic_text}”"
            f"（概率 {semantic_score:.3f}），形态学输出为“{morphology_text}”。"
            f"该区域{support_text}；{evidence_status}。"
        )
        evidence_rows.append(
            "<tr>"
            f"<td>{row['display_roi_id']}</td>"
            f"<td>{html.escape(semantic_text)}<br><span class='muted'>候选概率 {semantic_score:.3f}</span></td>"
            f"<td>{html.escape(morphology_text)}</td>"
            f"<td>{morphology_match:.4f}</td>"
            f"<td>{html.escape(explanation)}</td>"
            "</tr>"
        )
        roi_cards.append(
            f"""
            <article class='roi-card'>
              <div class='roi-image'><img src='{_data_uri(read_rgb(row['crop_path']), 520)}' alt='{row['display_roi_id']}'></div>
              <div class='roi-body'>
                <h3>{row['display_roi_id']}</h3>
                <p><b>细胞语义：</b>{html.escape(semantic_text)} <span class='score'>p={semantic_score:.3f}</span></p>
                <p><b>形态学证据：</b>{html.escape(morphology_text)}</p>
                <p><b>区域贡献（归一化）：</b>{normalized_attention:.4f}；<b>临床质量分：</b>{row['clinical_quality']:.4f}</p>
                <p><b>混淆项：</b>{html.escape(confounder_text)}</p>
                <p class='explanation'>{html.escape(explanation)}</p>
              </div>
            </article>"""
        )

    semantic_summary = "、".join(
        f"{name}（{count} 个 ROI）" for name, count in semantic_counts.most_common()
    )
    if evidence_counts:
        evidence_summary = "、".join(
            f"{name}（{count} 个 ROI）" for name, count in evidence_counts.most_common()
        )
    elif label == "NILM":
        evidence_summary = "六个 ROI 均以缺少明确异型形态组合为主要阴性依据"
    else:
        evidence_summary = "六个 ROI 未形成达到 0.50 阈值的一致形态证据，均需医生重点复核"
    if confounder_counts:
        confounder_summary = "、".join(
            f"{name}（{count} 个 ROI）" for name, count in confounder_counts.most_common()
        )
    else:
        confounder_summary = "六个 ROI 均未检出概率达到 0.50 的主要混淆项"
    label_probability = float(case["probabilities"][case["predicted_label"]])

    return f"""<!doctype html>
<html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>{report_id} 宫颈细胞学病理可解释性报告</title><style>
@page{{size:A4;margin:10mm}}
*{{box-sizing:border-box}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','Microsoft YaHei','PingFang SC',sans-serif;margin:0;color:#202b3c;background:#f4f7fa;line-height:1.55;font-size:15px}}
.page{{max-width:1180px;margin:22px auto;background:#fff;box-shadow:0 8px 32px #2233441f}}
.report-header{{padding:28px 34px 24px;background:#e8f2fa}}
.report-header h1{{font-size:28px;line-height:1.25;margin:0 0 5px}}
.subtitle{{color:#64748b;font-size:13px}}
section{{padding:15px 28px;border-bottom:1px solid #e5eaf0}}
.section-title{{margin:0 0 14px;padding:8px 13px;background:#e8f2fa;border-radius:7px;font-size:20px;line-height:1.35}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
.field,.metric,.text-card,.review-card{{border:1px solid #d6e0ea;border-radius:8px;padding:12px 14px;background:#fff}}
.field b,.metric b{{display:block;color:#344256;margin-bottom:4px}}
.metric{{display:flex;align-items:center;justify-content:space-between}}
.metric b{{margin:0}}
.overview-card{{border:1px solid #d6e0ea;border-radius:8px;overflow:hidden;background:#fff}}
.overview-image{{height:360px;background:#edf2f6;display:flex;align-items:center;justify-content:center}}
.overview-image img{{width:100%;height:100%;object-fit:contain;display:block}}
.caption{{padding:11px 13px}}
.caption b{{display:block}}
.caption span,.muted{{color:#64748b;font-size:13px}}
.notice{{margin-top:12px;padding:11px 13px;background:#fff6d9;border-left:5px solid #d89200;border-radius:3px;color:#3f3b2e}}
table{{width:100%;border-collapse:collapse;font-size:13px;table-layout:fixed}}
th,td{{border:1px solid #d6e0ea;padding:8px;vertical-align:top;text-align:left;overflow-wrap:anywhere}}
th{{background:#eef4f8;color:#344256}}
th:nth-child(1){{width:7%}} th:nth-child(2){{width:18%}} th:nth-child(3){{width:21%}} th:nth-child(4){{width:10%}} th:nth-child(5){{width:44%}}
.rois{{display:grid;grid-template-columns:repeat(3,1fr);gap:13px}}
.roi-card{{border:1px solid #d6e0ea;border-radius:9px;overflow:hidden;background:#fff;break-inside:avoid}}
.roi-image{{height:245px;background:#edf2f6;padding:13px;display:flex;align-items:center;justify-content:center}}
.roi-image img{{width:100%;height:100%;object-fit:contain;display:block}}
.roi-body{{padding:11px 13px}}
.roi-body h3{{margin:0 0 7px;font-size:17px}}
.roi-body p{{margin:5px 0;font-size:13px}}
.score{{color:#64748b;white-space:nowrap}}
.explanation{{color:#4b5563;font-size:12px!important}}
.analysis-grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
.analysis-grid h3{{font-size:15px;margin:0 0 7px}}
.analysis-grid ul{{margin:0;padding-left:20px}}
.footer-note{{font-size:12px;color:#64748b;padding:13px 28px 22px}}
@media(max-width:820px){{.grid2,.analysis-grid,.rois{{grid-template-columns:1fr}}.overview-image{{height:auto}}.overview-image img{{height:auto}}}}
@media print{{body{{background:#fff;font-size:11px}}.page{{max-width:none;margin:0;box-shadow:none}}.report-header{{padding:18px 20px}}section{{padding:10px 18px}}.section-title{{font-size:16px;margin-bottom:9px}}.grid2,.analysis-grid{{grid-template-columns:1fr 1fr!important}}.rois{{grid-template-columns:repeat(3,1fr)!important}}.overview-image{{height:250px}}.roi-image{{height:150px}}.roi-body p{{font-size:9px;line-height:1.4}}.roi-body h3{{font-size:13px}}table{{font-size:9px}}th,td{{padding:5px}}.field,.metric,.text-card{{padding:8px 10px}}}}
</style></head><body><main class='page'>
<header class='report-header'>
  <h1>宫颈细胞学病理可解释性报告（增强版）</h1>
  <div class='subtitle'>结构-语义一致诊断辅助输出 ｜ 报告编号 {report_id}</div>
</header>

<section><h2 class='section-title'>一、患者基本信息</h2><div class='grid2'>
  <div class='field'><b>病例编号</b>{report_id}</div>
  <div class='field'><b>目标标注</b>{label}</div>
  <div class='field'><b>模型诊断</b>{case['predicted_label']}</div>
  <div class='field'><b>阴阳性</b>{polarity}</div>
</div></section>

<section><h2 class='section-title'>二、细胞学诊断（TBS）</h2>
  <div class='text-card'>{html.escape(TBS_DIAGNOSIS_TEXT[label])}</div>
</section>

<section><h2 class='section-title'>三、镜下所见</h2>
  <div class='text-card'>{html.escape(MICROSCOPY_TEXT[label])}</div>
  <div class='grid2' style='margin-top:12px'>
    <div class='overview-card'><div class='overview-image'><img src='{_data_uri(overview)}' alt='病例总览图'></div><div class='caption'><b>病例总览图</b><span>展示整体细胞背景、细胞分布及涂片质量。</span></div></div>
    <div class='overview-card'><div class='overview-image'><img src='{_data_uri(annotated)}' alt='模型关注区域总览图'></div><div class='caption'><b>模型关注区域总览图</b><span>六个 ROI 按原图坐标回溯，并通过空间与视觉特征去重。</span></div></div>
  </div>
</section>

<section><h2 class='section-title'>四、病理诊断概率</h2>
  <div class='grid2'><div class='field'><b>模型诊断</b>{case['predicted_label']}</div><div class='field'><b>诊断概率</b>{label_probability:.4f}</div></div>
  <div class='grid2' style='margin-top:12px'>{probability_cells}</div>
</section>

<section><h2 class='section-title'>五、相关病理证据概述</h2>
  <div class='text-card'>模型在 6 个关键区域中的诊断约束细胞语义候选包括：{html.escape(semantic_summary)}。形态学证据汇总：{html.escape(evidence_summary)}。其中 {support_count}/6 个 ROI 的类别输出与病例诊断一致。</div>
  <div class='notice'>细胞语义与形态学证据均为模型候选。概率低于 0.50 的形态项目标记为低置信候选，不作为确定性病理事实，必须由病理医生结合原图复核。</div>
</section>

<section><h2 class='section-title'>六、可解释性语义证据</h2>
  <table><thead><tr><th>ROI</th><th>细胞语义</th><th>形态学证据</th><th>匹配分数</th><th>证据说明</th></tr></thead><tbody>{''.join(evidence_rows)}</tbody></table>
</section>

<section><h2 class='section-title'>七、关键证据区域</h2><div class='rois'>{''.join(roi_cards)}</div></section>

<section><h2 class='section-title'>八、反证与混淆项分析</h2><div class='analysis-grid'>
  <div class='text-card'><h3>反证分析</h3><ul><li>{html.escape(COUNTEREVIDENCE_TEXT[label])}</li><li>与病例诊断不一致的 ROI 必须作为反证单独复核，单个深染或模糊目标不能构成诊断依据。</li></ul></div>
  <div class='text-card'><h3>混淆项分析</h3><ul><li>{html.escape(confounder_summary)}。</li><li>炎症、修复、化生、血液/黏液、碎屑、失焦、气泡、重叠和非上皮细胞均由医生最终判定。</li></ul></div>
</div></section>

<section><h2 class='section-title'>九、建议</h2><div class='text-card'>{html.escape(RECOMMENDATION_TEXT[label])}</div></section>

<div class='footer-note'>研究用途声明：本报告用于模型可解释性与医生复核研究，不能替代正式病理诊断。诊断、细胞语义、形态学证据和混淆项均需由病理医生最终确认。</div>
</main></body></html>"""


def generate_report_pool(
    config: dict[str, Any],
    checkpoint: str | Path,
    roi_manifest: str | Path,
    output_dir: str | Path,
    *,
    audit_only: bool = False,
) -> dict[str, Any]:
    device = resolve_device(str(config["runtime"].get("accelerator", "cuda")))
    precision = str(config["runtime"].get("precision", "bf16"))
    model = _load_model(checkpoint, config, device)
    adapter_path = Path(config["report_pool"]["domain_adapter_path"])
    if not adapter_path.exists():
        raise FileNotFoundError(f"Cross-fit report adapter is missing: {adapter_path}")
    crossfit_adapters = json.loads(adapter_path.read_text(encoding="utf-8"))
    if crossfit_adapters.get("audit", {}).get("gate_passed") is not True:
        raise RuntimeError(
            f"Cross-fit report adapter did not pass its source-out gate: {adapter_path}"
        )
    calibration_path = Path(config["roi_selection"]["calibration_path"])
    if not calibration_path.exists():
        raise FileNotFoundError(
            f"Strict report gate calibration is missing: {calibration_path}"
        )
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    if calibration.get("gate_passed") is not True:
        raise RuntimeError(f"Strict report calibration did not pass: {calibration}")
    gate_thresholds = {
        "min_clinical_quality": float(calibration["min_clinical_quality"]),
        "max_confounder_probability": float(calibration["max_confounder_probability"]),
    }
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(roi_manifest):
        if row.get("split") == "review":
            grouped[str(row["record_id"])].append(row)
    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rejection_audit: Counter[str] = Counter()
    for record_id, rows in grouped.items():
        case = _candidate_case(
            record_id,
            rows,
            model,
            config,
            device,
            precision,
            gate_thresholds,
            crossfit_adapters,
            rejection_audit,
        )
        if case is not None:
            candidates[case["target_label"]].append(case)
    quota = {label: int(config["report_pool"]["class_quota"][label]) for label in DIAGNOSES}
    max_per_group = int(config["report_pool"].get("max_reports_per_source_group", 1))
    available_fields = {label: len(candidates[label]) for label in DIAGNOSES}
    available = {}
    available_groups = {}
    for label in DIAGNOSES:
        group_counts = Counter(case["group_id"] for case in candidates[label])
        available[label] = sum(min(count, max_per_group) for count in group_counts.values())
        available_groups[label] = len(group_counts)
    gate_passed = all(available[label] >= quota[label] for label in DIAGNOSES)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    audit = {
        "quota": quota,
        "available": available,
        "available_source_fields": available_fields,
        "available_source_groups": available_groups,
        "max_reports_per_source_group": max_per_group,
        "gate_passed": gate_passed,
        "roi_gate_calibration": calibration,
        "review_records": len(grouped),
        "candidate_audit": dict(sorted(rejection_audit.items())),
    }
    atomic_write_json(output / "release_gate.json", audit)
    if audit_only:
        return {"reports": 0, "audit_only": True, **audit}
    if not gate_passed:
        raise RuntimeError(f"Report release gate failed: {audit}")
    manifest = []
    for label in DIAGNOSES:
        selected_cases = []
        selected_group_counts: Counter[str] = Counter()
        for case in sorted(candidates[label], key=lambda item: item["confidence"], reverse=True):
            if selected_group_counts[case["group_id"]] >= max_per_group:
                continue
            selected_cases.append(case)
            selected_group_counts[case["group_id"]] += 1
            if len(selected_cases) == quota[label]:
                break
        for index, case in enumerate(selected_cases, 1):
            report_id = f"{label}_{index:03d}"
            filename = f"{report_id}.html"
            (output / filename).write_text(_render_report(case, report_id), encoding="utf-8")
            manifest.append(
                {
                    "report_id": report_id,
                    "filename": filename,
                    "label": label,
                    "model_prediction": case["predicted_label"],
                    "confidence": case["confidence"],
                    "roi_count": 6,
                    "source_record_id": case["record_id"],
                    "source_group_id": case["group_id"],
                    "crossfit_adapter": case["crossfit_adapter"],
                }
            )
    atomic_write_json(output / "manifest.json", {"reports": manifest, "audit": audit})
    return {"reports": len(manifest), **audit}
