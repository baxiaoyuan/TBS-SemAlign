#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


SECTION_TITLES = (
    "一、患者基本信息",
    "二、细胞学诊断（TBS）",
    "三、镜下所见",
    "四、病理诊断概率",
    "五、相关病理证据概述",
    "六、可解释性语义证据",
    "七、关键证据区域",
    "八、反证与混淆项分析",
    "九、建议",
)

REQUIRED_SEMANTICS = {
    "NILM": ("成熟表层/中层鳞状细胞", "腺细胞", "化生细胞"),
    "LSIL": ("挖空细胞", "低级别异型鳞状细胞"),
    "HSIL": ("高级别异型鳞状细胞",),
    "SCC": ("鳞状细胞癌细胞",),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report_dir", nargs="?", default="results/reports/strict_4x50")
    args = parser.parse_args()
    root = Path(args.report_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    reports = manifest["reports"]
    failures: list[dict[str, object]] = []
    labels: Counter[str] = Counter()
    for report in reports:
        path = root / report["filename"]
        label = str(report["label"])
        labels[label] += 1
        text = path.read_text(encoding="utf-8")
        checks = {
            "embedded_images": text.count("data:image/jpeg;base64,") == 8,
            "section_titles": all(title in text for title in SECTION_TITLES),
            "six_roi_cards": text.count("class='roi-card'") == 6,
            "six_evidence_rows": len(re.findall(r"<td>R[1-6]</td>", text)) == 6,
            "embedded_review_removed": "十、病理医生复核意见" not in text,
            "clinical_semantics": any(
                semantic in text for semantic in REQUIRED_SEMANTICS[label]
            ),
            "source_ids_hidden": "source_record_id" not in text
            and "source_group_id" not in text
            and "公开数据集" not in text,
        }
        if not all(checks.values()):
            failures.append(
                {"report": report["report_id"], "checks": checks}
            )
    gate = json.loads((root / "release_gate.json").read_text(encoding="utf-8"))
    result = {
        "report_count": len(reports),
        "labels": dict(labels),
        "release_gate_passed": gate.get("gate_passed") is True,
        "failures": failures,
        "passed": len(reports) == 200
        and labels == Counter({"NILM": 50, "LSIL": 50, "HSIL": 50, "SCC": 50})
        and gate.get("gate_passed") is True
        and not failures,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
