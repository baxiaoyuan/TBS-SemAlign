# TBSV6：HiLo-CytoSeg + TBS-SemProto

TBSV6 面向宫颈细胞学四分类与临床可解释性，固定输出 `NILM / LSIL / HSIL / SCC`。工程包含完整证据链：

1. **诊断输出层**：四分类概率、阴阳性概率、严重度顺序约束。
2. **区域定位层**：低分辨率总览搜索与原始分辨率细胞细化，所有 ROI 保留源图坐标。
3. **TBS 语义证据层**：细胞表型、定量核形态、TBS 证据候选、混淆项概率。
4. **临床复核层**：两位医生共识用于 ROI 质量排序，报告复核结果进入下一轮训练。

定位模型采用自研 `HiLo-CytoLocator`，分割模型采用自研 `CenterBoundary-CytoSeg`。模型通过中心热图、跨尺度特征融合、核/胞质/边界/距离多任务监督完成定位与分割。

## 发布目标

报告发布门槛固定为：

- NILM：50份
- LSIL：50份
- HSIL：50份
- SCC：50份
- 合计：200份

每份报告包含清晰总览、原图坐标框、六个互不重复 ROI、四分类一致性、TBS 证据候选和混淆项。发布程序在四类同时满足配额后生成最终目录。

## 数据职责

| 数据集 | 版本 | 主要职责 |
|---|---:|---|
| CCCID V2 | 2026 | 多焦面细胞表征、四类语义原型、细胞表型 |
| RIVA | 2025 | 专家共识核中心、四类细胞定位、炎症和宫颈管细胞混淆项 |
| APCData | 2024 | 425张高分辨率视野、3,619个完整细胞框、四类细胞定位与语义监督 |
| Mendeley LBC | v4 | 四类病例/视野诊断和报告候选池 |
| BMT | 2024 | 三专家一致的清晰 NILM/LSIL/HSIL 形态域 |
| SIPaKMeD | 2018 | 核/胞质轮廓与细胞表型预训练 |
| CRIC | 2021，可选 | 四类细胞量和复杂背景扩展 |
| Cx22 | 2022，可选 | 核与胞质实例分割扩展 |

每个数据集保留独立来源字段。病例/玻片/标本分组先于数据切分，`review` 报告池先于模型训练保留。最终200份报告以不重复源视野为单位；同一来源病例组最多贡献5个视野，因此这些报告用于临床复核，不作为200个独立患者的验证集。

## 工程结构

```text
configs/                 数据、质量、训练和证据本体配置
data/                    原始数据、医生复核和标准化清单
docs/                    数据协议、服务器运行手册和指标说明
scripts/                 下载、预处理、训练、评估和报告入口
tbsv6/data/              数据适配、质量门控、病例级切分
tbsv6/models/            双分辨率定位、中心边界分割、四层语义模型
tbsv6/explainability/    定量形态学与证据阈值校准
tbsv6/inference/         原坐标 ROI 物化与分割
tbsv6/reporting/         4×50严格报告发布门槛
tests/                   单元测试与模型烟雾测试
```

## 快速运行

服务器目录：`/hy-tmp/TBS/TBSV6`

```bash
cd /hy-tmp/TBS/TBSV6
bash scripts/bootstrap_china_mirrors.sh tbsv6 /hy-tmp/TBS/TBSV6
conda activate tbsv6

python scripts/download_datasets.py --datasets cccid_v2 riva --connections 8
python scripts/extract_archives.py --datasets cccid_v2 riva

python scripts/run_pipeline.py \
  --datasets cccid_v2 riva apcdata lbc bmt sipakmed
```

完整上传、医生数据迁移、手动许可数据登记和 tmux 命令见 [docs/SERVER_RUNBOOK.md](docs/SERVER_RUNBOOK.md)。

## 主要产物

```text
results/main/locator/best.pt
results/main/segmenter/best.pt
results/main/semproto/best.pt
results/main/metrics.json
results/main/report_gate_calibration.json
data/processed/manifests/report_capacity.json
data/processed/rois/roi_manifest.jsonl
results/reports/strict_4x50/manifest.json
results/reports/strict_4x50/NILM_001.html ... SCC_050.html
```

## 证据标注边界

定量核形态从训练集 NILM 参考分布校准，报告中标记为“定量形态学证据候选”。论文 Evidence Macro-F1 使用医生直接 evidence 标签。两类证据分别统计，来源字段完整保留。

## 公开来源

- CCCID V2：<https://zenodo.org/records/20807462>
- RIVA：<https://doi.org/10.5281/zenodo.17288879>
- APCData：<https://data.mendeley.com/datasets/ytd568rh3p/1>
- Mendeley LBC：<https://data.mendeley.com/datasets/zddtpgzv63/4>
- BMT：<https://doi.org/10.7303/syn55259257>
- CRIC：<https://doi.org/10.6084/m9.figshare.c.4960286.v2>
- Cx22：<https://github.com/LGQ330/Cx22>
