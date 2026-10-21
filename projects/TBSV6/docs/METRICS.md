# TBSV6 指标分层

## 诊断层

- 四分类 Accuracy、Balanced Accuracy、Macro-F1、Macro-Recall、Macro-AUROC
- 每类 Precision、Recall、F1、AUROC
- NILM vs abnormal：Sensitivity、Specificity、AUROC
- 病例/玻片分组 Bootstrap 95% CI

## 定位层

- Center Average Precision
- Point Precision、Recall、F1
- 匹配细胞分类准确率
- 阳性视野 Recall@6
- 六 ROI 原图坐标回溯率
- 重复 ROI 比例

## 分割层

- Nucleus/Cell Dice 与 IoU
- Boundary-F1
- 实例级 PQ/AJI

## TBS证据层

- 直接公开细胞标注的 ROI 四分类 Accuracy、Macro-F1、Macro-Recall、Macro-AUROC
- 医生直接证据 Evidence Macro-F1、Macro-Recall、Macro-AUROC
- 双医生留出集的 Confounder Macro-AUROC/Accuracy
- 诊断—证据一致率
- 双医生留出集的技术/上皮质量排序 Accuracy、F1、AUROC

## 临床复核层

- 报告接受率、修改率、拒绝率
- 六 ROI 接受率
- 两医生报告一致率、诊断一致率
- 4×50 报告发布通过率
- 每类不重复源视野容量及来源病例组上限审计

开发阈值设为0.90。每项指标保留样本支持数、数据来源、切分单位和置信区间。
