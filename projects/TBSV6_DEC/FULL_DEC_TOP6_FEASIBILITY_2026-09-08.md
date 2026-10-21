# Full DEC Top-6 可行性与审计结论（2026-09-08）

## 1. 结论

**可以在不重训、也不使用医生标签的条件下，补出 Full DEC 的固定候选池 Top-6 排名。**

现有 `macro_seed260827` 历史测试预测与本轮五种 MIL 方法所用的 schema-v2 固定候选池逐槽位一致：377 个 `record_id`、235 个 `group_id`、3,838 个有效 ROI，`record_id`、`roi_id`、bag 内顺序、裁剪路径和原图框均无差异。按照“每个 record 最多取 6 个、少于 6 个不补造”的规则，Full DEC 也会产生 1,608 个 Top-6 槽位。

但现有旧版 `macro_seed260827` 预测文件没有把 checkpoint SHA-256 写入每一行，因此它可以证明“候选池和排名公式可复算”，不能单独证明“这份预测由指定 checkpoint 生成”。当前 `scripts/export_dec_predictions.py` 已写出 checkpoint SHA-256；对现有 checkpoint 重新推理一次即可补齐严格绑定，不需要训练模型。

本次只新增本地离线导出和测试代码，没有修改医生 Web，也没有改动服务器上的运行任务。

## 2. 候选池一致性证据

对以下两个已有文件进行了逐项比较：

- Full DEC 预测：`artifacts/selected_model/test_dec_predictions.jsonl`
- 已审计 MIL 参考池：`artifacts/server_runs/comparison_experiments_20260908/results/top6_rankings_20260908/abmil_seed260830/candidates.jsonl`

| 检查项 | 结果 |
|---|---:|
| Full DEC records | 377 |
| Full DEC groups | 235 |
| Full DEC 有效 ROI 槽位 | 3,838 |
| MIL 参考池 ROI 槽位 | 3,838 |
| record/ROI 集合差异 | 0 |
| bag 内槽位顺序差异 | 0 records |
| `roi_id`/crop/box 差异 | 0 ROI |
| 实际 Top-6 槽位 | 1,608 |
| 少于 6 个有效 ROI 的 bags | 140 |

输入文件哈希：

- Full DEC prediction SHA-256: `7de29a09cc1bde57c92a45034c76126843b3093313a0c1f8d0911382dd0f77d0`
- MIL reference-candidate SHA-256: `19989e3739942d8817c111ba2817c73f4f6579c03aa45244feea318598a77840`
- MIL reference-audit SHA-256: `07e381aa11d57a9d78d1390cf95eb98b977104949f8c0cc0fbcae1c86e01bcfd`
- Local selected checkpoint SHA-256: `412e560f5d76ff25e8e522aab1d4eaae3f16b20566dd63bc41bc4a6b6235ba42`

## 3. 哪些 Full DEC 分数能够用于 ROI 排名

现有完整预测逐 ROI 保存了 attention、四类 ROI diagnosis probability、clinical-quality probability 和各混淆因素 probability，因此可以审计以下三种排名：

| 排名 | 严格含义 | 是否使用测试真值 |
|---|---|---:|
| `gated_attention_weight` | 模型 aggregator 的 attention；其 logits 已受质量和混淆门控影响 | 否 |
| `predicted_case_class_roi_probability` | 对模型自身病例预测类别，取每个 ROI 的对应类别概率 | 否 |
| `semproto_report_utility_no_rejection_no_dedup` | 报告选择器在硬阈值和去重之前真正用于排序的 utility | 否 |

第三项的公式为：

```text
attention_i
× max(1e-4, P_roi(predicted case class | ROI_i))
× [2.0 if ROI argmax agrees with predicted case class, otherwise 0.10]
× clinical_quality_i
× (1 - max_confounder_i)
```

固定 Top-6 主比较建议先使用第三项，并明确命名为“Full DEC-trained SemProto report utility, no rejection/no dedup”。它复用实际报告选择器的排序量，但去掉硬拒识和去重，从而与五个全覆盖 MIL 排名处于相同的候选池和覆盖条件。

**`dec_compatibility` 不能用于逐 ROI 排名。** 当前实现输出的 DEC support、sufficiency、contradiction 和 compatibility 都是 `bag × diagnosis class` 量，不是 `bag × ROI` 量。把 compatibility 复制给同一 bag 的所有 ROI 再排名没有统计含义，也不能称为 DEC ROI score。

## 4. diagnosis-prompt 与 similarity+dedup 的边界

### Diagnosis-prompt：当前不能诚实报告

当前 diagnosis prototypes 是随机初始化后与任务共同学习的向量，没有病理文本编码器、文本 prompt、固定文本锚点或图文预训练相似度。因此：

- 可以另行导出“learned diagnosis-prototype cosine similarity”；
- 不能把它命名为 diagnosis-prompt、普通图文相似度或 text-image alignment；
- 也不能以该结果替代导师要求的真正 prompt/semantic baseline。

### Similarity + dedup：无需重训，但现有预测文件字段不足

实际 `select_distinct_rois` 会同时检查框重叠、中心距离和 ROI embedding 的余弦相似度。现有 prediction JSONL 没有保存 ROI embeddings、diagnosis-prototype logits 或原图尺寸，因此不能仅凭这个旧文件严格复现 similarity+dedup。

最小下一步是对现有 checkpoint 做一次只读推理，并额外导出：

1. ROI embedding；
2. learned diagnosis-prototype cosine similarity（准确命名，不称 prompt）；
3. 原图尺寸或可验证的 `overview_path`；
4. checkpoint/config/ROI-manifest SHA-256。

这一步不需要医生标注，也不需要重新训练。若要做真正 diagnosis-prompt，则还需引入有明确文本锚点的图文模型或预先冻结的文本编码协议，这属于新增方法实验。

## 5. 新增的严格导出器

新增文件：

- `scripts/export_semproto_topk.py`
- `tests/test_semproto_topk_export.py`

导出器会：

1. 校验参考候选文件 SHA-256 及 schema-v2 ROI-linkage audit；
2. 对每个 prediction record 逐槽位核对 `roi_id`、crop path 和原图 box；
3. 要求 prediction 每一行声明的 checkpoint SHA-256 与实际 checkpoint 完全一致；
4. 使用模型自身病例预测类别进行 ROI 排名，不使用测试 target；
5. 输出全候选、Top-6 子集和包含输入/输出哈希的 audit JSON；
6. 明确标记未执行硬拒识、未执行 dedup、未获得临床评价。

旧预测因缺少 checkpoint SHA 会被明确拒绝，并提示用当前预测脚本重导，而不会静默降级为“严格结果”。测试覆盖了成功导出、预测类别而非真值驱动排名、旧预测拒绝、ROI 槽位错配拒绝和参考哈希错配拒绝。

## 6. 当前能写与不能写的结论

可以写：

> Full DEC checkpoints can be re-used without retraining to generate fixed-pool Top-6 ROI rankings. The historical SemProto predictions and the comparison feature cache contain the same 3,838 test ROIs in exactly the same record-level slot order.

还不能写：

- Full DEC 的 Top-6 临床支持性高于 attention/CLAM/Conv-MIL；
- Full DEC 提高了 Precision@6、病灶 Recall 或 Evidence F1；
- learned prototypes 等同于 diagnosis text prompts；
- 现有旧 prediction 已与 checkpoint 形成严格密码学绑定；
- 无 embeddings 的旧 prediction 已完成 similarity dedup。

只有在统一方法 ROI 并集获得独立医生参照后，才能计算并比较 Precision@6、支持率、混淆侵入和 Evidence 指标。
