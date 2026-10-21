# TBSV6 最终主流程权重

本次仅上传 TBSV6 主流程使用的三个 best checkpoint；不上传 last、中间轮次、消融、MIL 对比或第三方基础模型权重。

| 组件 | 服务器原相对路径 | Release 文件名 |
|---|---|---|
| ROI 定位 | TBSV6/results/main/locator/best.pt | TBSV6_locator_best.pt |
| 分割 | TBSV6/results/main/segmenter/best.pt | TBSV6_segmenter_best.pt |
| 语义解释主模型 | TBSV6/results/main/semproto/best.pt | TBSV6_semproto_best.pt |

路径依据：TBSV6 的 evaluate_all.py、materialize_rois.py、calibrate_report_gate.py、generate_report_pool.py 所引用的主流程 checkpoint。这里只确认该主流程对应关系，不将这三个文件混同于论文所有 DEC 消融与三 seed 对比实验的独立权重。

共 374.66 MiB。下载位置为私有仓库 Release `tbsv6-final-20261021`；完成状态及 SHA-256 见 `weights/checkpoints.json`。三份权重已上传并完成 GitHub 端大小／状态校验；远端 SHA-256 可用时亦逐项核对。

`inference_artifacts/` 另保存报告门控校准和 RIVA cross-fit 适配器的结构化推理参数，按 manifest.json 中 restore_to 恢复。它们不是新的医生复核记录，也不能证明模型训练与审计队列独立。

所有原始权重只读，文件校验未调用 torch.load 或执行 pickle。
