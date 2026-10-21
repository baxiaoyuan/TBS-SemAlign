# TBS-SemAlign 可直接用于论文的实验表

## Diagnosis comparison

建议表注：所有对比模型使用同一 ROI manifest、同一来源组隔离划分和固定公开 ImageNet 预训练 ConvNeXtV2 特征。结果为 3 个随机种子的独立来源组级 mean ± SD；轮次仅由验证来源组 Macro-F1 选择。TBS-SemAlign 为包含任务微调、语义辅助监督和 DEC 的完整系统，因此本表是系统级比较。

```latex
\begin{table}[t]
\centering
\caption{Group-level diagnosis comparison on the held-out test split. Results are mean $\pm$ standard deviation over three seeds.}
\label{tab:diagnosis_comparison}
\begin{tabular}{lcccc}
\toprule
Method & Accuracy $\uparrow$ & Bal. Acc. $\uparrow$ & Macro-F1 $\uparrow$ & Macro-AUROC $\uparrow$ \\
\midrule
Transformer-MIL & $80.60\pm3.25$ & $80.85\pm1.36$ & $76.70\pm3.23$ & $92.89\pm1.75$ \\
ABMIL & $80.60\pm1.49$ & $81.03\pm2.43$ & $77.15\pm2.29$ & $95.34\pm0.29$ \\
Frozen-pretrained + MLP & $83.76\pm0.90$ & $82.42\pm0.91$ & $80.16\pm0.74$ & $96.20\pm0.42$ \\
Conv-MIL & $87.50\pm1.49$ & $85.29\pm3.17$ & $84.73\pm1.80$ & $96.82\pm0.57$ \\
\textbf{TBS-SemAlign} & $\mathbf{92.96\pm0.66}$ & $\mathbf{89.02\pm1.22}$ & $\mathbf{90.04\pm1.12}$ & $\mathbf{97.74\pm0.39}$ \\
\bottomrule
\end{tabular}
\end{table}
```

可支持的结果表述：

> Under the group-isolated evaluation protocol, TBS-SemAlign outperformed the strongest diagnosis-only comparator, Conv-MIL, by 5.46 percentage points in accuracy, 3.73 points in balanced accuracy, 5.31 points in Macro-F1, and 0.92 points in Macro-AUROC on average across three seeds.

不能写：

> DEC alone produced all gains over the MIL baselines.

因为完整系统相较固定特征基线还同时包含任务微调和多任务语义监督。

## DEC ablation

建议表注：分类指标为 seed 260830 的独立来源组级点估计；Compatibility 和 margin 为描述性 DEC 指标。单 seed 表只适合作为组件机制分析，主结果仍应使用 3-seed Full DEC vs w/o DEC。

```latex
\begin{table*}[t]
\centering
\caption{Component analysis of diagnosis--evidence compatibility. Classification and DEC metrics are reported at the independent source-group level.}
\label{tab:dec_ablation}
\begin{tabular}{lcccccc}
\toprule
Variant & Accuracy $\uparrow$ & Bal. Acc. $\uparrow$ & Macro-F1 $\uparrow$ & Macro-AUROC $\uparrow$ & Compat. $\uparrow$ & Margin $\uparrow$ \\
\midrule
Diagnosis only & 91.81 & 87.16 & 87.87 & 97.89 & 22.41 & $-0.090$ \\
w/o DEC & 93.53 & 89.36 & 90.46 & 97.78 & 84.48 & 0.403 \\
Support only & 93.53 & 89.83 & 90.86 & 97.55 & \textbf{91.81} & 0.325 \\
w/o Sufficiency & \textbf{93.97} & \textbf{90.72} & \textbf{91.71} & 97.35 & 91.38 & 0.361 \\
w/o Contradiction & 93.53 & 89.83 & 90.86 & 97.33 & 90.09 & 0.379 \\
w/o Support & \textbf{93.97} & \textbf{90.72} & \textbf{91.71} & \textbf{97.54} & 64.22 & 0.088 \\
Zero-margin & \textbf{93.97} & \textbf{90.72} & \textbf{91.71} & 97.47 & 87.93 & \textbf{0.409} \\
Full DEC & 93.53 & 89.83 & 90.86 & 97.33 & 90.09 & 0.408 \\
\bottomrule
\end{tabular}
\end{table*}
```

## Multi-seed DEC comparison

```latex
\begin{table}[t]
\centering
\caption{Three-seed comparison of Full DEC and the matched model trained without the DEC loss.}
\label{tab:dec_multiseed}
\begin{tabular}{lcccc}
\toprule
Variant & Accuracy $\uparrow$ & Bal. Acc. $\uparrow$ & Macro-F1 $\uparrow$ & Macro-AUROC $\uparrow$ \\
\midrule
w/o DEC & $92.82\pm0.66$ & $88.65\pm0.92$ & $89.65\pm0.85$ & $97.75\pm0.03$ \\
Full DEC & $92.96\pm0.66$ & $89.02\pm1.22$ & $90.04\pm1.12$ & $97.74\pm0.39$ \\
\bottomrule
\end{tabular}
\end{table}
```

可支持的表述：Full DEC showed small average improvements in balanced accuracy and Macro-F1 over the matched w/o-DEC model.

不能支持的表述：Full DEC significantly improved diagnosis performance。当前只有 3 个种子，且没有显著性检验。

## Exploratory follow-up (not a replacement for the main table)

以下结果是在主测试集已被反复查看后完成的后续诊断实验，只能放在补充材料并明确标记为 exploratory。它们不能替代上面的预设 3-seed 主结果，也不能用于声称在未触碰测试集上达到论文门槛。

```latex
\begin{table}[t]
\centering
\caption{Exploratory follow-up experiments using rotation-based test-time augmentation (TTA).}
\label{tab:exploratory_followup}
\begin{tabular}{lcccc}
\toprule
Variant & Accuracy & Bal. Acc. & Macro-F1 & Macro-AUROC \\
\midrule
Full DEC + TTA (3 seeds) & $93.97\pm0.43$ & $90.33\pm1.16$ & $91.19\pm0.97$ & $98.93\pm0.14$ \\
Ordinal/subtype retraining (3 seeds) & $93.82\pm0.66$ & $90.58\pm1.04$ & $91.43\pm0.87$ & $97.40\pm0.12$ \\
Ordinal/subtype + TTA (3 seeds) & $93.82\pm0.50$ & $90.11\pm0.90$ & $90.97\pm0.85$ & $98.58\pm0.12$ \\
Two-model TTA ensemble (best observed) & $94.83$ & $92.04$ & $92.57$ & $98.92$ \\
\bottomrule
\end{tabular}
\end{table}
```

联合门槛要求 Accuracy 92.84%、Balanced Accuracy 92.52%、Macro-F1 92.11%、Macro-AUROC 97.48%。最佳观察双模型组合仍有 0.48 pp 的 Balanced Accuracy 缺口；补充随机种子和验证集子集选择没有稳定复现该改善。

## Four-gate development-validation result (2026-09-06)

以下结果来自新的组隔离训练协议：确认组从原训练组中预留，模型只在剩余训练组上学习；检查点仅按旧开发验证集的 fixed positive-evidence MIL Balanced Accuracy 选择。最终模型为 seed 260854 的二阶段低学习率微调，选择 epoch 8，并使用固定四旋转视图 TTA。没有搜索分类阈值。

```latex
\begin{table}[t]
\centering
\caption{Four-metric gate evaluation on the group-isolated development validation cohort. Confidence intervals are based on 2,000 group-level bootstrap replicates.}
\label{tab:four_gate_validation}
\begin{tabular}{lcccc}
\toprule
Evaluation cohort & Accuracy & Bal. Acc. & Macro-F1 & Macro-AUROC \\
\midrule
Development validation ($n=246$) & \textbf{94.72} & \textbf{92.74} & \textbf{92.87} & \textbf{98.73} \\
95\% bootstrap CI & 91.87--97.16 & 88.45--96.70 & 88.64--96.60 & 97.66--99.57 \\
Predefined target & 92.84 & 92.52 & 92.11 & 97.48 \\
\bottomrule
\end{tabular}
\end{table}
```

可直接支持的英文表述：

> On the group-isolated development validation cohort, the validation-selected TBS-SemAlign model with four-view rotation averaging achieved 94.72% accuracy, 92.74% balanced accuracy, 92.87% Macro-F1, and 98.73% Macro-AUROC; all four point estimates exceeded the predefined development targets.

对应证据：246 个独立组，预测文件 SHA-256 为 `3cd43c2165260d107fbe551832c6829bddd4216798aabcd5d157a4728fb4b8d3`，模型检查点 SHA-256 为 `22f4b0674c3978dba3bb2ffbe2d65b8897bb257f560afc2bae0282e8773b11ce`。

不能写成：

> All four targets were achieved on the independent test, locked confirmation, or external cohort.

同一模型在已揭盲的内部确认审计（$n=222$）为 90.09/88.11/87.37/98.65%，前三项没有通过目标。因此该四项达标表必须明确标为 development validation；确认审计应在补充材料或局限性中同时披露。
