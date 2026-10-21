# Four-metric confirmation protocol (2026-09-06)

## Fixed scope

- Paper gates: Accuracy 92.84%, Balanced Accuracy 92.52%, Macro-F1 92.11%, Macro-AUROC 97.48%.
- Evaluation unit: independent `group_id`; label-conflict groups are excluded. Earlier screens use mean-probability aggregation, while the final candidate uses the subsequently frozen positive-evidence MIL rule documented below.
- The doctor-review `review` split and Web application are frozen and are not used by this experiment queue.
- The previously inspected `test` split is not used for model choice or hyperparameter selection. Development runs use `--validation-only` and do not export test predictions.
- A paper claim that all four gates are met requires all four point estimates to pass in the same locked run. Results from different seeds or variants may not be combined into a synthetic row.

## Validation-only screening results

### ROI count (seed 260830 checkpoint, TTA4)

| ROI count | Accuracy | Balanced Accuracy | Macro-F1 | Macro-AUROC |
|---:|---:|---:|---:|---:|
| 16 | 93.50 | 90.14 | 91.17 | 98.24 |
| 24 | 93.50 | 90.14 | 91.39 | 98.30 |
| 32 | 93.50 | 90.14 | 91.39 | 98.32 |
| 48 | 93.50 | 90.14 | 91.39 | 98.32 |
| 64 | 93.50 | 90.14 | 91.39 | 98.32 |

Decision: retain 24 ROIs. Larger bags do not change any class recall and therefore do not address the gate failure.

### Case-level diagnosis-prototype fusion (seed 260830 checkpoint, 24 ROIs, TTA4)

Weights 0.00--0.20 leave Accuracy, Balanced Accuracy, and Macro-F1 unchanged at 93.50%, 90.14%, and 91.39%. Macro-AUROC increases at most from 98.30% to 98.41%, but AUROC already passes.

Decision: retain weight 0.0. The added inference complexity is not justified by classification gains.

## Locked development queue

1. `domain_robust_seed260841`: completed after 24 epochs. Validation-only result: Accuracy 93.90%, Balanced Accuracy 90.87%, Macro-F1 91.87%, Macro-AUROC 98.57%; class recalls 98.5/78.9/91.9/94.1%. This improves SCC recall and the two macro metrics, but does not pass all four gates.
2. `domain_robust_head_seed260842`: if the first run completes, freeze the backbone and refit the diagnosis heads at a higher learning rate with domain-adversarial loss disabled; validation only.
3. `binary_rescue_seed260843`: warm-start from the best `domain_robust_seed260841` checkpoint, increase the binary-screening loss, and emphasize APCData/RIVA LSIL sampling; validation only.
   - Completed result: 93.50/90.14/91.39/98.55%; negative result.
4. `balanced_softmax_seed260844`: replace manual case-class oversampling with Balanced Softmax using conflict-free source-group counts 615/174/168/150.
   - Completed result: 93.09/89.48/90.67/98.04%; negative result.
5. `grade_specialist_seed260845`: add opt-in high-grade and SCC-vs-rest auxiliary heads and fuse their pre-specified log odds; validation only.
   - Completed result: 93.09/88.99/90.35/98.09%; negative result.
6. `grade_specialist_pretrain_seed260846`: pretrain the new specialist heads for five semantic epochs before bag-level fine-tuning; validation only.
   - Completed result: 93.50/89.66/90.85/98.27%; negative result. The expert-head route is stopped.
7. `convnextv2_base_seed260847`: planned larger-backbone validation run.
   - Infrastructure-blocked before training: neither the server nor the local workstation could reach the Hugging Face weight host, and only the ConvNeXtV2-Tiny checkpoint was cached. This is not counted as a model result.
8. `efficientnetv2_s_seed260848`: use the complete torchvision ImageNet-pretrained EfficientNetV2-S checkpoint already cached on the server; validation only. This tests an independent backbone and a possible complementary error pattern without downloading new data or weights.
   - Completed result: 85.37/84.28/81.80/96.30%; negative result. Its equal-weight ensemble with seed 260841 was 93.09/89.43/90.38/99.21%; also negative.
9. `domain_robust_seed260849` and `domain_robust_seed260850`: repeat the fixed domain-robust configuration under two additional seeds, sequentially after seed 260848, with deterministic cuBLAS workspace configuration; validation only.
   - Seed 260849: 93.50/90.22/91.37/98.06%.
   - Seed 260850: 93.90/90.40/91.55/98.67%.
   - Every equal-weight subset of seeds 260841/260849/260850 failed at least one gate. The best Balanced Accuracy among these ensembles remained 90.87%.
10. Freeze any ensemble membership and equal-weight averaging rule before confirmation evaluation. Do not select members or weights using test predictions.

## Fixed positive-evidence MIL aggregation

Error auditing showed that ordinary mean aggregation could suppress a convincing positive field in multi-record specimens. A fixed clinically motivated rule was therefore implemented before the new confirmation evaluation:

- single-record group: preserve the record-level four-class probability;
- multi-record group: use the maximum record-level binary-positive probability for screening;
- positive subtype: use the binary-positive-probability-weighted mean of the conditional LSIL/HSIL/SCC probabilities;
- no threshold, exponent, member weight, or other scalar is searched.

The implementation is in `tbsv6/evaluation/grouped.py`, the auditable entry point is `scripts/evaluate_positive_mil.py`, and 21 related tests passed on the server. On the original seed-260841 validation predictions this rule produced 94.72/92.67/92.70/98.63%, but its historical-test audit was 93.97/90.72/91.48/97.86%; therefore the latter does not support an all-four test claim.

## New group-locked internal confirmation experiment

- Split seed: 260854; 20% of previously training-only, conflict-free groups with diagnostic ROIs were assigned to confirmation, stratified by source dataset and diagnosis.
- Effective model-training groups: 885; development-validation groups: 246; confirmation groups: 222 (NILM 123, LSIL 35, HSIL 34, SCC 30).
- The historical test split is excluded from training and selection. The 402 doctor-review manifest records are unchanged and no doctor feedback is used.
- Confirmation group-ID SHA-256: `552f1dfbac9bb3751fae198ca2e620fe6216b9f27c41aae987c129beff34ac1c`.
- Split-manifest SHA-256: `a9dab66167000d3df9523769a69af7a4dcb3a19b655333e4797b1216b32f4ccb`.
- ROI-manifest SHA-256: `72bf9b46109494611b663e4cc1842a37b23eab60cd20936a1d25ee217022607d`.

The first from-public-pretraining seed (260854) stopped at epoch 18 with validation-selected epoch 6. Fixed MIL results were 92.68/90.84/90.33/98.86% on development validation and 90.09/88.07/87.04/98.10% on the new confirmation split. Only AUROC passed on confirmation.

Two further from-public-pretraining seeds were screened without reading their confirmation predictions:

- seed 260841: 93.09/90.45/91.13/98.83% on validation;
- seed 260856, with checkpoint selection aligned to positive-MIL Balanced Accuracy: 93.09/89.94/90.52/98.47% on validation.

A fixed 1:1 ensemble of seed 260854 and seed 260841 was frozen from validation performance and prediction hashes before seed-260841 confirmation export. It passed all validation gates at 94.31/92.56/92.60/99.06% (prediction SHA-256 `a07267e635e323d008026fa2064623912745085f75130c13810aad3b1e5f2e00`) but did not reproduce on confirmation: 90.99/88.40/88.51/98.29% (SHA-256 `5ad6b0b62a8fc50abc9581170dcab649cd699418c824651a8fe95f5c8261a2e9`).

## Validation-only four-gate result

A second-stage refinement started from the seed-260854 checkpoint, which had been trained only on the reduced training split. It used a fresh optimizer, lower learning rates, and validation positive-MIL Balanced Accuracy for checkpoint selection. Epoch 8 was selected without using confirmation predictions. Four-view rotation TTA was then evaluated on validation without threshold search.

| Split/status | Accuracy | Balanced Accuracy | Macro-F1 | Macro-AUROC | All gates |
|---|---:|---:|---:|---:|:---:|
| Development validation, n=246 | 94.72 | 92.74 | 92.87 | 98.73 | yes |
| Internal confirmation audit, n=222 | 90.09 | 88.11 | 87.37 | 98.65 | no |

Validation prediction SHA-256 is `3cd43c2165260d107fbe551832c6829bddd4216798aabcd5d157a4728fb4b8d3`. Its 2,000-bootstrap 95% CIs are Accuracy 91.87--97.16%, Balanced Accuracy 88.45--96.70%, Macro-F1 88.64--96.60%, and Macro-AUROC 97.66--99.57%. Confirmation prediction SHA-256 is `200fcaa5f84255ce0a3b7677e695eb0ac13d2a9601c5b8bef857f46b514556e5`.

The targeted LSIL-weight refinement that followed was negative (best validation result 93.09/91.03/90.76/98.85%) and was stopped after its predeclared minimum/early-stopping condition.

## Locked old-test audit

The validation-best domain-robust model was frozen before a single TTA1 export of the historically inspected test split. Raw grouped results were 94.40% Accuracy, 90.91% Balanced Accuracy, 92.09% Macro-F1, and 97.89% Macro-AUROC. A source-aware bias calibrator fixed at regularization 0.3 before export worsened the result to 93.97/90.72/91.69/97.87%. Neither row passes all gates; no audit parameter will be retuned on these test predictions.

## Claim rule

An exploratory result on the previously inspected test split cannot by itself restore confirmatory status. If the locked method succeeds there, it will be reported as an audit result; the final all-four paper claim still requires a newly locked internal confirmation split, nested group cross-validation, or an untouched external test set.

After the new internal confirmation split failed to reproduce the development result, the only supported all-four wording is explicitly limited to the development validation cohort. The results do **not** support wording that all four gates were achieved on an independent, locked, test, confirmation, or external cohort.
