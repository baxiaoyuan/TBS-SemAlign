# DEC evidence-validity comparison protocol

## Purpose and claim boundary

This protocol produces the advisor-requested five-row DEC comparison without
turning model outputs into their own reference standard. The registered rows are
`w/o DEC`, `Support only`, `w/o Sufficiency`, `w/o Contradiction`, and `Full DEC`.

The comparison is a retrospective internal mechanism analysis. It is not an
independent confirmation or an external clinical validation experiment.

Protocol v2 additionally pre-registers one data-integrity rule: when records
sharing a `group_id` carry more than one target, the entire group is excluded.
No majority vote, model prediction, or confidence score is used to resolve the
target. The excluded IDs and their SHA-256 are frozen in the validation registry
and independently audited on test.

## Existing-artifact audit

Current DEC prediction JSONL files contain the fields needed for case diagnosis
and internal DEC measurements:

- `record_id`, `group_id`, `target`, and `diagnosis_probability`;
- `dec_support`, `dec_sufficiency`, `dec_contradiction`, and
  `dec_compatibility` (each case-by-class);
- ROI-level model outputs such as `confounder_probability` and
  `evidence_probability`.

The current files do **not** contain an independent clinical hard-confounder or
evidence-validity reference. In particular, `dec_confounder_burden`, predicted
confounder probabilities, predicted sufficiency, and predicted contradiction are
model outputs. None may be used as gold labels.

Older downloaded DEC predictions also lack `checkpoint_sha256`. They are rejected
by the new summarizer. Predictions must be re-exported with the current
`export_dec_predictions.py`, which binds each row to the exact checkpoint path and
SHA-256.

Concrete audit of the locally retained selected-model artifacts on 2026-09-08:

| Artifact | Records | Independent groups | Required DEC arrays | Row-level checkpoint SHA | Independent validity gold |
|---|---:|---:|:---:|:---:|:---:|
| `val_dec_predictions.jsonl` | 372 | 250 | yes | no | no |
| `test_dec_predictions.jsonl` | 377 | 235 | yes | no | no |

Their SHA-256 values are respectively
`5132561c67d7c67067bb00d74c1047ba44a35df2ae6058964c8f6381dfd6c5a9` and
`7de29a09cc1bde57c92a45034c76126843b3093313a0c1f8d0911382dd0f77d0`.
These files are suitable for schema inspection only, not for the strict final
comparison.

## Registered table columns

| Column | Definition | Evidence status without independent clinician labels |
|---|---|---|
| Case F1 ↑ | Four-class Macro-F1 from the raw hierarchical case-head probability, after mean aggregation within independent `group_id` | Direct diagnostic outcome |
| Compatibility Accuracy ↑ | Whether the largest group-mean DEC compatibility belongs to the target class | `internal_proxy` |
| Mean margin ↑ | Target-class DEC compatibility minus the best alternative | `internal_proxy` |
| Hard-confounder FPR ↓ | Positive case prediction among independently labelled hard-confounder NILM groups | `NA` |
| Evidence-qualified Accuracy ↑ | Case correct **and** clinician evidence sufficient **and** no clinician critical contradiction, divided by independently evidence-labelled groups | `NA` |
| Rejection ↓ | The joint predicted-class qualification score—minimum of sufficiency, non-contradiction, and normalized compatibility margin—falls below the frozen Full-DEC validation threshold | Internal operating characteristic |

The JSON output additionally retains `correct AND model-accepted` and accepted-case
accuracy as explicitly named internal proxies. They are deliberately excluded
from the Evidence-qualified Accuracy column.

## Fixed validation threshold

Threshold selection is separated from test summarization:

1. For each seed, group Full DEC validation predictions by `group_id`.
2. For the model-predicted class, calculate sufficiency, contradiction, and the
   compatibility margin against the best alternative. Normalize the margin to
   `[0, 1]`, then use the minimum of sufficiency, `1 - contradiction`, and the
   normalized margin as the deployment-qualification score.
3. Select the deterministic order-statistic threshold attaining at least the
   prespecified validation target coverage (recommended registration: 80%).
4. Freeze the threshold together with the manifest, code, config, checkpoint,
   validation prediction, and group/target hashes.
5. Apply that same seed-specific Full-DEC threshold unchanged to all five variants
   on test.

The rule does not use test data or clinician labels. Consequently, it is an
internal selective-output operating point, not a clinical evidence-validity
threshold.

## Fail-closed gates

The summarizer refuses to produce a table unless all of the following hold:

- exactly five registered variants × three fixed seeds are present;
- all 15 runs are freshly trained from one registered initial checkpoint, whose
  path and SHA-256 are frozen with the validation registry;
- the DEC loss and component weights match the registered ablation definition;
- after removing only seed/bookkeeping and registered DEC fields, all configs are
  identical across arms and seeds;
- every validation and test prediction row has a valid split, unique record ID,
  four-class probabilities, all DEC component arrays, and exact checkpoint path
  and SHA-256 binding;
- validation groups/targets and test groups/targets match across every arm and
  seed;
- the registered `exclude_entire_group_if_multiple_targets` rule is applied
  identically across arms and seeds, with excluded IDs and hashes retained;
- the frozen manifest, summarizer, config, checkpoint, validation predictions,
  thresholds, and optional gold reference remain byte-identical;
- any registered independent gold file declares blinded clinician consensus,
  no model-output use during annotation, and freezing before test analysis.

If no independent gold file is registered, Hard-confounder FPR and
Evidence-qualified Accuracy are written as `not_estimable`/`NA`; the tool does not
silently substitute model predictions.

## Suite manifest

The manifest may be JSON or YAML. Paths are resolved relative to the manifest.
Every `runs` item is explicit so that no directory-name heuristic can silently
select a different checkpoint.

```yaml
schema_version: 2
protocol: dec_evidence_validity_comparison_v2
role: retrospective_internal_dec_mechanism_comparison
independent_confirmation: false
grouping:
  unit: group_id
  conflict_policy: exclude_entire_group_if_multiple_targets
variants:
  - without_dec
  - support_only
  - without_sufficiency
  - without_contradiction
  - full_dec
seeds: [260830, 260831, 260832]
training:
  require_fresh_training: true
  test_export_after_threshold_freeze: true
  common_initial_checkpoint: /hy-tmp/TBS/TBSV6/results/main/semproto/best.pt
threshold:
  reference_variant: full_dec
  score: minimum_predicted_sufficiency_noncontradiction_normalized_compatibility_margin
  selection_rule: full_dec_validation_target_coverage_order_statistic
  target_coverage: 0.80
independent_gold: null
runs:
  - variant: without_dec
    seed: 260830
    config: runs/without_dec/seed_260830/resolved_config.yaml
    checkpoint: runs/without_dec/seed_260830/checkpoint/best.pt
    validation_predictions: runs/without_dec/seed_260830/val_dec_predictions.jsonl
    test_predictions: runs/without_dec/seed_260830/test_dec_predictions.jsonl
  # Explicitly register the other 14 runs.
```

When independently collected labels become available, replace `null` before the
freeze stage with:

```yaml
independent_gold:
  path: independent_clinician_gold.jsonl
  provenance:
    source_type: independent_clinician_consensus
    blinded_to_variant: true
    model_outputs_used_for_annotation: false
    frozen_before_test_analysis: true
```

Each gold JSONL row uses `group_id`, `split`, `target`, and nullable
`hard_confounder`, `evidence_sufficient`, and `critical_contradiction`. Sufficiency
and contradiction must either both be Boolean or both be null.

## Commands

Freeze validation thresholds before test summarization:

```bash
python scripts/summarize_dec_evidence_validity.py \
  --stage freeze-thresholds \
  --manifest results/dec_evidence_validity/suite_manifest.yaml \
  --threshold-registry results/dec_evidence_validity/threshold_registry.json
```

After all registered test predictions have been exported:

```bash
python scripts/summarize_dec_evidence_validity.py \
  --stage summarize \
  --manifest results/dec_evidence_validity/suite_manifest.yaml \
  --threshold-registry results/dec_evidence_validity/threshold_registry.json \
  --output-dir results/dec_evidence_validity/summary
```

The second stage emits JSON, CSV, and Markdown. Each output retains per-run seed,
threshold, config/checkpoint/prediction SHA-256 values and the common test
group/target fingerprint. It also emits
`dec_evidence_validity_group_results.jsonl`, which retains each group's target,
prediction, DEC components, acceptance decision, optional gold labels, and the
config/checkpoint/prediction hashes used for that row.

The staged server queue
`scripts/queue_dec_evidence_validity_after_comparisons.sh` waits for the existing
comparison post-processing task and requires the formal equal-supervision
historical-test completion marker. It then refuses any pre-existing output root,
trains all 15 runs from the common warm-start checkpoint, freezes thresholds only
after every validation run succeeds, and exports test predictions only after the
freeze. The queue is provided for later execution and is not started by this
implementation step.

## Paper-use rule

The table may support claims about diagnostic performance and model-internal DEC
separation. It cannot support the claim that DEC evidence is clinically valid
until the two external-gold columns are estimable from independently collected
labels. If either column is `NA`, the corresponding paper claim must remain
qualified or be removed.
