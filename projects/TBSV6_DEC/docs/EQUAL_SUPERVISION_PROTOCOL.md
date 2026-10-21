# Historical semantic-stage equal-supervision protocol

## Scope

This protocol isolates the effects of hierarchical explanation aggregation,
learned prototype heads, and DEC while holding the encoder, input budget,
direct supervision, sampler, training budget and evaluation rule fixed. It does
not use the doctor-review Web data and does not modify the existing 200-report
pool.

The experiment role is
`historical_semantic_stage_controlled_comparison`. It uses the original
historical split and ROI manifest:

- `data/processed/manifests/splits.jsonl`
- `data/processed/rois/roi_manifest.jsonl`

It is **not an independent confirmation experiment**. The later confirmation
ROI pool is excluded because its upstream candidate construction is not a clean
source for this four-arm controlled comparison.

The four fully resolved configurations are:

1. `equal_supervision_flat_multitask_independent.yaml`
2. `equal_supervision_hierarchical_independent_heads.yaml`
3. `equal_supervision_hierarchical_learned_prototypes.yaml`
4. `equal_supervision_hierarchical_learned_prototypes_dec.yaml`

The word `semantic` is intentionally absent from the last two configuration
names. Current `PrototypeBank` vectors are learned from task labels and are not
anchored by a frozen text encoder. They support a learned-prototype comparison,
not a pathology-text alignment claim.

## Registered differences

All four groups use the same historical split and ROI manifest, ConvNeXtV2-Tiny
backbone initialization, sampler, class weights, five-epoch ROI pretraining,
40-epoch maximum budget, early stopping, checkpoint-selection metric, direct
loss weights and TTA1 evaluation. `reset_seed_after_model_init: true` resets
the stochastic stream after each alternative head has been constructed. Shared
parameter initialization and the initial post-construction RNG state are
therefore matched within a seed; structurally different branches may diverge
thereafter. The suite also sets `save_last_checkpoint: false`: only `best.pt`
is retained to stay within server storage limits. The global default remains
`true` for backward compatibility with other training jobs.

Only the following fields may differ:

- `semalign.semantic_head_mode`
- `semalign.use_clinical_quality_gate`
- `semalign.use_confounder_gate`
- `semalign.use_diagnosis_prototypes`
- `semalign.use_topk_case_evidence`
- `semalign.losses.dec`
- human-readable experiment ID and label

Run the configuration-only audit before every queue:

```bash
python scripts/audit_equal_supervision_configs.py \
  --output results/equal_supervision_historical/config_audit.json
```

The staged runner records SHA-256 hashes for both manifests. Since every arm
references the same immutable files, label exposure is identical by
construction. It also records train/validation/test group overlap, effective
semantic-pretraining label counts after conflict filtering, and both available
and ranked Top-24 ROI-label counts. The latter is exact for validation/test;
training uses Top-12 anchors plus a seeded random remainder, so its Top-24 count
is explicitly stored only as a deterministic reference.

`suite_plan.json` is write-once. Every run stores that plan's digest alongside
its resolved-config digest. Resuming under changed code, data, source configs or
seed membership is rejected and requires a new output root.

Before any module that may import PyTorch is loaded, the runner registers
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. A missing variable is set automatically; an
existing different value is rejected. The actual value is written into
`suite_plan.json`, inherited by each run through the plan fingerprint, copied
into `frozen_suite.json`, and revalidated at train/validation, freeze and test
stages. This deterministic-runtime fix applies to newly started formal runs;
an earlier smoke-test process must not be promoted into the final table.

## Staged execution

The dedicated runner has no generic override argument and never invokes
`run_dec_experiment.py`; therefore the historical default
`dec_finetune_override.yaml` cannot be added implicitly.

First run one matched-seed, all-four-arm pilot. This checks implementation and
loss behavior only and cannot be used as the final multi-seed table:

```bash
python -u scripts/run_equal_supervision.py \
  --stage train-val \
  --seeds 260830 \
  --output-root results/equal_supervision_historical_pilot
```

For the final table, train and validate every arm under all three registered
seeds. This stage never exports or evaluates the historical test split:

```bash
python -u scripts/run_equal_supervision.py \
  --stage train-val \
  --seeds 260830 260831 260832 \
  --output-root results/equal_supervision_historical
```

Only after all 12 validation runs are complete, freeze the exact configs,
checkpoints, validation predictions and validation metrics:

```bash
python scripts/run_equal_supervision.py \
  --stage freeze \
  --seeds 260830 260831 260832 \
  --output-root results/equal_supervision_historical
```

Historical test export is a separate command. It first recomputes every frozen
hash and aborts before reading test data if anything changed:

```bash
python -u scripts/run_equal_supervision.py \
  --stage test \
  --seeds 260830 260831 260832 \
  --output-root results/equal_supervision_historical
```

After `historical_test_complete.json` exists, generate the publication-facing
table with the fail-closed audit summarizer:

```bash
python scripts/summarize_equal_supervision.py \
  --results-root results/equal_supervision_historical \
  --output-dir results/equal_supervision_historical/summary
```

The summarizer refuses partial or changed suites. It verifies all 12 registered
runs and their frozen/test SHA-256 digests, recomputes the saved diagnostic
metrics, requires exact group and target identity across every arm and seed, and
reports only the three pre-registered adjacent contrasts. McNemar tests remain
per seed because the same historical groups recur across seeds; they are never
pooled into a single inferential p-value.

The runner uses the fixed positive-evidence MIL rule and never calls the
validation-selected DEC-alpha evaluator for this table. Report TTA1,
unadjusted model probabilities as the primary comparison. DEC-adjusted
probabilities and TTA4 belong in separate sensitivity analyses. Any truly
independent confirmation analysis remains a separate experiment and must not
be relabeled from this historical test result.

## Reuse boundary

The historical progressive four-layer ablations change which labels are used
and cannot populate this table. Historical `w/o DEC` runs used another split or
warm start and remain a separate preliminary ablation. A checkpoint may be
reused only when its fully resolved configuration, selection rule, historical
data hashes, post-model-init reseed behavior and code path match this protocol.
In practice the clean suite starts all arms from the registered pretrained
encoder; the seed260857 second-stage refinement cannot be mixed with these
comparator runs.
