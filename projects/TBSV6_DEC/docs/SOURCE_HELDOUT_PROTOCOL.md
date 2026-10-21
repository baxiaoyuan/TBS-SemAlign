# Fixed-ROI semantic-stage source-held-out protocol

## Claim boundary

The registered experiment role is
`fixed_roi_semantic_stage_source_held_out`. It trains new diagnosis-only MIL
heads on cached, public-pretrained ConvNeXtV2 ROI features. The feature encoder,
ROI proposals and ROI selection have already been fixed upstream.

Therefore, the only permitted wording is **fixed-ROI semantic-stage
source-held-out diagnosis evaluation**. These results are neither end-to-end
source-held-out results nor external validation. They cannot establish that the
upstream locator, ROI selector or encoder generalizes to an unseen source.

This protocol does not modify the Web application, the doctor reader study, or
any existing formal experiment code or checkpoint.

It is also a **diagnosis/data-shortcut precheck**, not the Full DEC
source-held-out experiment. Mean MIL, CLAM and Conv-MIL can test how far a
diagnosis head transfers when source identity is removed from development, but
they cannot establish that Full DEC improves source-held-out evidence validity.

## Registered inputs and comparators

The input is the schema-v2 frozen ConvNeXt ROI feature cache produced by
`cache_mil_features.py`. Every input split must contain aligned `datasets`,
`group_ids`, `record_ids`, `targets`, masks, coordinates and per-slot
`roi_metadata`. The preparation step verifies every ROI linkage digest and the
shared backbone, manifest, feature dimension and preprocessing identity.

The registered source IDs are `apcdata`, `cccid_v2`, `lbc` and `riva`. An
unregistered source fails the protocol instead of being silently ignored. The
registered models and seeds are:

- Mean MIL, CLAM and Conv-MIL;
- seeds 260830, 260831 and 260832.

All models receive the same cached features, label set, sampling weights,
parameter-width setting, maximum epoch budget, early-stopping rule and
validation selection metric. A run has no checkpoint override, so a historical
mixed-source checkpoint cannot enter this experiment.

## Full-group split and NA rule

The historical `train`/`val`/`test` cache files are merged only by the
non-model preparation process. For each candidate held-out source:

1. any label-conflicting group is excluded in full and recorded;
2. a group spanning multiple source IDs fails closed because source holdout is
   undefined for that group;
3. every label-consistent group from the held-out source is assigned to the
   held-out partition;
4. the remaining complete groups are split into train and validation by a
   fixed hash within each development-source × class stratum;
5. train, validation and held-out group intersections must all be zero, and the
   held-out source must be absent from train and validation.

A fold is eligible only if every one of NILM, LSIL, HSIL and SCC has at least
eight independent groups in train, two in validation, and eight in the
held-out source. If any source × class cell is below its registered minimum,
the complete source fold is marked
`NA_insufficient_source_by_class_support`. No model job is generated and no
four-class Macro-F1 or Macro-AUROC is computed for that fold. Missing classes
are never filled with zero and never hidden inside a macro average.

## Physical no-read boundary

Preparation writes three different files per eligible source:
`train.pt`, `validation.pt` and `heldout.pt`. The `train-val` stage contains
only code paths that load the first two files. It selects `best.pt`, exports
validation group predictions, fits scalar temperature on validation groups and
freezes the checkpoint/config/cache/code hashes while attesting that the
held-out cache was unopened.

Held-out access is protected at suite level. Every eligible source × model ×
seed train/validation run must finish before
`suite_train_val_frozen.json` can be created. The freeze check verifies all
artifacts and deliberately does not stat, hash or open any held-out cache.
The evaluation entry point refuses to load `heldout.pt` without this complete
suite freeze. This prevents an early held-out result from influencing a later
checkpoint or comparator.

## Server sequence

Do not run any GPU command until the plan and NA report have been inspected.
First inventory the three required cache files. This is a CPU-only check:

```bash
python scripts/prepare_source_heldout.py \
  --config configs/source_heldout_fixed_roi.yaml \
  --cache-dir results/mil_comparison_20260908/feature_cache_v2 \
  --output-root results/source_heldout_fixed_roi_20260908 \
  --stage inventory
```

The synchronized 2026-09-08 artifact snapshot currently contains only
`feature_cache_v2/test.pt`. The historical `train.pt` and `val.pt` caches are
schema v1 and cannot be promoted because they lack auditable per-slot ROI
linkage. Thus the current snapshot is **blocked for training** until train,
validation and test schema-v2 caches coexist. The legacy caches may first be
used for a read-only feasibility audit (never training):

```bash
python scripts/audit_source_heldout_feasibility.py \
  --cache-dir results/mil_comparison/feature_cache \
  --output results/source_heldout_v1_feasibility.json
```

That complete v1 audit contains 2,595 records, 1,616 groups, 31
label-conflicting groups and zero cross-source groups. Post-conflict independent
group counts are:

| Source | NILM | LSIL | HSIL | SCC | Four-class held-out status |
|---|---:|---:|---:|---:|---|
| APCData | 28 | 16 | 3 | 0 | NA: HSIL/SCC insufficient |
| CCCID V2 | 345 | 157 | 140 | 195 | candidate eligible |
| LBC | 507 | 20 | 62 | 15 | candidate eligible |
| RIVA | 1 | 57 | 37 | 2 | NA: NILM/SCC insufficient |

Thus the expected four-class suite is two candidate folds, not four: CCCID V2
and LBC. Final eligibility still comes only from the strict v2 plan. APCData and
RIVA must remain NA even if a model could technically emit four logits.

If the v2 identity audit reduces the candidate set to zero, stop: that is a
data-design blocker, not a failed model run. Do not create caches or queue MIL
jobs. An honest alternative is a separately registered binary NILM-versus-
positive source-held-out screen. The v1 counts suggest APCData, CCCID V2 and LBC
could support that binary endpoint, while RIVA still cannot because it has only
one independent NILM group. A claim covering RIVA requires additional
independent NILM data; a four-class RIVA claim also requires SCC data. Another
acceptable route is to acquire a new source with adequate support for all four
classes. Source-specific partial-class tasks may be reported only as exploratory
analyses and must not be averaged into the four-class LOSO endpoint.

If those two candidate folds are scientifically useful, generate only the
missing train and validation v2 files beside the already verified test v2 file.
This separate GPU command is documented but was not launched locally:

```bash
python -u scripts/cache_mil_features.py \
  --base-config configs/train.yaml \
  --comparison-config configs/mil_comparison.yaml \
  --output-dir results/mil_comparison_20260908/feature_cache_v2 \
  --splits train val
```

Do not copy or rename the v1 train/validation files into the v2 directory. The
inventory must report `cache_schema_version: 2`, `has_datasets: true` and
`has_roi_metadata: true` for all three splits before planning is allowed.

As an early warning only, the available v2 test cache has 377 records and 235
groups. After excluding three label-conflicting APCData groups, its valid group
counts are APCData (NILM 7, HSIL 1), CCCID V2 (NILM 50, LSIL 23, HSIL 20, SCC
27), LBC (NILM 72, LSIL 4, HSIL 10, SCC 1), and RIVA (LSIL 11, HSIL 6). These
test-only counts do not decide final eligibility, but they show why the full
three-cache support audit must be allowed to return NA for multiple sources.

Create the immutable plan only after all three files pass inventory:

```bash
python scripts/prepare_source_heldout.py \
  --config configs/source_heldout_fixed_roi.yaml \
  --cache-dir results/mil_comparison_20260908/feature_cache_v2 \
  --output-root results/source_heldout_fixed_roi_20260908 \
  --stage plan
```

Review `protocol_plan.json`, especially `fold_plan.folds[].status`, every
`na_reasons` entry, excluded label-conflict groups, input hashes and the
calculated resource estimate. Use a new output root for any protocol change.
Then physically materialize only eligible folds:

```bash
python scripts/prepare_source_heldout.py \
  --config configs/source_heldout_fixed_roi.yaml \
  --cache-dir results/mil_comparison_20260908/feature_cache_v2 \
  --output-root results/source_heldout_fixed_roi_20260908 \
  --stage materialize
```

Run the non-GPU safety check and write a dry-run command plan:

```bash
python scripts/check_source_heldout_ready.py \
  --protocol-root results/source_heldout_fixed_roi_20260908 \
  --stage train-val

python scripts/run_source_heldout_suite.py \
  --protocol-root results/source_heldout_fixed_roi_20260908 \
  --stage train-val \
  --output-plan results/source_heldout_fixed_roi_20260908/train_val_commands.json
```

Only after checking the dry-run plan, explicitly start the sequential GPU jobs:

```bash
python scripts/run_source_heldout_suite.py \
  --protocol-root results/source_heldout_fixed_roi_20260908 \
  --stage train-val \
  --execute
```

Freeze the entire registered train/validation suite. This command starts no GPU
process and opens no held-out cache:

```bash
python scripts/check_source_heldout_ready.py \
  --protocol-root results/source_heldout_fixed_roi_20260908 \
  --stage freeze
```

Generate and inspect the evaluation command plan, then explicitly execute it:

```bash
python scripts/run_source_heldout_suite.py \
  --protocol-root results/source_heldout_fixed_roi_20260908 \
  --stage evaluate \
  --output-plan results/source_heldout_fixed_roi_20260908/evaluate_commands.json

python scripts/run_source_heldout_suite.py \
  --protocol-root results/source_heldout_fixed_roi_20260908 \
  --stage evaluate \
  --execute
```

Finally, perform the fail-closed artifact audit and summary:

```bash
python scripts/summarize_source_heldout.py \
  --protocol-root results/source_heldout_fixed_roi_20260908 \
  --output-dir results/source_heldout_fixed_roi_20260908/summary
```

## Outputs and diagnostics

Every run retains:

- resolved configuration and protocol/fold/code hashes;
- a newly trained `best.pt` and its SHA-256;
- validation and held-out per-group probabilities bound to checkpoint and
  cache hashes;
- raw primary accuracy, balanced accuracy, Macro-F1, Macro-AUROC and binary
  screening metrics;
- raw and validation-temperature-scaled ECE, multiclass Brier and NLL;
- top-label and LSIL one-vs-rest reliability-bin data and a diagram;
- count and row-normalized four-class confusion matrices, plus explicit LSIL
  support, precision, recall, F1, error destinations and false-positive origin;
- group-bootstrap 95% confidence intervals.

Raw probabilities are primary. Temperature scaling is a secondary calibration
analysis fit exclusively on non-held-out validation groups. The summarizer
recomputes saved metrics from per-group predictions, verifies group/target
identity across all models and seeds, and refuses an incomplete eligible suite.

## Resource and launch estimate

For `F` eligible sources, the full matrix contains `F × 3 × 3 = 9F` training
runs. The current planning bound is 1–3 GPU minutes per fixed-feature run, or
`9F–27F` sequential GPU minutes. The v1 feasibility audit predicts `F=2`, hence
18 candidate runs and approximately 18–54 GPU minutes; the v2 plan may reduce
that count further but may not increase it by relaxing support thresholds. This
range is a scheduling estimate, not a measurement for the new protocol. Run
exactly one eligible pilot first and record peak GPU memory and elapsed time
before reserving the remaining queue.

The missing complete schema-v2 cache is a separate prerequisite. Historical
cache metadata lists 1,846 train, 372 validation and 377 test records (2,595
total), containing 27,478 valid ROI slots. Train plus validation account for
2,218 records and 23,640 valid ROI slots. The existing schema-v2 test file is
about 15 MB, so proportional full-cache storage is roughly 0.11 GB; reserve at
least 0.25 GB for temporary writes and metadata. Because no trustworthy cache
generation duration was retained in the synchronized artifacts, budget a
provisional 12–40 GPU minutes for the missing train/validation feature pass and
replace that range with measured timing after the first split. This prerequisite
is not included in the MIL-head runtime estimate above.

Each eligible fold partitions the usable input records once, so the conservative
derived-cache disk upper bound is `F × total input-cache bytes`; the exact value
is written to `protocol_plan.json`. Preparation temporarily holds the input
caches and one derived split in CPU memory. Keep GPU concurrency at one until
the pilot confirms memory headroom. The server preflight reports free disk,
the exact registered job count and the cache-derived disk bound, but never
starts a GPU process.

Before launch, confirm all of the following:

- `protocol_plan.json` and every fold manifest pass their SHA-256 checks;
- ineligible sources have NA manifests and no runnable cache/job entries;
- every eligible train/validation cache excludes the held-out source;
- no held-out result exists before the suite freeze;
- there is sufficient disk for the plan's derived-cache upper bound and run
  artifacts;
- no old mixed-source checkpoint is copied into a run directory;
- `CUBLAS_WORKSPACE_CONFIG` is absent or exactly `:4096:8`;
- the pilot finishes before the remaining sequential jobs are launched.

## Full DEC extension: required next experiment

It is not safe to add a nominal `Full DEC` arm directly to the current cached
MIL runner. The schema-v2 cache contains frozen generic ROI features and case
diagnosis targets, but Full DEC training also requires aligned phenotype,
evidence, confounder, sufficiency and contradiction supervision and its
semantic-head computation. Reusing an old mixed-source Full DEC checkpoint
would violate source holdout; calling a newly invented diagnosis-only feature
head “Full DEC” would mislabel the method.

The executable extension should therefore be a separate protocol with these
steps:

1. Reuse the frozen group assignments from `protocol_plan.json` to materialize
   source-specific `split_manifest.jsonl` and `roi_manifest.jsonl` files. Verify
   every record/ROI backlink and remove the held-out source from **all**
   diagnosis, semantic-pretraining, calibration and model-selection inputs.
2. Register fresh-pretrained `w/o DEC` and `Full DEC` arms, three seeds, equal
   label exposure, equal ROI budget and the same train/validation groups. Do not
   warm-start either arm from a mixed-source checkpoint.
3. Finish and hash every arm/seed train-validation checkpoint before any Full
   DEC held-out manifest is made readable to the evaluator, using the same
   suite-level freeze pattern as this precheck.
4. Preflight held-out support separately for diagnosis class, direct evidence,
   hard confounder, sufficiency and contradiction labels. A missing label family
   makes that metric NA for the source; it must not be replaced by a weak or
   model-generated proxy.
5. Report case classification only as a secondary transfer check. The decisive
   Full DEC comparison is compatibility accuracy, mean margin,
   evidence-qualified accuracy, hard-confounder FPR, Top-6 intrusion and fixed
   validation-threshold sufficiency/contradiction.

The present implementation deliberately stops before this extension because
the synchronized workspace does not contain complete source-filtered semantic
manifests or evidence-label support audits. Until those blockers are resolved,
the MIL results can diagnose dataset shortcut risk but cannot answer whether
Full DEC itself generalizes across sources.
