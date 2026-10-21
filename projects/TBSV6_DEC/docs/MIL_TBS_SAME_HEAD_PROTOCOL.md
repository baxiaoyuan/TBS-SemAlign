# MIL aggregators with the same TBS explanation head

## Scope

This is a controlled historical-internal comparison of the case aggregator.
Every lane uses the same original image/ROI data, frozen train/validation/test
split, direct TBS labels, semantic heads, DEC definition, sampling policy,
optimizer, epoch budget, early-stopping rule, checkpoint-selection rule and
three seeds. Doctor-review data are disabled and are neither opened nor hashed
by the runner.

The five registered lanes are:

| Registered lane | Paper-safe name | Fidelity boundary |
|---|---|---|
| `mean_mil` | Mean MIL + TBS | Exact mean aggregator definition |
| `abmil` | ABMIL + TBS | Standard gated-attention aggregator |
| `clam_style` | CLAM-style + TBS | Not a full CLAM reproduction |
| `dsmil_style` | DSMIL-style + TBS | Not a full DSMIL reproduction |
| `conv_mil` | Conv MIL + TBS | Project Conv-MIL aggregator |

Do not rename `clam_style` or `dsmil_style` to CLAM or DSMIL in a table. A full
reproduction additionally requires all original method-specific training and
sampling details, which this controlled same-head experiment does not claim.

## Frozen protocol

- Seeds: `260830`, `260831`, `260832`.
- `initial_checkpoint: null`; every lane starts from its seed-matched
  initialization rather than a Full-DEC checkpoint.
- `use_doctor_feedback: false`; all doctor pretraining/replay epochs and weights
  are zero.
- The CLAM-style instance auxiliary loss and DSMIL-style dual-stream auxiliary
  loss both have fixed weight `0.3`. They reuse the same diagnosis labels and do
  not introduce extra labels. For DSMIL-style, the raw auxiliary term is
  `0.5 × (CE(bag logits, y) + CE(critical-instance logits, y))`.
- Test export is rejected until all 15 validation runs and their configuration,
  checkpoint and prediction hashes have been frozen.
- The plan hashes the actually consumed `split_manifest` and `roi_manifest`.
  The legacy `data.manifest` field is unconsumed by this path and may be absent;
  the plan records it but does not pretend it is a training input.
- Failed training attempts are retained as `attempt_NNN/FAILED.json`. A retry
  creates a new attempt instead of overwriting the failed one.
- Each successful run stores the resolved config, best checkpoint, training
  history, validation predictions, test predictions, evaluation output and
  SHA-256-bound completion markers.

The protocol equalizes the training and supervision budget. Trainable parameter
counts may differ because the aggregator is the intended architectural variable;
the final report must disclose those counts rather than claiming identical
parameter counts.

## Parallel execution and memory gate

The suite has five logical lanes, but the current A800 80-GB host is limited to
two concurrent training processes. Each lane runs its three seeds serially. The
launcher first runs a two-process, one-seed memory pilot; it stops the full suite
if either pilot fails. It never launches 15 training processes simultaneously.

```bash
cd /hy-tmp/TBS/TBSV6_DEC
bash scripts/start_mil_tbs_same_head_suite.sh
```

Default output:

`results/mil_tbs_same_head_20260911`

For a fresh rerun, set `MIL_TBS_OUTPUT_ROOT` to a new directory. Never point a
new formal run at an existing suite with a different plan hash.

## Required reporting

The final table includes per-seed and mean values for case Accuracy, Balanced
Accuracy, Macro-F1, Macro-AUROC, Compatibility Accuracy, target mean margin and
rejection rate. Evidence, phenotype and confounder metrics may be added only
when they are computed from the same direct labels and saved predictions.

This experiment supports a claim about whether the TBS explanation stack can be
used with several MIL aggregation strategies under the same internal protocol.
It is not external validation, source-held-out validation or a doctor-reader
comparison.
