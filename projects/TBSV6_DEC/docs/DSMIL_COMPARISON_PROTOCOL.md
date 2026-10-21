# DSMIL comparison protocol

This experiment adds the dual-stream MIL aggregator from the CVPR 2021 DSMIL
paper to the existing frozen-feature diagnosis comparison.

## Registered role

- Encoder: the same frozen ImageNet-pretrained ConvNeXtV2 cache used by the
  other diagnosis-only MIL comparators.
- ROI pool: the same ordered Top-24 fixed ROI bags.
- Splits and evaluation unit: unchanged; validation selects the checkpoint and
  the historical test is aggregated by `group_id`, with conflicting-target
  groups excluded in full.
- Seeds: 260830, 260831, and 260832.
- Optimization budget: identical to the existing fixed-feature MIL comparison.
- Dual-stream objective: equal weight on the bag-stream and critical-instance
  cross-entropy losses.
- Inference: equal average of bag-stream and critical-instance logits.

The implementation is a masked, batched, multiclass adaptation of the official
DSMIL aggregator. It retains the paper's critical-instance query, class-specific
attention, and two supervised streams. It must be described as an adaptation,
not as an execution of the authors' original WSI preprocessing or self-supervised
encoder.

This comparison measures diagnostic aggregation on a fixed representation. It
does not establish evidence validity, external generalization, or an independent
confirmation result.
