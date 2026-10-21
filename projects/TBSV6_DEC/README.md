# DEC and comparative evaluation

This implementation extends the TBS-SemAlign pipeline with diagnosis–evidence compatibility (DEC) modeling and comparative evaluation. It contains configurations and procedures for examining diagnostic support, sufficiency, contradiction, and the relation between case-level predictions and ROI-level evidence.

## Experimental components

- DEC component ablations.
- Controlled semantic modeling with matched supervision.
- Alternative MIL aggregators with the same TBS interpretation head.
- Representation and model comparisons.
- Source-held-out evaluation and calibration.
- Model-based report assessment.

Use the experiment-specific configuration, partition, random seed, and checkpoint for each analysis. Results from different protocols are kept separate. The two project implementations use the same Python package name and should be installed in separate environments.

See [Experimental reproduction](../../docs/REPRODUCIBILITY.md), [Datasets and evaluation cohorts](../../docs/DATASETS.md), and [Reader evaluation](../../docs/PHYSICIAN_REVIEW.md) for the corresponding procedures and definitions.
