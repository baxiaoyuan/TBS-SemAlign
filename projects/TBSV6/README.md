# TBSV6 implementation

TBSV6 implements the primary image-to-report pipeline of TBS-SemAlign for cervical cytology. Its components cover ROI localization, segmentation, TBS semantic modeling, structured report generation, and reader assessment.

## Components

- `configs/`: data, training, evaluation, and reporting configurations.
- `tbsv6/`: model, data-processing, training, evaluation, and reporting modules.
- `scripts/`: command-line entry points for model training, inference, reporting, and reader review.
- `tests/`: implementation tests.

The main-pipeline weights are described in [Model parameters](../../docs/WEIGHTS.md). Installation and experimental procedures are documented in [Experimental reproduction](../../docs/REPRODUCIBILITY.md).

Dataset definitions and the two-reader report evaluation are described in the [repository overview](../../README.md). Model outputs are intended for research and require interpretation within the specified evaluation protocol.
