# Installation and experimental reproduction

## Quick check: a synthetic split, no GPU or patient data

From the repository root, use Python 3.10–3.12 and run:

```bash
cd projects/TBSV6_DEC
python -B -c 'from runpy import run_path; t=run_path("tests/test_splitting.py"); t["test_review_quota_and_group_isolation"](); print("PASS: group isolation and review quotas")'
```

Expected output: `PASS: group isolation and review quotas`. The [test fixture](../projects/TBSV6_DEC/tests/test_splitting.py) constructs 360 synthetic field records (90 per class); it checks the review quota of 30 per class and that a source group is not shared across partitions. It needs no network, weights or microscopy images. This checks split logic, not model accuracy or end-to-end inference.

## Environment setup

Both implementations use the Python package name `tbsv6`. Install them in separate environments to avoid ambiguous imports. The following example selects the DEC implementation:

```bash
cd projects/TBSV6_DEC
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Choose compatible Python, PyTorch, CUDA, and hardware versions for the selected experiment. Adapt dataset and result paths in the configuration to the execution environment. Original microscopy images must be obtained separately from their providers.

## Optional DEC training environment

From the repository root, the [DEC environment definition](../projects/TBSV6_DEC/environment.yml) specifies Python 3.11, PyTorch 2.5.1, torchvision 0.20.1 and CUDA runtime 12.4. Choose a compatible NVIDIA driver for GPU experiments. To use a distinct environment name:

```bash
cd projects/TBSV6_DEC
conda env create -n tbsv6-dec -f environment.yml
conda activate tbsv6-dec
python -m pip install -e '.[dev]'
python -m pytest -q tests/test_dec.py
```

The last command exercises [DEC scoring tests](../projects/TBSV6_DEC/tests/test_dec.py) on synthetic tensors. It is not the training or evaluation used to calculate manuscript metrics.

## Experimental workflow

1. Prepare the dataset-specific records and source-group partitions using the data configuration.
2. Select the model and experiment configuration, including the random seed, training budget, label availability, and checkpoint selection rule.
3. Run the corresponding training or evaluation script from `scripts/`.
4. Retain predictions, configurations, and metric outputs together for each experiment.
5. Compare models only within matched evaluation protocols and report seed-level variation separately from sample-level uncertainty.

Main implementation entry points include `run_pipeline.py`, `evaluate_all.py`, `materialize_rois.py`, and `generate_report_pool.py`. The DEC implementation additionally includes scripts for controlled semantic ablations, same-head MIL comparisons, source-held-out evaluation, calibration, and model-based report assessment. Check each script's command-line help and configuration before execution.

## Models and reader assessments

Restore the main-pipeline checkpoints using [Model parameters](WEIGHTS.md). Use the experiment-specific checkpoint and configuration when reproducing an ablation or comparison result.

Reader-study outcomes are defined in [Reader evaluation](PHYSICIAN_REVIEW.md). Evaluation annotations and any auxiliary supervision must be assigned according to the corresponding experimental protocol; records used for model fitting or threshold calibration must be distinguished from evaluation records.

## Reproducing a reported result

| Result | What must match the paper |
| --- | --- |
| Model comparison or ablation | Use the [experiment records](../experiments/) for the same model arm, checkpoint and seed. Keep the split, reference labels, aggregation unit and calibration fixed. Report the per-seed results before summarising across seeds. |
| ROI example or report-level explanation | Match the report ID, ROI ID, displayed diagnosis and model run. A crop from another report is not a replacement for the example shown. |
| Physician-review proportion | Use the [endpoint definitions](PHYSICIAN_REVIEW.md), one cohort and one reader at a time. Count distinct eligible reports. “At least one supporting ROI” is derived from ROI responses; evidence sufficiency, strong contradiction and overall compatibility use report-level responses. Missing ratings are not negative responses. |

When reporting a run, record the code commit, configuration, weight checksum, split manifest, analysis unit and metric inputs. The public-source review cohort is selected for reader assessment; do not use its size as the denominator of an independent diagnostic validation. Hospital source files are not required for the quick check and are not included for unrestricted reproduction.

## Research use

The repository provides implementation, parameters, structured reader assessments, and experiment outputs. Reproduction of GPU-dependent training requires a compatible execution environment. Deployment of the reader interface requires separately configured authentication and data access controls.
