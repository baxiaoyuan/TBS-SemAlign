# Installation and experimental reproduction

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

## Research use

The repository provides implementation, parameters, structured reader assessments, and experiment outputs. Reproduction of GPU-dependent training requires a compatible execution environment. Deployment of the reader interface requires separately configured authentication and data access controls.
