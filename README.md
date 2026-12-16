# TBS-SemAlign

## TBS-guided semantic alignment for interpretable cervical cytology

TBS-SemAlign is a research framework for connecting case-level cervical cytology predictions with region-of-interest (ROI) evidence organized according to the Bethesda System (TBS). The implementation combines cell localization and segmentation, semantic representation learning, multiple-instance learning (MIL), and diagnosis–evidence compatibility (DEC) assessment. Structured reports associate each predicted diagnosis with selected ROIs, cell phenotypes, morphological evidence, and potential confounders.

## Start here

| To reproduce or inspect | Start with |
| --- | --- |
| Install the software | [Environment setup and experiment commands](docs/REPRODUCIBILITY.md). Install the two implementations in separate environments: both import as `tbsv6`. |
| Trace an image to a report | [TBSV6 pipeline](projects/TBSV6/README.md) and [checkpoint files, restoration paths and checksums](docs/WEIGHTS.md). |
| Compare diagnosis–evidence compatibility models | [DEC implementation](projects/TBSV6_DEC/README.md) and [experiment records](experiments/). Match the split, seed and model variant; the TBSV6 pipeline weights are not interchangeable with trained DEC variants. |
| Interpret the reader-study outcomes | [Cohort and endpoint definitions](docs/PHYSICIAN_REVIEW.md). Reader judgments concern the displayed evidence, not an independent clinical diagnosis. |

## Method overview

1. **ROI localization and segmentation.** Localize candidate cells and delineate image regions for subsequent representation and morphological analysis.
2. **TBS semantic modeling.** Organize ROI predictions into diagnostic categories, cell phenotypes, morphological evidence, and confounder-related concepts.
3. **Case aggregation and DEC.** Aggregate ROI representations with MIL and evaluate diagnostic support, evidence sufficiency, and contradiction using the configured DEC formulation.
4. **Evidence presentation.** Select ROIs and generate structured reports linking case predictions to local visual and semantic evidence.

The repository includes controlled semantic ablations, DEC component ablations, alternative MIL aggregators, representation comparisons, calibration analyses, and source-held-out evaluation implementations. Results are interpreted with their corresponding data partition, random seed, model configuration, and evaluation procedure.

## Repository structure

| Directory | Contents |
|---|---|
| [projects/TBSV6/](projects/TBSV6/) | ROI localization, segmentation, semantic modeling, report generation, and reader-review interface |
| [projects/TBSV6_DEC/](projects/TBSV6_DEC/) | DEC, controlled ablations, MIL comparisons, representation experiments, and evaluation procedures |
| [experiments/](experiments/) | Experiment configurations and quantitative results |
| [weights/](weights/) | Model parameter index, inference configuration, and SHA-256 checksums |
| [physician_review/](physician_review/) | Structured assessments of the 200-report reader-study cohort |
| [data_catalog/](data_catalog/) | Dataset composition and source-by-class-by-partition distributions |
| [provenance/](provenance/) | File checksums and links between research records and evaluation outputs |

## Data and reader evaluation

The dataset manifests contain records from **CCCID V2, RIVA, APCData, Mendeley LBC, and SIPaKMeD**. These sources support different diagnostic, localization, segmentation, or cell-phenotype tasks. Dataset composition, task roles, and partition definitions are described in [Datasets and evaluation cohorts](docs/DATASETS.md).

The reader study comprises **200 reports**, with 50 reports in each of four categories: NILM, LSIL, HSIL, and SCC. Two readers provided initial and supplementary assessments, yielding 800 structured assessment records. The evaluation addresses local diagnostic support, evidence sufficiency, and contradictions. Report selection and endpoint definitions are specified in [Reader evaluation](docs/PHYSICIAN_REVIEW.md).

## Model parameters

The [model release](https://github.com/baxiaoyuan/TBS-SemAlign/releases/tag/tbsv6-final-20261021) provides the three TBSV6 main-pipeline checkpoints for ROI localization, segmentation, and semantic interpretation. Restoration paths, inference parameters, and checksums are provided in [Model parameters](docs/WEIGHTS.md).

## Reproducibility

See [Installation and experimental reproduction](docs/REPRODUCIBILITY.md) for environment setup and experiment entry points. The two implementations share the Python package name `tbsv6` and should be installed in separate environments. Comparisons should use matched partitions and the experiment-specific configurations.

## Data availability

**Public-source datasets.** Obtain the original images from their respective providers under the applicable terms. See [datasets and evaluation cohorts](docs/DATASETS.md) for source names and task roles. The public-source reader study and the private hospital cohort are separate.

**Private hospital cervical cytology dataset.** Hospital slides and case-level hospital reports are not distributed through this repository. To request access for non-commercial medical AI research, email either Wenyuan Tang at [wenyuantang@std.uestc.edu.cn](mailto:wenyuantang@std.uestc.edu.cn) or the corresponding author, Yiming Miao, at [yimingmiao@uestc.edu.cn](mailto:yimingmiao@uestc.edu.cn). Include your institutional affiliation, research purpose and the data you need. Access requires approval by the relevant institution and a signed data use agreement; submitting a request does not guarantee access. Do not email patient identifiers or post them in GitHub issues.

**Physician review.** The 200-report study described above used public-source images. Its structured assessments in this restricted repository must not be confused with the private hospital reports. Individual reader records are not offered for public download.

## Intended use

This is research software, not a validated clinical diagnostic system.
