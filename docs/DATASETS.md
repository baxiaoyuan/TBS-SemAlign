# Datasets and evaluation cohorts

## Dataset composition

Dataset counts refer to standardized image records, rather than patients, ROI bags, or independent source groups. The quality-screening manifest contains 4,423 records; the partition manifest contains 4,188 records.

| Dataset | Quality-screening manifest | Partition manifest | Principal task roles |
|---|---:|---:|---|
| CCCID V2 | 1111 | 1023 | Diagnostic and cell-phenotype modeling |
| RIVA | 959 | 881 | Localization, diagnostic modeling, and confounder-related supervision |
| APCData | 425 | 425 | Cell localization and derived field-level annotations |
| Mendeley LBC | 962 | 955 | Field-level diagnostic modeling and report generation |
| SIPaKMeD | 966 | 904 | Cell-phenotype modeling and segmentation-related auxiliary tasks |

The partition manifest records train: 2695; val: 528; test: 563; review: 402. Detailed source-by-class-by-partition distributions and the corresponding manifest checksums are available in [data_catalog/manifest_statistics.json](../data_catalog/manifest_statistics.json).

Dataset-specific annotation levels and task assignments are defined in the data configuration. Source references are provided in [projects/TBSV6_DEC/configs/data_sources.yaml](../projects/TBSV6_DEC/configs/data_sources.yaml). Original images are accessed through the dataset providers under their respective licenses and data-use terms. Candidate sources without records in the partition manifest are not included in the dataset counts above.

## Experimental partitions

The 232-, 246-, and 222-group evaluations correspond to distinct experimental protocols. Their sample membership and roles must be interpreted using the associated configuration and prediction files. Results from these protocols are reported separately; the group counts are not additive and are distinct from image-record counts.

Source-group membership is the basis for examining overlap between training, auxiliary supervision, threshold calibration, and evaluation. Independence is assessed for the checkpoint and protocol under evaluation, rather than inferred from a partition name alone.

## Reader-study cohort

The reader evaluation includes 200 reports representing 188 source groups: 185 reports from Mendeley LBC and 15 from RIVA. Each diagnostic category—NILM, LSIL, HSIL, and SCC—contributes 50 reports.

Report selection used class quotas and report-generation criteria, including agreement between the model prediction and the reference category, availability of distinct ROIs, and quality, support, and confounder-related gates. Reader outcomes therefore characterize the selected reports; they are not estimates of diagnostic accuracy in an unselected population. The report-to-source mapping is provided in [physician_review/cohort_manifest.json](../physician_review/cohort_manifest.json).

## Restricted hospital data

The hospital cohort is separate from the public datasets listed above. Hospital slides, patient-level reports and individual hospital reader responses are not included here. For non-commercial research enquiries, see the [email contacts and access conditions](../README.md#data-availability). Please do not post data requests or patient information in GitHub issues.
