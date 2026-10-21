# Reader evaluation

## Study material and assessments

The reader evaluation consists of 200 cervical cytology reports, with 50 reports per diagnostic category. Two readers (doctor1 and doctor2) assessed each report in an initial and a supplementary stage. The dataset contains 400 initial and 400 supplementary assessment records.

Initial assessments address ROI-level diagnostic support and report attributes. Supplementary assessments include evidence sufficiency, contradictions, corrected cell types, morphological evidence, and confounder-related observations. Structured ratings are retained; free-text comments and direct personal identifiers are excluded.

## Endpoints

- **At least one supporting ROI:** at least one displayed ROI is assigned status = supports by the reader.
- **Evidence sufficiency:** the supplementary assessment records evidence_sufficiency = sufficient.
- **Operational evidence-qualified diagnosis (EQ):** the model prediction matches the reference diagnosis, evidence is sufficient, and contradiction_level is none or weak.

The intersection requires both readers to meet the same report-level endpoint. It is not an adjudicated consensus, and the supporting ROI selected by each reader need not be identical. Reader 1, Reader 2, and the intersection are reported separately. Missing assessments are treated as unavailable rather than as negative observations.

## Per-class results

Each result cell lists **Reader 1 / Reader 2 / intersection**. The denominator is 50 reports per category; all initial and supplementary assessment records are available for this cohort.

| Category | Reports | At least one supporting ROI | Evidence sufficient | Operational EQ |
|---|---:|---|---|---|
| NILM | 50 | 50/50 (100.0%) / 48/50 (96.0%) / 48/50 (96.0%) | 49/50 (98.0%) / 49/50 (98.0%) / 49/50 (98.0%) | 49/50 (98.0%) / 49/50 (98.0%) / 49/50 (98.0%) |
| LSIL | 50 | 9/50 (18.0%) / 0/50 (0.0%) / 0/50 (0.0%) | 10/50 (20.0%) / 0/50 (0.0%) / 0/50 (0.0%) | 10/50 (20.0%) / 0/50 (0.0%) / 0/50 (0.0%) |
| HSIL | 50 | 22/50 (44.0%) / 1/50 (2.0%) / 1/50 (2.0%) | 21/50 (42.0%) / 1/50 (2.0%) / 0/50 (0.0%) | 21/50 (42.0%) / 1/50 (2.0%) / 0/50 (0.0%) |
| SCC | 50 | 34/50 (68.0%) / 9/50 (18.0%) / 9/50 (18.0%) | 30/50 (60.0%) / 3/50 (6.0%) / 3/50 (6.0%) | 28/50 (56.0%) / 3/50 (6.0%) / 3/50 (6.0%) |

These endpoints assess the evidential properties of the selected reports. They are distinct from case-classification accuracy, clinical diagnostic performance, and model-internal compatibility scores. Selection criteria and source-group composition are described in [Datasets and evaluation cohorts](DATASETS.md).

## Data organization

- physician_review/cohort_manifest.json: report identifiers, diagnostic categories, and source-group mappings.
- physician_review/initial/doctor1/ and doctor2/: initial structured assessments.
- physician_review/supplement/doctor1/ and doctor2/: supplementary structured assessments.
- physician_review/summary.json: aggregate counts and assessment availability.

The included records are restricted to this 200-report cohort. Data access, secondary analyses, and redistribution remain subject to applicable research permissions and data-use terms.
