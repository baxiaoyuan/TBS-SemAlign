# Model parameters

The [TBSV6 model release](https://github.com/baxiaoyuan/TBS-SemAlign/releases/tag/tbsv6-final-20261021) contains the main-pipeline parameters for ROI localization, segmentation, and semantic interpretation.

| Component | Release asset | Restore within projects/TBSV6/ |
|---|---|---|
| ROI localization | TBSV6_locator_best.pt | results/main/locator/best.pt |
| Segmentation | TBSV6_segmenter_best.pt | results/main/segmenter/best.pt |
| Semantic interpretation | TBSV6_semproto_best.pt | results/main/semproto/best.pt |

The three files correspond to the main-pipeline checkpoints referenced by evaluate_all.py, materialize_rois.py, calibrate_report_gate.py, and generate_report_pool.py. Checkpoints for separate ablation configurations or random seeds are not interchangeable with these model parameters.

## Integrity and inference configuration

File sizes, SHA-256 checksums, and download locations are recorded in [weights/checkpoints.json](../weights/checkpoints.json). Verify each downloaded file against its checksum before use.

[weights/inference_artifacts/](../weights/inference_artifacts/) contains structured report-gate calibration parameters and RIVA cross-fit adapter parameters. Restore these files using the restore_to mappings in its manifest.json; the TBSV6/ prefix maps to projects/TBSV6/ in this repository.

Third-party pretrained parameters, intermediate checkpoints, and comparison-model weights are not included in this release. Their availability and use are governed by the corresponding model providers and experiment configurations.
