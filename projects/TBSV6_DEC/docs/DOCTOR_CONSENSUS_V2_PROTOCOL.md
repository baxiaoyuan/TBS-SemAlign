# Doctor consensus v2 auxiliary-training protocol

The source Web reports and review JSON files are read-only. The importer creates a
versioned derivative under `artifacts/doctor_feedback_20260912`; it never writes to
the report or review roots.

Only exact, field-level agreement between doctor1 and doctor2 is supervised. Reader
disagreements remain invalid rather than being resolved by union, majority logic, or
the model prediction. Ambiguous ontology mappings are excluded. In particular,
`metaplastic_repair`, legacy `normal_epithelial`, `unassessable`, and
`abnormal_glandular_epithelial` are not assigned a model phenotype.

The 188 source groups are split before ROI expansion. A deterministic, diagnosis-
stratified 80/20 group split yields 150 doctor-training groups and 38 held-out doctor
validation groups, with zero group overlap. The main classification train/validation/
historical-test manifests remain unchanged; all reviewed groups belong to the
separate `review` split.

Training uses three label families with adequate consensus support:

- clinical candidate quality;
- positive diagnosis support (for ROI diagnosis replay only);
- exact mapped cell phenotype.

Evidence and confounder labels remain in the audit artifact, but are assigned zero
training weight because exact positive consensus is too sparse for a defensible
multi-label loss. Case-level reader judgements are reserved for evaluation and are
not used as diagnosis-training targets.

The matched comparison is the same hierarchical learned-prototype + DEC protocol,
seeds 260830--260832, with the doctor auxiliary replay settings as the only scientific
difference. Validation artifacts must be complete and hashed before historical-test
prediction export. The held-out 38 doctor groups are the only doctor-labelled set
eligible for direct evaluation of the doctor-informed model.
