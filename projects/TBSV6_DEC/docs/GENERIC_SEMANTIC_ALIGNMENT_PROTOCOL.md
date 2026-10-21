# Generic semantic alignment baseline: registered protocol and current gate

## Status

The implementation and prompt registry are present, but **no result exists**. The
experiment is intentionally blocked until the official OpenAI CLIP ViT-B/32
checkpoint is available and the generated anchor artifact SHA-256 is frozen in a
copied run config. The placeholder config must never be submitted as a runnable
experiment or cited as a result.

## What this baseline is

The honest method name is **OpenAI-CLIP-text-geometry anchored hierarchical
alignment**. The current ConvNeXtV2 ROI encoder is trained to predict the same
diagnosis, phenotype, morphology-evidence, confounder and clinical-quality labels
as the hierarchical learned-prototype arm, but the four prototype banks are
replaced by immutable anchors derived from the pretrained OpenAI CLIP ViT-B/32
text encoder. Only one temperature per bank remains trainable.

This is a text-anchored semantic baseline. It is **not** a zero-shot CLIP image
classifier and it is **not** a pathology-specific vision-language model. Because
the current image tower is not CLIP's image tower, the paper must not describe it
as retaining a pretrained joint image-text coordinate system. A separate
full-CLIP image/text baseline would change the representation and input transform
and should be reported as a foundation-model comparison, not merged into this
controlled semantic ablation.

## Why the 512-to-384 conversion is defensible

The prompt-ensemble vectors are normalized in the original 512-dimensional CLIP
text space. A joint eigendecomposition of their Gram matrix then produces a
384-dimensional coordinate representation of this finite registered anchor set.
There are only 34 anchors, so the new coordinates can reproduce every pairwise
anchor inner product (up to floating-point tolerance) without a trainable
projection. This preserves text-anchor geometry while keeping the SemProto
embedding size and shared architecture unchanged. The generated artifact,
prompt registry, builder and official source checkpoint are all content-hashed.

## Fair comparison

Compare this arm with `hierarchical_learned_prototypes` first, then compare the
winner with `hierarchical_learned_prototypes_dec`. Freeze the following across
arms and matched seeds:

- train/validation/test group manifests and eligible ROI list;
- all directly exposed labels and validity masks;
- ConvNeXtV2 backbone, 24-ROI input budget and data transforms;
- semantic pretraining and end-to-end epoch budgets, optimizer, sampler, class
  weights, selection metric and early-stopping rule;
- diagnosis, binary, positive-subtype, ROI-diagnosis, phenotype, evidence,
  confounder, clinical-ranker, ordinal and domain loss weights;
- `losses.prototype=0` and `losses.dec=0` for the generic-versus-learned semantic
  comparison;
- three matched seeds, validation-only model selection, and frozen checkpoint,
  config, prediction and code hashes before historical-test export.

Fixed text anchors remove 34×384 trainable prototype coordinates while retaining
four trainable temperatures: 13,056 fewer trainable parameters than the learned
prototype arm. This is about 0.05% of the roughly 28.6M-parameter model, but the
exact observed counts must be exported per run. Do not claim exact parameter
equality. Report both counts and describe the budgets as near-matched.

## Build gate

The [official OpenAI CLIP repository](https://github.com/openai/CLIP) documents
`encode_text`/`encode_image`, natural-language similarity inference and an MIT
license. Its
[model registry](https://github.com/openai/CLIP/blob/main/clip/clip.py) publishes
ViT-B/32 with checkpoint SHA-256
`40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af`.
After installing the official `openai/CLIP` package and obtaining that checkpoint:

```bash
python scripts/build_generic_text_anchors.py \
  --checkpoint /approved/local/path/ViT-B-32.pt \
  --output artifacts/generic_semantic/openai_clip_vit_b32_text_anchors_384.json
```

Copy `configs/generic_semantic_alignment_openai_clip_override.yaml` to a
run-specific frozen config and replace `REPLACE_AFTER_BUILD` with the emitted
artifact SHA-256. A missing artifact, placeholder digest, changed prompts, wrong
label order, wrong embedding dimension, or non-official source checkpoint is a
hard error.

## CONCH boundary

CONCH is a pathology vision-language model, but the
[official implementation](https://github.com/mahmoodlab/CONCH) directs users to
gated Hugging Face weights that require approved access. Until that access and checkpoint identity are
available, CONCH is a blocked planned baseline and must not be represented by
OpenAI CLIP numbers. Public OpenAI CLIP is a legal generic comparator under its
published license and weight URL; it is not a substitute for a completed CONCH
experiment.

## Claims allowed after the experiment

- Allowed: fixed generic text geometry performs better/worse than learned
  prototypes under the registered protocol, with measured uncertainty.
- Not allowed: generic VLM alignment is clinically validated, unless the direct
  evidence gold standard and reader comparison are completed.
- Not allowed: CONCH was evaluated, unless the official CONCH checkpoint was
  actually used and its license/access provenance and SHA-256 were archived.
