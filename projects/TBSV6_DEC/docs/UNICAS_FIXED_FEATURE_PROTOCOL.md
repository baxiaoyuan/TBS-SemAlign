# UniCAS frozen-feature paired comparison protocol

Status: locally implemented and statically checked; no UniCAS feature cache or performance result exists yet.  
Scope: offline research pipeline only. This protocol does not modify or call the doctor-review Web application.

## 1. Question and controlled comparison

This experiment tests whether replacing the frozen ImageNet ConvNeXtV2-Tiny ROI
representation with the frozen UniCAS representation changes the diagnosis-only
Conv-MIL result. It is not a reproduction of the UniCAS slide-level multi-task
aggregator and it is not a fine-tuning experiment.

The paired reference is `conv_mil`, identified as the preregistered paired
diagnosis-only reference in `COMPARISON_EXPERIMENT_REPORT_2026-09-08.md`. The
following remain identical to `configs/mil_comparison.yaml`:

- Top-24 ROI bags and the same `configs/train.yaml` ROI manifest;
- the train/validation/test split labels already stored in that manifest;
- Conv-MIL implementation, hidden dimension, optimizer, loss, class weights,
  epoch schedule, validation-only selection rule and group-level evaluation;
- seeds 260830, 260831 and 260832.

The encoder-mandated input changes from the ConvNeXt cache's 256 pixels to
UniCAS's 224 pixels. Therefore this is a comparison of frozen representation
pipelines (encoder plus declared preprocessing), not a claim that only numerical
weights changed.

## 2. Official source and explicit assumptions

The implementation was transcribed from the official UniCAS repository at commit
`523c005648def2f59edfc032b8113f2951082f3a` (main branch observed 2026-09-08):

- repository: <https://github.com/peter-fei/UniCAS>
- model-loading example: <https://github.com/peter-fei/UniCAS/blob/523c005648def2f59edfc032b8113f2951082f3a/README.md>
- official slide encoder: <https://github.com/peter-fei/UniCAS/blob/523c005648def2f59edfc032b8113f2951082f3a/slide-level/encode.py>
- official encoder dataset: <https://github.com/peter-fei/UniCAS/blob/523c005648def2f59edfc032b8113f2951082f3a/slide-level/my_dataset.py>

Locked architecture: `timm.models.VisionTransformer`, patch size 16, embedding
dimension 1024, depth 24, 16 heads, `init_values=1e-5`,
`mlp_ratio=5.34375`, `GluMlp(gate_last=False)`, SiLU, image size 224,
three input channels and no classifier (`num_classes=0`). The official repository
names `timm==1.0.5`, but that version is absent from both PyPI's published
release list and the official timm Git tag registry. The registered integration
therefore uses the first published successor, `timm==1.0.7`, in a separate
package root. This is an explicit integration deviation: every cache binds the
runtime version and architecture fingerprint, and loading must report zero
missing or unexpected keys.

Weight-loading assumptions are deliberately narrow:

1. The file is the official encoder checkpoint named `UniCAS.pth`, obtained from
   an official link. No file has been downloaded or verified by this local work.
2. As in the official example, the checkpoint is a raw mapping from parameter
   names to tensors, not a nested training checkpoint.
3. The official call uses `strict=False`. This integration uses the same call but
   rejects the run if PyTorch reports even one missing or unexpected key. The
   complete load report is stored in each split cache.
4. The configuration contains a fail-closed SHA placeholder. The exact SHA-256
   observed on the server must be reviewed and written into a copied, frozen
   config before extraction. A filename is not accepted as identity.

The official README declares 224-pixel input and 1024-dimensional output. Its
slide dataset code applies ImageNet normalization and then rearranges 256-pixel
patches, without documenting an explicit 224 resize. For this ROI experiment we
honor the model's explicit 224 contract and use the project's deterministic
`PIL RGB -> cv2.INTER_AREA 224x224 -> float32/255 -> ImageNet mean/std -> CHW`
path. This choice is an integration assumption, not an undocumented claim about
UniCAS pretraining. The entire transform specification is hashed into every
cache identity.

## 3. Cache identity and refusal rules

Every UniCAS cache is stored in its own directory and carries:

```text
cache identity = SHA256(canonical JSON(
  identity schema,
  backbone = unicas_vit_large_patch16_224,
  actual UniCAS weight SHA-256,
  official architecture fingerprint,
  official source revision and timm version,
  transform fingerprint
))
```

`cache_identity.json`, every split payload and final metadata must agree. A
non-empty directory without an identity lock, a different weight, a different
transform, a non-1024 feature tensor, a non-224 input declaration, or a
ConvNeXt cache causes an error. The MIL runner independently verifies all three
split payloads and requires a common ROI-manifest SHA before training.

## 4. Local static verification (safe now)

This command does not load a checkpoint, initialize the 304M-parameter model,
select CUDA, or train anything:

```bash
cd /Users/wendy/Desktop/TBS/TBSV6_DEC
PYTHONPATH=. python scripts/check_unicas_integration.py
PYTHONPATH=. pytest -q tests/test_unicas_integration.py tests/test_mil_baselines.py
```

The expected local result is that protocol checks pass while `weight_preflight`
reports that the checkpoint is absent and its SHA has not been configured. That
is not a model result.

## 5. Server preflight and execution (only after current formal training ends)

First confirm that the existing formal job has finished. Do not reuse its Python
environment or GPU process. Create a separate environment with the official
`timm==1.0.7`, copy `configs/mil_comparison_unicas.yaml` to a run-specific frozen
config, calculate the official file's SHA-256, and replace the placeholder in
that copy. Never edit the ConvNeXt cache directory.

CPU-only preflight:

```bash
cd /hy-tmp/TBS/TBSV6_DEC
sha256sum /absolute/path/to/official/UniCAS.pth
PYTHONPATH=. python scripts/check_unicas_integration.py \
  --unicas-config configs/mil_comparison_unicas_RUN.yaml \
  --weights /absolute/path/to/official/UniCAS.pth \
  --require-weight
```

After reviewing the preflight JSON, generate the independent cache. The directory
name should include the first 16 characters of the verified weight SHA for human
readability; the script still enforces the full cryptographic identity internally.

```bash
PYTHONPATH=. python scripts/cache_unicas_features.py \
  --base-config configs/train.yaml \
  --comparison-config configs/mil_comparison_unicas_RUN.yaml \
  --weights /absolute/path/to/official/UniCAS.pth \
  --output-dir results/mil_unicas/feature_cache_WEIGHTSHA16 \
  --splits train val test

PYTHONPATH=. python scripts/audit_mil_feature_cache.py \
  --base-config configs/train.yaml \
  --comparison-config configs/mil_comparison_unicas_RUN.yaml \
  --cache-dir results/mil_unicas/feature_cache_WEIGHTSHA16 \
  --output results/mil_unicas/cache_identity_audit.json
```

Only if the audit says `all_checks_pass: true`, run the same Conv-MIL aggregation
for the three locked seeds, one command at a time or through a scheduler that does
not overlap the current formal workload:

```bash
PYTHONPATH=. python scripts/run_mil_baseline.py \
  --base-config configs/train.yaml \
  --comparison-config configs/mil_comparison_unicas_RUN.yaml \
  --cache-dir results/mil_unicas/feature_cache_WEIGHTSHA16 \
  --model conv_mil --seed 260830 \
  --output results/mil_unicas/conv_mil_seed260830
```

Repeat only for seeds `260831` and `260832`. Test metrics must not be reported
until all three runs and their identity fields have been audited.

## 6. Items that require server evidence

- official checkpoint byte size and SHA-256;
- raw state-dict format and zero missing/unexpected keys under `timm==1.0.7`;
- a CPU or single-ROI smoke test confirming `[1, 3, 224, 224] -> [1, 1024]`;
- GPU memory and throughput for `encoder_microbatch_size=4` (reduce only this
  extraction microbatch if needed; it does not change the statistical protocol);
- train/validation/test cache counts, cache SHA-256 values and ROI-manifest SHA;
- three complete Conv-MIL runs and paired group-ID/target identity against the
  existing ConvNeXt Conv-MIL reference.

There are no UNI or CONCH integrations or results in this protocol, and no UniCAS
download, cache, smoke result, training result or performance number is implied.
