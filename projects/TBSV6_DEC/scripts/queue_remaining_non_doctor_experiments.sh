#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/hy-tmp/TBS/TBSV6_DEC"
WAIT_SESSION="dec_evidence_validity_20260908"
DEC_COMPLETE="$PROJECT_ROOT/results/dec_evidence_validity_20260908/summary/dec_evidence_validity_summary.json"
CODE_ARCHIVE="$PROJECT_ROOT/.codex_upload_20260908/remaining_non_doctor_code_20260909_v2.tar.gz"
CODE_ARCHIVE_SHA256="552a71472d8884c3fc3a9b1beebf1597a07dde17a28e2010be6bdb73cb9eba6a"
FOUNDATION_PACKAGES="$PROJECT_ROOT/.foundation_packages_20260909_v4"
UNICAS_WEIGHT="$PROJECT_ROOT/assets/foundation_models/unicas/UniCAS.pth"
CLIP_WEIGHT="$PROJECT_ROOT/assets/foundation_models/openai_clip/ViT-B-32.pt"
MIL_V2_CACHE="$PROJECT_ROOT/results/mil_comparison_20260908/feature_cache_v2_timm1029_20260910"
SOURCE_ROOT="$PROJECT_ROOT/results/source_heldout_fixed_roi_20260910_timm1029"
UNICAS_ROOT="$PROJECT_ROOT/results/mil_unicas_20260908"
GENERIC_ROOT="$PROJECT_ROOT/results/generic_semantic_alignment_20260908"

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
  sleep 60
done
if [[ ! -s "$DEC_COMPLETE" ]]; then
  echo "DEC evidence-validity suite did not finish; remaining queue is blocked."
  exit 1
fi

for session in \
  foundation_env_prepare_20260909_v4 \
  unicas_download_20260908 \
  openai_clip_download_20260908; do
  while tmux has-session -t "$session" 2>/dev/null; do
    sleep 30
  done
done

for required in \
  "$FOUNDATION_PACKAGES/requirements.freeze.txt" \
  "$FOUNDATION_PACKAGES/requirements.freeze.txt.sha256" \
  "$UNICAS_WEIGHT" \
  "$UNICAS_WEIGHT.sha256" \
  "$CLIP_WEIGHT" \
  "$CLIP_WEIGHT.sha256" \
  "$CODE_ARCHIVE"; do
  if [[ ! -s "$required" ]]; then
    echo "Required non-doctor experiment asset is missing: $required"
    exit 1
  fi
done

observed_archive_sha256="$(sha256sum "$CODE_ARCHIVE" | awk '{print $1}')"
if [[ "$observed_archive_sha256" != "$CODE_ARCHIVE_SHA256" ]]; then
  echo "Remaining-experiment code archive SHA-256 mismatch."
  exit 1
fi
sha256sum -c "$FOUNDATION_PACKAGES/requirements.freeze.txt.sha256"
sha256sum -c "$UNICAS_WEIGHT.sha256"
sha256sum -c "$CLIP_WEIGHT.sha256"

for fresh_root in "$SOURCE_ROOT" "$UNICAS_ROOT" "$GENERIC_ROOT"; do
  if [[ -e "$fresh_root" ]]; then
    echo "Fresh output root already exists; refusing reuse: $fresh_root"
    exit 1
  fi
done
if [[ -e "$MIL_V2_CACHE" ]]; then
  echo "Fresh schema-v2 cache root already exists; refusing unaudited partial reuse."
  exit 1
fi

tar -xzf "$CODE_ARCHIVE"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
foundation_python() {
  PYTHONPATH="$FOUNDATION_PACKAGES:$PROJECT_ROOT" python "$@"
}

python -m pytest -q \
  tests/test_source_heldout_protocol.py \
  tests/test_source_heldout_runner_guards.py \
  tests/test_generic_text_alignment.py
foundation_python -m pytest -q \
  tests/test_unicas_integration.py \
  tests/test_mil_baselines.py

# Priority 1: source-held-out diagnosis/data-shortcut precheck.
python -u scripts/cache_mil_features.py \
  --base-config configs/train.yaml \
  --comparison-config configs/mil_comparison.yaml \
  --output-dir "$MIL_V2_CACHE" \
  --splits train val test
python scripts/prepare_source_heldout.py \
  --config configs/source_heldout_fixed_roi.yaml \
  --cache-dir "$MIL_V2_CACHE" \
  --output-root "$SOURCE_ROOT" \
  --stage inventory
python scripts/prepare_source_heldout.py \
  --config configs/source_heldout_fixed_roi.yaml \
  --cache-dir "$MIL_V2_CACHE" \
  --output-root "$SOURCE_ROOT" \
  --stage plan
python scripts/prepare_source_heldout.py \
  --config configs/source_heldout_fixed_roi.yaml \
  --cache-dir "$MIL_V2_CACHE" \
  --output-root "$SOURCE_ROOT" \
  --stage materialize
python scripts/check_source_heldout_ready.py \
  --protocol-root "$SOURCE_ROOT" \
  --stage train-val
python scripts/run_source_heldout_suite.py \
  --protocol-root "$SOURCE_ROOT" \
  --stage train-val \
  --output-plan "$SOURCE_ROOT/train_val_commands.json" \
  --execute
python scripts/check_source_heldout_ready.py \
  --protocol-root "$SOURCE_ROOT" \
  --stage freeze
python scripts/run_source_heldout_suite.py \
  --protocol-root "$SOURCE_ROOT" \
  --stage evaluate \
  --output-plan "$SOURCE_ROOT/evaluate_commands.json" \
  --execute
python scripts/summarize_source_heldout.py \
  --protocol-root "$SOURCE_ROOT" \
  --output-dir "$SOURCE_ROOT/summary"

# Priority 2: official UniCAS frozen-representation comparison.
mkdir -p "$UNICAS_ROOT"
foundation_python scripts/freeze_foundation_experiment_config.py \
  --kind unicas \
  --template configs/mil_comparison_unicas.yaml \
  --asset "$UNICAS_WEIGHT" \
  --output "$UNICAS_ROOT/mil_comparison_unicas_frozen.yaml"
foundation_python scripts/check_unicas_integration.py \
  --unicas-config "$UNICAS_ROOT/mil_comparison_unicas_frozen.yaml" \
  --weights "$UNICAS_WEIGHT" \
  --require-weight
unicas_sha256="$(sha256sum "$UNICAS_WEIGHT" | awk '{print $1}')"
unicas_cache="$UNICAS_ROOT/feature_cache_${unicas_sha256:0:16}"
foundation_python scripts/cache_unicas_features.py \
  --base-config configs/train.yaml \
  --comparison-config "$UNICAS_ROOT/mil_comparison_unicas_frozen.yaml" \
  --weights "$UNICAS_WEIGHT" \
  --output-dir "$unicas_cache" \
  --splits train val test
foundation_python scripts/audit_mil_feature_cache.py \
  --base-config configs/train.yaml \
  --comparison-config "$UNICAS_ROOT/mil_comparison_unicas_frozen.yaml" \
  --cache-dir "$unicas_cache" \
  --output "$UNICAS_ROOT/cache_identity_audit.json"
for seed in 260830 260831 260832; do
  foundation_python scripts/run_mil_baseline.py \
    --base-config configs/train.yaml \
    --comparison-config "$UNICAS_ROOT/mil_comparison_unicas_frozen.yaml" \
    --cache-dir "$unicas_cache" \
    --model conv_mil \
    --seed "$seed" \
    --output "$UNICAS_ROOT/conv_mil_seed${seed}"
done
foundation_python scripts/summarize_mil_comparison.py \
  --results-root "$UNICAS_ROOT" \
  --output-dir "$UNICAS_ROOT/summary"

# Priority 3: generic fixed text-geometry semantic control.
mkdir -p "$GENERIC_ROOT/artifacts"
foundation_python scripts/build_generic_text_anchors.py \
  --checkpoint "$CLIP_WEIGHT" \
  --output "$GENERIC_ROOT/artifacts/openai_clip_vit_b32_text_anchors_384.json"
python scripts/freeze_foundation_experiment_config.py \
  --kind generic-text \
  --template configs/generic_semantic_alignment_openai_clip_override.yaml \
  --asset "$GENERIC_ROOT/artifacts/openai_clip_vit_b32_text_anchors_384.json" \
  --output "$GENERIC_ROOT/generic_semantic_frozen.yaml"

for seed in 260830 260831 260832; do
  run_root="$GENERIC_ROOT/seed_$seed"
  python -u scripts/run_dec_experiment.py \
    --base-config configs/equal_supervision_hierarchical_learned_prototypes.yaml \
    --override "$GENERIC_ROOT/generic_semantic_frozen.yaml" \
    --output "$run_root" \
    --seed "$seed" \
    --validation-only
  python scripts/evaluate_positive_mil.py \
    --predictions "$run_root/val_dec_predictions.jsonl" \
    --output "$run_root/validation_raw_metrics.json" \
    --split-name validation \
    --seed "$seed"
  test -s "$run_root/checkpoint/best.pt"
  test -s "$run_root/val_dec_predictions.jsonl"
  test -s "$run_root/validation_raw_metrics.json"
  test ! -e "$run_root/test_dec_predictions.jsonl"
done

generic_inputs=(
  configs/equal_supervision_hierarchical_learned_prototypes.yaml
  configs/generic_semantic_alignment_openai_clip_override.yaml
  configs/generic_semantic_prompts_openai_clip_v1.yaml
  scripts/build_generic_text_anchors.py
  scripts/freeze_foundation_experiment_config.py
  tbsv6/models/text_anchors.py
  tbsv6/models/semproto.py
  tbsv6/models/factory.py
  "$GENERIC_ROOT/generic_semantic_frozen.yaml"
  "$GENERIC_ROOT/artifacts/openai_clip_vit_b32_text_anchors_384.json"
)
for seed in 260830 260831 260832; do
  generic_inputs+=(
    "$GENERIC_ROOT/seed_$seed/resolved_config.yaml"
    "$GENERIC_ROOT/seed_$seed/checkpoint/best.pt"
    "$GENERIC_ROOT/seed_$seed/val_dec_predictions.jsonl"
    "$GENERIC_ROOT/seed_$seed/validation_raw_metrics.json"
  )
done
sha256sum "${generic_inputs[@]}" > "$GENERIC_ROOT/frozen_validation_sha256.txt"

for seed in 260830 260831 260832; do
  run_root="$GENERIC_ROOT/seed_$seed"
  python scripts/export_dec_predictions.py \
    --config "$run_root/resolved_config.yaml" \
    --checkpoint "$run_root/checkpoint/best.pt" \
    --split test \
    --tta 1 \
    --output "$run_root/test_dec_predictions.jsonl"
  python scripts/evaluate_positive_mil.py \
    --predictions "$run_root/test_dec_predictions.jsonl" \
    --output "$run_root/test_raw_metrics.json" \
    --split-name historical_test \
    --seed "$seed"
done
sha256sum -c "$GENERIC_ROOT/frozen_validation_sha256.txt"
python scripts/summarize_generic_semantic_alignment.py \
  --results-root "$GENERIC_ROOT" \
  --output-dir "$GENERIC_ROOT/summary"

test -s "$SOURCE_ROOT/summary/source_heldout_summary.json"
test -s "$UNICAS_ROOT/summary/summary.json"
test -s "$GENERIC_ROOT/summary/generic_semantic_summary.json"
