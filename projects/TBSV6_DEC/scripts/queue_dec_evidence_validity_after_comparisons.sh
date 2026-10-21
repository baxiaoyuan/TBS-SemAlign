#!/usr/bin/env bash
set -euo pipefail

# This script is staged only. Do not launch it while the formal equal-supervision
# and comparison post-processing queues are still active.
PROJECT_ROOT="/hy-tmp/TBS/TBSV6_DEC"
WAIT_SESSION="comparison_postprocess_20260908"
FORMAL_COMPLETE="$PROJECT_ROOT/results/equal_supervision_historical_20260908/historical_test_complete.json"
OUTPUT_ROOT="$PROJECT_ROOT/results/dec_evidence_validity_20260908"
MANIFEST="$PROJECT_ROOT/configs/dec_evidence_validity_suite.yaml"
THRESHOLD_REGISTRY="$OUTPUT_ROOT/threshold_registry.json"
INITIAL_CHECKPOINT="/hy-tmp/TBS/TBSV6/results/main/semproto/best.pt"

cd "$PROJECT_ROOT"

while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
  sleep 30
done

if [[ ! -s "$FORMAL_COMPLETE" ]]; then
  echo "Formal equal-supervision historical test is incomplete; DEC comparison is blocked."
  exit 1
fi

if [[ -e "$OUTPUT_ROOT" ]]; then
  echo "Fresh DEC comparison root already exists; refusing reuse: $OUTPUT_ROOT"
  exit 1
fi

if [[ ! -s "$INITIAL_CHECKPOINT" ]]; then
  echo "Registered common warm-start checkpoint is missing: $INITIAL_CHECKPOINT"
  exit 1
fi
initial_checkpoint_sha256="$(sha256sum "$INITIAL_CHECKPOINT" | awk '{print $1}')"

if [[ -n "${CUBLAS_WORKSPACE_CONFIG:-}" ]] \
  && [[ "$CUBLAS_WORKSPACE_CONFIG" != ":4096:8" ]]; then
  echo "Conflicting CUBLAS_WORKSPACE_CONFIG; DEC comparison is blocked."
  exit 1
fi
export CUBLAS_WORKSPACE_CONFIG=":4096:8"

python -m pytest -q \
  tests/test_dec_evidence_validity_summary.py \
  tests/test_dec.py \
  tests/test_positive_mil_grouping.py

mkdir -p "$OUTPUT_ROOT"
critical_inputs=(
  "$MANIFEST" \
  "$INITIAL_CHECKPOINT" \
  configs/train.yaml \
  configs/dec_finetune_override.yaml \
  configs/dec_group_balanced_override.yaml \
  configs/dec_evidence_validity_common_override.yaml \
  configs/dec_ablation_no_dec_override.yaml \
  configs/dec_ablation_support_only_override.yaml \
  configs/dec_ablation_no_sufficiency_override.yaml \
  configs/dec_ablation_no_contradiction_override.yaml \
  scripts/run_dec_experiment.py \
  scripts/export_dec_predictions.py \
  scripts/summarize_dec_evidence_validity.py \
  tbsv6/config.py \
  tbsv6/constants.py \
  tbsv6/data/datasets.py \
  tbsv6/dec.py \
  tbsv6/evaluation/grouped.py \
  tbsv6/evaluation/metrics.py \
  tbsv6/evaluation/run.py \
  tbsv6/io.py \
  tbsv6/models/factory.py \
  tbsv6/models/semproto.py \
  tbsv6/training/engine.py \
  tbsv6/training/losses.py \
  tbsv6/training/runtime.py
)
sha256sum "${critical_inputs[@]}" > "$OUTPUT_ROOT/training_input_sha256.txt"

common_overrides=(
  configs/dec_finetune_override.yaml
  configs/dec_group_balanced_override.yaml
  configs/dec_evidence_validity_common_override.yaml
)
variants=(
  without_dec
  support_only
  without_sufficiency
  without_contradiction
  full_dec
)
seeds=(260830 260831 260832)

for variant in "${variants[@]}"; do
  variant_override=""
  case "$variant" in
    without_dec)
      variant_override="configs/dec_ablation_no_dec_override.yaml"
      ;;
    support_only)
      variant_override="configs/dec_ablation_support_only_override.yaml"
      ;;
    without_sufficiency)
      variant_override="configs/dec_ablation_no_sufficiency_override.yaml"
      ;;
    without_contradiction)
      variant_override="configs/dec_ablation_no_contradiction_override.yaml"
      ;;
    full_dec)
      variant_override=""
      ;;
    *)
      echo "Unregistered variant: $variant"
      exit 1
      ;;
  esac

  for seed in "${seeds[@]}"; do
    run_root="$OUTPUT_ROOT/runs/$variant/seed_$seed"
    overrides=("${common_overrides[@]}")
    if [[ -n "$variant_override" ]]; then
      overrides+=("$variant_override")
    fi
    python -u scripts/run_dec_experiment.py \
      --base-config configs/train.yaml \
      --override "${overrides[@]}" \
      --output "$run_root" \
      --seed "$seed" \
      --validation-only

    test -s "$run_root/resolved_config.yaml"
    test -s "$run_root/checkpoint/SUCCESS.json"
    test -s "$run_root/checkpoint/best.pt"
    test -s "$run_root/val_dec_predictions.jsonl"
    test -s "$run_root/validation_metrics.json"
    test ! -e "$run_root/checkpoint/last.pt"
    test ! -e "$run_root/test_dec_predictions.jsonl"
    test ! -e "$run_root/metrics.json"
  done
done

observed_initial_checkpoint_sha256="$(sha256sum "$INITIAL_CHECKPOINT" | awk '{print $1}')"
if [[ "$observed_initial_checkpoint_sha256" != "$initial_checkpoint_sha256" ]]; then
  echo "Common warm-start checkpoint changed during training; threshold freeze is blocked."
  exit 1
fi
sha256sum -c "$OUTPUT_ROOT/training_input_sha256.txt"

# This stage validates all controlled configs/checkpoints/validation predictions,
# verifies exact common groups, and freezes Full-DEC validation thresholds. It
# never reads test predictions.
python scripts/summarize_dec_evidence_validity.py \
  --stage freeze-thresholds \
  --manifest "$MANIFEST" \
  --threshold-registry "$THRESHOLD_REGISTRY"

test -s "$THRESHOLD_REGISTRY"

# Historical test export is permitted only after all 15 validation runs and the
# validation threshold registry have been frozen.
for variant in "${variants[@]}"; do
  for seed in "${seeds[@]}"; do
    run_root="$OUTPUT_ROOT/runs/$variant/seed_$seed"
    python -u scripts/export_dec_predictions.py \
      --config "$run_root/resolved_config.yaml" \
      --checkpoint "$run_root/checkpoint/best.pt" \
      --split test \
      --tta 1 \
      --output "$run_root/test_dec_predictions.jsonl"
    test -s "$run_root/test_dec_predictions.jsonl"
  done
done

sha256sum -c "$OUTPUT_ROOT/training_input_sha256.txt"

python scripts/summarize_dec_evidence_validity.py \
  --stage summarize \
  --manifest "$MANIFEST" \
  --threshold-registry "$THRESHOLD_REGISTRY" \
  --output-dir "$OUTPUT_ROOT/summary"

test -s "$OUTPUT_ROOT/summary/dec_evidence_validity_summary.json"
test -s "$OUTPUT_ROOT/summary/dec_evidence_validity_summary.csv"
test -s "$OUTPUT_ROOT/summary/dec_evidence_validity_summary.md"
test -s "$OUTPUT_ROOT/summary/dec_evidence_validity_group_results.jsonl"
