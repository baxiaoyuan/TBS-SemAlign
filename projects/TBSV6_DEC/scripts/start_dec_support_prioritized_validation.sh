#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8

output_root="results/dec_support_prioritized_validation_20260915"
if [[ -e "$output_root" ]]; then
  echo "Fresh output root required: $output_root" >&2
  exit 2
fi
mkdir -p "$output_root"

run_seed() {
  local seed="$1"
  local run="$output_root/seed_${seed}"
  python -u scripts/run_dec_experiment.py \
    --base-config configs/train.yaml \
    --override configs/dec_finetune_override.yaml \
      configs/dec_support_prioritized_balanced_override.yaml \
    --output "$run" \
    --seed "$seed" \
    --validation-only >"$output_root/seed_${seed}.log" 2>&1
}

run_seed 260830 &
first_pid=$!
run_seed 260831 &
second_pid=$!
wait "$first_pid"
wait "$second_pid"
run_seed 260832

python scripts/summarize_dec_reweighting_validation.py \
  --candidate-root "$output_root" \
  --output "$output_root/validation_summary.json" \
  >"$output_root/validation_summary.log" 2>&1

printf 'validation_only_complete\n' >"$output_root/STATUS"

