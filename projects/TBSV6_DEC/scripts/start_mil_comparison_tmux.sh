#!/usr/bin/env bash
set -euo pipefail

cd /hy-tmp/TBS/TBSV6_DEC
export PYTHONPATH=/hy-tmp/TBS/TBSV6_DEC
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

PYTHON=/usr/local/miniconda3/envs/tbsv6/bin/python
CACHE_DIR=results/mil_comparison/feature_cache
RESULTS_ROOT=results/mil_comparison_20260908

mkdir -p "$CACHE_DIR" "$RESULTS_ROOT"
"$PYTHON" scripts/cache_mil_features.py \
  --base-config configs/train.yaml \
  --comparison-config configs/mil_comparison.yaml \
  --output-dir "$CACHE_DIR" \
  --splits train val test \
  > "$RESULTS_ROOT/feature_cache.log" 2>&1

"$PYTHON" scripts/audit_mil_feature_cache.py \
  --base-config configs/train.yaml \
  --comparison-config configs/mil_comparison.yaml \
  --cache-dir "$CACHE_DIR" \
  --output "$RESULTS_ROOT/cache_identity_audit.json" \
  > "$RESULTS_ROOT/cache_identity_audit.log" 2>&1

sha256sum \
  configs/mil_comparison.yaml \
  scripts/audit_mil_feature_cache.py \
  scripts/cache_mil_features.py \
  scripts/run_mil_baseline.py \
  scripts/summarize_mil_comparison.py \
  tbsv6/models/mil_baselines.py \
  > "$RESULTS_ROOT/protocol_sha256.txt"

for model in mean_mil max_mil clam conv_mil abmil transformer_mil frozen_mlp; do
  for seed in 260830 260831 260832; do
    output="$RESULTS_ROOT/${model}_seed${seed}"
    if [[ -f "$output/metrics.json" ]]; then
      continue
    fi
    mkdir -p "$output"
    "$PYTHON" scripts/run_mil_baseline.py \
      --base-config configs/train.yaml \
      --comparison-config configs/mil_comparison.yaml \
      --cache-dir "$CACHE_DIR" \
      --model "$model" \
      --seed "$seed" \
      --output "$output" \
      > "$output/run.log" 2>&1
  done
done

"$PYTHON" scripts/summarize_mil_comparison.py \
  --results-root "$RESULTS_ROOT" \
  --output-dir "$RESULTS_ROOT/summary_20260908" \
  > "$RESULTS_ROOT/summary_20260908.log" 2>&1
