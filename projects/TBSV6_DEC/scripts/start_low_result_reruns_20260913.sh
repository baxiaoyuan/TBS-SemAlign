#!/usr/bin/env bash
set -euo pipefail

cd /hy-tmp/TBS/TBSV6_DEC
export PYTHONPATH=/hy-tmp/TBS/TBSV6_DEC
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

PYTHON=/usr/local/miniconda3/envs/tbsv6/bin/python
SOURCE_CONFIG=configs/source_heldout_fixed_roi_unweighted.yaml
SOURCE_CACHE=results/mil_comparison_20260908/feature_cache_v2_timm1029_20260910
SOURCE_ROOT=results/source_heldout_fixed_roi_unweighted_20260913
UNICAS_CONFIG=configs/mil_comparison_unicas_multi_aggregator.yaml
UNICAS_CACHE=results/mil_unicas_20260908/feature_cache_778e8da742d8b277
UNICAS_ROOT=results/mil_unicas_multi_aggregator_20260913

if [[ -e "$SOURCE_ROOT" || -e "$UNICAS_ROOT" ]]; then
  echo "A registered fresh output root already exists; refusing to mix attempts." >&2
  exit 1
fi

mkdir -p "$SOURCE_ROOT" "$UNICAS_ROOT"
sha256sum "$SOURCE_CONFIG" "$UNICAS_CONFIG" "$0" > "$SOURCE_ROOT/launch_sha256.txt"
cp "$SOURCE_ROOT/launch_sha256.txt" "$UNICAS_ROOT/launch_sha256.txt"

run_source_rerun() {
"$PYTHON" scripts/prepare_source_heldout.py \
  --config "$SOURCE_CONFIG" \
  --cache-dir "$SOURCE_CACHE" \
  --cache-splits train val test \
  --output-root "$SOURCE_ROOT" \
  --stage inventory > "$SOURCE_ROOT/inventory.log" 2>&1
"$PYTHON" scripts/prepare_source_heldout.py \
  --config "$SOURCE_CONFIG" \
  --cache-dir "$SOURCE_CACHE" \
  --cache-splits train val test \
  --output-root "$SOURCE_ROOT" \
  --stage plan > "$SOURCE_ROOT/plan.log" 2>&1
"$PYTHON" scripts/prepare_source_heldout.py \
  --config "$SOURCE_CONFIG" \
  --cache-dir "$SOURCE_CACHE" \
  --cache-splits train val test \
  --output-root "$SOURCE_ROOT" \
  --stage materialize > "$SOURCE_ROOT/materialize.log" 2>&1
"$PYTHON" scripts/check_source_heldout_ready.py \
  --protocol-root "$SOURCE_ROOT" \
  --config "$SOURCE_CONFIG" \
  --stage train-val > "$SOURCE_ROOT/preflight_train_val.log" 2>&1

"$PYTHON" scripts/run_source_heldout_suite.py \
  --protocol-root "$SOURCE_ROOT" \
  --config "$SOURCE_CONFIG" \
  --stage train-val \
  --output-plan "$SOURCE_ROOT/train_val_commands.json" \
  --execute > "$SOURCE_ROOT/train_val_suite.log" 2>&1
"$PYTHON" scripts/check_source_heldout_ready.py \
  --protocol-root "$SOURCE_ROOT" \
  --config "$SOURCE_CONFIG" \
  --stage freeze > "$SOURCE_ROOT/freeze.log" 2>&1
"$PYTHON" scripts/run_source_heldout_suite.py \
  --protocol-root "$SOURCE_ROOT" \
  --config "$SOURCE_CONFIG" \
  --stage evaluate \
  --output-plan "$SOURCE_ROOT/evaluate_commands.json" \
  --execute > "$SOURCE_ROOT/evaluate_suite.log" 2>&1
"$PYTHON" scripts/summarize_source_heldout.py \
  --protocol-root "$SOURCE_ROOT" \
  --output-dir "$SOURCE_ROOT/summary" > "$SOURCE_ROOT/summarize.log" 2>&1
touch "$SOURCE_ROOT/RERUN_COMPLETE"
}

run_unicas_rerun() {
for model in mean_mil abmil clam conv_mil transformer_mil; do
  for seed in 260830 260831 260832; do
    output="$UNICAS_ROOT/${model}_seed${seed}"
    mkdir -p "$output"
    "$PYTHON" scripts/run_mil_baseline.py \
      --base-config configs/train.yaml \
      --comparison-config "$UNICAS_CONFIG" \
      --cache-dir "$UNICAS_CACHE" \
      --model "$model" \
      --seed "$seed" \
      --output "$output" > "$output/run.log" 2>&1
  done
done
"$PYTHON" scripts/summarize_mil_comparison.py \
  --results-root "$UNICAS_ROOT" \
  --output-dir "$UNICAS_ROOT/summary" > "$UNICAS_ROOT/summarize.log" 2>&1
touch "$UNICAS_ROOT/RERUN_COMPLETE"
}

run_source_rerun &
SOURCE_PID=$!
run_unicas_rerun &
UNICAS_PID=$!
wait "$SOURCE_PID"
wait "$UNICAS_PID"
