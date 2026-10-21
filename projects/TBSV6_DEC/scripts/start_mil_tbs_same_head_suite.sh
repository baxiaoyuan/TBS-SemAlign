#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${MIL_TBS_PROJECT_ROOT:-/hy-tmp/TBS/TBSV6_DEC}"
OUTPUT_ROOT="${MIL_TBS_OUTPUT_ROOT:-results/mil_tbs_same_head_20260911}"
MAX_PARALLEL="${MIL_TBS_MAX_PARALLEL:-2}"
SEED="260830"
LANES=(mean_mil abmil clam_style dsmil_style conv_mil)

if [[ "$MAX_PARALLEL" -ne 2 ]]; then
  echo "The registered launcher requires MAX_PARALLEL=2 (five logical lanes, two concurrent jobs)."
  exit 1
fi

cd "$PROJECT_ROOT"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export TORCHINDUCTOR_CACHE_DIR="$PROJECT_ROOT/.cache/torchinductor_mil_tbs"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
python scripts/run_mil_tbs_same_head.py --stage plan --output-root "$OUTPUT_ROOT"
mkdir -p "$OUTPUT_ROOT/logs"

run_pair() {
  local stage="$1"
  shift
  local pids=()
  local lane
  for lane in "$@"; do
    python -u scripts/run_mil_tbs_same_head.py \
      --stage "$stage" --lane "$lane" --output-root "$OUTPUT_ROOT" \
      >"$OUTPUT_ROOT/logs/${stage}_${lane}.log" 2>&1 &
    pids+=("$!")
  done
  local status=0
  local pid
  for pid in "${pids[@]}"; do
    wait "$pid" || status=1
  done
  return "$status"
}

# Two one-seed jobs are the registered concurrent-memory pilot.  Failed attempts
# remain on disk and the suite stops before launching the remaining lanes.
pilot_pids=()
for lane in mean_mil abmil; do
  python -u scripts/run_mil_tbs_same_head.py \
    --stage train-val --lane "$lane" --only-seed "$SEED" --output-root "$OUTPUT_ROOT" \
    >"$OUTPUT_ROOT/logs/pilot_${lane}_${SEED}.log" 2>&1 &
  pilot_pids+=("$!")
done
pilot_status=0
for pid in "${pilot_pids[@]}"; do
  wait "$pid" || pilot_status=1
done
if [[ "$pilot_status" -ne 0 ]]; then
  echo "Two-run memory pilot failed; remaining training is blocked."
  exit 1
fi

run_pair train-val mean_mil abmil
run_pair train-val clam_style dsmil_style
run_pair train-val conv_mil

python scripts/run_mil_tbs_same_head.py --stage freeze --output-root "$OUTPUT_ROOT"

run_pair test mean_mil abmil
run_pair test clam_style dsmil_style
run_pair test conv_mil

python scripts/run_mil_tbs_same_head.py --stage finalize --output-root "$OUTPUT_ROOT"
