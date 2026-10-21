#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/hy-tmp/TBS/TBSV6_DEC}"
SESSION_NAME="${SESSION_NAME:-tbsv6_ordinal_scc}"
OUTPUT="${OUTPUT:-results/dec/ordinal_scc_seed260838}"
SEED="${SEED:-260838}"
PYTHON_BIN="${PYTHON_BIN:-/usr/local/miniconda3/envs/tbsv6/bin/python}"

cd "$PROJECT_ROOT"
mkdir -p "$OUTPUT"

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  echo "tmux session already exists: $SESSION_NAME"
  exit 1
fi

tmux new-session -d -s "$SESSION_NAME" \
  "bash -lc 'cd \"$PROJECT_ROOT\" && \
   export PYTHONPATH=\"$PROJECT_ROOT\" PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 && \
   \"$PYTHON_BIN\" -u scripts/run_dec_experiment.py \
     --base-config configs/train.yaml \
     --override configs/dec_finetune_override.yaml configs/dec_ordinal_scc_override.yaml \
     --output \"$OUTPUT\" --seed \"$SEED\" \
     > \"$OUTPUT/run.log\" 2>&1'"

echo "started: $SESSION_NAME"
echo "output: $PROJECT_ROOT/$OUTPUT"
