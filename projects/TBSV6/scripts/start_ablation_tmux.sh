#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/hy-tmp/TBS/TBSV6}"
SESSION_NAME="${SESSION_NAME:-tbsv6_ablation}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results/ablations/tbsv6_explainability}"
SEEDS="${SEEDS:-260826}"

source /usr/local/miniconda3/etc/profile.d/conda.sh
conda activate tbsv6
PYTHON_BIN="$(which python)"

cd "$PROJECT_ROOT"
mkdir -p logs "$OUTPUT_ROOT"

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  echo "tmux session already exists: $SESSION_NAME"
  exit 1
fi

tmux new-session -d -s "$SESSION_NAME" \
  "bash -lc 'cd \"$PROJECT_ROOT\" && \
   export PYTHONUNBUFFERED=1 HF_ENDPOINT=https://hf-mirror.com && \
   \"$PYTHON_BIN\" -u scripts/run_ablations.py \
     --base-config configs/train.yaml \
     --registry configs/ablations.yaml \
     --output \"$OUTPUT_ROOT\" \
     --groups four_layer semantic_mechanism \
     --seeds $SEEDS \
     --resume \
     > logs/tbsv6_ablation_console.log 2>&1 && \
   \"$PYTHON_BIN\" -u scripts/run_ablations.py \
     --base-config configs/train.yaml \
     --registry configs/ablations.yaml \
     --output \"$OUTPUT_ROOT\" \
     --groups localization segmentation \
     --seeds $SEEDS \
     --resume \
     >> logs/tbsv6_ablation_console.log 2>&1'"

echo "started: $SESSION_NAME"
echo "log: $PROJECT_ROOT/logs/tbsv6_ablation_console.log"
echo "results: $PROJECT_ROOT/$OUTPUT_ROOT"
