#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/hy-tmp/TBS/TBSV6_DEC}"
SESSION_NAME="${SESSION_NAME:-tbsv6_dec_tta4_queue}"
WAIT_FOR_SESSION="${WAIT_FOR_SESSION:-tbsv6_hard_scc_queue}"
SOURCE_ROOT="${SOURCE_ROOT:-results/dec}"
TTA_ROOT="${TTA_ROOT:-results/dec_tta4}"
RUN_NAMES="${RUN_NAMES:-group_balanced_seed260830 group_balanced_seed260831 group_balanced_seed260832}"
PYTHON_BIN="${PYTHON_BIN:-/usr/local/miniconda3/envs/tbsv6/bin/python}"

cd "$PROJECT_ROOT"
mkdir -p "$TTA_ROOT" logs

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  echo "tmux session already exists: $SESSION_NAME"
  exit 1
fi

tmux new-session -d -s "$SESSION_NAME" \
  "bash -lc 'cd \"$PROJECT_ROOT\" && \
   export PYTHONPATH=\"$PROJECT_ROOT\" PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 && \
   while tmux has-session -t \"$WAIT_FOR_SESSION\" 2>/dev/null; do sleep 30; done; \
   for run_name in $RUN_NAMES; do \
     source_dir=\"$SOURCE_ROOT/\${run_name}\"; \
     output=\"$TTA_ROOT/\${run_name}\"; \
     mkdir -p \"\${output}\"; \
     if [[ -f \"\${output}/metrics.json\" ]]; then continue; fi; \
     echo \"start TTA4 \${run_name} utc=\$(date -u +%FT%TZ)\" | tee \"\${output}/queue_status.log\"; \
     \"$PYTHON_BIN\" -u scripts/export_dec_predictions.py \
       --config \"\${source_dir}/resolved_config.yaml\" \
       --checkpoint \"\${source_dir}/checkpoint/best.pt\" \
       --split val --tta 4 --output \"\${output}/val_dec_predictions.jsonl\" \
       > \"\${output}/val_export.log\" 2>&1; \
     \"$PYTHON_BIN\" -u scripts/export_dec_predictions.py \
       --config \"\${source_dir}/resolved_config.yaml\" \
       --checkpoint \"\${source_dir}/checkpoint/best.pt\" \
       --split test --tta 4 --output \"\${output}/test_dec_predictions.jsonl\" \
       > \"\${output}/test_export.log\" 2>&1; \
     seed=\${run_name##*seed}; \
     \"$PYTHON_BIN\" -u scripts/evaluate_dec.py \
       --validation \"\${output}/val_dec_predictions.jsonl\" \
       --test \"\${output}/test_dec_predictions.jsonl\" \
       --output \"\${output}/metrics.json\" \
       --bootstrap-repetitions 2000 --seed \"\${seed}\" \
       > \"\${output}/evaluation.log\" 2>&1; \
     echo \"finish TTA4 \${run_name} utc=\$(date -u +%FT%TZ)\" | tee -a \"\${output}/queue_status.log\"; \
   done; \
   validations=(); tests=(); \
   for run_name in $RUN_NAMES; do \
     validations+=(\"$TTA_ROOT/\${run_name}/val_dec_predictions.jsonl\"); \
     tests+=(\"$TTA_ROOT/\${run_name}/test_dec_predictions.jsonl\"); \
   done; \
   \"$PYTHON_BIN\" -u scripts/evaluate_dec_ensemble.py \
     --validation \"\${validations[@]}\" --test \"\${tests[@]}\" \
     --output \"$TTA_ROOT/ensemble3_fixed\" --fixed-all-members \
     --bootstrap-repetitions 2000 --seed 260836 \
     > \"$TTA_ROOT/ensemble3_fixed.log\" 2>&1; \
   \"$PYTHON_BIN\" -u scripts/evaluate_dec_ensemble.py \
     --validation \"\${validations[@]}\" --test \"\${tests[@]}\" \
     --output \"$TTA_ROOT/ensemble3_validation_selected\" \
     --bootstrap-repetitions 2000 --seed 260836 \
     > \"$TTA_ROOT/ensemble3_validation_selected.log\" 2>&1'"

echo "started: $SESSION_NAME"
echo "waiting for: $WAIT_FOR_SESSION"
echo "results: $PROJECT_ROOT/$TTA_ROOT"
