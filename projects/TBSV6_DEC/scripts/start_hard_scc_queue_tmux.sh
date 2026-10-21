#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/hy-tmp/TBS/TBSV6_DEC}"
SESSION_NAME="${SESSION_NAME:-tbsv6_hard_scc_queue}"
RESULTS_ROOT="${RESULTS_ROOT:-results/dec}"
SEEDS="${SEEDS:-260833 260834 260835}"
PYTHON_BIN="${PYTHON_BIN:-/usr/local/miniconda3/envs/tbsv6/bin/python}"

cd "$PROJECT_ROOT"
mkdir -p "$RESULTS_ROOT" logs

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  echo "tmux session already exists: $SESSION_NAME"
  exit 1
fi

tmux new-session -d -s "$SESSION_NAME" \
  "bash -lc 'cd \"$PROJECT_ROOT\" && \
   export PYTHONPATH=\"$PROJECT_ROOT\" PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 && \
   for seed in $SEEDS; do \
     output=\"$RESULTS_ROOT/hard_scc_seed\${seed}\"; \
     if [[ -f \"\${output}/metrics.json\" ]]; then \
       echo \"skip completed \${output}\"; \
       continue; \
     fi; \
     mkdir -p \"\${output}\"; \
     echo \"start seed=\${seed} utc=\$(date -u +%FT%TZ)\" | tee \"\${output}/queue_status.log\"; \
     \"$PYTHON_BIN\" -u scripts/run_dec_experiment.py \
       --base-config configs/train.yaml \
       --override configs/dec_finetune_override.yaml configs/dec_hard_scc_override.yaml \
       --output \"\${output}\" \
       --seed \"\${seed}\" \
       > \"\${output}/run.log\" 2>&1; \
     status=\$?; \
     echo \"finish seed=\${seed} status=\${status} utc=\$(date -u +%FT%TZ)\" | tee -a \"\${output}/queue_status.log\"; \
     if [[ \${status} -ne 0 ]]; then exit \${status}; fi; \
   done'"

echo "started: $SESSION_NAME"
echo "results: $PROJECT_ROOT/$RESULTS_ROOT/hard_scc_seed<seed>"
