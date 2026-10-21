#!/usr/bin/env python3
"""Read-only aggregate status; never prints report IDs, prompts or model answers."""
from collections import Counter
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

parser = argparse.ArgumentParser()
parser.add_argument('--version', choices=['v4', 'v5'], default='v5')
args = parser.parse_args()
ROOT = Path('/hy-tmp/TBS/TBSV6_DEC/results')/('ai_report_audit_20260919_mcq_'+args.version)
state_path = ROOT/'queue_status.json'
queue = json.loads(state_path.read_text()) if state_path.exists() else {}
current = queue.get('current')
result = {'server_time': time.strftime('%Y-%m-%d %H:%M:%S'),
          'version': args.version, 'waiting_for_previous_queue': queue.get('waiting_for_previous_queue', False),
          'queue_completed': queue.get('all_completed', False),
          'current_stage': {k: current.get(k) for k in ['model', 'limit', 'pid', 'started']} if current else None,
          'runs': [{k: r.get(k) for k in ['model', 'limit', 'return_code', 'started', 'finished', 'stop_reason']}
                   for r in queue.get('runs', [])], 'models': {}}
if current:
    try:
        os.kill(current['pid'], 0)
        result['current_process_alive'] = True
    except (ProcessLookupError, KeyError):
        result['current_process_alive'] = False
for name in ['Med-R1-Micro', 'MedMO-4B']:
    dest = ROOT/name
    path = dest/'question_predictions.jsonl'
    records = []
    incomplete_lines = 0
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                incomplete_lines += 1
    grouped = {}
    for r in records:
        grouped.setdefault(r['blind_id'], {})[r['question_key']] = r['status']
    entry = {'questions_saved': len(records), 'questions_planned': 13200,
             'status_counts': dict(Counter(r['status'] for r in records)),
             'reports_started': len(grouped),
             'reports_all_66_saved': sum(len(v) == 66 for v in grouped.values()),
             'reports_all_66_valid': sum(len(v) == 66 and all(s == 'ok' for s in v.values()) for v in grouped.values()),
             'imported_without_regeneration': sum(r.get('reused_without_regeneration', False) for r in records),
             'incomplete_lines_during_read': incomplete_lines,
             'last_saved_seconds_ago': round(time.time()-path.stat().st_mtime) if path.exists() else None}
    for filename in ['pilot_finished.json', 'run_finished.json']:
        p = dest/filename
        if p.exists():
            data = json.loads(p.read_text())
            entry[filename] = {k: data.get(k) for k in ['limit', 'all_outputs_valid', 'full_cohort', 'finished_unix']}
    result['models'][name] = entry
try:
    result['gpu'] = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
                                  '--format=csv,noheader'], capture_output=True, text=True, timeout=10).stdout.strip()
except (OSError, subprocess.TimeoutExpired):
    result['gpu'] = 'unavailable'
print(json.dumps(result, indent=2))
