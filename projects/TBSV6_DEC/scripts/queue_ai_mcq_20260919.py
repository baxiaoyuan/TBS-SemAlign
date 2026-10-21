#!/usr/bin/env python3
"""Run both technical pilots before any full-cohort MCQ audit."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path('/hy-tmp/TBS/TBSV6_DEC')
OUT = ROOT/'results/ai_report_audit_20260919_mcq_v5'
OUT.mkdir(parents=True, exist_ok=True)
lock = (OUT/'queue.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
status = {'started': time.time(), 'runs': [], 'current': None, 'all_completed': False}
stamp = time.strftime('%Y%m%d_%H%M%S')


def save():
    temp = OUT/'queue_status.tmp'
    temp.write_text(json.dumps(status, indent=2))
    temp.replace(OUT/'queue_status.json')


def run(model, limit):
    slug = 'Med-R1-Micro' if model.endswith('Med-R1') else 'MedMO-4B'
    state = {'model': model, 'limit': limit, 'started': time.time(),
             'log': str(OUT/f'{slug}.{limit}.{stamp}.log')}
    status['current'] = state
    save()
    with open(state['log'], 'a') as log:
        proc = subprocess.Popen([sys.executable, str(ROOT/'scripts/run_ai_report_audit_mcq_20260919.py'),
                                 '--model', model, '--limit', str(limit)],
                                env=os.environ, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        state['pid'] = proc.pid
        save()
        began = last = time.monotonic()
        seen = 0
        progress = OUT/slug/'question_predictions.jsonl'
        while proc.poll() is None:
            time.sleep(10)
            now = progress.stat().st_mtime if progress.exists() else 0
            if now > seen:
                last = time.monotonic()
                seen = now
            if time.monotonic()-last > 600 or time.monotonic()-began > 24*3600:
                state['stop_reason'] = 'No persisted predictions for 10 minutes or 24-hour stage budget'
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                break
        state.update(return_code=proc.returncode, finished=time.time())
        status['runs'].append(dict(state))
        save()
        return proc.returncode == 0


# Let the existing Med-R1 full run finish; import its saved answers without rerunning.
status['waiting_for_previous_queue'] = True
save()
predecessor = (ROOT/'results/ai_report_audit_20260919_mcq_v4/queue.lock').open('a')
fcntl.flock(predecessor, fcntl.LOCK_EX)
status['waiting_for_previous_queue'] = False
save()
passed = []
for model in ['MBZUAI/MedMO-4B', 'yuxianglai117/Med-R1']:
    if run(model, 4):
        passed.append(model)
for model in passed:
    run(model, 200)
status.update(current=None, finished=time.time(), all_completed=sum(
    r['limit'] == 200 and r['return_code'] == 0 for r in status['runs']) == 2)
save()
