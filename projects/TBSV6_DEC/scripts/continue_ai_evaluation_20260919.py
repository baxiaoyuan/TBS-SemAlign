#!/usr/bin/env python3
"""Technical availability-based fallback; never select models by their ratings."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path('/hy-tmp/TBS/TBSV6_DEC')
OUT=ROOT/'results/ai_report_audit_20260918'
CACHE=ROOT/'artifacts/ai_review_models_20260918'
os.environ.update(HF_ENDPOINT='https://hf-mirror.com',HF_HUB_DISABLE_XET='1',
                  HF_HUB_DOWNLOAD_TIMEOUT='45',HF_HUB_ETAG_TIMEOUT='20',TOKENIZERS_PARALLELISM='false')
lock=(OUT/'continuation_20260919.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
stamp=time.strftime('%Y%m%d_%H%M%S')
status={'started':time.time(),'selection_reason':'transport availability and official 2026 medical publication, not favorable output',
        'models':['yuxianglai117/Med-R1','MBZUAI/MedMO-4B'],'paused':['MBZUAI/MedMO-4B-Next'],'runs':[],'all_completed':False}
def save():
    tmp=OUT/'continuation_status.tmp'
    tmp.write_text(json.dumps(status,indent=2));tmp.replace(OUT/'continuation_status_20260919.json')
def progress(model,stage):
    if stage=='download':
        base=CACHE/('models--'+model.replace('/','--'))
        # State/config changes mean saved progress; logging retries alone does not.
        paths=list(base.glob('blobs/*.range-state.json'))+list(base.glob('snapshots/**/*.json'))+list(base.glob('blobs/*'))
        paths=[p for p in paths if not p.name.endswith(('.range-part','.incomplete','.tmp','.lock'))]
    else:
        slug='Med-R1-Micro' if model=='yuxianglai117/Med-R1' else model.split('/')[-1]
        paths=[OUT/slug/'predictions.jsonl',OUT/slug/'runtime.json']
    return max((p.stat().st_mtime for p in paths if p.exists()),default=0)
def run(model,stage,script,extra,attempt):
    logfile=OUT/f'{model.split("/")[-1]}.{stage}.{stamp}.attempt{attempt}.log'
    state={'model':model,'stage':stage,'attempt':attempt,'log':str(logfile),'started':time.time()}
    status['current']=state;save()
    with logfile.open('a') as log:
        p=subprocess.Popen([sys.executable,str(ROOT/'scripts'/script),'--model',model]+extra,
            stdout=log,stderr=subprocess.STDOUT,env=os.environ,start_new_session=True)
        state['pid']=p.pid;save();begun=time.monotonic();last=time.monotonic();seen=progress(model,stage)
        while p.poll() is None:
            time.sleep(15)
            now=progress(model,stage)
            if now>seen:seen=now;last=time.monotonic()
            stagnant=time.monotonic()-last
            if stagnant>600 or time.monotonic()-begun>12*3600:
                state['stop_reason']='No saved progress for 10 minutes' if stagnant>600 else '12-hour stage budget'
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                break
        state['return_code']=p.returncode;state['finished']=time.time()
        status['runs'].append(dict(state));save()
        return p.returncode
for model in status['models']:
    ok=False
    for attempt in [1,2,3]:
        if run(model,'download','resume_public_weights_20260918.py',[],attempt)==0:ok=True;break
    if not ok:continue
    if run(model,'pilot_4_reports','run_ai_report_audit_20260918.py',['--limit','4','--local-only'],1)!=0:continue
    run(model,'full_200_reports','run_ai_report_audit_20260918.py',['--limit','200','--local-only'],1)
status['all_completed']=sum(r['stage']=='full_200_reports' and r['return_code']==0 for r in status['runs'])==2
status['current']=None;status['finished']=time.time();save()
