#!/usr/bin/env python3
"""Resume public downloads -> four-report technical pilot -> frozen full cohort."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/hy-tmp/TBS/TBSV6_DEC')
OUT=ROOT/'results/ai_report_audit_20260918'
os.environ.update(HF_ENDPOINT='https://hf-mirror.com',HF_HUB_DISABLE_XET='1',
                  HF_HUB_DOWNLOAD_TIMEOUT='60',HF_HUB_ETAG_TIMEOUT='30',TOKENIZERS_PARALLELISM='false')
lock=(OUT/'recovery.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
stamp=time.strftime('%Y%m%d_%H%M%S')
status={'started':time.time(),'runs':[],'all_completed':False}
def save():
    (OUT/f'recovery_status_{stamp}.json').write_text(json.dumps(status,indent=2))
    (OUT/'recovery_status.json').write_text(json.dumps(status,indent=2))
for model in ['MBZUAI/MedMO-4B','MBZUAI/MedMO-4B-Next']:
    slug=model.split('/')[-1]
    for stage,script,extra in [
        ('download','resume_public_weights_20260918.py',[]),
        ('pilot_4_reports','run_ai_report_audit_20260918.py',['--limit','4','--local-only']),
        ('full_200_reports','run_ai_report_audit_20260918.py',['--limit','200','--local-only'])]:
        status['current']={'model':model,'stage':stage};save()
        print('START',model,stage,flush=True)
        cmd=[sys.executable,str(ROOT/'scripts'/script),'--model',model]+extra
        with (OUT/f'{slug}.{stage}.{stamp}.log').open('a') as log:
            try:rc=subprocess.call(cmd,stdout=log,stderr=subprocess.STDOUT,env=os.environ,timeout=26*3600)
            except subprocess.TimeoutExpired:rc=124
        status['runs'].append({'model':model,'stage':stage,'return_code':rc,'finished':time.time()});save()
        print('END',model,stage,rc,flush=True)
        if rc!=0:break
status['all_completed']=sum(r['stage']=='full_200_reports' and r['return_code']==0 for r in status['runs'])==2
status['current']=None;status['finished']=time.time();save()
