#!/usr/bin/env python3
"""Sequential public-model evaluation; one GPU, bounded disk, no Web mutations."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path('/hy-tmp/TBS/TBSV6_DEC')
OUT=ROOT/'results/ai_report_audit_20260918'
OUT.mkdir(parents=True,exist_ok=True)
os.environ['HF_ENDPOINT']='https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_XET']='1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='60'
os.environ['HF_HUB_ETAG_TIMEOUT']='30'
os.environ['TOKENIZERS_PARALLELISM']='false'

status={'started':time.time(),'runs':[],'all_completed':False}
for model in ['MBZUAI/MedMO-4B','MBZUAI/MedMO-4B-Next']:
    if shutil.disk_usage(ROOT).free < 10*1024**3:
        status['blocked']='Need at least 10 GiB free before loading the next model; no files deleted.'
        break
    slug=model.split('/')[-1]
    cmd=[sys.executable,str(ROOT/'scripts/run_ai_report_audit_20260918.py'),'--model',model]
    with (OUT/f'{slug}.log').open('a') as log:
        rc=subprocess.call(cmd,stdout=log,stderr=subprocess.STDOUT,env=os.environ)
    status['runs'].append({'model':model,'return_code':rc,'finished':time.time()})
    (OUT/'queue_status.json').write_text(json.dumps(status,indent=2))
status['all_completed']=len(status['runs'])==2 and all(r['return_code']==0 for r in status['runs'])
status['finished']=time.time()
(OUT/'queue_status.json').write_text(json.dumps(status,indent=2))
print(json.dumps(status),flush=True)
