#!/usr/bin/env python3
"""Bounded parallel HTTP-range downloader for the two public, frozen revisions.

Only model bytes cross the network. Failed chunks are resumable; final files
are accepted only after full SHA256 verification against Hub metadata.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from types import SimpleNamespace

import requests
from huggingface_hub import hf_hub_url
from run_ai_report_audit_20260918 import REVISIONS

ROOT=Path('/hy-tmp/TBS/TBSV6_DEC')
CACHE=ROOT/'artifacts/ai_review_models_20260918'
CHUNK=4*1024**2

def curl(url, *, start=None,end=None,head=False):
    # Total wall-clock timeout includes DNS/TLS/redirects, unlike per-read timeout.
    with tempfile.NamedTemporaryFile(prefix='tbs-public-headers-') as hf:
        cmd=['curl','--silent','--show-error','--fail','--connect-timeout','10',
             '--max-time','90','--dump-header',hf.name]
        if head:cmd+=['--head']
        else:cmd+=['--location','--max-filesize',str(end-start+1 if start is not None else 32*1024**2)]
        if start is not None:cmd+=['--range',f'{start}-{end}']
        cp=subprocess.run(cmd+[url],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=100)
        if cp.returncode:raise RuntimeError(f'curl_exit_{cp.returncode}')
        headers=Path(hf.name).read_text(errors='replace')
        return cp.stdout,headers

def metadata(url,revision):
    _,headers=curl(url,head=True)
    h={k.lower():v.strip().strip('"') for k,v in re.findall(r'^([^:\r\n]+):([^\r\n]+)',headers,re.M)}
    return SimpleNamespace(commit_hash=h.get('x-repo-commit'),etag=h.get('x-linked-etag',h.get('etag')),
                           size=int(h.get('x-linked-size',h.get('content-length','0'))))

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def download(model,revision,name,snapshot,subfolder=''):
    url=hf_hub_url(model,f'{subfolder}/{name}' if subfolder else name,revision=revision,endpoint='https://hf-mirror.com')
    meta=metadata(url,revision)
    assert meta.commit_hash==revision and re.fullmatch('[0-9a-f]{64}',meta.etag)
    size=meta.size;assert isinstance(size,int) and size>0
    blobs=snapshot.parent.parent/'blobs';blobs.mkdir(exist_ok=True)
    final=blobs/meta.etag
    if not final.exists():
        # These models share one shard. Reuse only matching content hashes.
        for other in CACHE.glob(f'models--*/blobs/{meta.etag}'):
            if other!=final and other.stat().st_size==size and digest(other)==meta.etag:
                os.link(other,final);break
    if final.exists():
        assert final.stat().st_size==size and digest(final)==meta.etag
    else:
        part=blobs/(meta.etag+'.range-part')
        statefile=blobs/(meta.etag+'.range-state.json')
        old=blobs/(meta.etag+'.incomplete')
        if statefile.exists():
            state=json.loads(statefile.read_text())
            assert state['size']==size and state['sha256']==meta.etag and part.exists()
        else:
            # Sparse file + durable range map; never treat sparse length as progress.
            assert not part.exists(), 'Untracked partial file requires inspection'
            prefix=old.stat().st_size if old.exists() else 0
            assert 0<=prefix<=size
            if shutil.disk_usage(ROOT).free < size-prefix+1024**3:
                raise RuntimeError('Insufficient free disk for this shard; no files deleted')
            if old.exists():old.rename(part)
            else:part.touch()
            state={'size':size,'sha256':meta.etag,'prefix':prefix,'chunk_size':CHUNK,'done':[]}
            statefile.write_text(json.dumps(state))
        chunk=state['chunk_size'];prefix=state['prefix'];done=set(state['done'])
        ranges=[(a,min(a+chunk,size)-1) for a in range(prefix,size,chunk) if a not in done]
        fd=os.open(part,os.O_RDWR)
        deadline=time.monotonic()+24*3600
        def fetch(bounds):
            start,end=bounds
            for attempt in range(6):
                if time.monotonic()>deadline:raise TimeoutError('24-hour download budget reached')
                try:
                    buf,headers=curl(url,start=start,end=end)
                    if f'content-range: bytes {start}-{end}/{size}' not in headers.lower():
                        raise RuntimeError('Server range response mismatch')
                    if len(buf)!=end-start+1:raise RuntimeError('Incomplete range')
                    n=os.pwrite(fd,buf,start)
                    if n!=len(buf):raise OSError('Short disk write')
                    return start,n
                except (subprocess.TimeoutExpired,RuntimeError) as e:
                    print('range_retry',name,start,attempt+1,str(e)[:100],flush=True)
                    time.sleep(min(2**attempt,30))
            raise RuntimeError(f'Exhausted range retries: {name}, offset {start}')
        print('resume',model,name,'saved_prefix_bytes',prefix,'remaining_chunks',len(ranges),flush=True)
        errors=[]
        try:
            with ThreadPoolExecutor(max_workers=8) as ex:
                futures=[ex.submit(fetch,b) for b in ranges]
                for f in as_completed(futures):
                    try:start,n=f.result()
                    except Exception as e:
                        errors.append(type(e).__name__);print('range_failed',name,len(errors),flush=True);continue
                    os.fsync(fd);done.add(start)
                    state['done']=sorted(done)
                    temp=statefile.with_suffix('.tmp');temp.write_text(json.dumps(state));temp.replace(statefile)
                    count=prefix+sum(min(chunk,size-a) for a in done)
                    print('download_progress',model,name,count,size,round(count/size*100,2),flush=True)
        finally:os.close(fd)
        if errors:raise RuntimeError(f'{len(errors)} ranges remain incomplete; all successful ranges persisted')
        if part.stat().st_size!=size or digest(part)!=meta.etag:
            raise RuntimeError('Full shard SHA256 verification failed; retained for inspection')
        part.rename(final)
    target=snapshot/subfolder if subfolder else snapshot
    target.mkdir(parents=True,exist_ok=True)
    link=target/name
    if not link.exists():link.symlink_to(os.path.relpath(final,target))
    print('sha256_verified',model,name,meta.etag,size,flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=list(REVISIONS),required=True)
    args=ap.parse_args();revision=REVISIONS[args.model]
    snapshot=CACHE/('models--'+args.model.replace('/','--'))/'snapshots'/revision
    subfolder='VQA_Micro' if args.model=='yuxianglai117/Med-R1' else ''
    target=snapshot/subfolder if subfolder else snapshot
    target.mkdir(parents=True,exist_ok=True)
    # Avoid unbounded Hub model-info requests. Only fetch the frozen public config files.
    if not (target/'model.safetensors.index.json').exists():
        files=['config.json','generation_config.json','preprocessor_config.json','tokenizer_config.json',
               'special_tokens_map.json','added_tokens.json','chat_template.json','merges.txt','vocab.json',
               'tokenizer.json','model.safetensors.index.json']
        for name in files:
            if (target/name).exists():continue
            remote=f'{subfolder}/{name}' if subfolder else name
            url=hf_hub_url(args.model,remote,revision=revision,endpoint='https://hf-mirror.com')
            blob,_=curl(url);(target/name).write_bytes(blob)
            print('config_saved',args.model,name,len(blob),flush=True)
    index=json.loads((target/'model.safetensors.index.json').read_text())
    for name in sorted(set(index['weight_map'].values())):
        assert '/' not in name and name.endswith('.safetensors')
        download(args.model,revision,name,snapshot,subfolder)
    print('weights_complete',args.model,str(snapshot),flush=True)

if __name__=='__main__':main()
