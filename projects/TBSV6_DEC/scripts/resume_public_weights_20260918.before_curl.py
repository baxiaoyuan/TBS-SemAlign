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
import time

import requests
from huggingface_hub import get_hf_file_metadata, hf_hub_url, snapshot_download
from run_ai_report_audit_20260918 import REVISIONS

ROOT=Path('/hy-tmp/TBS/TBSV6_DEC')
CACHE=ROOT/'artifacts/ai_review_models_20260918'
CHUNK=4*1024**2

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def download(model,revision,name,snapshot):
    url=hf_hub_url(model,name,revision=revision,endpoint='https://hf-mirror.com')
    meta=get_hf_file_metadata(url,timeout=30)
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
            for attempt in range(12):
                if time.monotonic()>deadline:raise TimeoutError('24-hour download budget reached')
                try:
                    with requests.get(url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},stream=True,timeout=(15,45)) as r:
                        r.raise_for_status()
                        expected=f'bytes {start}-{end}/{size}'
                        if r.status_code!=206 or r.headers.get('Content-Range')!=expected:
                            raise RuntimeError('Server range response mismatch')
                        buf=bytearray()
                        for b in r.iter_content(256*1024):
                            buf.extend(b)
                            if len(buf)>end-start+1:raise RuntimeError('Oversized range')
                        if len(buf)!=end-start+1:raise RuntimeError('Incomplete range')
                    n=os.pwrite(fd,buf,start)
                    if n!=len(buf):raise OSError('Short disk write')
                    return start,n
                except (requests.RequestException,RuntimeError) as e:
                    print('range_retry',name,start,attempt+1,type(e).__name__,flush=True)
                    time.sleep(min(2**attempt,30))
            raise RuntimeError(f'Exhausted range retries: {name}, offset {start}')
        print('resume',model,name,'verified_prefix_bytes',prefix,'remaining_chunks',len(ranges),flush=True)
        try:
            with ThreadPoolExecutor(max_workers=8) as ex:
                futures=[ex.submit(fetch,b) for b in ranges]
                for f in as_completed(futures):
                    start,n=f.result();os.fsync(fd);done.add(start)
                    state['done']=sorted(done)
                    temp=statefile.with_suffix('.tmp');temp.write_text(json.dumps(state));temp.replace(statefile)
                    count=prefix+sum(min(chunk,size-a) for a in done)
                    print('download_progress',model,name,count,size,round(count/size*100,2),flush=True)
        finally:os.close(fd)
        if part.stat().st_size!=size or digest(part)!=meta.etag:
            raise RuntimeError('Full shard SHA256 verification failed; retained for inspection')
        part.rename(final)
    link=snapshot/name
    if not link.exists():link.symlink_to(os.path.relpath(final,snapshot))
    print('sha256_verified',model,name,meta.etag,size,flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=list(REVISIONS),required=True)
    args=ap.parse_args();revision=REVISIONS[args.model]
    snapshot=Path(snapshot_download(args.model,revision=revision,cache_dir=str(CACHE),
        allow_patterns=['*.json','*.txt','*.jinja','*.model'],max_workers=2))
    index=json.loads((snapshot/'model.safetensors.index.json').read_text())
    for name in sorted(set(index['weight_map'].values())):
        assert '/' not in name and name.endswith('.safetensors')
        download(args.model,revision,name,snapshot)
    print('weights_complete',args.model,str(snapshot),flush=True)

if __name__=='__main__':main()
