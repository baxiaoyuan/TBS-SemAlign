"""Probe only public weight transport; no medical data or credentials."""
import concurrent.futures
import time
import requests

REV='0e220705d851598b37725326aadb852aa8b37f43'
def probe(host):
    t=time.time()
    url=f'https://{host}/MBZUAI/MedMO-4B/resolve/{REV}/model-00001-of-00002.safetensors'
    try:
        with requests.get(url,headers={'Range':'bytes=104857600-105906175'},stream=True,timeout=(10,20)) as r:
            n=0
            for block in r.iter_content(65536):
                n+=len(block)
                if n>=1048576:break
            return {'host':host,'status':r.status_code,'range':r.headers.get('Content-Range'),'bytes':n,'seconds':round(time.time()-t,2)}
    except Exception as e:return {'host':host,'error_type':type(e).__name__,'seconds':round(time.time()-t,2)}
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    for v in ex.map(probe,['huggingface.co','hf-mirror.com']):print(v,flush=True)
