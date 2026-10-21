#!/usr/bin/env python3
"""Offline, blinded research audit. Never writes to the review Web directories.

Only public model files are downloaded. Images, prompts, and predictions remain
on the research server. AI outputs are not human adjudication or training labels.
"""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time

REVISIONS = {
    "MBZUAI/MedMO-4B": "0e220705d851598b37725326aadb852aa8b37f43",
    "MBZUAI/MedMO-4B-Next": "33dae044fdf629e5d6a2fdbd4b4b6b6faa5e1c76",
    "yuxianglai117/Med-R1": "26660e6a55c5899cc76ce85c0e3a64da046e8712",
}
SYSTEM = ("You are an AI research evaluator of cervical cytology images, not a treating physician. "
          "Do not invent findings or assume that a proposed diagnosis is correct. "
          "Return only the requested JSON object and a brief visual justification, not a chain of thought. "
          "When the visible images cannot support an assessment, use indeterminate or unassessable.")
BLIND = """The six images are the exact displayed ROIs of a cervical cytology research report, in order R1 to R6.
Independently describe what this limited image set supports. No diagnosis, reference label, or human scores are provided.
This is not an assessment of the complete slide or patient.
Return {"diagnosis":"NILM|LSIL|HSIL|SCC|other|indeterminate", "assessable":true,
"visual_findings":"brief visible findings", "limitations":"brief limitations"}.
Use assessable=false if image interpretation is not possible. NILM requires adequate negative evidence and must not be inferred merely from failure to find an abnormal cell.
"""
AUDIT = """These six images are the displayed cervical cytology ROIs R1 to R6. The report proposes {target}.
Evaluate whether the displayed evidence supports this proposal, not whether you can guess the reference label.
No human ratings, model scores, or diagnosis truth are available to you. A normal cell alone does not establish NILM for a whole case.
Distinguish insufficient supporting evidence from an actual strong contradiction. An indeterminate ROI is not a negative rating.
Return a JSON object with:
"rois": six objects in R1-R6 order, each containing "roi_id", "readability" (adequate/limited/unassessable),
"support" (supports/does_not_support/indeterminate), "confounders" (list chosen from inflammation,repair_metaplasia,cell_overlap,mucus_debris,non_epithelial,out_of_focus,poor_stain,other),
and "visual_basis" (one short sentence limited to visible features);
"evidence_sufficiency" (sufficient/borderline/insufficient/unassessable),
"contradiction_level" (none/weak/strong/unassessable),
"strongest_alternative_diagnosis" (NILM/LSIL/HSIL/SCC/other/none/indeterminate),
"overall_compatibility" (compatible/partially_compatible/incompatible/unassessable),
"limitations" (brief). Do not claim a calibrated confidence probability.
"""

def sha(b):
    return hashlib.sha256(b).hexdigest()

def parse(text, phase):
    try:
        start = text.find('{')
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
        if phase == 'blind':
            assert obj.get('diagnosis') in ['NILM','LSIL','HSIL','SCC','other','indeterminate']
            assert isinstance(obj.get('assessable'), bool)
        else:
            assert obj.get('evidence_sufficiency') in ['sufficient','borderline','insufficient','unassessable']
            assert obj.get('contradiction_level') in ['none','weak','strong','unassessable']
            assert obj.get('overall_compatibility') in ['compatible','partially_compatible','incompatible','unassessable']
            assert len(obj.get('rois', [])) == 6
            assert [r.get('roi_id') for r in obj['rois']] == [f'R{i}' for i in range(1,7)]
            for r in obj['rois']:
                assert r.get('support') in ['supports','does_not_support','indeterminate']
                assert r.get('readability') in ['adequate','limited','unassessable']
                assert isinstance(r.get('confounders'), list)
        return obj
    except (AssertionError, ValueError, TypeError, KeyError):
        return None

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('/hy-tmp/TBS/TBSV6_DEC'))
    ap.add_argument('--reports',type=Path,default=Path('/hy-tmp/TBS/TBSV6/results/reports/strict_4x50'))
    ap.add_argument('--model', choices=list(REVISIONS),required=True)
    ap.add_argument('--limit',type=int,default=200)
    ap.add_argument('--prepare-only',action='store_true')
    ap.add_argument('--local-only',action='store_true',help='Require verified cached weights; do not download during inference')
    args=ap.parse_args()
    out=args.root/'results/ai_report_audit_20260918'
    out.mkdir(parents=True,exist_ok=True)
    snap=args.root/'results/doctor_reader_study_20260911/input_snapshot/report_manifest.json'
    manifest=json.loads(snap.read_text())['reports']
    assert len(manifest)==200
    protocol={'version':'20260918_v1','model':args.model,'revision':REVISIONS[args.model],
      'n_reports':200,'seed':260918,'decode':'greedy','max_new_tokens':1600,
      'image_budget':'6 displayed JPEGs, max 512x512 pixels per image; aspect ratio retained',
      'system':SYSTEM,'blind_prompt':BLIND,'audit_prompt':AUDIT,
      'human_scores_in_prompt':False,'ground_truth_in_prompt':False,
      'target_diagnosis_in_audit_prompt':True,'training_on_reviews':False,
      'human_adjudication':False,'manifest_sha256':sha(snap.read_bytes()),
      'scope':'selected report evidence only, no autonomous clinical diagnosis',
      'limits':['retrospective gate-selected cohort','not an untouched final set',
                'cytology domain shift','no human consensus gold standard',
                'model variants share a family; not independent readers']}
    slug=args.model.split('/')[-1]
    if args.model=='yuxianglai117/Med-R1':
        slug='Med-R1-Micro'
        protocol['checkpoint_subfolder']='VQA_Micro'
        protocol['reference']='10.1109/TMI.2026.3661001; public microscopy checkpoint, not cervical-specific clinical validation'
        protocol['limits'][-1]='Medical VLMs may share base models and pretraining sources; not independent human readers'
    dest=out/slug;dest.mkdir(exist_ok=True)
    protocol_path=dest/'protocol.json'
    protocol_blob=json.dumps(protocol,ensure_ascii=False,indent=2).encode()
    if protocol_path.exists() and protocol_path.read_bytes()!=protocol_blob:
        raise RuntimeError('Protocol changed: use a new versioned run directory')
    protocol_path.write_bytes(protocol_blob)
    rows=[]
    for r in sorted(manifest,key=lambda r:sha(r['report_id'].encode())):
        path=args.reports/r['filename']
        html=path.read_text()
        ims=re.findall(r"<img src='data:image/jpeg;base64,([^']+)' alt='(R[1-6])'>",html)
        assert [x[1] for x in ims]==[f'R{i}' for i in range(1,7)],r['report_id']
        rows.append({'report_id':r['report_id'],'blind_id':'A'+sha(r['report_id'].encode())[:12],
                     'target':r['model_prediction'],'source_group_id':r['source_group_id'],
                     'image_hashes':[sha(base64.b64decode(x[0])) for x in ims],
                     'report_sha256':sha(path.read_bytes()),'images':ims})
    integrity=json.dumps([{k:v for k,v in r.items() if k!='images'} for r in rows],indent=2)
    integrity_path=dest/'input_integrity.json'
    if integrity_path.exists() and integrity_path.read_text()!=integrity:
        raise RuntimeError('Input changed since frozen run; refusing to overwrite integrity manifest')
    integrity_path.write_text(integrity)
    if args.prepare_only:
        print(json.dumps({'status':'prepared_only','model':args.model,'reports':len(rows),'images':len(rows)*6}));return
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, Qwen2VLForConditionalGeneration, set_seed
    from huggingface_hub import snapshot_download
    set_seed(260918)
    print('Downloading public weights:',args.model,REVISIONS[args.model],flush=True)
    model_dir=snapshot_download(args.model,revision=REVISIONS[args.model],
        cache_dir=str(args.root/'artifacts/ai_review_models_20260918'),
        allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','*.model'],max_workers=2,
        local_files_only=args.local_only)
    model_class=Qwen3VLForConditionalGeneration
    if args.model=='yuxianglai117/Med-R1':
        model_dir=str(Path(model_dir)/'VQA_Micro')
        model_class=Qwen2VLForConditionalGeneration
    processor=AutoProcessor.from_pretrained(model_dir,min_pixels=256*256,max_pixels=512*512,trust_remote_code=False)
    model=model_class.from_pretrained(model_dir,torch_dtype=torch.bfloat16,
        device_map='auto',attn_implementation='sdpa',trust_remote_code=False).eval()
    outputs=dest/'predictions.jsonl'
    done=set()
    if outputs.exists():
        for line in outputs.read_text().splitlines():
            r=json.loads(line);done.add((r['blind_id'],r['phase']))
    versions={'torch':torch.__version__,'transformers':__import__('transformers').__version__}
    (dest/'runtime.json').write_text(json.dumps(versions,indent=2))
    consecutive_bad=0
    with outputs.open('a') as handle:
        for r in rows[:args.limit]:
            images=[Image.open(io.BytesIO(base64.b64decode(x[0]))).convert('RGB') for x in r['images']]
            for phase,prompt in [('blind',BLIND),('target_audit',AUDIT.format(target=r['target']))]:
                if (r['blind_id'],phase) in done:continue
                content=[]
                for i in range(6):
                    content.extend([{'type':'text','text':f'ROI R{i+1}'},{'type':'image'}])
                content.append({'type':'text','text':prompt})
                messages=[{'role':'system','content':SYSTEM},{'role':'user','content':content}]
                started=time.time()
                result={'blind_id':r['blind_id'],'phase':phase,'model':args.model,'revision':REVISIONS[args.model],
                        'protocol_sha256':sha(protocol_blob),'input_image_hashes':r['image_hashes']}
                try:
                    text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
                    inputs=processor(text=[text],images=images,return_tensors='pt',padding=True).to(model.device)
                    with torch.inference_mode():
                        tokens=model.generate(**inputs,max_new_tokens=1600,do_sample=False)
                    raw=processor.batch_decode(tokens[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)[0]
                    result.update(raw_output=raw,parsed=parse(raw,phase),status='ok' if parse(raw,phase) is not None else 'invalid_schema')
                    del inputs,tokens
                except Exception as e:
                    result.update(status='error',error=f'{type(e).__name__}: {e}',parsed=None)
                result['seconds']=round(time.time()-started,2)
                handle.write(json.dumps(result,ensure_ascii=False)+'\n');handle.flush();os.fsync(handle.fileno())
                print(r['blind_id'],phase,result['status'],result['seconds'],flush=True)
                consecutive_bad=consecutive_bad+1 if result['status']!='ok' else 0
                if consecutive_bad>=3:
                    raise RuntimeError('Three consecutive invalid/error outputs: stop for inspection, retain raw outputs')
    results=[json.loads(line) for line in outputs.read_text().splitlines() if line.strip()]
    expected={(r['blind_id'],phase) for r in rows[:args.limit] for phase in ['blind','target_audit']}
    selected=[r for r in results if (r['blind_id'],r['phase']) in expected]
    counts={s:sum(r['status']==s for r in selected) for s in ['ok','invalid_schema','error']}
    complete=len(selected)==len(expected) and counts['ok']==len(expected)
    (dest/'run_finished.json').write_text(json.dumps({'processed_report_limit':min(args.limit,200),'full_cohort':args.limit>=200,
        'all_outputs_valid':complete,'status_counts':counts,'model':args.model,'finished_unix':time.time()},indent=2))
    if not complete:raise RuntimeError('Incomplete or invalid outputs retained; not a completed valid evaluation')

if __name__=='__main__': main()
