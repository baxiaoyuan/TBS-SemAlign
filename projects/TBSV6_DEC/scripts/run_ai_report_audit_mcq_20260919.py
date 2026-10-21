#!/usr/bin/env python3
"""Versioned, unconstrained MCQ audit. Medical inputs/outputs stay on server.

No forced answers, score-based retries, physician labels, or Web writes.
The model selects one answer; Python only validates and assembles its choices.
"""
import argparse
import base64
from collections import Counter
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import time

from run_ai_report_audit_20260918 import REVISIONS, sha

VERSION = '20260919_mcq_v2'
ADAPTER_VERSION = '20260919_mcq_v5'
CONFOUNDERS = ['inflammation', 'repair_metaplasia', 'cell_overlap', 'mucus_debris',
              'non_epithelial', 'out_of_focus', 'poor_stain', 'other']
DIAGNOSES = ['NILM', 'LSIL', 'HSIL', 'SCC', 'other', 'indeterminate']
RULES = ('Research evaluation of displayed cervical cytology images only, not clinical diagnosis. '
         'Judge only visible evidence. No reference diagnosis or human ratings are provided. '
         'Do not assume a proposed diagnosis is correct. If the image does not permit a judgment, '
         'choose the uncertainty option. A normal cell alone cannot establish NILM for a whole case. ')
FORMAT = ('Choose exactly one option. Return only its letter enclosed in <answer> and </answer>, '
          'for example <answer>B</answer>. Do not repeat the options or produce JSON.')


def questions(target):
    """Six report-level questions plus ten questions for each of the six ROIs."""
    qs = [
        ('blind.diagnosis', None, 'Which diagnosis is supported by this LIMITED displayed image set?', DIAGNOSES),
        ('blind.assessable', None, 'Is this displayed image set interpretable for the requested cytology assessment?',
         ['yes', 'no']),
    ]
    ctx = f'The report proposes {target}. '
    qs += [
        ('report.evidence_sufficiency', None, ctx + 'How sufficient is the displayed evidence to support this proposal?',
         ['sufficient', 'borderline', 'insufficient', 'unassessable']),
        ('report.contradiction_level', None, ctx + 'Does the displayed evidence actively contradict the proposal? '
         'Missing support is not by itself a contradiction.', ['none', 'weak', 'strong', 'unassessable']),
        ('report.overall_compatibility', None, ctx + 'How compatible is this proposal with the displayed evidence?',
         ['compatible', 'partially_compatible', 'incompatible', 'unassessable']),
        ('report.strongest_alternative_diagnosis', None, ctx + 'What is the strongest supported alternative? '
         'Choose none if no alternative is supported, or indeterminate if this cannot be assessed.',
         ['NILM', 'LSIL', 'HSIL', 'SCC', 'other', 'none', 'indeterminate']),
    ]
    for i in range(6):
        prefix = f'R{i+1}.'
        qs += [
            (prefix+'readability', i, 'How readable is this individual ROI for cytological assessment?',
             ['adequate', 'limited', 'unassessable']),
            (prefix+'support', i, ctx + 'Does THIS ROI contain visible evidence supporting that diagnosis? '
             'Judge this ROI, not the entire slide.', ['supports', 'does_not_support', 'indeterminate']),
        ]
        for c in CONFOUNDERS:
            label = 'another visual confounding factor not covered by inflammation, repair/metaplasia, cell overlap, mucus/debris, non-epithelial material, focus or stain' if c == 'other' else c.replace('_', ' ')
            qs.append((prefix+'confounder.'+c, i, f'Is {label} present as a potentially misleading factor in this ROI?',
                       ['present', 'absent', 'unassessable']))
    return qs


def parse_choice(raw, choices):
    """Never infer an answer from prose or substitute an invalid answer."""
    text = raw.strip()
    wrapper = re.fullmatch(r'<answer>\s*(.*?)\s*</answer>', text, flags=re.I | re.S)
    if wrapper:
        text = wrapper.group(1).strip()
    matches = re.findall(r'<answer>\s*([A-Z])\s*</answer>', text, flags=re.I)
    if not matches:
        m = re.fullmatch(r'\s*([A-Z])[.)]?\s*', text, flags=re.I)
        matches = [m.group(1)] if m else []
    if not matches:
        # A label followed by the identical option text is formatting, not inference.
        # Contradictory labels, free prose and multiple answers remain invalid.
        m = re.fullmatch(r'([A-Z])[.):]\s*(.+?)\s*', text, flags=re.I)
        if m:
            index = ord(m.group(1).upper()) - ord('A')
            normalize = lambda s: ' '.join(s.strip().rstrip('.').lower().replace('_', ' ').split())
            if 0 <= index < len(choices) and normalize(m.group(2)) == normalize(choices[index]):
                return choices[index]
    letters = {m.upper() for m in matches}
    if len(letters) != 1:
        return None
    index = ord(next(iter(letters))) - ord('A')
    return choices[index] if 0 <= index < len(choices) else None


def ordered_choices(blind_id, key, choices):
    values = list(choices)
    random.Random(int(sha((VERSION+'|'+blind_id+'|'+key).encode())[:16], 16)).shuffle(values)
    return values


def freeze(path, payload):
    blob = json.dumps(payload, ensure_ascii=False, indent=2).encode()
    if path.exists() and path.read_bytes() != blob:
        raise RuntimeError('Frozen artifact differs; use a new versioned run directory')
    if not path.exists():
        path.write_bytes(blob)
    return sha(blob)


def assemble(records, rows, dest):
    grouped = {}
    for r in records:
        grouped.setdefault(r['blind_id'], {})[r['question_key']] = r
    summary = {'n_reports_expected': len(rows), 'valid_complete_reports': 0,
               'question_status_counts': dict(Counter(r['status'] for r in records)),
               'valid_answer_count': 0, 'uncertainty_answer_count': 0,
               'ai_is_not_a_human_reader': True}
    structured = []
    for row in rows:
        rs = grouped.get(row['blind_id'], {})
        expected = [q[0] for q in questions(row['target'])]
        complete = all(k in rs and rs[k]['status'] == 'ok' for k in expected)
        summary['valid_complete_reports'] += int(complete)
        values = {k: rs[k]['answer'] if k in rs and rs[k]['status'] == 'ok' else None for k in expected}
        rois = []
        for i in range(1, 7):
            flags = {c: values[f'R{i}.confounder.{c}'] for c in CONFOUNDERS}
            rois.append({'roi_id': f'R{i}', 'readability': values[f'R{i}.readability'],
                         'support': values[f'R{i}.support'], 'confounder_flags': flags,
                         'confounders_present': [c for c, v in flags.items() if v == 'present']})
        structured.append({'blind_id': row['blind_id'], 'complete': complete,
                           'blind_diagnosis': values['blind.diagnosis'],
                           'assessable': values['blind.assessable'],
                           'report': {k.split('.', 1)[1]: v for k, v in values.items() if k.startswith('report.')},
                           'rois': rois})
        for v in values.values():
            summary['valid_answer_count'] += int(v is not None)
            summary['uncertainty_answer_count'] += int(v in ['indeterminate', 'unassessable'])
    # Versioned output only; raw question records are append-only.
    (dest/'structured_reports.json').write_text(json.dumps(structured, ensure_ascii=False, indent=2))
    (dest/'summary.json').write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['yuxianglai117/Med-R1', 'MBZUAI/MedMO-4B'], required=True)
    ap.add_argument('--limit', type=int, default=4)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--reparse-only', action='store_true', help='Import saved answers and validate; do not load or run model')
    args = ap.parse_args()
    if not 1 <= args.limit <= 200:
        raise ValueError('Expected 1..200 reports')
    root = Path('/hy-tmp/TBS/TBSV6_DEC')
    out = root/'results/ai_report_audit_20260919_mcq_v5'
    slug = 'Med-R1-Micro' if args.model.endswith('Med-R1') else 'MedMO-4B'
    dest = out/slug
    dest.mkdir(parents=True, exist_ok=True)
    lock = (dest/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest_path = root/'results/doctor_reader_study_20260911/input_snapshot/report_manifest.json'
    manifest = json.loads(manifest_path.read_text())['reports']
    assert len(manifest) == 200
    old_integrity = json.loads((root/'results/ai_report_audit_20260918'/slug/'input_integrity.json').read_text())
    rows = []
    for r in sorted(manifest, key=lambda r: sha(r['report_id'].encode())):
        path = Path('/hy-tmp/TBS/TBSV6/results/reports/strict_4x50')/r['filename']
        ims = re.findall(r"<img src='data:image/jpeg;base64,([^']+)' alt='(R[1-6])'>", path.read_text())
        assert [i[1] for i in ims] == [f'R{i}' for i in range(1, 7)]
        rows.append({'report_id': r['report_id'], 'blind_id': 'A'+sha(r['report_id'].encode())[:12],
                     'target': r['model_prediction'], 'source_group_id': r['source_group_id'],
                     'image_hashes': [sha(base64.b64decode(i[0])) for i in ims],
                     'report_sha256': sha(path.read_bytes()), 'images': ims})
    integrity = [{k: v for k, v in r.items() if k != 'images'} for r in rows]
    assert integrity == old_integrity, 'Original report input changed'
    freeze(dest/'input_integrity.json', integrity)
    protocol = {'version': ADAPTER_VERSION, 'option_order_version': VERSION,
                'model': args.model, 'revision': REVISIONS[args.model],
                'script_sha256': sha(Path(__file__).read_bytes()),
                'rules': RULES, 'answer_format': FORMAT, 'questions_template': questions('PROPOSED_DIAGNOSIS'),
                'image_protocol': 'Original six ROIs; report questions see all six; ROI questions see only that ROI; aspect ratio retained, 256^2 to 512^2 processor pixel budget',
                'manifest_sha256': sha(manifest_path.read_bytes()), 'seed': 260919,
                'decode': 'unconstrained greedy, max_new_tokens=128', 'processor_use_fast': False,
                'option_order': 'Deterministic shuffled options by version, blind_id and question; identical between models',
                'batch_size': args.batch_size, 'n_reports': 200, 'pilot_reports': 4,
                'invalid_handling': 'Retain raw output, do not impute or score as negative; no answer-based retry',
                'parser_change': 'Accept exact single-letter answer or matching letter plus complete option text, optionally wrapped in answer tags; no free-text inference',
                'reused_pilot': 'Reparse every existing v4 question record once, including invalid records, without regenerating. Same prompts, option ordering, model, seed and input hashes. Preserve source protocol hash and original status.',
                'human_scores_in_prompt': False, 'ground_truth_in_prompt': False,
                'limits': ['AI sensitivity analysis, not human adjudication', 'No clinical validity implied by valid format',
                           'Previously selected/used report cohort, not untouched external evaluation',
                           'New MCQ protocol, not directly pooled with v1 free JSON audit',
                           'No free-text morphological justification collected in this MCQ protocol',
                           'No human consensus gold standard; possible model-family and option-position effects']}
    protocol_hash = freeze(dest/'protocol.json', protocol)
    output = dest/'question_predictions.jsonl'
    old_dir = root/'results/ai_report_audit_20260919_mcq_v4'/slug
    old_output = old_dir/'question_predictions.jsonl'
    if not output.exists() and old_output.exists():
        old_protocol = json.loads((old_dir/'protocol.json').read_text())
        for key in ['model', 'revision', 'rules', 'answer_format', 'questions_template',
                    'image_protocol', 'manifest_sha256', 'seed', 'decode', 'processor_use_fast', 'batch_size']:
            assert old_protocol[key] == json.loads(json.dumps(protocol[key])), f'Pilot protocol mismatch: {key}'
        row_map = {r['blind_id']: r for r in rows}
        migrated = []
        for line in old_output.read_text().splitlines():
            record = json.loads(line)
            row = row_map[record['blind_id']]
            q = next(q for q in questions(row['target']) if q[0] == record['question_key'])
            choices = ordered_choices(row['blind_id'], q[0], q[3])
            expected_prompt = RULES + q[2] + '\n' + '\n'.join(f'{chr(65+i)}) {v}' for i, v in enumerate(choices)) + '\n' + FORMAT
            assert record['options'] == choices and record['prompt'] == expected_prompt
            assert record['input_image_hashes'] == (row['image_hashes'] if q[1] is None else [row['image_hashes'][q[1]]])
            record['source_status'] = record['status']
            record['source_protocol_sha256'] = record['protocol_sha256']
            record['source_artifact'] = str(old_output)
            record['protocol_sha256'] = protocol_hash
            record['reused_without_regeneration'] = True
            if record['status'] != 'error':
                record['answer'] = parse_choice(record.get('raw_output', ''), choices)
                record['status'] = 'ok' if record['answer'] is not None else 'invalid_format'
            migrated.append(record)
        temp = dest/'question_predictions.import.tmp'
        with temp.open('w') as handle:
            for record in migrated:
                handle.write(json.dumps(record, ensure_ascii=False)+'\n')
            handle.flush(); os.fsync(handle.fileno())
        temp.replace(output)
        print(json.dumps({'reparsed_existing_records': len(migrated),
                          'status_counts': dict(Counter(r['status'] for r in migrated))}), flush=True)
    if args.reparse_only:
        records = [json.loads(x) for x in output.read_text().splitlines()] if output.exists() else []
        summary = assemble(records, rows[:args.limit], dest)
        print(json.dumps(summary), flush=True)
        if summary['valid_complete_reports'] != args.limit:
            raise RuntimeError('Not enough valid archived answers for reparse-only completion')
        (dest/('pilot_finished.json' if args.limit == 4 else 'run_finished.json')).write_text(json.dumps(
            {'limit': args.limit, 'all_outputs_valid': True, 'full_cohort': args.limit == 200,
             'finished_unix': time.time(), 'reparse_only': True, **summary}, indent=2))
        return
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration, Qwen3VLForConditionalGeneration, set_seed
    set_seed(260919)
    model_path = root/'artifacts/ai_review_models_20260918'/('models--'+args.model.replace('/', '--'))/'snapshots'/REVISIONS[args.model]
    cls = Qwen3VLForConditionalGeneration
    if args.model.endswith('Med-R1'):
        model_path /= 'VQA_Micro'
        cls = Qwen2VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(str(model_path), use_fast=False,
            min_pixels=256*256, max_pixels=512*512, local_files_only=True, trust_remote_code=False)
    processor.tokenizer.padding_side = 'left'
    model = cls.from_pretrained(str(model_path), torch_dtype=torch.bfloat16, device_map='auto',
                              attn_implementation='sdpa', local_files_only=True, trust_remote_code=False).eval()
    freeze(dest/'runtime.json', {'torch': torch.__version__, 'transformers': __import__('transformers').__version__,
                                'model_class': cls.__name__, 'processor_class': type(processor).__name__})
    records = [json.loads(x) for x in output.read_text().splitlines() if x.strip()] if output.exists() else []
    done = {(r['blind_id'], r['question_key']) for r in records}
    assert len(done) == len(records), 'Duplicate predictions'
    consecutive_bad = 0
    with output.open('a') as handle:
        for index, row in enumerate(rows[:args.limit]):
            images = [Image.open(io.BytesIO(base64.b64decode(i[0]))).convert('RGB') for i in row['images']]
            pending = [q for q in questions(row['target']) if (row['blind_id'], q[0]) not in done]
            for start in range(0, len(pending), args.batch_size):
                batch = pending[start:start+args.batch_size]
                texts, image_inputs, metadata = [], [], []
                for key, roi, question, options in batch:
                    choices = ordered_choices(row['blind_id'], key, options)
                    prompt = RULES + question + '\n' + '\n'.join(f'{chr(65+i)}) {v}' for i, v in enumerate(choices)) + '\n' + FORMAT
                    selected = images if roi is None else [images[roi]]
                    content = [{'type': 'image'} for _ in selected] + [{'type': 'text', 'text': prompt}]
                    texts.append(processor.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True))
                    image_inputs.extend(selected)
                    metadata.append({'blind_id': row['blind_id'], 'question_key': key, 'options': choices,
                                     'prompt': prompt, 'protocol_sha256': protocol_hash,
                                     'input_image_hashes': row['image_hashes'] if roi is None else [row['image_hashes'][roi]]})
                began = time.time()
                try:
                    inputs = processor(text=texts, images=image_inputs, return_tensors='pt', padding=True).to(model.device)
                    with torch.inference_mode():
                        generated = model.generate(**inputs, max_new_tokens=128, do_sample=False, use_cache=True)
                    raws = processor.batch_decode(generated[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
                    del inputs, generated
                    for record, raw in zip(metadata, raws):
                        answer = parse_choice(raw, record['options'])
                        record.update(raw_output=raw, answer=answer, status='ok' if answer is not None else 'invalid_format')
                except Exception as exc:
                    for record in metadata:
                        record.update(status='error', answer=None, error=f'{type(exc).__name__}: {exc}')
                for record in metadata:
                    record['batch_seconds'] = round(time.time()-began, 3)
                    handle.write(json.dumps(record, ensure_ascii=False)+'\n')
                    records.append(record)
                    consecutive_bad = consecutive_bad+1 if record['status'] != 'ok' else 0
                handle.flush(); os.fsync(handle.fileno())
                print(json.dumps({'report_index': index+1, 'questions_saved': len(records),
                                  'batch_status': dict(Counter(r['status'] for r in metadata)),
                                  'seconds': round(time.time()-began, 2)}), flush=True)
                if consecutive_bad >= 8:
                    assemble(records, rows[:args.limit], dest)
                    raise RuntimeError('Eight consecutive invalid/error outputs; raw outputs retained')
            assemble(records, rows[:args.limit], dest)
    summary = assemble(records, rows[:args.limit], dest)
    complete = summary['valid_complete_reports'] == args.limit
    (dest/('pilot_finished.json' if args.limit == 4 else 'run_finished.json')).write_text(json.dumps(
        {'limit': args.limit, 'all_outputs_valid': complete, 'full_cohort': args.limit == 200,
         'finished_unix': time.time(), **summary}, indent=2))
    print(json.dumps(summary), flush=True)
    if not complete:
        raise RuntimeError('Incomplete valid answers; do not launch full run')


if __name__ == '__main__':
    main()
