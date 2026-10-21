#!/usr/bin/env python3
"""Read-only aggregate comparison. No medical records, text or IDs are printed."""
from collections import Counter
import json
import math
from pathlib import Path
import time

ROOT = Path('/hy-tmp/TBS/TBSV6_DEC')
manifest = json.loads((ROOT/'results/doctor_reader_study_20260911/input_snapshot/report_manifest.json').read_text())['reports']
POS = {'LSIL', 'HSIL', 'SCC'}
CELL_POS = {'koilocyte_lsil', 'dysplastic_hsil', 'scc', 'abnormal_glandular_epithelial'}
refs = {'A'+__import__('hashlib').sha256(r['report_id'].encode()).hexdigest()[:12]: r['label'] for r in manifest}
by_id = {r['report_id']: r for r in manifest}
assert len(refs) == len(by_id) == 200
assert all(r['label'] in POS | {'NILM'} for r in manifest)


def wilson(k, n):
    if not n:
        return {'n': 0, 'k': k, 'rate': None, 'ci95': None}
    z = 1.959963984540054
    p = k/n
    c = (p+z*z/(2*n))/(1+z*z/n)
    w = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return {'n': n, 'k': k, 'rate': round(p, 6), 'ci95': [round(c-w, 6), round(c+w, 6)]}


def metrics(pairs):
    # None is explicitly unclassified, never silently made negative.
    c = Counter()
    for truth, pred in pairs:
        if pred is None:
            c['U_pos' if truth else 'U_neg'] += 1
        else:
            c[('T' if truth == pred else 'F')+('P' if pred else 'N')] += 1
    tp, tn, fp, fn = [c[k] for k in ['TP', 'TN', 'FP', 'FN']]
    classified = tp+tn+fp+fn
    return {'confusion': {k: c[k] for k in ['TP', 'TN', 'FP', 'FN', 'U_pos', 'U_neg']},
            'classified_n': classified, 'total_n': len(pairs),
            'conditional_accuracy': wilson(tp+tn, classified),
            'conditional_sensitivity': wilson(tp, tp+fn),
            'conditional_specificity': wilson(tn, tn+fp),
            'coverage': wilson(classified, len(pairs)),
            'all_case_correct_yield': wilson(tp+tn, len(pairs)),
            'positive_detection_yield': wilson(tp, tp+fn+c['U_pos']),
            'negative_correct_yield': wilson(tn, tn+fp+c['U_neg'])}


out = {'server_time': time.strftime('%Y-%m-%d %H:%M:%S'),
       'definition': 'Dataset-referenced binary: NILM negative; LSIL/HSIL/SCC positive; not HPV status or cancer vs noncancer.',
       'reference_class_counts': dict(Counter(r['label'] for r in manifest)),
       'reference_source_groups': len(set(r['source_group_id'] for r in manifest)),
       'original_report_prediction_matches_reference': sum(r['label'] == r['model_prediction'] for r in manifest),
       'reference_limit': 'Existing dataset labels in a correctness-selected report cohort, not independently established clinical gold standard.',
       'ai': {}, 'readers': {}}
ai_maps = {}
for name in ['Med-R1-Micro', 'MedMO-4B']:
    path = ROOT/'results/ai_report_audit_20260919_mcq_v5'/name/'question_predictions.jsonl'
    records = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # Live append may leave a partial final line during this read.
    predictions = {r['blind_id']: r for r in records if r['question_key'] == 'blind.diagnosis'}
    assess = {r['blind_id']: r for r in records if r['question_key'] == 'blind.assessable'}
    pairs = []
    operational = []
    values = Counter()
    mapping = {}
    for bid, r in predictions.items():
        assert bid in refs
        answer = r.get('answer') if r['status'] == 'ok' else None
        pred = False if answer == 'NILM' else True if answer in POS else None
        pairs.append((refs[bid] in POS, pred))
        values[answer or 'invalid'] += 1
        a = assess.get(bid, {})
        op = pred if a.get('status') == 'ok' and a.get('answer') == 'yes' else None
        operational.append((refs[bid] in POS, op))
        mapping[bid] = pred
    ai_maps[name] = mapping
    out['ai'][name] = {'evaluated_reports': len(predictions), 'planned_reports': 200,
                       'blind_answer_counts': dict(values), 'binary_from_blind_diagnosis': metrics(pairs),
                       'binary_requiring_assessable_yes': metrics(operational),
                       'n_assessable_no': sum(r.get('answer') == 'no' for r in assess.values())}

reviews = Path('/hy-tmp/TBS/TBSV6/results/reports/strict_4x50_reviews')
proxies = {}
for doctor in ['doctor1', 'doctor2']:
    initial = [json.loads(p.read_text()) for p in (reviews/'reviewers'/doctor/'cases').glob('*.json')]
    supplement = [json.loads(p.read_text()) for p in (reviews/'supplements/reviewers'/doctor/'cases').glob('*.json')]
    initial = [r for r in initial if r['report_id'] in by_id]
    supplement = [r for r in supplement if r['report_id'] in by_id]
    assert len({r['report_id'] for r in initial}) == len(initial)
    assert len({r['report_id'] for r in supplement}) == len(supplement)
    assert all(r['label'] == by_id[r['report_id']]['label'] for r in initial+supplement)
    audit = {'initial_reports': len(initial), 'supplement_reports': len(supplement),
             'independent_binary_diagnosis_field_available': False,
             'diagnosis_acceptable_counts': dict(Counter(r.get('diagnosis_acceptable') for r in initial)),
             'cell_type_counts': dict(Counter(z.get('corrected_cell_type') for r in supplement for z in r['roi_reviews'])),
             'by_reference_binary': {}}
    proxy = {}
    for truth in [False, True]:
        rs = [r for r in supplement if (by_id[r['report_id']]['label'] in POS) == truth]
        initial_rs = [r for r in initial if (by_id[r['report_id']]['label'] in POS) == truth]
        has = sum(any(z.get('corrected_cell_type') in CELL_POS for z in r['roi_reviews']) for r in rs)
        unclear = sum(not any(z.get('corrected_cell_type') in CELL_POS for z in r['roi_reviews'])
                      and any(z.get('corrected_cell_type') in [None, '', 'unassessable'] for z in r['roi_reviews']) for r in rs)
        audit['by_reference_binary']['positive' if truth else 'negative'] = {
            'n': len(rs), 'at_least_one_abnormal_roi': wilson(has, len(rs)),
            'no_abnormal_roi_marked': len(rs)-has,
            'no_abnormal_and_some_unassessable': unclear,
            'diagnosis_acceptable_counts': dict(Counter(r.get('diagnosis_acceptable') for r in initial_rs))}
    for r in supplement:
        proxy[r['report_id']] = any(z.get('corrected_cell_type') in CELL_POS for z in r['roi_reviews'])
    proxies[doctor] = proxy
    out['readers'][doctor] = audit

common = set(proxies['doctor1']) & set(proxies['doctor2'])
agree = sum(proxies['doctor1'][k] == proxies['doctor2'][k] for k in common)
n = len(common)
pa = sum(proxies['doctor1'][k] for k in common)/n if n else 0
pb = sum(proxies['doctor2'][k] for k in common)/n if n else 0
pe = pa*pb+(1-pa)*(1-pb)
out['reader_abnormal_roi_flag_agreement'] = {'agreement': wilson(agree, n),
    'kappa': (agree/n-pe)/(1-pe) if n and pe != 1 else None,
    'both_mark_abnormal': sum(proxies['doctor1'][k] and proxies['doctor2'][k] for k in common),
    'both_mark_no_abnormal': sum(not proxies['doctor1'][k] and not proxies['doctor2'][k] for k in common),
    'not_diagnostic_accuracy': True}
print(json.dumps(out, ensure_ascii=False, indent=2))
