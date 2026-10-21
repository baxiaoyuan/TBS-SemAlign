#!/usr/bin/env python3
"""Read-only recalculation of EQ intersections; exports aggregates only."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import time

ROOT = Path('/hy-tmp/TBS/TBSV6_DEC')
STUDY = ROOT/'results/doctor_reader_study_20260911'
LIVE = Path('/hy-tmp/TBS/TBSV6/results/reports/strict_4x50_reviews')
CLASSES = ['NILM', 'LSIL', 'HSIL', 'SCC']
READERS = ['doctor1', 'doctor2']
manifest = json.loads((STUDY/'input_snapshot/report_manifest.json').read_text())['reports']
by_record = {r['source_record_id']: r for r in manifest}
assert len(manifest) == len(by_record) == 200


def load(base):
    result = {}
    for reader in READERS:
        rows = [json.loads(p.read_text()) for p in (base/'supplements/reviewers'/reader/'cases').glob('*.json')]
        result[reader] = {r['report_id']: r for r in rows}
        assert all(r['report_id'] in result[reader] for r in manifest)
    return result


def qualified(row):
    # Reproduce the registered historical endpoint, and separately audit uncertainty.
    return row['evidence_sufficiency'] == 'sufficient' and row['contradiction_level'] != 'strong'


live = load(LIVE)
snapshot = load(STUDY/'input_snapshot')
out = {'server_time': time.strftime('%Y-%m-%d %H:%M:%S'), 'reports': len(manifest),
       'source_groups': len(set(r['source_group_id'] for r in manifest)),
       'original_displayed_report_eq': {}, 'current_vs_snapshot': {}, 'fixed_roi_runs': [], 'fixed_roi_aggregate': {}}
for reader in READERS:
    rows = [live[reader][r['report_id']] for r in manifest]
    out['current_vs_snapshot'][reader] = {
        'sufficiency_or_contradiction_changed': sum(
            any(live[reader][r['report_id']][k] != snapshot[reader][r['report_id']][k]
                for k in ['evidence_sufficiency', 'contradiction_level']) for r in manifest),
        'sufficient_with_unassessable_or_missing_contradiction': sum(
            q['evidence_sufficiency'] == 'sufficient' and q['contradiction_level'] not in ['none', 'weak', 'strong'] for q in rows),
        'sufficiency_values': dict(Counter(q['evidence_sufficiency'] for q in rows)),
        'contradiction_values': dict(Counter(q['contradiction_level'] for q in rows))}
    out['original_displayed_report_eq'][reader] = sum(
        r['model_prediction'] == r['label'] and qualified(live[reader][r['report_id']]) for r in manifest)
out['original_displayed_report_eq']['both_readers'] = sum(
    r['model_prediction'] == r['label'] and all(qualified(live[d][r['report_id']]) for d in READERS) for r in manifest)
confirmed = lambda row: row['evidence_sufficiency'] == 'sufficient' and row['contradiction_level'] in ['none', 'weak']
for reader in READERS:
    out['original_displayed_report_eq'][reader+'_confirmed'] = sum(
        r['model_prediction'] == r['label'] and confirmed(live[reader][r['report_id']]) for r in manifest)
out['original_displayed_report_eq']['both_readers_confirmed'] = sum(
    r['model_prediction'] == r['label'] and all(confirmed(live[d][r['report_id']]) for d in READERS) for r in manifest)

archived = json.loads((STUDY/'model_analysis/doctor_aligned_model_metrics.json').read_text())
for run in archived['runs']:
    path = Path(run['predictions'])
    blob = path.read_bytes()
    assert hashlib.sha256(blob).hexdigest() == run['predictions_sha256']
    predictions = [json.loads(line) for line in blob.splitlines()]
    assert len(predictions) == 200 and len(set(r['record_id'] for r in predictions)) == 200
    counts = Counter()
    for row in predictions:
        report = by_record[row['record_id']]
        target = CLASSES.index(report['label'])
        assert row['target'] == target
        prob = row['diagnosis_probability']
        correct = max(range(4), key=lambda i: prob[i]) == target
        counts['correct'] += int(correct)
        q = {d: qualified(live[d][report['report_id']]) for d in READERS}
        for reader in READERS:
            counts[reader] += int(correct and q[reader])
        counts['both_readers'] += int(correct and all(q.values()))
        for reader in READERS:
            counts[reader+'_confirmed'] += int(correct and confirmed(live[reader][report['report_id']]))
        counts['both_readers_confirmed'] += int(correct and all(confirmed(live[d][report['report_id']]) for d in READERS))
    out['fixed_roi_runs'].append({'variant': run['variant'], 'seed': run['seed'], 'denominator': 200,
                                  'counts': dict(counts), 'prediction_hash_verified': True})
for variant in dict.fromkeys(r['variant'] for r in archived['runs']):
    rows = [r for r in out['fixed_roi_runs'] if r['variant'] == variant]
    assert len(rows) == 3
    agg = {}
    for field in READERS+['both_readers']+[r+'_confirmed' for r in READERS]+['both_readers_confirmed']:
        values = [r['counts'][field]/200*100 for r in rows]
        agg[field] = {'mean_percent': statistics.mean(values), 'sd_percentage_points': statistics.stdev(values),
                      'counts_by_seed': [r['counts'][field] for r in rows]}
    out['fixed_roi_aggregate'][variant] = agg
print(json.dumps(out, indent=2))
