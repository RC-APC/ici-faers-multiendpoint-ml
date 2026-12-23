# -*- coding: utf-8 -*-
"""Report-identifier uniqueness and cross-period overlap audit."""
import os
# --- Path configuration (override via environment variables) ---
BASE_DIR = os.environ.get('FAERS_ML_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.environ.get('FAERS_WORK_DIR', os.path.dirname(os.path.abspath(__file__)))
CASES = os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))

import json, collections
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

CASES = os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))
GC = ['dexamethasone', 'prednisone', 'prednisolone', 'methylprednisolone', 'hydrocortisone', 'cortisone', 'betamethasone', 'deflazacort']
ICI = ['nivolumab', 'pembrolizumab', 'atezolizumab', 'ipilimumab', 'durvalumab', 'avelumab', 'cemiplimab', 'tremelimumab']
ISM = ['azathioprine', 'mycophenolate', 'tacrolimus', 'cyclosporine', 'leflunomide', 'sulfasalazine', 'hydroxychloroquine', 'infliximab', 'adalimumab', 'etanercept', 'tocilizumab', 'ustekinumab', 'vedolizumab', 'natalizumab', 'sirolimus']
CHRONIC = ['rheumatoid arthritis', 'systemic lupus', 'asthma', 'chronic obstructive', 'psoriasis', 'ankylosing spondylitis', 'polymyalgia', 'transplant', 'adrenal insufficiency', 'multiple sclerosis', 'giant cell arteritis', 'sarcoidosis', 'autoimmune hepatitis', 'dermatomyositis', 'polymyositis']
def norm(s): return (s or '').lower().strip(' .')
def get_dn(r):
    rd = r.get('rdup')
    if isinstance(rd, dict): return rd.get('duplicatenumb')
    if isinstance(rd, list):
        for it in rd:
            if isinstance(it, dict) and it.get('duplicatenumb'): return it['duplicatenumb']
    return None
def year_of(r): return int((r.get('date') or '2019')[:4])

recs = [json.loads(l) for l in open(CASES, encoding='utf-8').read().splitlines()]
byid = {r['id']: r for r in recs}

id_counts = collections.Counter(r['id'] for r in recs)
dup_ids = {k: v for k, v in id_counts.items() if v > 1}

dn_groups = collections.defaultdict(list)
no_dn = []
for r in recs:
    dn = get_dn(r)
    if dn: dn_groups[dn].append(r)
    else: no_dn.append(r)
dn_multi_id = {dn: rs for dn, rs in dn_groups.items() if len({r['id'] for r in rs}) > 1}

keep_ids = set()
for r in no_dn: keep_ids.add(r['id'])
for dn, rs in dn_groups.items():
    keep_ids.add(max(rs, key=lambda x: int(x.get('v') or 1))['id'])
kept = [byid[i] for i in keep_ids]
kept_id_counts = collections.Counter(r['id'] for r in kept)
kept_dup_ids = {k: v for k, v in kept_id_counts.items() if v > 1}

id_years = collections.defaultdict(set)
for r in kept:
    id_years[r['id']].add('train' if year_of(r) <= 2022 else 'test')
id_straddle = {k: v for k, v in id_years.items() if len(v) > 1}
dn_years_raw = collections.defaultdict(set)
for dn, rs in dn_groups.items():
    for r in rs:
        dn_years_raw[dn].add('train' if year_of(r) <= 2022 else 'test')
dn_straddle_raw = {dn: v for dn, v in dn_years_raw.items() if len(v) > 1}

report = {
    'note': 'Report-identifier (safetyreportid) audit. openFDA exposes no patient-level case identifier.',
    'raw_records': len(recs),
    'raw_unique_reportids': len(id_counts),
    'raw_reportids_with_multiple_records': len(dup_ids),
    'duplicatenumb_groups': len(dn_groups),
    'records_with_duplicatenumb': sum(len(v) for v in dn_groups.values()),
    'records_without_duplicatenumb': len(no_dn),
    'duplicatenumb_groups_with_multiple_reportids': len(dn_multi_id),
    'dedup_kept_reports': len(kept),
    'dedup_unique_reportids': len(kept_id_counts),
    'dedup_reportids_appearing_twice': len(kept_dup_ids),
    'reportids_spanning_train_test_after_dedup': len(id_straddle),
    'duplicatenumb_groups_spanning_train_test_raw': len(dn_straddle_raw),
    'train_n_dedup': sum(1 for r in kept if year_of(r) <= 2022),
    'test_n_dedup': sum(1 for r in kept if year_of(r) >= 2023),
}
print(json.dumps(report, indent=2, ensure_ascii=False))

def feat_of(r):
    drugs = r.get('drugs', []); meds = [norm(d.get('m')) for d in drugs]; inds = [norm(d.get('i')) for d in drugs]
    aes = [norm(a) for a in r.get('ae', [])]
    hg = any(any(g in m for g in GC) for m in meds)
    chronic = (any(any(s in m for s in ISM) for m in meds) or any(any(t in i for t in CHRONIC) for i in inds))
    grp = 'A' if not hg else ('C' if chronic else 'B')
    f = {'sex_male': int(r.get('sex') == '1'), 'sex_female': int(r.get('sex') == '2'),
         'year': year_of(r), 'n_ae': min(len(aes), 30), 'n_drugs': min(len(meds), 40),
         'group_B': int(grp == 'B'), 'group_C': int(grp == 'C'),
         'any_immunosupp': int(any(any(s in m for s in ISM) for m in meds)),
         'ind_chronic_immune': int(any(any(t in i for t in CHRONIC) for i in inds)),
         'ind_cancer': int(any(any(t in i for t in ['cancer', 'carcinoma', 'melanoma', 'lymphoma', 'tumor', 'tumour', 'neoplasm']) for i in inds))}
    for g in GC: f['gc_' + g] = int(any(g in m for m in meds))
    for I in ICI: f['ici_' + I] = int(any(I in m for m in meds))
    y = int(any('drug ineffective' in a for a in aes))
    return f, y

fs = []; ys = []
for r in kept:
    f, y = feat_of(r); fs.append(f); ys.append(y)
keys = list(fs[0].keys())
X = np.array([[f[k] for k in keys] for f in fs], float); y = np.array(ys, int)
yr = np.array([year_of(r) for r in kept])
tr = yr <= 2022; te = ~tr
mdl = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15, l2_regularization=1.0, class_weight='balanced', random_state=42, early_stopping=False)
mdl.fit(X[tr], y[tr]); pd_ = mdl.predict_proba(X[te])[:, 1]
report['primary_dedup_test_auc'] = round(float(roc_auc_score(y[te], pd_)), 4)
report['primary_dedup_test_n'] = int(te.sum())

json.dump(report, open(os.path.join(BASE_DIR, '17_reportid_split_audit.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print('\nSAVED 17_reportid_split_audit.json')
