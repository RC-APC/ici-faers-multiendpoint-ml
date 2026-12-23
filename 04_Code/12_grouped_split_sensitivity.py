# -*- coding: utf-8 -*-
"""Strict temporal duplicate-number-grouped sensitivity split (S5b)."""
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
AGE_MEDIAN = 64.0
ISM = ['azathioprine', 'mycophenolate', 'tacrolimus', 'cyclosporine', 'leflunomide', 'sulfasalazine', 'hydroxychloroquine', 'infliximab', 'adalimumab', 'etanercept', 'tocilizumab', 'ustekinumab', 'vedolizumab', 'natalizumab', 'sirolimus']
CHRONIC = ['rheumatoid arthritis', 'systemic lupus', 'asthma', 'chronic obstructive', 'psoriasis', 'ankylosing spondylitis', 'polymyalgia', 'transplant', 'adrenal insufficiency', 'multiple sclerosis', 'giant cell arteritis', 'sarcoidosis', 'autoimmune hepatitis', 'dermatomyositis', 'polymyositis']
CANCER = ['cancer', 'carcinoma', 'melanoma', 'lymphoma', 'tumor', 'tumour', 'neoplasm']

def norm(s): return (s or '').lower().strip(' .')
def dupnum(r):
    rd = r.get('rdup')
    if isinstance(rd, dict): return rd.get('duplicatenumb')
    if isinstance(rd, list):
        for it in rd:
            if isinstance(it, dict) and it.get('duplicatenumb'): return it['duplicatenumb']
    return None
def year(r):
    d = str(r.get('date') or '2019')
    try: return int(d[:4])
    except Exception: return 2019

def build(recs):
    rows = []
    for r in recs:
        drugs = r.get('drugs', []); meds = [norm(d.get('m')) for d in drugs]; inds = [norm(d.get('i')) for d in drugs]
        aes = [norm(a) for a in r.get('ae', [])]
        hg = any(any(g in m for g in GC) for m in meds)
        chronic = (any(any(s in m for s in ISM) for m in meds) or any(any(t in i for t in CHRONIC) for i in inds))
        grp = 'A' if not hg else ('C' if chronic else 'B')
        _araw = r.get('age_years')
        try:
            _age = float(_araw) if _araw not in (None, '') else None
        except (TypeError, ValueError):
            _age = None
        if _age is None or _age <= 0 or _age > 120:
            _age = AGE_MEDIAN; _age_miss = 1
        else:
            _age_miss = 0
        feat = {'sex_male': int(r.get('sex') == '1'), 'sex_female': int(r.get('sex') == '2'), 'year': year(r),
                'n_ae': min(len(aes), 30), 'n_drugs': min(len(meds), 40), 'group_B': int(grp == 'B'), 'group_C': int(grp == 'C'),
                'any_immunosupp': int(any(any(s in m for s in ISM) for m in meds)),
                'ind_chronic_immune': int(any(any(t in i for t in CHRONIC) for i in inds)),
                'ind_cancer': int(any(any(t in i for t in CANCER) for i in inds)),
                'age_years':round(_age,2),'age_missing':_age_miss}
        for g in GC: feat['gc_' + g] = int(any(g in m for m in meds))
        for I in ICI: feat['ici_' + I] = int(any(I in m for m in meds))
        y = int(any('drug ineffective' in a for a in aes))
        rows.append({'feat': feat, 'y': y, 'yr': year(r), 'id': r['id'], 'dn': dupnum(r)})
    FEATS = list(rows[0]['feat'].keys())
    X = np.array([[r['feat'][f] for f in FEATS] for r in rows], float)
    y = np.array([r['y'] for r in rows], int); yrs = np.array([r['yr'] for r in rows])
    return X, y, yrs, FEATS, rows

def gb():
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
        l2_regularization=1.0, class_weight='balanced', random_state=42, early_stopping=False)

def boot_direct(yy, pp, B=2000, seed=42):
    yy = np.asarray(yy, int); pp = np.asarray(pp, float)
    pi = np.where(yy == 1)[0]; ni = np.where(yy == 0)[0]
    rng = np.random.default_rng(seed); out = np.empty(B)
    for b in range(B):
        idx = np.concatenate([rng.choice(pi, len(pi), True), rng.choice(ni, len(ni), True)])
        out[b] = roc_auc_score(yy[idx], pp[idx])
    return {'point': round(float(roc_auc_score(yy, pp)), 4),
            'lo': round(float(np.percentile(out, 2.5)), 4),
            'hi': round(float(np.percentile(out, 97.5)), 4),
            'n_boot': B, 'n_pos': int(yy.sum()), 'n_neg': int((yy == 0).sum())}

recs = [json.loads(l) for l in open(CASES, encoding='utf-8').read().splitlines()]
X, y, yrs, FEATS, rows = build(recs)

# ---- existing undeduplicated row-level split (S5, descriptive/optimistic) ----
tr_row = yrs <= 2022; te_row = ~tr_row
m = gb(); m.fit(X[tr_row], y[tr_row]); p = m.predict_proba(X[te_row])[:, 1]
a_row = boot_direct(y[te_row], p)

# ---- S5b: strict temporal duplicate-number-grouped split ----
groups = collections.defaultdict(list)
for i, r in enumerate(rows):
    key = ('dn', str(r['dn'])) if r['dn'] else ('id', str(r['id']))
    groups[key].append(i)

train_idx, test_idx, excluded_groups = [], [], 0
excluded_records = 0
for key, idx in groups.items():
    gy = yrs[idx]
    if gy.max() <= 2022:
        train_idx.extend(idx)
    elif gy.min() >= 2023:
        test_idx.extend(idx)
    else:
        excluded_groups += 1
        excluded_records += len(idx)

train_idx = np.array(sorted(train_idx)); test_idx = np.array(sorted(test_idx))
m2 = gb(); m2.fit(X[train_idx], y[train_idx]); p2 = m2.predict_proba(X[test_idx])[:, 1]
a_grp = boot_direct(y[test_idx], p2)

tr_dn = {rows[i]['dn'] for i in train_idx if rows[i]['dn']}
te_dn = {rows[i]['dn'] for i in test_idx if rows[i]['dn']}

out = {
    'S5_row_level_split': a_row,
    'S5_group_aware_split': a_grp,
    'group_rule': 'train: all reports <=2022; test: all reports >=2023; straddling groups excluded',
    'group_train_n': int(len(train_idx)), 'group_test_n': int(len(test_idx)),
    'group_train_pos': int(y[train_idx].sum()), 'group_test_pos': int(y[test_idx].sum()),
    'n_groups_total': len(groups),
    'n_groups_excluded_straddling': int(excluded_groups),
    'n_records_excluded_straddling': int(excluded_records),
    'shared_dupnum_after_group_split': len(tr_dn & te_dn),
    'n_undeduplicated': int(len(y)),
    'note': ('S5b is a strict temporal duplicate-number-grouped sensitivity analysis on the '
             'undeduplicated 98,012-report extract: a group enters train only if all its reports '
             'are dated <=2022 and test only if all are >=2023; groups spanning the boundary are excluded.')
}
json.dump(out, open(os.path.join(WORK_DIR, 'audit_s5_group_split.json'), 'w', encoding='utf-8'), indent=2)
print(json.dumps(out, indent=1))
