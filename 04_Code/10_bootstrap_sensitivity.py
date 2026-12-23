# -*- coding: utf-8 -*-
"""Corrected bootstrap CIs for sensitivity analyses S1, S3, S4, S6 and S7."""
import os
# --- Path configuration (override via environment variables) ---
BASE_DIR = os.environ.get('FAERS_ML_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.environ.get('FAERS_WORK_DIR', os.path.dirname(os.path.abspath(__file__)))
CASES = os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))

import numpy as np, json
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

BASE = BASE_DIR
d = np.load(BASE + '/frozen_artifacts.npz')
X = d['X']; y = d['y']; yrs = d['yrs']; FEATS = list(d['FEATS'])
keep_ids = d['keep_ids']
tr_mask = np.zeros(len(y), bool); tr_mask[d['train_idx']] = True

ICI = ['nivolumab', 'pembrolizumab', 'atezolizumab', 'ipilimumab', 'durvalumab', 'avelumab', 'cemiplimab', 'tremelimumab']
CASES = os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))
recs = [json.loads(l) for l in open(CASES, encoding='utf-8').read().splitlines()]
byid = {r['id']: r for r in recs}
def norm(s): return (s or '').lower().strip(' .')
ps_ici = np.array([int(any(dd.get('r') == '1' and any(I in norm(dd.get('m')) for I in ICI)
                            for dd in byid[rid].get('drugs', []))) for rid in keep_ids], int)

def gb():
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
        l2_regularization=1.0, class_weight='balanced', random_state=42, early_stopping=False)

def boot(yy, pp, B=2000, seed=42):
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

def run(mask=None, drop=None, random_split=False):
    idx = np.arange(len(y)) if mask is None else np.where(mask)[0]
    cols = [i for i, f in enumerate(FEATS) if not (drop and f in drop)]
    Xv = X[idx][:, cols]; yv = y[idx]
    if random_split:
        rng = np.random.default_rng(42)
        trv = rng.random(len(idx)) < (tr_mask.sum() / len(y))
    else:
        trv = yrs[idx] <= 2022
    tev = ~trv
    m = gb(); m.fit(Xv[trv], yv[trv]); p = m.predict_proba(Xv[tev])[:, 1]
    return {'n': int(len(idx)), 'train_n': int(trv.sum()), 'test_n': int(tev.sum()),
            'test_pos': int(yv[tev].sum()), 'roc_auc': boot(yv[tev], p)}

out = {'note': 'direct bootstrap (roc_auc_score on resampled pairs), frozen main labels, seed 42, B=2000'}
out['S1_primary_suspect_ICI'] = run(mask=(ps_ici == 1))
out['S3_random_split'] = run(random_split=True)
out['S4_drop_complexity_features'] = run(drop=('n_ae', 'n_drugs'))
out['S6_drop_year'] = run(drop=('year',))
out['S7_drop_year_complexity'] = run(drop=('year', 'n_ae', 'n_drugs'))
json.dump(out, open(BASE + '/sensitivity_bootstrap_corrected.json', 'w', encoding='utf-8'), indent=2)
for k, v in out.items():
    if k != 'note':
        print(k, v['test_pos'], v['roc_auc'], flush=True)
