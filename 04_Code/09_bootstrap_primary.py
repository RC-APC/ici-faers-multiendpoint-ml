# -*- coding: utf-8 -*-
"""Stratified percentile bootstrap CIs for the 11 endpoint AUCs, primary PR-AUC and H1 ΔAUC."""
import os
# --- Path configuration (override via environment variables) ---
BASE_DIR = os.environ.get('FAERS_ML_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.environ.get('FAERS_WORK_DIR', os.path.dirname(os.path.abspath(__file__)))
CASES = os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))

import numpy as np, json, hashlib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

BASE = BASE_DIR
d = np.load(BASE + '/frozen_artifacts.npz')
X, y, tr, te = d['X'], d['y'], d['train_idx'], d['test_idx']
FEATS = list(d['FEATS'])
B, SEED = 2000, 42

# grp reconstruction: group features are columns in X
gi_B, gi_C = FEATS.index('group_B'), FEATS.index('group_C')
grp = np.where(X[:, gi_C] == 1, 'C', np.where(X[:, gi_B] == 1, 'B', 'A'))
yrs = d['yrs']

# endpoint definitions (must match confirmatory_analysis.py)
def col(name): return FEATS.index(name)
ENDPOINTS = {
 'drug_ineffective': 'efficacy', 'disease_progression': 'efficacy',
 'neoplasm_progression': 'efficacy', 'ir_colitis': 'irae',
 'ir_pneumonitis': 'irae', 'ir_hepatitis': 'irae', 'ir_thyroiditis': 'irae',
 'infection': 'toxicity', 'hyperglycemia': 'toxicity',
 'adrenal_insufficiency': 'toxicity', 'death': 'reference',
}

def make_gb():
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08,
        max_leaf_nodes=15, l2_regularization=1.0, class_weight='balanced',
        random_state=SEED, early_stopping=False)

def bootstrap_auc(y, p, B=B, seed=SEED):
    """Stratified percentile bootstrap of test-set AUC, frozen predictions.
    Correct method: recompute roc_auc_score on each resampled (y,p) pair."""
    y = np.asarray(y, int); p = np.asarray(p, float)
    pi = np.where(y == 1)[0]; ni = np.where(y == 0)[0]
    if min(len(pi), len(ni)) < 5: return None
    rng = np.random.default_rng(seed)
    out = np.empty(B, float)
    for b in range(B):
        ip = rng.choice(pi, len(pi), True); inn = rng.choice(ni, len(ni), True)
        idx = np.concatenate([ip, inn])
        out[b] = roc_auc_score(y[idx], p[idx])
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {'point': round(float(roc_auc_score(y, p)), 4),
            'lo': round(float(lo), 4), 'hi': round(float(hi), 4),
            'n_boot': B, 'n_pos': int(len(pi)), 'n_neg': int(len(ni))}

def bootstrap_delta_auc(y, p, mA, mB, B=B, seed=SEED):
    """Independent-strata stratified bootstrap of AUC(B)-AUC(A).
    Correct method: recompute AUC from resampled pairs within each stratum."""
    y = np.asarray(y, int); p = np.asarray(p, float)
    mA = np.asarray(mA, bool); mB = np.asarray(mB, bool)
    yA, pA = y[mA], p[mA]; yB, pB = y[mB], p[mB]
    aP, aN = np.where(yA == 1)[0], np.where(yA == 0)[0]
    bP, bN = np.where(yB == 1)[0], np.where(yB == 0)[0]
    if min(len(aP), len(aN), len(bP), len(bN)) < 5: return None
    rng = np.random.default_rng(seed)
    out = np.empty(B, float)
    for b in range(B):
        ia = np.concatenate([rng.choice(aP, len(aP), True), rng.choice(aN, len(aN), True)])
        ib = np.concatenate([rng.choice(bP, len(bP), True), rng.choice(bN, len(bN), True)])
        out[b] = roc_auc_score(yB[ib], pB[ib]) - roc_auc_score(yA[ia], pA[ia])
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {'auc_A': round(float(roc_auc_score(yA, pA)), 4),
            'auc_B': round(float(roc_auc_score(yB, pB)), 4),
            'delta': round(float(roc_auc_score(yB, pB) - roc_auc_score(yA, pA)), 4),
            'lo': round(float(lo), 4), 'hi': round(float(hi), 4),
            'prop_delta_ge_0_05': round(float((out >= 0.05).mean()), 4),
            'n_A_pos': int(yA.sum()), 'n_B_pos': int(yB.sum())}

# Recompute per-endpoint point predictions from frozen features
# Use the same AE-presence encoding as confirmatory build: endpoints are stored as
# columns? No -- only 26 feature cols, endpoints not saved. Need AE strings.
# Instead: load the original JSONL and rebuild endpoint y vectors keyed to keep order.
import collections
CASES = os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))
def norm(s): return (s or '').lower().strip(' .')
recs = [json.loads(l) for l in open(CASES, encoding='utf-8').read().splitlines()]
byid = {r['id']: r for r in recs}
keep_ids = d['keep_ids']
assert set(keep_ids).issubset(set(byid.keys())), 'keep_ids must be subset of raw ids'

def hit(aes, terms):
    return any(any(t in a for t in terms) for a in aes)
TERMS = {
 'drug_ineffective': ['drug ineffective'], 'disease_progression': ['disease progression'],
 'neoplasm_progression': ['malignant neoplasm progression'],
 'ir_colitis': ['colitis', 'immune-mediated colitis'],
 'ir_pneumonitis': ['pneumonitis', 'immune-mediated pneumonitis'],
 'ir_hepatitis': ['hepatitis', 'immune-mediated hepatitis'],
 'ir_thyroiditis': ['thyroiditis', 'hypothyroidism', 'hyperthyroidism'],
 'infection': ['sepsis','septic shock','pneumonia','opportunistic infection',
               'respiratory tract infection','urinary tract infection','fungal infection'],
 'hyperglycemia': ['hyperglycaemia','hyperglycemia','blood glucose increased','diabetes mellitus'],
 'adrenal_insufficiency': ['adrenal insufficiency','addisonian crisis'], 'death': None,
}
Y = {}
for ep, terms in TERMS.items():
    vals = []
    for rid in keep_ids:
        aes = [norm(a) for a in byid[rid].get('ae', [])]
        vals.append(int(any(a == 'death' for a in aes)) if terms is None else int(hit(aes, terms)))
    Y[ep] = np.array(vals, int)

out = {'analysis':'stratified percentile bootstrap','bootstrap_method':
       'stratified percentile bootstrap; roc_auc_score recomputed on each resampled (y,p) pair; '
       'predictions frozen; B=2000; seed=42','B':B,'seed':SEED,'endpoints':{},'h1':{}}

for ep, fam in ENDPOINTS.items():
    yy = Y[ep]
    if yy.sum() < 50: continue
    m = make_gb(); m.fit(X[tr], yy[tr]); p = m.predict_proba(X[te])[:, 1]
    entry = {'family':fam, 'n_positive':int(yy.sum()), 'roc_auc': bootstrap_auc(yy[te], p)}
    for g in 'ABC':
        mg = (grp[te] == g)
        entry.setdefault('stratified', {})[g] = (bootstrap_auc(yy[te][mg], p[mg])
            if yy[te][mg].sum() >= 15 else None)
    out['endpoints'][ep] = entry
    o = entry['roc_auc']
    print(f"{ep:24s} AUC={o['point']:.4f} [{o['lo']:.4f}-{o['hi']:.4f}]", flush=True)

# H1: B vs A on primary endpoint
yy = Y['drug_ineffective']
m = make_gb(); m.fit(X[tr], yy[tr]); p = m.predict_proba(X[te])[:, 1]
mA, mB = grp[te] == 'A', grp[te] == 'B'
out['h1'] = bootstrap_delta_auc(yy[te], p, mA, mB)
# verdict per frozen decision rule
h1 = out['h1']
if h1['lo'] > 0:
    h1['verdict'] = 'SUPPORTED (CI lower bound > 0); >=0.05 magnitude ' + (
        'supported' if h1['lo'] >= 0.05 else 'NOT established')
else:
    h1['verdict'] = 'NOT SUPPORTED: descriptive comparison'
print('H1', h1, flush=True)

json.dump(out, open(BASE + '/bootstrap_corrected.json', 'w', encoding='utf-8'),
          indent=2, ensure_ascii=False)
print('SAVED', BASE + '/bootstrap_corrected.json', flush=True)
