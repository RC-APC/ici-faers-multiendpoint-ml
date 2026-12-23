# -*- coding: utf-8 -*-
"""Reporter-controlled-feature-free primary-endpoint variants and paired bootstrap."""
import json, os, pickle
import numpy as np
from scipy.special import logit, expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

PKG = os.environ.get('FAERS_ML_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FZ = np.load(PKG + '/04_Code/frozen_artifacts.npz', allow_pickle=True)
X = FZ['X']; y = FZ['y'].astype(int); FEATS = list(FZ['FEATS'])
tr = FZ['train_idx']; te = FZ['test_idx']
PRIMARY_P_RAW = FZ['p_raw']
SEED = 42; B = 2000

def make_gb():
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08,
        max_leaf_nodes=15, l2_regularization=1.0, class_weight='balanced',
        random_state=SEED, early_stopping=False)

def boot_pair(y, p0, p1, B=B, seed=SEED):
    """Paired stratified bootstrap of AUC(clean) - AUC(full), correct resampling."""
    y = np.asarray(y, int); p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    rng = np.random.default_rng(seed)
    d = np.empty(B)
    for b in range(B):
        idx = np.concatenate([rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)])
        d[b] = roc_auc_score(y[idx], p1[idx]) - roc_auc_score(y[idx], p0[idx])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {'delta': round(float(roc_auc_score(y, p1) - roc_auc_score(y, p0)), 4),
            'lo': round(float(lo), 4), 'hi': round(float(hi), 4),
            'P_delta_lt_0': round(float((d < 0).mean()), 4), 'n_boot': B}

def boot_auc(y, p, B=B, seed=SEED):
    y = np.asarray(y, int); p = np.asarray(p, float)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    rng = np.random.default_rng(seed); v = np.empty(B)
    for b in range(B):
        idx = np.concatenate([rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)])
        v[b] = roc_auc_score(y[idx], p[idx])
    lo, hi = np.percentile(v, [2.5, 97.5])
    return {'point': round(float(roc_auc_score(y, p)), 4),
            'lo': round(float(lo), 4), 'hi': round(float(hi), 4), 'n_boot': B}

def platt_fit_apply(Xtr, ytr, ptr):
    """5-fold OOF Platt on logit, same specification as frozen calibration pipeline."""
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = np.empty(len(ytr))
    for it, iv in skf.split(Xtr, ytr):
        g = make_gb(); g.fit(Xtr[it], ytr[it])
        oof[iv] = g.predict_proba(Xtr[iv])[:, 1]
    l = logit(np.clip(oof, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    cal = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000).fit(l, ytr)
    a, b_ = float(cal.coef_[0, 0]), float(cal.intercept_[0])
    return a, b_, oof

def apply_platt(p, a, b_):
    return expit(a * logit(np.clip(p, 1e-6, 1 - 1e-6)) + b_)

VARIANTS = {
    'M0_full_28': [],
    'M1_drop_n_ae_27': ['n_ae'],
    'M2_drop_n_ae_n_drugs_26': ['n_ae', 'n_drugs'],
    'M3_patient_prescription_only_25': ['n_ae', 'n_drugs', 'year'],
    'M1b_drop_n_drugs_only_27': ['n_drugs'],
    'M1c_drop_year_only_27': ['year'],
}
assert set(FEATS) >= {'n_ae', 'n_drugs', 'year'}
# strata A/B/C from frozen features (group_B, group_C)
gB = X[:, FEATS.index('group_B')]; gC = X[:, FEATS.index('group_C')]
grp = np.where(gC > 0.5, 'C', np.where(gB > 0.5, 'B', 'A'))

out = {'analysis': 'reporting-free model ablation (primary endpoint drug_ineffective)',
       'source': '04_Code/frozen_artifacts.npz (identical snapshot/split/label)',
       'n_train': int(len(tr)), 'n_test': int(len(te)), 'n_test_pos': int(y[te].sum()),
       'seed': SEED, 'boot_B': B, 'variants': {}}

frozen = {}
for name, drops in VARIANTS.items():
    cols = [i for i, f in enumerate(FEATS) if f not in drops]
    keep_names = [FEATS[i] for i in cols]
    gb = make_gb(); gb.fit(X[tr][:, cols], y[tr])
    p = gb.predict_proba(X[te][:, cols])[:, 1]
    a, b_, _ = platt_fit_apply(X[tr][:, cols], y[tr], p[tr])
    pc = apply_platt(p, a, b_)
    auc = boot_auc(y[te], p)
    entry = {'dropped': drops, 'n_features': len(cols), 'features': keep_names,
             'roc_auc': auc, 'pr_auc': round(float(average_precision_score(y[te], p)), 4),
             'platt': {'a': round(a, 4), 'b': round(b_, 4),
                       'brier_raw': round(float(brier_score_loss(y[te], p)), 4),
                       'brier_platt': round(float(brier_score_loss(y[te], pc)), 4)},
             'strata_auc': {g: boot_auc(y[te][grp[te] == g], p[grp[te] == g], B=500)
                            for g in 'ABC'}}
    out['variants'][name] = entry
    frozen[name] = (gb, cols, a, b_)
    print(name, 'AUC', auc, 'PR', entry['pr_auc'], 'Brier(platt)', entry['platt']['brier_platt'], flush=True)

p0 = frozen['M0_full_28'][0].predict_proba(X[te][:, frozen['M0_full_28'][1]])[:, 1]
assert np.max(np.abs(p0 - PRIMARY_P_RAW)) < 1e-12, 'M0 must match frozen model'
for name in VARIANTS:
    p = frozen[name][0].predict_proba(X[te][:, frozen[name][1]])[:, 1]
    out['variants'][name]['delta_vs_M0'] = boot_pair(y[te], PRIMARY_P_RAW, p)

# H1-like B vs A delta for the clean models
for name in ['M0_full_28', 'M1_drop_n_ae_27', 'M2_drop_n_ae_n_drugs_26', 'M3_patient_prescription_only_25']:
    gb, cols, _, _ = frozen[name]
    p = gb.predict_proba(X[te][:, cols])[:, 1]
    mA = grp[te] == 'A'; mB = grp[te] == 'B'
    pos = np.where(y[te] == 1)[0]; neg = np.where(y[te] == 0)[0]
    rng = np.random.default_rng(SEED); d = np.empty(B)
    for b in range(B):
        idx = np.concatenate([rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)])
        d[b] = roc_auc_score(y[te][idx][mB[idx]], p[idx][mB[idx]]) - roc_auc_score(y[te][idx][mA[idx]], p[idx][mA[idx]])
    lo, hi = np.percentile(d, [2.5, 97.5])
    out['variants'][name]['H1_B_minus_A'] = {'delta': round(float(roc_auc_score(y[te][mB], p[mB]) - roc_auc_score(y[te][mA], p[mA])), 4),
                                             'lo': round(float(lo), 4), 'hi': round(float(hi), 4)}

os.makedirs(PKG + '/03_Statistics_JSON', exist_ok=True)
with open(PKG + '/03_Statistics_JSON/reporting_free_model_results.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# Deployable clean models (M1, M2, M3)
scoring = PKG + '/04_Code/Scoring'
for name, fname in [('M1_drop_n_ae_27', 'model_no_n_ae.pkl'),
                    ('M2_drop_n_ae_n_drugs_26', 'model_reporting_free.pkl'),
                    ('M3_patient_prescription_only_25', 'model_patient_prescription_only.pkl')]:
    gb, cols, a, b_ = frozen[name]
    bundle = {'variant': name, 'model': gb, 'features': [FEATS[i] for i in cols],
              'platt_a': a, 'platt_b': b_, 'seed': SEED,
              'test_auc': out['variants'][name]['roc_auc']['point'],
              'data_sha256': 'e4f6c2a115442fc3c76bcacd20351855e3799e0fea06e4fddaa59bccfcb3ed38'}
    with open(scoring + '/' + fname, 'wb') as f:
        pickle.dump(bundle, f)
    print('saved', fname, flush=True)
print('DONE')
