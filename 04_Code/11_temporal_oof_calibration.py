# -*- coding: utf-8 -*-
"""Training-only S2 threshold and exploratory time-ordered out-of-fold calibration."""
import os
# --- Path configuration (override via environment variables) ---
BASE_DIR = os.environ.get('FAERS_ML_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.environ.get('FAERS_WORK_DIR', os.path.dirname(os.path.abspath(__file__)))
CASES = os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))

import numpy as np, json
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from scipy.special import expit, logit

BASE = BASE_DIR
d = np.load(BASE + '/frozen_artifacts.npz')
X = d['X']; y = d['y']; yrs = d['yrs']; FEATS = list(d['FEATS'])
tr = np.zeros(len(y), bool); tr[d['train_idx']] = True
te = np.zeros(len(y), bool); te[d['test_idx']] = True
NAE = X[:, FEATS.index('n_ae')]

def make_gb():
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08,
        max_leaf_nodes=15, l2_regularization=1.0, class_weight='balanced',
        random_state=42, early_stopping=False)

def boot_auc(yy, pp, B=2000, seed=42):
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

# ---- (1) S2 training-only threshold, frozen main labels ----
thr_train = float(np.percentile(NAE[tr], 95))
sub = NAE <= thr_train
tr2 = tr & sub; te2 = te & sub
m = make_gb(); m.fit(X[tr2], y[tr2]); p = m.predict_proba(X[te2])[:, 1]
res2 = {'threshold_definition': '95th percentile of n_ae computed on TRAINING reports only',
        'label_definition': 'frozen main-analysis y (substring match: drug ineffective in any AE term)',
        'threshold_value': thr_train,
        'train_n': int(tr2.sum()), 'test_n': int(te2.sum()), 'test_pos': int(y[te2].sum()),
        'roc_auc': boot_auc(y[te2], p)}
json.dump(res2, open(BASE + '/s2_train_threshold.json', 'w', encoding='utf-8'), indent=2)
print('S2 train-threshold', json.dumps(res2), flush=True)

# ---- (2) time-ordered OOF calibration (exploratory), frozen main labels ----
early = yrs <= 2020; late = (yrs >= 2021) & (yrs <= 2022)
m2 = make_gb(); m2.fit(X[early], y[early]); p_late = m2.predict_proba(X[late])[:, 1]
p_test = d['p_raw']
pl_t = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000)
pl_t.fit(logit(np.clip(p_late, 1e-6, 1 - 1e-6)).reshape(-1, 1), y[late])
p_cal_t = pl_t.predict_proba(logit(np.clip(p_test, 1e-6, 1 - 1e-6)).reshape(-1, 1))[:, 1]
co, ic = float(d['platt_coef'][0]), float(d['platt_intercept'][0])
p_cal_p = expit(co * logit(np.clip(p_test, 1e-6, 1 - 1e-6)) + ic)
yt = y[te]

def cal_stats(pc):
    br = brier_score_loss(yt, pc)
    Xl = logit(np.clip(pc, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000).fit(Xl, yt)
    return {'brier': round(float(br), 5), 'slope': round(float(lr.coef_[0][0]), 4),
            'mean_pred': round(float(pc.mean()), 4)}

res3 = {'design': 'exploratory; calibrator fitted on forward-chained 2019-2020 -> 2021-2022 OOF predictions, applied to frozen 2023-2026 test predictions',
        'label_definition': 'frozen main-analysis y (all calibration metrics use the same y)',
        'primary_random_oof_calibrator': {'coef': co, 'intercept': ic, 'test': cal_stats(p_cal_p)},
        'temporal_oof_calibrator': {'coef': float(pl_t.coef_[0][0]), 'intercept': float(pl_t.intercept_[0]), 'test': cal_stats(p_cal_t)},
        'test_prevalence': round(float(yt.mean()), 4), 'n_test': int(len(yt))}
json.dump(res3, open(BASE + '/temporal_oof_calibration.json', 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print('TEMPORAL OOF', json.dumps(res3, ensure_ascii=False), flush=True)
