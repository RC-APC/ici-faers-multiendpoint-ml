# -*- coding: utf-8 -*-
"""Timing-band discrimination and high/low risk separation."""
import os, json, math, collections
import numpy as np
from sklearn.metrics import roc_auc_score

PKG = os.environ.get("FAERS_ML_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = PKG + "/03_Statistics_JSON/timing_model_performance.json"
BANDS = [('<=30d', -30, 30), ('31-90d', 31, 90), ('91-365d', 91, 365), ('>365d', 366, 10**9)]
B, SEED = 500, 42

d = np.load(PKG + "/04_Code/exact_endpoint_artifacts.npz", allow_pickle=True)
fz = np.load(PKG + "/04_Code/frozen_artifacts.npz", allow_pickle=True)
ends = [str(x) for x in d["endpoints"]]
Yall = d["Y"]; Pall = d["pred_test"]; te = d["test_idx"]
keep = fz["keep_ids"]; yrs = fz["yrs"]
tf = {}
for line in open(PKG + "/07_Analytic_Data/report_time_fields.jsonl", encoding="utf-8"):
    o = json.loads(line); tf[str(o["id"])] = o.get("ttr_days")
ids = [str(keep[i]) for i in te]
t = np.array([tf.get(i) for i in ids], dtype=float)
valid = (~np.isnan(t)) & (t >= -30) & (t <= 3650)
early = (t >= -30) & (t <= 90)
late = (t > 90) & (t <= 3650)

def auc_ci(y, p, rng):
    y = np.asarray(y, int); p = np.asarray(p, float)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    if min(len(pos), len(neg)) < 2: return None, None
    vals = np.empty(B)
    for b in range(B):
        idx = np.concatenate([rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)])
        vals[b] = roc_auc_score(y[idx], p[idx])
    return [round(float(roc_auc_score(y, p)), 4), round(float(np.quantile(vals, .025)), 4),
            round(float(np.quantile(vals, .975)), 4)], vals

def wilson(k, n, z=1.96):
    if n == 0: return [0.0, 0.0]
    ph = k/n; d = 1 + z*z/n; c = (ph + z*z/(2*n))/d
    h = z*math.sqrt(ph*(1-ph)/n + z*z/(4*n*n))/d
    return [round(max(0, c-h), 4), round(min(1, c+h), 4)]

def rr_ci(k1, n1, k0, n0):
    if min(k1, k0) == 0 or min(n1, n0) == 0: return None
    p1, p0 = k1/n1, k0/n0; se = math.sqrt(1/k1 - 1/n1 + 1/k0 - 1/n0); rr = p1/p0
    return [round(rr, 3), round(rr*math.exp(-1.96*se), 3), round(rr*math.exp(1.96*se), 3)]

def separation(y, p):
    y = np.asarray(y, int); p = np.asarray(p, float)
    n = len(y); q = max(1, n//4); order = np.argsort(p)
    kl = int(y[order[:q]].sum()); kh = int(y[order[-q:]].sum())
    return {'n': n, 'pos': int(y.sum()), 'quartile_n': q,
            'high_pos': kh, 'high_rate': round(kh/q, 4), 'high_ci': wilson(kh, q),
            'low_pos': kl, 'low_rate': round(kl/q, 4), 'low_ci': wilson(kl, q),
            'high_vs_low_rr': rr_ci(kh, q, kl, q)}

res = {'definition': ('Exact MedDRA PT endpoint labels; frozen test-set predictions, no retraining. ttr = receivedate - '
                      'earliest ICI drugstartdate. High/low risk = top/bottom quartile of predicted probability within each '
                      'timing group. Descriptive ranking contrast, NOT calibrated absolute risk or patient-level prediction.'),
       'n_test': int(len(ids)), 'n_valid_timing': int(valid.sum()),
       'n_early_le90': int(early.sum()), 'n_late_gt90': int(late.sum()),
       'bootstrap': {'B': B, 'seed': SEED, 'method': 'stratified percentile bootstrap of AUC on frozen predictions'},
       'bands': {name: {'n': int((valid & (t >= lo) & (t <= hi)).sum()),
                        'years': dict(collections.Counter(yrs[te][valid & (t >= lo) & (t <= hi)].tolist()))}
                 for name, lo, hi in BANDS},
       'endpoints': {}}
for ei, ep in enumerate(ends):
    y = Yall[ei][te].astype(int); p = Pall[ei]
    rng = np.random.default_rng(SEED + ei)
    all_auc, _ = auc_ci(y, p, rng)
    sub_auc, _ = auc_ci(y[valid], p[valid], rng)
    entry = {'overall_test_auc': all_auc, 'timing_subset_auc': sub_auc, 'bands': {}, 'early_le90': {}, 'late_gt90': {}}
    for name, lo, hi in BANDS:
        m = valid & (t >= lo) & (t <= hi)
        a, _ = auc_ci(y[m], p[m], rng)
        entry['bands'][name] = dict(separation(y[m], p[m]), auc=a)
    e_auc, e_vals = auc_ci(y[early], p[early], rng)
    l_auc, l_vals = auc_ci(y[late], p[late], rng)
    entry['early_le90'] = dict(separation(y[early], p[early]), auc=e_auc)
    entry['late_gt90'] = dict(separation(y[late], p[late]), auc=l_auc)
    delta = e_vals - l_vals
    entry['early_minus_late_auc'] = {'point': round(float(e_auc[0] - l_auc[0]), 4),
        'lo': round(float(np.quantile(delta, .025)), 4), 'hi': round(float(np.quantile(delta, .975)), 4)}
    res['endpoints'][ep] = entry
json.dump(res, open(OUT, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print('WROTE', OUT)
for ep in ends:
    r = res['endpoints'][ep]
    print(f"{ep:22s} overall={r['overall_test_auc']} early={r['early_le90']['auc']} late={r['late_gt90']['auc']} delta={r['early_minus_late_auc']} high/low early={r['early_le90']['high_rate']}/{r['early_le90']['low_rate']} late={r['late_gt90']['high_rate']}/{r['late_gt90']['low_rate']}")
