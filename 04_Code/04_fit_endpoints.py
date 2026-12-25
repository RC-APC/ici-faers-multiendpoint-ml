# -*- coding: utf-8 -*-
"""Exact MedDRA Preferred-Term (openFDA PT strings) full endpoint analysis: 11 endpoints, HGB and logistic-regression comparators, SHAP values and 2,000-replicate stratified bootstrap CIs."""
import os, json, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

BASE = os.environ.get("FAERS_ML_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CASES = os.path.join(BASE, "07_Analytic_Data", "faers_ici_reports.jsonl")
ART = os.path.join(BASE, "04_Code", "frozen_artifacts.npz")
OUT_JSON = os.path.join(BASE, "03_Statistics_JSON", "exact_endpoint_results.json")
OUT_NPZ = os.path.join(BASE, "04_Code", "exact_endpoint_artifacts.npz")
OUT_PRED = os.path.join(BASE, "04_Code", "endpoint_test_predictions.npz")
B, SEED = 2000, 42

# Canonical exact MedDRA Preferred Term dictionaries (openFDA reactionmeddrapt strings; mixed reporter-assigned versions)
ENDPOINTS = {
 'drug_ineffective': ('efficacy', ['Drug ineffective','Drug ineffective for unapproved indication']),
 'disease_progression': ('efficacy', ['Disease progression']),
 'neoplasm_progression': ('efficacy', ['Malignant neoplasm progression']),
 'ir_colitis': ('irae', ['Colitis','Immune-mediated colitis','Immune-mediated enterocolitis','Enterocolitis','Autoimmune colitis']),
 'ir_pneumonitis': ('irae', ['Pneumonitis','Immune-mediated pneumonitis']),
 'ir_hepatitis': ('irae', ['Hepatitis','Immune-mediated hepatitis','Autoimmune hepatitis']),
 'ir_thyroiditis': ('irae', ['Hypothyroidism','Hyperthyroidism','Thyroiditis','Immune-mediated hypothyroidism',
                             'Immune-mediated thyroiditis','Immune-mediated hyperthyroidism','Autoimmune thyroiditis',
                             'Autoimmune hypothyroidism']),
 'infection': ('toxicity', ['Pneumonia','Sepsis','Urinary tract infection','Septic shock','Respiratory tract infection',
                            'Fungal infection','Opportunistic infection']),
 'hyperglycemia': ('toxicity', ['Hyperglycaemia','Hyperglycemia','Blood glucose increased','Diabetes mellitus',
                                'Type 1 diabetes mellitus','Type 2 diabetes mellitus','Fulminant type 1 diabetes mellitus']),
 'adrenal_insufficiency': ('toxicity', ['Adrenal insufficiency','Immune-mediated adrenal insufficiency',
                                        'Addisonian crisis','Primary adrenal insufficiency',"Addison's disease",
                                        'Addison^s disease','Immune-mediated adrenal insuficiency']),
 'death': ('reference', ['Death']),
}
ORDER = list(ENDPOINTS.keys())

def make_gb():
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
        l2_regularization=1.0, class_weight="balanced", random_state=SEED, early_stopping=False)

def make_lr():
    return LogisticRegression(class_weight="balanced", max_iter=5000, random_state=SEED)

def boot_auc(y, p, rng):
    y = np.asarray(y, int); p = np.asarray(p, float)
    pi = np.where(y == 1)[0]; ni = np.where(y == 0)[0]
    if min(len(pi), len(ni)) < 5:
        return None
    out = np.empty(B, float)
    for b in range(B):
        idx = np.concatenate([rng.choice(pi, len(pi), True), rng.choice(ni, len(ni), True)])
        out[b] = roc_auc_score(y[idx], p[idx])
    return {'point': round(float(roc_auc_score(y, p)), 4),
            'lo': round(float(np.percentile(out, 2.5)), 4),
            'hi': round(float(np.percentile(out, 97.5)), 4),
            'n_boot': B, 'n_pos': int(len(pi)), 'n_neg': int(len(ni))}

def run_endpoint(ep_data):
    ep, fam, y, X, tr, te = ep_data
    t0 = time.time()
    gb = make_gb(); gb.fit(X[tr], y[tr])
    p = gb.predict_proba(X[te])[:, 1]
    yte = y[te]
    rng = np.random.default_rng(SEED)
    entry = {'family': fam, 'n_positive': int(y.sum()), 'prevalence': round(float(y.mean()), 4),
             'test_n': int(len(te)), 'test_pos': int(yte.sum()),
             'test_prevalence': round(float(yte.mean()), 4),
             'roc_auc': boot_auc(yte, p, rng),
             'pr_auc': round(float(average_precision_score(yte, p)), 4),
             'brier': round(float(brier_score_loss(yte, p)), 4), 'stratified': {}}
    grp = np.where(X[te][:, 2] == 1, 'x', 'x')  # placeholder (not used; stratum passed separately)
    # strata from features group_B/group_C
    FB = list(FEATS).index('group_B'); FC = list(FEATS).index('group_C')
    garr = np.where(X[te][:, FC] == 1, 'C', np.where(X[te][:, FB] == 1, 'B', 'A'))
    for g in 'ABC':
        m = (garr == g)
        if yte[m].sum() >= 15:
            entry['stratified'][g] = boot_auc(yte[m], p[m], np.random.default_rng(SEED))
        else:
            entry['stratified'][g] = None
    lr = make_lr(); lr.fit(X[tr], y[tr])
    plr = lr.predict_proba(X[te])[:, 1]
    entry['lr_auc'] = round(float(roc_auc_score(yte, plr)), 4)
    # SHAP on a random 1,500-report subsample of the temporal test set
    # te is an array of row indices (not a boolean mask); sample from te directly
    import shap
    idx = np.random.default_rng(1).choice(te, size=min(1500, int(len(te))), replace=False)
    sv = np.asarray(shap.TreeExplainer(gb).shap_values(X[idx]))
    if sv.ndim == 3: sv = sv[:, :, 1]
    imp = np.abs(sv).mean(axis=0); order = np.argsort(-imp)[:8]
    entry['shap_top8'] = [FEATS[i] for i in order]
    entry['shap_meanabs'] = {FEATS[i]: round(float(imp[i]), 4) for i in order}
    entry['train_seconds'] = round(time.time() - t0, 1)
    return ep, entry, p

# Build labels and features
d = np.load(ART, allow_pickle=True)
X, tr, te = d['X'], d['train_idx'], d['test_idx']
FEATS = [str(x) for x in d['FEATS']]
keep_ids = [str(x) for x in d['keep_ids']]
ae_by_id = {}
with open(CASES, encoding='utf8') as f:
    for line in f:
        r = json.loads(line); ae_by_id[str(r['id'])] = [str(a).lower().strip(' .') for a in r['ae']]
assert len(keep_ids) == X.shape[0]
Y = {}
for ep, (fam, terms) in ENDPOINTS.items():
    tset = set(t.lower().strip(' .') for t in terms)
    Y[ep] = np.array([int(any(a in tset for a in ae_by_id[k])) for k in keep_ids], int)
    print(ep, 'full', int(Y[ep].sum()), 'test', int(Y[ep][te].sum()), flush=True)
# primary labels identical to frozen artifact?
print('PRIMARY label identical to frozen:', bool(np.array_equal(Y['drug_ineffective'], d['y'])), flush=True)

res = {'analysis': 'Exact-MedDRA-PT full endpoint analysis',
       'matching': 'exact MedDRA Preferred Term name equality (case-insensitive, trimmed); no substring matching',
       'meddra_versioning': 'reporter-assigned reactionmeddraversionpt (mixed versions); exact PT string matching',
       'primary_endpoint': 'drug_ineffective',
       'bootstrap': {'B': B, 'seed': SEED, 'method': 'stratified percentile bootstrap of frozen test predictions; roc_auc_score recomputed on each resample'},
       'n_features': len(FEATS), 'features': FEATS,
       'train_n': int(len(tr)), 'test_n': int(len(te)),
       'endpoint_dictionary': {ep: {'family': fam, 'meddra_pt': terms} for ep, (fam, terms) in ENDPOINTS.items()},
       'endpoints': {}}

if __name__ == '__main__':
    # parallel endpoint workers (4 processes to keep memory modest)
    jobs = [(ep, ENDPOINTS[ep][0], Y[ep], X, tr, te) for ep in ORDER]
    preds = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_endpoint, j) for j in jobs]
        for f in as_completed(futs):
            ep, entry, p = f.result()
            res['endpoints'][ep] = entry
            preds[ep] = p
            print('DONE', ep, entry['roc_auc'], 'PR', entry['pr_auc'], 'LR', entry['lr_auc'],
                  'sec', entry['train_seconds'], flush=True)
    # save in canonical order
    res['endpoints'] = {ep: res['endpoints'][ep] for ep in ORDER}
    np.savez_compressed(OUT_NPZ, Y=np.stack([Y[ep] for ep in ORDER]), pred_test=np.stack([preds[ep] for ep in ORDER]),
                        endpoints=np.array(ORDER), keep_ids=np.array(keep_ids), train_idx=tr, test_idx=te)
    np.savez_compressed(OUT_PRED,
                        **{ep: preds[ep] for ep in ORDER},
                        grps_test=np.where(X[te][:, FEATS.index('group_C')] == 1, 'C',
                                           np.where(X[te][:, FEATS.index('group_B')] == 1, 'B', 'A')),
                        yrs_test=d['yrs'][te],
                        y_test=np.stack([Y[ep][te] for ep in ORDER]))
    with open(OUT_JSON, 'w', encoding='utf8') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print('SAVED', OUT_JSON, flush=True)
