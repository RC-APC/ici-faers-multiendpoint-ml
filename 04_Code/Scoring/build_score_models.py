# -*- coding: utf-8 -*-
"""Builds the deployable 11-endpoint scorer from the exact-PT dictionaries."""
import os, json, hashlib, pickle, collections
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

# Paths are resolved relative to this script so the bundle is relocatable.
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..', '..'))
FRZ = os.path.join(PKG, '04_Code', 'frozen_artifacts.npz')
PRED = os.path.join(PKG, '04_Code', 'endpoint_test_predictions.npz')
CASES = os.path.join(PKG, '07_Analytic_Data', 'faers_ici_reports.jsonl')
CR = os.path.join(PKG, '03_Statistics_JSON', 'confirmatory_results.json')
OUTDIR = os.environ.get('SCORING_OUT', HERE)
os.makedirs(OUTDIR, exist_ok=True)
SEED = 42

GC = ['dexamethasone','prednisone','prednisolone','methylprednisolone',
      'hydrocortisone','cortisone','betamethasone','deflazacort']
ICI = ['nivolumab','pembrolizumab','atezolizumab','ipilimumab',
       'durvalumab','avelumab','cemiplimab','tremelimumab']
ISM = ['azathioprine','mycophenolate','tacrolimus','cyclosporine','leflunomide',
       'sulfasalazine','hydroxychloroquine','infliximab','adalimumab','etanercept',
       'tocilizumab','ustekinumab','vedolizumab','natalizumab','sirolimus']
CHRONIC = ['rheumatoid arthritis','systemic lupus','asthma','chronic obstructive',
           'psoriasis','ankylosing spondylitis','polymyalgia','transplant',
           'adrenal insufficiency','multiple sclerosis','giant cell arteritis',
           'sarcoidosis','autoimmune hepatitis','dermatomyositis','polymyositis']
AGE_MEDIAN = 64.0
ENDPOINTS = ['drug_ineffective','disease_progression','neoplasm_progression',
             'ir_colitis','ir_pneumonitis','ir_hepatitis','ir_thyroiditis',
             'infection','hyperglycemia','adrenal_insufficiency','death']
# Exact MedDRA Preferred-Term dictionaries (openFDA PT strings) (no substring matching)
EXD = json.load(open(os.path.join(PKG, '03_Statistics_JSON', 'exact_endpoint_results.json'), encoding='utf-8'))
TERMS = {ep: EXD['endpoint_dictionary'][ep]['meddra_pt'] for ep in ENDPOINTS}
TERMSETS = {ep: set(t.lower().strip(' .') for t in terms) for ep, terms in TERMS.items()}

def norm(s): return (s or '').lower().strip(' .')
def hit(aes, terms):
    if terms is None: return None
    return any(any(t in a for t in terms) for a in aes)
def make_gb():
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08,
        max_leaf_nodes=15, l2_regularization=1.0, class_weight='balanced',
        random_state=SEED, early_stopping=False)

def main():
    raw = open(CASES,'rb').read()
    sha = hashlib.sha256(raw).hexdigest()
    recs = [json.loads(l) for l in raw.decode('utf-8').splitlines()]
    frz = np.load(FRZ, allow_pickle=True)
    keep_ids = [str(x) for x in frz['keep_ids']]          # deterministic frozen order
    byid = {r['id']:r for r in recs}
    rows = []
    for rid in keep_ids:
        r = byid[rid]
        drugs = r.get('drugs', [])
        meds = [norm(d.get('m')) for d in drugs]
        inds = [norm(d.get('i')) for d in drugs]
        aes = [norm(a) for a in r.get('ae', [])]
        hg = any(any(g in m for g in GC) for m in meds)
        chronic = (any(any(s in m for s in ISM) for m in meds) or
                   any(any(t in i for t in CHRONIC) for i in inds))
        grp = 'A' if not hg else ('C' if chronic else 'B')
        _araw = r.get('age_years')
        try: _age = float(_araw) if _araw not in (None,'') else None
        except (TypeError, ValueError): _age = None
        if _age is None or _age <= 0 or _age > 120:
            _age, _age_miss = AGE_MEDIAN, 1
        else: _age_miss = 0
        feat = {'sex_male':int(r.get('sex')=='1'), 'sex_female':int(r.get('sex')=='2'),
                'year':int((r.get('date') or '2019')[:4]),
                'n_ae':min(len(aes),30), 'n_drugs':min(len(meds),40),
                'group_B':int(grp=='B'), 'group_C':int(grp=='C'),
                'any_immunosupp':int(any(any(s in m for s in ISM) for m in meds)),
                'ind_chronic_immune':int(any(any(t in i for t in CHRONIC) for i in inds)),
                'ind_cancer':int(any(any(t in i for t in ['cancer','carcinoma','melanoma',
                    'lymphoma','tumor','tumour','neoplasm']) for i in inds)),
                'age_years':round(_age,2),'age_missing':_age_miss}
        for g in GC: feat['gc_'+g] = int(any(g in m for m in meds))
        for I in ICI: feat['ici_'+I] = int(any(I in m for m in meds))
        ys = {}
        for ep in ENDPOINTS:
            ys[ep] = int(any(a in TERMSETS[ep] for a in aes))
        rows.append({'feat':feat,'ys':ys,'yr':feat['year']})
    FEATS = list(rows[0]['feat'].keys())
    X = np.array([[r['feat'][f] for f in FEATS] for r in rows], float)
    yrs = np.array([r['yr'] for r in rows]); tr = yrs<=2022; te = ~tr
    assert list(map(str,frz['FEATS'])) == FEATS, 'FEATS order mismatch vs frozen'
    # verify X built from keep_ids matches frozen X exactly
    xdiff = float(np.max(np.abs(X - frz['X'])))
    print('X maxdiff vs frozen', xdiff, 'FEATS', len(FEATS),
          'train', int(tr.sum()), 'test', int(te.sum()), flush=True)

    pred = np.load(PRED, allow_pickle=True)
    cr = json.load(open(CR, encoding='utf-8'))
    models = {}
    meta = {
      'name':'Endpoint classifier bundle',
      'n_features':len(FEATS), 'features':FEATS, 'seed':SEED,
      'model':'HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15, l2_regularization=1.0, class_weight=balanced, early_stopping=False)',
      'train_years':'2019-2022','test_years':'2023-2026',
      'data_sha256':sha, 'endpoints':{}, 'verification':{}
    }
    for ep in ENDPOINTS:
        y = np.array([r['ys'][ep] for r in rows], int)
        gb = make_gb(); gb.fit(X[tr], y[tr])
        p_te = gb.predict_proba(X[te])[:,1]
        ref = np.asarray(pred[ep], float)
        # order-independent multiset comparison
        sdiff = float(np.max(np.abs(np.sort(p_te) - np.sort(ref))))
        auc = float(roc_auc_score(y[te], p_te))
        auc_frozen = cr['endpoints'][ep]['roc_auc']['point']
        auc_diff = abs(auc - auc_frozen)
        q33, q67 = np.quantile(ref, [1.0/3.0, 2.0/3.0])
        models[ep] = gb
        meta['endpoints'][ep] = {
          'family': 'reference' if ep=='death' else ('efficacy' if ep in ('drug_ineffective','disease_progression','neoplasm_progression') else ('irae' if ep.startswith('ir_') else 'toxicity')),
          'positive_full': int(y.sum()), 'test_prevalence': round(float(y[te].mean()),6),
          'test_pred_q33': round(float(q33),6), 'test_pred_q67': round(float(q67),6),
          'test_pred_median': round(float(np.median(ref)),6)}
        meta['verification'][ep] = {'sorted_pred_max_abs_diff':sdiff,
            'auc_retrained':round(auc,4), 'auc_frozen':auc_frozen,
            'auc_abs_diff':round(auc_diff,6)}
        print(f'{ep:24s} sorted_diff={sdiff:.3e} auc={auc:.4f}/{auc_frozen:.4f} d={auc_diff:.2e}', flush=True)

    platt_a = float(frz['platt_coef'][0]); platt_b = float(frz['platt_intercept'][0])
    meta['primary_platt'] = {'endpoint':'drug_ineffective','a':platt_a,'b':platt_b,
        'formula':'sigmoid(a*logit(p)+b)','source':'03_build_features_and_calibration.py'}
    bundle_path = os.path.join(OUTDIR, 'endpoint_models.pkl')
    with open(bundle_path, 'wb') as f:
        pickle.dump({'models':models, 'meta':meta}, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(os.path.join(OUTDIR, 'endpoint_models_meta.json'),'w',encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print('SAVED', bundle_path, os.path.getsize(bundle_path), 'bytes', flush=True)
    print('WORST sorted_diff', max(v['sorted_pred_max_abs_diff'] for v in meta['verification'].values()), flush=True)
    print('WORST auc_diff', max(v['auc_abs_diff'] for v in meta['verification'].values()), flush=True)

if __name__ == '__main__':
    main()
