# -*- coding: utf-8 -*-
"""Brier score and bootstrap intervals for primary-endpoint calibration."""
import os
# --- Path configuration (override via environment variables) ---
BASE_DIR = os.environ.get('FAERS_ML_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.environ.get('FAERS_WORK_DIR', os.path.dirname(os.path.abspath(__file__)))
CASES = os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))

import json, collections
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression as LR
from scipy.special import expit

CASES=os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))
GC=['dexamethasone','prednisone','prednisolone','methylprednisolone','hydrocortisone','cortisone','betamethasone','deflazacort']
ICI=['nivolumab','pembrolizumab','atezolizumab','ipilimumab','durvalumab','avelumab','cemiplimab','tremelimumab']
ISM=['azathioprine','mycophenolate','tacrolimus','cyclosporine','leflunomide','sulfasalazine','hydroxychloroquine','infliximab','adalimumab','etanercept','tocilizumab','ustekinumab','vedolizumab','natalizumab','sirolimus']
CHRONIC=['rheumatoid arthritis','systemic lupus','asthma','chronic obstructive','psoriasis','ankylosing spondylitis','polymyalgia','transplant','adrenal insufficiency','multiple sclerosis','giant cell arteritis','sarcoidosis','autoimmune hepatitis','dermatomyositis','polymyositis']
def norm(s): return (s or '').lower().strip(' .')
def dedup_keep(recs):
    groups=collections.defaultdict(list); ids=set()
    for r in recs:
        rd=r.get('rdup'); dn=None
        if isinstance(rd,dict): dn=rd.get('duplicatenumb')
        elif isinstance(rd,list):
            for it in rd:
                if isinstance(it,dict) and it.get('duplicatenumb'): dn=it['duplicatenumb']; break
        if dn: groups[dn].append(r)
        else: ids.add(r['id'])
    for dn,rs in groups.items(): ids.add(max(rs,key=lambda x:int(x.get('v') or 1))['id'])
    return ids

recs=[json.loads(l) for l in open(CASES,encoding='utf-8').read().splitlines()]
keep=sorted(dedup_keep(recs)); byid={r['id']:r for r in recs}  # deterministic order (round-5 fix)
rows=[]
for rid in keep:
    r=byid[rid]; drugs=r.get('drugs',[])
    meds=[norm(d.get('m')) for d in drugs]; inds=[norm(d.get('i')) for d in drugs]
    aes=[norm(a) for a in r.get('ae',[])]
    hg=any(any(g in m for g in GC) for m in meds)
    chronic=(any(any(s in m for s in ISM) for m in meds) or any(any(t in i for t in CHRONIC) for i in inds))
    grp='A' if not hg else ('C' if chronic else 'B')
    feat={'sex_male':int(r.get('sex')=='1'),'sex_female':int(r.get('sex')=='2'),
          'year':int((r.get('date') or '2019')[:4]),'n_ae':min(len(aes),30),'n_drugs':min(len(meds),40),
          'group_B':int(grp=='B'),'group_C':int(grp=='C'),
          'any_immunosupp':int(any(any(s in m for s in ISM) for m in meds)),
          'ind_chronic_immune':int(any(any(t in i for t in CHRONIC) for i in inds)),
          'ind_cancer':int(any(any(t in i for t in ['cancer','carcinoma','melanoma','lymphoma','tumor','tumour','neoplasm']) for i in inds))}
    for g in GC: feat['gc_'+g]=int(any(g in m for m in meds))
    for I in ICI: feat['ici_'+I]=int(any(I in m for m in meds))
    y=int(any('drug ineffective' in a for a in aes))
    rows.append({'feat':feat,'y':y,'yr':feat['year']})
FEATS=list(rows[0]['feat'].keys())
X=np.array([[r['feat'][f] for f in FEATS] for r in rows],float)
y=np.array([r['y'] for r in rows],int); yrs=np.array([r['yr'] for r in rows])
tr=yrs<=2022; te=~tr
print(f'train={tr.sum()} test={te.sum()} test_pos={y[te].sum()} test_prev={y[te].mean():.4f}')

def gb(cw):
    return HistGradientBoostingClassifier(max_iter=150,learning_rate=0.08,max_leaf_nodes=15,
        l2_regularization=1.0,class_weight=cw,random_state=42,early_stopping=False)

out={}
# --- original frozen model (balanced) ---
m=gb('balanced'); m.fit(X[tr],y[tr]); p=m.predict_proba(X[te])[:,1]
const=y[te].mean()
bs=brier_score_loss(y[te],p)
bs_const=brier_score_loss(y[te],np.full(te.sum(),const))
out['frozen_balanced']={
    'brier':round(float(bs),4),'brier_const_baseline':round(float(bs_const),4),
    'brier_skill_score':round(float(1-bs/bs_const),4),
    'mean_pred_prob':round(float(p.mean()),4),'empirical_prevalence':round(float(const),4),
    'pred_to_prev_ratio':round(float(p.mean()/const),2),
    'auc':round(float(roc_auc_score(y[te],p)),4)}
print('frozen balanced:',out['frozen_balanced'])

# --- unweighted model ---
m2=gb(None); m2.fit(X[tr],y[tr]); p2=m2.predict_proba(X[te])[:,1]
bs2=brier_score_loss(y[te],p2)
out['unweighted']={'brier':round(float(bs2),4),'brier_skill_score':round(float(1-bs2/bs_const),4),
    'mean_pred_prob':round(float(p2.mean()),4),'auc':round(float(roc_auc_score(y[te],p2)),4)}
print('unweighted:',out['unweighted'])

# --- post-hoc calibration of balanced scores on TRAIN via 5-fold CV, applied to test ---
# Use logistic calibration (Platt) fitted on out-of-fold train predictions
from sklearn.model_selection import StratifiedKFold
skf=StratifiedKFold(5,shuffle=True,random_state=42)
oof=np.zeros(tr.sum())
for tri,vai in skf.split(X[tr],y[tr]):
    mm=gb('balanced'); mm.fit(X[tr][tri],y[tr][tri]); oof[vai]=mm.predict_proba(X[tr][vai])[:,1]
# Platt on logit of scores
def logit(z): z=np.clip(z,1e-6,1-1e-6); return np.log(z/(1-z))
platt=LR(C=1e6,solver='lbfgs',max_iter=1000).fit(logit(oof).reshape(-1,1),y[tr])
p_cal=platt.predict_proba(logit(p).reshape(-1,1))[:,1]
bs_cal=brier_score_loss(y[te],p_cal)
out['platt_calibrated_balanced']={'brier':round(float(bs_cal),4),
    'brier_skill_score':round(float(1-bs_cal/bs_const),4),
    'mean_pred_prob':round(float(p_cal.mean()),4),'auc':round(float(roc_auc_score(y[te],p_cal)),4)}
print('platt calibrated:',out['platt_calibrated_balanced'])

# isotonic on oof train
iso=IsotonicRegression(out_of_bounds='clip').fit(oof,y[tr])
p_iso=iso.predict(p)
bs_iso=brier_score_loss(y[te],p_iso) if False else brier_score_loss(y[te],p_iso)
out['isotonic_calibrated_balanced']={'brier':round(float(bs_iso),4),
    'brier_skill_score':round(float(1-bs_iso/bs_const),4),
    'mean_pred_prob':round(float(p_iso.mean()),4),'auc':round(float(roc_auc_score(y[te],p_iso)),4)}
print('isotonic calibrated:',out['isotonic_calibrated_balanced'])

json.dump(out,open(os.path.join(WORK_DIR, 'audit_brier_results.json'),'w',encoding='utf-8'),indent=2)
print('saved audit_brier_results.json')
