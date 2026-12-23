# -*- coding: utf-8 -*-
"""Builds the 28-feature matrix, primary-endpoint label, temporal split, raw and Platt-calibrated predictions, and out-of-fold development predictions."""
import os
# --- Path configuration (override via environment variables) ---
BASE_DIR = os.environ.get('FAERS_ML_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.environ.get('FAERS_WORK_DIR', os.path.dirname(os.path.abspath(__file__)))
CASES = os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))

import json, collections
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

CASES = os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))
OUT = BASE_DIR
GC = ['dexamethasone','prednisone','prednisolone','methylprednisolone','hydrocortisone','cortisone','betamethasone','deflazacort']
ICI = ['nivolumab','pembrolizumab','atezolizumab','ipilimumab','durvalumab','avelumab','cemiplimab','tremelimumab']
AGE_MEDIAN = 64.0
ISM = ['azathioprine','mycophenolate','tacrolimus','cyclosporine','leflunomide','sulfasalazine','hydroxychloroquine','infliximab','adalimumab','etanercept','tocilizumab','ustekinumab','vedolizumab','natalizumab','sirolimus']
CHRONIC = ['rheumatoid arthritis','systemic lupus','asthma','chronic obstructive','psoriasis','ankylosing spondylitis','polymyalgia','transplant','adrenal insufficiency','multiple sclerosis','giant cell arteritis','sarcoidosis','autoimmune hepatitis','dermatomyositis','polymyositis']
def norm(s): return (s or '').lower().strip(' .')
def get_dn(r):
    rd = r.get('rdup')
    if isinstance(rd,dict): return rd.get('duplicatenumb')
    if isinstance(rd,list):
        for it in rd:
            if isinstance(it,dict) and it.get('duplicatenumb'): return it['duplicatenumb']
    return None
def dedup_keep(recs):
    groups=collections.defaultdict(list); ids=set()
    for r in recs:
        dn=get_dn(r)
        if dn: groups[dn].append(r)
        else: ids.add(r['id'])
    for dn,rs in groups.items():
        ids.add(max(rs,key=lambda x:int(x.get('v') or 1))['id'])
    return ids

recs=[json.loads(l) for l in open(CASES,encoding='utf-8').read().splitlines()]
keep=sorted(dedup_keep(recs))            # FIX (5): deterministic order
byid={r['id']:r for r in recs}
rows=[]
for rid in keep:
    r=byid[rid]; drugs=r.get('drugs',[])
    meds=[norm(d.get('m')) for d in drugs]; inds=[norm(d.get('i')) for d in drugs]
    aes=[norm(a) for a in r.get('ae',[])]
    hg=any(any(g in m for g in GC) for m in meds)
    chronic=(any(any(s in m for s in ISM) for m in meds) or any(any(t in i for t in CHRONIC) for i in inds))
    grp='A' if not hg else ('C' if chronic else 'B')
    _araw = r.get('age_years')
    try:
        _age = float(_araw) if _araw not in (None, '') else None
    except (TypeError, ValueError):
        _age = None
    if _age is None or _age <= 0 or _age > 120:
        _age = AGE_MEDIAN
        _age_miss = 1
    else:
        _age_miss = 0
    feat={'sex_male':int(r.get('sex')=='1'),'sex_female':int(r.get('sex')=='2'),
          'year':int((r.get('date') or '2019')[:4]),'n_ae':min(len(aes),30),'n_drugs':min(len(meds),40),
          'group_B':int(grp=='B'),'group_C':int(grp=='C'),
          'any_immunosupp':int(any(any(s in m for s in ISM) for m in meds)),
          'ind_chronic_immune':int(any(any(t in i for t in CHRONIC) for i in inds)),
          'ind_cancer':int(any(any(t in i for t in ['cancer','carcinoma','melanoma','lymphoma','tumor','tumour','neoplasm']) for i in inds)),
          'age_years':round(_age,2),'age_missing':_age_miss}
    for g in GC: feat['gc_'+g]=int(any(g in m for m in meds))
    for I in ICI: feat['ici_'+I]=int(any(I in m for m in meds))
    y=int(any('drug ineffective' in a for a in aes))
    rows.append({'feat':feat,'y':y,'yr':feat['year']})
FEATS=list(rows[0]['feat'].keys())
X=np.array([[r['feat'][f] for f in FEATS] for r in rows],float)
y=np.array([r['y'] for r in rows],int); yrs=np.array([r['yr'] for r in rows])
tr=np.where(yrs<=2022)[0]; te=np.where(yrs>=2023)[0]
keep_ids=np.array(keep)  # report identifiers (safetyreportid) only; openFDA has no caseid

def gb():
    return HistGradientBoostingClassifier(max_iter=150,learning_rate=0.08,max_leaf_nodes=15,
        l2_regularization=1.0,class_weight='balanced',random_state=42,early_stopping=False)

# OOF on training set
oof=np.zeros(len(tr),float)
skf=StratifiedKFold(5,shuffle=True,random_state=42)
for tri,vai in skf.split(X[tr],y[tr]):
    mm=gb(); mm.fit(X[tr][tri],y[tr][tri]); oof[vai]=mm.predict_proba(X[tr][vai])[:,1]

# FIX (1): unified Platt with C=1e6, explicit solver, clipped logit
def logitc(p): return logit(np.clip(p,1e-6,1-1e-6))
platt=LogisticRegression(C=1e6,solver='lbfgs',max_iter=1000).fit(logitc(oof).reshape(-1,1),y[tr])
platt_a=float(platt.coef_[0][0]); platt_b=float(platt.intercept_[0])

m=gb(); m.fit(X[tr],y[tr])
p_raw=m.predict_proba(X[te])[:,1]
p_platt=platt.predict_proba(logitc(p_raw).reshape(-1,1))[:,1]
yt=y[te]; n=len(yt)

# Freeze all artifacts to NPZ
np.savez_compressed(OUT+'/frozen_artifacts.npz',
    keep_ids=keep_ids, FEATS=np.array(FEATS),
    X=X, y=y, yrs=yrs, train_idx=tr, test_idx=te,
    p_raw=p_raw, p_platt=p_platt, oof_train=oof, oof_train_idx=tr,
    platt_coef=np.array([platt_a]), platt_intercept=np.array([platt_b]))
print('saved frozen_artifacts.npz; platt a,b =',round(platt_a,4),round(platt_b,4))

# ---------- calibration statistics ----------
def cal_metrics(pred,yy,C=1e6):
    lr=LogisticRegression(C=C,solver='lbfgs',max_iter=1000).fit(logitc(pred).reshape(-1,1),yy)
    return float(lr.coef_[0][0]),float(lr.intercept_[0])
def citl_fit(z,yy):
    a=0.0
    for _ in range(100):
        pr=expit(a+z); g=np.sum(pr-yy); h=np.sum(pr*(1-pr)); step=g/h; a-=step
        if abs(step)<1e-10: break
    return float(a),float(1.0/np.sqrt(h))
def brier_ci(pred,B=2000,seed=42):
    rng=np.random.default_rng(seed); arr=np.empty(B)
    for b in range(B):
        idx=rng.integers(0,n,n); arr[b]=brier_score_loss(yt[idx],pred[idx])
    return {'point':round(float(brier_score_loss(yt,pred)),4),
            'lo':round(float(np.percentile(arr,2.5)),4),'hi':round(float(np.percentile(arr,97.5)),4)}

bs_const=float(brier_score_loss(yt,np.full(n,yt.mean())))
out={'methods_note':
    'Platt calibrator unified across all calibration scripts: LogisticRegression(C=1e6, solver=lbfgs, max_iter=1000) '
    'fitted on logit of training OOF predictions only (5-fold, seed 42); test labels never used for fitting/tuning. '
    'Row order fixed by sorted(dedup_keep). Decile bins by pandas qcut of rank(method="first") (equal-count bins). '
    'Brier CIs and the raw-vs-Platt difference use a PAIRED bootstrap (identical resample index for both models). '
    'All test-set calibration statistics are descriptive.',
    'platt_params':{'C':1e6,'solver':'lbfgs','max_iter':1000,'a':round(platt_a,6),'b':round(platt_b,6)},
    'test_n':int(n),'test_pos':int(yt.sum()),'test_prevalence':round(float(yt.mean()),4),
    'brier_const_baseline':round(bs_const,4),
    'mean_pred_raw':round(float(p_raw.mean()),4),'mean_pred_platt':round(float(p_platt.mean()),4),
    'auc_raw':round(float(roc_auc_score(yt,p_raw)),4),'auc_platt':round(float(roc_auc_score(yt,p_platt)),4)}

# paired bootstrap for Brier (raw, platt, difference) — SAME idx for both
rng=np.random.default_rng(42); Bs=2000
br=np.empty(Bs); bp=np.empty(Bs); bd=np.empty(Bs)
for b in range(Bs):
    idx=rng.integers(0,n,n)
    br[b]=brier_score_loss(yt[idx],p_raw[idx]); bp[b]=brier_score_loss(yt[idx],p_platt[idx]); bd[b]=br[b]-bp[b]
def bci(arr,point):
    lo,hi=np.percentile(arr,[2.5,97.5]); return {'point':round(float(point),4),'lo':round(float(lo),4),'hi':round(float(hi),4)}
out['brier_raw']=bci(br,brier_score_loss(yt,p_raw))
out['brier_platt']=bci(bp,brier_score_loss(yt,p_platt))
out['brier_difference_raw_minus_platt']={'point':round(float(brier_score_loss(yt,p_raw)-brier_score_loss(yt,p_platt)),4),
    'lo':round(float(np.percentile(bd,2.5)),4),'hi':round(float(np.percentile(bd,97.5)),4)}
out['brier_skill_platt']=round(float(1-brier_score_loss(yt,p_platt)/bs_const),4)

for label,pred in [('raw',p_raw),('platt',p_platt)]:
    b,a=cal_metrics(pred,yt)
    # slope CI via bootstrap
    rng2=np.random.default_rng(42); bs=np.empty(Bs)
    for bb in range(Bs):
        idx=rng2.integers(0,n,n); bs[bb]=cal_metrics(pred[idx],yt[idx])[0]
    al,se=citl_fit(logitc(pred),yt)
    rng3=np.random.default_rng(42); ba=np.empty(Bs)
    for bb in range(Bs):
        idx=rng3.integers(0,n,n); ba[bb]=citl_fit(logitc(pred[idx]),yt[idx])[0]
    out[f'cal_{label}']={'slope':round(b,4),'slope_lo':round(float(np.percentile(bs,2.5)),4),'slope_hi':round(float(np.percentile(bs,97.5)),4),
                         'intercept':round(a,4),
                         'citl_alpha':round(al,4),'citl_lo':round(float(np.percentile(ba,2.5)),4),'citl_hi':round(float(np.percentile(ba,97.5)),4)}
b,a=cal_metrics(oof,y[tr]); al,se=citl_fit(logitc(oof),y[tr])
out['cal_oof_train']={'slope':round(b,4),'intercept':round(a,4),'citl_alpha':round(al,4)}

# FIX (3): rank-based equal-count deciles with paired-bootstrap CI on observed rate
def curve(pred):
    df=pd.DataFrame({'pred':pred,'outcome':yt})
    df['bin']=pd.qcut(df['pred'].rank(method='first'),q=10,labels=False)
    pts=[]
    for b in range(10):
        m=(df['bin']==b).values
        pts.append({'bin':int(b+1),'n':int(m.sum()),'mean_pred':round(float(pred[m].mean()),4),'obs_rate':round(float(yt[m].mean()),4)})
    return pts,df['bin'].values
for label,pred in [('raw',p_raw),('platt',p_platt)]:
    pts,bins=curve(pred)
    rng4=np.random.default_rng(42); occ=[[] for _ in pts]
    for bb in range(Bs):
        idx=rng4.integers(0,n,n)
        for j in range(10):
            sel=bins[idx]==j
            if sel.sum()>0: occ[j].append(float(yt[idx][sel].mean()))
    for j,p_ in enumerate(pts):
        p_['obs_lo']=round(float(np.percentile(occ[j],2.5)),4); p_['obs_hi']=round(float(np.percentile(occ[j],97.5)),4)
    out[f'curve_{label}_deciles']=pts

json.dump(out,open(OUT+'/audit_calibration_canonical.json','w',encoding='utf-8'),indent=2,ensure_ascii=False)
print('saved audit_calibration_canonical.json')
for k in ['brier_raw','brier_platt','brier_difference_raw_minus_platt','brier_skill_platt','cal_raw','cal_platt','cal_oof_train']:
    print(k,out[k])
