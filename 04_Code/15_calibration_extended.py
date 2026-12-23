# -*- coding: utf-8 -*-
"""Extended calibration diagnostics on frozen predictions."""
import os
# --- Path configuration (override via environment variables) ---
BASE_DIR = os.environ.get('FAERS_ML_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.environ.get('FAERS_WORK_DIR', os.path.dirname(os.path.abspath(__file__)))
CASES = os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))

import json, collections
import numpy as np
from sklearn.model_selection import StratifiedKFold
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

CASES = os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))
GC = ['dexamethasone','prednisone','prednisolone','methylprednisolone','hydrocortisone','cortisone','betamethasone','deflazacort']
ICI = ['nivolumab','pembrolizumab','atezolizumab','ipilimumab','durvalumab','avelumab','cemiplimab','tremelimumab']
ISM = ['azathioprine','mycophenolate','tacrolimus','cyclosporine','leflunomide','sulfasalazine','hydroxychloroquine','infliximab','adalimumab','etanercept','tocilizumab','ustekinumab','vedolizumab','natalizumab','sirolimus']
CHRONIC = ['rheumatoid arthritis','systemic lupus','asthma','chronic obstructive','psoriasis','ankylosing spondylitis','polymyalgia','transplant','adrenal insufficiency','multiple sclerosis','giant cell arteritis','sarcoidosis','autoimmune hepatitis','dermatomyositis','polymyositis']
def norm(s): return (s or '').lower().strip(' .')
def dedup_keep(recs):
    g=collections.defaultdict(list); ids=set()
    for r in recs:
        rd=r.get('rdup'); dn=None
        if isinstance(rd,dict): dn=rd.get('duplicatenumb')
        elif isinstance(rd,list):
            for it in rd:
                if isinstance(it,dict) and it.get('duplicatenumb'): dn=it['duplicatenumb']; break
        if dn: g[dn].append(r)
        else: ids.add(r['id'])
    for dn,rs in g.items(): ids.add(max(rs,key=lambda x:int(x.get('v') or 1))['id'])
    return ids

recs=[json.loads(l) for l in open(CASES,encoding='utf-8').read().splitlines()]
keep=dedup_keep(recs); byid={r['id']:r for r in recs}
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

def gb():
    return HistGradientBoostingClassifier(max_iter=150,learning_rate=0.08,max_leaf_nodes=15,
        l2_regularization=1.0,class_weight='balanced',random_state=42,early_stopping=False)

# --- reproduce frozen pipeline exactly ---
skf=StratifiedKFold(5,shuffle=True,random_state=42)
oof=np.zeros(tr.sum())
for tri,vai in skf.split(X[tr],y[tr]):
    mm=gb(); mm.fit(X[tr][tri],y[tr][tri]); oof[vai]=mm.predict_proba(X[tr][vai])[:,1]
platt=LogisticRegression(max_iter=1000).fit(logit(np.clip(oof,1e-6,1-1e-6)).reshape(-1,1),y[tr])
m=gb(); m.fit(X[tr],y[tr]); p_raw=m.predict_proba(X[te])[:,1]
p_platt=platt.predict_proba(logit(np.clip(p_raw,1e-6,1-1e-6)).reshape(-1,1))[:,1]
yt=y[te]; n=len(yt)

def lpp(p): return logit(np.clip(p,1e-6,1-1e-6))

# --- calibration slope (joint) with Wald + bootstrap CI ---
def cal_slope_fit(pred,yy):
    lr=LogisticRegression(C=1e6,max_iter=1000).fit(lpp(pred).reshape(-1,1),yy)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])

# --- calibration-in-the-large: fixed slope=1, estimate offset alpha via 1-D Newton ---
# Model: logit(Y) = alpha + logit(p).  alpha_hat solves sum( expit(alpha+z) - y ) = 0
def citl_fit(z,yy):
    a=0.0
    for _ in range(100):
        pr=expit(a+z); g=np.sum(pr-yy); h=np.sum(pr*(1-pr))
        step=g/h
        a-=step
        if abs(step)<1e-10: break
    se=1.0/np.sqrt(h) if h>0 else np.nan
    return float(a), float(se)

def boot_metric(fn,pred,yt,B=2000,seed=42):
    rng=np.random.default_rng(seed); out=[]
    for _ in range(B):
        idx=rng.integers(0,len(yt),len(yt))
        try: out.append(fn(pred[idx],yt[idx]))
        except Exception: pass
    return np.array(out)

out={'methods_note':
    'All test-set calibration statistics are descriptive. Platt calibrator fitted on training OOF only; '
    'test labels never used for fitting or tuning. Calibration-in-the-large fixes slope=1 and estimates only the '
    'offset alpha in logit(Y)=alpha+logit(p); calibration slope refits both intercept and slope in '
    'logit(Y)=alpha+beta*logit(p). CIs by percentile bootstrap of frozen test predictions (B=2000, seed=42), '
    'refitting the respective calibration model in each resample; these reflect test-sample variability conditional '
    'on the fitted model and calibrator, not model redevelopment uncertainty.',
    'test_n':int(n),'test_pos':int(yt.sum()),'test_prevalence':round(float(yt.mean()),4)}

# prevalence reference Brier
bs_const=float(brier_score_loss(yt,np.full(n,yt.mean())))
out['brier_const_baseline']=round(bs_const,4)

def brier_ci(pred,B=2000,seed=42):
    rng=np.random.default_rng(seed); arr=np.empty(B)
    for b in range(B):
        idx=rng.integers(0,n,n); arr[b]=brier_score_loss(yt[idx],pred[idx])
    return {'point':round(float(brier_score_loss(yt,pred)),4),
            'lo':round(float(np.percentile(arr,2.5)),4),
            'hi':round(float(np.percentile(arr,97.5)),4)}

for label,pred in [('raw',p_raw),('platt',p_platt)]:
    bs=brier_ci(pred)
    bs_slope=float(1-bs['point']/bs_const) if False else float(1-bs['point']/bs_const)
    out[f'brier_{label}']=bs
    out[f'brier_skill_{label}']=round(bs_slope,4)
    out[f'auc_{label}']=round(float(roc_auc_score(yt,pred)),4)
    out[f'mean_pred_{label}']=round(float(pred.mean()),4)
    # joint slope
    b,a=cal_slope_fit(pred,yt)
    bboot=boot_metric(lambda pp,yy:cal_slope_fit(pp,yy)[0],pred,yt)
    out[f'cal_slope_{label}']={'slope':round(b,4),'slope_lo':round(float(np.percentile(bboot,2.5)),4),
                              'slope_hi':round(float(np.percentile(bboot,97.5)),4),
                              'intercept':round(a,4)}
    # CITL
    alpha,se=citl_fit(lpp(pred),yt)
    aboot=boot_metric(lambda pp,yy:citl_fit(lpp(pp),yy)[0],pred,yt)
    out[f'citl_{label}']={'alpha':round(alpha,4),
                         'alpha_lo':round(float(np.percentile(aboot,2.5)),4),
                         'alpha_hi':round(float(np.percentile(aboot,97.5)),4),
                         'exp_alpha':round(float(np.exp(alpha)),4),
                         'wald_se':round(se,4)}

# OOF train slope + CITL (descriptive, for calibrator-fit context)
b_oof,a_oof=cal_slope_fit(oof,y[tr])
alpha_oof,se_oof=citl_fit(lpp(oof),y[tr])
out['cal_oof_train']={'slope':round(b_oof,4),'intercept':round(a_oof,4),
                      'citl_alpha':round(alpha_oof,4)}

# --- decile calibration curves with bootstrap CI on observed rate ---
def decile_table(pred,yy,nbin=10):
    q=np.quantile(pred,np.linspace(0,1,nbin+1)); bins=np.digitize(pred,q[1:-1])
    pts=[]
    for b in range(nbin):
        msk=bins==b
        if msk.sum()==0: continue
        mp=float(pred[msk].mean()); obs=float(yy[msk].mean()); nb=int(msk.sum())
        pts.append({'bin':b+1,'n':nb,'mean_pred':round(mp,4),'obs_rate':round(obs,4),
                    'obs_lo':None,'obs_hi':None})
    return pts,bins

for label,pred in [('raw',p_raw),('platt',p_platt)]:
    pts,bins=decile_table(pred,yt)
    rng=np.random.default_rng(42)
    B=2000
    obs_arrays=[[] for _ in pts]
    for _ in range(B):
        idx=rng.integers(0,n,n)
        for j,b in enumerate(range(len(pts))):
            bm=bins==b
            bm_idx=bm[idx]
            if bm_idx.sum()>0: obs_arrays[j].append(float(yt[idx][bm_idx].mean()))
    for j,pt_ in enumerate(pts):
        if obs_arrays[j]:
            pt_['obs_lo']=round(float(np.percentile(obs_arrays[j],2.5)),4)
            pt_['obs_hi']=round(float(np.percentile(obs_arrays[j],97.5)),4)
    out[f'curve_{label}_deciles_ci']=pts

path=os.path.join(BASE_DIR, '15_calibration_extended.json')
json.dump(out,open(path,'w',encoding='utf-8'),indent=2,ensure_ascii=False)
print('SAVED',path)
for k in ['brier_raw','brier_platt','brier_const_baseline','brier_skill_platt',
          'cal_slope_raw','cal_slope_platt','citl_raw','citl_platt','cal_oof_train']:
    print(k, out[k])
