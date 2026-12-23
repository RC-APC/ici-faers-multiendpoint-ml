# -*- coding: utf-8 -*-
"""Calibration audit of frozen predictions (Brier score and classification metrics)."""
import os
# --- Path configuration (override via environment variables) ---
BASE_DIR = os.environ.get('FAERS_ML_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.environ.get('FAERS_WORK_DIR', os.path.dirname(os.path.abspath(__file__)))
CASES = os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))

import json
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

OUT = BASE_DIR
Z = np.load(OUT + '/frozen_artifacts.npz', allow_pickle=False)
p_raw = Z['p_raw']; p_platt = Z['p_platt']; oof = Z['oof_train']
y_all = Z['y']; tr = Z['train_idx']; te = Z['test_idx']
yt = y_all[te]; ytr = y_all[tr]; n = len(yt); B = 2000; SEED = 42
def logitc(p): return logit(np.clip(p, 1e-6, 1-1e-6))
def cal_metrics(pred, yy):
    lr = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000).fit(logitc(pred).reshape(-1,1), yy)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])
def citl_fit(pred, yy):
    z = logitc(pred); a = 0.0
    for _ in range(100):
        pr = expit(a+z); step = np.sum(pr-yy)/np.sum(pr*(1-pr)); a -= step
        if abs(step) < 1e-10: break
    return float(a)

bs_const = float(brier_score_loss(yt, np.full(n, yt.mean())))
out = {'test_n': int(n), 'test_pos': int(yt.sum()), 'test_prevalence': round(float(yt.mean()),4),
       'brier_const_baseline': round(bs_const,4),
       'mean_pred_raw': round(float(p_raw.mean()),4), 'mean_pred_platt': round(float(p_platt.mean()),4),
       'auc_raw': round(float(roc_auc_score(yt,p_raw)),4), 'auc_platt': round(float(roc_auc_score(yt,p_platt)),4)}

def brier_boot(pred):
    rng=np.random.default_rng(SEED); arr=np.empty(B)
    for b in range(B):
        idx=rng.integers(0,n,n); arr[b]=brier_score_loss(yt[idx],pred[idx])
    return {'point':round(float(brier_score_loss(yt,pred)),4),
            'lo':round(float(np.percentile(arr,2.5)),4),'hi':round(float(np.percentile(arr,97.5)),4)}
out['brier_raw']=brier_boot(p_raw); out['brier_platt']=brier_boot(p_platt)

rng=np.random.default_rng(SEED); diff=np.empty(B)
for b in range(B):
    idx=rng.integers(0,n,n)
    diff[b]=brier_score_loss(yt[idx],p_raw[idx])-brier_score_loss(yt[idx],p_platt[idx])
out['brier_difference_raw_minus_platt']={'point':round(float(diff.mean()),4),
    'lo':round(float(np.percentile(diff,2.5)),4),'hi':round(float(np.percentile(diff,97.5)),4)}
out['brier_skill_platt']=round(float(1-brier_score_loss(yt,p_platt)/bs_const),4)

for label,pred in [('raw',p_raw),('platt',p_platt)]:
    b,a=cal_metrics(pred,yt)
    rng=np.random.default_rng(SEED); bs=np.empty(B); ba=np.empty(B)
    for bb in range(B):
        idx=rng.integers(0,n,n)
        bs[bb]=cal_metrics(pred[idx],yt[idx])[0]; ba[bb]=citl_fit(pred[idx],yt[idx])
    al=citl_fit(pred,yt)
    out[f'cal_{label}']={'slope':round(b,4),'slope_lo':round(float(np.percentile(bs,2.5)),4),
        'slope_hi':round(float(np.percentile(bs,97.5)),4),'intercept':round(a,4),
        'citl_alpha':round(al,4),'citl_lo':round(float(np.percentile(ba,2.5)),4),
        'citl_hi':round(float(np.percentile(ba,97.5)),4)}
b,a=cal_metrics(oof,ytr); out['cal_oof_train']={'slope':round(b,4),'intercept':round(a,4),
    'citl_alpha':round(citl_fit(oof,ytr),4)}

def curve(pred):
    df=pd.DataFrame({'pred':pred,'outcome':yt})
    df['bin']=pd.qcut(df['pred'].rank(method='first'),q=10,labels=False)
    pts=[]; bins=df['bin'].values
    rng=np.random.default_rng(SEED); occ=[[] for _ in range(10)]
    for b in range(10):
        m=bins==b
        pts.append({'bin':b+1,'n':int(m.sum()),'mean_pred':round(float(pred[m].mean()),4),
                    'obs_rate':round(float(yt[m].mean()),4)})
    for bb in range(B):
        idx=rng.integers(0,n,n)
        for j in range(10):
            sel=bins[idx]==j
            if sel.sum()>0: occ[j].append(float(yt[idx][sel].mean()))
    for j,p_ in enumerate(pts):
        p_['obs_lo']=round(float(np.percentile(occ[j],2.5)),4); p_['obs_hi']=round(float(np.percentile(occ[j],97.5)),4)
    return pts
out['curve_raw_deciles']=curve(p_raw); out['curve_platt_deciles']=curve(p_platt)
out['methods_note']='All statistics recomputed from frozen_artifacts.npz. Platt C=1e6; sorted(keep); rank-based equal-count deciles; paired bootstrap for Brier difference; test metrics descriptive.'
json.dump(out,open(OUT+'/audit_calibration_canonical.json','w',encoding='utf-8'),indent=2,ensure_ascii=False)
print('saved audit_calibration_canonical.json')
