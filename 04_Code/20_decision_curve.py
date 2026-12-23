# -*- coding: utf-8 -*-
"""Decision-curve analysis for the primary endpoint."""
import os, json
import numpy as np

PKG = os.environ.get('FAERS_ML_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FRZ = os.path.join(PKG, '04_Code', 'frozen_artifacts.npz')
OUT = os.environ.get('FAERS_DCA_OUT', os.path.join(PKG, '03_Statistics_JSON'))
os.makedirs(OUT, exist_ok=True)

frz = np.load(FRZ, allow_pickle=True)
yrs = frz['yrs']; te = ~(yrs <= 2022)
y = frz['y'][te].astype(int)
p = frz['p_platt'].astype(float)  # already test-set length (46,994)
assert len(p) == len(y) == int(te.sum()), 'test length mismatch'
N = len(y); prev = y.mean()
rng = np.random.default_rng(42)

def net_benefit(y, p, pt):
    pred = p >= pt
    tp = int(((pred) & (y == 1)).sum())
    fp = int(((pred) & (y == 0)).sum())
    return tp/N - fp/N * pt/(1-pt)

ths = np.round(np.arange(0.01, 0.51, 0.01), 2)
nb_model = np.array([net_benefit(y, p, t) for t in ths])
nb_all = np.array([net_benefit(y, np.ones_like(p), t) for t in ths])
nb_none = np.zeros_like(ths)

# paired bootstrap CI for model net benefit (resample test rows)
B = 1000
boot = np.zeros((B, len(ths)))
for b in range(B):
    idx = rng.integers(0, N, N)
    yb, pb = y[idx], p[idx]
    for j, t in enumerate(ths):
        pred = pb >= t
        tp = int((pred & (yb == 1)).sum()); fp = int((pred & (yb == 0)).sum())
        boot[b, j] = tp/N - fp/N * t/(1-t)
lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)

rows = []
for j, t in enumerate(ths):
    rows.append({'threshold': round(float(t),2),
                 'nb_model': round(float(nb_model[j]),6),
                 'nb_model_lo': round(float(lo[j]),6),
                 'nb_model_hi': round(float(hi[j]),6),
                 'nb_treat_all': round(float(nb_all[j]),6),
                 'nb_treat_none': 0.0})
res = {
 'analysis':'exploratory decision-curve analysis (DCA)',
 'endpoint':'drug_ineffective (primary)',
 'probability':'frozen Platt-calibrated test-set probability',
 'test_n':N,'test_pos':int(y.sum()),'test_prevalence':round(float(prev),6),
 'net_benefit_definition':'TP/N - FP/N * pt/(1-pt)',
 'bootstrap':'1000 paired resamples of test rows, seed 42, percentile 95% CI',
 'thresholds':rows,
 'interpretation':'Net benefit of using the calibrated score to select reports for review, '
   'within the reporting-data framework. NOT patient-level clinical net benefit: FAERS has '
   'no defined population denominator and no verified exposure/outcome timing. Treat-all and '
   'treat-none are within-dataset reference strategies.',
 'data_sha256':frz.get('data_sha256', 'n/a') if 'data_sha256' in frz else 'see confirmatory_results.json'
}
with open(os.path.join(OUT,'dca_results.json'),'w',encoding='utf-8') as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
np.savez_compressed(os.path.join(OUT,'dca_curves.npz'),
                    thresholds=ths, nb_model=nb_model, nb_all=nb_all,
                    nb_none=nb_none, lo=lo, hi=hi)
# print key range where model beats treat-all
beat = ths[nb_model > nb_all]
print('prevalence', round(prev,4), 'N', N)
print('threshold range model>treat_all:', (round(float(beat.min()),2), round(float(beat.max()),2)) if len(beat) else 'none')
for t in [0.05,0.10,0.15,0.20,0.30,0.40,0.50]:
    j=int(round((t-0.01)/0.01))
    print(f'pt={t:.2f} NB={nb_model[j]:.4f} [{lo[j]:.4f},{hi[j]:.4f}] all={nb_all[j]:.4f}')
print('SAVED', OUT)
