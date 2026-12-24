# -*- coding: utf-8 -*-
"""Scores a single report with the deployable 11-endpoint model bundle."""
import os, sys, csv, json, pickle, argparse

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

def norm(s): return (s or '').lower().strip(' .')
def splitlist(s):
    if not s: return []
    return [norm(x) for x in str(s).replace(';', ',').split(',') if norm(x)]

def build_features(rec):
    """Build the 28 frozen features from a clinical-summary record.
    rec keys: sex ('1' male/'2' female), age (years), year, drugs, indications, aes.
    """
    drugs = splitlist(rec.get('drugs'))
    inds = splitlist(rec.get('indications'))
    aes = splitlist(rec.get('aes'))
    hg = any(any(g in m for g in GC) for m in drugs)
    chronic = (any(any(s in m for s in ISM) for m in drugs) or
               any(any(t in i for t in CHRONIC) for i in inds))
    grp = 'A' if not hg else ('C' if chronic else 'B')
    try:
        age = float(rec.get('age')) if rec.get('age') not in (None, '') else None
    except (TypeError, ValueError):
        age = None
    if age is None or age <= 0 or age > 120:
        age, age_miss = AGE_MEDIAN, 1
    else:
        age_miss = 0
    try:
        year = int(str(rec.get('year') or '2024')[:4])
    except (TypeError, ValueError):
        year = 2024
    feat = {'sex_male':int(str(rec.get('sex'))=='1'),
            'sex_female':int(str(rec.get('sex'))=='2'),
            'year':year, 'n_ae':min(len(aes),30), 'n_drugs':min(len(drugs),40),
            'group_B':int(grp=='B'), 'group_C':int(grp=='C'),
            'any_immunosupp':int(any(any(s in m for s in ISM) for m in drugs)),
            'ind_chronic_immune':int(any(any(t in i for t in CHRONIC) for i in inds)),
            'ind_cancer':int(any(any(t in i for t in ['cancer','carcinoma','melanoma',
                'lymphoma','tumor','tumour','neoplasm']) for i in inds)),
            'age_years':round(age,2),'age_missing':age_miss}
    for g in GC: feat['gc_'+g] = int(any(g in m for m in drugs))
    for I in ICI: feat['ici_'+I] = int(any(I in m for m in drugs))
    return feat, grp

def load_bundle(path):
    with open(path, 'rb') as f:
        b = pickle.load(f)
    return b['models'], b['meta']

def risk_band(p, meta_ep):
    q33 = meta_ep['test_pred_q33']; q67 = meta_ep['test_pred_q67']
    if p >= q67: return 'high'
    if p <= q33: return 'low'
    return 'mid'

def sigmoid(z):
    import math
    if z >= 0: return 1.0/(1.0+math.exp(-z))
    e = math.exp(z); return e/(1.0+e)

def score_one(feat, models, meta):
    FEATS = meta['features']
    import numpy as np
    X = np.array([[float(feat[f]) for f in FEATS]], float)
    out = {}
    for ep in ENDPOINTS:
        p = float(models[ep].predict_proba(X)[0,1])
        out[ep] = {'p':round(p,6), 'band':risk_band(p, meta['endpoints'][ep])}
    pl = meta['primary_platt']
    p0 = out['drug_ineffective']['p']
    import math
    lp = math.log(np.clip(p0,1e-6,1-1e-6)/(1-np.clip(p0,1e-6,1-1e-6)))
    out['drug_ineffective']['p_platt'] = round(sigmoid(pl['a']*lp+pl['b']),6)
    return out

def main():
    ap = argparse.ArgumentParser(description='endpoint probability scorer')
    ap.add_argument('--models', required=True, help='path to endpoint_models.pkl')
    ap.add_argument('--input', help='CSV of reports (clinical-summary or 28-feature columns)')
    ap.add_argument('-o', '--output', help='write scores CSV here')
    ap.add_argument('--sex', help='1=male, 2=female')
    ap.add_argument('--age', help='age in years')
    ap.add_argument('--year', help='report year')
    ap.add_argument('--drugs', help='comma-separated drug names')
    ap.add_argument('--indications', help='comma-separated indications')
    ap.add_argument('--aes', help='comma-separated adverse-event terms')
    ap.add_argument('--id', default='report', help='report id for single mode')
    args = ap.parse_args()

    models, meta = load_bundle(args.models)
    rows = []
    if args.input:
        with open(args.input, encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        if not rows:
            print('No rows in input CSV'); return
    else:
        rows = [{'id':args.id, 'sex':args.sex, 'age':args.age, 'year':args.year,
                 'drugs':args.drugs, 'indications':args.indications, 'aes':args.aes}]

    FEATS = meta['features']
    result_rows = []
    for i, r in enumerate(rows):
        if all(f in r for f in FEATS):
            feat = {f:float(r[f]) for f in FEATS}
            grp = 'C' if feat.get('group_C')==1 else ('B' if feat.get('group_B')==1 else 'A')
        else:
            feat, grp = build_features(r)
        sc = score_one(feat, models, meta)
        row = {'id': r.get('id', f'row{i+1}'), 'stratum':grp}
        for ep in ENDPOINTS:
            row[ep+'_p'] = sc[ep]['p']
            row[ep+'_band'] = sc[ep]['band']
        row['drug_ineffective_p_platt'] = sc['drug_ineffective']['p_platt']
        result_rows.append(row)
        print(f"\n=== {row['id']}  (stratum {grp}) ===")
        print(f"{'endpoint':24s} {'p':>9s} {'band':>6s}")
        for ep in ENDPOINTS:
            print(f"{ep:24s} {sc[ep]['p']:9.4f} {sc[ep]['band']:>6s}")
        print(f"{'drug_ineffective PLATT':24s} {sc['drug_ineffective']['p_platt']:9.4f}")

    print("\n" + "-"*66)
    print("INTERPRETATION: report-level co-reporting probabilities from FAERS, not")
    print("patient-level outcome probabilities or calibrated individual risk.")
    print("Fixed score groups use frozen test-set tertiles; see README / Supplemental Material 7.")

    if args.output:
        keys = list(result_rows[0].keys())
        with open(args.output, 'w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader(); w.writerows(result_rows)
        print('WROTE', args.output)

if __name__ == '__main__':
    main()
