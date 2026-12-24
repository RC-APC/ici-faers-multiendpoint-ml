# -*- coding: utf-8 -*-
"""MedDRA naming-stability audit and calendar-year-stratified AUC sensitivity on the frozen cohort."""
import os, json, pickle, collections, difflib, time
import numpy as np
from scipy.stats import rankdata

BASE = os.environ.get("FAERS_ML_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, "03_Statistics_JSON", "meddra_naming_stability_and_year_strata.json")
t0 = time.time()
def log(*a): pass

def fast_auc(y, p):
    y = np.asarray(y); p = np.asarray(p)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1*(n1+1)/2.0) / (n1*n0)

z = np.load(os.path.join(BASE, "04_Code", "frozen_artifacts.npz"), allow_pickle=True)
keep_ids = [str(x) for x in z["keep_ids"]]
keep_set = set(keep_ids)
X, yrs, test_idx = z["X"], z["yrs"], z["test_idx"]
te_years = yrs[test_idx]

E = json.load(open(os.path.join(BASE, "03_Statistics_JSON", "exact_endpoint_results.json"), encoding="utf-8"))
DICT = {k: set(t.lower().strip(" .") for t in v["meddra_pt"])
        for k, v in E["endpoint_dictionary"].items()}
ORDER = list(DICT.keys())
log("loaded frozen artifacts")

rows = []
pt_years = collections.defaultdict(set)
pt_counts = collections.Counter()
with open(os.path.join(BASE, "07_Analytic_Data", "faers_ici_reports.jsonl"), encoding="utf-8") as fh:
    for line in fh:
        r = json.loads(line)
        rid = str(r["id"])
        if rid not in keep_set: continue
        yr = int(str(r["date"])[:4])
        ae = [str(a).lower().strip(" .") for a in r["ae"]]
        rows.append((rid, yr, ae))
        for a in set(ae):
            pt_years[a].add(yr); pt_counts[a] += 1
log("reports", len(rows), "unique PT", len(pt_years))
by_id = {rid: ae for rid, _, ae in rows}
year_by_id = {rid: yr for rid, yr, _ in rows}

# Near-miss audit with fast pre-filter
all_dict = set().union(*DICT.values())
cand = [p for p in pt_years if p not in all_dict]
near = []
seen_pairs = set()
for ep, terms in DICT.items():
    for t in terms:
        tw = set(t.split())
        for c in cand:
            if abs(len(c) - len(t)) > 8: continue
            cw = set(c.split())
            if len(tw & cw) < min(2, len(tw)): continue
            key = (t, c)
            if key in seen_pairs: continue
            seen_pairs.add(key)
            r = difflib.SequenceMatcher(None, t, c).ratio()
            if r >= 0.86:
                near.append({"dictionary_pt": t, "near_miss_pt": c, "similarity": round(r, 3),
                             "endpoints": [e for e, ts in DICT.items() if t in ts],
                             "years": sorted(pt_years[c]), "raw_report_count": pt_counts[c]})
near.sort(key=lambda x: (-x["similarity"], x["dictionary_pt"]))
log("near-miss candidates", len(near))
for n in near[:25]:
    print("  ", n["dictionary_pt"], "vs", n["near_miss_pt"], n["similarity"], n["years"], n["raw_report_count"])

# Endpoint prevalence by year
prevalence = {}
for ep in ORDER:
    tset = DICT[ep]
    prevalence[ep] = {}
    for y in range(2019, 2027):
        ids_y = [rid for rid, yr, _ in rows if yr == y]
        pos = sum(1 for rid in ids_y if tset.intersection(by_id[rid]))
        prevalence[ep][str(y)] = {"n": len(ids_y), "pos": pos, "pct": round(100*pos/len(ids_y), 2)}
log("prevalence done")

Y = {}
for ep in ORDER:
    tset = DICT[ep]
    Y[ep] = np.array([1 if tset.intersection(by_id.get(rid, [])) else 0 for rid in keep_ids], dtype=int)
bundle = pickle.load(open(os.path.join(BASE, "04_Code", "Scoring", "endpoint_models.pkl"), "rb"))
P = {}
for ep in ORDER:
    P[ep] = bundle["models"][ep].predict_proba(X[test_idx])[:, 1]
    assert abs(fast_auc(Y[ep][test_idx], P[ep]) - E["endpoints"][ep]["roc_auc"]["point"]) < 0.002
log("frozen predictions reproduced")

rng = np.random.RandomState(42)
B = 1000
def boot_auc(y, p):
    out = np.empty(B); n = len(y)
    for b in range(B):
        idx = rng.randint(0, n, n)
        out[b] = fast_auc(y[idx], p[idx])
    lo, hi = np.nanpercentile(out, [2.5, 97.5])
    return {"point": round(float(fast_auc(y, p)), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}

test_years = sorted(set(int(v) for v in te_years))
auc_by_year = {}
for ep in ORDER:
    yte = Y[ep][test_idx]; p = P[ep]
    auc_by_year[ep] = {}
    for y in test_years:
        m = te_years == y
        if 1 <= yte[m].sum() < m.sum():
            auc_by_year[ep][str(y)] = dict(boot_auc(yte[m], p[m]), n=int(m.sum()), pos=int(yte[m].sum()))
        else:
            auc_by_year[ep][str(y)] = {"n": int(m.sum()), "pos": int(yte[m].sum()), "auc": None}
    log("year AUC", ep)
spread = {}
for ep in ORDER:
    vals = [auc_by_year[ep][str(y)]["point"] for y in test_years if auc_by_year[ep][str(y)].get("point") is not None]
    spread[ep] = {"years": len(vals), "min": min(vals), "max": max(vals),
                  "range": round(max(vals) - min(vals), 4),
                  "overall": E["endpoints"][ep]["roc_auc"]["point"]}

log("primary by-year AUC", {y: auc_by_year["drug_ineffective"][y].get("point") for y in map(str, test_years)})
log("max year range", max((v["range"], k) for k, v in spread.items()))

res = {
    "analysis": "MedDRA naming-stability audit and calendar-year-stratified sensitivity analysis",
    "rationale": "openFDA reactionmeddraversionpt tags are reporter-assigned and increase with calendar year (21.1 in 2019 to 29.0 in 2026); calendar-year strata proxy the version strata on the frozen cohort without re-extraction",
    "n_reports": len(rows), "n_unique_pt_strings": len(pt_years),
    "near_miss_audit": {"similarity_threshold": 0.86, "n_candidates": len(near), "candidates": near},
    "endpoint_prevalence_by_year_pct": prevalence,
    "auc_by_test_year": auc_by_year,
    "spread_across_test_years": spread,
    "bootstrap": {"B": B, "seed": 42, "method": "percentile bootstrap of frozen test predictions within calendar-year stratum (rank-based AUC)"},
}
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=2)
log("saved", OUT)
